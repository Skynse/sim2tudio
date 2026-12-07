import pytest
"""The vision-demo-action policy: its geometry (depth alignment, lifting, voxel tokens, gripper-relative
positions), its action frame, and its position invariance."""

import mujoco
import numpy as np

from s2t_worker.cameras import intrinsics, project, view_from_mujoco
from s2t_worker.vda import geometry as g


def look_at_view(eye, target):
    """An OpenCV world-to-camera matrix looking from ``eye`` at ``target`` with world +Z up."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    xmat = np.stack([r, u, -f], 1)  # MuJoCo camera axes in the world
    return view_from_mujoco(eye, xmat)


def test_depth_alignment_recovers_a_known_scale_and_shift():
    rng = np.random.default_rng(0)
    depth = rng.uniform(0.3, 1.5, (24, 32))
    disparity = (1.0 / depth - 0.2) / 3.0  # what an estimator might give: affine in inverse depth
    mask = rng.random(depth.shape) < 0.5
    np.testing.assert_allclose(g.align_depth(disparity, depth, mask), depth, rtol=1e-6)


def test_backprojecting_a_pixel_lands_on_the_point_it_saw():
    view = look_at_view([0.6, 0.1, 0.4], [0.2, 0.0, 0.0])
    k = intrinsics(50, 64, 48)
    point = np.array([0.25, 0.03, 0.02])
    uv, z = project(view, k, point)
    depth = np.full((48, 64), np.inf)
    i, j = int(uv[1]), int(uv[0])
    depth[i, j] = z
    # The pixel centre is within half a pixel of the projection, so the lifted point is within a few mm.
    lifted = g.backproject(depth, k, view)[i, j]
    assert np.linalg.norm(lifted - point) < 0.005


def test_voxel_tokens_keep_the_strongest_voxels_with_their_mean_position_and_feature():
    grid = g.Grid(lo=(0, 0, 0), hi=(1, 1, 1), cell=0.1)
    points = np.array([[0.05, 0.05, 0.05], [0.07, 0.05, 0.05], [0.55, 0.55, 0.55], [2.0, 0, 0], [0.95, 0.95, 0.95]])
    features = np.array([[1.0, 0], [3.0, 0], [0, 1.0], [5, 5], [9, 9]])
    scores = np.array([1.0, 1.0, 0.5, 1.0, 0.0])  # the fourth is outside the grid, the fifth is background
    t = g.voxel_tokens(points, features, scores, grid, k=3)
    assert t.valid.tolist() == [True, True, False]
    np.testing.assert_allclose(t.position[0], [0.06, 0.05, 0.05])
    np.testing.assert_allclose(t.feature[0], [2.0, 0.0])
    np.testing.assert_allclose(t.score[:2], [2.0, 0.5])
    np.testing.assert_allclose(t.position[1], [0.55, 0.55, 0.55])


def test_tokens_dont_change_when_the_layout_and_gripper_move_together():
    rng = np.random.default_rng(1)
    points = rng.uniform([0.1, -0.2, 0], [0.4, 0.2, 0.1], (200, 3))
    gripper_pos, gripper_rot = np.array([0.2, 0.0, 0.15]), np.eye(3)
    # Turn the whole scene about the base and slide it: positions in the gripper's frame stay the same.
    a = 0.7
    turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    shift = np.array([0.05, -0.08, 0.0])
    before = g.in_gripper_frame(points, gripper_pos, gripper_rot)
    after = g.in_gripper_frame(points @ turn.T + shift, turn @ gripper_pos + shift, turn @ gripper_rot)
    np.testing.assert_allclose(before, after, atol=1e-12)


def test_actions_round_trip_through_ik_to_the_commanded_tip_pose(scene):
    from s2t_worker.expert import ready_pose
    from s2t_worker.vda.kinematics import Kinematics

    m = mujoco.MjModel.from_xml_path(str(scene))
    kin = Kinematics(m)
    q_now = np.append(ready_pose(m), 1.0)
    # A target the arm can reach: a little forward and down, jaws half shut.
    q_target = q_now + np.array([0.15, 0.2, -0.15, 0.1, 0.3, -0.5])
    action = kin.encode(q_now, q_target[None])[0]
    pos, rot, grip = kin.decode(q_now, action)
    p_t, r_t = kin.tip(q_target)
    np.testing.assert_allclose(pos, p_t, atol=1e-9)
    np.testing.assert_allclose(rot, r_t, atol=1e-9)
    assert abs(grip - q_target[5]) < 1e-9
    kin.reset_ik(q_now)
    for _ in range(60):
        q = kin.solve(pos, rot, grip, dt=0.05)
    reached, _ = kin.tip(q)
    assert np.linalg.norm(reached - p_t) < 0.003


def test_a_relative_action_moves_the_tip_the_same_way_wherever_the_arm_is(scene):
    from s2t_worker.expert import ready_pose
    from s2t_worker.vda.kinematics import Kinematics, rot6d

    m = mujoco.MjModel.from_xml_path(str(scene))
    kin = Kinematics(m)
    step = np.concatenate([[0.0, 0.0, 0.02], rot6d(np.eye(3)), [0.5]])  # 2 cm along the tip's z
    for pan in (-0.5, 0.0, 0.6):
        q = np.append(ready_pose(m), 1.0)
        q[0] = pan
        p0, r0 = kin.tip(q)
        pos, rot, _ = kin.decode(q, step)
        np.testing.assert_allclose(r0.T @ (pos - p0), [0, 0, 0.02], atol=1e-12)


def test_corrective_noise_repeats_per_seed_and_is_off_by_default():
    from s2t_worker.generate import CorrectiveNoise

    a = np.zeros(6)
    assert np.array_equal(CorrectiveNoise(0.0, 3).apply(a), a)
    first = [CorrectiveNoise(0.02, 7).apply(a) for _ in range(1)]
    one, two = CorrectiveNoise(0.02, 7), CorrectiveNoise(0.02, 7)
    xs = [one.apply(a) for _ in range(50)]
    ys = [two.apply(a) for _ in range(50)]
    np.testing.assert_array_equal(xs, ys)
    assert first and all(x[5] == 0 for x in xs)  # the gripper is left alone
    assert 0.002 < np.std([x[:5] for x in xs]) < 0.1


def _cuda():
    import torch

    return torch.cuda.is_available()


def visible_table_scene(scene):
    """The toy scene with its table drawn (checkered, so depth has something to see) instead of hidden."""
    spec = mujoco.MjSpec.from_file(str(scene))
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     width=256, height=256, rgb1=[0.55, 0.45, 0.35], rgb2=[0.45, 0.36, 0.28])
    mat = spec.add_material(name="grid")
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    mat.texrepeat = [8, 8]
    table = spec.geom("Table")
    table.group, table.material = 0, "grid"
    spec.compile()
    scene.write_text(spec.to_xml())
    return scene


def test_foreground_tokens_sit_on_the_object_and_not_the_desk_or_arm(scene):
    """The whole perception path on a rendered toy scene: the empty scene's depth comes from rendering it with the
    cube moved away (as the splat would show it), and the tokens must gather on the cube."""
    import pytest

    if not _cuda():
        pytest.skip("perception's encoders need a GPU")
    scene = visible_table_scene(scene)
    from s2t_worker.bundle import Bundle, CameraRef
    from s2t_worker.expert import ready_pose
    from s2t_worker.render import PolicyRenderer
    from s2t_worker.vda.perception import CameraView, Encoders, Perception, PerceptionConfig
    from s2t_worker.vda.scene import hide_objects

    cam = CameraRef("front", 320, 240)
    r = PolicyRenderer(Bundle(scene, None, [cam], None), device="cuda")
    m, d = r.sim.model, r.sim.data
    arm = [m.jnt_qposadr[m.joint(j).id] for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")]
    d.qpos[arm] = ready_pose(m)
    # Off to one side, where the arm doesn't hide it from the camera.
    cube_qpos = m.jnt_qposadr[m.body_jntadr[m.body("cube").id]]
    d.qpos[cube_qpos : cube_qpos + 3] = [0.25, 0.12, 0.02]
    mujoco.mj_forward(m, d)
    rgb, _ = r.render(cam)
    mask, arm_depth = r.robot_view(cam)
    k, view = intrinsics(r.sim.fovy("front"), 320, 240), r.sim.view("front")
    cube = d.xpos[m.body("cube").id].copy()
    saved = d.qpos.copy()
    hide_objects(m, d)
    # The scene without the cube stands in for the splat's view of the empty desk.
    empty = r.sim.render("front", 320, 240).depth
    d.qpos[:] = saved
    mujoco.mj_forward(m, d)
    # The depth path alone, on this one camera (the objectness probe is trained on the desk scene, not this one).
    config = PerceptionConfig(objectness=False, token_cameras=None)
    tokens = Perception(Encoders("cuda"), config)([CameraView("front", rgb, k, view, empty, mask, arm_depth)]).tokens
    assert tokens.valid.sum() >= 3
    near = np.linalg.norm(tokens.position[tokens.valid] - cube, axis=1) < 0.05
    # Most of the foreground (by score) is on the cube.
    assert tokens.score[tokens.valid][near].sum() > 0.6 * tokens.score[tokens.valid].sum()


def test_a_recorded_episode_trains_and_lowers_the_loss(scene, tmp_path):
    import torch

    from s2t_worker.expert import ready_pose
    from s2t_worker.vda import geometry as g
    from s2t_worker.vda.data import EpisodeRecorder, load_episodes, sidecar_path
    from s2t_worker.vda.kinematics import Kinematics
    from s2t_worker.vda.model import ModelConfig, Vda
    from s2t_worker.vda.perception import FrameTokens
    from s2t_worker.vda.train import Samples, to_torch

    m = mujoco.MjModel.from_xml_path(str(scene))
    kin = Kinematics(m)
    q0 = np.append(ready_pose(m), 1.0)
    rec = EpisodeRecorder(stride=2)
    rng = np.random.default_rng(0)
    for i in range(40):
        q = q0 + np.array([0, 0.004 * i, -0.003 * i, 0, 0, 0])
        tokens = None
        if rec.wants_tokens(i):
            t = g.Tokens(rng.normal(size=(8, 3)) * 0.05, rng.normal(size=(8, 16)).astype(np.float32), np.ones(8), np.ones(8, bool))
            tokens = FrameTokens(t, rng.normal(size=(1, 16)).astype(np.float32))
        rec.add(q, q + np.array([0, 0.004, -0.003, 0, 0, 0]), tokens)
    rec.write(sidecar_path(tmp_path, 0), "pick up the object", kin)
    ep = load_episodes(tmp_path)[0]
    assert ep.chunk.shape == (20, 16, 10) and ep.instruction == "pick up the object"

    class FakeText:
        def __call__(self, s):
            return np.ones(4, np.float32)

    samples = Samples(tmp_path, FakeText())
    model = Vda(ModelConfig(feature_dim=16, text_dim=4, cameras=1, width=32, layers=1, heads=2))
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    losses = []
    for _ in range(150):
        loss = model.loss(to_torch(samples.batch(np.arange(len(samples)), rng, augment=False), "cpu"))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    # Flow matching's loss has a high floor (it predicts noise too); it must still clearly fall.
    assert np.mean(losses[-10:]) < 0.8 * np.mean(losses[:10])


def test_demo_keyframes_include_the_moments_the_jaws_move():
    from s2t_worker.vda.icl import KEYFRAMES, keyframes

    jaw = np.concatenate([np.full(37, 0.8), np.full(40, 0.0), np.full(23, 0.8)])
    k = keyframes(jaw)
    assert len(k) == KEYFRAMES and np.all(np.diff(k) >= 0)
    assert {36, 37} & set(k.tolist()) and {76, 77} & set(k.tolist())


def test_demo_moves_dont_change_when_the_whole_demo_moves():
    from scipy.spatial.transform import Rotation

    from s2t_worker.vda.icl import demo_steps

    rng = np.random.default_rng(0)
    pos = rng.uniform(-0.2, 0.2, (10, 3))
    rot = Rotation.random(10, random_state=1).as_matrix()
    jaw = rng.uniform(0, 1, 10)
    turn = Rotation.from_euler("z", 0.9).as_matrix()
    shift = np.array([0.1, -0.05, 0.0])
    a = demo_steps(pos, rot, jaw)
    b = demo_steps(pos @ turn.T + shift, turn @ rot, jaw)
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_a_pseudo_grasp_closes_on_its_object_in_every_layout():
    from s2t_worker import so101
    from s2t_worker.expert import down_rotation
    from s2t_worker.vda import pseudo

    rng = np.random.default_rng(3)
    for _ in range(20):
        task = pseudo.sample_task(rng, ("pick_place",))
        layout = pseudo.sample_layout(task, rng)
        if layout is None:
            continue
        start = (np.array([0.2, 0.0, 0.2]), down_rotation(np.array([0.0, 1.0]), np.array([1.0, 0.0])))
        keys = pseudo.plan(task, layout, start)
        grasp = next(k for k in keys if k.attach)
        point = grasp.pos + grasp.rot @ np.asarray(so101.GRASP_OFFSET)
        assert layout[0].contains(point, pseudo.GRASP_REACH)
        # It lets go somewhere else.
        assert any(k.detach for k in keys)


@pytest.mark.parametrize("direct", [False, True, "tokens", "action", "regression", "residual", "adaln", "history"])
def test_in_context_training_runs_on_packed_tasks_and_lowers_the_loss(tmp_path, direct):
    import torch

    from s2t_worker.vda import icl
    from s2t_worker.vda.data import CHUNK

    rng = np.random.default_rng(0)
    for t in range(3):
        n = 60
        frames = {
            "position": rng.normal(size=(n, 8, 3)).astype(np.float32) * 0.05,
            "feature": rng.normal(size=(n, 8, 16)).astype(np.float16),
            "score": np.ones((n, 8), np.float16),
            "valid": np.ones((n, 8), bool),
            "context": rng.normal(size=(n, 2, 16)).astype(np.float16),
            "gripper_pos": rng.normal(size=(n, 3)) * 0.05,
            "gripper_rot": np.tile(np.eye(3), (n, 1, 1)),
            "state": rng.uniform(size=(n, 5)).astype(np.float32),
            # Each task's chunk is its own constant: only the demonstration can tell which.
            "chunk": np.full((n, CHUNK, 10), float(t), np.float32),
            "jaw": np.repeat([0.8, 0.0, 0.8], 20),
            "step": np.arange(n),
            "playing": np.repeat([0, 1, 2], 20),
        }
        # Tasks 0 and 1 are siblings: the open-loop check can then swap in a sibling's demonstration.
        np.savez(tmp_path / f"task_{t:06d}.npz", **frames, clean=np.array([True, True, False]), family=np.array("x"), group=np.array(0 if t < 2 else 1))
    icl.pack([tmp_path], tmp_path / "packed")
    torch.manual_seed(0)
    data = icl.Packed(tmp_path / "packed")
    sampler = icl.Sampler(data, rng, history_lags=icl.HISTORY_LAGS if direct == "history" else ())
    model = icl.build(
        icl.IclConfig(
            feature_dim=16,
            cameras=2,
            width=32,
            frame_layers=1,
            layers=1,
            heads=2,
            latents=2,
            direct_current=bool(direct),
            readouts=2 if direct else 1,
            demo_tokens=4 if direct in ("tokens", "action", "regression", "residual", "adaln", "history") else 0,
            predict=direct if direct in ("action", "regression", "residual") else "velocity",
            head="adaln" if direct in ("adaln", "history") else "mlp",
            head_width=64,
            head_blocks=2,
            flow_samples=4 if direct in ("adaln", "history") else 1,
            time_beta=1.5 if direct in ("adaln", "history") else 1.0,
            min_token_score=0.05 if direct == "history" else 0.0,
            history=3 if direct == "history" else 0,
            history_tokens=4,
        )
    )
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    losses = []
    for _ in range(120):
        loss = model.loss(icl.to_torch(sampler.batch(12, augment=False), "cpu"))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert np.mean(losses[-10:]) < 0.8 * np.mean(losses[:10])
    report = icl.open_loop(model, sampler.mean, sampler.std, data, 1, device="cpu", samples=2)
    assert set(report) == {"right demo", "other task's demo", "no demo", "stand still", "sibling's demo", "right demo (rows with a sibling)"}


def test_a_residual_flow_head_added_to_a_regression_model_starts_with_its_answer(tmp_path):
    import torch
    from safetensors.torch import save_file

    from s2t_worker.vda import icl

    small = dict(feature_dim=16, cameras=2, width=32, frame_layers=1, layers=1, heads=2, latents=2, demo_tokens=2)
    torch.manual_seed(0)
    reg = icl.build(icl.IclConfig(**small, predict="regression")).eval()
    save_file(reg.state_dict(), tmp_path / icl.WEIGHTS_FILE)
    res = icl.build(icl.IclConfig(**small, predict="residual")).eval()
    from safetensors.torch import load_file

    missing, unexpected = res.load_state_dict(load_file(tmp_path / icl.WEIGHTS_FILE), strict=False)
    assert not unexpected and all(k.startswith("flow.") for k in missing)
    rng = np.random.default_rng(0)
    n, k, d, m, f = 3, 6, 16, icl.MAX_DEMOS, icl.KEYFRAMES
    b = {
        "cur_offset": rng.normal(size=(n, k, 3)) * 0.05, "cur_feature": rng.normal(size=(n, k, d)), "cur_score": np.ones((n, k)),
        "cur_valid": np.ones((n, k), bool), "cur_context": rng.normal(size=(n, 2, d)), "cur_state": rng.uniform(size=(n, 5)),
        "demo_offset": rng.normal(size=(n, m, f, k, 3)) * 0.05, "demo_feature": rng.normal(size=(n, m, f, k, d)), "demo_score": np.ones((n, m, f, k)),
        "demo_valid": np.ones((n, m, f, k), bool), "demo_context": rng.normal(size=(n, m, f, 2, d)), "demo_state": rng.uniform(size=(n, m, f, 5)),
        "demo_step": rng.normal(size=(n, m, f, icl.STEP_DIM)), "demo_present": np.ones((n, m), bool),
    }
    t = icl.to_torch({key: v.astype(np.float32) if v.dtype == np.float64 else v for key, v in b.items()}, "cpu")
    np.testing.assert_allclose(res.sample(t).numpy(), reg.sample(t).numpy(), atol=1e-5)


def test_cameras_move_where_perception_is_told_and_the_wrist_mount_varies():
    from types import SimpleNamespace

    import mujoco

    from s2t_worker.vda.pseudo import ARM_JITTER, ROOM_JITTER, PseudoGenerator

    spec = mujoco.MjSpec()
    arm = spec.worldbody.add_body(name="gripper")
    arm.add_geom(size=[0.01, 0, 0])
    arm.add_camera(name="wrist", fovy=40.0)
    spec.worldbody.add_camera(name="front", pos=[0.7, 0, 0.3], fovy=40.0)
    m = spec.compile()
    gen = SimpleNamespace(renderer=SimpleNamespace(sim=SimpleNamespace(model=m)), errors={}, _bg={}, camera_jitter=ROOM_JITTER,
                          arm_jitter=ARM_JITTER, mount_error=(0.006, 2.5, 1.5), cam_pos0=m.cam_pos.copy(), cam_quat0=m.cam_quat.copy(), cam_fovy0=m.cam_fovy.copy())
    rng = np.random.default_rng(0)
    wrist, front = m.camera("wrist").id, m.camera("front").id
    moved = []
    for _ in range(50):
        PseudoGenerator._jitter(gen, rng)
        moved.append(np.linalg.norm(m.cam_pos[wrist] - gen.cam_pos0[wrist]))
        assert np.all(np.abs(m.cam_pos[wrist] - gen.cam_pos0[wrist]) <= 2 * ARM_JITTER[0] + 1e-12)
        assert np.all(np.abs(m.cam_pos[front] - gen.cam_pos0[front]) <= 2 * ROOM_JITTER[0] + 1e-12)
        assert abs(m.cam_fovy[wrist] - 40.0) <= 2 * ARM_JITTER[2] + 1e-9
        assert wrist in gen.errors and front not in gen.errors  # only the arm camera gets a hidden error too
    # Centimetres of variation, not millimetres: a remounted camera, not just calibration noise.
    assert np.mean(moved) > 0.015


class _TipAt:
    """Stands in for Kinematics: the tip is wherever the test puts it, pointing straight down."""

    def __init__(self, pos):
        self.pos = np.asarray(pos, float)

    def tip(self, q):
        from s2t_worker.expert import down_rotation

        return self.pos, down_rotation(np.array([0.0, 1.0]), np.array([1.0, 0.0]))


def test_real_targets_below_the_desk_or_out_of_reach_are_refused():
    from s2t_worker.vda.real import FLOOR_Z, MAX_REACH, grasp_point, unsafe

    q = np.zeros(6)
    ok = _TipAt([0.25, 0.0, 0.05])
    assert unsafe(ok, q) is None
    low = _TipAt([0.25, 0.0, 0.05])
    low.pos[2] -= grasp_point(low, q)[2] - (FLOOR_Z - 0.005)
    assert "below the desk" in unsafe(low, q)
    assert "from the base" in unsafe(_TipAt([MAX_REACH + 0.05, 0.0, 0.1]), q)


def test_frozen_reads_stop_a_moving_arm_but_not_a_still_one():
    from s2t_worker.vda.real import FROZEN_FRAMES, FrozenReads

    reading = np.array([0, -100, 90, 20, 90, 1], np.float32)
    still = FrozenReads()
    assert not any(still(reading, reading + 0.5) for _ in range(FROZEN_FRAMES * 3))
    stuck = FrozenReads()
    assert [stuck(reading, reading + 10) for _ in range(FROZEN_FRAMES + 1)][-1]
    live = FrozenReads()
    assert not any(live(reading + 0.1 * (i % 2), reading + 10) for i in range(FROZEN_FRAMES * 3))


def test_siblings_share_objects_and_can_be_played_in_the_same_layout():
    from s2t_worker.expert import down_rotation
    from s2t_worker.vda import pseudo

    rng = np.random.default_rng(5)
    start = (np.array([0.2, 0.0, 0.2]), down_rotation(np.array([0.0, 1.0]), np.array([1.0, 0.0])))
    played = 0
    for _ in range(30):
        first = pseudo.sample_task(rng, ("pick_lift", "pick_place", "stack", "touch", "hover"))
        other = pseudo.sibling(first, rng, ("pick_lift", "pick_place", "stack", "touch", "hover"))
        assert other.shapes is first.shapes and other.library is first.library
        assert len(other.shapes) >= pseudo.MIN_OBJECTS[other.family]
        assert other.family != "stack" or first.family == "stack"
        layout = pseudo.sample_layout(first, rng)
        if layout is None:
            continue
        a, b = pseudo.plan(first, layout, start), pseudo.plan(other, layout, start)
        assert a and b
        played += 1
    assert played > 20


def test_siblings_stay_on_the_same_side_of_the_held_out_split(tmp_path):
    import json

    from s2t_worker.vda import icl

    tasks = [{"file": f"t{i}", "family": "x", "playings": [[0, 1], [1, 2]], "clean": [True, True], "group": f"g{i // 3}"} for i in range(90)]
    (tmp_path / "index.json").write_text(json.dumps({"frames": 2, "tasks": tasks}))
    for k in icl.FRAME_KEYS:
        (tmp_path / f"{k}.json").write_text(json.dumps({"dtype": "float32", "shape": [2, 4]}))
        np.zeros((2, 2, 4), np.float32).tofile(tmp_path / f"{k}.bin")
    val = {t["group"] for t in icl.Packed(tmp_path, split="val").tasks}
    train = {t["group"] for t in icl.Packed(tmp_path, split="train").tasks}
    assert val and train and not (val & train)


def test_a_wrong_mount_moves_the_camera_only_while_rendering(scene):
    import mujoco
    from scipy.spatial.transform import Rotation

    from s2t_worker.vda.pseudo import mounted_wrong

    spec = mujoco.MjSpec.from_file(str(scene))
    spec.body("gripper").add_camera(name="wrist", pos=[0.0, -0.1, 0.03], fovy=41.0)
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cam = m.camera("wrist").id
    pos, mat, fov = d.cam_xpos[cam].copy(), d.cam_xmat[cam].copy(), float(m.cam_fovy[cam])
    with mounted_wrong(m, d, cam, (np.array([0.01, 0.0, 0.0]), Rotation.from_rotvec([0.0, 0.05, 0.0]), 2.0)):
        assert np.linalg.norm(d.cam_xpos[cam] - pos) > 0.009
        assert not np.allclose(d.cam_xmat[cam], mat)
        assert m.cam_fovy[cam] == fov + 2.0
    np.testing.assert_allclose(d.cam_xpos[cam], pos)
    np.testing.assert_allclose(d.cam_xmat[cam], mat)
    assert m.cam_fovy[cam] == fov


def test_border_mask_drops_black_undistortion_edges_but_keeps_dark_interior_objects():
    from s2t_worker.vda.perception import _border_mask

    rgb = np.full((32, 32, 3), 120, np.uint8)
    rgb[:, :3] = 0  # black border on left edge
    rgb[12:18, 12:18] = 0  # dark object in the middle
    mask = _border_mask(rgb)
    assert mask[:, :3].all()
    assert not mask[12:18, 12:18].any()


def test_min_token_score_filters_low_score_tokens_per_frame():
    import torch

    from s2t_worker.vda import icl

    m = icl.build(icl.IclConfig(feature_dim=8, cameras=1, width=16, frame_layers=1, layers=1, heads=2, latents=2, min_token_score=0.1))
    f = {
        "score": torch.tensor([[10.0, 2.0, 0.5, 0.1], [0.0, 0.0, 0.0, 0.0]]),
        "valid": torch.tensor([[True, True, True, True], [False, False, False, False]]),
    }
    out = m._filter_valid(f)
    assert out["valid"].tolist() == [[True, True, False, False], [False, False, False, False]]


def test_commands_move_at_most_the_rate_from_the_last_one():
    from s2t_worker.vda.real import rate_limit

    last = np.array([0.0, 10.0, -5.0, 0.0, 0.0, 50.0])
    out = rate_limit(last, np.array([30.0, 10.5, -40.0, 0.0, 0.0, 50.0]), rate=1.5)
    np.testing.assert_allclose(out, [1.5, 10.5, -6.5, 0.0, 0.0, 50.0])
    np.testing.assert_allclose(rate_limit(None, out), out)


def test_the_jaw_is_not_rate_limited():
    # The pseudo-task programs open the jaw in about 0.6 s; a 1.5 %/step cap kept the real one shut.
    from s2t_worker.vda.real import rate_limit

    out = rate_limit(np.zeros(6), np.array([30.0, 0.0, 0.0, 0.0, 0.0, 78.0]), rate=1.5)
    np.testing.assert_allclose(out, [1.5, 0.0, 0.0, 0.0, 0.0, 78.0])


def test_da3_backproject_to_ref_aligns_second_view_into_view0_frame():
    from s2t_worker.vda.da3 import backproject_to_ref

    # A 3D point p_w = [0.1, -0.05, 0.8] seen from view 0 (identity) and view 1 (translated +0.2 in X).
    k = np.array([[100.0, 0.0, 2.0], [0.0, 100.0, 2.0], [0.0, 0.0, 1.0]], np.float32)
    ext0 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], np.float32)
    # w2c for camera at [0.2, 0, 0] looking along +Z: p_cam = p_w - [0.2, 0, 0], so t = [-0.2, 0, 0].
    ext1 = np.array([[1, 0, 0, -0.2], [0, 1, 0, 0], [0, 0, 1, 0]], np.float32)
    depth = np.full((2, 4, 4), 0.8, np.float32)
    pts = backproject_to_ref(depth, np.stack([k, k]), np.stack([ext0, ext1]))
    # Pixel (2, 2) has center (2.5, 2.5): view 0 sees x = 0.5/100 * 0.8 = 0.004; view 1 sees x = 0.004 + 0.2.
    np.testing.assert_allclose(pts[0, 2, 2], [0.004, 0.004, 0.8], atol=1e-5)
    np.testing.assert_allclose(pts[1, 2, 2], [0.204, 0.004, 0.8], atol=1e-5)


def test_local_positions_mode_keeps_wrist_frame_offsets_directly():
    from s2t_worker.vda import icl

    pos = np.array([[[0.1, 0.2, 0.3], [-0.1, 0.0, 0.4]]], np.float32)
    a = {
        "position": pos,
        "feature": np.zeros((1, 2, 8), np.float32),
        "score": np.ones((1, 2), np.float32),
        "valid": np.ones((1, 2), bool),
        "context": np.zeros((1, 2, 8), np.float32),
        "gripper_pos": np.array([[10.0, 20.0, 30.0]], np.float32),
        "gripper_rot": np.eye(3, dtype=np.float32)[None],
        "state": np.zeros((1, 5), np.float32),
    }
    out = icl.frame_inputs(a, np.array([0]), local=True)
    np.testing.assert_allclose(out["offset"], pos)


def test_da3_metric_world_points_recovers_desk_scale_ignoring_closer_object():
    from s2t_worker.vda.da3 import metric_world_points

    # Camera at z = 0.25 m looking straight down (+Z_cam = -Z_world).
    p_cam = np.array([0.2, 0.0, 0.25], np.float32)
    r_cam_cv = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], np.float32)
    # True scale is 0.25: desk pixels have DA3 depth 1.0 (0.25 m); closer object pixels have depth 0.8 (0.20 m).
    pts = np.zeros((1, 10, 10, 3), np.float32)
    pts[0, :, :, 2] = 1.0
    pts[0, :3, :3, 2] = 0.8  # 9% foreground object sitting 5 cm above desk
    world, scale = metric_world_points(pts, p_cam, r_cam_cv, desk_z=0.0, desk_percentile=25.0)
    np.testing.assert_allclose(scale, 0.25, atol=1e-4)
    np.testing.assert_allclose(world[0, 5, 5, 2], 0.0, atol=1e-4)
    np.testing.assert_allclose(world[0, 1, 1, 2], 0.05, atol=1e-4)


def test_da3_pool_nearest_picks_foreground_patch_without_edge_smearing():
    from s2t_worker.vda.da3 import _pool_nearest

    # One 3x3 cell: 8 background patches at depth 1.0 (z=0.0, feat=0), 1 foreground patch at depth 0.7 (z=0.05, feat=1).
    pts = np.zeros((3, 3, 3), np.float32)
    depth = np.ones((3, 3), np.float32)
    conf = np.ones((3, 3), np.float32)
    feat = np.zeros((3, 3, 4), np.float32)
    pts[1, 2] = [0.2, 0.1, 0.05]
    depth[1, 2] = 0.7
    feat[1, 2] = 1.0
    pos, f_out, _, ok = _pool_nearest(pts, depth, conf, feat, 1, 1)
    assert ok.all()
    np.testing.assert_allclose(pos[0], [0.2, 0.1, 0.05])
    np.testing.assert_allclose(f_out[0], [1.0, 1.0, 1.0, 1.0])
