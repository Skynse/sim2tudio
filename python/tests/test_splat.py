import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("gsplat needs CUDA", allow_module_level=True)

from s2t_worker.bundle import SplatRef  # noqa: E402
from s2t_worker.cameras import intrinsics, view_from_mujoco  # noqa: E402
from s2t_worker.splat import SplatRenderer  # noqa: E402

C0 = 0.28209479177387814  # SH degree-0 constant


def blob(colour):
    """One big opaque Gaussian at the origin of its own frame."""
    return {
        "means": np.zeros((1, 3), np.float32),
        "quats": np.array([[1, 0, 0, 0]], np.float32),
        "log_scales": np.log(np.full((1, 3), 0.05, np.float32)),
        "opacity_logits": np.array([8.0], np.float32),
        "sh": ((np.array(colour, np.float32) - 0.5) / C0)[None, None, :],
    }


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_a_placed_gaussian_renders_where_and_as_far_as_the_world_says(scale):
    ref = SplatRef(path=None, translation=(0.0, 0.0, 0.2), rotation_xyzw=(0, 0, 0, 1), scale=scale)
    r = SplatRenderer(ref, gaussians=blob([0.9, 0.2, 0.1]))
    view = view_from_mujoco([0, 0, 1.2], np.eye(3))  # 1 m above the blob
    f = r.render(view, intrinsics(60, 64, 48), 64, 48)
    f = type(f)(**{k: v.cpu().numpy() for k, v in vars(f).items()})
    assert f.alpha[24, 32] > 0.9
    assert np.allclose(f.rgb[24, 32], [0.9, 0.2, 0.1], atol=0.05)
    assert np.isclose(f.depth[24, 32], 1.0, atol=0.05 * scale)
    assert f.alpha[0, 0] < 0.05


def test_erased_gaussians_are_left_out_of_renders():
    from s2t_worker.erasers import EraserRef

    two = {k: np.concatenate([v, v]) for k, v in blob([0.9, 0.2, 0.1]).items()}
    two["means"][1] = [0.5, 0.0, 0.0]  # a second blob off to the side
    sphere = EraserRef((0, 0, 0), (0, 0, 0, 1), {"type": "sphere", "radius": 0.1}, "erase")
    ref = SplatRef(path=None, translation=(0.0, 0.0, 0.2), rotation_xyzw=(0, 0, 0, 1), scale=1.0, erasers=(sphere,))
    r = SplatRenderer(ref, gaussians=two)
    assert r.count == 1
    f = r.render(view_from_mujoco([0, 0, 1.2], np.eye(3)), intrinsics(60, 64, 48), 64, 48)
    assert float(f.alpha[24, 32]) < 0.05  # the erased blob straight below is gone
