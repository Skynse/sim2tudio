# sim2tudio — agent guide

sim2tudio is a small, Isaac-Sim-like studio for sim-to-real robot learning with an SO-101 arm.

1. Import a Gaussian splat of a real desk.
2. Give it metric scale with reference rulers and level it.
3. Drop collision objects onto the real surfaces.
4. Place cameras (the wrist camera first).
5. Generate randomised demonstrations with scripted experts in MuJoCo.
6. Train VLAs (SmolVLA by default) locally with LeRobot.

An MCP server lets agents drive the open app (`s2t-mcp`, over the `s2t-api` control API). The full plan, with its
milestones, is in `software_requirements.md`.

## Layout

| Crate | Purpose |
| --- | --- |
| `crates/s2t-scene` | The scene document: entities, collision objects, cameras, rulers, splat erasers, undo history, ruler/level calibration math. No UI, GPU or physics dependency. |
| `crates/s2t-render` | Viewport rendering: splats on the GPU via wgpu-3dgs-viewer (offscreen texture shown by the UI), the orbit camera, picking (splat surface, colliders), wireframes, and the shaded mesh pass (robot links) layered over the splat. |
| `crates/s2t-sim` | Physics: compiles the scene into a MuJoCo model (the vendored robot MJCF plus colliders and cameras) with mujoco-rs, steps it, exports MJCF for the worker, and exposes geom poses and meshes for drawing. |
| `crates/s2t-jobs` | The bridge to the Python worker: writes render bundles (MJCF, splat and transform, cameras, optional sim state) and runs `s2t-worker` through uv. Also the recording rig (`rig`, kept in `~/.sim2tudio/record.json`; separate from scenes) and the record session protocol. |
| `crates/s2t-api` | The control API (`StudioApi`, `Extension`): what a running studio lets other code read and do. No transport. |
| `crates/s2t-mcp` | The MCP server over `StudioApi` (rmcp streamable HTTP on 127.0.0.1, bearer token in `~/.sim2tudio/mcp.json`) and the `sim2tudio mcp` stdio bridge. |
| `crates/s2t-ui` | The `sim2tudio` binary (eframe/egui 0.36 + egui_dock): theme, command table, panels. |

Robot models live in `assets/robots/<name>/` with their licence and source noted in a README there.
Household objects live in `assets/objects/`. `catalog.toml` is the curated list tasks draw from, and its README covers sources and attribution. The fetched Google Scanned Objects models go in `gso/`, which is gitignored; `s2t-worker objects fetch` gets them.

Planned crates:
- `s2t-assets` holds the importers.
- `s2t-tasks` will let the studio (and the MCP server) edit task specs. Today they are TOML files in `tasks/`
  that the worker reads (`s2t_worker.tasks`); the studio only passes their path.

`python/` is the worker, a uv project (`s2t_worker`).
- It renders policy views from bundles: MuJoCo composited over gsplat by depth.
- It generates demonstrations: task spec, scripted expert (mink IK), LeRobot dataset.
- It trains policies with LeRobot's own trainer (`s2t_worker.train`), and evaluates them in sim
  (`s2t_worker.evaluate`) on seeds from 100000, away from generation's.

Rules for the worker:
- Static colliders are in geom group 4, which cameras never render: the splat already shows those surfaces.
  Splat pixels within the splat's surface snap distance of them (8 cm by default; `Splat::surface_snap_m`) are
  snapped onto them, because scan fog over a plain desk otherwise hides
  objects resting on it at oblique views.
- `[render] engine = "rt"` draws the simulated things with SAPIEN's ray tracer (`raytrace.py`) instead of MuJoCo, lit only by a cube map rendered from the splat; MuJoCo stays the physics. SAPIEN's cube map is Y-up (`sapien_cube_slots` maps our Z-up faces), and its camera looks down local +X with +Z up. Static colliders are drawn as grey shadow catchers, never shown: their light ratio shades the splat.
- Shape tasks (`[shapes]` in a task spec) rebuild the object from the bundle's MJCF every episode (an `MjSpec`
  recompile, about 60 ms) and record `observation.environment_state` (`shapes.STATE_NAMES`) instead of video.
  The description is taken once, when the object has settled, as a detector would on the real arm.
- Grasping depends on the solver options `s2t_sim::build` sets: an elliptic cone, `impratio` 10 and noslip.
  Keep them when touching the compile.
- LeRobot is used through its public pieces only: `LeRobotDataset.create`, the `lerobot_train` command line,
  `make_pre_post_processors`, `get_policy_class` and `predict_action`. SmolVLA's pretrained camera slots are
  `camera1..3`; `train.camera_map` maps ours onto them, and the trained processors carry the map into evaluation.
- Runs leave records beside their output (`s2t_train.json` and `s2t_progress.jsonl` in a training run;
  `episodes.jsonl` and `summary.json` with evaluation videos) so `s2t_jobs::history` can list them later.
  The listing must still work without them.
- Recording on the real robot (`s2t_worker.record`) builds devices with LeRobot's factories
  (`make_robot_from_config`, `make_teleoperator_from_config`) and frames with its processors and
  `build_dataset_frame`, in a loop shaped like `lerobot_record.record_loop`. An adapter is a LeRobot plugin
  package, added to the worker's run with `uv run --with-editable`/`--with`; sim2tudio has no plugin API.
  Recording is independent of scenes and splats.
  The session takes commands as JSON lines on stdin, and `input()` calls (calibration) become `prompt`
  lines the studio answers.
- Library objects (`s2t_worker.objects`) are always used in their canonical frame: centred on the footprint at half height, with x along the long side. To the experts an object is then a box of its catalogued `size`. Collision pieces keep condim 3: condim 6 on mesh pieces made picks fail every time.
- Scene tasks (`[scene]`) attach their objects to the scene spec each episode, as `c#` and `i#` bodies, and recompile. They add a ground plane at z = 0 so nothing can sink through a thin desk collider.
  - Items taller than twice their short side tip over when set down, so they're left out (`scene.MAX_TALLNESS`).
  - Experts let go with the jaw tips above a container's rim.
  - An item's `grasp_rate` comes from a full pick-carry-place trial (`objects trials`), not a lift: short items can wedge in the jaws and lift fine, then never come out.
  - Before each step the expert searches grasps (`expert.candidate_grasps`) by playing the step in a copy of the simulation, and uses the first that meets the goal. If none does, `expert.refine_grasp` searches continuous grasps from the trials' graded scores. This relies on episodes being deterministic: the real step then goes as its trial did. Trials use search too, so `grasp_rate` is the searching expert's rate.
  - Determinism is bit-for-bit: a step is played at exactly the times its trial used (`k * dt`, not `t - start`). A last-bit difference in a waypoint time grows through contact into a different grasp.
- Generation screens seeds on several processes (`s2t_worker.parallel`, spawned, not forked) without rendering, then
  replays the successes rendered in the main process; episodes must stay deterministic per seed for that to hold.
  With `--live`, workers stream drawable geoms and body poses (`{"live": ...}` lines, format in `parallel.py`'s
  docs), mirrored by `s2t_jobs::Live` and `s2t_sim::LiveGrid`. Change both sides together.
- The vda policy (`s2t_worker.vda`) must see the same thing in sim and on the real arm:
  - Its perception takes only camera images, camera poses, the splat and the robot drawn at the arm's joints. Sim ground-truth depth, masks or object poses are never model inputs, only test references.
  - Foreground is never decided by comparing appearance with the splat render: the splat's look differs from the real camera's. The objectness probe (`vda/objectness.py`, weights beside it) decides it from DINO features; it is trained on sim renders with segmentation masks as labels only. Depth places foreground and rules out what lies behind the empty scene.
  - Tokens come from the wrist camera (`PerceptionConfig.token_cameras`): its pose follows the joints, while the front camera drifts between sessions and its monocular depth is wrong by decimetres at its grazing angle.
  - In-context vda (`vda/icl.py`) trains on pseudo-tasks (`vda/pseudo.py`), packed into memory-mapped arrays; keep pseudo-task programs relative to objects so a demonstration means the same in any layout. Pseudo-tasks are rendered both plainly and path-traced (`engine="rt"`), and the objectness probe trains on both.
  - `s2t-worker run` (`vda/real.py`) runs an in-context vda policy on the real arm. A person starts it and stays at the arm. `--dry` connects only the motor bus and cameras, so torque is never touched. Live runs use LeRobot's `max_relative_target` and a joint speed limit (the jaw is unlimited), refuse targets below the desk or out of reach, stop on frozen joint reads, and hold the arm until the person switches torque off. Demonstrations come from any LeRobot dataset, seen through the same perception.
  - `s2t-worker calibrate` (`calibrate.py`) fits the real cameras from a printed ChArUco board taped on the desk: the wrist lens and its mount on the gripper by hand-eye calibration, the front camera's pose from the same board. It only connects the motor bus and cameras, like `--dry`. `run --calibration` undistorts real frames onto the twin's ideal centred pinhole cameras, so perception sees the same geometry in sim and real.
    `calibrate auto` (`calibrate_auto.py`) moves the arm itself through poses planned on the twin (the board in view from 18 to 30 cm, every link 2 cm clear of the desk and itself, checked at every step) and saves a shot at each; a person starts it and watches. It stops and holds when a joint lags its command or the reads freeze. The hand-eye fit drops disagreeing shots by RANSAC; the SO-101's joint reads are good to about a degree.
  - Token positions and actions are relative to the gripper frame; nothing the network sees is in world coordinates except the gripper's height and which way is up.
  - `generate --vda` writes `vda/episode_NNNNNN.npz` beside the dataset (format in `vda/data.py`); a trained vda policy is a `pretrained_model` folder holding `vda.json` and `model.safetensors`.
- `sim.fix_clipping` sets every model's clipping planes in metres (2 mm to 30 m). MuJoCo scales them by the scene's extent, and a room-sized collider pushed the near plane 20 cm out, hiding the jaws from the wrist camera.
- Long worker runs are `s2t_jobs::Job`s. They report progress as JSON lines on stdout, logs go to stderr, and
  cancelling kills the whole process group.

## Commands

```sh
cargo run -p s2t-ui [scene.s2t.json]                      # the app (use --release with real splats: PLY parsing is slow in debug)
cargo test --workspace                                    # all tests
cargo clippy --workspace --all-targets -- -D warnings     # must be clean
cargo fmt --all
cd python && uv run pytest                                # worker tests (MuJoCo via EGL; gsplat tests need CUDA)
sim2tudio export scene.s2t.json out/ && uv run --project python s2t-worker render --bundle out/bundle.json --out-dir out/
uv run --project python s2t-worker generate --bundle out/bundle.json --task tasks/pick_cube.toml --out data/pick --episodes 50
uv run --project python s2t-worker train --dataset data/pick --out runs/pick --steps 20000
uv run --project python s2t-worker eval --bundle out/bundle.json --task tasks/pick_cube.toml --policy runs/pick --episodes 20 --videos evals/pick
S2T_TRACE=1 cargo run -p s2t-ui                           # log every command and its source to stderr
S2T_RUN=SimPlay,ViewTop S2T_SCREENSHOT=out.png cargo run -p s2t-ui   # run commands, save the window, quit
```

## Rules

- **Behaviour lives in UI-free crates.**
  - Crates other than `s2t-ui` have no UI dependency, and behaviour belongs there, unit tested.
  - Views call into those crates and keep logic out.
  - Don't write headless UI tests (simulated clicks or drags). If something needs testing, move its logic into a core crate and test it there.
- **Tests:**
  - Tests are inline, in a `#[cfg(test)] mod tests` in the file they test.
  - Fix a bug by first adding a test that fails without the fix.
- **Scene edits go through `Editor::edit`** (or `edit_coalescing` for drags) so they are undoable. Never mutate the scene directly from the UI.
- **Every action is a `Command`** in `crates/s2t-ui/src/commands/mod.rs`. Menus, toolbar and shortcuts read that table, and `commands/actions.rs::run` is the one place that does each thing. The API (`s2t-ui/src/api.rs`) calls the same `actions` functions; calls from other threads are queued and run on the UI thread at the start of a frame.
- **Colours come from tokens.** Views read `Tokens::get(ctx)` and never spell a hex value; colours live only in `ui/theme.rs`.
- **Icons use their own font family.** Use `theme::icon(glyph)`, or pass `(theme::icon(g), "label")` as button atoms. Never mix a Phosphor glyph into plain text: Inter has its own glyphs at those codepoints.
- **Documentation:**
  - Every file opens with a `//!` paragraph that says what the module is and why.
  - Public items get a `///` doc saying what they are for.
  - Comments are full sentences.
- **Errors and logging:**
  - Library crates use `thiserror` enums; there's no anyhow.
  - Logging uses `eprintln!("sim2tudio: ...")`, and the app also pushes user-facing lines to the Console with `App::log`.
- **Don't reinvent what a library does.** Look for a crate first: MuJoCo for physics and collision, wgpu-3dgs-viewer for splats, transform-gizmo for gizmos, parry3d for convex decomposition.
- **Dependencies are pinned in `[workspace.dependencies]`.** The UI stack stays on egui 0.36 until transform-gizmo-egui supports a newer egui; at 0.36, egui-wgpu, egui_dock 0.21 and wgpu-3dgs-viewer 0.8 all share wgpu 30.
- **Update `software_requirements.md` in the same change** that adds or finishes a feature.
- **Commit messages** are short, plain and imperative ("add ruler tool").

## Sim-to-real conventions

- Units are metres, kilograms and radians in data (degrees only in the UI). Z is up.
- The world origin is the robot base, which sits on the desk, so a levelled desk is `z = 0`.
- Cameras look down local -Z with +Y up, as in MuJoCo. A camera's entity name is its LeRobot key (`observation.images.<name>`), so it must match the real camera's name.
- MuJoCo models are true 1:1 scale (the SO-101 MJCF and its STLs are in metres, with no mesh scale). Never scale a robot entity; scale the splat to match the world instead.
- Splats are captured **without the robot arm**. A scanned arm would appear as a frozen ghost in every dataset frame. Metric scale comes from reference rulers. The robot base is placed by snapping to marks on the desk (tape or the mount) captured in the scan. `fit_similarity` (register a scanned arm to the model, then erase it) is optional, never the main workflow.
- Imported meshes need an explicit unit on import: CAD and STL exports are often in millimetres.
- gsplat compiles its CUDA kernels on first use (about 3 minutes, then cached). CUDA 13.2 rejects gcc 16, so the
  worker points nvcc at an installed `g++-15` unless `NVCC_PREPEND_FLAGS` is set.
- Splats are static backgrounds with no collision of their own; collision objects are fitted to them.
- Collision objects fold any scale into their dimensions (MuJoCo geoms can't be non-uniformly scaled); their entity scale stays at one.
- Rulers store their points in their target splat's local frame, so rescaling never invalidates them. Eraser
  volumes do the same (their transform is their pose in the splat), and one inside-test decides what they hide
  everywhere: `s2t_scene::hidden_mask`, mirrored by the worker's `erasers.py`. Change both together.
- MuJoCo is pinned to the same version on both sides: mujoco-rs `7.2.0+mj-3.17.0` and Python `mujoco==3.17.0`.
  mujoco-rs links MuJoCo statically (downloaded and hash-checked on the first build), so there's nothing to install.
- Editing never recompiles physics: the viewport draws the robot from a robot-only model under the robot entity's
  transform. Play compiles the whole scene; Reset recompiles it so edits made meanwhile take effect.
