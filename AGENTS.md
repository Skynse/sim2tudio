# sim2tudio — agent guide

sim2tudio is a small, Isaac-Sim-like studio for sim-to-real robot learning with an SO-101 arm.

1. Import a Gaussian splat of a real desk.
2. Give it metric scale with reference rulers and level it.
3. Drop collision objects onto the real surfaces.
4. Place cameras (the wrist camera first).
5. Generate randomised demonstrations with scripted experts in MuJoCo.
6. Train VLAs (SmolVLA by default) locally with LeRobot.

An MCP server will let agents drive the whole app. The full plan, with its milestones, is in
`software_requirements.md`.

## Layout

| Crate | Purpose |
| --- | --- |
| `crates/s2t-scene` | The scene document: entities, collision objects, cameras, rulers, undo history, ruler/level calibration math. No UI, GPU or physics dependency. |
| `crates/s2t-render` | Viewport rendering: splats on the GPU via wgpu-3dgs-viewer (offscreen texture shown by the UI), the orbit camera, picking (splat surface, colliders), wireframes, and the shaded mesh pass (robot links) layered over the splat. |
| `crates/s2t-sim` | Physics: compiles the scene into a MuJoCo model (the vendored robot MJCF plus colliders and cameras) with mujoco-rs, steps it, exports MJCF for the worker, and exposes geom poses and meshes for drawing. |
| `crates/s2t-jobs` | The bridge to the Python worker: writes render bundles (MJCF, splat and transform, cameras, optional sim state) and runs `s2t-worker` through uv. |
| `crates/s2t-ui` | The `sim2tudio` binary (eframe/egui 0.36 + egui_dock): theme, command table, panels. |

Robot models live in `assets/robots/<name>/` with their licence and source noted in a README there.

Planned crates:
- `s2t-assets` holds the importers.
- `s2t-tasks` will let the studio (and the MCP server) edit task specs. Today they are TOML files in `tasks/`
  that the worker reads (`s2t_worker.tasks`); the studio only passes their path.
- `s2t-api` and `s2t-mcp` provide the control API and its MCP server, following the `~/projects/fig` pattern.

`python/` is the worker, a uv project (`s2t_worker`).
- It renders policy views from bundles: MuJoCo composited over gsplat by depth.
- It generates demonstrations: task spec, scripted expert (mink IK), LeRobot dataset.
- Training and evaluation come next.

Rules for the worker:
- Static colliders are in geom group 4, which cameras never render: the splat already shows those surfaces.
  Splat pixels within 8 cm of them are snapped onto them, because scan fog over a plain desk otherwise hides
  objects resting on it at oblique views.
- Grasping depends on the solver options `s2t_sim::build` sets: an elliptic cone, `impratio` 10 and noslip.
  Keep them when touching the compile.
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
- **Every action is a `Command`** in `crates/s2t-ui/src/commands/mod.rs`. Menus, toolbar and shortcuts read that table, and `commands/actions.rs::run` is the one place that does each thing. The MCP server will call the same functions.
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
- Rulers store their points in their target splat's local frame, so rescaling never invalidates them.
- MuJoCo is pinned to the same version on both sides: mujoco-rs `7.2.0+mj-3.17.0` and Python `mujoco==3.17.0`.
  mujoco-rs links MuJoCo statically (downloaded and hash-checked on the first build), so there's nothing to install.
- Editing never recompiles physics: the viewport draws the robot from a robot-only model under the robot entity's
  transform. Play compiles the whole scene; Reset recompiles it so edits made meanwhile take effect.
