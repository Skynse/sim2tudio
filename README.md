# sim2tudio

A small studio for sim-to-real robot learning. Scan your desk as a Gaussian splat, give it real-world scale,
drop collision objects onto the real surfaces, place cameras, and train vision-language-action policies for
an SO-101 arm on as many tasks as you can describe. It's an Isaac Sim for one desk and one GPU.

**Status:** early. The editor works: themed docked UI, collision objects, gizmos, undo, save/load, and the
ruler and level calibration. Splat rendering, MuJoCo, data generation, training and the MCP server are next.
See `software_requirements.md` for where each feature stands.

## Build

```sh
cargo run -p s2t-ui --release
```

Requires Rust 1.97 (pinned in `rust-toolchain.toml`) and a Vulkan-capable GPU.

## Using it

- **Navigate (Blender-style):**
  - Middle-drag orbits with no clamp; Shift+middle pans; Ctrl+middle or scroll zooms.
  - Alt+left-drag does the same for touchpads.
  - 1 / 3 / 7 give front / right / top views (Ctrl for the opposite side); 9 flips to the other side.
  - `.` or F frames the selection; Home frames everything.
  - Click the axis balls in the viewport corner to snap to that side.
- **Tools:** Q select, W move, E rotate, R scale, M ruler, L level, B place robot.
- **Place the robot (B):** click a desk corner, a point further along one edge, and any point on the desk. Then type
  the base's offsets from that corner and edge in millimetres, and its heading. The scene moves so the base is the
  world origin.
- **Camera previews (C):** each camera's view, the splat with the robot over it, in the viewport corner.
- **Policy view (P):** the Python worker renders every camera as MuJoCo composited over gsplat by depth, which
  is what datasets will contain. It uses the running simulation's state if one is running. Needs uv, and CUDA
  for the splat; the first run compiles gsplat (a few minutes).
- **Generate demonstrations (Jobs tab):** pick a task spec and the number of episodes. A scripted expert
  performs randomised episodes in MuJoCo; the successful ones are rendered from every camera, as the Policy View
  shows, and written as a LeRobot dataset in `datasets/<task>` next to the scene. Task specs are TOML files.
  `tasks/pick_cube.toml` and `tasks/place_cube.toml` are examples; they need a dynamic collider named `cube`.
  Joint state and actions use LeRobot's SO-101 units (degrees, gripper 0-100), and the camera names are the
  dataset keys.
- **Simulate:** Space plays and pauses MuJoCo physics; Reset restarts from the scene as it is now; Stop goes back
  to editing. Select the robot while playing to drive its joints from the Inspector.
- **Add:** colliders and cameras from the toolbar or the Add menu.
- **Calibrate a splat:**
  1. Import it.
  2. With the ruler (M), click both ends of something you've measured and type the real length in the Inspector. Add a few rulers; the Inspector shows how far each one disagrees.
  3. Apply the scale.
  4. With level (L), click three or more points on the desk top and press **Level + desk collider**.

## License

MIT OR Apache-2.0. Inter is bundled under the SIL Open Font License (`assets/fonts/Inter-LICENSE.txt`).
