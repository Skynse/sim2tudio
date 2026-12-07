# sim2tudio

A small studio for sim-to-real robot learning. Scan your desk as a Gaussian splat, give it real-world scale,
drop collision objects onto the real surfaces, place cameras, and train vision-language-action policies for
an SO-101 arm on as many tasks as you can describe. It's an Isaac Sim for one desk and one GPU.

**Status:** early but end to end: splat import and calibration, MuJoCo, data generation, training, evaluation, and
an MCP server so agents can drive the open studio. See `software_requirements.md` for where each feature stands.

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
- **Skills for objects never seen (shape tasks):** a task with a `[shapes]` section turns its object into a new
  random box, upright cylinder or lying cylinder every episode (random size, mass and friction) and records it
  as nine numbers instead of camera images: where it is, its footprint's length and width, its height, which way
  its long side points, and where it should go (`observation.environment_state`; see `s2t_worker.shapes`).
  A policy trained on that (ACT, which the trainer runs with settings suited to camera-less data: a higher
  learning rate, no VAE, batch 128) applies to any real object a detector can
  measure the same way. `tasks/pick_place_shapes.toml` is the example; it generates about 2 episodes a second
  with no GPU, keeping roughly half (round objects often slip out of a top-down grip in MuJoCo).
- **Train a policy (Jobs tab):** pick a dataset; SmolVLA (fine-tuned from `lerobot/smolvla_base`) or ACT trains on
  this machine's GPU with LeRobot's own trainer, and the loss is plotted as it goes. Runs go to `runs/` next to the
  scene. Nothing is uploaded. SmolVLA at batch 8 needs about 7 GB and does about 2 steps a second on an RTX 3060.
  The worker also trains pi0.5 (`--policy pi05`, from `lerobot/pi05_base` in bf16), which needs a large GPU
  (batch 32 on an 80 GB card), so it runs on a rented machine: `s2t-worker train ... --policy pi05` there.
- **Evaluate a policy (Jobs tab):** pick a training run and a task. The policy drives the arm in randomised
  episodes it hasn't seen, rendered as in the dataset; the tab reports the success rate and `evals/` gets a video
  per episode.
- **Look back at results (Jobs tab):** datasets, training runs (with their loss curves) and evaluations (with
  each episode's video, one click to play) beside the scene are listed however they were started, including
  from a shell. *Show Results From Folder…* lists another folder's.
- **Record real demonstrations (Record tab):** teleoperate the real arm and record episodes as a LeRobot
  dataset, with the cameras' live feeds in front of you. It's separate from the scene: no splat is involved.
  1. Under *Setup*, choose the robot (`so101_follower` by default) and teleoperator, each with its port and the id
     LeRobot keeps its calibration under, and add the cameras. *Find devices* fills the lists with what's plugged
     in, by stable `/dev/serial/by-id` and `/dev/v4l/by-id` paths. A camera's name is its dataset key; use the
     sim camera's name (`wrist`, `front`) to train alongside generated data. The setup is kept in
     `~/.sim2tudio/record.json`.
  2. *Connect*. Calibration steps and "press ENTER" prompts appear in a window in the studio.
  3. Type the instruction, then → starts an episode and → again saves it; ← throws it away. Episodes go into
     `<folder>/<dataset>` (`~/sim2tudio-datasets/teleop` by default), and recording into a dataset that exists
     adds to it. Train on it from the Jobs tab.

  **Adapters:** any leader, follower or camera written as a LeRobot plugin package (`lerobot_robot_*`,
  `lerobot_teleoperator_*`, `lerobot_camera_*`) works. Add its folder (or a pip requirement) under *Adapters*;
  the worker runs with it, and its device types appear in the lists. sim2tudio has no plugin API of its own.
- **Simulate:** Space plays and pauses MuJoCo physics; Reset restarts from the scene as it is now; Stop goes back
  to editing. Select the robot while playing to drive its joints from the Inspector.
- **Add:** colliders and cameras from the toolbar or the Add menu.
- **Clean up a splat:** drop eraser volumes (box, sphere, cylinder, or a plane that cuts away everything below
  it) over clutter, cables or hands, and fit them with the gizmo (W, E, R). A *Keep Box* crops instead: only what's
  inside survives, which cuts away the room around the desk. Erasers ride with the splat through scaling and
  levelling, picking ignores what they hide, and dataset renders leave it out too. The splat file is never changed.
- **Calibrate a splat:**
  1. Import it.
  2. With the ruler (M), click both ends of something you've measured and type the real length in the Inspector. Add a few rulers; the Inspector shows how far each one disagrees.
  3. Apply the scale.
  4. With level (L), click three or more points on the desk top and press **Level + desk collider**.

## License

MIT OR Apache-2.0. Inter is bundled under the SIL Open Font License (`assets/fonts/Inter-LICENSE.txt`).

## Agents (MCP)

While the studio is open it serves MCP on `http://127.0.0.1:47341/mcp` (`S2T_MCP_PORT` changes the port, `S2T_MCP=0`
turns it off), with a bearer token written to `~/.sim2tudio/mcp.json`. Clients that only start stdio servers use the
bridge, which never opens a window:

```sh
claude mcp add sim2tudio -- /path/to/target/release/sim2tudio mcp
```

Agents see what the window shows and edit through its undo history; the status bar's light shows when one is working.
Keep the window visible while an agent works: on Wayland a minimised or hidden window stops running, so requests
wait until it is shown again. Jobs already running (generation, training) carry on regardless.
