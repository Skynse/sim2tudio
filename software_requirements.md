# Requirements

Status: `X` done, `O` in progress, `-` not started.

| ID | Requirement | Status |
| --- | --- | --- |
| FR-001 | Cargo workspace, AGENTS.md, themed docked egui app (outliner, viewport, inspector, console) | X |
| FR-002 | Scene document with entities, save/load (JSON) and undo/redo for every edit | X |
| FR-003 | Add collision objects (box, sphere, capsule, cylinder, plane); static or dynamic with mass, friction, colour | X |
| FR-004 | Move/rotate/scale gizmo; collider scaling folds into shape dimensions | X |
| FR-005 | Reference ruler: two points on the splat plus a typed real length; least-squares scale with per-ruler residuals | X |
| FR-006 | Level tool: fit a plane to desk points, make it `z = 0`, optionally add a matching desk collider | X |
| FR-007 | Import and render a Gaussian splat (.ply/.spz) in the viewport with wgpu-3dgs-viewer, depth-composited with meshes | O (renders the first visible splat, background-loaded and auto-framed; meshes layer over it, since splats have no depth to test against) |
| FR-008 | Pick points on the splat surface | X (CPU, against opaque Gaussian centres, ignoring floaters) |
| FR-009 | Compile the scene to MJCF and run it with mujoco-rs (play/pause/reset, SO-101 meshes in the viewport) | X (`s2t-sim`: MjSpec from the vendored SO-101 plus colliders and cameras, `export_xml` for the worker; shaded robot meshes; joint sliders while playing) |
| FR-010 | Import meshes (glTF/OBJ/STL) with a unit choice (m/cm/mm) and convex-hull or VHACD collision | - |
| FR-011 | Cameras: link-mounted wrist camera on the simulated gripper, preview tiles, LeRobot key names | X (link-mounted cameras follow the real link pose; preview tiles of every camera, C) |
| FR-012 | Python worker (uv): MuJoCo + gsplat depth-composited rendering, "policy view" preview | X (`s2t-jobs` bundles, `sim2tudio export`, `s2t-worker render`, Policy View tab, P) |
| FR-013 | Task specs (TOML): instruction templates, objects, randomisation, success predicate, expert | O (`tasks/*.toml` read by the worker: template with {color}/{target}, object pose and yaw ranges, colours, target regions, lifted/placed checks; no in-app editor yet) |
| FR-014 | Scripted experts (mink IK) generating multi-task LeRobotDataset v3 | O (pick and pick-place experts, `s2t-worker generate`, Jobs tab with progress and cancel; one task per dataset so far) |
| FR-015 | Local training (SmolVLA default, ACT) and sim evaluation with per-task success | - |
| FR-016 | MCP server (rmcp, streamable HTTP plus a stdio bridge) over a `StudioApi` trait | - |
| FR-017 | Documented real-robot deploy via `lerobot-record --policy.path` | - |
| FR-018 | Optional: register a splat that contains the arm to the true-scale model (match 3+ points), then erase the arm | O (`fit_similarity` done; low priority) |
| FR-019 | Splat eraser: box-select Gaussians and delete them (clutter, cables, hands, a scanned arm), non-destructively stored in the scene | - |
| FR-020 | Place the robot base by measured offsets from a desk corner and edge picked on the splat (or by snapping to footprint marks) | X (Place Robot tool, B: corner, edge, inside point, then mm offsets and heading; the world is re-anchored so the base is the origin) |
