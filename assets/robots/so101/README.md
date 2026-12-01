# SO-101 model

The MuJoCo model of TheRobotStudio's SO-101 follower arm. It is true 1:1 scale: the STLs are in metres
and there's no mesh scale.

- **Source:** `models/so101/so101_new_calib.xml` from [pick-101](https://github.com/ggand0/pick-101)
  (MIT, `LICENSE-pick-101.txt`). That model was generated with onshape-to-robot from
  [SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache-2.0).
- **Change:** the built-in `wrist_cam` is removed. The scene's link-mounted `wrist` camera has the same
  pose and field of view, and it's added to the `gripper` body when the scene is built.
