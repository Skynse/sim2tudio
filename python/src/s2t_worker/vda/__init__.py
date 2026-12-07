"""The vision-demo-action policy (``vda``): a closed-loop policy that sees the scene as a few object tokens in a
3D grid, positioned relative to the gripper, and acts in the gripper's own frame, so the same skill works
wherever the objects are.

Per control step:

1. Frozen encoders (``encoders``) turn each camera image into patch features and relative depth.
2. ``perception`` aligns that depth to the splat's depth of the empty scene from the same camera pose, and
   marks as foreground the patches that differ from that empty scene (and aren't the arm).
3. Foreground patches are lifted into a voxel grid over the workspace; the strongest voxels become the object
   tokens, and the rest of the room is pooled into a few context tokens.
4. ``model`` (a small transformer with a flow-matching head) reads the tokens, their offsets in the gripper's
   frame, the jaw state and the instruction's embedding, and outputs a chunk of gripper pose changes in the
   gripper's frame. ``kinematics`` turns those into joint targets with the same IK in sim and on the real arm.

Sim ground-truth depth and masks are never model inputs, only test references: the same pipeline runs on
rendered and real images."""
