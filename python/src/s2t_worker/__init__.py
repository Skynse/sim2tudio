"""sim2tudio's worker: renders what the policy sees, a MuJoCo render of the robot and objects composited by
depth over a gsplat render of the real desk. Later it also runs scripted experts, writes LeRobot datasets
and trains. The studio talks to it through bundle files (see ``bundle.py``)."""
