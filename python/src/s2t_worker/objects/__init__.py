"""The object library: real household objects (Google Scanned Objects, in MuJoCo form) and objects made from
pictures with Modly, kept in ``assets/objects``. ``fetch`` downloads the scanned bank, ``survey`` measures every
model in sim (rest pose, size, whether it's a container, which grasps hold it), and ``catalog`` is the curated
list tasks draw their objects from."""

from pathlib import Path

#: The library's folder in the project.
LIBRARY = Path(__file__).resolve().parents[4] / "assets" / "objects"
