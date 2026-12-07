"""Downloads Google Scanned Objects in MuJoCo form (``kevinzakka/mujoco_scanned_objects``, pinned to one
commit) into ``assets/objects/gso``. The meshes and textures are CC BY 4.0 (Google Research) and the MJCF files
MIT; ``assets/objects/README.md`` carries the attribution. The folder is gitignored: it's about 1 GB."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from . import LIBRARY

REPO = "https://github.com/kevinzakka/mujoco_scanned_objects.git"
#: The commit fetched, so every machine gets the same models.
COMMIT = "6ff8d275cebfd5b47e49685e3cfbe64b20e49a3c"


def models_dir(library: Path = LIBRARY) -> Path:
    """Where the fetched models are: one folder per object, each with ``model.xml``."""
    return library / "gso" / "models"


def fetch(library: Path = LIBRARY) -> Path:
    """Clones the pinned commit into ``<library>/gso`` unless it's already there. Returns the models folder."""
    target = library / "gso"
    if (target / ".git").exists():
        head = subprocess.run(["git", "-C", str(target), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        if head == COMMIT:
            return models_dir(library)
        raise RuntimeError(f"{target} holds commit {head}, not {COMMIT}; move it aside and fetch again")
    target.mkdir(parents=True, exist_ok=True)
    run = lambda *a: subprocess.run(["git", "-C", str(target), *a], check=True, stdout=sys.stderr)  # noqa: E731
    run("init", "-q")
    run("remote", "add", "origin", REPO)
    run("fetch", "-q", "--depth", "1", "origin", COMMIT)
    run("checkout", "-q", "FETCH_HEAD")
    return models_dir(library)
