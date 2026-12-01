import numpy as np
import torch

from s2t_worker.composite import composite


def frame(value, shape=(2, 2)):
    return torch.full((*shape, 3), value, dtype=torch.float32)


def t(a):
    return torch.as_tensor(np.asarray(a))


def test_the_nearer_surface_wins():
    sim_depth = t([[0.5, 2.0], [0.5, 0.5]])
    sim_hit = t([[True, True], [False, True]])
    splat_depth = torch.ones((2, 2), dtype=torch.float64)
    alpha = t([[1.0, 1.0], [1.0, 0.1]])
    out = composite(frame(1.0), sim_depth, sim_hit, frame(0.25), splat_depth, alpha)
    # In front of the desk: robot. Behind it: desk. No geom: desk. Faint splat: robot.
    assert out[0, 0, 0] == 1.0
    assert out[0, 1, 0] == 0.25
    assert out[1, 0, 0] == 0.25
    assert out[1, 1, 0] == 1.0


def test_without_a_splat_the_sim_shows_over_black():
    hit = t([[True, False], [False, False]])
    out = composite(frame(0.8), torch.zeros((2, 2)), hit, None, None, None)
    assert out[0, 0, 0] == np.float32(0.8) and out[0, 1].sum() == 0


def plane_depth(normal, distance, k, shape):
    """Depth along the optical axis of the plane n·x = d, as seen through pinhole ``k``."""
    h, w = shape
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    rays = np.stack([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones_like(u)], axis=-1)
    return distance / (rays @ normal)


def test_a_fuzzy_table_seen_edge_on_snaps_onto_its_collider():
    from s2t_worker.cameras import intrinsics
    from s2t_worker.composite import snap_to_surfaces

    shape = (40, 60)
    k = intrinsics(60, shape[1], shape[0])
    # A table 30 cm below the camera seen at a grazing angle (OpenCV axes: +y is down, +z forward).
    n = np.array([0.0, 1.0, 0.12])
    n /= np.linalg.norm(n)
    table = plane_depth(n, 0.3, k, shape)
    lower = table.copy()
    lower[: shape[0] // 2] = np.inf  # the table only fills the lower half of the image
    fuzzy = plane_depth(n, 0.3 - 0.05, k, shape)  # the splat's surface, 5 cm proud of the real one
    mug = plane_depth(n, 0.3 - 0.12, k, shape)  # something real standing 12 cm tall
    rows = slice(shape[0] // 2 + 2, -2)
    # Edge-on, 5 cm of fog is more than twice that in depth: plenty to hide a resting cube.
    assert np.median(table[rows] - fuzzy[rows]) > 0.1
    snapped = snap_to_surfaces(t(fuzzy), t(lower), k).numpy()
    assert np.allclose(snapped[rows], table[rows])
    assert np.allclose(snap_to_surfaces(t(mug), t(lower), k).numpy()[rows], mug[rows])
    # Above the table there's no collider, so the splat keeps its own depth.
    assert np.array_equal(snapped[: shape[0] // 2], fuzzy[: shape[0] // 2])
