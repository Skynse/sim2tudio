"""Depth compositing: the simulated robot and objects over the real desk, pixel by pixel (the SplatSim
approach). Whichever surface is nearer the camera wins; where the splat is too faint to be a surface the
simulation (or the background) shows.

Everything here works on torch tensors on whatever device they live on: in the worker that is the GPU the
splat was rendered on, so a frame only crosses to the CPU once, as the finished image."""

from __future__ import annotations

from dataclasses import dataclass

import torch

#: Below this accumulated opacity a splat pixel isn't treated as a surface for depth testing.
SURFACE_ALPHA = 0.5
#: The default (the bundle's ``surface_snap`` sets it per splat): splat pixels within this distance (metres, along the surface normal) of a fitted static collider are taken
#: to be that surface. Scans put faint fog over plain surfaces like a desk top, and expected depth picks it up
#: the more obliquely it is seen: on the Ceramic Studio table, viewed from 35 degrees above, it reads 4-8 cm
#: high (correct when looking straight down), which hides a cube resting there. Real things standing taller
#: than this still occlude; flatter ones (a pen on the desk) can't hide simulated objects behind them.
SURFACE_SNAP = 0.08


def composite(
    sim_rgb: torch.Tensor,
    sim_depth: torch.Tensor,
    sim_hit: torch.Tensor,
    splat_rgb: torch.Tensor | None,
    splat_depth: torch.Tensor | None,
    splat_alpha: torch.Tensor | None,
) -> torch.Tensor:
    """Composites float RGB images (H, W, 3, in 0..1).

    ``sim_hit`` marks pixels where MuJoCo drew a geom; elsewhere its colour is ignored. ``splat_rgb`` is
    already over black, as gsplat renders it; with no splat the simulation shows over black.
    """
    if splat_rgb is None:
        return torch.where(sim_hit[..., None], sim_rgb, torch.zeros_like(sim_rgb))
    sim_wins = sim_hit & (sim_depth < splat_surface(splat_depth, splat_alpha))
    return torch.where(sim_wins[..., None], sim_rgb, splat_rgb)


def splat_surface(depth: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """The splat's depth where it is opaque enough to hide what's behind it, inf elsewhere."""
    return torch.where(alpha >= SURFACE_ALPHA, depth, torch.full_like(depth, torch.inf))


@dataclass
class Surfaces:
    """The static colliders as one camera sees them, ready for :func:`snap`: their depth (inf where there
    are none), how much a step in depth moves a point off them along their normal (``|ray . n|``), and where
    that normal can be trusted."""

    depth: torch.Tensor
    normal_factor: torch.Tensor
    ok: torch.Tensor


def surfaces(surface_depth: torch.Tensor, k) -> Surfaces:
    """Precomputes :class:`Surfaces` from the colliders' depth (along the optical axis) and the camera's
    pinhole matrix ``k``. Normals come from the depth's own gradients, so collider edges (where those are
    meaningless) are left out. Cache the result while the camera and colliders don't move."""
    h, w = surface_depth.shape
    dev = surface_depth.device
    v, u = torch.meshgrid(torch.arange(h, device=dev) + 0.5, torch.arange(w, device=dev) + 0.5, indexing="ij")
    rays = torch.stack([(u - float(k[0][2])) / float(k[0][0]), (v - float(k[1][2])) / float(k[1][1]), torch.ones_like(u)], -1)
    finite = torch.isfinite(surface_depth)
    depth0 = torch.where(finite, surface_depth, torch.zeros_like(surface_depth))
    points = rays * depth0[..., None]
    du = torch.gradient(points, dim=1)[0]
    dv = torch.gradient(points, dim=0)[0]
    normals = torch.linalg.cross(du, dv)
    length = torch.linalg.norm(normals, dim=-1)
    # A pixel needs finite neighbours on all sides for its normal to mean anything.
    interior = finite.clone()
    interior[1:, :] &= finite[:-1, :]
    interior[:-1, :] &= finite[1:, :]
    interior[:, 1:] &= finite[:, :-1]
    interior[:, :-1] &= finite[:, 1:]
    normals = normals / torch.where(length > 0, length, torch.ones_like(length))[..., None]
    factor = (rays * normals).sum(-1).abs()
    return Surfaces(depth=surface_depth, normal_factor=factor, ok=interior & (length > 0))


def snap(splat_depth: torch.Tensor, s: Surfaces, margin: float = SURFACE_SNAP) -> torch.Tensor:
    """``splat_depth`` with pixels near a fitted surface moved onto it."""
    offset = (splat_depth - torch.where(s.ok, s.depth, torch.zeros_like(s.depth))).abs() * s.normal_factor
    near = s.ok & (offset < margin)
    return torch.where(near, s.depth.to(splat_depth.dtype), splat_depth)


def snap_to_surfaces(splat_depth: torch.Tensor, surface_depth: torch.Tensor, k, margin: float = SURFACE_SNAP) -> torch.Tensor:
    """:func:`snap` against colliders seen at ``surface_depth``, without caching."""
    return snap(splat_depth, surfaces(surface_depth, k), margin)
