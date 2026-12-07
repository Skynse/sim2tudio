"""Ray-traced policy views: SAPIEN's path tracer (Vulkan, OptiX or OIDN denoising) draws the simulated robot
and objects in place of MuJoCo's OpenGL renderer, which lights everything with one headlight and no shadows
and turns colours grey.

The light comes from the room itself: a cube map rendered from the splat at the middle of the workspace
(:func:`cube_faces`) is the scene's only light, so the simulated things take the real room's colour and
brightness. The static colliders, fitted to the real surfaces the splat shows, are drawn too, as grey
catchers. A second scene holds only them, and the ratio of the two renders on those surfaces is the shading
the simulated things cast there (:attr:`RtFrame.shade`), to multiply onto the splat. Without a splat a plain
sky and a sun light the scene.

MuJoCo stays the physics; each frame the geoms' poses are copied in. A new compiled model (scene tasks make
one every episode) rebuilds both scenes."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .cameras import view_from_mujoco
from .sim import HIDDEN_GROUP

#: The renderers a task can pick in ``[render] engine``.
ENGINES = ("mujoco", "rt")
#: Denoisers SAPIEN offers: OptiX (NVIDIA driver), Intel's OpenImageDenoise, or none.
DENOISERS = ("optix", "oidn", "none")

#: How far each light path bounces.
PATH_DEPTH = 6
#: The cube map's face size, pixels. The room only lights the scene, so it can be coarse.
CUBE_SIZE = 256
#: Height above the desk tops of the point the room is seen from, metres.
ENV_HEIGHT = 0.15
#: Where the room is seen from when the scene has no static colliders.
DEFAULT_ENV_POINT = (0.25, 0.0, 0.15)
#: The catchers' surface: mid grey, matte.
CATCHER_RGBA = (0.5, 0.5, 0.5, 1.0)
#: The thickness given to a plane collider, which SAPIEN draws as a box, metres.
PLANE_HALF = (2.0, 2.0, 0.001)

_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
# SAPIEN's camera looks down its local +X with +Z up; OpenCV's looks down +Z with +Y down.
_CV_TO_SAPIEN = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=np.float64)
# SAPIEN's cylinders and capsules lie along their local X; MuJoCo's along Z.
_X_TO_Z = (np.sqrt(0.5), 0.0, -np.sqrt(0.5), 0.0)


@dataclass(frozen=True)
class RenderOptions:
    """A task's ``[render]`` section: which renderer draws the simulated things, and for the ray tracer, how
    many light paths per pixel and which denoiser."""

    engine: str = "mujoco"
    spp: int = 16
    denoiser: str = "optix"


def parse_options(raw: dict) -> RenderOptions:
    """Checks and reads a ``[render]`` section."""
    engine = raw.get("engine", "mujoco")
    if engine not in ENGINES:
        raise ValueError(f"render.engine must be one of {ENGINES}; got {engine!r}")
    spp = int(raw.get("spp", 16))
    if spp < 1:
        raise ValueError("render.spp must be at least 1")
    denoiser = raw.get("denoiser", "optix")
    if denoiser not in DENOISERS:
        raise ValueError(f"render.denoiser must be one of {DENOISERS}; got {denoiser!r}")
    return RenderOptions(engine=engine, spp=spp, denoiser=denoiser)


@dataclass
class RtFrame:
    """One camera's ray-traced view."""

    #: Colour (H, W, 3), linear-ish floats from SAPIEN, before any exposure matching.
    rgb: np.ndarray
    #: Depth along the optical axis, metres; inf where nothing was hit.
    depth: np.ndarray
    #: Where a simulated thing (not a static collider) is nearest.
    hit: np.ndarray
    #: Where a static collider is nearest.
    surface: np.ndarray
    #: Light on the static colliders with the simulated things there, over without them; 1 elsewhere.
    shade: np.ndarray
    #: The static colliders alone, lit by the room (H, W, 3), and where they show; for exposure matching.
    bare: np.ndarray
    bare_surface: np.ndarray


def env_point(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Where the room is seen from: above the middle of the static box colliders' tops (the desk)."""
    tops = [
        (*data.geom_xpos[i][:2], data.geom_xpos[i][2] + model.geom_size[i][2])
        for i in range(model.ngeom)
        if model.geom_group[i] == HIDDEN_GROUP and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX
    ]
    if not tops:
        return np.array(DEFAULT_ENV_POINT)
    p = np.mean(tops, axis=0)
    return np.array([p[0], p[1], p[2] + ENV_HEIGHT])


def cube_faces(splat, point, size: int = CUBE_SIZE) -> dict[str, np.ndarray]:
    """Six 90-degree splat renders from ``point`` (world), named by the world axis each looks along, as
    uint8 images. Side faces have +Z up. Holes in the scan take their face's mean colour."""
    from .cameras import intrinsics

    point = np.asarray(point, dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0])
    dirs = {
        "px": ([1, 0, 0], -up),
        "nx": ([-1, 0, 0], -up),
        "py": ([0, 1, 0], -up),
        "ny": ([0, -1, 0], -up),
        "pz": ([0, 0, 1], np.array([0.0, -1.0, 0.0])),
        "nz": ([0, 0, -1], np.array([0.0, 1.0, 0.0])),
    }
    k = intrinsics(90.0, size, size)
    faces = {}
    for name, (fwd, down) in dirs.items():
        f = np.array(fwd, dtype=np.float64)
        d = down - f * (down @ f)
        d /= np.linalg.norm(d)
        r = np.stack([np.cross(d, f), d, f], axis=1)
        view = np.eye(4)
        view[:3, :3] = r.T
        view[:3, 3] = -r.T @ point
        s = splat.render(view, k, size, size)
        rgb = s.rgb.float().cpu().numpy()
        a = s.alpha.float().cpu().numpy()[..., None]
        fill = (rgb.sum((0, 1)) / max(float(a.sum()), 1.0)).clip(0, 1)
        faces[name] = ((rgb + (1 - a) * fill).clip(0, 1) * 255).round().astype(np.uint8)
    return faces


def sapien_cube_slots(faces: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """``faces`` (from :func:`cube_faces`) in the slots SAPIEN's cube map reads, keyed by slot. SAPIEN's
    cube map is Y-up: world +Y goes in its ``pz`` slot and +Z in ``py``, and the up and down faces are turned
    half a turn. Found by rendering a labelled cube map."""
    return {
        "px": faces["px"],
        "nx": faces["nx"],
        "py": np.rot90(faces["pz"], 2),
        "ny": np.rot90(faces["nz"], 2),
        "pz": faces["py"],
        "nz": faces["ny"],
    }


def _quat(mat9) -> list[float]:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(mat9, dtype=np.float64).reshape(9))
    return q.tolist()


class RayTracer:
    """Ray-traces MuJoCo states. ``env_faces`` (from :func:`cube_faces`) light the scene; None uses a plain sky."""

    def __init__(self, options: RenderOptions, env_faces: dict[str, np.ndarray] | None = None):
        import sapien

        self._sapien = sapien
        sapien.render.set_camera_shader_dir("rt")
        sapien.render.set_ray_tracing_samples_per_pixel(options.spp)
        sapien.render.set_ray_tracing_path_depth(PATH_DEPTH)
        sapien.render.set_ray_tracing_denoiser(options.denoiser)
        self.options = options
        self._cubemap = None
        if env_faces is not None:
            from PIL import Image

            self._env_dir = tempfile.TemporaryDirectory(prefix="s2t_env_")
            slots = sapien_cube_slots(env_faces)
            paths = []
            for slot in ("px", "nx", "py", "ny", "pz", "nz"):
                p = Path(self._env_dir.name) / f"{slot}.png"
                Image.fromarray(np.ascontiguousarray(slots[slot])).save(p)
                paths.append(str(p))
            self._cubemap = sapien.render.RenderCubemap(*paths)
        self._model = None
        self._full = self._bare = None
        # Per scene: the entity drawn for each MuJoCo geom, and the per-scene ids of the static colliders.
        self._entities: dict[str, list[tuple[int, object]]] = {}
        self._catchers: dict[str, set[int]] = {}
        self._cameras: dict[tuple[str, str, int, int], object] = {}
        # The bare scene's last picture per camera, reused while the camera and the colliders stay put.
        self._bare_cache: dict[tuple[str, int, int], tuple[bytes, tuple]] = {}

    def _lights(self, scene):
        if self._cubemap is not None:
            scene.set_ambient_light([0.0, 0.0, 0.0])
            scene.set_environment_map(self._cubemap)
        else:
            scene.set_ambient_light([0.3, 0.3, 0.3])
            scene.add_directional_light([0.2, 0.25, -1.0], [2.0, 2.0, 2.0], shadow=True)

    def _material(self, m: mujoco.MjModel, g: int, textures: dict):
        sapien = self._sapien
        mat = sapien.render.RenderMaterial()
        mat.roughness = 0.6
        mat.metallic = 0.0
        mid = m.geom_matid[g]
        rgba = m.mat_rgba[mid] if mid >= 0 else m.geom_rgba[g]
        mat.base_color = [float(c) for c in rgba]
        if mid >= 0:
            tid = m.mat_texid[mid, int(mujoco.mjtTextureRole.mjTEXROLE_RGB)]
            if tid >= 0 and m.tex_type[tid] == mujoco.mjtTexture.mjTEXTURE_2D:
                if tid not in textures:
                    w, h, c = m.tex_width[tid], m.tex_height[tid], m.tex_nchannel[tid]
                    a = m.tex_data[m.tex_adr[tid] : m.tex_adr[tid] + w * h * c].reshape(h, w, c)
                    rgb = a[..., :3] if c >= 3 else np.repeat(a[..., :1], 3, axis=2)
                    rgba8 = np.concatenate([rgb, np.full((h, w, 1), 255, np.uint8)], axis=2)
                    textures[tid] = sapien.render.RenderTexture2D(np.ascontiguousarray(rgba8), "R8G8B8A8Unorm", srgb=True)
                mat.base_color_texture = textures[tid]
        return mat

    def _shape(self, m: mujoco.MjModel, g: int, material):
        """The SAPIEN shape for geom ``g`` in the geom's frame, or None for kinds it doesn't draw."""
        sr = self._sapien.render
        t, size = m.geom_type[g], m.geom_size[g]
        G = mujoco.mjtGeom
        if t == G.mjGEOM_MESH:
            k = m.geom_dataid[g]
            fa, fn = m.mesh_faceadr[k], m.mesh_facenum[k]
            faces = m.mesh_face[fa : fa + fn]
            verts = m.mesh_vert[m.mesh_vertadr[k] : m.mesh_vertadr[k] + m.mesh_vertnum[k]]
            # One vertex per face corner, so normals and texture coordinates can differ across a seam.
            v = verts[faces].reshape(-1, 3).astype(np.float32)
            na = m.mesh_normaladr[k]
            if na >= 0 and m.mesh_normalnum[k] > 0:
                normals = m.mesh_normal[na : na + m.mesh_normalnum[k]][m.mesh_facenormal[fa : fa + fn]].reshape(-1, 3)
            else:
                e = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
                normals = np.repeat(e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-12), 3, axis=0)
            ta = m.mesh_texcoordadr[k]
            if ta >= 0 and m.mesh_texcoordnum[k] > 0:
                uv = m.mesh_texcoord[ta : ta + m.mesh_texcoordnum[k]][m.mesh_facetexcoord[fa : fa + fn]].reshape(-1, 2)
            else:
                uv = np.zeros((len(v), 2))
            tri = np.arange(len(v), dtype=np.uint32).reshape(-1, 3)
            return sr.RenderShapeTriangleMesh(v, tri, normals.astype(np.float32), uv.astype(np.float32), material)
        if t == G.mjGEOM_BOX:
            return sr.RenderShapeBox(np.asarray(size, dtype=np.float32), material)
        if t == G.mjGEOM_PLANE:
            s = sr.RenderShapeBox(np.asarray(PLANE_HALF, dtype=np.float32), material)
            s.local_pose = self._sapien.Pose([0, 0, -PLANE_HALF[2]])
            return s
        if t == G.mjGEOM_SPHERE:
            return sr.RenderShapeSphere(float(size[0]), material)
        if t == G.mjGEOM_CYLINDER:
            s = sr.RenderShapeCylinder(float(size[0]), float(size[1]), material)
            s.local_pose = self._sapien.Pose([0, 0, 0], list(_X_TO_Z))
            return s
        if t == G.mjGEOM_CAPSULE:
            s = sr.RenderShapeCapsule(float(size[0]), float(size[1]), material)
            s.local_pose = self._sapien.Pose([0, 0, 0], list(_X_TO_Z))
            return s
        return None

    def _build(self, m: mujoco.MjModel):
        sapien = self._sapien
        self._model = m
        self._cameras.clear()
        self._bare_cache.clear()
        textures: dict = {}
        scenes = {}
        for which in ("full", "bare"):
            scene = sapien.Scene()
            self._lights(scene)
            entities, catchers = [], set()
            for g in range(m.ngeom):
                static = m.geom_group[g] == HIDDEN_GROUP
                visible = m.geom_group[g] <= 2 and m.geom_rgba[g][3] > 0
                if not static and not (visible and which == "full"):
                    continue
                if static:
                    mat = sapien.render.RenderMaterial()
                    mat.base_color = list(CATCHER_RGBA)
                    mat.roughness = 0.9
                else:
                    mat = self._material(m, g, textures)
                shape = self._shape(m, g, mat)
                if shape is None:
                    continue
                body = sapien.render.RenderBodyComponent()
                body.attach(shape)
                e = sapien.Entity()
                e.add_component(body)
                scene.add_entity(e)
                entities.append((g, e))
                if static:
                    catchers.add(e.per_scene_id)
            scenes[which] = scene
            self._entities[which] = entities
            self._catchers[which] = catchers
        self._full, self._bare = scenes["full"], scenes["bare"]

    def _camera(self, which: str, scene, name: str, w: int, h: int, fovy: float):
        key = (which, name, w, h)
        if key not in self._cameras:
            self._cameras[key] = scene.add_camera(f"{name}_{w}x{h}", w, h, np.radians(fovy), 0.005, 20.0)
        return self._cameras[key]

    def _shoot(self, which: str, scene, data, view: np.ndarray, name: str, w: int, h: int, fovy: float):
        sapien = self._sapien
        for g, e in self._entities[which]:
            e.set_pose(sapien.Pose(data.geom_xpos[g].tolist(), _quat(data.geom_xmat[g])))
        cam = self._camera(which, scene, name, w, h, fovy)
        r = view[:3, :3].T
        pos = -r @ view[:3, 3]
        cam.entity.set_pose(sapien.Pose(pos.tolist(), _quat(r @ _CV_TO_SAPIEN)))
        scene.update_render()
        cam.take_picture()
        rgb = np.asarray(cam.get_picture("Color"))[..., :3].astype(np.float32)
        seg = np.asarray(cam.get_picture("Segmentation"))[..., 1]
        depth = -np.asarray(cam.get_picture("Position"))[..., 2].astype(np.float32)
        drawn = seg > 0
        surface = drawn & np.isin(seg, list(self._catchers[which]))
        return rgb, np.where(drawn, depth, np.inf).astype(np.float32), drawn & ~surface, surface

    def render(self, m: mujoco.MjModel, data: mujoco.MjData, name: str, width: int, height: int) -> RtFrame:
        """Camera ``name``'s view of ``data`` (a state of ``m``)."""
        if m is not self._model:
            self._build(m)
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, name)
        if cid < 0:
            raise KeyError(f"no camera called {name!r} in the scene")
        view = view_from_mujoco(data.cam_xpos[cid], data.cam_xmat[cid])
        fovy = float(m.cam_fovy[cid])
        rgb, depth, hit, surface = self._shoot("full", self._full, data, view, name, width, height, fovy)
        # The colliders are static, so the bare scene only changes when the camera moves.
        key, stamp = (name, width, height), np.round(view, 6).tobytes()
        cached = self._bare_cache.get(key)
        if cached is None or cached[0] != stamp:
            cached = (stamp, self._shoot("bare", self._bare, data, view, name, width, height, fovy))
            self._bare_cache[key] = cached
        bare_rgb, _, _, bare_surface = cached[1]
        lit = rgb @ _LUMA
        unlit = bare_rgb @ _LUMA
        shade = np.where(surface & bare_surface, np.clip(lit / np.maximum(unlit, 1e-4), 0.0, 1.0), 1.0).astype(np.float32)
        return RtFrame(rgb=rgb, depth=depth, hit=hit, surface=surface, shade=shade, bare=bare_rgb, bare_surface=bare_surface)
