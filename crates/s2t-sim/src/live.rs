//! Watching many episodes at once. While the worker screens episodes on several cores, each core (a *slot*)
//! describes the scene of the episode it starts (the geoms worth drawing, each on a body) and then sends where
//! every body is as it plays. [`LiveGrid`] keeps that per slot and lays the slots out side by side on a grid,
//! the way Isaac Sim shows its cloned environments. No physics runs here: the worker's MuJoCo has done it.
//!
//! What it hands out is drawing data: the meshes and textures to upload (each file once, however many slots and
//! episodes use it, so the arm's links upload a single time) and, each frame, instances of them placed in the
//! world. Primitive geoms are drawn with unit meshes scaled to size. The file format and the messages are the
//! worker's (`s2t_worker.parallel`).

use crate::sim::MeshData;
use glam::{Mat4, Quat, Vec3};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// The colour static colliders (the desk) are drawn in, linear RGBA: a neutral grey surface.
pub const SURFACE: [f32; 4] = [0.16, 0.17, 0.19, 1.0];
/// The distance between neighbouring slots, metres: room for a desk-sized scene and a gap.
pub const SPACING: f32 = 0.9;

/// What a geom is drawn as.
#[derive(Clone, Debug, PartialEq)]
pub enum LiveShape {
    /// A mesh file the worker wrote (vertices in the geom's frame).
    Mesh(PathBuf),
    /// MuJoCo primitives, sized by [`LiveGeom::size`] (MuJoCo's half-sizes; a cylinder's radius and half-height).
    Box,
    Cylinder,
    Sphere,
    Ellipsoid,
}

/// One geom of a slot's scene, as the worker describes it.
#[derive(Clone, Debug, PartialEq)]
pub struct LiveGeom {
    /// The body it's on: an index into the poses the slot sends.
    pub body: usize,
    /// Its pose on that body.
    pub pos: Vec3,
    pub quat: Quat,
    pub shape: LiveShape,
    pub size: Vec3,
    /// Linear RGBA; with a texture, the tint it's multiplied by.
    pub rgba: [f32; 4],
    /// A texture file the worker wrote, for a mesh whose file has texture coordinates.
    pub texture: Option<PathBuf>,
    /// A static collider (the desk), drawn as a plain surface.
    pub surface: bool,
}

/// One mesh to draw in a slot this frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiveInstance {
    pub slot: usize,
    /// Index into the meshes handed out by [`LiveGrid::take_new_meshes`], in the order they were handed out.
    pub mesh: usize,
    pub world: Mat4,
    /// Linear RGBA.
    pub rgba: [f32; 4],
    /// Index into the textures handed out by [`LiveGrid::take_new_textures`], in the order they were handed out.
    pub texture: Option<usize>,
}

/// A texture to upload: sRGB RGBA bytes, row by row from v = 0.
#[derive(Clone, Debug, PartialEq)]
pub struct TextureData {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// A slot's episode and how it ended, once it has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotState {
    pub slot: usize,
    pub seed: u64,
    pub success: Option<bool>,
}

/// A geom ready to place: its body, its transform on the body (with the primitive's scale), mesh and colour.
struct Draw {
    body: usize,
    local: Mat4,
    mesh: usize,
    rgba: [f32; 4],
    texture: Option<usize>,
}

struct Slot {
    seed: u64,
    success: Option<bool>,
    draws: Vec<Draw>,
    /// Each body's world pose, from the latest report; empty until the first.
    poses: Vec<Mat4>,
}

/// The unit primitives: built on first use.
#[derive(Clone, Copy, Hash, PartialEq, Eq)]
enum Unit {
    Box,
    Cylinder,
    Sphere,
}

/// Every slot's scene and the meshes they draw with.
#[derive(Default)]
pub struct LiveGrid {
    slots: Vec<Option<Slot>>,
    /// Global mesh index of each mesh file read and each unit primitive.
    files: HashMap<PathBuf, usize>,
    units: HashMap<Unit, usize>,
    /// How many meshes have been handed out; meshes in `pending` follow on from there.
    handed_out: usize,
    pending: Vec<MeshData>,
    /// The same for textures.
    texture_files: HashMap<PathBuf, usize>,
    textures_handed_out: usize,
    pending_textures: Vec<TextureData>,
}

impl LiveGrid {
    /// Whether no slot has started an episode.
    pub fn is_empty(&self) -> bool {
        self.slots.iter().all(Option::is_none)
    }

    /// Forgets every slot (the run ended), keeping the meshes already handed out.
    pub fn clear(&mut self) {
        self.slots.clear();
    }

    /// Slot `slot` starts the episode with this seed, whose scene is `geoms`.
    pub fn start(&mut self, slot: usize, seed: u64, geoms: &[LiveGeom]) -> Result<(), String> {
        let mut draws = Vec::with_capacity(geoms.len());
        for g in geoms {
            let (mesh, scale) = match &g.shape {
                LiveShape::Mesh(path) => (self.file(path)?, Vec3::ONE),
                LiveShape::Box => (self.unit(Unit::Box), g.size),
                LiveShape::Cylinder => (self.unit(Unit::Cylinder), Vec3::new(g.size.x, g.size.x, g.size.y)),
                LiveShape::Sphere => (self.unit(Unit::Sphere), Vec3::splat(g.size.x)),
                LiveShape::Ellipsoid => (self.unit(Unit::Sphere), g.size),
            };
            let texture = match &g.texture {
                Some(path) if matches!(g.shape, LiveShape::Mesh(_)) => Some(self.texture(path)?),
                _ => None,
            };
            draws.push(Draw {
                body: g.body,
                local: Mat4::from_rotation_translation(g.quat, g.pos) * Mat4::from_scale(scale),
                mesh,
                rgba: if g.surface { SURFACE } else { g.rgba },
                texture,
            });
        }
        if self.slots.len() <= slot {
            self.slots.resize_with(slot + 1, || None);
        }
        self.slots[slot] = Some(Slot { seed, success: None, draws, poses: Vec::new() });
        Ok(())
    }

    /// Where every body of slot `slot`'s scene is now, as `[x, y, z, qw, qx, qy, qz]`.
    pub fn pose(&mut self, slot: usize, poses: &[[f32; 7]]) {
        if let Some(Some(s)) = self.slots.get_mut(slot) {
            s.poses = poses
                .iter()
                .map(|p| {
                    let rotation = Quat::from_xyzw(p[4], p[5], p[6], p[3]).normalize();
                    Mat4::from_rotation_translation(rotation, Vec3::new(p[0], p[1], p[2]))
                })
                .collect();
        }
    }

    /// Slot `slot`'s episode with this seed ended. An earlier episode's end (arriving late) is ignored.
    pub fn end(&mut self, slot: usize, seed: u64, success: bool) {
        if let Some(Some(s)) = self.slots.get_mut(slot)
            && s.seed == seed
        {
            s.success = Some(success);
        }
    }

    /// Each started slot's episode and how it ended, if it has.
    pub fn states(&self) -> Vec<SlotState> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(slot, s)| s.as_ref().map(|s| SlotState { slot, seed: s.seed, success: s.success }))
            .collect()
    }

    /// Where slot `slot`'s world origin is drawn: slots fill rows across +Y, rows step along +X, and slot 0
    /// stays at the origin (where the scene itself is).
    pub fn origin(&self, slot: usize) -> Vec3 {
        let columns = (self.slots.len().max(1) as f32).sqrt().ceil() as usize;
        Vec3::new((slot / columns) as f32 * SPACING, (slot % columns) as f32 * SPACING, 0.0)
    }

    /// The meshes added since the last call, in index order: append them to those handed out before.
    pub fn take_new_meshes(&mut self) -> Vec<MeshData> {
        self.handed_out += self.pending.len();
        std::mem::take(&mut self.pending)
    }

    /// The textures added since the last call, in index order: append them to those handed out before.
    pub fn take_new_textures(&mut self) -> Vec<TextureData> {
        self.textures_handed_out += self.pending_textures.len();
        std::mem::take(&mut self.pending_textures)
    }

    /// Everything to draw now, every slot at its place on the grid. A slot shows once its first poses arrive.
    pub fn instances(&self) -> Vec<LiveInstance> {
        let mut out = Vec::new();
        for (slot, s) in self.slots.iter().enumerate() {
            let Some(s) = s else { continue };
            let offset = Mat4::from_translation(self.origin(slot));
            out.extend(s.draws.iter().filter_map(|d| {
                let body = s.poses.get(d.body)?;
                Some(LiveInstance {
                    slot,
                    mesh: d.mesh,
                    world: offset * *body * d.local,
                    rgba: d.rgba,
                    texture: d.texture,
                })
            }));
        }
        out
    }

    /// The global index of a mesh file, reading it the first time.
    fn file(&mut self, path: &Path) -> Result<usize, String> {
        if let Some(&i) = self.files.get(path) {
            return Ok(i);
        }
        let mesh = read_mesh(path)?;
        let i = self.handed_out + self.pending.len();
        self.pending.push(mesh);
        self.files.insert(path.to_path_buf(), i);
        Ok(i)
    }

    /// The global index of a texture file, reading it the first time.
    fn texture(&mut self, path: &Path) -> Result<usize, String> {
        if let Some(&i) = self.texture_files.get(path) {
            return Ok(i);
        }
        let texture = read_texture(path)?;
        let i = self.textures_handed_out + self.pending_textures.len();
        self.pending_textures.push(texture);
        self.texture_files.insert(path.to_path_buf(), i);
        Ok(i)
    }

    fn unit(&mut self, unit: Unit) -> usize {
        if let Some(&i) = self.units.get(&unit) {
            return i;
        }
        let i = self.handed_out + self.pending.len();
        self.pending.push(unit_mesh(unit));
        self.units.insert(unit, i);
        i
    }
}

/// Little-endian `u32` word `i` of `bytes`.
fn word(bytes: &[u8], i: usize) -> Option<[u8; 4]> {
    bytes.get(4 * i..4 * i + 4).map(|b| [b[0], b[1], b[2], b[3]])
}

/// Reads a worker mesh file: little-endian `u32` vertex, triangle and UV counts, the vertices as `f32` x, y, z,
/// the triangles as `u32` indices, then each triangle corner's `f32` u, v (when the UV count isn't 0, it is
/// three per triangle).
pub fn read_mesh(path: &Path) -> Result<MeshData, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let bad = || format!("{} isn't a mesh file", path.display());
    let count = |i| word(&bytes, i).map(|w| u32::from_le_bytes(w) as usize).ok_or_else(bad);
    let (nv, nf, nuv) = (count(0)?, count(1)?, count(2)?);
    if (nuv != 0 && nuv != 3 * nf) || bytes.len() != 12 + 12 * nv + 12 * nf + 8 * nuv {
        return Err(bad());
    }
    let f = |i: usize| f32::from_le_bytes(word(&bytes, i).unwrap_or_default());
    let u = |i: usize| u32::from_le_bytes(word(&bytes, i).unwrap_or_default());
    let positions = (0..nv).map(|v| [f(3 + 3 * v), f(4 + 3 * v), f(5 + 3 * v)]).collect();
    let base = 3 + 3 * nv;
    let triangles: Vec<[u32; 3]> =
        (0..nf).map(|t| [u(base + 3 * t), u(base + 3 * t + 1), u(base + 3 * t + 2)]).collect();
    if triangles.iter().flatten().any(|&i| i as usize >= nv) {
        return Err(bad());
    }
    let base = base + 3 * nf;
    let uvs = (0..nuv).map(|c| [f(base + 2 * c), f(base + 2 * c + 1)]).collect();
    Ok(MeshData { positions, triangles, uvs })
}

/// Reads a worker texture file: little-endian `u32` width and height, then sRGB RGBA bytes row by row.
pub fn read_texture(path: &Path) -> Result<TextureData, String> {
    let mut bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let bad = || format!("{} isn't a texture file", path.display());
    let (width, height) = match (word(&bytes, 0), word(&bytes, 1)) {
        (Some(w), Some(h)) => (u32::from_le_bytes(w), u32::from_le_bytes(h)),
        _ => return Err(bad()),
    };
    if width == 0 || height == 0 || bytes.len() != 8 + 4 * width as usize * height as usize {
        return Err(bad());
    }
    bytes.drain(..8);
    Ok(TextureData { width, height, rgba: bytes })
}

/// A unit primitive: a box with half-sizes 1, a cylinder of radius 1 and half-height 1 along Z, a sphere of
/// radius 1. Geoms scale it to their size.
fn unit_mesh(unit: Unit) -> MeshData {
    const SIDES: u32 = 24;
    match unit {
        Unit::Box => {
            let corner = |i: u32| [i & 1, i & 2, i & 4].map(|b| if b == 0 { -1.0 } else { 1.0 });
            let positions = (0..8).map(corner).collect();
            // Two triangles per face: -z, +z, -y, +y, -x, +x.
            let triangles = vec![
                [0, 2, 1],
                [1, 2, 3],
                [4, 5, 6],
                [5, 7, 6],
                [0, 1, 4],
                [1, 5, 4],
                [2, 6, 3],
                [3, 6, 7],
                [0, 4, 2],
                [2, 4, 6],
                [1, 3, 5],
                [3, 7, 5],
            ];
            MeshData { positions, triangles, uvs: Vec::new() }
        }
        Unit::Cylinder => {
            let mut positions = vec![[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]];
            for i in 0..SIDES {
                let a = i as f32 / SIDES as f32 * std::f32::consts::TAU;
                positions.push([a.cos(), a.sin(), -1.0]);
                positions.push([a.cos(), a.sin(), 1.0]);
            }
            let mut triangles = Vec::new();
            for i in 0..SIDES {
                let (b0, t0) = (2 + 2 * i, 3 + 2 * i);
                let (b1, t1) = (2 + 2 * ((i + 1) % SIDES), 3 + 2 * ((i + 1) % SIDES));
                triangles.extend([[0, b1, b0], [1, t0, t1], [b0, b1, t0], [b1, t1, t0]]);
            }
            MeshData { positions, triangles, uvs: Vec::new() }
        }
        Unit::Sphere => {
            let rings = 12u32;
            let mut positions = Vec::new();
            for r in 0..=rings {
                let polar = r as f32 / rings as f32 * std::f32::consts::PI;
                for i in 0..SIDES {
                    let a = i as f32 / SIDES as f32 * std::f32::consts::TAU;
                    positions.push([polar.sin() * a.cos(), polar.sin() * a.sin(), polar.cos()]);
                }
            }
            let mut triangles = Vec::new();
            for r in 0..rings {
                for i in 0..SIDES {
                    let (a, b) = (r * SIDES + i, r * SIDES + (i + 1) % SIDES);
                    triangles.extend([[a, a + SIDES, b], [b, a + SIDES, b + SIDES]]);
                }
            }
            MeshData { positions, triangles, uvs: Vec::new() }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes a mesh file as the worker does: one triangle, with corner UVs if `uvs`.
    fn triangle_with(dir: &Path, name: &str, uvs: bool) -> PathBuf {
        let mut bytes = Vec::new();
        for w in [3u32, 1, if uvs { 3 } else { 0 }] {
            bytes.extend(w.to_le_bytes());
        }
        for v in [0.0f32, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1, 0.0] {
            bytes.extend(v.to_le_bytes());
        }
        for i in [0u32, 1, 2] {
            bytes.extend(i.to_le_bytes());
        }
        if uvs {
            for v in [0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0] {
                bytes.extend(v.to_le_bytes());
            }
        }
        let path = dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn triangle(dir: &Path, name: &str) -> PathBuf {
        triangle_with(dir, name, false)
    }

    /// Writes a 2x1 texture file: a red texel, then a green one.
    fn texture_file(dir: &Path, name: &str) -> PathBuf {
        let mut bytes = Vec::new();
        for w in [2u32, 1] {
            bytes.extend(w.to_le_bytes());
        }
        bytes.extend([255, 0, 0, 255, 0, 255, 0, 255]);
        let path = dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn geom(body: usize, shape: LiveShape) -> LiveGeom {
        LiveGeom {
            body,
            pos: Vec3::new(0.0, 0.0, 0.05),
            quat: Quat::IDENTITY,
            shape,
            size: Vec3::new(0.02, 0.03, 0.04),
            rgba: [1.0, 0.0, 0.0, 1.0],
            texture: None,
            surface: false,
        }
    }

    /// Body 0 is the world; body 1 is at `at`.
    fn poses(at: Vec3) -> [[f32; 7]; 2] {
        [[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [at.x, at.y, at.z, 1.0, 0.0, 0.0, 0.0]]
    }

    #[test]
    fn mesh_files_are_read_and_bad_ones_refused() {
        let dir = tempfile::tempdir().unwrap();
        let mesh = read_mesh(&triangle(dir.path(), "t.mesh")).unwrap();
        assert_eq!(mesh.positions, vec![[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]]);
        assert_eq!(mesh.triangles, vec![[0, 1, 2]]);
        let short = dir.path().join("short.mesh");
        std::fs::write(&short, [3, 0, 0, 0]).unwrap();
        assert!(read_mesh(&short).is_err());
        assert!(read_mesh(&dir.path().join("missing.mesh")).is_err());
        assert!(mesh.uvs.is_empty());
        let textured = read_mesh(&triangle_with(dir.path(), "uv.mesh", true)).unwrap();
        assert_eq!(textured.uvs, vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]);
        let texture = read_texture(&texture_file(dir.path(), "t.tex")).unwrap();
        assert_eq!((texture.width, texture.height, &texture.rgba[4..8]), (2, 1, &[0, 255, 0, 255][..]));
        assert!(read_texture(&short).is_err());
    }

    #[test]
    fn textured_geoms_share_their_texture_and_others_have_none() {
        let dir = tempfile::tempdir().unwrap();
        let mut mug = geom(1, LiveShape::Mesh(triangle_with(dir.path(), "mug.mesh", true)));
        mug.texture = Some(texture_file(dir.path(), "mug.tex"));
        let mut grid = LiveGrid::default();
        grid.start(0, 1, &[mug.clone(), geom(1, LiveShape::Box)]).unwrap();
        grid.start(1, 2, &[mug]).unwrap();
        assert_eq!(grid.take_new_textures().len(), 1, "one file, read once");
        grid.pose(0, &poses(Vec3::ZERO));
        grid.pose(1, &poses(Vec3::ZERO));
        let textures: Vec<_> = grid.instances().iter().map(|i| i.texture).collect();
        assert_eq!(textures, vec![Some(0), None, Some(0)]);
    }

    #[test]
    fn slots_show_their_episodes_side_by_side_and_share_meshes() {
        let dir = tempfile::tempdir().unwrap();
        let file = triangle(dir.path(), "arm.mesh");
        let scene = [geom(1, LiveShape::Mesh(file.clone())), geom(1, LiveShape::Box)];
        let mut grid = LiveGrid::default();
        grid.start(0, 7, &scene).unwrap();
        grid.start(1, 8, &scene).unwrap();
        // One mesh file and one unit box, however many slots use them.
        assert_eq!(grid.take_new_meshes().len(), 2);
        assert!(grid.instances().is_empty(), "nothing shows before the first poses");
        grid.pose(0, &poses(Vec3::new(0.2, 0.0, 0.0)));
        grid.pose(1, &poses(Vec3::new(0.2, 0.0, 0.0)));
        let all = grid.instances();
        assert_eq!(all.len(), 4);
        // The same body pose lands a grid step apart in the two slots.
        let at = |slot| all.iter().find(|i| i.slot == slot && i.mesh == 0).unwrap().world.w_axis.truncate();
        assert!((at(1) - at(0) - grid.origin(1)).length() < 1e-5);
        assert!((at(0) - Vec3::new(0.2, 0.0, 0.05)).length() < 1e-5, "body pose times the geom's pose on it");
        assert!(grid.origin(1).length() >= SPACING * 0.99);
        // A new episode reusing a file reads nothing new.
        grid.start(0, 9, &scene).unwrap();
        assert!(grid.take_new_meshes().is_empty());
    }

    #[test]
    fn primitives_are_scaled_unit_meshes_and_surfaces_are_plain() {
        let mut grid = LiveGrid::default();
        let mut desk = geom(0, LiveShape::Box);
        desk.surface = true;
        grid.start(0, 1, &[desk, geom(1, LiveShape::Cylinder)]).unwrap();
        let meshes = grid.take_new_meshes();
        grid.pose(0, &poses(Vec3::ZERO));
        let all = grid.instances();
        let desk = all.iter().find(|i| i.rgba == SURFACE).expect("the desk is drawn plain");
        assert_eq!(meshes[desk.mesh].positions.len(), 8);
        let corner = desk.world.transform_point3(Vec3::ONE);
        assert!((corner - Vec3::new(0.02, 0.03, 0.09)).length() < 1e-5, "{corner}");
        // A cylinder's size is its radius and half-height.
        let cyl = all.iter().find(|i| i.rgba != SURFACE).unwrap();
        let top = cyl.world.transform_point3(Vec3::new(1.0, 0.0, 1.0));
        assert!((top - Vec3::new(0.02, 0.0, 0.08)).length() < 1e-5, "{top}");
    }

    #[test]
    fn an_episodes_end_is_kept_only_for_that_episode() {
        let mut grid = LiveGrid::default();
        grid.start(0, 3, &[geom(0, LiveShape::Sphere)]).unwrap();
        grid.end(0, 2, true);
        assert_eq!(grid.states(), vec![SlotState { slot: 0, seed: 3, success: None }]);
        grid.end(0, 3, false);
        assert_eq!(grid.states()[0].success, Some(false));
        grid.clear();
        assert!(grid.is_empty());
    }
}
