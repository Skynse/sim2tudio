//! Gaussian splats: loading them, rendering them on the GPU with `wgpu-3dgs-viewer`, and picking points on
//! their surface.
//!
//! Splats render offscreen into a texture the size of the viewport, which the UI shows behind its overlays.
//! Picking runs on the CPU against the Gaussian centres, so it needs no GPU readback. Gaussians hidden by
//! eraser volumes are left out of both, through the viewer's selection mask.

use crate::{OrbitCamera, Ray};
use glam::{Mat4, UVec2, Vec3, Vec4, Vec4Swizzles};
use s2t_scene::Transform;
use std::path::Path;
use wgpu_3dgs_viewer as gs;
use wgpu_3dgs_viewer::core::{BufferWrapper, IterGaussian};

/// Why a splat couldn't be loaded.
#[derive(Debug, thiserror::Error)]
pub enum SplatError {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("not a .ply or .spz file")]
    UnknownFormat,
    #[error("the splat has no Gaussians")]
    Empty,
    #[error("the GPU couldn't take this splat: {0}")]
    Gpu(String),
}

/// A splat read from disk: the Gaussians for the GPU and, for picking, each centre with its opacity in `w`.
pub struct SplatCloud {
    pub gaussians: gs::core::Gaussians,
    pub points: Vec<Vec4>,
}

impl SplatCloud {
    /// Reads a `.ply` (3DGS training output) or `.spz` file. Slow for big splats, so call it off the UI thread.
    pub fn load(path: &Path) -> Result<Self, SplatError> {
        let ext = path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase);
        let source = match ext.as_deref() {
            Some("ply") => gs::core::GaussiansSource::Ply,
            Some("spz") => gs::core::GaussiansSource::Spz,
            _ => return Err(SplatError::UnknownFormat),
        };
        let gaussians = gs::core::Gaussians::read_from_file(path, source)?;
        let points: Vec<Vec4> = gaussians.iter_gaussian().map(|g| g.pos.extend(g.color.w as f32 / 255.0)).collect();
        if points.is_empty() {
            return Err(SplatError::Empty);
        }
        Ok(Self { gaussians, points })
    }
}

/// Gaussian centres of a splat inside a world-space box, for measuring: those at least `min_opacity` opaque and
/// not hidden by erasers, moved into the world by `model`, thinned evenly to at most `limit`. Returns how many
/// matched and the kept `[x, y, z, opacity]`.
pub fn sample_points(
    points: &[Vec4],
    hidden: &[bool],
    model: glam::Mat4,
    min: Vec3,
    max: Vec3,
    min_opacity: f32,
    limit: usize,
) -> (usize, Vec<[f32; 4]>) {
    let (lo, hi) = (min.min(max), min.max(max));
    let matched: Vec<[f32; 4]> = points
        .iter()
        .enumerate()
        .filter(|(i, p)| p.w >= min_opacity && !hidden.get(*i).copied().unwrap_or(false))
        .map(|(_, p)| (model.transform_point3(p.truncate()), p.w))
        .filter(|(w, _)| w.cmpge(lo).all() && w.cmple(hi).all())
        .map(|(w, a)| [w.x, w.y, w.z, a])
        .collect();
    let n = matched.len();
    if n <= limit {
        return (n, matched);
    }
    let kept = (0..limit).map(|k| matched[k * n / limit.max(1)]).collect();
    (n, kept)
}

/// The middle of a splat and the radius of its dense core, in its local frame: the per-axis median of the
/// opaque Gaussians, and the radius holding the nearest 30% of them. Captures circle their subject, so the
/// core is the desk; a larger share would take in the room around it and frame the camera outside the walls.
pub fn robust_bounds(points: &[Vec4]) -> (Vec3, f32) {
    let mut opaque: Vec<Vec3> = points.iter().filter(|p| p.w >= PICK_MIN_OPACITY).map(|p| p.xyz()).collect();
    if opaque.is_empty() {
        opaque = points.iter().map(|p| p.xyz()).collect();
    }
    if opaque.is_empty() {
        return (Vec3::ZERO, 1.0);
    }
    let median = |axis: usize| {
        let mut v: Vec<f32> = opaque.iter().map(|p| p[axis]).collect();
        let mid = v.len() / 2;
        *v.select_nth_unstable_by(mid, f32::total_cmp).1
    };
    let center = Vec3::new(median(0), median(1), median(2));
    let mut d: Vec<f32> = opaque.iter().map(|p| p.distance(center)).collect();
    let k = ((d.len() as f32 * 0.3) as usize).min(d.len() - 1);
    let radius = *d.select_nth_unstable_by(k, f32::total_cmp).1;
    (center, radius.max(1e-3))
}

/// Gaussians fainter than this are ignored by picking; they're mostly haze and floaters.
const PICK_MIN_OPACITY: f32 = 0.4;
/// How many Gaussians must agree on a depth before picking trusts it, so a lone floater in front of the desk
/// doesn't catch the click.
const PICK_MIN_SUPPORT: usize = 6;
/// Candidates within this fraction of the nearest one's distance count as the same surface.
const PICK_DEPTH_BAND: f32 = 0.03;

/// The world point on the splat under a ray: the nearest depth at which several opaque Gaussian centres lie
/// within `cone` radians of the ray. `model` is the splat's local-to-world matrix and `points` its centres
/// (with opacity in `w`) in its local frame. Gaussians flagged in `hidden` (erased) are ignored; an empty
/// slice hides nothing.
pub fn pick_splat(points: &[Vec4], hidden: &[bool], model: Mat4, ray: &Ray, cone: f32) -> Option<Vec3> {
    let tan = cone.tan();
    let mut hits: Vec<(f32, Vec3)> = points
        .iter()
        .enumerate()
        .filter(|(i, p)| p.w >= PICK_MIN_OPACITY && !hidden.get(*i).copied().unwrap_or(false))
        .map(|(_, p)| p)
        .filter_map(|p| {
            let world = model.transform_point3(p.xyz());
            let v = world - ray.origin;
            let t = v.dot(ray.dir);
            if t <= 0.0 {
                return None;
            }
            let perp2 = (v.length_squared() - t * t).max(0.0);
            let limit = t * tan;
            (perp2 <= limit * limit).then_some((t, world))
        })
        .collect();
    if hits.is_empty() {
        return None;
    }
    hits.sort_by(|a, b| a.0.total_cmp(&b.0));
    let support = PICK_MIN_SUPPORT.min(hits.len());
    for i in 0..hits.len() {
        let band_end = hits[i].0 * (1.0 + PICK_DEPTH_BAND);
        let in_band = hits[i..].iter().take_while(|h| h.0 <= band_end).count();
        if in_band >= support {
            // Average the surface Gaussians for a steadier point than any single centre.
            let sum: Vec3 = hits[i..i + in_band].iter().map(|h| h.1).sum();
            return Some(sum / in_band as f32);
        }
    }
    None
}

impl gs::CameraTrait for OrbitCamera {
    fn view(&self) -> Mat4 {
        OrbitCamera::view(self)
    }

    fn projection(&self, aspect_ratio: f32) -> Mat4 {
        OrbitCamera::projection(self, aspect_ratio)
    }
}

/// Renders one splat into an offscreen colour texture.
pub struct SplatRenderer {
    viewer: gs::Viewer,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    size: UVec2,
}

impl SplatRenderer {
    /// The colour format of the offscreen texture.
    pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

    /// Uploads a splat to the GPU.
    pub fn new(device: &wgpu::Device, cloud: &SplatCloud) -> Result<Self, SplatError> {
        let viewer =
            gs::Viewer::new(device, Self::FORMAT, &cloud.gaussians).map_err(|e| SplatError::Gpu(e.to_string()))?;
        let (texture, view) = Self::target(device, UVec2::ONE);
        Ok(Self { viewer, texture, view, size: UVec2::ONE })
    }

    fn target(device: &wgpu::Device, size: UVec2) -> (wgpu::Texture, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("s2t splat target"),
            size: wgpu::Extent3d { width: size.x, height: size.y, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: Self::FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        (texture, view)
    }

    /// Hides the Gaussians whose bits are set in `words` (32 per word, low bit first, as
    /// [`s2t_scene::pack_mask`] packs them); all-zero words show everything.
    pub fn set_hidden(&self, queue: &wgpu::Queue, words: &[u32]) {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let buffer = self.viewer.selection_buffer.buffer();
        let len = (bytes.len() as u64).min(buffer.size()) as usize;
        if len > 0 {
            queue.write_buffer(buffer, 0, &bytes[..len]);
        }
    }

    /// The texture view holding the last render, for the UI to display.
    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// Resizes the target to `size` pixels. Returns whether the texture was recreated (so any handle the UI
    /// holds to the old one must be refreshed).
    pub fn resize(&mut self, device: &wgpu::Device, size: UVec2) -> bool {
        let size = size.max(UVec2::ONE);
        if size == self.size {
            return false;
        }
        self.texture.destroy();
        (self.texture, self.view) = Self::target(device, size);
        self.size = size;
        true
    }

    /// Renders the splat, placed by `transform`, as seen by `camera`.
    pub fn render(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, camera: &OrbitCamera, transform: &Transform) {
        self.viewer.update_camera(queue, camera, self.size);
        self.viewer.update_model_transform(queue, transform.translation, transform.rotation, transform.scale);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("s2t splat") });
        self.viewer.render(&mut encoder, &self.view);
        queue.submit(std::iter::once(encoder.finish()));
    }

    /// Renders the splat into another target (a camera tile), leaving this renderer's own texture alone.
    pub fn render_to(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &OrbitCamera,
        transform: &Transform,
        target: &crate::Target,
    ) {
        self.viewer.update_camera(queue, camera, target.size());
        self.viewer.update_model_transform(queue, transform.translation, transform.rotation, transform.scale);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("s2t splat") });
        self.viewer.render(&mut encoder, target.view());
        queue.submit(std::iter::once(encoder.finish()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampled_points_are_in_the_box_opaque_unerased_and_thinned() {
        let points: Vec<Vec4> = (0..100).map(|i| Vec4::new(i as f32 * 0.01, 0.0, 0.0, 0.9)).collect();
        let mut hidden = vec![false; 100];
        hidden[5] = true;
        let mut faint = points.clone();
        faint[6].w = 0.1;
        // Doubled by the model, the points run 0..2 m along X; the box takes 0..0.2 m, i.e. points 0..=10.
        let model = glam::Mat4::from_scale(Vec3::splat(2.0));
        let (n, kept) =
            sample_points(&faint, &hidden, model, Vec3::new(0.0, -1.0, -1.0), Vec3::new(0.2, 1.0, 1.0), 0.5, 100);
        assert_eq!(n, 9);
        assert!(kept.iter().all(|p| p[0] <= 0.2 + 1e-6));
        let (n, kept) = sample_points(&points, &[], model, Vec3::splat(-5.0), Vec3::splat(5.0), 0.5, 10);
        assert_eq!((n, kept.len()), (100, 10));
        assert!((kept[1][0] - 0.2).abs() < 1e-5);
    }

    fn desk_with_floater() -> Vec<Vec4> {
        // A dense patch of "desk" at z = 0 and a single opaque floater halfway up the ray.
        let mut pts: Vec<Vec4> =
            (0..400).map(|i| Vec4::new((i % 20) as f32 * 0.01 - 0.1, (i / 20) as f32 * 0.01 - 0.1, 0.0, 0.9)).collect();
        pts.push(Vec4::new(0.0, 0.0, 0.5, 1.0));
        pts.push(Vec4::new(0.0, 0.0, 0.8, 0.1)); // faint haze, ignored
        pts
    }

    #[test]
    fn picking_lands_on_the_surface_not_the_floater() {
        let ray = Ray { origin: Vec3::new(0.0, 0.0, 1.0), dir: -Vec3::Z };
        let p = pick_splat(&desk_with_floater(), &[], Mat4::IDENTITY, &ray, 0.03).unwrap();
        assert!(p.z.abs() < 1e-4, "{p}");
        assert!(p.truncate().length() < 0.05, "{p}");
    }

    #[test]
    fn picking_respects_the_model_transform() {
        let model =
            Mat4::from_scale_rotation_translation(Vec3::splat(2.0), glam::Quat::IDENTITY, Vec3::new(0.0, 0.0, -1.0));
        let ray = Ray { origin: Vec3::new(0.0, 0.0, 1.0), dir: -Vec3::Z };
        let p = pick_splat(&desk_with_floater(), &[], model, &ray, 0.03).unwrap();
        assert!((p.z + 1.0).abs() < 1e-4, "{p}");
    }

    #[test]
    fn picking_skips_erased_gaussians() {
        // Erase the desk patch near the ray's foot: the pick must not land there.
        let pts = desk_with_floater();
        let hidden: Vec<bool> = pts.iter().map(|p| p.z == 0.0 && p.x.abs() < 0.05 && p.y.abs() < 0.05).collect();
        let ray = Ray { origin: Vec3::new(0.0, 0.0, 1.0), dir: -Vec3::Z };
        let hit = pick_splat(&pts, &hidden, Mat4::IDENTITY, &ray, 0.03);
        assert!(hit.is_none_or(|p| p.z.abs() > 1e-3 || p.truncate().length() >= 0.05), "{hit:?}");
    }

    #[test]
    fn bounds_ignore_floaters() {
        let mut pts = desk_with_floater();
        pts.extend((0..5).map(|i| Vec4::new(100.0 + i as f32, 0.0, 0.0, 1.0)));
        let (c, r) = robust_bounds(&pts);
        assert!(c.length() < 0.02, "{c}");
        assert!(r < 0.2, "{r}");
    }

    #[test]
    fn picking_misses_cleanly() {
        let ray = Ray { origin: Vec3::new(5.0, 5.0, 1.0), dir: -Vec3::Z };
        assert_eq!(pick_splat(&desk_with_floater(), &[], Mat4::IDENTITY, &ray, 0.01), None);
    }
}
