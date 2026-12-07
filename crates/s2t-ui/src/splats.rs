//! The app's loaded splats, keyed by file. Reading a big `.ply` takes seconds, so files load on a worker
//! thread; the GPU upload then happens on the UI thread, where the wgpu device lives. Eraser volumes hide
//! Gaussians through a mask that is recomputed whenever the volumes change.

use eframe::egui_wgpu::RenderState;
use eframe::wgpu;
use glam::{UVec2, Vec3, Vec4};
use s2t_render::{OrbitCamera, Ray, SplatCloud, SplatRenderer, Target, pick_splat, robust_bounds};
use s2t_scene::{EraserVolume, Transform, hidden_mask, pack_mask};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc;

enum Slot {
    Loading(mpsc::Receiver<Result<SplatCloud, String>>),
    Ready(Box<Ready>),
    Failed(String),
}

struct Ready {
    renderer: SplatRenderer,
    points: Vec<Vec4>,
    /// Robust centre and radius in the splat's local frame.
    bounds: (Vec3, f32),
    texture: Option<egui::TextureId>,
    /// Which Gaussians the erasers hide, and the volumes that mask was computed for.
    hidden: Vec<bool>,
    hidden_for: String,
}

/// What became of a splat this frame, for the console.
pub enum Event {
    Loaded { path: PathBuf, count: usize },
    Failed { path: PathBuf, error: String },
}

/// Every splat file the scene refers to, loaded or loading.
#[derive(Default)]
pub struct Splats {
    slots: HashMap<PathBuf, Slot>,
}

impl Splats {
    /// Starts loading `path` if it isn't already, and finishes any loads that are done. Returns whether
    /// `path` is still loading.
    pub fn poll(&mut self, gpu: &RenderState, path: &Path, events: &mut Vec<Event>) -> bool {
        let slot = self.slots.entry(path.to_path_buf()).or_insert_with(|| {
            let (tx, rx) = mpsc::channel();
            let file = path.to_path_buf();
            std::thread::Builder::new()
                .name("s2t-splat-load".into())
                .spawn(move || {
                    let _ = tx.send(SplatCloud::load(&file).map_err(|e| e.to_string()));
                })
                .expect("spawn splat loader");
            Slot::Loading(rx)
        });
        let Slot::Loading(rx) = slot else { return false };
        let result = match rx.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty) => return true,
            Err(mpsc::TryRecvError::Disconnected) => Err("the loader stopped unexpectedly".into()),
        };
        *slot = match result.and_then(|cloud| {
            let renderer = SplatRenderer::new(&gpu.device, &cloud).map_err(|e| e.to_string())?;
            let bounds = robust_bounds(&cloud.points);
            Ok(Ready {
                renderer,
                points: cloud.points,
                bounds,
                texture: None,
                hidden: Vec::new(),
                hidden_for: String::new(),
            })
        }) {
            Ok(ready) => {
                events.push(Event::Loaded { path: path.to_path_buf(), count: ready.points.len() });
                Slot::Ready(Box::new(ready))
            }
            Err(error) => {
                events.push(Event::Failed { path: path.to_path_buf(), error: error.clone() });
                Slot::Failed(error)
            }
        };
        false
    }

    /// Hides the Gaussians that `volumes` erase, recomputing the mask only when the volumes changed.
    pub fn apply_erasers(&mut self, gpu: &RenderState, path: &Path, volumes: &[EraserVolume]) {
        let Some(Slot::Ready(ready)) = self.slots.get_mut(path) else { return };
        let key = format!("{volumes:?}");
        if key == ready.hidden_for {
            return;
        }
        ready.hidden = if volumes.is_empty() {
            vec![false; ready.points.len()]
        } else {
            hidden_mask(ready.points.iter().map(|p| p.truncate()), volumes)
        };
        ready.renderer.set_hidden(&gpu.queue, &pack_mask(&ready.hidden));
        ready.hidden_for = key;
    }

    /// How many of a loaded splat's Gaussians the erasers hide.
    pub fn hidden_count(&self, path: &Path) -> Option<usize> {
        match self.slots.get(path) {
            Some(Slot::Ready(r)) => Some(r.hidden.iter().filter(|h| **h).count()),
            _ => None,
        }
    }

    /// Renders a loaded splat at `size` pixels and returns the texture to show, or `None` if it isn't ready.
    pub fn draw(
        &mut self,
        gpu: &RenderState,
        path: &Path,
        camera: &OrbitCamera,
        transform: &Transform,
        size: UVec2,
    ) -> Option<egui::TextureId> {
        let Some(Slot::Ready(ready)) = self.slots.get_mut(path) else { return None };
        let resized = ready.renderer.resize(&gpu.device, size);
        ready.renderer.render(&gpu.device, &gpu.queue, camera, transform);
        let mut renderer = gpu.renderer.write();
        match ready.texture {
            Some(id) if resized => renderer.update_egui_texture_from_wgpu_texture(
                &gpu.device,
                ready.renderer.view(),
                wgpu::FilterMode::Linear,
                id,
            ),
            Some(_) => {}
            None => {
                ready.texture =
                    Some(renderer.register_native_texture(&gpu.device, ready.renderer.view(), wgpu::FilterMode::Linear))
            }
        }
        ready.texture
    }

    /// Renders a loaded splat into another target (a camera tile). Returns false if it isn't loaded.
    pub fn draw_into(
        &mut self,
        gpu: &RenderState,
        path: &Path,
        camera: &OrbitCamera,
        transform: &Transform,
        target: &Target,
    ) -> bool {
        let Some(Slot::Ready(ready)) = self.slots.get_mut(path) else { return false };
        ready.renderer.render_to(&gpu.device, &gpu.queue, camera, transform, target);
        true
    }

    /// The point on a loaded splat under `ray`, within a cone of `cone` radians.
    pub fn pick(&self, path: &Path, transform: &Transform, ray: &Ray, cone: f32) -> Option<Vec3> {
        match self.slots.get(path) {
            Some(Slot::Ready(ready)) => pick_splat(&ready.points, &ready.hidden, transform.matrix(), ray, cone),
            _ => None,
        }
    }

    /// Why a splat failed to load, if it did.
    pub fn error(&self, path: &Path) -> Option<&str> {
        match self.slots.get(path) {
            Some(Slot::Failed(e)) => Some(e),
            _ => None,
        }
    }

    /// A loaded splat's robust centre and radius in world space, for framing the camera on it.
    pub fn world_bounds(&self, path: &Path, transform: &Transform) -> Option<(Vec3, f32)> {
        match self.slots.get(path) {
            Some(Slot::Ready(r)) => Some((transform.apply(r.bounds.0), r.bounds.1 * transform.scale.max_element())),
            _ => None,
        }
    }

    /// A loaded splat's Gaussian centres (opacity in `w`) and which of them the erasers hide.
    pub fn points(&self, path: &Path) -> Option<(&[Vec4], &[bool])> {
        match self.slots.get(path) {
            Some(Slot::Ready(r)) => Some((&r.points, &r.hidden)),
            _ => None,
        }
    }

    /// How many Gaussians a loaded splat has.
    pub fn count(&self, path: &Path) -> Option<usize> {
        match self.slots.get(path) {
            Some(Slot::Ready(r)) => Some(r.points.len()),
            _ => None,
        }
    }
}
