//! Camera preview tiles: what each scene camera sees, drawn small in a corner of the viewport. A tile is the
//! splat rendered from the camera's pose with the robot's meshes drawn over it, so you can aim the cameras
//! against the real desk. It's the viewport's renderer, not the policy view: the worker's composite is what
//! goes into datasets.

use eframe::egui_wgpu::RenderState;
use eframe::wgpu;
use glam::UVec2;
use s2t_render::Target;
use s2t_scene::EntityId;
use std::collections::HashMap;

/// Each camera's tile target and the egui texture showing it.
pub struct Tiles {
    /// Whether tiles are drawn at all.
    pub shown: bool,
    slots: HashMap<EntityId, (Target, egui::TextureId)>,
}

impl Default for Tiles {
    fn default() -> Self {
        Self { shown: true, slots: HashMap::new() }
    }
}

impl Tiles {
    /// The target for a camera's tile at `size` pixels, and the texture that shows it.
    pub fn slot(&mut self, gpu: &RenderState, id: EntityId, size: UVec2) -> (&Target, egui::TextureId) {
        let mut renderer = gpu.renderer.write();
        let (target, texture) = self.slots.entry(id).or_insert_with(|| {
            let target = Target::new(&gpu.device, size);
            let texture = renderer.register_native_texture(&gpu.device, target.view(), wgpu::FilterMode::Linear);
            (target, texture)
        });
        if target.resize(&gpu.device, size) {
            renderer.update_egui_texture_from_wgpu_texture(
                &gpu.device,
                target.view(),
                wgpu::FilterMode::Linear,
                *texture,
            );
        }
        (target, *texture)
    }

    /// Frees the tiles of cameras that no longer exist.
    pub fn retain(&mut self, gpu: &RenderState, alive: impl Fn(EntityId) -> bool) {
        let mut renderer = gpu.renderer.write();
        self.slots.retain(|id, (_, texture)| {
            let keep = alive(*id);
            if !keep {
                renderer.free_texture(texture);
            }
            keep
        });
    }
}
