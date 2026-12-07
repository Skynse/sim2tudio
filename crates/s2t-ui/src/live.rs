//! The viewport's live view of a generate run: every episode the worker is screening, drawn side by side on a
//! grid while it plays. The slots, their poses and the meshes are `s2t_sim::LiveGrid`'s; this module keeps the
//! GPU layer they draw into and feeds it the worker's reports.

use eframe::egui_wgpu::RenderState;
use eframe::wgpu;
use glam::UVec2;
use s2t_jobs::Live;
use s2t_render::{MeshInstance, MeshRenderer, OrbitCamera, flat_vertices};
use s2t_sim::LiveGrid;

/// The live grid and its mesh layer.
pub struct LiveView {
    pub grid: LiveGrid,
    /// Whether the viewport shows the grid while a run streams it.
    pub shown: bool,
    renderer: Option<MeshRenderer>,
    texture: Option<egui::TextureId>,
    /// Whether a model failed to load this run (reported once).
    failed: bool,
}

impl Default for LiveView {
    fn default() -> Self {
        LiveView { grid: LiveGrid::default(), shown: true, renderer: None, texture: None, failed: false }
    }
}

impl LiveView {
    /// Whether the viewport should draw the grid instead of the scene's robot.
    pub fn active(&self) -> bool {
        self.shown && !self.grid.is_empty()
    }

    /// Takes in one report from the worker. Returns an error for the console the first time a model won't load.
    pub fn apply(&mut self, event: Live) -> Option<String> {
        match event {
            Live::Start { slot, seed, geoms } => match self.grid.start(slot, seed, &geoms) {
                Ok(()) => None,
                Err(e) if !self.failed => {
                    self.failed = true;
                    Some(format!("Can't show a live episode: {e}"))
                }
                Err(_) => None,
            },
            Live::Pose { slot, poses } => {
                self.grid.pose(slot, &poses);
                None
            }
            Live::End { slot, seed, success } => {
                self.grid.end(slot, seed, success);
                None
            }
        }
    }

    /// The run ended: the viewport goes back to the scene.
    pub fn finish(&mut self) {
        self.grid.clear();
        self.failed = false;
    }

    /// Renders the grid for the viewport and returns the texture to lay over it.
    pub fn draw(&mut self, gpu: &RenderState, camera: &OrbitCamera, size: UVec2) -> Option<egui::TextureId> {
        let renderer = self.renderer.get_or_insert_with(|| MeshRenderer::new(&gpu.device, &gpu.queue));
        let new: Vec<_> =
            self.grid.take_new_meshes().iter().map(|m| flat_vertices(&m.positions, &m.triangles, &m.uvs)).collect();
        if !new.is_empty() {
            renderer.add_meshes(&gpu.device, &new);
        }
        // The grid hands textures out in index order, so the renderer's indices match its own.
        for t in self.grid.take_new_textures() {
            renderer.add_texture(&gpu.device, &gpu.queue, t.width, t.height, &t.rgba);
        }
        let instances: Vec<_> = self
            .grid
            .instances()
            .into_iter()
            .map(|i| MeshInstance { mesh: i.mesh, world: i.world, color: i.rgba, texture: i.texture })
            .collect();
        let resized = renderer.resize(&gpu.device, size);
        renderer.render(&gpu.device, &gpu.queue, camera, &instances);
        let view = renderer.view().clone();
        let mut egui_renderer = gpu.renderer.write();
        match self.texture {
            Some(id) if resized => {
                egui_renderer.update_egui_texture_from_wgpu_texture(&gpu.device, &view, wgpu::FilterMode::Linear, id)
            }
            Some(_) => {}
            None => {
                self.texture = Some(egui_renderer.register_native_texture(&gpu.device, &view, wgpu::FilterMode::Linear))
            }
        }
        self.texture
    }
}
