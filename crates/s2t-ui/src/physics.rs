//! The app's side of physics: the robot drawn at rest while editing, the running simulation while playing,
//! and the GPU layer the robot's meshes render into.
//!
//! Editing never recompiles the scene. The robot alone is compiled once and drawn under the robot entity's
//! transform; Play compiles the whole scene into a fresh simulation, and Reset compiles it again so edits
//! made meanwhile take effect. The logic lives in `s2t-sim`; this module only keeps the state and uploads.

use eframe::egui_wgpu::RenderState;
use eframe::wgpu;
use glam::{Mat4, UVec2};
use s2t_render::{MeshInstance, MeshRenderer, OrbitCamera, Target, flat_vertices};
use s2t_scene::{EntityId, EntityKind, Scene};
use s2t_sim::Sim;

/// Physics state for the app.
#[derive(Default)]
pub struct Physics {
    /// The robot alone at its zero pose, compiled on first use; an error is kept so it's reported once.
    rest: Option<Result<Sim, String>>,
    /// The simulation started by Play, until Stop.
    pub running: Option<Sim>,
    /// Whether the running simulation advances each frame.
    pub playing: bool,
    renderer: Option<MeshRenderer>,
    texture: Option<egui::TextureId>,
}

/// The robot entity's base transform (rotation and translation; robots are never scaled).
fn robot_base(scene: &Scene) -> Option<Mat4> {
    scene
        .entities
        .iter()
        .find(|e| matches!(e.kind, EntityKind::Robot(_)))
        .map(|e| Mat4::from_rotation_translation(e.transform.rotation, e.transform.translation))
}

impl Physics {
    /// Compiles the rest model if the scene has a robot and it isn't compiled yet. Returns an error the
    /// first time compiling fails, for the console.
    pub fn prepare(&mut self, scene: &Scene) -> Option<String> {
        if self.rest.is_some() {
            return None;
        }
        let model = scene.entities.iter().find_map(|e| match &e.kind {
            EntityKind::Robot(r) => Some(r.model),
            _ => None,
        })?;
        let rest = s2t_sim::build_robot(model).map(Sim::new).map_err(|e| e.to_string());
        let error = rest.as_ref().err().cloned();
        self.rest = Some(rest);
        error
    }

    /// Starts or resumes the simulation, compiling the scene if it isn't running yet.
    pub fn play(&mut self, scene: &Scene) -> Result<(), String> {
        if self.running.is_none() {
            self.running = Some(Sim::new(s2t_sim::build(scene).map_err(|e| e.to_string())?));
        }
        self.playing = true;
        Ok(())
    }

    /// Recompiles the scene and starts over from it, keeping play or pause.
    pub fn reset(&mut self, scene: &Scene) -> Result<(), String> {
        self.running = Some(Sim::new(s2t_sim::build(scene).map_err(|e| e.to_string())?));
        Ok(())
    }

    /// Ends the simulation and goes back to editing.
    pub fn stop(&mut self) {
        self.running = None;
        self.playing = false;
    }

    /// Advances a playing simulation by a frame's worth of time.
    pub fn tick(&mut self, dt: f64) {
        if self.playing
            && let Some(sim) = &mut self.running
        {
            sim.advance(dt);
        }
    }

    /// Where a robot link is in the world: from the simulation while it runs, else at rest under the robot.
    pub fn link_pose(&self, scene: &Scene, link: &str) -> Option<Mat4> {
        match &self.running {
            Some(sim) => sim.body_pose(link),
            None => Some(robot_base(scene)? * self.rest.as_ref()?.as_ref().ok()?.body_pose(link)?),
        }
    }

    /// Where a dynamic collision object has moved to in the running simulation.
    pub fn collider_pose(&self, id: EntityId) -> Option<Mat4> {
        self.running.as_ref()?.entity_pose(id)
    }

    fn instances(&self, scene: &Scene) -> Vec<MeshInstance> {
        let (visuals, base) = match (&self.running, &self.rest) {
            (Some(sim), _) => (sim.visuals(), Mat4::IDENTITY),
            (None, Some(Ok(rest))) => match robot_base(scene) {
                Some(base) => (rest.visuals(), base),
                None => return Vec::new(),
            },
            _ => return Vec::new(),
        };
        let visible = scene.entities.iter().any(|e| e.visible && matches!(e.kind, EntityKind::Robot(_)));
        if !visible {
            return Vec::new();
        }
        visuals
            .into_iter()
            .map(|v| MeshInstance { mesh: v.mesh, world: base * v.world, color: v.rgba, texture: None })
            .collect()
    }

    /// The mesh renderer, created with the robot's meshes on first use.
    fn renderer(&mut self, gpu: &RenderState) -> Option<&mut MeshRenderer> {
        if self.renderer.is_none() {
            // Every model's meshes come from the robot's own MJCF, so the rest model's mesh list is the same as
            // the running one's.
            let sim = self.running.as_ref().or(self.rest.as_ref().and_then(|r| r.as_ref().ok()))?;
            let meshes: Vec<_> =
                sim.meshes().iter().map(|m| flat_vertices(&m.positions, &m.triangles, &m.uvs)).collect();
            let mut r = MeshRenderer::new(&gpu.device, &gpu.queue);
            r.set_meshes(&gpu.device, &meshes);
            self.renderer = Some(r);
        }
        self.renderer.as_mut()
    }

    /// Renders the robot's meshes for the viewport and returns the texture to lay over it, if there's
    /// anything to draw.
    pub fn draw(
        &mut self,
        gpu: &RenderState,
        scene: &Scene,
        camera: &OrbitCamera,
        size: UVec2,
    ) -> Option<egui::TextureId> {
        let instances = self.instances(scene);
        if instances.is_empty() {
            return None;
        }
        let renderer = self.renderer(gpu)?;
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

    /// Draws the robot over a camera tile that already holds the splat, or over `clear` when it doesn't.
    pub fn draw_over(
        &mut self,
        gpu: &RenderState,
        scene: &Scene,
        camera: &OrbitCamera,
        target: &Target,
        clear: Option<[f32; 4]>,
    ) {
        let instances = self.instances(scene);
        match self.renderer(gpu) {
            Some(renderer) => renderer.render_over(&gpu.device, &gpu.queue, camera, &instances, target, clear),
            // No robot model at all: still clear the tile so it isn't garbage.
            None if clear.is_some() => {
                let mut r = MeshRenderer::new(&gpu.device, &gpu.queue);
                r.render_over(&gpu.device, &gpu.queue, camera, &[], target, clear);
            }
            None => {}
        }
    }
}
