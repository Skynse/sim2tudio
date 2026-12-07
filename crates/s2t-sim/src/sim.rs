//! A running simulation: the compiled model, its state, and what the viewport needs to draw it.

use crate::build::{Built, GeomSource};
use glam::{Mat3, Mat4, Vec3};
use mujoco_rs::prelude::*;
use s2t_scene::EntityId;
use std::sync::Arc;

/// The longest stretch one call to [`Sim::advance`] will simulate, so a stalled frame can't freeze the app
/// catching up.
const MAX_CATCH_UP_S: f64 = 0.1;

/// One geom's world placement and how to draw it.
#[derive(Clone, Copy, Debug)]
pub struct GeomPose {
    pub source: GeomSource,
    /// World transform of the geom frame.
    pub world: Mat4,
    /// MuJoCo's geom type.
    pub kind: MjtGeomBase,
    /// MuJoCo's size vector (meaning depends on the type).
    pub size: Vec3,
    /// Index into [`Sim::meshes`] for mesh geoms.
    pub mesh: Option<usize>,
    pub rgba: [f32; 4],
    /// MuJoCo's visibility group: the robot's visual meshes are group 2, its collision meshes group 3.
    pub group: i32,
}

/// One mesh's triangles, in the geom's frame.
#[derive(Clone, Debug, Default)]
pub struct MeshData {
    pub positions: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    /// Texture coordinates for each triangle corner (three per triangle, in order), or empty when untextured.
    pub uvs: Vec<[f32; 2]>,
}

/// A robot mesh to draw: which mesh, where in the world, and its colour.
#[derive(Clone, Copy, Debug)]
pub struct Visual {
    pub mesh: usize,
    pub world: Mat4,
    pub rgba: [f32; 4],
}

/// MuJoCo's visibility group for visual meshes, by the onshape-to-robot convention the bundled robots use.
const VISUAL_GROUP: i32 = 2;

/// A simulation of a compiled scene.
pub struct Sim {
    model: Arc<MjModel>,
    data: MjData<Arc<MjModel>>,
    sources: Vec<GeomSource>,
}

impl Sim {
    /// Starts a simulation at the model's initial state.
    pub fn new(built: Built) -> Self {
        let mut data = MjData::new(built.model.clone());
        data.forward();
        Self { model: built.model, data, sources: built.sources }
    }

    /// Simulated seconds since the start or the last reset.
    pub fn time(&self) -> f64 {
        self.data.time()
    }

    /// Steps the physics forward by about `dt` seconds of simulated time (at most a tenth of a second).
    pub fn advance(&mut self, dt: f64) {
        let target = self.data.time() + dt.clamp(0.0, MAX_CATCH_UP_S);
        while self.data.time() < target {
            self.data.step();
        }
    }

    /// Back to the initial state: objects where the scene put them, the arm at its zero pose.
    pub fn reset(&mut self) {
        self.data.reset();
        self.data.forward();
    }

    /// The joint positions, in MuJoCo's order (the same in the exported MJCF).
    pub fn qpos(&self) -> Vec<f64> {
        self.data.qpos().to_vec()
    }

    /// Puts the joints at `qpos` (radians, MuJoCo's order; extra values are ignored) and updates where
    /// every link is, without stepping physics. Shows a pose read from elsewhere, such as the real arm.
    pub fn set_qpos(&mut self, qpos: &[f64]) {
        for (q, v) in self.data.qpos_mut().iter_mut().zip(qpos) {
            *q = *v;
        }
        self.data.forward();
    }

    /// Actuator names and control ranges, in actuator order.
    pub fn actuators(&self) -> Vec<(String, [f64; 2])> {
        let ranges = self.model.actuator_ctrlrange();
        (0..self.model.ffi().nu as usize)
            .map(|i| (self.model.id_to_name(MjtObjBase::mjOBJ_ACTUATOR, i).unwrap_or_default().to_string(), ranges[i]))
            .collect()
    }

    /// The current control targets, one per actuator.
    pub fn controls(&self) -> &[f64] {
        self.data.ctrl()
    }

    /// Sets one actuator's control target (a joint angle in radians for the SO-101's position servos).
    pub fn set_control(&mut self, actuator: usize, value: f64) {
        if let Some(c) = self.data.ctrl_mut().get_mut(actuator) {
            *c = value;
        }
    }

    /// Every geom's current placement.
    pub fn geoms(&self) -> Vec<GeomPose> {
        let m = &self.model;
        let (types, sizes, data_ids, rgba, groups, mat_ids) =
            (m.geom_type(), m.geom_size(), m.geom_dataid(), m.geom_rgba(), m.geom_group(), m.geom_matid());
        let mat_rgba = m.mat_rgba();
        let (xpos, xmat) = (self.data.geom_xpos(), self.data.geom_xmat());
        (0..self.sources.len())
            .map(|g| {
                let r = xmat[g].map(|v| v as f32);
                // MuJoCo's xmat is row-major.
                let rot = Mat3::from_cols_array(&r).transpose();
                let p = Vec3::new(xpos[g][0] as f32, xpos[g][1] as f32, xpos[g][2] as f32);
                let kind = types[g];
                GeomPose {
                    source: self.sources[g],
                    world: Mat4::from_rotation_translation(glam::Quat::from_mat3(&rot), p),
                    kind,
                    size: Vec3::new(sizes[g][0] as f32, sizes[g][1] as f32, sizes[g][2] as f32),
                    mesh: (kind == MjtGeomBase::mjGEOM_MESH && data_ids[g] >= 0).then_some(data_ids[g] as usize),
                    rgba: if mat_ids[g] >= 0 { mat_rgba[mat_ids[g] as usize] } else { rgba[g] },
                    group: groups[g],
                }
            })
            .collect()
    }

    /// The robot's visual meshes where they are now. Models without a visual group show all their meshes.
    pub fn visuals(&self) -> Vec<Visual> {
        let geoms = self.geoms();
        let has_visual_group = geoms.iter().any(|g| g.group == VISUAL_GROUP && g.mesh.is_some());
        geoms
            .into_iter()
            .filter(|g| g.source == GeomSource::Robot && (!has_visual_group || g.group == VISUAL_GROUP))
            .filter_map(|g| Some(Visual { mesh: g.mesh?, world: g.world, rgba: g.rgba }))
            .collect()
    }

    /// The world pose of a body (a robot link), for things mounted on it.
    pub fn body_pose(&self, name: &str) -> Option<Mat4> {
        let id = self.model.name_to_id(MjtObjBase::mjOBJ_BODY, name)?;
        let (p, q) = (self.data.xpos()[id], self.data.xquat()[id]);
        let rotation = glam::Quat::from_xyzw(q[1] as f32, q[2] as f32, q[3] as f32, q[0] as f32);
        Some(Mat4::from_rotation_translation(rotation, Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32)))
    }

    /// The world pose of a dynamic collision object's geom, while it's moving.
    pub fn entity_pose(&self, id: EntityId) -> Option<Mat4> {
        self.geoms().into_iter().find(|g| g.source == GeomSource::Entity(id)).map(|g| g.world)
    }

    /// Every mesh in the model, indexed as [`GeomPose::mesh`].
    pub fn meshes(&self) -> Vec<MeshData> {
        let m = &self.model;
        let (vert, face) = (m.mesh_vert(), m.mesh_face());
        let (vadr, vnum, fadr, fnum) = (m.mesh_vertadr(), m.mesh_vertnum(), m.mesh_faceadr(), m.mesh_facenum());
        (0..m.ffi().nmesh as usize)
            .map(|i| {
                let (v0, f0) = (vadr[i] as usize, fadr[i] as usize);
                MeshData {
                    positions: vert[v0..v0 + vnum[i] as usize].to_vec(),
                    triangles: face[f0..f0 + fnum[i] as usize].iter().map(|f| f.map(|v| v as u32)).collect(),
                    uvs: Vec::new(),
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build;
    use s2t_scene::{Collider, Entity, EntityKind, Scene, Shape, Transform};

    #[test]
    fn a_dropped_cube_comes_to_rest_on_the_desk() {
        let mut scene = Scene::default();
        let cube = scene.add(Entity::new(
            "Cube",
            Transform { translation: Vec3::new(0.25, 0.0, 0.2), ..Default::default() },
            EntityKind::Collider(Collider::dynamic(Shape::Box { half_extents: Vec3::splat(0.02) }, 0.05)),
        ));
        let mut sim = Sim::new(build(&scene).unwrap());
        for _ in 0..30 {
            sim.advance(0.1);
        }
        let z = sim.entity_pose(cube).unwrap().w_axis.z;
        assert!((z - 0.02).abs() < 0.003, "cube centre at z = {z}, expected it resting on z = 0");
        sim.reset();
        assert!((sim.entity_pose(cube).unwrap().w_axis.z - 0.2).abs() < 1e-5);
    }

    #[test]
    fn the_arm_follows_its_controls() {
        let mut sim = Sim::new(build(&Scene::default()).unwrap());
        assert_eq!(sim.actuators()[0].0, "shoulder_pan");
        sim.set_control(0, 0.5);
        for _ in 0..20 {
            sim.advance(0.1);
        }
        let pan = sim.data.qpos()[0];
        assert!((pan - 0.5).abs() < 0.05, "shoulder pan at {pan}");
    }

    #[test]
    fn a_pose_set_from_outside_moves_the_links() {
        let mut sim = Sim::new(crate::build_robot(s2t_scene::RobotModel::So101).unwrap());
        let before = sim.body_pose("gripper").unwrap().w_axis;
        sim.set_qpos(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert!((sim.qpos()[0] - 1.0).abs() < 1e-12);
        let after = sim.body_pose("gripper").unwrap().w_axis;
        assert!((after - before).truncate().length() > 0.05, "the gripper didn't move: {before} -> {after}");
        assert!((after.z - before.z).abs() < 1e-4, "panning shouldn't change the gripper's height");
    }

    #[test]
    fn the_wrist_camera_rides_on_the_gripper() {
        let sim = Sim::new(build(&Scene::default()).unwrap());
        let gripper = sim.body_pose("gripper").unwrap();
        let cam = sim.model.name_to_id(MjtObjBase::mjOBJ_CAMERA, "wrist").unwrap();
        let cam_pos = sim.data.cam_xpos()[cam];
        let offset = Vec3::new(cam_pos[0] as f32, cam_pos[1] as f32, cam_pos[2] as f32) - gripper.w_axis.truncate();
        // The scene's wrist camera sits a few centimetres from the gripper origin, not somewhere else.
        assert!(offset.length() < 0.1, "{offset}");
        assert!(gripper.w_axis.z > 0.1, "the arm stands up from the base");
    }

    #[test]
    fn robot_meshes_are_exposed_in_metres() {
        let sim = Sim::new(build(&Scene::default()).unwrap());
        let meshes = sim.meshes();
        assert!(meshes.len() >= 10);
        let visual = sim.geoms().into_iter().filter(|g| g.group == 2 && g.mesh.is_some()).count();
        assert!(visual >= 10);
        assert!(sim.visuals().len() >= 10);
        assert!(sim.visuals().iter().all(|v| v.mesh < meshes.len()));
        // Metre-scale: no vertex of the arm is further than half a metre from its geom frame.
        assert!(meshes.iter().flat_map(|m| &m.positions).all(|p| Vec3::from(*p).length() < 0.5));
    }
}
