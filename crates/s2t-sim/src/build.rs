//! Compiles a scene into a MuJoCo model.
//!
//! The robot's own MJCF is the starting spec, with its base body moved to the robot entity's pose. Each
//! collision object becomes a world geom (static) or a body with a free joint (dynamic), and each camera
//! entity becomes a MuJoCo camera in the world or on its robot link. Splats aren't physical and are left
//! out; they're composited in at render time.

use crate::assets::{AssetError, robot_xml};
use glam::{Quat, Vec3};
use mujoco_rs::prelude::*;
use s2t_scene::{Entity, EntityId, EntityKind, Mount, Robot, RobotModel, Scene, Shape, Transform};
use std::path::Path;
use std::sync::Arc;

/// Why a scene couldn't become a MuJoCo model.
#[derive(Debug, thiserror::Error)]
pub enum BuildError {
    #[error(transparent)]
    Assets(#[from] AssetError),
    #[error("only one robot per scene is supported for now (found {0})")]
    TooManyRobots(usize),
    #[error("'{0}' is already a name in the robot model; rename the entity")]
    NameClash(String),
    #[error("camera '{camera}' is mounted on link '{link}', which the robot doesn't have")]
    NoSuchLink { camera: String, link: String },
    #[error("MuJoCo: {0}")]
    MuJoCo(#[from] MjEditError),
}

/// What a compiled geom stands for in the scene.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeomSource {
    /// Part of the robot model.
    Robot,
    /// A collision object entity.
    Entity(EntityId),
}

/// A compiled model and, for every geom, where it came from.
pub struct Built {
    pub model: Arc<MjModel>,
    /// One entry per geom, indexed by MuJoCo geom id.
    pub sources: Vec<GeomSource>,
}

/// The geom group for static colliders. MuJoCo renders groups 0 to 2 by default; the bundled robots keep
/// their collision meshes in 3.
pub const HIDDEN_GROUP: i32 = 4;

/// The robot base body in every bundled robot model.
const BASE_BODY: &str = "base";

/// Builds the spec for a scene: see the module docs.
fn spec_for(scene: &Scene) -> Result<(MjSpec, Vec<(String, EntityId)>), BuildError> {
    let robots: Vec<_> = scene
        .entities
        .iter()
        .filter_map(|e| if let EntityKind::Robot(r) = &e.kind { Some((e, r)) } else { None })
        .collect();
    let mut spec = match robots.as_slice() {
        [] => MjSpec::new(),
        [(entity, robot)] => {
            let xml = robot_xml(robot.model)?;
            let mut spec = MjSpec::from_xml(&xml)?;
            // An absolute mesh folder, so the exported MJCF loads from wherever the worker keeps it.
            let meshdir = xml.parent().unwrap_or(Path::new(".")).join(spec.compiler().meshdir());
            let meshdir = meshdir.canonicalize().unwrap_or(meshdir);
            spec.compiler_mut().set_meshdir(&meshdir.to_string_lossy());
            if let Some(base) = spec.body_mut(BASE_BODY) {
                let (pos, quat) = pose(&entity.transform);
                *base.pos_mut() = pos;
                *base.quat_mut() = quat;
            }
            spec
        }
        many => return Err(BuildError::TooManyRobots(many.len())),
    };
    grasp_physics(&mut spec);

    let mut named = Vec::new();
    for e in &scene.entities {
        let (pos, quat) = pose(&e.transform);
        match &e.kind {
            EntityKind::Collider(c) => {
                if spec.body(&e.name).is_some() || spec.geom(&e.name).is_some() {
                    return Err(BuildError::NameClash(e.name.clone()));
                }
                let (kind, size) = geom_shape(c.shape);
                let world = spec.world_body_mut();
                let geom = match c.motion {
                    // Static colliders stand in for real surfaces the splat already shows, so they're kept out
                    // of camera renders.
                    s2t_scene::Motion::Static => {
                        world.add_geom().with_pos(pos).with_quat(quat).with_group(HIDDEN_GROUP)
                    }
                    s2t_scene::Motion::Dynamic { mass_kg } => {
                        let body = world.add_body().with_name(&e.name).with_pos(pos).with_quat(quat);
                        body.add_free_joint();
                        body.add_geom().with_mass(mass_kg as f64)
                    }
                };
                geom.set_name(&e.name)?;
                geom.set_type(kind);
                *geom.size_mut() = size;
                *geom.friction_mut() = [c.friction as f64, 0.005, 0.0001];
                *geom.rgba_mut() = c.rgba;
                named.push((e.name.clone(), e.id));
            }
            EntityKind::Camera(cam) => {
                if spec.camera(&e.name).is_some() {
                    return Err(BuildError::NameClash(e.name.clone()));
                }
                let parent = match &cam.mount {
                    Mount::World => spec.world_body_mut(),
                    Mount::Link { body } => spec
                        .body_mut(body)
                        .ok_or_else(|| BuildError::NoSuchLink { camera: e.name.clone(), link: body.clone() })?,
                };
                parent
                    .add_camera()
                    .with_name(&e.name)
                    .with_pos(pos)
                    .with_quat(quat)
                    .with_fovy(cam.fov_y_deg as f64)
                    .with_resolution([cam.width as i32, cam.height as i32]);
            }
            _ => {}
        }
    }
    Ok((spec, named))
}

/// Compiles the scene into a model ready to simulate.
pub fn build(scene: &Scene) -> Result<Built, BuildError> {
    let (mut spec, named) = spec_for(scene)?;
    let model = spec.compile()?;
    let mut sources = vec![GeomSource::Robot; model.ffi().ngeom as usize];
    for (name, id) in named {
        if let Some(g) = model.name_to_id(MjtObjBase::mjOBJ_GEOM, &name) {
            sources[g] = GeomSource::Entity(id);
        }
    }
    Ok(Built { model: Arc::new(model), sources })
}

/// Just the robot, with its base at the origin: what the viewport draws while editing, placed under the
/// robot entity's transform, without recompiling the whole scene on every edit.
pub fn build_robot(model: RobotModel) -> Result<Built, BuildError> {
    let robot = Entity::new("robot", Transform::default(), EntityKind::Robot(Robot { model }));
    build(&Scene { entities: vec![robot], ..Scene::default() })
}

/// The scene as MJCF text, for the Python worker. Mesh paths stay relative to the robot's folder.
pub fn export_xml(scene: &Scene) -> Result<String, BuildError> {
    let (mut spec, _) = spec_for(scene)?;
    spec.compile()?;
    let mut size = 1 << 16;
    loop {
        match spec.save_xml_string(size) {
            Err(MjEditError::XmlBufferTooSmall { required_size }) => size = required_size + 1,
            other => return Ok(other?),
        }
    }
}

/// A transform's position and MuJoCo-ordered (w, x, y, z) quaternion. Scale isn't physical and is dropped;
/// colliders have already folded theirs into their dimensions.
/// Sets the solver options every scene runs with, in the app and in the worker alike.
///
/// MuJoCo's default pyramidal friction cone lets a squeezed object creep out of the SO-101's tapered jaws
/// (the hand rides up over it). An elliptic cone with a high impedance ratio and a few no-slip iterations
/// holds it, as in pick-101's grasping scenes; with them a scripted top-down pick goes from never working
/// to working every time.
fn grasp_physics(spec: &mut MjSpec) {
    let option = spec.option_mut();
    option.timestep = 0.002;
    option.cone = MjtCone::mjCONE_ELLIPTIC as i32;
    option.impratio = 10.0;
    option.noslip_iterations = 3;
}

fn pose(t: &Transform) -> ([f64; 3], [f64; 4]) {
    let p: Vec3 = t.translation;
    let q: Quat = t.rotation.normalize();
    ([p.x as f64, p.y as f64, p.z as f64], [q.w as f64, q.x as f64, q.y as f64, q.z as f64])
}

/// MuJoCo's geom type and size vector for a shape.
fn geom_shape(shape: Shape) -> (MjtGeomBase, [f64; 3]) {
    let f = |v: f32| v as f64;
    match shape {
        Shape::Box { half_extents: h } => (MjtGeomBase::mjGEOM_BOX, [f(h.x), f(h.y), f(h.z)]),
        Shape::Sphere { radius } => (MjtGeomBase::mjGEOM_SPHERE, [f(radius), 0.0, 0.0]),
        Shape::Capsule { radius, half_length } => (MjtGeomBase::mjGEOM_CAPSULE, [f(radius), f(half_length), 0.0]),
        Shape::Cylinder { radius, half_length } => (MjtGeomBase::mjGEOM_CYLINDER, [f(radius), f(half_length), 0.0]),
        // Zero half sizes mean an infinite plane in both.
        Shape::Plane { half_size } => (MjtGeomBase::mjGEOM_PLANE, [f(half_size.x), f(half_size.y), 0.05]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use s2t_scene::Collider;

    #[test]
    fn the_default_scene_compiles_with_its_cameras() {
        let built = build(&Scene::default()).unwrap();
        let m = &built.model;
        assert_eq!(m.ffi().nu, 6, "six SO-101 actuators");
        assert!(m.name_to_id(MjtObjBase::mjOBJ_CAMERA, "wrist").is_some());
        assert!(m.name_to_id(MjtObjBase::mjOBJ_CAMERA, "front").is_some());
        let desk = m.name_to_id(MjtObjBase::mjOBJ_GEOM, "Desk").unwrap();
        assert!(matches!(built.sources[desk], GeomSource::Entity(_)));
    }

    #[test]
    fn a_wrong_link_is_reported() {
        let mut scene = Scene::default();
        for e in &mut scene.entities {
            if let EntityKind::Camera(c) = &mut e.kind
                && matches!(c.mount, Mount::Link { .. })
            {
                c.mount = Mount::Link { body: "nope".into() };
            }
        }
        assert!(matches!(build(&scene), Err(BuildError::NoSuchLink { .. })));
    }

    #[test]
    fn clashing_names_are_refused() {
        let mut scene = Scene::default();
        scene.add(Entity::new(
            "gripper",
            Transform::default(),
            EntityKind::Collider(Collider::fixed(Shape::DEFAULTS[0])),
        ));
        assert_eq!(scene.entities.last().unwrap().name, "gripper");
        assert!(matches!(build(&scene), Err(BuildError::NameClash(_))));
    }

    #[test]
    fn the_robot_alone_has_no_scene_geoms() {
        let built = build_robot(RobotModel::So101).unwrap();
        assert!(built.sources.iter().all(|s| *s == GeomSource::Robot));
        assert_eq!(built.model.ffi().ncam, 0);
    }

    #[test]
    fn scenes_use_grasp_friendly_friction() {
        let xml = export_xml(&Scene::default()).unwrap();
        let option = xml.lines().find(|l| l.contains("<option")).unwrap_or_default();
        assert!(option.contains("cone=\"elliptic\""), "{option}");
        assert!(option.contains("impratio=\"10\""), "{option}");
        assert!(option.contains("noslip_iterations=\"3\""), "{option}");
    }

    #[test]
    fn export_round_trips_through_mujoco() {
        let xml = export_xml(&Scene::default()).unwrap();
        assert!(xml.contains("name=\"wrist\""), "{xml}");
        // Meshes resolve from anywhere, and the desk is hidden from cameras.
        let meshdir = xml.split("meshdir=\"").nth(1).and_then(|r| r.split('"').next()).unwrap();
        assert!(Path::new(meshdir).join("base_so101_v2.stl").is_file(), "{meshdir}");
        let desk = xml.lines().find(|l| l.contains("name=\"Desk\"")).unwrap();
        assert!(desk.contains("group=\"4\""), "{desk}");
    }
}
