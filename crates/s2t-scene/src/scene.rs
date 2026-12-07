//! The scene itself and its file format (pretty JSON, one file per scene).

use crate::{Camera, Collider, Entity, EntityId, EntityKind, Mount, Robot, RobotModel, Shape, Transform};
use glam::{EulerRot, Quat, Vec3};
use serde::{Deserialize, Serialize};
use std::{fs, io, path::Path};

/// The current file format version. Bump it and add a migration when the format changes incompatibly.
pub const FORMAT_VERSION: u32 = 1;

/// Why a scene file couldn't be read or written.
#[derive(Debug, thiserror::Error)]
pub enum SceneError {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error("scene file is not valid: {0}")]
    Json(#[from] serde_json::Error),
    #[error("scene file is version {0}, newer than this build understands ({FORMAT_VERSION})")]
    TooNew(u32),
}

/// A whole scene: every entity, in outliner order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Scene {
    pub version: u32,
    pub name: String,
    pub entities: Vec<Entity>,
}

impl Default for Scene {
    /// A starter scene: an SO-101 at the origin on a desk-sized static box, with the wrist camera from the
    /// SO-101 model and one front camera looking back at the arm.
    fn default() -> Self {
        let desk = Entity::new(
            "Desk",
            Transform::from_translation(Vec3::new(0.15, 0.0, -0.02)),
            EntityKind::Collider(Collider::fixed(Shape::Box { half_extents: Vec3::new(0.6, 0.4, 0.02) })),
        );
        let robot = Entity::new("SO-101", Transform::IDENTITY, EntityKind::Robot(Robot { model: RobotModel::So101 }));
        // The pose and field of view of `wrist_cam` in the SO-101 MJCF, relative to the gripper body.
        let wrist = Entity::new(
            "wrist",
            Transform {
                translation: Vec3::new(0.008, -0.065, -0.019),
                rotation: Quat::from_euler(EulerRot::XYZ, 0.398, 0.0, std::f32::consts::PI),
                scale: Vec3::ONE,
            },
            EntityKind::Camera(Camera {
                fov_y_deg: 70.5,
                width: 640,
                height: 480,
                mount: Mount::Link { body: "gripper".into() },
            }),
        );
        let front_pos = Vec3::new(0.55, 0.0, 0.35);
        let front = Entity::new(
            "front",
            Transform {
                translation: front_pos,
                rotation: look_at(front_pos, Vec3::new(0.15, 0.0, 0.05)),
                scale: Vec3::ONE,
            },
            EntityKind::Camera(Camera { fov_y_deg: 60.0, width: 640, height: 480, mount: Mount::World }),
        );
        Self { version: FORMAT_VERSION, name: "Untitled".into(), entities: vec![desk, robot, wrist, front] }
    }
}

/// The rotation that points a camera (looking down -Z, +Y up) from `eye` at `target`, keeping world +Z up.
pub fn look_at(eye: Vec3, target: Vec3) -> Quat {
    let forward = (target - eye).normalize();
    let right = forward.cross(Vec3::Z).normalize();
    let up = right.cross(forward);
    Quat::from_mat3(&glam::Mat3::from_cols(right, up, -forward))
}

impl Scene {
    /// An empty scene with no entities at all.
    pub fn empty(name: impl Into<String>) -> Self {
        Self { version: FORMAT_VERSION, name: name.into(), entities: Vec::new() }
    }

    /// The entity with this id.
    pub fn get(&self, id: EntityId) -> Option<&Entity> {
        self.entities.iter().find(|e| e.id == id)
    }

    /// The entity with this id, for editing.
    pub fn get_mut(&mut self, id: EntityId) -> Option<&mut Entity> {
        self.entities.iter_mut().find(|e| e.id == id)
    }

    /// The first entity with this name.
    pub fn by_name(&self, name: &str) -> Option<&Entity> {
        self.entities.iter().find(|e| e.name == name)
    }

    /// Adds an entity, renaming it if the name is taken, and returns its id.
    pub fn add(&mut self, mut entity: Entity) -> EntityId {
        entity.name = self.unique_name(&entity.name);
        let id = entity.id;
        self.entities.push(entity);
        id
    }

    /// Removes an entity and any rulers or erasers attached to it. Returns whether it existed.
    pub fn remove(&mut self, id: EntityId) -> bool {
        let before = self.entities.len();
        self.entities.retain(|e| {
            e.id != id
                && !matches!(&e.kind, EntityKind::Ruler(r) if r.target == id)
                && !matches!(&e.kind, EntityKind::Eraser(r) if r.target == id)
        });
        self.entities.len() != before
    }

    /// `base` if no entity uses it, otherwise `base 2`, `base 3`, ...
    pub fn unique_name(&self, base: &str) -> String {
        if self.by_name(base).is_none() {
            return base.to_string();
        }
        (2..).map(|n| format!("{base} {n}")).find(|n| self.by_name(n).is_none()).expect("unbounded")
    }

    /// The rulers that measure `target`.
    pub fn rulers_for(&self, target: EntityId) -> impl Iterator<Item = &crate::Ruler> {
        self.entities.iter().filter_map(move |e| match &e.kind {
            EntityKind::Ruler(r) if r.target == target => Some(r),
            _ => None,
        })
    }

    /// The eraser volumes on splat `target`, ready for [`crate::hidden_mask`].
    pub fn eraser_volumes(&self, target: EntityId) -> Vec<crate::EraserVolume> {
        self.entities
            .iter()
            .filter_map(|e| match &e.kind {
                EntityKind::Eraser(r) if r.target == target => Some(crate::EraserVolume::new(r, &e.transform)),
                _ => None,
            })
            .collect()
    }

    /// Moves the world so that `new_origin` (a pose in the current world) becomes the origin: every entity
    /// placed in the world is moved rigidly, so they all keep their places relative to each other. Robots
    /// end up exactly at the origin; link-mounted cameras, rulers and erasers ride along with what they're
    /// attached to.
    pub fn reanchor(&mut self, new_origin: &Transform) {
        let to_new = Transform { scale: Vec3::ONE, ..*new_origin }.matrix().inverse();
        for e in &mut self.entities {
            let world_placed = match &e.kind {
                EntityKind::Camera(c) => matches!(c.mount, Mount::World),
                EntityKind::Ruler(_) | EntityKind::Eraser(_) => false,
                _ => true,
            };
            if world_placed {
                let scale = e.transform.scale;
                let moved = Transform::from_matrix(to_new * Transform { scale: Vec3::ONE, ..e.transform }.matrix());
                e.transform = Transform { scale, ..moved };
            }
            if let EntityKind::Robot(_) = e.kind {
                // Exactly, not just to rounding error.
                if e.transform.translation.length() < 1e-4 {
                    e.transform.translation = Vec3::ZERO;
                }
            }
        }
    }

    /// Reads a scene file.
    pub fn load(path: &Path) -> Result<Self, SceneError> {
        let scene: Scene = serde_json::from_str(&fs::read_to_string(path)?)?;
        if scene.version > FORMAT_VERSION {
            return Err(SceneError::TooNew(scene.version));
        }
        Ok(scene)
    }

    /// Writes a scene file, through a temporary file so a crash never leaves half a scene on disk.
    pub fn save(&self, path: &Path) -> Result<(), SceneError> {
        let tmp = path.with_extension("tmp");
        fs::write(&tmp, serde_json::to_string_pretty(self)?)?;
        fs::rename(&tmp, path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Ruler;

    #[test]
    fn save_and_load_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("desk.s2t.json");
        let scene = Scene::default();
        scene.save(&path).unwrap();
        assert_eq!(Scene::load(&path).unwrap(), scene);
    }

    #[test]
    fn names_stay_unique() {
        let mut scene = Scene::empty("t");
        let cube =
            || Entity::new("Box", Transform::IDENTITY, EntityKind::Collider(Collider::fixed(Shape::DEFAULTS[0])));
        scene.add(cube());
        scene.add(cube());
        scene.add(cube());
        let names: Vec<_> = scene.entities.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names, ["Box", "Box 2", "Box 3"]);
    }

    #[test]
    fn removing_a_target_removes_its_rulers() {
        let mut scene = Scene::empty("t");
        let splat =
            scene.add(Entity::new("Desk splat", Transform::IDENTITY, EntityKind::Splat(crate::Splat::new("desk.ply"))));
        let ruler = Ruler { target: splat, a: Vec3::ZERO, b: Vec3::X, real_length_m: Some(1.0) };
        scene.add(Entity::new("Ruler", Transform::IDENTITY, EntityKind::Ruler(ruler)));
        assert_eq!(scene.rulers_for(splat).count(), 1);
        assert!(scene.remove(splat));
        assert!(scene.entities.is_empty());
    }

    #[test]
    fn erasers_ride_with_their_splat_and_go_with_it() {
        let mut scene = Scene::empty("t");
        let splat =
            scene.add(Entity::new("Desk splat", Transform::IDENTITY, EntityKind::Splat(crate::Splat::new("d.ply"))));
        let eraser =
            crate::Eraser { target: splat, shape: Shape::Sphere { radius: 0.1 }, mode: crate::EraseMode::Erase };
        let pose = Transform::from_translation(Vec3::X);
        scene.add(Entity::new("Eraser", pose, EntityKind::Eraser(eraser)));
        // Re-anchoring moves the splat, not the eraser's pose within it.
        scene.reanchor(&Transform::from_translation(Vec3::new(0.3, 0.0, 0.0)));
        assert_eq!(scene.by_name("Eraser").unwrap().transform, pose);
        assert_eq!(scene.eraser_volumes(splat).len(), 1);
        assert!(scene.remove(splat));
        assert!(scene.entities.is_empty());
    }

    #[test]
    fn look_at_points_minus_z_at_the_target() {
        let eye = Vec3::new(1.0, 0.0, 1.0);
        let q = look_at(eye, Vec3::ZERO);
        assert!((q * -Vec3::Z).abs_diff_eq((-eye).normalize(), 1e-5));
        assert!((q * Vec3::Y).z > 0.0);
    }

    #[test]
    fn reanchoring_keeps_relative_placement() {
        let mut scene = Scene::default();
        let base = Transform {
            translation: Vec3::new(0.4, -0.2, 0.0),
            rotation: Quat::from_rotation_z(0.7),
            scale: Vec3::ONE,
        };
        let desk_before = scene.by_name("Desk").unwrap().transform;
        let wrist_before = scene.by_name("wrist").unwrap().transform;
        scene.reanchor(&base);
        let desk = scene.by_name("Desk").unwrap().transform;
        // The desk is where the old world put it, seen from the new origin.
        let expected = base.matrix().inverse().transform_point3(desk_before.translation);
        assert!(desk.translation.abs_diff_eq(expected, 1e-5));
        // Link-mounted cameras stay relative to their link.
        assert_eq!(scene.by_name("wrist").unwrap().transform, wrist_before);
        // Reanchoring at the inverse puts things back.
        let back = Transform::from_matrix(base.matrix().inverse());
        scene.reanchor(&back);
        assert!(scene.by_name("Desk").unwrap().transform.translation.abs_diff_eq(desk_before.translation, 1e-5));
    }

    #[test]
    fn newer_files_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("future.json");
        let mut scene = Scene::empty("t");
        scene.version = FORMAT_VERSION + 1;
        scene.save(&path).unwrap();
        assert!(matches!(Scene::load(&path), Err(SceneError::TooNew(_))));
    }
}
