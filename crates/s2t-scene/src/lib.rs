//! The sim2tudio scene document. A scene is a flat list of entities: the splat of your desk, imported meshes,
//! collision objects, the robot, cameras, reference rulers and splat erasers. Everything the studio shows, simulates or
//! renders for a dataset is derived from it, so this crate has no UI, physics or GPU dependency.
//!
//! Conventions: units are metres and kilograms, Z is up, and the world origin is the robot base, which sits on
//! the desk top, so a levelled desk is the plane `z = 0`.

mod calibrate;
mod camera;
mod edit;
mod entity;
mod eraser;
mod scene;
mod shape;
mod transform;

pub use calibrate::{
    CalibError, Level, Plane, ScaleFit, SimilarityFit, base_from_edges, fit_plane, fit_similarity, level_splat,
    solve_scale, suggest_desk_collider,
};
pub use camera::{Camera, Mount};
pub use edit::{Coalesce, Editor, History};
pub use entity::{Entity, EntityId, EntityKind, Mesh, MeshCollision, Robot, RobotModel, Ruler, Splat};
pub use eraser::{EraseMode, Eraser, EraserVolume, hidden_mask, pack_mask};
pub use scene::{FORMAT_VERSION, Scene, SceneError, look_at};
pub use shape::{Collider, Motion, Shape};
pub use transform::Transform;

pub use glam;
