//! Entities: the things a scene is made of.

use crate::{Camera, Collider, Eraser, Transform};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::PathBuf;
use uuid::Uuid;

/// A stable identity that survives renames, undo and save/load.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EntityId(pub Uuid);

impl EntityId {
    /// A fresh random id.
    pub fn new() -> Self {
        Self(Uuid::new_v4())
    }
}

impl Default for EntityId {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Display for EntityId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// One thing in the scene: a name, a placement and what it is.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Entity {
    pub id: EntityId,
    pub name: String,
    pub transform: Transform,
    /// Hidden entities still simulate; they're only left out of the viewport.
    pub visible: bool,
    pub kind: EntityKind,
}

impl Entity {
    /// A visible entity with a fresh id.
    pub fn new(name: impl Into<String>, transform: Transform, kind: EntityKind) -> Self {
        Self { id: EntityId::new(), name: name.into(), transform, visible: true, kind }
    }
}

/// What an entity is.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EntityKind {
    Splat(Splat),
    Mesh(Mesh),
    Collider(Collider),
    Robot(Robot),
    Camera(Camera),
    Ruler(Ruler),
    Eraser(Eraser),
}

impl EntityKind {
    /// A short noun for the outliner and MCP replies.
    pub fn label(&self) -> &'static str {
        match self {
            EntityKind::Splat(_) => "Splat",
            EntityKind::Mesh(_) => "Mesh",
            EntityKind::Collider(c) => c.shape.label(),
            EntityKind::Robot(_) => "Robot",
            EntityKind::Camera(_) => "Camera",
            EntityKind::Ruler(_) => "Ruler",
            EntityKind::Eraser(_) => "Eraser",
        }
    }
}

/// A Gaussian splat used as a static, photoreal background. It has no collision of its own; collision
/// objects are fitted to it. Its transform carries the metric scale the rulers solve for.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Splat {
    /// A `.ply` or `.spz` file.
    pub path: PathBuf,
    /// How close (metres, along the surface normal) splat pixels must be to a static collider for dataset
    /// renders to treat them as that surface. It hides scan fog over plain desks; a clean scan of a cluttered
    /// desk wants it small, so real things standing on the desk still hide simulated objects behind them.
    #[serde(default = "Splat::default_surface_snap")]
    pub surface_snap_m: f32,
}

impl Splat {
    /// The snap distance scenes get when they don't set one, tuned on a foggy scan of a plain table.
    pub const DEFAULT_SURFACE_SNAP_M: f32 = 0.08;

    /// A splat from a file, with the default surface snap.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into(), surface_snap_m: Self::DEFAULT_SURFACE_SNAP_M }
    }

    fn default_surface_snap() -> f32 {
        Self::DEFAULT_SURFACE_SNAP_M
    }
}

/// How an imported mesh collides.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MeshCollision {
    /// Visual only.
    None,
    /// One convex hull around the whole mesh.
    ConvexHull,
    /// An approximate convex decomposition, for concave things like bowls.
    Decomposed,
}

/// An imported triangle mesh (glTF, OBJ or STL).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Mesh {
    pub path: PathBuf,
    pub collision: MeshCollision,
    pub motion: crate::Motion,
}

/// The robots the studio knows how to simulate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RobotModel {
    /// TheRobotStudio SO-101 follower arm.
    So101,
}

impl RobotModel {
    /// The display name.
    pub fn label(self) -> &'static str {
        match self {
            RobotModel::So101 => "SO-101",
        }
    }
}

/// A robot arm whose base frame is the entity transform.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Robot {
    pub model: RobotModel,
}

/// A reference measurement for metric scale: two points on a target entity (usually the splat), stored in
/// that entity's local frame, and the real distance between them as measured with a tape.
///
/// Because the points live in the target's frame, changing the target's scale never invalidates a ruler.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Ruler {
    pub target: EntityId,
    pub a: Vec3,
    pub b: Vec3,
    /// The true length in metres, once you've typed it in.
    pub real_length_m: Option<f32>,
}

impl Ruler {
    /// The distance between the two points in the target's local units.
    pub fn local_length(&self) -> f32 {
        self.a.distance(self.b)
    }
}
