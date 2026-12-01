//! Collision objects: the boxes, spheres, capsules, cylinders and planes you drop into the splat so the
//! simulator knows where the desk, the monitor stand or a mug actually is. Each one becomes one MuJoCo geom.

use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

/// A collision primitive in its own frame, centred on the origin. Capsules and cylinders run along local Z,
/// as MuJoCo's do.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Shape {
    Box {
        half_extents: Vec3,
    },
    Sphere {
        radius: f32,
    },
    Capsule {
        radius: f32,
        half_length: f32,
    },
    Cylinder {
        radius: f32,
        half_length: f32,
    },
    /// A flat, one-sided plane facing +Z. A zero half size means infinite.
    Plane {
        half_size: Vec2,
    },
}

impl Shape {
    /// Every kind, with a sensible desk-sized default, in the order the Add menu lists them.
    pub const DEFAULTS: [Shape; 5] = [
        Shape::Box { half_extents: Vec3::splat(0.025) },
        Shape::Sphere { radius: 0.025 },
        Shape::Capsule { radius: 0.015, half_length: 0.03 },
        Shape::Cylinder { radius: 0.03, half_length: 0.04 },
        Shape::Plane { half_size: Vec2::splat(0.5) },
    ];

    /// The name shown in menus and used for new entities.
    pub fn label(&self) -> &'static str {
        match self {
            Shape::Box { .. } => "Box",
            Shape::Sphere { .. } => "Sphere",
            Shape::Capsule { .. } => "Capsule",
            Shape::Cylinder { .. } => "Cylinder",
            Shape::Plane { .. } => "Plane",
        }
    }

    /// The shape after a scale gizmo stretched it by `s`. MuJoCo geoms can't carry a non-uniform scale, so the
    /// scale is folded into the dimensions and the entity's own scale stays at one. Round shapes take the
    /// largest of the axes that stretch them.
    pub fn scaled(self, s: Vec3) -> Shape {
        let s = s.abs();
        match self {
            Shape::Box { half_extents } => Shape::Box { half_extents: half_extents * s },
            Shape::Sphere { radius } => Shape::Sphere { radius: radius * s.max_element() },
            Shape::Capsule { radius, half_length } => {
                Shape::Capsule { radius: radius * s.x.max(s.y), half_length: half_length * s.z }
            }
            Shape::Cylinder { radius, half_length } => {
                Shape::Cylinder { radius: radius * s.x.max(s.y), half_length: half_length * s.z }
            }
            Shape::Plane { half_size } => Shape::Plane { half_size: half_size * Vec2::new(s.x, s.y) },
        }
    }

    /// Half extents of the axis-aligned box around the shape, in its own frame. Infinite planes report a
    /// large finite size so they can still be drawn.
    pub fn half_bounds(&self) -> Vec3 {
        match *self {
            Shape::Box { half_extents } => half_extents,
            Shape::Sphere { radius } => Vec3::splat(radius),
            Shape::Capsule { radius, half_length } => Vec3::new(radius, radius, half_length + radius),
            Shape::Cylinder { radius, half_length } => Vec3::new(radius, radius, half_length),
            Shape::Plane { half_size } => {
                let h = if half_size == Vec2::ZERO { Vec2::splat(5.0) } else { half_size };
                Vec3::new(h.x, h.y, 0.0)
            }
        }
    }
}

/// Whether a collision object is part of the environment or something the robot can move.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Motion {
    /// Fixed to the world, like the desk or a shelf.
    Static,
    /// A free body the robot can push or pick up.
    Dynamic { mass_kg: f32 },
}

/// A collision object: a primitive shape, how it moves, its friction and the colour it renders with.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Collider {
    pub shape: Shape,
    pub motion: Motion,
    /// Sliding friction coefficient (MuJoCo's first friction value).
    pub friction: f32,
    /// Linear RGBA. Static colliders over a splat are usually drawn as wireframes and never rendered into
    /// datasets; dynamic ones are rendered with this colour.
    pub rgba: [f32; 4],
}

impl Collider {
    /// A static collider, as you'd fit to the desk or a fixed obstacle.
    pub fn fixed(shape: Shape) -> Self {
        Self { shape, motion: Motion::Static, friction: 1.0, rgba: [0.55, 0.6, 0.7, 0.35] }
    }

    /// A dynamic object of the given mass.
    pub fn dynamic(shape: Shape, mass_kg: f32) -> Self {
        Self { shape, motion: Motion::Dynamic { mass_kg }, friction: 1.0, rgba: [0.85, 0.3, 0.25, 1.0] }
    }

    /// Whether the robot can move it.
    pub fn is_dynamic(&self) -> bool {
        matches!(self.motion, Motion::Dynamic { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaling_folds_into_dimensions() {
        let b = Shape::Box { half_extents: Vec3::new(1.0, 2.0, 3.0) }.scaled(Vec3::new(2.0, 0.5, 1.0));
        assert_eq!(b, Shape::Box { half_extents: Vec3::new(2.0, 1.0, 3.0) });

        let c = Shape::Cylinder { radius: 1.0, half_length: 1.0 }.scaled(Vec3::new(1.0, 3.0, 2.0));
        assert_eq!(c, Shape::Cylinder { radius: 3.0, half_length: 2.0 });

        let s = Shape::Sphere { radius: 1.0 }.scaled(Vec3::new(-2.0, 1.0, 1.0));
        assert_eq!(s, Shape::Sphere { radius: 2.0 });
    }

    #[test]
    fn shapes_serialize_with_a_type_tag() {
        let json = serde_json::to_string(&Shape::Sphere { radius: 0.5 }).unwrap();
        assert_eq!(json, r#"{"type":"sphere","radius":0.5}"#);
    }
}
