//! Splat erasers: volumes that remove Gaussians from a splat without touching its file. Scans come with
//! clutter, cables, hands and room around the desk; an eraser box over a mug, or a "keep" box around the desk,
//! cleans that up non-destructively and stays editable and undoable.
//!
//! Like rulers, an eraser lives in its target splat's local frame (its entity transform is its pose there),
//! so rescaling, levelling or re-anchoring the splat never moves it off the Gaussians it covers. The viewport,
//! picking and the worker's dataset renders all use [`hidden_mask`], so what you see is what gets trained on.

use crate::{Shape, Transform};
use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

/// What an eraser volume does to the Gaussians inside it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EraseMode {
    /// Removes what's inside.
    #[default]
    Erase,
    /// Keeps only what's inside (a crop volume). With several, a Gaussian inside any of them is kept.
    Keep,
}

impl EraseMode {
    /// The name shown in the inspector.
    pub fn label(self) -> &'static str {
        match self {
            EraseMode::Erase => "Erase inside",
            EraseMode::Keep => "Keep only inside",
        }
    }
}

/// An eraser volume on a splat. Its entity transform is its pose in `target`'s local frame, with unit scale;
/// the shape's dimensions are in that frame's units too.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Eraser {
    pub target: crate::EntityId,
    pub shape: Shape,
    #[serde(default)]
    pub mode: EraseMode,
}

impl Eraser {
    /// The eraser's local-to-world matrix, given its target splat's transform and its own pose in the splat.
    /// It carries the splat's scale, so the shape (sized in splat units) comes out the right size.
    pub fn world_matrix(splat: &Transform, pose: &Transform) -> Mat4 {
        splat.matrix() * Transform { scale: Vec3::ONE, ..*pose }.matrix()
    }

    /// The pose in the splat that puts the eraser at a world position and orientation (for the gizmo and
    /// for adding one where the camera looks).
    pub fn pose_from_world(splat: &Transform, translation: Vec3, rotation: Quat) -> Transform {
        Transform {
            translation: splat.matrix().inverse().transform_point3(translation),
            rotation: (splat.rotation.inverse() * rotation).normalize(),
            scale: Vec3::ONE,
        }
    }

    /// The shape in metres, for showing and editing: splat units times the splat's (uniform) scale.
    pub fn shape_in_metres(&self, splat: &Transform) -> Shape {
        self.shape.scaled(Vec3::splat(splat.scale.max_element()))
    }

    /// Sets the shape from metres, the inverse of [`Eraser::shape_in_metres`].
    pub fn set_shape_in_metres(&mut self, shape: Shape, splat: &Transform) {
        self.shape = shape.scaled(Vec3::splat(1.0 / splat.scale.max_element()));
    }
}

impl Shape {
    /// Whether a point in the shape's own frame is inside it. A plane's inside is everything behind it
    /// (local `z <= 0`), within its footprint unless it's infinite, so one plane can cut away a floor or a wall.
    pub fn contains(&self, p: Vec3) -> bool {
        match *self {
            Shape::Box { half_extents: h } => p.x.abs() <= h.x && p.y.abs() <= h.y && p.z.abs() <= h.z,
            Shape::Sphere { radius } => p.length_squared() <= radius * radius,
            Shape::Capsule { radius, half_length } => {
                let z = p.z.clamp(-half_length, half_length);
                (p - Vec3::new(0.0, 0.0, z)).length_squared() <= radius * radius
            }
            Shape::Cylinder { radius, half_length } => {
                p.z.abs() <= half_length && p.x * p.x + p.y * p.y <= radius * radius
            }
            Shape::Plane { half_size } => {
                p.z <= 0.0 && (half_size == glam::Vec2::ZERO || (p.x.abs() <= half_size.x && p.y.abs() <= half_size.y))
            }
        }
    }
}

/// One eraser ready to test points against: the map from splat-local to the eraser's frame, its shape and mode.
#[derive(Clone, Copy, Debug)]
pub struct EraserVolume {
    pub splat_to_eraser: Mat4,
    pub shape: Shape,
    pub mode: EraseMode,
}

impl EraserVolume {
    /// From an eraser and its entity transform (its pose in the splat's frame).
    pub fn new(eraser: &Eraser, pose: &Transform) -> Self {
        let rigid = Transform { scale: Vec3::ONE, ..*pose };
        Self { splat_to_eraser: rigid.matrix().inverse(), shape: eraser.shape, mode: eraser.mode }
    }

    /// Whether a splat-local point is inside the volume.
    pub fn contains(&self, p: Vec3) -> bool {
        self.shape.contains(self.splat_to_eraser.transform_point3(p))
    }
}

/// Which Gaussians the erasers hide, given their centres in the splat's local frame: those inside any Erase
/// volume, and, when there are Keep volumes, those outside all of them.
pub fn hidden_mask(points: impl IntoIterator<Item = Vec3>, volumes: &[EraserVolume]) -> Vec<bool> {
    let keeps: Vec<&EraserVolume> = volumes.iter().filter(|v| v.mode == EraseMode::Keep).collect();
    let erases: Vec<&EraserVolume> = volumes.iter().filter(|v| v.mode == EraseMode::Erase).collect();
    points
        .into_iter()
        .map(|p| {
            let outside_keep = !keeps.is_empty() && !keeps.iter().any(|v| v.contains(p));
            outside_keep || erases.iter().any(|v| v.contains(p))
        })
        .collect()
}

/// A hidden mask packed 32 per word, low bit first: the layout the splat renderer's selection buffer uses.
pub fn pack_mask(hidden: &[bool]) -> Vec<u32> {
    let mut words = vec![0u32; hidden.len().div_ceil(32)];
    for (i, _) in hidden.iter().enumerate().filter(|(_, h)| **h) {
        words[i / 32] |= 1 << (i % 32);
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EntityId;
    use glam::{Quat, Vec2};

    fn volume(shape: Shape, pose: Transform, mode: EraseMode) -> EraserVolume {
        EraserVolume::new(&Eraser { target: EntityId::new(), shape, mode }, &pose)
    }

    #[test]
    fn shapes_know_their_inside() {
        let b = Shape::Box { half_extents: Vec3::new(1.0, 2.0, 3.0) };
        assert!(b.contains(Vec3::new(0.9, -1.9, 2.9)));
        assert!(!b.contains(Vec3::new(1.1, 0.0, 0.0)));
        assert!(Shape::Sphere { radius: 1.0 }.contains(Vec3::new(0.5, 0.5, 0.5)));
        assert!(!Shape::Sphere { radius: 1.0 }.contains(Vec3::new(0.7, 0.7, 0.7)));
        let c = Shape::Capsule { radius: 0.5, half_length: 1.0 };
        assert!(c.contains(Vec3::new(0.0, 0.0, 1.4)));
        assert!(!c.contains(Vec3::new(0.4, 0.0, 1.4)));
        let y = Shape::Cylinder { radius: 0.5, half_length: 1.0 };
        assert!(y.contains(Vec3::new(0.4, 0.0, 0.9)));
        assert!(!y.contains(Vec3::new(0.0, 0.0, 1.1)));
        assert!(Shape::Plane { half_size: Vec2::ZERO }.contains(Vec3::new(50.0, -50.0, -0.1)));
        assert!(!Shape::Plane { half_size: Vec2::ZERO }.contains(Vec3::new(0.0, 0.0, 0.1)));
        assert!(!Shape::Plane { half_size: Vec2::ONE }.contains(Vec3::new(2.0, 0.0, -0.1)));
    }

    #[test]
    fn erase_volumes_hide_what_they_enclose_in_their_own_pose() {
        // A long box turned 90° about Z, moved to x = 5: it covers x in [4.9, 5.1] and y in [-1, 1].
        let pose = Transform {
            translation: Vec3::new(5.0, 0.0, 0.0),
            rotation: Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
            scale: Vec3::ONE,
        };
        let v = volume(Shape::Box { half_extents: Vec3::new(1.0, 0.1, 0.1) }, pose, EraseMode::Erase);
        let pts = [Vec3::new(5.0, 0.9, 0.0), Vec3::new(5.9, 0.0, 0.0), Vec3::ZERO];
        assert_eq!(hidden_mask(pts, &[v]), [true, false, false]);
    }

    #[test]
    fn keep_volumes_crop_and_erasers_still_cut_inside_them() {
        let keep = volume(Shape::Sphere { radius: 1.0 }, Transform::IDENTITY, EraseMode::Keep);
        let hole = volume(Shape::Sphere { radius: 0.2 }, Transform::from_translation(Vec3::X * 0.5), EraseMode::Erase);
        let pts = [Vec3::ZERO, Vec3::X * 0.5, Vec3::X * 3.0];
        assert_eq!(hidden_mask(pts, &[keep, hole]), [false, true, true]);
        // No volumes hide nothing.
        assert_eq!(hidden_mask(pts, &[]), [false, false, false]);
    }

    #[test]
    fn world_placement_round_trips_through_the_splat_frame() {
        let splat = Transform {
            translation: Vec3::new(0.2, -0.1, 0.05),
            rotation: Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2),
            scale: Vec3::splat(0.5),
        };
        let (at, turn) = (Vec3::new(0.3, 0.1, 0.0), Quat::from_rotation_z(0.4));
        let pose = Eraser::pose_from_world(&splat, at, turn);
        let world = Eraser::world_matrix(&splat, &pose);
        let (scale, rotation, translation) = world.to_scale_rotation_translation();
        assert!(translation.abs_diff_eq(at, 1e-5) && rotation.abs_diff_eq(turn, 1e-5), "{translation} {rotation}");
        assert!(scale.abs_diff_eq(Vec3::splat(0.5), 1e-5));
        // A 10 cm sphere in metres is 20 cm in this half-scale splat's units, and reads back as 10 cm.
        let mut e = Eraser { target: EntityId::new(), shape: Shape::Sphere { radius: 1.0 }, mode: EraseMode::Erase };
        e.set_shape_in_metres(Shape::Sphere { radius: 0.1 }, &splat);
        assert_eq!(e.shape, Shape::Sphere { radius: 0.2 });
        assert_eq!(e.shape_in_metres(&splat), Shape::Sphere { radius: 0.1 });
        // The volume test agrees: a splat-local point 0.15 units from the eraser centre is inside.
        let v = EraserVolume::new(&e, &pose);
        assert!(v.contains(pose.translation + Vec3::X * 0.15));
    }

    #[test]
    fn masks_pack_low_bit_first() {
        let mut hidden = vec![false; 40];
        hidden[0] = true;
        hidden[33] = true;
        assert_eq!(pack_mask(&hidden), [1, 2]);
    }

    #[test]
    fn erasers_serialize_with_a_default_mode() {
        let json = r#"{"target":"00000000-0000-0000-0000-000000000000","shape":{"type":"sphere","radius":0.1}}"#;
        let e: Eraser = serde_json::from_str(json).unwrap();
        assert_eq!(e.mode, EraseMode::Erase);
    }
}
