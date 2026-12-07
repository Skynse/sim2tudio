//! Tool arguments that need more than deserialising: poses given the way an agent thinks of them (a position
//! with a heading in degrees, or Euler angles, or a quaternion), views, and entity kinds as the scene file
//! spells them.

use glam::{EulerRot, Quat, Vec3};
use s2t_api::{PoseChange, ViewSpec};
use s2t_scene::{EntityKind, Transform};
use schemars::JsonSchema;
use serde::Deserialize;

/// A placement. Give at most one way of turning it: `yaw_deg` (about world Z), `euler_deg` (X, Y then Z, in
/// degrees, extrinsic) or `quaternion` ([x, y, z, w]).
#[derive(Clone, Debug, Default, Deserialize, JsonSchema)]
pub struct Pose {
    /// Metres, [x, y, z]. The origin when none.
    pub position: Option<[f32; 3]>,
    pub yaw_deg: Option<f32>,
    pub euler_deg: Option<[f32; 3]>,
    pub quaternion: Option<[f32; 4]>,
    /// A uniform scale (only splats use one; colliders fold size into their shape).
    pub scale: Option<f32>,
}

impl Pose {
    /// The parts of a placement this gives.
    pub fn change(&self) -> Result<PoseChange, String> {
        let turns = [self.yaw_deg.is_some(), self.euler_deg.is_some(), self.quaternion.is_some()];
        if turns.iter().filter(|t| **t).count() > 1 {
            return Err("give only one of yaw_deg, euler_deg and quaternion".into());
        }
        let mut c = PoseChange { translation: self.position.map(Vec3::from), ..Default::default() };
        if let Some(yaw) = self.yaw_deg {
            c.rotation = Some(Quat::from_rotation_z(yaw.to_radians()));
        }
        if let Some([x, y, z]) = self.euler_deg {
            c.rotation = Some(Quat::from_euler(EulerRot::ZYX, z.to_radians(), y.to_radians(), x.to_radians()));
        }
        if let Some(q) = self.quaternion {
            let q = Quat::from_array(q);
            if q.length() < 1e-6 {
                return Err("the quaternion is zero".into());
            }
            c.rotation = Some(q.normalize());
        }
        if let Some(s) = self.scale {
            if s <= 0.0 {
                return Err("scale must be positive".into());
            }
            c.scale = Some(Vec3::splat(s));
        }
        Ok(c)
    }

    /// The transform, starting from `base` for anything left out.
    pub fn apply_to(&self, base: Transform) -> Result<Transform, String> {
        Ok(self.change()?.apply(base))
    }
}

/// Where to look from. Leave it out to use the viewport camera.
#[derive(Clone, Copy, Debug, Deserialize, JsonSchema)]
pub struct View {
    /// The camera position, metres.
    pub eye: [f32; 3],
    /// The point it looks at.
    pub target: [f32; 3],
    /// Vertical field of view in degrees (default 50).
    pub fov_y_deg: Option<f32>,
}

impl View {
    pub fn spec(self) -> Result<ViewSpec, String> {
        let (eye, target) = (Vec3::from(self.eye), Vec3::from(self.target));
        if eye.distance(target) < 1e-4 {
            return Err("eye and target are the same point".into());
        }
        let fov = self.fov_y_deg.unwrap_or(50.0);
        if !(1.0..=170.0).contains(&fov) {
            return Err("fov_y_deg is between 1 and 170".into());
        }
        Ok(ViewSpec { eye, target, fov_y_deg: fov })
    }
}

/// An entity kind as the scene file spells it, e.g. `{"type": "collider", "shape": {"type": "box",
/// "half_extents": [0.02, 0.02, 0.02]}, "motion": {"type": "dynamic", "mass_kg": 0.05}, "friction": 1.0,
/// "rgba": [0.9, 0.2, 0.2, 1.0]}`.
pub fn entity_kind(v: serde_json::Value) -> Result<EntityKind, String> {
    serde_json::from_value(v)
        .map_err(|e| format!("not an entity kind: {e}. See add_entity's description for the format."))
}

/// A world point from three numbers.
pub fn point(p: [f32; 3]) -> Vec3 {
    Vec3::from(p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use s2t_scene::{Motion, Shape};

    #[test]
    fn poses_turn_the_way_they_say() {
        let t = Pose { position: Some([0.1, 0.2, 0.3]), yaw_deg: Some(90.0), ..Default::default() }
            .apply_to(Transform::IDENTITY)
            .unwrap();
        assert_eq!(t.translation, Vec3::new(0.1, 0.2, 0.3));
        assert!((t.rotation * Vec3::X).abs_diff_eq(Vec3::Y, 1e-6));
        // Euler X then Y then Z about world axes: 90 degrees about X takes +Y to +Z.
        let e = Pose { euler_deg: Some([90.0, 0.0, 0.0]), ..Default::default() }.apply_to(Transform::IDENTITY).unwrap();
        assert!((e.rotation * Vec3::Y).abs_diff_eq(Vec3::Z, 1e-6));
        // Left-out parts keep the base's.
        let kept = Pose { scale: Some(0.6), ..Default::default() }.apply_to(t).unwrap();
        assert_eq!((kept.translation, kept.rotation, kept.scale), (t.translation, t.rotation, Vec3::splat(0.6)));
    }

    #[test]
    fn conflicting_or_bad_poses_are_refused() {
        let both = Pose { yaw_deg: Some(1.0), quaternion: Some([0.0, 0.0, 0.0, 1.0]), ..Default::default() };
        assert!(both.apply_to(Transform::IDENTITY).is_err());
        assert!(Pose { scale: Some(0.0), ..Default::default() }.apply_to(Transform::IDENTITY).is_err());
        assert!(Pose { quaternion: Some([0.0; 4]), ..Default::default() }.apply_to(Transform::IDENTITY).is_err());
    }

    #[test]
    fn entity_kinds_read_as_the_scene_file_writes_them() {
        let kind = entity_kind(serde_json::json!({
            "type": "collider",
            "shape": {"type": "box", "half_extents": [0.02, 0.02, 0.02]},
            "motion": {"type": "dynamic", "mass_kg": 0.05},
            "friction": 1.0,
            "rgba": [0.9, 0.2, 0.2, 1.0]
        }))
        .unwrap();
        let EntityKind::Collider(c) = kind else { panic!("not a collider") };
        assert_eq!(c.shape, Shape::Box { half_extents: Vec3::splat(0.02) });
        assert_eq!(c.motion, Motion::Dynamic { mass_kg: 0.05 });
        assert!(entity_kind(serde_json::json!({"type": "teapot"})).is_err());
    }

    #[test]
    fn views_need_two_points_and_a_sane_fov() {
        assert!(View { eye: [0.0; 3], target: [0.0; 3], fov_y_deg: None }.spec().is_err());
        assert!(View { eye: [1.0, 0.0, 0.0], target: [0.0; 3], fov_y_deg: Some(400.0) }.spec().is_err());
        let v = View { eye: [1.0, 0.0, 1.0], target: [0.0; 3], fov_y_deg: None }.spec().unwrap();
        assert_eq!(v.fov_y_deg, 50.0);
    }
}
