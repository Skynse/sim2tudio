//! Cameras that produce policy observations. A camera's name is its LeRobot key
//! (`observation.images.<name>`), so a sim camera and the real camera it stands in for must share a name.
//!
//! Cameras follow MuJoCo's convention: they look down local -Z with +Y up.

use serde::{Deserialize, Serialize};

/// What a camera is attached to.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Mount {
    /// Fixed in the world; the entity transform is its world pose.
    World,
    /// Rides on a robot link; the entity transform is its pose relative to that link (MuJoCo body name).
    Link { body: String },
}

/// Pinhole intrinsics plus where the camera is mounted.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Camera {
    /// Vertical field of view in degrees.
    pub fov_y_deg: f32,
    pub width: u32,
    pub height: u32,
    pub mount: Mount,
}

impl Camera {
    /// Aspect ratio, width over height.
    pub fn aspect(&self) -> f32 {
        self.width as f32 / self.height.max(1) as f32
    }

    /// Whether `name` can be used as a LeRobot image key: lowercase ASCII letters, digits and underscores,
    /// starting with a letter.
    pub fn valid_key(name: &str) -> bool {
        let mut chars = name.chars();
        matches!(chars.next(), Some(c) if c.is_ascii_lowercase())
            && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_keys() {
        assert!(Camera::valid_key("wrist"));
        assert!(Camera::valid_key("front_2"));
        assert!(!Camera::valid_key("Front"));
        assert!(!Camera::valid_key("2nd"));
        assert!(!Camera::valid_key("side cam"));
        assert!(!Camera::valid_key(""));
    }
}
