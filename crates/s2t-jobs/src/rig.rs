//! The real hardware demonstrations are recorded with, independent of any scene: the robot (a follower arm),
//! what teleoperates it (a leader arm, a gamepad, …), its cameras, and which LeRobot adapters provide them.
//! The studio keeps one [`Setup`] (the rig plus where datasets go) in `~/.sim2tudio/record.json`, so it is
//! set up once per machine.
//!
//! Devices are LeRobot types. A `kind` is any type LeRobot has registered: its built-ins (`so101_follower`,
//! `so101_leader`, …) or one from a third-party plugin package (`lerobot_teleoperator_*`, …). Such packages
//! are the adapters: list one in `Rig::adapters` and the worker runs with it installed. sim2tudio adds no
//! plugin interface of its own, so anything written for LeRobot works here.

use crate::JobError;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// A robot or teleoperator: its LeRobot type and the config fields it's built from.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Adapter {
    /// The LeRobot type name, e.g. `so101_follower`.
    pub kind: String,
    /// The calibration id (LeRobot keeps calibration files under it); empty for none.
    #[serde(default)]
    pub id: String,
    /// The serial port or other address; empty for devices that have none.
    #[serde(default)]
    pub port: String,
    /// Any other config fields, as LeRobot's command line would take them (`max_relative_target`, …).
    #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl Adapter {
    /// A device of `kind` with no id, port or extra fields.
    pub fn new(kind: impl Into<String>) -> Self {
        Self { kind: kind.into(), id: String::new(), port: String::new(), extra: Default::default() }
    }
}

/// A camera on the robot or around it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RigCamera {
    /// Its LeRobot key (`observation.images.<name>`). Policies trained on sim data expect the sim camera's name.
    pub name: String,
    /// A device path (prefer a stable `/dev/v4l/by-id/...` one) or an index.
    pub device: String,
    pub width: u32,
    pub height: u32,
}

impl RigCamera {
    /// A 640x480 camera.
    pub fn new(name: impl Into<String>, device: impl Into<String>) -> Self {
        Self { name: name.into(), device: device.into(), width: 640, height: 480 }
    }
}

/// The hardware demonstrations are recorded with.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rig {
    pub robot: Adapter,
    pub teleop: Adapter,
    #[serde(default)]
    pub cameras: Vec<RigCamera>,
    /// The control and recording rate, frames per second.
    #[serde(default = "Rig::default_fps")]
    pub fps: u32,
    /// LeRobot plugin packages the worker runs with: local folders (installed editable) or pip specs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub adapters: Vec<String>,
}

impl Rig {
    fn default_fps() -> u32 {
        30
    }
}

impl Default for Rig {
    /// An SO-101 follower teleoperated by the stock SO-101 leader, at 30 fps, with no cameras yet.
    fn default() -> Self {
        Self {
            robot: Adapter::new("so101_follower"),
            teleop: Adapter::new("so101_leader"),
            cameras: Vec::new(),
            fps: Self::default_fps(),
            adapters: Vec::new(),
        }
    }
}

/// Why a rig can't record.
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum RigError {
    #[error("choose the robot's type")]
    NoRobot,
    #[error("choose the teleoperator's type")]
    NoTeleop,
    #[error("camera {0:?} needs a name and a device")]
    Camera(String),
    #[error("two cameras are named {0:?}")]
    DuplicateCamera(String),
}

impl Rig {
    /// The rig as the worker reads it (`python/src/s2t_worker/record.py`, `Rig.load`).
    pub fn to_worker(&self) -> Result<serde_json::Value, RigError> {
        if self.robot.kind.trim().is_empty() {
            return Err(RigError::NoRobot);
        }
        if self.teleop.kind.trim().is_empty() {
            return Err(RigError::NoTeleop);
        }
        let mut names = std::collections::HashSet::new();
        for c in &self.cameras {
            if c.name.trim().is_empty() || c.device.trim().is_empty() {
                return Err(RigError::Camera(c.name.clone()));
            }
            if !names.insert(c.name.trim()) {
                return Err(RigError::DuplicateCamera(c.name.clone()));
            }
        }
        let device = |a: &Adapter| serde_json::json!({ "type": a.kind, "id": a.id, "port": a.port, "extra": a.extra });
        let cameras: Vec<_> = self
            .cameras
            .iter()
            .map(|c| serde_json::json!({ "name": c.name.trim(), "device": c.device.trim(), "width": c.width, "height": c.height }))
            .collect();
        Ok(serde_json::json!({
            "fps": self.fps,
            "robot": device(&self.robot),
            "teleop": device(&self.teleop),
            "cameras": cameras,
        }))
    }

    /// Writes `rig.json` for a session into `dir`.
    pub fn write(&self, dir: &Path) -> Result<PathBuf, JobError> {
        let rig = self.to_worker().map_err(|e| JobError::Worker(e.to_string()))?;
        std::fs::create_dir_all(dir)?;
        let path = dir.join("rig.json");
        std::fs::write(&path, serde_json::to_string_pretty(&rig)?)?;
        Ok(path)
    }
}

/// Everything the Record tab keeps between runs: the rig and where datasets go.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Setup {
    pub rig: Rig,
    /// The folder datasets are created in.
    pub folder: PathBuf,
    /// The dataset's folder name inside `folder`; recording into one that exists adds to it.
    pub dataset: String,
    /// The last instruction recorded with.
    #[serde(default)]
    pub task: String,
}

impl Default for Setup {
    fn default() -> Self {
        Self {
            rig: Rig::default(),
            folder: home().join("sim2tudio-datasets"),
            dataset: "teleop".into(),
            task: String::new(),
        }
    }
}

fn home() -> PathBuf {
    std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).unwrap_or_else(|| ".".into()).into()
}

impl Setup {
    /// Where the studio keeps it.
    pub fn default_path() -> PathBuf {
        home().join(".sim2tudio").join("record.json")
    }

    /// Reads a setup, or the default when there's none yet (or it can't be read).
    pub fn load(path: &Path) -> Self {
        std::fs::read_to_string(path).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default()
    }

    /// Writes it, creating the folder.
    pub fn save(&self, path: &Path) -> Result<(), JobError> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, serde_json::to_string_pretty(self)?)?;
        Ok(())
    }

    /// The dataset folder episodes go into.
    pub fn dataset_dir(&self) -> Result<PathBuf, String> {
        let name = self.dataset.trim();
        if name.is_empty() || name.contains(['/', '\\']) || name == ".." {
            return Err("name the dataset (a folder name, no slashes)".into());
        }
        Ok(self.folder.join(name))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rig() -> Rig {
        let mut rig = Rig {
            robot: Adapter { id: "mk1".into(), port: "/dev/ttyACM0".into(), ..Adapter::new("so101_follower") },
            teleop: Adapter { port: "/dev/ttyUSB0".into(), ..Adapter::new("encoder_leader") },
            cameras: vec![RigCamera::new(" wrist ", "/dev/v4l/by-id/wrist-index0")],
            ..Default::default()
        };
        rig.teleop.extra.insert("baudrate".into(), 115200.into());
        rig.adapters.push("/src/lerobot_teleoperator_encoder_leader".into());
        rig
    }

    #[test]
    fn rigs_round_trip_and_fill_in_what_they_leave_out() {
        let back: Rig = serde_json::from_str(&serde_json::to_string(&rig()).unwrap()).unwrap();
        assert_eq!(back, rig());
        let short: Rig =
            serde_json::from_str(r#"{"robot":{"kind":"so101_follower"},"teleop":{"kind":"gamepad"}}"#).unwrap();
        assert_eq!((short.fps, short.robot.port.as_str(), short.adapters.len(), short.cameras.len()), (30, "", 0, 0));
    }

    #[test]
    fn the_worker_gets_devices_and_cameras() {
        let json = rig().to_worker().unwrap();
        assert_eq!(
            json["robot"],
            serde_json::json!({"type": "so101_follower", "id": "mk1", "port": "/dev/ttyACM0", "extra": {}})
        );
        assert_eq!(json["teleop"]["extra"]["baudrate"], 115200);
        assert_eq!(
            json["cameras"],
            serde_json::json!([{"name": "wrist", "device": "/dev/v4l/by-id/wrist-index0", "width": 640, "height": 480}])
        );
        assert_eq!(json["fps"], 30);
    }

    #[test]
    fn a_rig_that_cant_record_says_why() {
        let mut r = rig();
        r.cameras.push(RigCamera::new("wrist", "/dev/video4"));
        assert_eq!(r.to_worker(), Err(RigError::DuplicateCamera("wrist".into())));
        r.cameras[1] = RigCamera::new("front", "");
        assert_eq!(r.to_worker(), Err(RigError::Camera("front".into())));
        r.teleop.kind.clear();
        assert_eq!(r.to_worker(), Err(RigError::NoTeleop));
    }

    #[test]
    fn the_setup_is_kept_between_runs() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sub/record.json");
        assert_eq!(Setup::load(&path), Setup::default());
        let setup = Setup { rig: rig(), folder: dir.path().into(), dataset: "cubes".into(), task: "t".into() };
        setup.save(&path).unwrap();
        assert_eq!(Setup::load(&path), setup);
        assert_eq!(setup.dataset_dir().unwrap(), dir.path().join("cubes"));
        let bad = Setup { dataset: "../x".into(), ..setup };
        assert!(bad.dataset_dir().is_err());
    }
}
