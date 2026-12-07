//! Teleoperating the simulation: the `teleop` worker command and the session's stdin protocol.
//!
//! A session is a long-running [`Job`](crate::Job) started with
//! [`Job::spawn_interactive`](crate::Job::spawn_interactive). The worker (`s2t_worker.teleop`) plays the
//! task's episodes in real time. The studio moves a [`TeleopTarget`] (where the point between the jaws
//! should be) and opens or closes the jaws with [`TeleopCommand`]s. The episode comes back as
//! [`Progress::Live`](crate::Progress::Live) lines, which the viewport draws, along with
//! [`Progress::Teleop`](crate::Progress::Teleop) state. Saved episodes are rendered into a LeRobot dataset in
//! the background, so the session never waits on rendering. Change both sides together.

use glam::Vec3;
use serde::Serialize;
use std::path::Path;
use std::process::Command;

/// The furthest the target may be from the robot base, metres: a little past the SO-101's reach, so IK
/// stretches towards it rather than the target wandering off.
pub const MAX_REACH: f32 = 0.45;
/// The lowest the target may go, metres: just under the desk, so the jaws can close on thin things.
pub const MIN_HEIGHT: f32 = -0.01;
/// The highest the target may go, metres.
pub const MAX_HEIGHT: f32 = 0.40;
/// How far the jaws may lean from pointing straight down, radians.
pub const MAX_TILT: f32 = 1.2;

/// Where the point between the jaws should be (world, metres), which way the jaws close (yaw about +Z) and
/// how far they lean outward from pointing down (radians).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TeleopTarget {
    pub pos: Vec3,
    pub yaw: f32,
    pub tilt: f32,
}

impl TeleopTarget {
    /// The target kept to where the arm can work: within [`MAX_REACH`] of the base horizontally, between
    /// [`MIN_HEIGHT`] and [`MAX_HEIGHT`], the tilt within [`MAX_TILT`], and the yaw wrapped to (-π, π].
    pub fn clamped(self) -> TeleopTarget {
        let mut pos = self.pos;
        let flat = pos.truncate();
        if flat.length() > MAX_REACH {
            let f = flat.normalize() * MAX_REACH;
            pos.x = f.x;
            pos.y = f.y;
        }
        pos.z = pos.z.clamp(MIN_HEIGHT, MAX_HEIGHT);
        let tau = std::f32::consts::TAU;
        let mut yaw = self.yaw.rem_euclid(tau);
        if yaw > std::f32::consts::PI {
            yaw -= tau;
        }
        TeleopTarget { pos, yaw, tilt: self.tilt.clamp(-MAX_TILT, MAX_TILT) }
    }

    /// The command that sends this target to the worker.
    pub fn command(self) -> TeleopCommand {
        TeleopCommand::Target { pos: self.pos.to_array(), yaw: self.yaw, tilt: self.tilt }
    }
}

/// One command to a running session, written to its stdin as a JSON line.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum TeleopCommand {
    /// Where the jaws should go.
    Target { pos: [f32; 3], yaw: f32, tilt: f32 },
    /// Shuts or opens the jaws.
    Gripper { closed: bool },
    /// Ends the episode, keeps it (it is rendered into the dataset) and starts the next.
    Save,
    /// Ends the episode, throws it away and starts the next.
    Discard,
    /// Ends the session once the saved episodes are rendered and the dataset is finalised.
    Quit,
}

impl TeleopCommand {
    /// The JSON line for the worker.
    pub fn to_line(&self) -> String {
        serde_json::to_string(self).expect("teleop commands serialise")
    }
}

/// A session's state, as the worker reports it a few times a second.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TeleopState {
    /// The seed of the episode being played.
    pub seed: u64,
    pub instruction: String,
    /// Frames played in this episode.
    pub frames: u32,
    /// Whether the task's goal is met right now.
    pub success: bool,
    /// Episodes saved this session, and how many of them are rendered into the dataset.
    pub saved: u32,
    pub rendered: u32,
}

impl TeleopState {
    /// Reads the `teleop` object of a worker line.
    pub(crate) fn parse(v: &serde_json::Value) -> Option<TeleopState> {
        let num = |k: &str| v.get(k).and_then(|x| x.as_u64()).unwrap_or(0);
        Some(TeleopState {
            seed: v.get("seed")?.as_u64()?,
            instruction: v.get("instruction").and_then(|s| s.as_str()).unwrap_or_default().to_owned(),
            frames: num("frames") as u32,
            success: v.get("success").and_then(|s| s.as_bool()).unwrap_or(false),
            saved: num("saved") as u32,
            rendered: num("rendered") as u32,
        })
    }
}

/// Reads the `target` object of a worker line (where the jaws are as an episode starts).
pub(crate) fn parse_target(v: &serde_json::Value) -> Option<TeleopTarget> {
    let pos: [f32; 3] = serde_json::from_value(v.get("pos")?.clone()).ok()?;
    let f = |k: &str| v.get(k).and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
    Some(TeleopTarget { pos: Vec3::from(pos), yaw: f("yaw"), tilt: f("tilt") })
}

/// The command that starts a session on `bundle` playing `task`, recording into `out` (which must not
/// exist), with the live models in `live` and the wrist preview in `previews`.
pub fn teleop_command(worker: &Path, bundle: &Path, task: &Path, out: &Path, live: &Path, previews: &Path) -> Command {
    let mut cmd = Command::new("uv");
    cmd.arg("run").arg("--project").arg(worker).arg("s2t-worker").arg("teleop");
    cmd.arg("--bundle").arg(bundle).arg("--task").arg(task).arg("--out").arg(out);
    cmd.arg("--live").arg(live).arg("--previews").arg(previews);
    cmd
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Progress;

    #[test]
    fn commands_are_the_lines_the_worker_reads() {
        let t = TeleopTarget { pos: Vec3::new(0.2, 0.0, 0.05), yaw: 0.5, tilt: 0.0 };
        let line = t.command().to_line();
        let v: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v["cmd"], "target");
        assert_eq!(v["pos"].as_array().unwrap().len(), 3);
        assert!((v["yaw"].as_f64().unwrap() - 0.5).abs() < 1e-6);
        assert_eq!(TeleopCommand::Gripper { closed: true }.to_line(), r#"{"cmd":"gripper","closed":true}"#);
        assert_eq!(TeleopCommand::Save.to_line(), r#"{"cmd":"save"}"#);
        assert_eq!(TeleopCommand::Discard.to_line(), r#"{"cmd":"discard"}"#);
        assert_eq!(TeleopCommand::Quit.to_line(), r#"{"cmd":"quit"}"#);
    }

    #[test]
    fn targets_stay_where_the_arm_can_work() {
        let far = TeleopTarget { pos: Vec3::new(3.0, 4.0, 2.0), yaw: 7.0, tilt: -5.0 }.clamped();
        assert!((far.pos.truncate().length() - MAX_REACH).abs() < 1e-5);
        // Pulled straight back towards the base, not sideways.
        assert!((far.pos.y / far.pos.x - 4.0 / 3.0).abs() < 1e-4);
        assert_eq!(far.pos.z, MAX_HEIGHT);
        assert_eq!(far.tilt, -MAX_TILT);
        assert!((far.yaw - (7.0 - std::f32::consts::TAU)).abs() < 1e-5);
        let low = TeleopTarget { pos: Vec3::new(0.2, 0.0, -1.0), yaw: 0.0, tilt: 0.0 }.clamped();
        assert_eq!(low.pos, Vec3::new(0.2, 0.0, MIN_HEIGHT));
    }

    #[test]
    fn session_lines_parse_into_progress() {
        let state = r#"{"teleop": {"seed": 3, "instruction": "pick it", "frames": 40, "success": true, "saved": 2, "rendered": 1}}"#;
        let Some(Progress::Teleop(s)) = Progress::parse(state) else { panic!("not teleop state") };
        assert_eq!(
            s,
            TeleopState { seed: 3, instruction: "pick it".into(), frames: 40, success: true, saved: 2, rendered: 1 }
        );
        let target = r#"{"target": {"pos": [0.1, 0.2, 0.3], "yaw": 1.0, "tilt": 0.0}}"#;
        let Some(Progress::TeleopTarget(t)) = Progress::parse(target) else { panic!("not a target") };
        assert_eq!(t.pos, Vec3::new(0.1, 0.2, 0.3));
        assert_eq!(t.yaw, 1.0);
    }

    #[test]
    fn the_command_names_everything() {
        let cmd = teleop_command(
            Path::new("/w"),
            Path::new("/b.json"),
            Path::new("/t.toml"),
            Path::new("/out"),
            Path::new("/live"),
            Path::new("/prev"),
        );
        let args: Vec<_> = cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert_eq!(
            args,
            [
                "run",
                "--project",
                "/w",
                "s2t-worker",
                "teleop",
                "--bundle",
                "/b.json",
                "--task",
                "/t.toml",
                "--out",
                "/out",
                "--live",
                "/live",
                "--previews",
                "/prev"
            ]
        );
    }
}
