//! Recording on real hardware: the `devices` and `record` worker commands and the session's stdin protocol.
//! The rig itself is [`crate::rig`].
//!
//! A recording session is a long-running [`Job`](crate::Job) started with
//! [`Job::spawn_interactive`](crate::Job::spawn_interactive). The studio drives it with [`RecordCommand`]s
//! on its stdin and reads [`Progress`](crate::Progress) back (state, joints, previews, prompts). Adapter
//! packages from the rig are added to the worker's environment for that run only (`uv run --with`), so
//! installing one never touches the worker's lock file.

use crate::JobError;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

/// One command to a running session, written to its stdin as a JSON line.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum RecordCommand {
    /// Starts recording an episode with this instruction, ending it by itself after `max_s` seconds if set.
    Start {
        task: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        max_s: Option<f32>,
    },
    /// Ends the episode and keeps it.
    Save,
    /// Ends the episode and throws it away.
    Discard,
    /// Answers the prompt a device is waiting on (calibration, "press ENTER").
    Answer { text: String },
    /// Ends the session: the dataset is finalised and the devices disconnected.
    Quit,
}

impl RecordCommand {
    /// The JSON line for the worker.
    pub fn to_line(&self) -> String {
        serde_json::to_string(self).expect("record commands serialise")
    }
}

/// What the one "next" key does in a session's state: from teleoperating it starts an episode with `task`
/// (ending by itself after `max_s` seconds when that's positive), while recording it saves the episode.
/// Nothing otherwise (connecting, saving, or no instruction to record with).
pub fn next_command(state: &str, task: &str, max_s: f32) -> Option<RecordCommand> {
    match state {
        "teleop" if !task.trim().is_empty() => {
            Some(RecordCommand::Start { task: task.trim().to_owned(), max_s: (max_s > 0.0).then_some(max_s) })
        }
        "recording" => Some(RecordCommand::Save),
        _ => None,
    }
}

/// `uv run` for the worker with the rig's adapter packages added: a folder is installed editable, anything
/// else is passed to uv as a requirement.
fn worker(worker: &Path, adapters: &[String]) -> Command {
    let mut cmd = Command::new("uv");
    cmd.arg("run").arg("--project").arg(worker);
    for a in adapters.iter().filter(|a| !a.trim().is_empty()) {
        let flag = if Path::new(a).is_dir() { "--with-editable" } else { "--with" };
        cmd.arg(flag).arg(a);
    }
    cmd.arg("s2t-worker");
    cmd
}

/// The command that lists the robot, teleoperator and camera types and the plugged-in devices.
pub fn devices_command(worker_dir: &Path, adapters: &[String]) -> Command {
    let mut cmd = worker(worker_dir, adapters);
    cmd.arg("devices");
    cmd
}

/// The command that starts a recording session.
pub fn record_command(worker_dir: &Path, adapters: &[String], rig: &Path, dataset: &Path, previews: &Path) -> Command {
    let mut cmd = worker(worker_dir, adapters);
    cmd.arg("record").arg("--rig").arg(rig).arg("--dataset").arg(dataset).arg("--previews").arg(previews);
    cmd
}

/// A config field of a device type, as the worker describes it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeviceField {
    pub name: String,
    #[serde(rename = "type")]
    pub ty: String,
    #[serde(default)]
    pub default: serde_json::Value,
}

/// A robot or teleoperator type the worker can build.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeviceType {
    pub fields: Vec<DeviceField>,
    /// Whether it takes cameras (robots do; most teleoperators don't).
    #[serde(default)]
    pub cameras: bool,
}

/// What can be recorded with on this machine.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Devices {
    pub robots: BTreeMap<String, DeviceType>,
    pub teleoperators: BTreeMap<String, DeviceType>,
    #[serde(default)]
    pub camera_types: Vec<String>,
    /// Serial ports, as stable paths where the system has them.
    pub ports: Vec<String>,
    /// Video devices, as stable paths where the system has them.
    pub cameras: Vec<String>,
}

/// Asks the worker what's available, with the rig's adapters installed. Blocks while the worker starts.
pub fn devices(adapters: &[String]) -> Result<Devices, JobError> {
    let output = devices_command(&crate::worker_dir()?, adapters).output().map_err(JobError::NoUv)?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let tail: Vec<_> = stderr.lines().rev().take(20).collect();
        return Err(JobError::Worker(tail.into_iter().rev().collect::<Vec<_>>().join("\n")));
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let line = stdout.lines().rev().find(|l| l.trim_start().starts_with('{')).unwrap_or_default();
    Ok(serde_json::from_str(line)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(cmd: &Command) -> Vec<String> {
        cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect()
    }

    #[test]
    fn adapters_join_the_worker_for_that_run_only() {
        let dir = tempfile::tempdir().unwrap();
        let local = dir.path().to_string_lossy().into_owned();
        let adapters = vec![local.clone(), "lerobot_teleoperator_foo==1.0".into(), " ".into()];
        let cmd = record_command(Path::new("/w"), &adapters, Path::new("/r.json"), Path::new("/d"), Path::new("/p"));
        assert_eq!(cmd.get_program(), "uv");
        assert_eq!(
            args(&cmd),
            [
                "run",
                "--project",
                "/w",
                "--with-editable",
                &local,
                "--with",
                "lerobot_teleoperator_foo==1.0",
                "s2t-worker",
                "record",
                "--rig",
                "/r.json",
                "--dataset",
                "/d",
                "--previews",
                "/p"
            ]
        );
        assert_eq!(args(&devices_command(Path::new("/w"), &[])), ["run", "--project", "/w", "s2t-worker", "devices"]);
    }

    #[test]
    fn commands_are_the_lines_the_worker_reads() {
        let start = RecordCommand::Start { task: "put the cube on the left".into(), max_s: Some(30.0) };
        assert_eq!(start.to_line(), r#"{"cmd":"start","task":"put the cube on the left","max_s":30.0}"#);
        assert_eq!(RecordCommand::Start { task: "t".into(), max_s: None }.to_line(), r#"{"cmd":"start","task":"t"}"#);
        assert_eq!(RecordCommand::Answer { text: String::new() }.to_line(), r#"{"cmd":"answer","text":""}"#);
        assert_eq!(RecordCommand::Quit.to_line(), r#"{"cmd":"quit"}"#);
    }

    #[test]
    fn next_starts_an_episode_then_saves_it() {
        assert_eq!(
            next_command("teleop", " put the cube left ", 30.0),
            Some(RecordCommand::Start { task: "put the cube left".into(), max_s: Some(30.0) })
        );
        assert_eq!(next_command("teleop", "t", 0.0), Some(RecordCommand::Start { task: "t".into(), max_s: None }));
        assert_eq!(next_command("teleop", "  ", 30.0), None);
        assert_eq!(next_command("recording", "", 0.0), Some(RecordCommand::Save));
        assert_eq!(next_command("saving", "t", 0.0), None);
        assert_eq!(next_command("connecting", "t", 0.0), None);
    }

    #[test]
    fn devices_read_as_the_worker_writes_them() {
        let raw = r#"{"robots": {"so101_follower": {"fields": [{"name": "port", "type": "str", "default": null}], "cameras": true}},
            "teleoperators": {"encoder_leader": {"fields": [{"name": "baudrate", "type": "int", "default": 115200}], "cameras": false}},
            "camera_types": ["opencv"], "ports": ["/dev/serial/by-id/a"], "cameras": ["/dev/v4l/by-id/b-video-index0"]}"#;
        let d: Devices = serde_json::from_str(raw).unwrap();
        assert!(d.robots["so101_follower"].cameras);
        assert_eq!(d.teleoperators["encoder_leader"].fields[0].default, 115200);
        assert_eq!(d.ports, ["/dev/serial/by-id/a"]);
    }
}
