//! Long worker runs (generating demonstrations, training a policy, evaluating it) as background jobs. A job
//! is a child process whose stdout carries one JSON object per line; the job reads them on a thread and hands
//! them out as [`Progress`] whenever it is polled, so the UI never blocks. Stderr is kept (its tail) for the
//! error message if the run fails.

use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;

use crate::JobError;

/// How many lines of the worker's stderr a failed job reports.
const STDERR_TAIL: usize = 20;

/// What a generate run should produce.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateSpec {
    /// The task spec (`.toml`).
    pub task: PathBuf,
    /// The dataset folder to create; it must not exist yet.
    pub out: PathBuf,
    /// How many successful episodes to keep.
    pub episodes: u32,
    /// The seed of the first attempt; attempt `i` uses `seed + i`, so a run is reproducible.
    pub seed: u64,
    /// A folder for streaming the episodes as they run, to watch them ([`Progress::Live`]); `None` runs blind.
    pub live: Option<PathBuf>,
    /// Whether to also record the object tokens a vda policy trains on (the worker's `--vda`).
    pub vda: bool,
}

/// The `uv run s2t-worker generate …` command for `spec` on `bundle`.
pub fn generate_command(worker: &Path, bundle: &Path, spec: &GenerateSpec) -> Command {
    let mut cmd = Command::new("uv");
    cmd.arg("run").arg("--project").arg(worker).arg("s2t-worker").arg("generate");
    cmd.arg("--bundle").arg(bundle).arg("--task").arg(&spec.task).arg("--out").arg(&spec.out);
    cmd.arg("--episodes").arg(spec.episodes.to_string()).arg("--seed").arg(spec.seed.to_string());
    if let Some(live) = &spec.live {
        cmd.arg("--live").arg(live);
    }
    if spec.vda {
        cmd.arg("--vda");
    }
    cmd
}

/// What a training run should do.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainSpec {
    /// The dataset folder to train on.
    pub dataset: PathBuf,
    /// The run folder to create; the policy ends up in `<out>/checkpoints/last/pretrained_model`.
    pub out: PathBuf,
    /// `smolvla` (fine-tuned from `lerobot/smolvla_base`) or `act`.
    pub policy: String,
    pub steps: u32,
}

/// The `uv run s2t-worker train …` command for `spec`.
pub fn train_command(worker: &Path, spec: &TrainSpec) -> Command {
    let mut cmd = Command::new("uv");
    cmd.arg("run").arg("--project").arg(worker).arg("s2t-worker").arg("train");
    cmd.arg("--dataset").arg(&spec.dataset).arg("--out").arg(&spec.out);
    cmd.arg("--policy").arg(&spec.policy).arg("--steps").arg(spec.steps.to_string());
    cmd
}

/// What an evaluation run should do.
#[derive(Debug, Clone, PartialEq)]
pub struct EvalSpec {
    /// The task spec (`.toml`) to evaluate on.
    pub task: PathBuf,
    /// A trained policy's `pretrained_model` folder.
    pub policy: PathBuf,
    pub episodes: u32,
    /// Where each episode's video goes.
    pub videos: PathBuf,
}

/// The `uv run s2t-worker eval …` command for `spec` on `bundle`.
pub fn eval_command(worker: &Path, bundle: &Path, spec: &EvalSpec) -> Command {
    let mut cmd = Command::new("uv");
    cmd.arg("run").arg("--project").arg(worker).arg("s2t-worker").arg("eval");
    cmd.arg("--bundle").arg(bundle).arg("--task").arg(&spec.task).arg("--policy").arg(&spec.policy);
    cmd.arg("--episodes").arg(spec.episodes.to_string()).arg("--videos").arg(&spec.videos);
    cmd
}

/// The `pretrained_model` folder inside `dir`, if `dir` is a training run (or a checkpoint, or the folder
/// itself), so the user can pick whichever of them they have at hand.
pub fn find_policy(dir: &Path) -> Option<PathBuf> {
    [dir.to_path_buf(), dir.join("pretrained_model"), dir.join("checkpoints/last/pretrained_model")]
        .into_iter()
        .find(|d| d.join("config.json").is_file() && d.join("model.safetensors").is_file())
}

/// A new dataset folder for `task` under `root`: `root/<task>`, or `root/<task>-2`, `-3`… if taken, so a
/// run never writes into an earlier dataset.
pub fn dataset_dir(root: &Path, task: &str) -> PathBuf {
    let first = root.join(task);
    if !first.exists() {
        return first;
    }
    (2..).map(|n| root.join(format!("{task}-{n}"))).find(|p| !p.exists()).expect("some name is free")
}

/// One thing a running job reported.
#[derive(Debug, Clone, PartialEq)]
pub enum Progress {
    /// An episode finished; `kept` successful ones so far out of the `target` wanted.
    Episode { index: u32, success: bool, kept: u32, target: u32, instruction: String },
    /// A dataset was written with this many episodes.
    Dataset { path: PathBuf, episodes: u32 },
    /// Training reached `step` of `total` with this loss.
    Trained { step: u32, total: u32, loss: f32 },
    /// Training finished and left its policy here.
    Policy { path: PathBuf },
    /// An evaluation episode finished; `succeeded` so far out of the `target` episodes.
    Evaluated { index: u32, success: bool, succeeded: u32, target: u32, instruction: String },
    /// Evaluation finished.
    SuccessRate { rate: f32, episodes: u32 },
    /// An episode in progress reached `frame` of at most `frames` (an episode can end early).
    Frame { episode: u32, frame: u32, frames: u32 },
    /// A recording session's state (`connecting`, `teleop`, `recording`, `saving`, `closed`), the episodes in
    /// its dataset, the frames in the episode being recorded, and its instruction.
    Recording { state: String, episodes: u32, frame: u32, task: String },
    /// The robot's joint readings by feature name (`shoulder_pan.pos`, …), and for an SO-101 its pose as
    /// MuJoCo joint angles (radians), for the viewport's twin.
    Joints { values: std::collections::BTreeMap<String, f32>, qpos: Option<Vec<f64>> },
    /// A device is waiting for the user: show the text, then answer.
    Prompt(String),
    /// Live camera previews are written into this folder as `<camera>.png`.
    Previews(PathBuf),
    /// A line a device printed ("waiting... no serial data yet"), the latest of which the Record tab shows.
    Device(String),
    /// Something the user should see that didn't end the job.
    Notice(String),
    /// An episode being screened, to watch it (see [`Live`]).
    Live(Live),
    /// A teleoperated session's state ([`crate::teleop`]).
    Teleop(crate::teleop::TeleopState),
    /// Where a teleoperated episode's jaws are as it starts: put the target there.
    TeleopTarget(crate::teleop::TeleopTarget),
}

/// What one of the worker's screening processes (a *slot*) reports while generating with a live folder. The
/// messages are the worker's (`s2t_worker.parallel`).
#[derive(Debug, Clone, PartialEq)]
pub enum Live {
    /// The slot started the episode with this seed, whose scene is `geoms`.
    Start { slot: usize, seed: u64, geoms: Vec<s2t_sim::LiveGeom> },
    /// Where every body of the slot's scene is now, as `[x, y, z, qw, qx, qy, qz]`.
    Pose { slot: usize, poses: Vec<[f32; 7]> },
    /// The slot's episode with this seed ended.
    End { slot: usize, seed: u64, success: bool },
}

impl Live {
    fn parse(v: &serde_json::Value) -> Option<Live> {
        let slot = v.get("slot")?.as_u64()? as usize;
        if let Some(geoms) = v.get("geoms").and_then(|g| g.as_array()) {
            let geoms = geoms.iter().map(live_geom).collect::<Option<Vec<_>>>()?;
            return Some(Live::Start { slot, seed: v.get("seed")?.as_u64()?, geoms });
        }
        if let Some(poses) = v.get("poses") {
            return Some(Live::Pose { slot, poses: serde_json::from_value(poses.clone()).ok()? });
        }
        Some(Live::End { slot, seed: v.get("seed")?.as_u64()?, success: v.get("success")?.as_bool()? })
    }
}

/// One geom of a live scene description.
fn live_geom(v: &serde_json::Value) -> Option<s2t_sim::LiveGeom> {
    use s2t_sim::LiveShape;
    let floats = |k: &str| -> Option<Vec<f32>> { serde_json::from_value(v.get(k)?.clone()).ok() };
    let (pos, quat, rgba) = (floats("pos")?, floats("quat")?, floats("rgba")?);
    let size = floats("size").unwrap_or_default();
    let shape = match (v.get("mesh").and_then(|m| m.as_str()), v.get("shape").and_then(|s| s.as_str())) {
        (Some(path), _) => LiveShape::Mesh(PathBuf::from(path)),
        (None, Some("box")) => LiveShape::Box,
        (None, Some("cylinder")) => LiveShape::Cylinder,
        (None, Some("sphere")) => LiveShape::Sphere,
        (None, Some("ellipsoid")) => LiveShape::Ellipsoid,
        _ => return None,
    };
    let at = |xs: &[f32], i: usize| xs.get(i).copied().unwrap_or(0.0);
    Some(s2t_sim::LiveGeom {
        body: v.get("body")?.as_u64()? as usize,
        pos: glam::Vec3::new(at(&pos, 0), at(&pos, 1), at(&pos, 2)),
        // MuJoCo's order is w, x, y, z.
        quat: glam::Quat::from_xyzw(at(&quat, 1), at(&quat, 2), at(&quat, 3), at(&quat, 0)).normalize(),
        shape,
        size: glam::Vec3::new(at(&size, 0), at(&size, 1), at(&size, 2)),
        rgba: [at(&rgba, 0), at(&rgba, 1), at(&rgba, 2), if rgba.len() > 3 { rgba[3] } else { 1.0 }],
        texture: v.get("texture").and_then(|t| t.as_str()).map(PathBuf::from),
        surface: v.get("surface").and_then(|s| s.as_bool()).unwrap_or(false),
    })
}

impl Progress {
    /// Reads one stdout line from the worker; lines that aren't progress (or aren't JSON) give `None`.
    pub fn parse(line: &str) -> Option<Progress> {
        let v: serde_json::Value = serde_json::from_str(line).ok()?;
        let num = |k: &str| v.get(k).and_then(|x| x.as_u64()).map(|x| x as u32);
        let float = |k: &str| v.get(k).and_then(|x| x.as_f64()).map(|x| x as f32);
        let text = |k: &str| v.get(k).and_then(|s| s.as_str()).unwrap_or_default().to_owned();
        if let Some(live) = v.get("live") {
            return Live::parse(live).map(Progress::Live);
        }
        if let Some(state) = v.get("teleop") {
            return crate::teleop::TeleopState::parse(state).map(Progress::Teleop);
        }
        if let Some(target) = v.get("target").filter(|t| t.is_object()) {
            return crate::teleop::parse_target(target).map(Progress::TeleopTarget);
        }
        if let Some(state) = v.get("record").and_then(|s| s.as_str()) {
            return Some(Progress::Recording {
                state: state.to_owned(),
                episodes: num("episodes").unwrap_or(0),
                frame: num("frame").unwrap_or(0),
                task: text("task"),
            });
        }
        if let Some(joints) = v.get("joints").and_then(|j| j.as_object()) {
            let values = joints.iter().filter_map(|(k, x)| Some((k.clone(), x.as_f64()? as f32))).collect();
            let qpos = v.get("qpos").and_then(|q| serde_json::from_value(q.clone()).ok());
            return Some(Progress::Joints { values, qpos });
        }
        if let Some(prompt) = v.get("prompt").and_then(|s| s.as_str()) {
            return Some(Progress::Prompt(prompt.to_owned()));
        }
        if let Some(dir) = v.get("previews").and_then(|s| s.as_str()) {
            return Some(Progress::Previews(PathBuf::from(dir)));
        }
        if let Some(message) = v.get("device").and_then(|s| s.as_str()) {
            return Some(Progress::Device(message.to_owned()));
        }
        if let Some(message) = v.get("error").and_then(|s| s.as_str()) {
            return Some(Progress::Notice(message.to_owned()));
        }
        if let Some(path) = v.get("dataset").and_then(|p| p.as_str()) {
            return Some(Progress::Dataset { path: PathBuf::from(path), episodes: num("episodes")? });
        }
        if let Some(path) = v.get("policy").and_then(|p| p.as_str()) {
            return Some(Progress::Policy { path: PathBuf::from(path) });
        }
        if let Some(rate) = float("success_rate") {
            return Some(Progress::SuccessRate { rate, episodes: num("episodes")? });
        }
        if let Some(frame) = num("frame") {
            return Some(Progress::Frame { episode: num("episode")?, frame, frames: num("frames")? });
        }
        if let Some(step) = num("step") {
            return Some(Progress::Trained { step, total: num("total")?, loss: float("loss")? });
        }
        if let Some(succeeded) = num("succeeded") {
            return Some(Progress::Evaluated {
                index: num("episode")?,
                success: v.get("success")?.as_bool()?,
                succeeded,
                target: num("target")?,
                instruction: text("instruction"),
            });
        }
        Some(Progress::Episode {
            index: num("episode")?,
            success: v.get("success")?.as_bool()?,
            kept: num("kept")?,
            target: num("target")?,
            instruction: text("instruction"),
        })
    }
}

/// How a job ended.
#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Succeeded,
    Cancelled,
    /// The worker exited with an error; the text is the tail of its stderr.
    Failed(String),
}

/// A worker run in the background.
pub struct Job {
    child: Child,
    /// The child's stdin, for jobs that take commands ([`Job::spawn_interactive`]).
    stdin: Option<std::process::ChildStdin>,
    lines: mpsc::Receiver<Progress>,
    stderr: mpsc::Receiver<String>,
    cancelled: bool,
    outcome: Option<Outcome>,
}

impl Job {
    /// Starts `cmd`, reading its stdout as progress lines.
    pub fn spawn(cmd: Command) -> Result<Job, JobError> {
        Self::start(cmd, false)
    }

    /// Starts `cmd` with its stdin kept open for [`Job::send`], for workers that take commands while they
    /// run (a recording session).
    pub fn spawn_interactive(cmd: Command) -> Result<Job, JobError> {
        Self::start(cmd, true)
    }

    /// Writes one line to the job's stdin.
    pub fn send(&mut self, line: &str) -> Result<(), JobError> {
        use std::io::Write;
        let stdin = self.stdin.as_mut().ok_or_else(|| JobError::Worker("this job doesn't take commands".into()))?;
        writeln!(stdin, "{line}")?;
        stdin.flush()?;
        Ok(())
    }

    fn start(mut cmd: Command, interactive: bool) -> Result<Job, JobError> {
        // Its own process group, so cancelling reaches the Python worker that `uv run` starts as well.
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(&mut cmd, 0);
        let mut child = cmd
            .stdin(if interactive { Stdio::piped() } else { Stdio::null() })
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(JobError::NoUv)?;
        let stdin = child.stdin.take();
        let (tx, lines) = mpsc::channel();
        let stdout = child.stdout.take().expect("stdout is piped");
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if let Some(p) = Progress::parse(&line)
                    && tx.send(p).is_err()
                {
                    break;
                }
            }
        });
        let (etx, stderr) = mpsc::channel();
        let mut err = child.stderr.take().expect("stderr is piped");
        std::thread::spawn(move || {
            let mut text = String::new();
            let _ = err.read_to_string(&mut text);
            let tail: Vec<_> = text.lines().rev().take(STDERR_TAIL).collect();
            let _ = etx.send(tail.into_iter().rev().collect::<Vec<_>>().join("\n"));
        });
        Ok(Job { child, stdin, lines, stderr, cancelled: false, outcome: None })
    }

    /// The progress reported since the last poll.
    pub fn poll(&mut self) -> Vec<Progress> {
        self.lines.try_iter().collect()
    }

    /// How the job ended, once it has (and its output has all been read); `None` while it runs.
    pub fn outcome(&mut self) -> Option<&Outcome> {
        if self.outcome.is_none() {
            let status = self.child.try_wait().ok()??;
            let outcome = if self.cancelled {
                Outcome::Cancelled
            } else if status.success() {
                Outcome::Succeeded
            } else {
                // The stderr thread finishes as soon as the process has exited.
                Outcome::Failed(self.stderr.recv().unwrap_or_default())
            };
            self.outcome = Some(outcome);
        }
        self.outcome.as_ref()
    }

    /// Stops the run. What it already wrote stays on disk.
    pub fn cancel(&mut self) {
        if self.outcome.is_none() && !self.cancelled {
            self.cancelled = true;
            self.terminate();
        }
    }

    /// Kills the job's whole process group (the job and everything it started).
    fn terminate(&mut self) {
        #[cfg(unix)]
        {
            let group = format!("-{}", self.child.id());
            let _ = Command::new("kill").args(["-KILL", "--", &group]).stderr(Stdio::null()).status();
        }
        let _ = self.child.kill();
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        // Don't leave a worker running (and holding the GPU) after the studio forgets it.
        if self.outcome.is_none() {
            self.terminate();
            let _ = self.child.wait();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn sh(script: &str) -> Command {
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg(script);
        cmd
    }

    /// Polls until the job ends, collecting its progress.
    fn finish(job: &mut Job) -> (Vec<Progress>, Outcome) {
        let start = Instant::now();
        let mut seen = Vec::new();
        loop {
            seen.extend(job.poll());
            if let Some(o) = job.outcome().cloned() {
                // Lines can still be in flight when the process exits.
                std::thread::sleep(Duration::from_millis(20));
                seen.extend(job.poll());
                return (seen, o);
            }
            assert!(start.elapsed() < Duration::from_secs(10), "the job never ended");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn progress_lines_are_parsed_and_others_skipped() {
        let line = r#"{"episode": 3, "seed": 3, "success": false, "kept": 2, "target": 50, "instruction": "pick it"}"#;
        assert_eq!(
            Progress::parse(line),
            Some(Progress::Episode { index: 3, success: false, kept: 2, target: 50, instruction: "pick it".into() })
        );
        assert_eq!(
            Progress::parse(r#"{"dataset": "/d", "episodes": 50}"#),
            Some(Progress::Dataset { path: "/d".into(), episodes: 50 })
        );
        assert_eq!(
            Progress::parse(r#"{"step": 400, "total": 20000, "loss": 0.25}"#),
            Some(Progress::Trained { step: 400, total: 20000, loss: 0.25 })
        );
        assert_eq!(Progress::parse(r#"{"policy": "/p"}"#), Some(Progress::Policy { path: "/p".into() }));
        let eval = r#"{"episode": 1, "seed": 100001, "success": true, "seconds": 7.5, "instruction": "x", "succeeded": 2, "target": 20}"#;
        assert_eq!(
            Progress::parse(eval),
            Some(Progress::Evaluated { index: 1, success: true, succeeded: 2, target: 20, instruction: "x".into() })
        );
        assert_eq!(
            Progress::parse(r#"{"success_rate": 0.5, "episodes": 20}"#),
            Some(Progress::SuccessRate { rate: 0.5, episodes: 20 })
        );
        assert_eq!(
            Progress::parse(r#"{"episode": 2, "frame": 90, "frames": 480}"#),
            Some(Progress::Frame { episode: 2, frame: 90, frames: 480 })
        );
        let start = r#"{"live": {"slot": 2, "seed": 9, "geoms": [
            {"body": 3, "pos": [0, 0, 0.1], "quat": [1, 0, 0, 0], "rgba": [1, 0.5, 0, 1], "mesh": "/l/ab.mesh",
             "texture": "/l/cd.tex"},
            {"body": 0, "pos": [0.2, 0, -0.01], "quat": [0, 0, 0, 1], "rgba": [1, 1, 1, 1], "shape": "box",
             "size": [0.3, 0.3, 0.01], "surface": true}]}}"#;
        let Some(Progress::Live(Live::Start { slot: 2, seed: 9, geoms })) = Progress::parse(start) else {
            panic!("{:?}", Progress::parse(start))
        };
        assert_eq!(geoms[0].shape, s2t_sim::LiveShape::Mesh("/l/ab.mesh".into()));
        assert_eq!((geoms[0].body, geoms[0].pos.z, geoms[0].surface), (3, 0.1, false));
        assert_eq!((geoms[0].texture.as_deref(), geoms[1].texture.as_deref()), (Some("/l/cd.tex".as_ref()), None));
        assert_eq!((geoms[1].shape.clone(), geoms[1].size.x, geoms[1].surface), (s2t_sim::LiveShape::Box, 0.3, true));
        // MuJoCo's w-first quaternion: (0, 0, 0, 1) is half a turn about Z.
        assert!((geoms[1].quat.angle_between(glam::Quat::from_rotation_z(std::f32::consts::PI))).abs() < 1e-5);
        assert_eq!(
            Progress::parse(r#"{"live": {"slot": 2, "poses": [[0.5, 0, 0, 1, 0, 0, 0]]}}"#),
            Some(Progress::Live(Live::Pose { slot: 2, poses: vec![[0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]] }))
        );
        assert_eq!(
            Progress::parse(r#"{"live": {"slot": 2, "seed": 9, "success": true}}"#),
            Some(Progress::Live(Live::End { slot: 2, seed: 9, success: true }))
        );
        // A live line is never mistaken for an episode's progress, even when it's malformed.
        assert_eq!(Progress::parse(r#"{"live": {"slot": 2, "seed": 9}}"#), None);
        assert_eq!(Progress::parse("Svt[info]: encoding"), None);
        assert_eq!(Progress::parse(r#"{"camera": "wrist"}"#), None);
    }

    #[test]
    fn a_job_streams_its_progress_and_succeeds() {
        let mut job = Job::spawn(sh(
            r#"echo '{"episode": 0, "success": true, "kept": 1, "target": 1, "instruction": "x"}'; echo noise; echo '{"dataset": "/d", "episodes": 1}'"#,
        ))
        .unwrap();
        let (seen, outcome) = finish(&mut job);
        assert_eq!(outcome, Outcome::Succeeded);
        assert_eq!(seen.len(), 2);
        assert!(matches!(seen[1], Progress::Dataset { episodes: 1, .. }));
    }

    #[test]
    fn a_failed_job_reports_the_end_of_its_stderr() {
        let mut job = Job::spawn(sh("echo starting >&2; echo 'no camera called top' >&2; exit 1")).unwrap();
        let (_, outcome) = finish(&mut job);
        assert_eq!(outcome, Outcome::Failed("starting\nno camera called top".into()));
    }

    #[test]
    fn a_cancelled_job_says_so() {
        let mut job = Job::spawn(sh("sleep 30")).unwrap();
        job.cancel();
        assert_eq!(finish(&mut job).1, Outcome::Cancelled);
    }

    #[test]
    fn cancelling_stops_the_processes_the_job_started_too() {
        // `uv run` starts the Python worker as a child; cancelling must not leave it holding the GPU.
        let dir = tempfile::tempdir().unwrap();
        let pid_file = dir.path().join("pid");
        let mut job = Job::spawn(sh(&format!("sleep 30 & echo $! > {}; wait", pid_file.display()))).unwrap();
        let start = Instant::now();
        while std::fs::read_to_string(&pid_file).map_or(true, |s| s.trim().is_empty()) {
            assert!(start.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(5));
        }
        let pid = std::fs::read_to_string(&pid_file).unwrap().trim().to_owned();
        job.cancel();
        finish(&mut job);
        std::thread::sleep(Duration::from_millis(100));
        let alive = Command::new("kill").args(["-0", &pid]).status().unwrap().success();
        assert!(!alive, "the grandchild {pid} is still running");
    }

    #[test]
    fn recording_sessions_report_state_joints_prompts_and_previews() {
        let state = Progress::parse(r#"{"record": "recording", "episodes": 3, "frame": 45, "task": "put it left"}"#);
        assert_eq!(
            state,
            Some(Progress::Recording { state: "recording".into(), episodes: 3, frame: 45, task: "put it left".into() })
        );
        let Some(Progress::Joints { values, qpos }) =
            Progress::parse(r#"{"joints": {"shoulder_pan.pos": 12.5}, "qpos": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]}"#)
        else {
            panic!("not joints")
        };
        assert_eq!(values["shoulder_pan.pos"], 12.5);
        assert_eq!(qpos.unwrap()[5], 0.6);
        assert_eq!(Progress::parse(r#"{"prompt": "press ENTER"}"#), Some(Progress::Prompt("press ENTER".into())));
        assert_eq!(Progress::parse(r#"{"previews": "/p"}"#), Some(Progress::Previews("/p".into())));
        assert_eq!(Progress::parse(r#"{"error": "no task"}"#), Some(Progress::Notice("no task".into())));
        assert_eq!(Progress::parse(r#"{"device": "waiting..."}"#), Some(Progress::Device("waiting...".into())));
        assert_eq!(
            Progress::parse(r#"{"record": "teleop"}"#).map(|p| matches!(p, Progress::Recording { .. })),
            Some(true)
        );
    }

    #[test]
    fn interactive_jobs_take_commands_on_stdin() {
        // `head -n1` echoes the first command back, as a worker would answer one.
        let mut job = Job::spawn_interactive(sh("head -n1 | sed 's/.*/{\"prompt\": \"got it\"}/'")).unwrap();
        job.send(r#"{"cmd":"quit"}"#).unwrap();
        let (seen, outcome) = finish(&mut job);
        assert_eq!(outcome, Outcome::Succeeded);
        assert_eq!(seen, [Progress::Prompt("got it".into())]);
        let mut plain = Job::spawn(sh("true")).unwrap();
        assert!(plain.send("x").is_err());
        finish(&mut plain);
    }

    #[test]
    fn a_policy_is_found_from_its_run_checkpoint_or_own_folder() {
        let run = tempfile::tempdir().unwrap();
        let model = run.path().join("checkpoints/last/pretrained_model");
        std::fs::create_dir_all(&model).unwrap();
        assert_eq!(find_policy(run.path()), None);
        std::fs::write(model.join("config.json"), "{}").unwrap();
        std::fs::write(model.join("model.safetensors"), "").unwrap();
        assert_eq!(find_policy(run.path()), Some(model.clone()));
        assert_eq!(find_policy(&model), Some(model.clone()));
        assert_eq!(find_policy(model.parent().unwrap()), Some(model));
    }

    #[test]
    fn the_train_and_eval_commands_name_everything() {
        let train = TrainSpec { dataset: "/d".into(), out: "/r".into(), policy: "smolvla".into(), steps: 20000 };
        let args: Vec<_> =
            train_command(Path::new("/w"), &train).get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert_eq!(
            args.join(" "),
            "run --project /w s2t-worker train --dataset /d --out /r --policy smolvla --steps 20000"
        );
        let eval = EvalSpec { task: "/t.toml".into(), policy: "/p".into(), episodes: 20, videos: "/v".into() };
        let cmd = eval_command(Path::new("/w"), Path::new("/b.json"), &eval);
        let args: Vec<_> = cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert_eq!(
            args.join(" "),
            "run --project /w s2t-worker eval --bundle /b.json --task /t.toml --policy /p --episodes 20 --videos /v"
        );
    }

    #[test]
    fn datasets_never_overwrite_earlier_ones() {
        let root = tempfile::tempdir().unwrap();
        assert_eq!(dataset_dir(root.path(), "pick"), root.path().join("pick"));
        std::fs::create_dir(root.path().join("pick")).unwrap();
        std::fs::create_dir(root.path().join("pick-2")).unwrap();
        assert_eq!(dataset_dir(root.path(), "pick"), root.path().join("pick-3"));
    }

    #[test]
    fn the_generate_command_names_everything() {
        let mut spec = GenerateSpec {
            task: "/t/pick.toml".into(),
            out: "/d/pick".into(),
            episodes: 50,
            seed: 7,
            live: None,
            vda: false,
        };
        let cmd = generate_command(Path::new("/w"), Path::new("/b.json"), &spec);
        let args: Vec<_> = cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert_eq!(
            args.join(" "),
            "run --project /w s2t-worker generate --bundle /b.json --task /t/pick.toml --out /d/pick --episodes 50 --seed 7"
        );
        spec.live = Some("/l".into());
        let args: Vec<_> = generate_command(Path::new("/w"), Path::new("/b.json"), &spec)
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(args.join(" ").ends_with("--seed 7 --live /l"));
        spec.vda = true;
        let args: Vec<_> = generate_command(Path::new("/w"), Path::new("/b.json"), &spec)
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(args.join(" ").ends_with("--live /l --vda"));
    }
}
