//! Long worker runs (generating demonstrations now; training and evaluation next) as background jobs. A job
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
}

/// The `uv run s2t-worker generate …` command for `spec` on `bundle`.
pub fn generate_command(worker: &Path, bundle: &Path, spec: &GenerateSpec) -> Command {
    let mut cmd = Command::new("uv");
    cmd.arg("run").arg("--project").arg(worker).arg("s2t-worker").arg("generate");
    cmd.arg("--bundle").arg(bundle).arg("--task").arg(&spec.task).arg("--out").arg(&spec.out);
    cmd.arg("--episodes").arg(spec.episodes.to_string()).arg("--seed").arg(spec.seed.to_string());
    cmd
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
}

impl Progress {
    /// Reads one stdout line from the worker; lines that aren't progress (or aren't JSON) give `None`.
    pub fn parse(line: &str) -> Option<Progress> {
        let v: serde_json::Value = serde_json::from_str(line).ok()?;
        let num = |k: &str| v.get(k).and_then(|x| x.as_u64()).map(|x| x as u32);
        if let Some(path) = v.get("dataset").and_then(|p| p.as_str()) {
            return Some(Progress::Dataset { path: PathBuf::from(path), episodes: num("episodes")? });
        }
        Some(Progress::Episode {
            index: num("episode")?,
            success: v.get("success")?.as_bool()?,
            kept: num("kept")?,
            target: num("target")?,
            instruction: v.get("instruction").and_then(|s| s.as_str()).unwrap_or_default().to_owned(),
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
    lines: mpsc::Receiver<Progress>,
    stderr: mpsc::Receiver<String>,
    cancelled: bool,
    outcome: Option<Outcome>,
}

impl Job {
    /// Starts `cmd`, reading its stdout as progress lines.
    pub fn spawn(mut cmd: Command) -> Result<Job, JobError> {
        // Its own process group, so cancelling reaches the Python worker that `uv run` starts as well.
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(&mut cmd, 0);
        let mut child =
            cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(JobError::NoUv)?;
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
        Ok(Job { child, lines, stderr, cancelled: false, outcome: None })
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
    fn datasets_never_overwrite_earlier_ones() {
        let root = tempfile::tempdir().unwrap();
        assert_eq!(dataset_dir(root.path(), "pick"), root.path().join("pick"));
        std::fs::create_dir(root.path().join("pick")).unwrap();
        std::fs::create_dir(root.path().join("pick-2")).unwrap();
        assert_eq!(dataset_dir(root.path(), "pick"), root.path().join("pick-3"));
    }

    #[test]
    fn the_generate_command_names_everything() {
        let spec = GenerateSpec { task: "/t/pick.toml".into(), out: "/d/pick".into(), episodes: 50, seed: 7 };
        let cmd = generate_command(Path::new("/w"), Path::new("/b.json"), &spec);
        let args: Vec<_> = cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert_eq!(
            args.join(" "),
            "run --project /w s2t-worker generate --bundle /b.json --task /t/pick.toml --out /d/pick --episodes 50 --seed 7"
        );
    }
}
