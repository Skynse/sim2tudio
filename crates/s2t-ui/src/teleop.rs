//! The studio's side of teleoperating the simulation: one worker session at a time, the target the viewport's
//! gizmo and the teleop keys move, the episode it streams (drawn over the splat), its state and the wrist
//! camera preview. The protocol is `s2t_jobs::teleop`; the physics, IK and recording are the worker's
//! (`s2t_worker.teleop`).

use crate::app::Severity;
use crate::live::LiveView;
use s2t_jobs::teleop::{TeleopCommand, TeleopState, TeleopTarget};
use s2t_jobs::{Job, Live, Outcome, Progress};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

/// How long a session gets to render its saved episodes and finalise the dataset after Stop before it is
/// killed. Rendering is a few seconds per episode, so this allows for a long sitting.
const QUIT_GRACE: Duration = Duration::from_secs(600);

/// The teleoperation session, if one is running.
#[derive(Default)]
pub struct Teleop {
    job: Option<Job>,
    /// The episode being played, drawn at the scene's origin.
    pub live: LiveView,
    /// Where the jaws should go; `None` until the worker says where they start.
    pub target: Option<TeleopTarget>,
    sent: Option<TeleopTarget>,
    /// Whether the jaws are told to shut.
    pub closed: bool,
    /// What the worker last reported.
    pub state: TeleopState,
    /// The task being played and the dataset it records into, while a session runs.
    pub task: Option<PathBuf>,
    pub output: Option<PathBuf>,
    previews_dir: Option<PathBuf>,
    /// The wrist camera's latest ray-traced view, and when the worker wrote it.
    pub preview: Option<(SystemTime, egui::TextureHandle)>,
    quit_sent: Option<Instant>,
}

impl Teleop {
    /// Whether a session is running (starting, playing, or finishing).
    pub fn active(&self) -> bool {
        self.job.is_some()
    }

    /// Whether the session is taking commands (not yet stopping).
    pub fn driving(&self) -> bool {
        self.job.is_some() && self.quit_sent.is_none()
    }

    /// Starts a session playing `task` on `bundle`, recording into `output`.
    pub fn start(&mut self, bundle: &Path, task: &Path, output: PathBuf) -> Result<(), String> {
        if self.active() {
            return Err("a teleoperation session is already running".into());
        }
        let work = bundle.parent().ok_or("the bundle has no folder")?;
        let (live, previews) = (work.join("live"), work.join("previews"));
        let _ = std::fs::remove_dir_all(&previews);
        let worker = s2t_jobs::worker_dir().map_err(|e| e.to_string())?;
        let cmd = s2t_jobs::teleop::teleop_command(&worker, bundle, task, &output, &live, &previews);
        self.job = Some(Job::spawn_interactive(cmd).map_err(|e| e.to_string())?);
        (self.target, self.sent, self.closed, self.quit_sent, self.preview) = (None, None, false, None, None);
        self.state = TeleopState::default();
        self.live.finish();
        self.previews_dir = Some(previews);
        self.task = Some(task.to_path_buf());
        self.output = Some(output);
        Ok(())
    }

    fn send(&mut self, command: &TeleopCommand) -> Result<(), String> {
        let job = self.job.as_mut().ok_or("no teleoperation session is running")?;
        job.send(&command.to_line()).map_err(|e| e.to_string())
    }

    /// Shuts the jaws if they're open, opens them if they're shut.
    pub fn toggle_gripper(&mut self) -> Result<(), String> {
        self.closed = !self.closed;
        self.send(&TeleopCommand::Gripper { closed: self.closed })
    }

    /// Keeps the episode (it renders into the dataset in the background) and starts the next.
    pub fn save(&mut self) -> Result<(), String> {
        self.send(&TeleopCommand::Save)?;
        self.closed = false;
        Ok(())
    }

    /// Throws the episode away and starts the next.
    pub fn discard(&mut self) -> Result<(), String> {
        self.send(&TeleopCommand::Discard)?;
        self.closed = false;
        Ok(())
    }

    /// Ends the session: the episode being played is dropped, the saved ones finish rendering.
    pub fn stop(&mut self) {
        if self.job.is_some() && self.quit_sent.is_none() {
            let _ = self.send(&TeleopCommand::Quit);
            self.quit_sent = Some(Instant::now());
        }
    }

    /// Sends the target if it moved, and takes in what the session reported. Returns console lines.
    pub fn poll(&mut self, ctx: &egui::Context) -> Vec<(Severity, String)> {
        let mut lines = Vec::new();
        if self.driving()
            && self.target != self.sent
            && let Some(t) = self.target
        {
            if let Err(e) = self.send(&t.command()) {
                lines.push((Severity::Error, format!("Can't move the teleop target: {e}")));
            }
            self.sent = Some(t);
        }
        let Some(reported) = self.job.as_mut().map(Job::poll) else { return lines };
        for p in reported {
            match p {
                Progress::Live(event) => {
                    // The desk's colliders would cover the splat, which already shows the desk.
                    let event = match event {
                        Live::Start { slot, seed, geoms } => {
                            Live::Start { slot, seed, geoms: geoms.into_iter().filter(|g| !g.surface).collect() }
                        }
                        other => other,
                    };
                    if let Some(error) = self.live.apply(event) {
                        lines.push((Severity::Warn, error));
                    }
                }
                Progress::TeleopTarget(t) => {
                    // A new episode: the target starts where the jaws are, and they start open.
                    (self.target, self.sent, self.closed) = (Some(t), Some(t), false);
                }
                Progress::Teleop(state) => {
                    if state.rendered > self.state.rendered {
                        lines.push((Severity::Info, format!("Episode {} is in the dataset", state.rendered)));
                    }
                    self.state = state;
                }
                Progress::Dataset { path, episodes } => {
                    lines.push((Severity::Info, format!("Teleop dataset: {episodes} episodes in {}", path.display())));
                }
                Progress::Notice(text) => lines.push((Severity::Warn, text)),
                _ => {}
            }
        }
        self.load_preview(ctx);
        let quit_sent = self.quit_sent;
        let Some(job) = &mut self.job else { return lines };
        if quit_sent.is_some_and(|t| t.elapsed() > QUIT_GRACE) {
            job.cancel();
        }
        if let Some(outcome) = job.outcome().cloned() {
            let line = match outcome {
                Outcome::Succeeded => (Severity::Info, "Teleoperation session ended".to_string()),
                Outcome::Cancelled => (Severity::Warn, "Teleoperation session was stopped".to_string()),
                Outcome::Failed(e) => (Severity::Error, format!("Teleoperation session failed:\n{e}")),
            };
            lines.push(line);
            self.job = None;
            self.live.finish();
            (self.target, self.sent, self.quit_sent, self.preview) = (None, None, None, None);
        } else {
            ctx.request_repaint_after(Duration::from_millis(30));
        }
        lines
    }

    /// Loads the wrist preview if the worker rewrote it.
    fn load_preview(&mut self, ctx: &egui::Context) {
        let Some(path) = self.previews_dir.as_ref().map(|d| d.join("preview.png")) else { return };
        let Ok(written) = std::fs::metadata(&path).and_then(|m| m.modified()) else { return };
        if self.preview.as_ref().is_some_and(|(seen, _)| *seen == written) {
            return;
        }
        if let Ok(texture) = crate::policy::load_png(ctx, &path, "teleop-preview") {
            self.preview = Some((written, texture));
        }
    }
}
