//! The studio's side of recording on real hardware: the saved setup (rig and dataset folder), one worker
//! session at a time, what it last reported (state, joints, camera previews, a waiting prompt), and the
//! devices the worker found. Recording has nothing to do with the open scene. The session itself is
//! `s2t_jobs`' business (`s2t_jobs::record`); this keeps what the Record tab shows and sends it commands.
//!
//! Recording into a dataset that already exists appends to it, so one can be built up over several sittings.

use crate::app::Severity;
use s2t_jobs::record::{Devices, RecordCommand};
use s2t_jobs::rig::Setup;
use s2t_jobs::{Job, Outcome, Progress};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::{Duration, Instant, SystemTime};

/// How long a session gets to finalise its dataset after Disconnect before it is killed.
const QUIT_GRACE: Duration = Duration::from_secs(60);

/// The recording session, if one is running, and the settings for the next episode.
pub struct Recorder {
    /// The rig, the dataset folder and name, and the instruction; saved whenever they change.
    pub setup: Setup,
    setup_path: PathBuf,
    saved: Setup,
    job: Option<Job>,
    /// The session's state as the worker last reported it (`connecting`, `teleop`, `recording`, `saving`),
    /// empty when there's no session.
    pub state: String,
    /// Episodes in the dataset, and frames in the episode being recorded.
    pub episodes: u32,
    pub frame: u32,
    /// Seconds after which an episode ends by itself; zero for no limit.
    pub max_s: f32,
    /// The folder episodes are going into, while a session runs.
    pub output: Option<PathBuf>,
    /// What a device is waiting for the user to do.
    pub prompt: Option<String>,
    /// The last thing a device printed, while connecting.
    pub message: Option<String>,
    /// The robot's latest joint readings, by LeRobot feature name.
    pub joints: BTreeMap<String, f32>,
    previews_dir: Option<PathBuf>,
    /// Each real camera's latest preview, by name, and when the worker wrote it.
    pub previews: BTreeMap<String, (SystemTime, egui::TextureHandle)>,
    /// What the worker found plugged in, once a scan has finished.
    pub devices: Option<Result<Devices, String>>,
    scan: Option<mpsc::Receiver<Result<Devices, String>>>,
    /// When Disconnect asked the session to finish.
    quit_sent: Option<Instant>,
}

impl Default for Recorder {
    fn default() -> Self {
        let setup_path = Setup::default_path();
        let setup = Setup::load(&setup_path);
        Self {
            saved: setup.clone(),
            setup,
            setup_path,
            job: None,
            state: String::new(),
            episodes: 0,
            frame: 0,
            max_s: 0.0,
            output: None,
            prompt: None,
            message: None,
            joints: BTreeMap::new(),
            previews_dir: None,
            previews: BTreeMap::new(),
            devices: None,
            scan: None,
            quit_sent: None,
        }
    }
}

impl Recorder {
    /// Whether a session is running (connecting, connected, or finishing).
    pub fn connected(&self) -> bool {
        self.job.is_some()
    }

    /// Whether an episode is being recorded.
    pub fn recording(&self) -> bool {
        self.state == "recording"
    }

    /// Whether a device scan is running.
    pub fn scanning(&self) -> bool {
        self.scan.is_some()
    }

    /// Asks the worker, on a thread, which device types and devices are available with `adapters`.
    pub fn scan_devices(&mut self, adapters: Vec<String>, ctx: &egui::Context) {
        let (tx, rx) = mpsc::channel();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(s2t_jobs::record::devices(&adapters).map_err(|e| e.to_string()));
            ctx.request_repaint();
        });
        self.scan = Some(rx);
    }

    /// Starts a session with the saved rig, recording into the setup's dataset.
    pub fn connect(&mut self) -> Result<PathBuf, String> {
        if self.connected() {
            return Err("a recording session is already running".into());
        }
        let output = self.setup.dataset_dir()?;
        let work = std::env::temp_dir().join(format!("sim2tudio-record-{}", std::process::id()));
        let previews = work.join("previews");
        let _ = std::fs::remove_dir_all(&previews);
        let rig = self.setup.rig.write(&work).map_err(|e| e.to_string())?;
        let adapters = self.setup.rig.adapters.clone();
        let worker = s2t_jobs::worker_dir().map_err(|e| e.to_string())?;
        let cmd = s2t_jobs::record::record_command(&worker, &adapters, &rig, &output, &previews);
        self.job = Some(Job::spawn_interactive(cmd).map_err(|e| e.to_string())?);
        self.state = "connecting".into();
        (self.frame, self.quit_sent, self.prompt, self.message) = (0, None, None, None);
        self.joints.clear();
        self.previews.clear();
        self.output = Some(output.clone());
        Ok(output)
    }

    /// Sends a command to the running session.
    pub fn send(&mut self, command: &RecordCommand) -> Result<(), String> {
        let job = self.job.as_mut().ok_or("no recording session is running")?;
        job.send(&command.to_line()).map_err(|e| e.to_string())
    }

    /// Starts an episode, or saves the one being recorded.
    pub fn next(&mut self) -> Result<(), String> {
        match s2t_jobs::record::next_command(&self.state, &self.setup.task, self.max_s) {
            Some(command) => self.send(&command),
            None if self.state == "teleop" => Err("type the instruction for this episode first".into()),
            None => Ok(()),
        }
    }

    /// Answers the waiting prompt.
    pub fn answer(&mut self, text: &str) -> Result<(), String> {
        self.prompt = None;
        self.send(&RecordCommand::Answer { text: text.into() })
    }

    /// Ends the session: the episode being recorded is thrown away and the dataset finalised.
    pub fn disconnect(&mut self) {
        if self.job.is_some() && self.quit_sent.is_none() {
            // A session stuck in a prompt can't read commands until it's answered.
            if self.prompt.take().is_some() {
                let _ = self.send(&RecordCommand::Answer { text: String::new() });
            }
            let _ = self.send(&RecordCommand::Quit);
            self.quit_sent = Some(Instant::now());
        }
    }

    /// Takes in what the session and a device scan reported. Returns console lines.
    pub fn poll(&mut self, ctx: &egui::Context) -> Vec<(Severity, String)> {
        let mut lines = Vec::new();
        if self.setup != self.saved {
            if let Err(e) = self.setup.save(&self.setup_path) {
                lines.push((Severity::Warn, format!("Can't save the recording setup: {e}")));
            }
            self.saved = self.setup.clone();
        }
        if let Some(rx) = &self.scan
            && let Ok(found) = rx.try_recv()
        {
            if let Err(e) = &found {
                lines.push((Severity::Error, format!("Can't list devices: {e}")));
            }
            self.devices = Some(found);
            self.scan = None;
        }
        let Some(reported) = self.job.as_mut().map(Job::poll) else { return lines };
        for p in reported {
            match p {
                Progress::Recording { state, episodes, frame, task } => {
                    if state == "teleop" && self.state == "connecting" {
                        lines.push((Severity::Info, "Connected; the robot follows the teleoperator".into()));
                    }
                    if state == "teleop"
                        && (self.state == "saving" || self.state == "recording")
                        && episodes > self.episodes
                    {
                        lines.push((Severity::Info, format!("Saved episode {episodes}: “{task}”")));
                    }
                    (self.state, self.episodes, self.frame) = (state, episodes, frame);
                }
                Progress::Joints { values, .. } => self.joints = values,
                Progress::Prompt(text) => self.prompt = Some(text),
                Progress::Device(text) => {
                    // Devices repeat themselves while they wait; the console gets each new line once.
                    if self.message.as_deref() != Some(text.as_str()) {
                        lines.push((Severity::Info, text.clone()));
                    }
                    self.message = Some(text);
                }
                Progress::Previews(dir) => self.previews_dir = Some(dir),
                Progress::Notice(text) => lines.push((Severity::Warn, text)),
                _ => {}
            }
        }
        self.load_previews(ctx);
        let quit_sent = self.quit_sent;
        let Some(job) = &mut self.job else { return lines };
        if quit_sent.is_some_and(|t| t.elapsed() > QUIT_GRACE) {
            job.cancel();
        }
        if let Some(outcome) = job.outcome().cloned() {
            let line = match outcome {
                Outcome::Succeeded => (Severity::Info, format!("Recording session ended ({} episodes)", self.episodes)),
                Outcome::Cancelled => (Severity::Warn, "Recording session was stopped".to_string()),
                Outcome::Failed(e) => (Severity::Error, format!("Recording session failed:\n{e}")),
            };
            lines.push(line);
            self.job = None;
            self.state.clear();
            (self.prompt, self.quit_sent, self.message) = (None, None, None);
            self.previews.clear();
        } else {
            ctx.request_repaint_after(Duration::from_millis(50));
        }
        lines
    }

    /// Loads camera previews the worker rewrote since the last frame.
    fn load_previews(&mut self, ctx: &egui::Context) {
        let Some(dir) = &self.previews_dir else { return };
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().is_none_or(|e| e != "png") {
                continue;
            }
            let Some(name) = path.file_stem().and_then(|s| s.to_str()).filter(|s| !s.starts_with('.')) else {
                continue;
            };
            let Ok(written) = entry.metadata().and_then(|m| m.modified()) else { continue };
            if self.previews.get(name).is_some_and(|(seen, _)| *seen == written) {
                continue;
            }
            if let Ok(texture) = crate::policy::load_png(ctx, &path, &format!("record-{name}")) {
                self.previews.insert(name.to_owned(), (written, texture));
            }
        }
    }
}
