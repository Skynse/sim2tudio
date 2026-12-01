//! Background worker runs the studio started (generating demonstrations so far), with the progress each has
//! reported. The runs themselves are `s2t_jobs::Job`s; this keeps what the Jobs tab shows about them.
//!
//! Datasets go next to the scene file, in `datasets/<task>` (or `-2`, `-3`… so earlier ones are never
//! overwritten); an unsaved scene's go to the user data folder.

use crate::app::Severity;
use s2t_jobs::{GenerateSpec, Job, Outcome, Progress};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// One run and what it has reported.
pub struct Run {
    /// What the run does, for the tab ("pick_cube").
    pub title: String,
    /// The dataset folder it writes.
    pub dataset: PathBuf,
    job: Job,
    /// Successful episodes kept so far, and how many are wanted.
    pub kept: u32,
    pub target: u32,
    /// Episodes attempted so far (failed ones are discarded).
    pub attempts: u32,
    /// The latest episode's instruction.
    pub last: String,
    pub outcome: Option<Outcome>,
    started: Instant,
    /// Seconds from start to finish (or so far).
    pub seconds: f32,
}

/// Every run this session, newest last, plus the settings for the next one.
pub struct Jobs {
    pub runs: Vec<Run>,
    /// Successful episodes the next generate run keeps.
    pub episodes: u32,
}

impl Default for Jobs {
    fn default() -> Self {
        Jobs { runs: Vec::new(), episodes: 50 }
    }
}

/// A per-user folder under the XDG base directory `xdg` (falling back to `~/<fallback>`).
fn user_dir(xdg: &str, fallback: &str) -> PathBuf {
    std::env::var_os(xdg)
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(fallback)))
        .unwrap_or_else(std::env::temp_dir)
        .join("sim2tudio")
}

impl Jobs {
    /// Whether a run is still going. Runs share the GPU, so only one goes at a time.
    pub fn busy(&self) -> bool {
        self.runs.iter().any(|r| r.outcome.is_none())
    }

    /// Starts generating demonstrations of `task` (a task spec file) on `scene` as it is now. Returns the
    /// dataset folder it will write.
    pub fn generate(
        &mut self,
        scene: &s2t_scene::Scene,
        scene_path: Option<&Path>,
        task: &Path,
    ) -> Result<PathBuf, String> {
        let name = task.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "task".into());
        let root = match scene_path.and_then(Path::parent) {
            Some(dir) => dir.join("datasets"),
            None => user_dir("XDG_DATA_HOME", ".local/share").join("datasets"),
        };
        std::fs::create_dir_all(&root).map_err(|e| format!("{}: {e}", root.display()))?;
        let dataset = s2t_jobs::dataset_dir(&root, &name);
        let folder = dataset.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
        // The scene is bundled as it is now; later edits don't reach a running job.
        let bundle_dir = user_dir("XDG_CACHE_HOME", ".cache").join("jobs").join(&folder);
        let bundle = s2t_jobs::write_bundle(scene, None, &bundle_dir).map_err(|e| e.to_string())?;
        let spec = GenerateSpec { task: task.to_path_buf(), out: dataset.clone(), episodes: self.episodes, seed: 0 };
        let worker = s2t_jobs::worker_dir().map_err(|e| e.to_string())?;
        let job = Job::spawn(s2t_jobs::generate_command(&worker, &bundle, &spec)).map_err(|e| e.to_string())?;
        self.runs.push(Run {
            title: folder,
            dataset: dataset.clone(),
            job,
            kept: 0,
            target: self.episodes,
            attempts: 0,
            last: String::new(),
            outcome: None,
            started: Instant::now(),
            seconds: 0.0,
        });
        Ok(dataset)
    }

    /// Cancels the running run, if any.
    pub fn cancel(&mut self) {
        if let Some(run) = self.runs.iter_mut().find(|r| r.outcome.is_none()) {
            run.job.cancel();
        }
    }

    /// Takes in what running jobs reported. Returns console lines for runs that finished.
    pub fn poll(&mut self, ctx: &egui::Context) -> Vec<(Severity, String)> {
        let mut lines = Vec::new();
        for run in self.runs.iter_mut().filter(|r| r.outcome.is_none()) {
            for p in run.job.poll() {
                match p {
                    Progress::Episode { index, kept, target, instruction, .. } => {
                        run.attempts = index + 1;
                        run.kept = kept;
                        run.target = target;
                        run.last = instruction;
                    }
                    Progress::Dataset { episodes, .. } => run.kept = episodes,
                }
            }
            run.seconds = run.started.elapsed().as_secs_f32();
            if let Some(outcome) = run.job.outcome() {
                let line = match outcome {
                    Outcome::Succeeded => {
                        (Severity::Info, format!("Wrote {} episodes to {}", run.kept, run.dataset.display()))
                    }
                    Outcome::Cancelled => {
                        (Severity::Warn, format!("Cancelled {} after {} episodes", run.title, run.kept))
                    }
                    Outcome::Failed(e) => (Severity::Error, format!("Generating {} failed:\n{e}", run.title)),
                };
                run.outcome = Some(outcome.clone());
                lines.push(line);
            }
        }
        if self.busy() {
            ctx.request_repaint_after(std::time::Duration::from_millis(250));
        }
        lines
    }
}
