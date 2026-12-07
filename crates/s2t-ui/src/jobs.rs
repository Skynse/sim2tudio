//! Background worker runs the studio started (generating demonstrations, training policies, evaluating them),
//! with the progress each has reported. The runs themselves are `s2t_jobs::Job`s; this keeps what the Jobs tab
//! shows about them.
//!
//! Everything a run writes goes next to the scene file (or, for an unsaved scene, in the user data folder):
//! datasets in `datasets/<task>`, training runs in `runs/<dataset>-<policy>`, evaluation videos in
//! `evals/<task>`, each with `-2`, `-3`… appended when taken, so earlier results are never overwritten.
//!
//! Results already on disk (from earlier sessions, a shell or an agent) are listed too: those beside the
//! scene, plus any folder the user adds. They're scanned when the scene changes, when a run finishes, and on
//! request.

use crate::app::Severity;
use s2t_jobs::{EvalSpec, GenerateSpec, Job, Live, Outcome, Progress, Results, TrainSpec};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// What a run does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Generate,
    Train,
    Evaluate,
}

/// One run and what it has reported.
pub struct Run {
    pub kind: Kind,
    /// What the run is about, for the tab ("pick_cube", "pick_cube-smolvla").
    pub title: String,
    /// The folder it writes: the dataset, the training run, or the evaluation videos.
    pub output: PathBuf,
    job: Job,
    /// Progress towards `target`: episodes kept, training steps, or evaluation episodes that succeeded.
    pub done: u32,
    pub target: u32,
    /// Episodes attempted so far (generate and evaluate).
    pub attempts: u32,
    /// The latest instruction (generate and evaluate).
    pub last: String,
    /// How far the episode in progress has got: frames run, and the most it can take (evaluate).
    pub frame: (u32, u32),
    /// The latest frame the policy saw (evaluate), and when the worker wrote it.
    pub preview: Option<(std::time::SystemTime, egui::TextureHandle)>,
    /// The training loss at each report.
    pub losses: Vec<[f64; 2]>,
    /// The trained policy's folder, once training finished.
    pub policy: Option<PathBuf>,
    /// The success rate, once evaluation finished.
    pub success_rate: Option<f32>,
    pub outcome: Option<Outcome>,
    started: Instant,
    /// Seconds from start to finish (or so far).
    pub seconds: f32,
}

/// Every run this session, newest last, plus the settings for the next ones.
pub struct Jobs {
    pub runs: Vec<Run>,
    /// Successful episodes the next generate run keeps.
    pub episodes: u32,
    /// Steps the next training run takes, and the policy it trains (`smolvla` or `act`).
    pub steps: u32,
    pub policy: String,
    /// Episodes the next evaluation runs.
    pub eval_episodes: u32,
    /// Results on disk, from the scene's folder and `folders`.
    pub results: Results,
    /// Folders the user added whose results are listed too.
    pub folders: Vec<PathBuf>,
    /// The scene path `results` were scanned for; `None` when they need scanning again.
    scanned_for: Option<Option<PathBuf>>,
    /// What generate runs streamed for the viewport since [`Jobs::take_live`] last took it.
    live: Vec<LiveUpdate>,
}

/// A report for the viewport's live grid.
pub enum LiveUpdate {
    Event(Live),
    /// The run that streamed the grid ended.
    Ended,
}

impl Default for Jobs {
    fn default() -> Self {
        Jobs {
            runs: Vec::new(),
            episodes: 50,
            steps: 20_000,
            policy: "smolvla".into(),
            eval_episodes: 20,
            results: Results::default(),
            folders: Vec::new(),
            scanned_for: None,
            live: Vec::new(),
        }
    }
}

/// The folder whose `datasets/`, `runs/` and `evals/` hold the scene's results.
fn results_root(scene_path: Option<&Path>) -> PathBuf {
    match scene_path.and_then(Path::parent) {
        Some(dir) if !dir.as_os_str().is_empty() => dir.to_path_buf(),
        Some(_) => PathBuf::from("."),
        None => user_dir("XDG_DATA_HOME", ".local/share"),
    }
}

/// Opens a file or folder in the desktop's default app (a video player, a file manager).
pub fn open_path(path: &Path) -> Result<(), String> {
    open::that_detached(path).map_err(|e| format!("can't open {}: {e}", path.display()))
}

/// A per-user folder under the XDG base directory `xdg` (falling back to `~/<fallback>`).
fn user_dir(xdg: &str, fallback: &str) -> PathBuf {
    std::env::var_os(xdg)
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(fallback)))
        .unwrap_or_else(std::env::temp_dir)
        .join("sim2tudio")
}

/// A fresh output folder `<kind>/<name>` beside the scene (see the module docs).
fn output_dir(scene_path: Option<&Path>, kind: &str, name: &str) -> Result<PathBuf, String> {
    let root = results_root(scene_path).join(kind);
    std::fs::create_dir_all(&root).map_err(|e| format!("{}: {e}", root.display()))?;
    Ok(s2t_jobs::dataset_dir(&root, name))
}

/// The scene as it is now, bundled for a job (later edits don't reach a running job).
fn bundle(scene: &s2t_scene::Scene, job: &str) -> Result<PathBuf, String> {
    let dir = user_dir("XDG_CACHE_HOME", ".cache").join("jobs").join(job);
    s2t_jobs::write_bundle(scene, None, &dir).map_err(|e| e.to_string())
}

/// A bundle of the scene as it is now and a fresh dataset folder `datasets/<task>_<suffix>` for a session
/// that plays `task` outside the job queue (teleoperation).
pub fn bundle_for(
    scene: &s2t_scene::Scene,
    scene_path: Option<&Path>,
    task: &Path,
    suffix: &str,
) -> Result<(PathBuf, PathBuf), String> {
    let dataset = output_dir(scene_path, "datasets", &format!("{}_{suffix}", stem(task)))?;
    let bundle = bundle(scene, &format!("{suffix}-{}", stem(&dataset)))?;
    Ok((bundle, dataset))
}

fn stem(path: &Path) -> String {
    path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "run".into())
}

impl Jobs {
    /// Whether a run is still going. Runs share the GPU, so only one goes at a time.
    pub fn busy(&self) -> bool {
        self.runs.iter().any(|r| r.outcome.is_none())
    }

    fn start(&mut self, kind: Kind, output: PathBuf, target: u32, cmd: std::process::Command) -> Result<(), String> {
        let job = Job::spawn(cmd).map_err(|e| e.to_string())?;
        let title = output.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
        self.runs.push(Run {
            kind,
            title,
            output,
            job,
            done: 0,
            target,
            attempts: 0,
            last: String::new(),
            frame: (0, 0),
            preview: None,
            losses: Vec::new(),
            policy: None,
            success_rate: None,
            outcome: None,
            started: Instant::now(),
            seconds: 0.0,
        });
        Ok(())
    }

    /// Starts generating demonstrations of `task` (a task spec file) on `scene` as it is now. Returns the
    /// dataset folder it will write.
    pub fn generate(
        &mut self,
        scene: &s2t_scene::Scene,
        scene_path: Option<&Path>,
        task: &Path,
    ) -> Result<PathBuf, String> {
        let dataset = output_dir(scene_path, "datasets", &stem(task))?;
        let bundle = bundle(scene, &format!("generate-{}", stem(&dataset)))?;
        // The episodes stream into the viewport as they're screened (see `crate::live`), through a folder beside
        // the bundle.
        let live = bundle.parent().map(|dir| dir.join("live"));
        // A vda policy trains on object tokens recorded while generating, so pick vda before generating for it.
        let vda = self.policy == "vda";
        let spec = GenerateSpec {
            task: task.to_path_buf(),
            out: dataset.clone(),
            episodes: self.episodes,
            seed: 0,
            live,
            vda,
        };
        let worker = s2t_jobs::worker_dir().map_err(|e| e.to_string())?;
        self.start(
            Kind::Generate,
            dataset.clone(),
            self.episodes,
            s2t_jobs::generate_command(&worker, &bundle, &spec),
        )?;
        Ok(dataset)
    }

    /// Starts training a policy on `dataset`. Returns the run folder it will write.
    pub fn train(&mut self, scene_path: Option<&Path>, dataset: &Path) -> Result<PathBuf, String> {
        if !dataset.join("meta/info.json").is_file() {
            return Err(format!("{} isn't a dataset (pick a folder written by Generate)", dataset.display()));
        }
        let name = format!("{}-{}", dataset.file_name().unwrap_or_default().to_string_lossy(), self.policy);
        // A run folder is created by the trainer itself, so only its parent is made here.
        let out = output_dir(scene_path, "runs", &name)?;
        let spec = TrainSpec {
            dataset: dataset.to_path_buf(),
            out: out.clone(),
            policy: self.policy.clone(),
            steps: self.steps,
        };
        let worker = s2t_jobs::worker_dir().map_err(|e| e.to_string())?;
        self.start(Kind::Train, out.clone(), self.steps, s2t_jobs::train_command(&worker, &spec))?;
        Ok(out)
    }

    /// Starts evaluating the policy in `policy` (a training run or its `pretrained_model` folder) on `task` in
    /// `scene` as it is now. Returns the folder the episode videos go to.
    pub fn evaluate(
        &mut self,
        scene: &s2t_scene::Scene,
        scene_path: Option<&Path>,
        policy: &Path,
        task: &Path,
    ) -> Result<PathBuf, String> {
        let model = s2t_jobs::find_policy(policy)
            .ok_or_else(|| format!("no trained policy in {} (pick a run folder written by Train)", policy.display()))?;
        let videos = output_dir(scene_path, "evals", &stem(task))?;
        let bundle = bundle(scene, &format!("eval-{}", stem(&videos)))?;
        let spec =
            EvalSpec { task: task.to_path_buf(), policy: model, episodes: self.eval_episodes, videos: videos.clone() };
        let worker = s2t_jobs::worker_dir().map_err(|e| e.to_string())?;
        self.start(
            Kind::Evaluate,
            videos.clone(),
            self.eval_episodes,
            s2t_jobs::eval_command(&worker, &bundle, &spec),
        )?;
        Ok(videos)
    }

    /// Scans the results again if the scene changed (or a run finished) since the last scan.
    pub fn sync_results(&mut self, scene_path: Option<&Path>) {
        if self.scanned_for.as_ref().map(|p| p.as_deref()) != Some(scene_path) {
            self.refresh_results(scene_path);
        }
    }

    /// Scans the scene's results folder and the added ones.
    pub fn refresh_results(&mut self, scene_path: Option<&Path>) {
        let mut roots = vec![results_root(scene_path)];
        for folder in &self.folders {
            let same = |a: &Path, b: &Path| a.canonicalize().ok().is_some_and(|a| b.canonicalize().ok() == Some(a));
            if !roots.iter().any(|r| same(r, folder)) {
                roots.push(folder.clone());
            }
        }
        self.results = Results::default();
        for root in roots {
            self.results.extend(s2t_jobs::history::scan(&root));
        }
        self.scanned_for = Some(scene_path.map(Path::to_path_buf));
    }

    /// Lists `folder`'s results too.
    pub fn add_results_folder(&mut self, folder: PathBuf, scene_path: Option<&Path>) {
        if !self.folders.contains(&folder) {
            self.folders.push(folder);
        }
        self.refresh_results(scene_path);
    }

    /// What generate runs streamed for the viewport's live grid since the last call, oldest first.
    pub fn take_live(&mut self) -> Vec<LiveUpdate> {
        std::mem::take(&mut self.live)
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
        let mut finished = false;
        for run in self.runs.iter_mut().filter(|r| r.outcome.is_none()) {
            for p in run.job.poll() {
                match p {
                    Progress::Episode { index, kept, target, instruction, .. } => {
                        (run.attempts, run.done, run.target, run.last) = (index + 1, kept, target, instruction);
                    }
                    Progress::Dataset { episodes, .. } => run.done = episodes,
                    Progress::Trained { step, total, loss } => {
                        (run.done, run.target) = (step, total);
                        run.losses.push([step as f64, loss as f64]);
                    }
                    Progress::Policy { path } => run.policy = Some(path),
                    Progress::Evaluated { index, succeeded, target, instruction, .. } => {
                        (run.attempts, run.done, run.target, run.last) = (index + 1, succeeded, target, instruction);
                        run.frame = (0, 0);
                    }
                    Progress::Frame { frame, frames, .. } => run.frame = (frame, frames),
                    Progress::SuccessRate { rate, .. } => run.success_rate = Some(rate),
                    // Only recording sessions report these, and they aren't runs.
                    Progress::Recording { .. }
                    | Progress::Joints { .. }
                    | Progress::Prompt(_)
                    | Progress::Previews(_)
                    | Progress::Device(_)
                    | Progress::Notice(_)
                    | Progress::Teleop(_)
                    | Progress::TeleopTarget(_) => {}
                    Progress::Live(event) => self.live.push(LiveUpdate::Event(event)),
                }
            }
            run.seconds = run.started.elapsed().as_secs_f32();
            if run.kind == Kind::Evaluate {
                run.update_preview(ctx);
            }
            if let Some(outcome) = run.job.outcome().cloned() {
                let what = match run.kind {
                    Kind::Generate => "Generating",
                    Kind::Train => "Training",
                    Kind::Evaluate => "Evaluating",
                };
                let line = match &outcome {
                    Outcome::Succeeded => (Severity::Info, run.summary()),
                    Outcome::Cancelled => {
                        (Severity::Warn, format!("Cancelled {} ({})", run.title, run.progress_text()))
                    }
                    Outcome::Failed(e) => (Severity::Error, format!("{what} {} failed:\n{e}", run.title)),
                };
                run.outcome = Some(outcome);
                run.preview = None;
                if run.kind == Kind::Generate {
                    self.live.push(LiveUpdate::Ended);
                }
                // A cancelled worker is killed before it can tidy up its live preview.
                let _ = std::fs::remove_file(run.output.join("preview.png"));
                lines.push(line);
                finished = true;
            }
        }
        if finished {
            // What the run wrote shows up among the results on the next sync.
            self.scanned_for = None;
        }
        if self.busy() {
            ctx.request_repaint_after(std::time::Duration::from_millis(250));
        }
        lines
    }
}

impl Run {
    /// Loads the worker's live preview frame if it changed since the last one.
    fn update_preview(&mut self, ctx: &egui::Context) {
        let path = self.output.join("preview.png");
        let Ok(written) = std::fs::metadata(&path).and_then(|m| m.modified()) else { return };
        if self.preview.as_ref().is_some_and(|(seen, _)| *seen == written) {
            return;
        }
        // The worker replaces the file in one step, but it may vanish as the evaluation ends.
        if let Ok(texture) = crate::policy::load_png(ctx, &path, &format!("eval-preview-{}", self.output.display())) {
            self.preview = Some((written, texture));
        }
    }

    /// Progress in words ("12 / 50 episodes", "4000 / 20000 steps", "7 / 20 succeeded").
    pub fn progress_text(&self) -> String {
        match self.kind {
            Kind::Generate => format!("{} / {} episodes", self.done, self.target),
            Kind::Train => format!("{} / {} steps", self.done, self.target),
            Kind::Evaluate => format!("{} / {} succeeded", self.done, self.attempts.max(self.done)),
        }
    }

    /// What a finished run produced, for the console.
    fn summary(&self) -> String {
        match self.kind {
            Kind::Generate => format!("Wrote {} episodes to {}", self.done, self.output.display()),
            Kind::Train => match &self.policy {
                Some(p) => format!("Trained a policy: {}", p.display()),
                None => format!("Training finished in {}", self.output.display()),
            },
            Kind::Evaluate => format!(
                "{}: {:.0}% of {} episodes succeeded; videos in {}",
                self.title,
                100.0 * self.success_rate.unwrap_or(0.0),
                self.target,
                self.output.display()
            ),
        }
    }
}
