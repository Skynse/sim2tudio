//! Results already on disk: the datasets, training runs and evaluations in a results folder (the one beside a
//! scene, or any other), however they were started — from the studio, a shell or an agent. The Jobs tab lists
//! them so a finished run can be looked at again after the studio restarts.
//!
//! A results folder holds `datasets/<name>` (LeRobot datasets), `runs/<name>` (`lerobot-train` output folders)
//! and `evals/<name>` (one video per evaluation episode). The worker also leaves small JSON files that make the
//! listing richer, but nothing depends on them: a training run without `s2t_progress.jsonl` just has no loss
//! curve, and an evaluation without `summary.json` is counted from its video names.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// The training progress the worker saves in a run folder, one JSON line per log report.
pub const TRAIN_PROGRESS: &str = "s2t_progress.jsonl";
/// What a training run was asked to do (dataset, policy, steps), saved in its folder by the worker.
pub const TRAIN_SPEC: &str = "s2t_train.json";
/// The per-episode records the worker saves in an evaluation folder, one JSON line per episode.
pub const EVAL_EPISODES: &str = "episodes.jsonl";
/// An evaluation's result (success rate, policy, task), saved in its folder when it completes.
pub const EVAL_SUMMARY: &str = "summary.json";

/// A LeRobot dataset.
#[derive(Clone, Debug, PartialEq)]
pub struct DatasetResult {
    pub path: PathBuf,
    pub episodes: u32,
    pub frames: u32,
    pub fps: u32,
}

/// A training run, finished or not.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainingResult {
    pub path: PathBuf,
    /// The policy it trained (its latest checkpoint), if it has saved one.
    pub policy: Option<PathBuf>,
    /// The step of the latest checkpoint.
    pub checkpoint_step: Option<u32>,
    /// The steps it was asked for, the dataset and policy type, when the worker recorded them.
    pub total_steps: Option<u32>,
    pub dataset: Option<PathBuf>,
    pub policy_type: Option<String>,
    /// `[step, loss]` at each log report.
    pub losses: Vec<[f64; 2]>,
}

/// One evaluation episode and its video.
#[derive(Clone, Debug, PartialEq)]
pub struct EvalEpisode {
    pub index: u32,
    pub success: bool,
    pub video: PathBuf,
    pub instruction: Option<String>,
}

/// An evaluation, complete or stopped part way.
#[derive(Clone, Debug, PartialEq)]
pub struct EvalResult {
    pub path: PathBuf,
    /// Its episodes in order.
    pub episodes: Vec<EvalEpisode>,
    /// The episodes it was asked for, if it recorded a summary (so it ran to the end).
    pub target: Option<u32>,
    pub policy: Option<PathBuf>,
    pub task: Option<PathBuf>,
}

impl EvalResult {
    /// The episodes that succeeded.
    pub fn successes(&self) -> u32 {
        self.episodes.iter().filter(|e| e.success).count() as u32
    }

    /// Whether every episode it was asked for ran.
    pub fn complete(&self) -> bool {
        self.target.is_some_and(|t| self.episodes.len() as u32 >= t)
    }
}

/// Everything in one results folder, newest first in each list.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Results {
    pub datasets: Vec<DatasetResult>,
    pub trainings: Vec<TrainingResult>,
    pub evals: Vec<EvalResult>,
}

impl Results {
    /// Adds another folder's results (scanning several folders shows them together).
    pub fn extend(&mut self, other: Results) {
        self.datasets.extend(other.datasets);
        self.trainings.extend(other.trainings);
        self.evals.extend(other.evals);
    }

    pub fn is_empty(&self) -> bool {
        self.datasets.is_empty() && self.trainings.is_empty() && self.evals.is_empty()
    }
}

/// The results in `root` (its `datasets/`, `runs/` and `evals/` folders). Folders that aren't results are
/// skipped; a missing `root` has none.
pub fn scan(root: &Path) -> Results {
    Results {
        datasets: subfolders(&root.join("datasets")).iter().filter_map(|d| dataset(d)).collect(),
        trainings: subfolders(&root.join("runs")).iter().filter_map(|d| training(d)).collect(),
        evals: subfolders(&root.join("evals")).iter().filter_map(|d| evaluation(d)).collect(),
    }
}

/// The folders in `dir` (following links), most recently changed first.
fn subfolders(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut dirs: Vec<(SystemTime, PathBuf)> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .map(|p| (std::fs::metadata(&p).and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH), p))
        .collect();
    dirs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    dirs.into_iter().map(|(_, p)| p).collect()
}

fn read_json(path: &Path) -> Option<serde_json::Value> {
    serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
}

/// The JSON objects in a JSON-lines file, skipping lines that aren't one.
fn read_json_lines(path: &Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(path)
        .map(|s| s.lines().filter_map(|l| serde_json::from_str(l).ok()).collect())
        .unwrap_or_default()
}

fn uint(v: &serde_json::Value, key: &str) -> Option<u32> {
    v.get(key)?.as_u64().map(|n| n as u32)
}

fn text(v: &serde_json::Value, key: &str) -> Option<String> {
    v.get(key)?.as_str().map(str::to_owned)
}

fn dataset(dir: &Path) -> Option<DatasetResult> {
    let info = read_json(&dir.join("meta/info.json"))?;
    Some(DatasetResult {
        path: dir.to_path_buf(),
        episodes: uint(&info, "total_episodes").unwrap_or(0),
        frames: uint(&info, "total_frames").unwrap_or(0),
        fps: uint(&info, "fps").unwrap_or(0),
    })
}

fn training(dir: &Path) -> Option<TrainingResult> {
    let checkpoints = dir.join("checkpoints");
    let spec = read_json(&dir.join(TRAIN_SPEC));
    if !checkpoints.is_dir() && spec.is_none() {
        return None;
    }
    // Checkpoints are folders named by their step ("005000"); `last` links to the newest.
    let checkpoint_step = std::fs::read_dir(&checkpoints)
        .map(|it| it.flatten().filter_map(|e| e.file_name().to_str()?.parse::<u32>().ok()).max())
        .ok()
        .flatten();
    let losses = read_json_lines(&dir.join(TRAIN_PROGRESS))
        .iter()
        .filter_map(|v| Some([v.get("step")?.as_f64()?, v.get("loss")?.as_f64()?]))
        .collect();
    Some(TrainingResult {
        path: dir.to_path_buf(),
        policy: crate::find_policy(dir),
        checkpoint_step,
        total_steps: spec.as_ref().and_then(|s| uint(s, "steps")),
        dataset: spec.as_ref().and_then(|s| text(s, "dataset")).map(PathBuf::from),
        policy_type: spec.as_ref().and_then(|s| text(s, "policy")),
        losses,
    })
}

/// An episode video's index and outcome, from its name (`episode_007_ok.mp4`, `episode_008_fail.mp4`).
fn episode_video(path: &Path) -> Option<(u32, bool)> {
    let stem = path.file_stem()?.to_str()?;
    let (index, outcome) = stem.strip_prefix("episode_")?.split_once('_')?;
    let success = match outcome {
        "ok" => true,
        "fail" => false,
        _ => return None,
    };
    Some((index.parse().ok()?, success))
}

fn evaluation(dir: &Path) -> Option<EvalResult> {
    let mut episodes: Vec<EvalEpisode> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "mp4"))
        .filter_map(|video| {
            let (index, success) = episode_video(&video)?;
            Some(EvalEpisode { index, success, video, instruction: None })
        })
        .collect();
    let summary = read_json(&dir.join(EVAL_SUMMARY));
    if episodes.is_empty() && summary.is_none() {
        return None;
    }
    episodes.sort_by_key(|e| e.index);
    for record in read_json_lines(&dir.join(EVAL_EPISODES)) {
        let index = uint(&record, "episode");
        if let Some(e) = episodes.iter_mut().find(|e| Some(e.index) == index) {
            e.instruction = text(&record, "instruction");
        }
    }
    Some(EvalResult {
        path: dir.to_path_buf(),
        episodes,
        target: summary.as_ref().and_then(|s| uint(s, "episodes")),
        policy: summary.as_ref().and_then(|s| text(s, "policy")).map(PathBuf::from),
        task: summary.as_ref().and_then(|s| text(s, "task")).map(PathBuf::from),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn write(path: &Path, contents: &str) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, contents).unwrap();
    }

    #[test]
    fn an_empty_or_missing_folder_has_no_results() {
        let dir = tempfile::tempdir().unwrap();
        assert!(scan(dir.path()).is_empty());
        assert!(scan(&dir.path().join("missing")).is_empty());
    }

    #[test]
    fn datasets_are_read_from_their_info() {
        let dir = tempfile::tempdir().unwrap();
        let info = r#"{"total_episodes": 100, "total_frames": 30000, "fps": 30, "features": {}}"#;
        write(&dir.path().join("datasets/place_cube/meta/info.json"), info);
        fs::create_dir_all(dir.path().join("datasets/not_a_dataset")).unwrap();
        let results = scan(dir.path());
        assert_eq!(
            results.datasets,
            [DatasetResult { path: dir.path().join("datasets/place_cube"), episodes: 100, frames: 30000, fps: 30 }]
        );
    }

    #[cfg(unix)]
    #[test]
    fn linked_results_are_listed() {
        let dir = tempfile::tempdir().unwrap();
        let elsewhere = dir.path().join("elsewhere/place_cube");
        write(&elsewhere.join("meta/info.json"), r#"{"total_episodes": 3}"#);
        fs::create_dir_all(dir.path().join("scene/datasets")).unwrap();
        std::os::unix::fs::symlink(&elsewhere, dir.path().join("scene/datasets/place_cube")).unwrap();
        let datasets = scan(&dir.path().join("scene")).datasets;
        assert_eq!(datasets.iter().map(|d| d.episodes).collect::<Vec<_>>(), [3]);
    }

    #[test]
    fn a_training_run_has_its_latest_checkpoint_and_loss_curve() {
        let dir = tempfile::tempdir().unwrap();
        let run = dir.path().join("runs/place_cube-smolvla");
        for step in ["005000", "015000", "010000"] {
            write(&run.join(format!("checkpoints/{step}/pretrained_model/config.json")), "{}");
            write(&run.join(format!("checkpoints/{step}/pretrained_model/model.safetensors")), "");
        }
        write(&run.join("checkpoints/last/pretrained_model/config.json"), "{}");
        write(&run.join("checkpoints/last/pretrained_model/model.safetensors"), "");
        write(&run.join(TRAIN_SPEC), r#"{"dataset": "/d/place_cube", "policy": "smolvla", "steps": 20000}"#);
        write(
            &run.join(TRAIN_PROGRESS),
            "{\"step\": 50, \"total\": 20000, \"loss\": 0.4}\nnot json\n{\"step\": 100, \"total\": 20000, \"loss\": 0.2}\n",
        );
        let t = &scan(dir.path()).trainings[0];
        assert_eq!(t.checkpoint_step, Some(15000));
        assert_eq!(t.policy, Some(run.join("checkpoints/last/pretrained_model")));
        assert_eq!(t.total_steps, Some(20000));
        assert_eq!(t.dataset, Some(PathBuf::from("/d/place_cube")));
        assert_eq!(t.policy_type.as_deref(), Some("smolvla"));
        assert_eq!(t.losses, [[50.0, 0.4], [100.0, 0.2]]);
    }

    #[test]
    fn a_run_without_the_workers_files_still_lists() {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir_all(dir.path().join("runs/started/checkpoints")).unwrap();
        fs::create_dir_all(dir.path().join("runs/unrelated")).unwrap();
        let trainings = scan(dir.path()).trainings;
        assert_eq!(trainings.len(), 1);
        assert_eq!((trainings[0].policy.as_ref(), trainings[0].checkpoint_step), (None, None));
        assert!(trainings[0].losses.is_empty());
    }

    #[test]
    fn an_evaluation_is_counted_from_its_videos() {
        let dir = tempfile::tempdir().unwrap();
        let eval = dir.path().join("evals/ckpt15k");
        for name in ["episode_001_ok.mp4", "episode_000_fail.mp4", "episode_002_ok.mp4", "notes.mp4", "x.txt"] {
            write(&eval.join(name), "");
        }
        let e = &scan(dir.path()).evals[0];
        let outcomes: Vec<_> = e.episodes.iter().map(|e| (e.index, e.success)).collect();
        assert_eq!(outcomes, [(0, false), (1, true), (2, true)]);
        assert_eq!(e.successes(), 2);
        assert!(!e.complete(), "without a summary it may have stopped early");
    }

    #[test]
    fn a_finished_evaluation_has_its_summary_and_instructions() {
        let dir = tempfile::tempdir().unwrap();
        let eval = dir.path().join("evals/place_cube");
        write(&eval.join("episode_000_ok.mp4"), "");
        write(&eval.join("episode_001_fail.mp4"), "");
        write(
            &eval.join(EVAL_EPISODES),
            "{\"episode\": 0, \"instruction\": \"put it left\"}\n{\"episode\": 1, \"instruction\": \"put it right\"}\n",
        );
        write(&eval.join(EVAL_SUMMARY), r#"{"success_rate": 0.5, "episodes": 2, "policy": "/p", "task": "/t.toml"}"#);
        let e = &scan(dir.path()).evals[0];
        assert!(e.complete());
        assert_eq!(e.episodes[1].instruction.as_deref(), Some("put it right"));
        assert_eq!((e.policy.as_deref(), e.task.as_deref()), (Some(Path::new("/p")), Some(Path::new("/t.toml"))));
    }
}
