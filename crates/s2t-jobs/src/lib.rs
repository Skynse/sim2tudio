//! The bridge to the Python worker (`python/`, run with uv). The studio never renders training images
//! itself; it writes a *bundle* (the scene compiled to MJCF, the splat with its world transform, the
//! cameras, and optionally the simulation state to render) and runs `s2t-worker` on it.
//!
//! Bundles are plain files so an agent or a shell can drive the worker without the app: see
//! `sim2tudio export`. Quick renders run to completion ([`render`]); long runs such as generating
//! demonstrations are [`Job`]s that stream progress.

pub mod history;
mod job;
pub mod record;
pub mod rig;
pub mod teleop;

pub use history::{DatasetResult, EvalEpisode, EvalResult, Results, TrainingResult};
pub use job::{
    EvalSpec, GenerateSpec, Job, Live, Outcome, Progress, TrainSpec, dataset_dir, eval_command, find_policy,
    generate_command, train_command,
};

use s2t_scene::{EntityKind, EraseMode, Scene, Shape};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Command;

/// The bundle format version the worker expects.
pub const BUNDLE_VERSION: u32 = 1;

/// Why a bundle couldn't be written or the worker failed.
#[derive(Debug, thiserror::Error)]
pub enum JobError {
    #[error(transparent)]
    Build(#[from] s2t_sim::BuildError),
    #[error("{0}")]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Json(#[from] serde_json::Error),
    #[error("can't find the Python worker; set S2T_WORKER to the sim2tudio python directory")]
    NoWorker,
    #[error("can't run uv ({0}); install it from https://docs.astral.sh/uv/")]
    NoUv(std::io::Error),
    #[error("the worker failed:\n{0}")]
    Worker(String),
}

/// The splat behind the scene, and where it sits in the world (a uniform scale, as the rulers solve for).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SplatRef {
    pub path: PathBuf,
    pub translation: [f32; 3],
    /// Quaternion as (x, y, z, w).
    pub rotation: [f32; 4],
    pub scale: f32,
    /// Eraser volumes on the splat; the worker leaves the Gaussians they hide out of its renders.
    #[serde(default)]
    pub erasers: Vec<EraserRef>,
    /// The splat's surface snap distance in metres (`Splat::surface_snap_m`).
    pub surface_snap: f32,
}

/// An eraser volume as the worker reads it: its pose in the splat's local frame, its shape (in splat units)
/// and whether it erases or keeps what's inside.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EraserRef {
    pub translation: [f32; 3],
    /// Quaternion as (x, y, z, w).
    pub rotation: [f32; 4],
    pub shape: Shape,
    pub mode: EraseMode,
}

/// One camera to render, by its MuJoCo (and LeRobot) name.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraRef {
    pub name: String,
    pub width: u32,
    pub height: u32,
}

/// Everything the worker needs to render the scene's cameras.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Bundle {
    pub version: u32,
    /// The scene as MJCF (absolute mesh paths, static colliders in the hidden geom group).
    pub mjcf: PathBuf,
    pub splat: Option<SplatRef>,
    pub cameras: Vec<CameraRef>,
    /// Joint positions to render instead of the model's initial state (a running simulation's).
    pub qpos: Option<Vec<f64>>,
}

/// Writes `scene.xml` and `bundle.json` into `dir` and returns the bundle file's path.
pub fn write_bundle(scene: &Scene, qpos: Option<Vec<f64>>, dir: &Path) -> Result<PathBuf, JobError> {
    std::fs::create_dir_all(dir)?;
    let mjcf = dir.join("scene.xml");
    std::fs::write(&mjcf, s2t_sim::export_xml(scene)?)?;
    let splat = scene.entities.iter().find_map(|e| match &e.kind {
        EntityKind::Splat(s) if e.visible => Some(SplatRef {
            path: s.path.canonicalize().unwrap_or_else(|_| s.path.clone()),
            translation: e.transform.translation.to_array(),
            rotation: e.transform.rotation.normalize().to_array(),
            scale: e.transform.scale.x,
            surface_snap: s.surface_snap_m,
            erasers: scene
                .entities
                .iter()
                .filter_map(|r| match &r.kind {
                    EntityKind::Eraser(x) if x.target == e.id => Some(EraserRef {
                        translation: r.transform.translation.to_array(),
                        rotation: r.transform.rotation.normalize().to_array(),
                        shape: x.shape,
                        mode: x.mode,
                    }),
                    _ => None,
                })
                .collect(),
        }),
        _ => None,
    });
    let cameras = scene
        .entities
        .iter()
        .filter_map(|e| match &e.kind {
            EntityKind::Camera(c) => Some(CameraRef { name: e.name.clone(), width: c.width, height: c.height }),
            _ => None,
        })
        .collect();
    let bundle = Bundle { version: BUNDLE_VERSION, mjcf: mjcf.canonicalize()?, splat, cameras, qpos };
    let path = dir.join("bundle.json");
    std::fs::write(&path, serde_json::to_string_pretty(&bundle)?)?;
    Ok(path)
}

/// The worker's uv project: `$S2T_WORKER`, else `python/` in the source tree.
pub fn worker_dir() -> Result<PathBuf, JobError> {
    let from_env = std::env::var_os("S2T_WORKER").map(PathBuf::from);
    let source_tree = Some(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../python")));
    [from_env, source_tree].into_iter().flatten().find(|d| d.join("pyproject.toml").is_file()).ok_or(JobError::NoWorker)
}

/// The command that renders `cameras` (all of them if empty) from a bundle into `out_dir` as
/// `<camera>.png`.
pub fn render_command(worker: &Path, bundle: &Path, cameras: &[String], out_dir: &Path) -> Command {
    let mut cmd = Command::new("uv");
    cmd.arg("run").arg("--project").arg(worker).arg("s2t-worker").arg("render").arg("--bundle").arg(bundle);
    for c in cameras {
        cmd.arg("--camera").arg(c);
    }
    cmd.arg("--out-dir").arg(out_dir);
    cmd
}

/// Runs the worker to render a bundle's cameras and returns the images it wrote. Blocks; the app runs it
/// on a thread.
pub fn render(bundle: &Path, cameras: &[String], out_dir: &Path) -> Result<Vec<PathBuf>, JobError> {
    let output = render_command(&worker_dir()?, bundle, cameras, out_dir).output().map_err(JobError::NoUv)?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let tail: Vec<_> = stderr.lines().rev().take(20).collect();
        return Err(JobError::Worker(tail.into_iter().rev().collect::<Vec<_>>().join("\n")));
    }
    // The worker prints one JSON object per image it wrote.
    let stdout = String::from_utf8_lossy(&output.stdout);
    Ok(stdout
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter_map(|v| v.get("image").and_then(|p| p.as_str()).map(PathBuf::from))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bundle_names_the_cameras_and_compiles() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_bundle(&Scene::default(), Some(vec![0.0; 6]), dir.path()).unwrap();
        let bundle: Bundle = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        assert_eq!(bundle.version, BUNDLE_VERSION);
        assert!(bundle.mjcf.is_absolute() && bundle.mjcf.is_file());
        let names: Vec<_> = bundle.cameras.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["wrist", "front"]);
        assert_eq!(bundle.splat, None);
    }

    #[test]
    fn a_bundle_carries_the_splats_erasers() {
        use s2t_scene::{Entity, Eraser, Splat, Transform};
        let mut scene = Scene::default();
        let splat = scene.add(Entity::new("Desk", Transform::IDENTITY, EntityKind::Splat(Splat::new("d.ply"))));
        let eraser = Eraser { target: splat, shape: Shape::Sphere { radius: 0.1 }, mode: EraseMode::Keep };
        scene.add(Entity::new(
            "Keep",
            Transform::from_translation(s2t_scene::glam::Vec3::X),
            EntityKind::Eraser(eraser),
        ));
        let dir = tempfile::tempdir().unwrap();
        let json = std::fs::read_to_string(write_bundle(&scene, None, dir.path()).unwrap()).unwrap();
        let bundle: Bundle = serde_json::from_str(&json).unwrap();
        let erasers = bundle.splat.unwrap().erasers;
        assert_eq!(erasers.len(), 1);
        assert_eq!(erasers[0].translation, [1.0, 0.0, 0.0]);
        // The layout python/src/s2t_worker/erasers.py reads.
        let raw: serde_json::Value = serde_json::from_str(&json).unwrap();
        let e = &raw["splat"]["erasers"][0];
        assert_eq!(e["shape"], serde_json::json!({"type": "sphere", "radius": 0.1}));
        assert_eq!(e["mode"], "keep");
        assert_eq!(e["rotation"], serde_json::json!([0.0, 0.0, 0.0, 1.0]));
    }

    #[test]
    fn a_bundle_carries_the_splats_surface_snap() {
        use s2t_scene::{Entity, Splat, Transform};
        let mut scene = Scene::default();
        let mut desk = Splat::new("d.ply");
        desk.surface_snap_m = 0.015;
        scene.add(Entity::new("Desk", Transform::IDENTITY, EntityKind::Splat(desk)));
        let dir = tempfile::tempdir().unwrap();
        let json = std::fs::read_to_string(write_bundle(&scene, None, dir.path()).unwrap()).unwrap();
        let raw: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert!((raw["splat"]["surface_snap"].as_f64().unwrap() - 0.015).abs() < 1e-6);
    }

    #[test]
    fn the_render_command_runs_the_worker_through_uv() {
        let cmd = render_command(Path::new("/w"), Path::new("/b.json"), &["wrist".into()], Path::new("/out"));
        let args: Vec<_> = cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert_eq!(cmd.get_program(), "uv");
        assert_eq!(
            args,
            [
                "run",
                "--project",
                "/w",
                "s2t-worker",
                "render",
                "--bundle",
                "/b.json",
                "--camera",
                "wrist",
                "--out-dir",
                "/out"
            ]
        );
    }
}
