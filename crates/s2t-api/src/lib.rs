//! sim2tudio's control API: what a running studio lets other code read and do.
//!
//! The window implements [`StudioApi`]; extensions (the MCP server) get it through [`Extension::start`] and drive
//! the studio with it. Nothing here knows about a transport or protocol, and nothing in the studio knows about the
//! extensions. Every call blocks until the studio has done it, and must come from a thread other than the UI
//! thread. Edits go through the scene's undo history, as the user's own do.
//!
//! Units follow the scene: metres, radians in data (degrees where a field says so), Z up, and the world origin
//! at the robot base. Entities are named by their id (a UUID) or, where unambiguous, by their name.

use std::path::PathBuf;
use std::sync::Arc;

use glam::{Quat, Vec3};
use s2t_scene::{EntityKind, Transform};
use serde::{Deserialize, Serialize};

/// Why a call failed, in words an agent can act on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<String> for Error {
    fn from(s: String) -> Error {
        Error(s)
    }
}

impl From<&str> for Error {
    fn from(s: &str) -> Error {
        Error(s.to_string())
    }
}

/// The result of every API call.
pub type Result<T> = std::result::Result<T, Error>;

/// What the studio is doing, at a glance.
#[derive(Clone, Debug, Serialize)]
pub struct Status {
    /// The scene file, if the scene was opened or saved.
    pub path: Option<PathBuf>,
    pub name: String,
    pub unsaved: bool,
    /// The selected entity's id.
    pub selection: Option<String>,
    pub can_undo: Option<String>,
    pub can_redo: Option<String>,
    /// Every splat the scene uses: its id, file, and whether it has loaded, is loading or failed.
    pub splats: Vec<SplatStatus>,
    /// "stopped", "paused" or "playing".
    pub simulation: String,
    /// Whether a worker run (generate, train, evaluate) is going.
    pub job_running: bool,
    /// Where the viewport camera is.
    pub view: ViewInfo,
}

/// A splat's loading state.
#[derive(Clone, Debug, Serialize)]
pub struct SplatStatus {
    pub id: String,
    pub path: PathBuf,
    /// "loading", "ready" or "failed: <why>".
    pub state: String,
    pub gaussians: Option<usize>,
    /// How many Gaussians its erasers hide.
    pub hidden: Option<usize>,
}

/// The viewport camera.
#[derive(Clone, Debug, Serialize)]
pub struct ViewInfo {
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub fov_y_deg: f32,
}

/// Where to look from: an eye and a target in world space, with a vertical field of view.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViewSpec {
    pub eye: Vec3,
    pub target: Vec3,
    pub fov_y_deg: f32,
}

/// A change to an entity; fields left `None` stay as they are.
#[derive(Clone, Debug, Default)]
pub struct EntityChange {
    pub name: Option<String>,
    /// A change to its world pose (for erasers too, though they're stored in their splat's frame).
    pub pose: Option<PoseChange>,
    pub visible: Option<bool>,
    /// Replaces what the entity is (a collider's shape, a camera's intrinsics, an eraser's mode...).
    pub kind: Option<EntityKind>,
}

/// A change to a placement: the parts given replace the current ones.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PoseChange {
    pub translation: Option<Vec3>,
    pub rotation: Option<Quat>,
    pub scale: Option<Vec3>,
}

impl PoseChange {
    /// `base` with the given parts replaced.
    pub fn apply(&self, base: Transform) -> Transform {
        Transform {
            translation: self.translation.unwrap_or(base.translation),
            rotation: self.rotation.unwrap_or(base.rotation),
            scale: self.scale.unwrap_or(base.scale),
        }
    }
}

/// A rendered picture, PNG-encoded.
#[derive(Clone, Debug)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub png: Vec<u8>,
}

/// A command from the studio's command table.
#[derive(Clone, Debug, Serialize)]
pub struct CommandInfo {
    pub name: String,
    pub label: String,
    pub enabled: bool,
    /// Commands that open a file dialog can't be run through the API; use the tool that takes a path.
    pub needs_dialog: bool,
}

/// A line from the studio's console.
#[derive(Clone, Debug, Serialize)]
pub struct LogLine {
    /// "info", "warn" or "error".
    pub severity: String,
    pub text: String,
}

/// The result of levelling a splat on its desk.
#[derive(Clone, Debug, Serialize)]
pub struct LevelInfo {
    /// How far the desk points are from flat, in millimetres.
    pub rms_mm: f32,
    /// The desk collider added with it, if one was.
    pub desk_collider: Option<String>,
}

/// The result of adding a ruler.
#[derive(Clone, Debug, Serialize)]
pub struct RulerInfo {
    pub id: String,
    /// Its length in the splat's own units.
    pub local_length: f32,
    /// The splat's scale after the rulers were applied, if they were.
    pub scale: Option<f32>,
    /// Each ruler's disagreement with the fitted scale, in millimetres.
    pub residuals_mm: Vec<f32>,
}

/// Gaussian centres sampled from a splat, in world space.
#[derive(Clone, Debug, Serialize)]
pub struct SplatSample {
    /// How many Gaussians matched before sampling.
    pub matched: usize,
    /// `[x, y, z, opacity]`, at most the limit asked for, spread evenly over the matches.
    pub points: Vec<[f32; 4]>,
}

/// What to do with the simulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimAction {
    /// Just report its state.
    State,
    Play,
    Pause,
    /// Recompile the scene and start again from its initial state.
    Reset,
    Stop,
}

/// The simulation's state.
#[derive(Clone, Debug, Serialize)]
pub struct SimState {
    /// "stopped", "paused" or "playing".
    pub state: String,
    pub time: Option<f64>,
    /// Joint positions (MuJoCo's qpos), when running.
    pub qpos: Option<Vec<f64>>,
    /// Each actuator's name and current control.
    pub controls: Vec<(String, f64)>,
}

/// A worker run the studio started this session.
#[derive(Clone, Debug, Serialize)]
pub struct JobInfo {
    /// "generate", "train" or "evaluate".
    pub kind: String,
    pub title: String,
    pub output: PathBuf,
    /// "12 / 50 episodes", "4000 / 20000 steps"...
    pub progress: String,
    pub done: u32,
    pub target: u32,
    pub seconds: f32,
    /// "running", "succeeded", "cancelled" or "failed: <why>".
    pub state: String,
    /// The last training loss reported.
    pub loss: Option<f64>,
    /// The trained policy's folder, once training finished.
    pub policy: Option<PathBuf>,
    pub success_rate: Option<f32>,
}

/// The recording session on real hardware, as the Record tab shows it.
#[derive(Clone, Debug, Default, Serialize)]
pub struct RecordStatus {
    /// Whether a session is running (connecting, connected, or finishing).
    pub connected: bool,
    /// "connecting", "teleop" (the robot follows, nothing recorded), "recording" or "saving"; empty when not
    /// connected.
    pub state: String,
    /// Episodes in the dataset, and frames in the episode being recorded.
    pub episodes: u32,
    pub frame: u32,
    /// The folder episodes go into.
    pub dataset: Option<PathBuf>,
    /// The instruction the next episode is recorded with.
    pub task: String,
    /// What a device is waiting for the user to do; answer it with `record` `answer`.
    pub prompt: Option<String>,
    /// The robot's latest joint readings, by LeRobot feature name.
    pub joints: std::collections::BTreeMap<String, f32>,
    /// The rig recorded with.
    pub rig: Option<s2t_jobs::rig::Rig>,
}

/// What a recording session can be told.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecordAction {
    /// Start an episode (with the given instruction, or the last one).
    Start,
    /// End the episode and keep it.
    Save,
    /// End the episode and throw it away.
    Discard,
    /// Answer the prompt a device is waiting on.
    Answer,
    /// End the session.
    Disconnect,
}

/// How an extension is doing, shown in the studio's status bar.
#[derive(Clone, Debug, PartialEq)]
pub struct ExtensionStatus {
    /// The extension's `name()`: a newer status replaces its older one.
    pub extension: &'static str,
    pub light: Light,
    /// A word or two beside the light.
    pub label: String,
    /// The tooltip: where to reach it and what it did last.
    pub detail: String,
}

/// The colour of an extension's status light.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Light {
    /// Running, waiting for work.
    Ready,
    /// Doing something for someone right now.
    Busy,
    /// Not running: the detail says why.
    Failed,
}

/// What a running studio lets other code read and do.
pub trait StudioApi: Send + Sync {
    /// Shows `status` in the window, replacing what the same extension showed before.
    fn show_status(&self, status: ExtensionStatus);

    // ---- reading
    fn status(&self) -> Result<Status>;
    /// The scene document, exactly as it would be saved (entities with ids, transforms and kinds).
    fn scene(&self) -> Result<serde_json::Value>;
    /// The last `count` console lines, oldest first.
    fn log(&self, count: usize) -> Result<Vec<LogLine>>;
    /// The studio's named actions, for [`StudioApi::run_command`].
    fn commands(&self) -> Result<Vec<CommandInfo>>;

    // ---- scene files
    fn new_scene(&self) -> Result<()>;
    fn open_scene(&self, path: PathBuf) -> Result<()>;
    /// Saves to `path`, or to the scene's own file when none. Returns where it saved.
    fn save_scene(&self, path: Option<PathBuf>) -> Result<PathBuf>;

    // ---- editing
    /// Adds a splat from a `.ply` or `.spz` file and waits (up to `wait_s` seconds) for it to load. Returns its id.
    fn import_splat(&self, path: PathBuf, wait_s: f32) -> Result<String>;
    /// Adds an entity and returns its id. A name already taken gets a number appended.
    fn add_entity(&self, name: &str, transform: Transform, kind: EntityKind) -> Result<String>;
    fn update_entity(&self, entity: &str, change: EntityChange) -> Result<()>;
    fn delete_entities(&self, entities: &[String]) -> Result<()>;
    /// Selects an entity (what the gizmo and the inspector act on), or clears the selection.
    fn select(&self, entity: Option<&str>) -> Result<()>;
    /// Returns the undone step's label, or none when there was nothing to undo.
    fn undo(&self) -> Result<Option<String>>;
    fn redo(&self) -> Result<Option<String>>;
    /// Runs one of the studio's named actions as its menu item or shortcut would.
    fn run_command(&self, name: &str) -> Result<()>;

    // ---- calibration
    /// Levels a splat (the first when none) so the plane through `points` (world space, on the desk) becomes
    /// `z = 0`, optionally adding a desk collider that covers them.
    fn level_desk(&self, splat: Option<&str>, points: Vec<Vec3>, add_desk_collider: bool) -> Result<LevelInfo>;
    /// Adds a ruler between two world points on a splat, with the real distance between them when known, and
    /// rescales the splat to agree with all its rulers when `apply_scale`.
    fn add_ruler(
        &self,
        splat: Option<&str>,
        a: Vec3,
        b: Vec3,
        real_length_m: Option<f32>,
        apply_scale: bool,
    ) -> Result<RulerInfo>;
    /// Puts the robot base at `base` (world space) and moves the whole scene so the base is the new origin.
    fn place_robot(&self, base: Transform) -> Result<()>;

    // ---- looking
    /// Moves the viewport camera.
    fn set_view(&self, view: ViewSpec) -> Result<()>;
    /// Renders the splat and the robot from `view` (the viewport camera when none) at `width` by `height`, with
    /// the viewport's wireframes on top when `overlays`.
    fn render_view(&self, view: Option<ViewSpec>, width: u32, height: u32, overlays: bool) -> Result<Image>;
    /// Renders what a scene camera sees, as its preview tile does, at its own resolution times `scale`.
    fn render_camera(&self, camera: &str, scale: f32) -> Result<Image>;
    /// The whole window as it is on screen.
    fn screenshot(&self) -> Result<Image>;
    /// The world point under pixel `(x, y)` of a `width` by `height` render from `view`: the nearest of the
    /// splat surface and the collider surfaces, or none.
    fn pick(&self, view: Option<ViewSpec>, width: u32, height: u32, x: f32, y: f32) -> Result<Option<Vec3>>;
    /// Gaussian centres of a splat (the first when none) inside a world-space box, at least `min_opacity`
    /// opaque and not erased, evenly thinned to at most `limit`.
    fn splat_points(
        &self,
        splat: Option<&str>,
        min: Vec3,
        max: Vec3,
        min_opacity: f32,
        limit: usize,
    ) -> Result<SplatSample>;

    // ---- simulation and data
    fn simulation(&self, action: SimAction) -> Result<SimState>;
    /// Renders every camera with the worker (MuJoCo over the splat, as datasets see it) and waits for the images.
    fn render_policy_view(&self) -> Result<Vec<(String, PathBuf)>>;
    /// Starts generating `episodes` demonstrations of a task spec. Returns the dataset folder.
    fn generate(&self, task: PathBuf, episodes: Option<u32>) -> Result<PathBuf>;
    /// Starts training a policy (`smolvla` or `act`) on a dataset. Returns the run folder.
    fn train(&self, dataset: PathBuf, steps: Option<u32>, policy: Option<String>) -> Result<PathBuf>;
    /// Starts evaluating a trained policy on a task. Returns the folder its videos go to.
    fn evaluate(&self, policy: PathBuf, task: PathBuf, episodes: Option<u32>) -> Result<PathBuf>;
    fn jobs(&self) -> Result<Vec<JobInfo>>;
    /// Cancels the running job. Returns whether there was one.
    fn cancel_job(&self) -> Result<bool>;

    // ---- recording on real hardware
    /// Sets the recording rig (robot, teleoperator, cameras, fps, adapter packages). It is saved for next
    /// time and has nothing to do with the scene.
    fn set_rig(&self, rig: s2t_jobs::rig::Rig) -> Result<()>;
    /// Asks the worker, with the rig's adapters, which robot, teleoperator and camera types it can drive and
    /// which serial ports and cameras are plugged in. Takes a few seconds.
    fn devices(&self) -> Result<serde_json::Value>;
    /// Connects the rig and starts teleoperating; episodes go into `<folder>/<dataset>` (added to if it exists),
    /// the folder staying as it was set when `None`. Returns the dataset folder.
    fn record_connect(&self, dataset: String, folder: Option<PathBuf>) -> Result<PathBuf>;
    /// Tells the session to start, save or discard an episode, answer a prompt, or disconnect.
    fn record(&self, action: RecordAction, task: Option<String>, max_s: Option<f32>) -> Result<RecordStatus>;
    fn record_status(&self) -> Result<RecordStatus>;
}

/// Something that plugs into the studio: started with the API once the window is up, and offered the command
/// line first.
pub trait Extension: Send + Sync {
    fn name(&self) -> &'static str;

    /// A command line meant for this extension (`sim2tudio mcp`) runs here instead of the window; returns the exit
    /// code, or `None` when the arguments aren't its.
    fn run_cli(&self, _args: &[String]) -> Option<i32> {
        None
    }

    /// Called once the window is up, from the UI thread: start your own threads here.
    fn start(&self, _api: Arc<dyn StudioApi>) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pose_change_replaces_only_what_it_gives() {
        let base = Transform { translation: Vec3::X, rotation: Quat::from_rotation_z(1.0), scale: Vec3::splat(2.0) };
        let moved = PoseChange { translation: Some(Vec3::Y), ..Default::default() }.apply(base);
        assert_eq!((moved.translation, moved.rotation, moved.scale), (Vec3::Y, base.rotation, base.scale));
        assert_eq!(PoseChange::default().apply(base), base);
    }
}
