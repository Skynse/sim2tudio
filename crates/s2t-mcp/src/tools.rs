//! The MCP tools: each one turns its arguments into an `s2t_api` call and its answer into JSON text, or into a
//! PNG for the tools that render.

use std::path::PathBuf;
use std::sync::Arc;

use base64::Engine;
use rmcp::handler::server::{router::tool::ToolRouter, wrapper::Parameters};
use rmcp::model::{CallToolResult, ContentBlock, Implementation, ServerCapabilities, ServerConfig};
use rmcp::{ErrorData, ServerHandler, tool, tool_handler, tool_router};
use s2t_api::{EntityChange, Image, SimAction, StudioApi};
use s2t_scene::Transform;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::args::{Pose, View, entity_kind, point};
use crate::monitor::Monitor;

const INSTRUCTIONS: &str = "sim2tudio is a studio for sim-to-real robot learning with an SO-101 arm. These tools \
drive the studio window open on the user's screen: they see what it shows, and every edit goes through its undo \
history, so the user can undo what you do.\n\
Units are metres and kilograms, Z is up, and the world origin is the robot base on the desk (a levelled desk is \
z = 0). Cameras look down their local -Z with +Y up; a camera's name is its LeRobot image key.\n\
The workflow: `import_splat` a scan of the desk (captured without the arm); measure it with `splat_points`, `pick` \
and `render_view`; give it metric scale with `add_ruler` against a known length; `level_desk` with points on the \
desk; `place_robot` where the real base is; erase leftovers with an eraser; add colliders for the desk and the \
objects; add cameras; then `generate`, `train` and `evaluate`, following them with `jobs`. Real demonstrations are recorded with the \
user teleoperating: `set_rig`, `devices`, `record_connect`, then `record` start/save. Start with `status` and \
`get_scene`, and look at your work with `render_view` and `render_camera`.";

type Reply = Result<CallToolResult, ErrorData>;

/// The MCP server: the tools over one studio.
#[derive(Clone)]
pub struct StudioServer {
    api: Arc<dyn StudioApi>,
    monitor: Arc<Monitor>,
    tool_router: ToolRouter<Self>,
}

/// An answer as text: JSON, or "ok" for none; a failure as a tool error the model can read.
fn reply<T: Serialize>(result: s2t_api::Result<T>) -> CallToolResult {
    match result {
        Ok(value) => {
            let json = serde_json::to_value(&value).unwrap_or(serde_json::Value::Null);
            let text = if json.is_null() { "ok".to_string() } else { json.to_string() };
            CallToolResult::success(vec![ContentBlock::text(text)])
        }
        Err(e) => CallToolResult::error(vec![ContentBlock::text(e.0)]),
    }
}

/// A rendered picture, with its size as text.
fn image_reply(result: s2t_api::Result<Image>) -> CallToolResult {
    match result {
        Ok(img) => CallToolResult::success(vec![
            ContentBlock::image(base64::engine::general_purpose::STANDARD.encode(&img.png), "image/png"),
            ContentBlock::text(format!("{}x{}", img.width, img.height)),
        ]),
        Err(e) => CallToolResult::error(vec![ContentBlock::text(e.0)]),
    }
}

impl StudioServer {
    pub fn new(api: Arc<dyn StudioApi>, monitor: Arc<Monitor>) -> StudioServer {
        StudioServer { api, monitor, tool_router: Self::tool_router() }
    }

    /// Runs a blocking API call off the async thread.
    async fn run<T: Send + 'static>(
        &self,
        f: impl FnOnce(&dyn StudioApi) -> s2t_api::Result<T> + Send + 'static,
    ) -> Result<s2t_api::Result<T>, ErrorData> {
        let api = self.api.clone();
        tokio::task::spawn_blocking(move || f(api.as_ref()))
            .await
            .map_err(|e| ErrorData::internal_error(e.to_string(), None))
    }

    /// Runs a blocking API call and replies with its answer as JSON.
    async fn call<T: Serialize + Send + 'static>(
        &self,
        f: impl FnOnce(&dyn StudioApi) -> s2t_api::Result<T> + Send + 'static,
    ) -> Reply {
        Ok(reply(self.run(f).await?))
    }

    /// Runs a blocking render and replies with the picture.
    async fn picture(&self, f: impl FnOnce(&dyn StudioApi) -> s2t_api::Result<Image> + Send + 'static) -> Reply {
        Ok(image_reply(self.run(f).await?))
    }
}

fn view(v: Option<View>) -> s2t_api::Result<Option<s2t_api::ViewSpec>> {
    v.map(View::spec).transpose().map_err(s2t_api::Error)
}

// ---- arguments

#[derive(Deserialize, JsonSchema)]
pub struct Count {
    /// How many of the latest lines (default 50).
    count: Option<usize>,
}

#[derive(Deserialize, JsonSchema)]
pub struct Name {
    /// A name from `list_commands`, e.g. "SimPlay", "ViewTop", "ToggleTiles".
    name: String,
}

#[derive(Deserialize, JsonSchema)]
pub struct PathArg {
    /// An absolute path.
    path: PathBuf,
}

#[derive(Deserialize, JsonSchema)]
pub struct SaveArgs {
    /// Where to save (absolute, ending `.s2t.json`); the scene's own file when none.
    path: Option<PathBuf>,
}

#[derive(Deserialize, JsonSchema)]
pub struct ImportSplat {
    /// A `.ply` (3DGS) or `.spz` file, absolute.
    path: PathBuf,
    /// How long to wait for it to load, in seconds (default 120; big PLYs take a while).
    wait_s: Option<f32>,
}

#[derive(Deserialize, JsonSchema)]
pub struct AddEntity {
    /// Its name. For cameras this is the LeRobot image key, so match the real camera's.
    name: String,
    /// What it is, as the scene file spells it (see `get_scene`). Examples:
    /// a collider `{"type":"collider","shape":{"type":"box","half_extents":[0.02,0.02,0.02]},"motion":{"type":"dynamic","mass_kg":0.05},"friction":1.0,"rgba":[0.9,0.2,0.2,1]}`
    /// (shapes: box half_extents, sphere radius, capsule/cylinder radius+half_length along local Z, plane half_size [x,y] with 0 for infinite; motion static or dynamic);
    /// a camera `{"type":"camera","fov_y_deg":41,"width":640,"height":480,"mount":{"type":"world"}}` or with `"mount":{"type":"link","body":"gripper"}` (its pose is then relative to that link);
    /// an eraser `{"type":"eraser","target":"<splat id>","shape":{"type":"sphere","radius":0.1},"mode":"erase"}` (mode erase or keep).
    /// An eraser's pose and shape are given in world space and metres here; the studio stores them in the splat's frame.
    kind: serde_json::Value,
    /// Where it goes.
    #[serde(default)]
    pose: Pose,
}

#[derive(Deserialize, JsonSchema)]
pub struct UpdateEntity {
    /// The entity's id or name.
    entity: String,
    /// A new name.
    name: Option<String>,
    /// A new placement; parts left out stay. Erasers take a world pose.
    pose: Option<Pose>,
    visible: Option<bool>,
    /// A replacement kind, spelled as in `add_entity` (to resize a collider, change a camera's FOV...).
    kind: Option<serde_json::Value>,
}

#[derive(Deserialize, JsonSchema)]
pub struct Entities {
    /// Ids or names.
    entities: Vec<String>,
}

#[derive(Deserialize, JsonSchema)]
pub struct Select {
    /// An id or name; none clears the selection.
    entity: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
pub struct LevelDesk {
    /// The splat's id or name; the first splat when none.
    splat: Option<String>,
    /// At least three world points on the desk top, spread out (from `pick` or `splat_points`).
    points: Vec<[f32; 3]>,
    /// Also add a static box collider for the desk under the points (default true).
    add_desk_collider: Option<bool>,
}

#[derive(Deserialize, JsonSchema)]
pub struct AddRuler {
    /// The splat's id or name; the first splat when none.
    splat: Option<String>,
    /// One end, a world point on the splat.
    a: [f32; 3],
    /// The other end.
    b: [f32; 3],
    /// The real distance between them in metres, if known.
    real_length_m: Option<f32>,
    /// Rescale the splat so all its rulers agree (default true).
    apply_scale: Option<bool>,
}

#[derive(Deserialize, JsonSchema)]
pub struct PlaceRobot {
    /// Where the real robot base is, in today's world frame; give `yaw_deg` for its heading (the arm reaches
    /// along its +X). The whole scene is then moved so this becomes the origin.
    pose: Pose,
}

#[derive(Deserialize, JsonSchema)]
pub struct SetView {
    view: View,
}

#[derive(Deserialize, JsonSchema)]
pub struct RenderView {
    /// Where to look from; the viewport camera when none.
    view: Option<View>,
    /// Pixels (default 960 by 640).
    width: Option<u32>,
    height: Option<u32>,
    /// Draw collider, eraser, camera and ruler outlines on top (default true).
    overlays: Option<bool>,
}

#[derive(Deserialize, JsonSchema)]
pub struct RenderCamera {
    /// A camera's id or name.
    camera: String,
    /// A factor on its own resolution (default 1).
    scale: Option<f32>,
}

#[derive(Deserialize, JsonSchema)]
pub struct Pick {
    /// The view the pixel is in; the viewport camera when none. Use the same as the `render_view` you looked at.
    view: Option<View>,
    /// That render's size (default 960 by 640).
    width: Option<u32>,
    height: Option<u32>,
    /// The pixel, from the top left.
    x: f32,
    y: f32,
}

#[derive(Deserialize, JsonSchema)]
pub struct SplatPoints {
    /// The splat's id or name; the first splat when none.
    splat: Option<String>,
    /// The box to look in, world space.
    min: [f32; 3],
    max: [f32; 3],
    /// Skip fainter Gaussians (default 0.5).
    min_opacity: Option<f32>,
    /// At most this many points back (default 2000).
    limit: Option<usize>,
}

#[derive(Deserialize, JsonSchema)]
pub struct Simulation {
    /// "state", "play", "pause", "reset" or "stop".
    action: String,
}

#[derive(Deserialize, JsonSchema)]
pub struct Generate {
    /// A task spec TOML (absolute), like the repo's `tasks/pick_cube.toml`.
    task: PathBuf,
    /// How many episodes (the Jobs panel's setting when none).
    episodes: Option<u32>,
}

#[derive(Deserialize, JsonSchema)]
pub struct Train {
    /// A dataset folder made by `generate`.
    dataset: PathBuf,
    /// Training steps (the Jobs panel's setting when none).
    steps: Option<u32>,
    /// "smolvla" (default), "act" or "vda" (needs a dataset generated with vda chosen).
    policy: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
pub struct SetRig {
    /// The rig: `{"robot": {"kind": "so101_follower", "id": "mk1", "port": "/dev/serial/by-id/..."},
    /// "teleop": {"kind": "encoder_leader", "port": "..."}, "cameras": [{"name": "wrist", "device":
    /// "/dev/v4l/by-id/...", "width": 640, "height": 480}], "fps": 30, "adapters": ["/path/to/plugin"]}`.
    /// Other device config fields go in each device's `extra`.
    #[schemars(with = "serde_json::Value")]
    rig: serde_json::Value,
}

#[derive(Deserialize, JsonSchema)]
pub struct RecordConnect {
    /// The dataset's folder name; recording into one that exists adds to it.
    dataset: String,
    /// The folder datasets are created in (absolute); the one set before when omitted.
    folder: Option<PathBuf>,
}

#[derive(Deserialize, JsonSchema)]
pub struct Record {
    /// "start" an episode, "save" or "discard" it, "answer" the prompt a device is waiting on (after the user
    /// has done what it asks), or "disconnect".
    #[schemars(with = "String")]
    action: s2t_api::RecordAction,
    /// The instruction for the episode ("start"); the last one is used when omitted.
    task: Option<String>,
    /// Seconds after which the episode ends and saves by itself; 0 for no limit.
    max_s: Option<f32>,
}

#[derive(Deserialize, JsonSchema)]
pub struct Evaluate {
    /// A trained run folder (or a checkpoint's `pretrained_model`).
    policy: PathBuf,
    /// The task spec it was trained on.
    task: PathBuf,
    episodes: Option<u32>,
}

// ---- tools

#[tool_router]
impl StudioServer {
    /// What the studio shows: the scene file, unsaved changes, undo and redo, the selection, each splat's loading
    /// state, the simulation, whether a job is running, and the viewport camera.
    #[tool]
    async fn status(&self) -> Reply {
        self.call(|api| api.status()).await
    }

    /// The scene document: every entity with its id, name, transform and kind, as the scene file stores it.
    /// Erasers and rulers are stored in their splat's local frame.
    #[tool]
    async fn get_scene(&self) -> Reply {
        self.call(|api| api.scene()).await
    }

    /// The studio's console: what it reported lately, oldest first.
    #[tool]
    async fn get_log(&self, Parameters(p): Parameters<Count>) -> Reply {
        self.call(move |api| api.log(p.count.unwrap_or(50))).await
    }

    /// The studio's named actions, whether each is enabled now, and which need a file dialog (use the tool that
    /// takes a path for those).
    #[tool]
    async fn list_commands(&self) -> Reply {
        self.call(|api| api.commands()).await
    }

    /// Runs one of the studio's named actions as its menu item or shortcut would.
    #[tool]
    async fn run_command(&self, Parameters(p): Parameters<Name>) -> Reply {
        self.call(move |api| api.run_command(&p.name)).await
    }

    /// Starts a new scene with a desk, the robot and two cameras. Unsaved changes are lost, so save first.
    #[tool]
    async fn new_scene(&self) -> Reply {
        self.call(|api| api.new_scene()).await
    }

    /// Opens a `.s2t.json` scene. Unsaved changes are lost, so save first.
    #[tool]
    async fn open_scene(&self, Parameters(p): Parameters<PathArg>) -> Reply {
        self.call(move |api| api.open_scene(p.path)).await
    }

    /// Saves the scene; returns where.
    #[tool]
    async fn save_scene(&self, Parameters(p): Parameters<SaveArgs>) -> Reply {
        self.call(move |api| api.save_scene(p.path)).await
    }

    /// Adds a Gaussian splat and waits for it to load; returns its id.
    #[tool]
    async fn import_splat(&self, Parameters(p): Parameters<ImportSplat>) -> Reply {
        self.call(move |api| api.import_splat(p.path, p.wait_s.unwrap_or(120.0))).await
    }

    /// Adds an entity (collider, camera, eraser, ...) and returns its id.
    #[tool]
    async fn add_entity(&self, Parameters(p): Parameters<AddEntity>) -> Reply {
        self.call(move |api| {
            let kind = entity_kind(p.kind)?;
            let transform = p.pose.apply_to(Transform::IDENTITY)?;
            api.add_entity(&p.name, transform, kind)
        })
        .await
    }

    /// Changes an entity's name, placement, visibility or kind.
    #[tool]
    async fn update_entity(&self, Parameters(p): Parameters<UpdateEntity>) -> Reply {
        self.call(move |api| {
            let kind = p.kind.map(entity_kind).transpose()?;
            let pose = p.pose.map(|pose| pose.change()).transpose()?;
            api.update_entity(&p.entity, EntityChange { name: p.name, pose, visible: p.visible, kind })
        })
        .await
    }

    /// Deletes entities.
    #[tool]
    async fn delete_entities(&self, Parameters(p): Parameters<Entities>) -> Reply {
        self.call(move |api| api.delete_entities(&p.entities)).await
    }

    /// Selects an entity in the studio, or clears the selection.
    #[tool]
    async fn select(&self, Parameters(p): Parameters<Select>) -> Reply {
        self.call(move |api| api.select(p.entity.as_deref())).await
    }

    /// Undoes the last edit; returns what it was.
    #[tool]
    async fn undo(&self) -> Reply {
        self.call(|api| api.undo()).await
    }

    /// Redoes the last undone edit; returns what it was.
    #[tool]
    async fn redo(&self) -> Reply {
        self.call(|api| api.redo()).await
    }

    /// Levels a splat so the desk through the given points becomes z = 0, optionally adding a desk collider.
    /// Returns how flat the points were.
    #[tool]
    async fn level_desk(&self, Parameters(p): Parameters<LevelDesk>) -> Reply {
        self.call(move |api| {
            let points = p.points.into_iter().map(point).collect();
            api.level_desk(p.splat.as_deref(), points, p.add_desk_collider.unwrap_or(true))
        })
        .await
    }

    /// Adds a ruler between two points on a splat with the real distance between them, and rescales the splat so
    /// all its rulers agree. Returns the scale and each ruler's error.
    #[tool]
    async fn add_ruler(&self, Parameters(p): Parameters<AddRuler>) -> Reply {
        self.call(move |api| {
            api.add_ruler(p.splat.as_deref(), point(p.a), point(p.b), p.real_length_m, p.apply_scale.unwrap_or(true))
        })
        .await
    }

    /// Puts the robot base where the real one is and makes that the world origin, moving everything else with it.
    #[tool]
    async fn place_robot(&self, Parameters(p): Parameters<PlaceRobot>) -> Reply {
        self.call(move |api| api.place_robot(p.pose.apply_to(Transform::IDENTITY)?)).await
    }

    /// Moves the studio's viewport camera, so the user sees what you're looking at.
    #[tool]
    async fn set_view(&self, Parameters(p): Parameters<SetView>) -> Reply {
        self.call(move |api| api.set_view(p.view.spec()?)).await
    }

    /// Renders the splat with the robot from a view (or the viewport's), with outlines of colliders, erasers,
    /// cameras and rulers. This is what the studio draws, not what datasets see (use `render_policy_view`).
    #[tool]
    async fn render_view(&self, Parameters(p): Parameters<RenderView>) -> Reply {
        self.picture(move |api| {
            let (w, h) = (p.width.unwrap_or(960), p.height.unwrap_or(640));
            api.render_view(view(p.view)?, w, h, p.overlays.unwrap_or(true))
        })
        .await
    }

    /// Renders what a scene camera sees, as its preview tile does (the splat with the robot over it).
    #[tool]
    async fn render_camera(&self, Parameters(p): Parameters<RenderCamera>) -> Reply {
        self.picture(move |api| api.render_camera(&p.camera, p.scale.unwrap_or(1.0))).await
    }

    /// A screenshot of the whole studio window.
    #[tool]
    async fn screenshot(&self) -> Reply {
        self.picture(|api| api.screenshot()).await
    }

    /// The world point under a pixel of a render: the nearest of the splat surface and the collider surfaces.
    #[tool]
    async fn pick(&self, Parameters(p): Parameters<Pick>) -> Reply {
        self.call(move |api| {
            let (w, h) = (p.width.unwrap_or(960), p.height.unwrap_or(640));
            Ok(api.pick(view(p.view)?, w, h, p.x, p.y)?.map(|v| v.to_array()))
        })
        .await
    }

    /// Gaussian centres of a splat inside a world box ([x, y, z, opacity], thinned evenly), for measuring edges,
    /// heights and planes. Erased Gaussians are left out.
    #[tool]
    async fn splat_points(&self, Parameters(p): Parameters<SplatPoints>) -> Reply {
        self.call(move |api| {
            api.splat_points(
                p.splat.as_deref(),
                point(p.min),
                point(p.max),
                p.min_opacity.unwrap_or(0.5),
                p.limit.unwrap_or(2000),
            )
        })
        .await
    }

    /// Plays, pauses, resets or stops the physics simulation, or just reports its state and joint positions.
    #[tool]
    async fn simulation(&self, Parameters(p): Parameters<Simulation>) -> Reply {
        let action = match p.action.as_str() {
            "state" => SimAction::State,
            "play" => SimAction::Play,
            "pause" => SimAction::Pause,
            "reset" => SimAction::Reset,
            "stop" => SimAction::Stop,
            other => {
                let msg = format!("unknown action {other:?}: use state, play, pause, reset or stop");
                return Ok(CallToolResult::error(vec![ContentBlock::text(msg)]));
            }
        };
        self.call(move |api| api.simulation(action)).await
    }

    /// Renders every camera with the worker exactly as datasets see it (MuJoCo over the splat) and returns the
    /// images. Slow the first time (the worker starts and loads the splat).
    #[tool]
    async fn render_policy_view(&self) -> Reply {
        let images = self.run(|api| api.render_policy_view()).await?;
        Ok(match images {
            Ok(images) => {
                let mut blocks = Vec::new();
                for (name, path) in images {
                    match std::fs::read(&path) {
                        Ok(png) => {
                            blocks.push(ContentBlock::text(name));
                            blocks.push(ContentBlock::image(
                                base64::engine::general_purpose::STANDARD.encode(&png),
                                "image/png",
                            ));
                        }
                        Err(e) => {
                            blocks.push(ContentBlock::text(format!("{name}: can't read {}: {e}", path.display())))
                        }
                    }
                }
                CallToolResult::success(blocks)
            }
            Err(e) => CallToolResult::error(vec![ContentBlock::text(e.0)]),
        })
    }

    /// Starts generating demonstrations of a task in the background; returns the dataset folder. Follow it with
    /// `jobs`.
    #[tool]
    async fn generate(&self, Parameters(p): Parameters<Generate>) -> Reply {
        self.call(move |api| api.generate(p.task, p.episodes)).await
    }

    /// Starts training a policy on a dataset in the background; returns the run folder. Follow it with `jobs`.
    #[tool]
    async fn train(&self, Parameters(p): Parameters<Train>) -> Reply {
        self.call(move |api| api.train(p.dataset, p.steps, p.policy)).await
    }

    /// Starts evaluating a trained policy in sim in the background; returns where its videos go.
    #[tool]
    async fn evaluate(&self, Parameters(p): Parameters<Evaluate>) -> Reply {
        self.call(move |api| api.evaluate(p.policy, p.task, p.episodes)).await
    }

    /// Worker runs started this session: progress, state, loss, success rate.
    #[tool]
    async fn jobs(&self) -> Reply {
        self.call(|api| api.jobs()).await
    }

    /// Cancels the running job; returns whether there was one.
    #[tool]
    async fn cancel_job(&self) -> Reply {
        self.call(|api| api.cancel_job()).await
    }

    /// Sets the real-robot rig recording uses (robot, teleoperator, cameras, fps, adapter packages). It is
    /// kept for next time and is separate from the scene; `record_status` shows it.
    #[tool]
    async fn set_rig(&self, Parameters(p): Parameters<SetRig>) -> Reply {
        let rig = match serde_json::from_value::<s2t_jobs::rig::Rig>(p.rig) {
            Ok(rig) => rig,
            Err(e) => return Err(ErrorData::invalid_params(format!("not a rig: {e}"), None)),
        };
        self.call(move |api| api.set_rig(rig)).await
    }

    /// What LeRobot can drive with the rig's adapters (robot, teleoperator and camera types, with their
    /// config fields) and which serial ports and cameras are plugged in. Takes a few seconds.
    #[tool]
    async fn devices(&self) -> Reply {
        self.call(|api| api.devices()).await
    }

    /// Connects the rig and starts teleoperating: the robot follows the teleoperator, nothing is recorded yet.
    /// Devices may then ask the user something (calibration); `record_status` shows it as `prompt`.
    #[tool]
    async fn record_connect(&self, Parameters(p): Parameters<RecordConnect>) -> Reply {
        self.call(move |api| api.record_connect(p.dataset, p.folder)).await
    }

    /// Starts, saves or discards an episode, answers a device's prompt, or disconnects. The user is the one
    /// moving the teleoperator: start an episode only when they're ready.
    #[tool]
    async fn record(&self, Parameters(p): Parameters<Record>) -> Reply {
        self.call(move |api| api.record(p.action, p.task, p.max_s)).await
    }

    /// The recording session and setup: state, episodes, the frame being recorded, a waiting prompt, joint
    /// readings, the dataset folder and the rig.
    #[tool]
    async fn record_status(&self) -> Reply {
        self.call(|api| api.record_status()).await
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for StudioServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new("sim2tudio", env!("CARGO_PKG_VERSION")))
            .with_instructions(INSTRUCTIONS)
    }

    /// Every call goes through the router as usual; the status bar shows it while it runs.
    async fn call_tool(
        &self,
        request: rmcp::model::CallToolRequestParams,
        context: rmcp::service::RequestContext<rmcp::RoleServer>,
    ) -> Result<rmcp::model::CallToolResponse, ErrorData> {
        let who = context
            .peer
            .peer_info()
            .map(|i| i.client_info.title.clone().unwrap_or_else(|| i.client_info.name.clone()))
            .unwrap_or_else(|| "An agent".into());
        let _running = self.monitor.begin(who, request.name.to_string());
        let call = rmcp::handler::server::tool::ToolCallContext::new(self, request, context);
        self.tool_router.call(call).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replies_are_json_or_ok_and_errors_are_tool_errors() {
        let ok = reply::<()>(Ok(()));
        assert_eq!(ok.is_error, Some(false));
        let err = reply::<()>(Err("nope".into()));
        assert_eq!(err.is_error, Some(true));
    }
}
