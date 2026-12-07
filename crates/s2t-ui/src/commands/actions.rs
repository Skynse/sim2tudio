//! What each command does. The one place that turns a [`Command`] into an edit or a side effect.

use super::Command;
use crate::app::{App, Severity, Tool};
use glam::Vec3;
use s2t_render::View;
use s2t_scene::{
    Camera, Collider, Entity, EntityId, EntityKind, EraseMode, Eraser, Mount, Ruler, Scene, Shape, Splat, Transform,
    base_from_edges, level_splat, look_at, solve_scale, suggest_desk_collider,
};
use std::path::PathBuf;

/// Whether `command` can run right now; menus and the toolbar grey it out otherwise.
pub fn enabled(app: &App, command: Command) -> bool {
    match command {
        Command::Undo => app.editor.history().undo_label().is_some(),
        Command::Redo => app.editor.history().redo_label().is_some(),
        Command::Delete | Command::Duplicate | Command::FrameSelected => app.selection.is_some(),
        Command::AddEraserBox
        | Command::AddEraserSphere
        | Command::AddEraserCylinder
        | Command::AddEraserPlane
        | Command::AddKeepBox => tool_target(app).is_some(),
        Command::ToolRuler | Command::ToolLevel => tool_target(app).is_some(),
        Command::SimReset | Command::SimStop => app.physics.running.is_some(),
        Command::RenderPolicyView => !app.policy.busy(),
        Command::GenerateDemos | Command::TrainPolicy | Command::EvaluatePolicy => !app.jobs.busy(),
        Command::CancelJob => app.jobs.busy(),
        Command::RecordNext => matches!(app.recorder.state.as_str(), "teleop" | "recording"),
        Command::RecordDiscard => app.recorder.recording(),
        Command::TeleopGripper | Command::TeleopSave | Command::TeleopDiscard => app.teleop.driving(),
        _ => true,
    }
}

/// Runs a command. `source` says what triggered it ("menu", "toolbar", "key", ...), for `S2T_TRACE=1`.
pub fn run(app: &mut App, ctx: &egui::Context, command: Command, source: &str) {
    if std::env::var_os("S2T_TRACE").is_some() {
        eprintln!("sim2tudio: command {command:?} from {source}");
    }
    match command {
        Command::NewScene => {
            app.editor.replace(Scene::default());
            app.path = None;
            app.selection = None;
            app.tool_points.clear();
        }
        Command::Open => {
            if let Some(path) = rfd::FileDialog::new().add_filter("sim2tudio scene", &["json"]).pick_file() {
                let _ = open_path(app, path);
            }
        }
        Command::Save => match app.path.clone() {
            Some(path) => {
                let _ = save_to(app, path);
            }
            None => run(app, ctx, Command::SaveAs, "save"),
        },
        Command::SaveAs => {
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("sim2tudio scene", &["json"])
                .set_file_name("scene.s2t.json")
                .save_file()
            {
                let _ = save_to(app, path);
            }
        }
        Command::Undo => {
            undo(app);
        }
        Command::Redo => {
            redo(app);
        }
        Command::Delete => {
            if let Some(id) = app.selection.take() {
                app.editor.edit("Delete", |s| s.remove(id));
            }
        }
        Command::Duplicate => {
            if let Some(entity) = app.selection.and_then(|id| app.editor.scene().get(id)).cloned() {
                let mut copy = Entity::new(entity.name.clone(), entity.transform, entity.kind.clone());
                copy.transform.translation += Vec3::new(0.03, 0.03, 0.0);
                app.selection = Some(app.editor.edit("Duplicate", |s| s.add(copy)));
            }
        }
        Command::ImportSplat => {
            if let Some(path) = rfd::FileDialog::new().add_filter("Gaussian splat", &["ply", "spz"]).pick_file() {
                import_splat(app, path);
            }
        }
        Command::AddBox => add_collider(app, Shape::DEFAULTS[0]),
        Command::AddSphere => add_collider(app, Shape::DEFAULTS[1]),
        Command::AddCapsule => add_collider(app, Shape::DEFAULTS[2]),
        Command::AddCylinder => add_collider(app, Shape::DEFAULTS[3]),
        Command::AddPlane => add_collider(app, Shape::DEFAULTS[4]),
        Command::AddEraserBox => add_eraser(app, Shape::Box { half_extents: Vec3::splat(0.08) }, EraseMode::Erase),
        Command::AddEraserSphere => add_eraser(app, Shape::Sphere { radius: 0.08 }, EraseMode::Erase),
        Command::AddEraserCylinder => {
            add_eraser(app, Shape::Cylinder { radius: 0.06, half_length: 0.1 }, EraseMode::Erase)
        }
        Command::AddEraserPlane => add_eraser(app, Shape::Plane { half_size: glam::Vec2::ZERO }, EraseMode::Erase),
        Command::AddKeepBox => add_eraser(app, Shape::Box { half_extents: Vec3::new(0.6, 0.4, 0.4) }, EraseMode::Keep),
        Command::AddCamera => {
            let eye = app.camera.eye();
            let camera = Camera { fov_y_deg: 60.0, width: 640, height: 480, mount: Mount::World };
            let name = app.editor.scene().unique_name("camera");
            let entity = Entity::new(
                name,
                Transform { translation: eye, rotation: look_at(eye, app.camera.target), scale: Vec3::ONE },
                EntityKind::Camera(camera),
            );
            app.selection = Some(app.editor.edit("Add camera", |s| s.add(entity)));
        }
        Command::ToolSelect => set_tool(app, Tool::Select),
        Command::ToolMove => set_tool(app, Tool::Move),
        Command::ToolRotate => set_tool(app, Tool::Rotate),
        Command::ToolScale => set_tool(app, Tool::Scale),
        Command::ToolRuler => set_tool(app, Tool::Ruler),
        Command::ToolLevel => set_tool(app, Tool::Level),
        Command::ToolPlaceRobot => set_tool(app, Tool::PlaceRobot),
        Command::FrameSelected => {
            if let Some(e) = app.selection.and_then(|id| app.editor.scene().get(id)) {
                let (center, radius) = match &e.kind {
                    EntityKind::Collider(c) => (e.transform.translation, c.shape.half_bounds().length()),
                    EntityKind::Splat(s) => {
                        app.splats.world_bounds(&s.path, &e.transform).unwrap_or((e.transform.translation, 1.0))
                    }
                    _ => (e.transform.translation, 0.15),
                };
                app.camera.frame(center, radius);
            }
        }
        Command::FrameAll => frame_all(app),
        Command::ViewFront => app.camera.set_view(View::Front),
        Command::ViewBack => app.camera.set_view(View::Back),
        Command::ViewRight => app.camera.set_view(View::Right),
        Command::ViewLeft => app.camera.set_view(View::Left),
        Command::ViewTop => app.camera.set_view(View::Top),
        Command::ViewBottom => app.camera.set_view(View::Bottom),
        Command::ViewFlip => app.camera.flip(),
        Command::ToggleTheme => {
            app.theme = app.theme.toggled();
            crate::ui::theme::apply(ctx, app.theme);
        }
        Command::SimPlay => {
            if app.physics.playing {
                app.physics.playing = false;
            } else if let Err(e) = app.physics.play(app.editor.scene()) {
                app.log(Severity::Error, format!("Can't simulate the scene: {e}"));
            }
        }
        Command::SimReset => {
            if let Err(e) = app.physics.reset(app.editor.scene()) {
                app.log(Severity::Error, format!("Can't simulate the scene: {e}"));
            }
        }
        Command::SimStop => app.physics.stop(),
        Command::ToggleCameraTiles => app.tiles.shown = !app.tiles.shown,
        Command::ToggleLiveEpisodes => app.live.shown = !app.live.shown,
        Command::RenderPolicyView => {
            let qpos = app.physics.running.as_ref().map(|s| s.qpos());
            match app.policy.start(app.editor.scene(), qpos) {
                Ok(()) => {
                    app.log(Severity::Info, "Rendering policy views with the worker…");
                    app.focus_tab(crate::panels::Tab::Policy);
                }
                Err(e) => app.log(Severity::Error, format!("Can't render policy views: {e}")),
            }
        }
        Command::GenerateDemos => {
            if let Some(task) = rfd::FileDialog::new().add_filter("task spec", &["toml"]).pick_file() {
                let _ = generate(app, &task);
            }
        }
        Command::TrainPolicy => {
            if let Some(dataset) = rfd::FileDialog::new().set_title("Dataset to train on").pick_folder() {
                let _ = train(app, &dataset);
            }
        }
        Command::EvaluatePolicy => {
            let Some(policy) = rfd::FileDialog::new().set_title("Trained policy (a run folder)").pick_folder() else {
                return;
            };
            let Some(task) =
                rfd::FileDialog::new().set_title("Task to evaluate on").add_filter("task spec", &["toml"]).pick_file()
            else {
                return;
            };
            let _ = evaluate(app, &policy, &task);
        }
        Command::CancelJob => app.jobs.cancel(),
        Command::ShowResultsFrom => {
            let picker = rfd::FileDialog::new().set_title("Folder with datasets/, runs/ or evals/ in it");
            if let Some(folder) = picker.pick_folder() {
                app.jobs.add_results_folder(folder, app.path.as_deref());
                app.focus_tab(crate::panels::Tab::Jobs);
            }
        }
        Command::RefreshResults => app.jobs.refresh_results(app.path.as_deref()),
        Command::RecordConnect => {
            let _ = record_connect(app);
        }
        Command::RecordNext => {
            if let Err(e) = app.recorder.next() {
                app.log(Severity::Warn, e);
            }
        }
        Command::RecordDiscard => {
            if let Err(e) = app.recorder.send(&s2t_jobs::record::RecordCommand::Discard) {
                app.log(Severity::Warn, e);
            }
        }
        Command::TeleopStart => {
            if app.teleop.active() {
                app.teleop.stop();
                app.log(Severity::Info, "Stopping; saved episodes finish rendering first");
            } else if let Some(task) = rfd::FileDialog::new().add_filter("task spec", &["toml"]).pick_file() {
                let _ = teleop_start(app, &task);
            }
        }
        Command::TeleopGripper => {
            if let Err(e) = app.teleop.toggle_gripper() {
                app.log(Severity::Warn, e);
            }
        }
        Command::TeleopSave => {
            if let Err(e) = app.teleop.save() {
                app.log(Severity::Warn, e);
            }
        }
        Command::TeleopDiscard => {
            if let Err(e) = app.teleop.discard() {
                app.log(Severity::Warn, e);
            }
        }
    }
}

/// Starts teleoperating `task` (a task spec file) on the scene as it is now. Returns the dataset folder.
pub fn teleop_start(app: &mut App, task: &std::path::Path) -> Result<PathBuf, String> {
    let started = crate::jobs::bundle_for(app.editor.scene(), app.path.as_deref(), task, "teleop")
        .and_then(|(bundle, dataset)| app.teleop.start(&bundle, task, dataset.clone()).map(|()| dataset));
    match started {
        Ok(dataset) => {
            app.log(Severity::Info, format!("Teleoperating; saved episodes go to {}", dataset.display()));
            Ok(dataset)
        }
        Err(e) => {
            app.log(Severity::Error, format!("Can't start teleoperating: {e}"));
            Err(e)
        }
    }
}

/// Connects the rig and starts teleoperating (or disconnects a running session). Returns where episodes go.
pub fn record_connect(app: &mut App) -> Result<Option<PathBuf>, String> {
    if app.recorder.connected() {
        app.recorder.disconnect();
        app.log(Severity::Info, "Disconnecting; the dataset is being finalised");
        return Ok(None);
    }
    match app.recorder.connect() {
        Ok(output) => {
            app.log(Severity::Info, format!("Connecting the rig; episodes go to {}", output.display()));
            app.focus_tab(crate::panels::Tab::Record);
            Ok(Some(output))
        }
        Err(e) => {
            app.log(Severity::Error, format!("Can't start recording: {e}"));
            Err(e)
        }
    }
}

/// Frames every visible entity: splats by their dense core, everything else by its position.
fn frame_all(app: &mut App) {
    let scene = app.editor.scene();
    let spheres: Vec<(Vec3, f32)> = scene
        .entities
        .iter()
        .filter(|e| e.visible && !matches!(e.kind, EntityKind::Ruler(_)))
        .map(|e| match &e.kind {
            EntityKind::Splat(s) => {
                app.splats.world_bounds(&s.path, &e.transform).unwrap_or((e.transform.translation, 0.5))
            }
            EntityKind::Collider(c) => (e.transform.translation, c.shape.half_bounds().length()),
            _ => (e.transform.translation, 0.1),
        })
        .collect();
    if spheres.is_empty() {
        return;
    }
    let center = spheres.iter().map(|s| s.0).sum::<Vec3>() / spheres.len() as f32;
    let radius = spheres.iter().map(|(c, r)| c.distance(center) + r).fold(0.05, f32::max);
    app.camera.frame(center, radius);
}

fn set_tool(app: &mut App, tool: Tool) {
    if app.tool != tool {
        app.tool_points.clear();
    }
    app.tool = tool;
}

fn drop_stale_selection(app: &mut App) {
    if app.selection.is_some_and(|id| app.editor.scene().get(id).is_none()) {
        app.selection = None;
    }
}

/// Loads a scene file, replacing the current scene.
pub fn open_path(app: &mut App, path: PathBuf) -> Result<(), String> {
    match Scene::load(&path) {
        Ok(scene) => {
            app.editor.replace(scene);
            app.selection = None;
            app.tool_points.clear();
            app.log(Severity::Info, format!("Opened {}", path.display()));
            app.path = Some(path);
            Ok(())
        }
        Err(e) => {
            let msg = format!("Couldn't open {}: {e}", path.display());
            app.log(Severity::Error, msg.clone());
            Err(msg)
        }
    }
}

/// Saves the scene to `path`, which becomes its file.
pub fn save_to(app: &mut App, path: PathBuf) -> Result<(), String> {
    match app.editor.scene().save(&path) {
        Ok(()) => {
            app.editor.mark_saved();
            app.log(Severity::Info, format!("Saved {}", path.display()));
            app.path = Some(path);
            Ok(())
        }
        Err(e) => {
            let msg = format!("Couldn't save {}: {e}", path.display());
            app.log(Severity::Error, msg.clone());
            Err(msg)
        }
    }
}

/// Undoes the last edit. Returns its label.
pub fn undo(app: &mut App) -> Option<String> {
    let label = app.editor.undo();
    if let Some(label) = &label {
        app.log(Severity::Info, format!("Undid {label}"));
    }
    drop_stale_selection(app);
    label
}

/// Redoes the last undone edit. Returns its label.
pub fn redo(app: &mut App) -> Option<String> {
    let label = app.editor.redo();
    if let Some(label) = &label {
        app.log(Severity::Info, format!("Redid {label}"));
    }
    drop_stale_selection(app);
    label
}

/// Starts generating demonstrations of a task spec on the scene as it is now. Returns the dataset folder.
pub fn generate(app: &mut App, task: &std::path::Path) -> Result<PathBuf, String> {
    match app.jobs.generate(app.editor.scene(), app.path.as_deref(), task) {
        Ok(dataset) => {
            let n = app.jobs.episodes;
            app.log(Severity::Info, format!("Generating {n} episodes into {}…", dataset.display()));
            app.focus_tab(crate::panels::Tab::Jobs);
            Ok(dataset)
        }
        Err(e) => {
            app.log(Severity::Error, format!("Can't generate demonstrations: {e}"));
            Err(e)
        }
    }
}

/// Starts training a policy on a dataset folder. Returns the run folder.
pub fn train(app: &mut App, dataset: &std::path::Path) -> Result<PathBuf, String> {
    match app.jobs.train(app.path.as_deref(), dataset) {
        Ok(run) => {
            let (steps, policy) = (app.jobs.steps, app.jobs.policy.clone());
            app.log(Severity::Info, format!("Training {policy} for {steps} steps into {}…", run.display()));
            app.focus_tab(crate::panels::Tab::Jobs);
            Ok(run)
        }
        Err(e) => {
            app.log(Severity::Error, format!("Can't train: {e}"));
            Err(e)
        }
    }
}

/// Starts evaluating a trained policy on a task in the scene as it is now. Returns the videos folder.
pub fn evaluate(app: &mut App, policy: &std::path::Path, task: &std::path::Path) -> Result<PathBuf, String> {
    match app.jobs.evaluate(app.editor.scene(), app.path.as_deref(), policy, task) {
        Ok(videos) => {
            let n = app.jobs.eval_episodes;
            app.log(Severity::Info, format!("Evaluating over {n} episodes; videos go to {}…", videos.display()));
            app.focus_tab(crate::panels::Tab::Jobs);
            Ok(videos)
        }
        Err(e) => {
            app.log(Severity::Error, format!("Can't evaluate: {e}"));
            Err(e)
        }
    }
}

/// Adds a splat entity for `path`.
pub fn import_splat(app: &mut App, path: PathBuf) {
    let name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "Splat".into());
    let entity = Entity::new(name, Transform::IDENTITY, EntityKind::Splat(Splat::new(path)));
    app.selection = Some(app.editor.edit("Import splat", |s| s.add(entity)));
    app.log(Severity::Info, "Splat added. Use the Ruler (M) to set its real scale, then Level (L) on the desk.");
}

/// Drops a static collider where the viewport is looking, resting on the desk plane.
/// Adds an eraser volume (sized in metres) to the selected or first splat, centred where the view looks. A
/// plane goes 5 cm below that point, facing up, so it cuts away what's under the desk rather than the desk.
fn add_eraser(app: &mut App, shape: Shape, mode: EraseMode) {
    let Some(target) = tool_target(app) else {
        app.log(Severity::Warn, "Import a splat first: erasers remove Gaussians from a splat.");
        return;
    };
    let Some(splat) = app.editor.scene().get(target).map(|e| e.transform) else { return };
    let mut at = app.camera.target;
    if let Shape::Plane { .. } = shape {
        at.z -= 0.05;
    }
    let mut eraser = Eraser { target, shape, mode };
    eraser.set_shape_in_metres(shape, &splat);
    let pose = Eraser::pose_from_world(&splat, at, glam::Quat::IDENTITY);
    let base = if mode == EraseMode::Keep { "Keep" } else { "Eraser" };
    let name = format!("{base} {}", shape.label().to_lowercase());
    let entity = Entity::new(name, pose, EntityKind::Eraser(eraser));
    app.selection = Some(app.editor.edit(&format!("Add {}", entity.name.to_lowercase()), |s| s.add(entity)));
}

fn add_collider(app: &mut App, shape: Shape) {
    let mut at = app.camera.target;
    at.z = shape.half_bounds().z;
    let name = shape.label().to_string();
    let entity = Entity::new(name, Transform::from_translation(at), EntityKind::Collider(Collider::fixed(shape)));
    app.selection = Some(app.editor.edit(&format!("Add {}", shape.label().to_lowercase()), |s| s.add(entity)));
}

/// The splat the ruler and level tools work on: the selected one, else the first in the scene.
pub fn tool_target(app: &App) -> Option<EntityId> {
    let scene = app.editor.scene();
    let is_splat = |id: EntityId| scene.get(id).is_some_and(|e| matches!(e.kind, EntityKind::Splat(_)));
    app.selection
        .filter(|id| is_splat(*id))
        .or_else(|| scene.entities.iter().find(|e| matches!(e.kind, EntityKind::Splat(_))).map(|e| e.id))
}

/// Records a clicked world point for the ruler, level or robot placement tool. A ruler is created on the
/// second point.
pub fn add_tool_point(app: &mut App, world: Vec3) {
    if app.tool == Tool::PlaceRobot {
        if app.tool_points.len() >= 3 {
            app.tool_points.clear();
        }
        app.tool_points.push(world);
        return;
    }
    let Some(target) = tool_target(app) else {
        app.log(Severity::Warn, "Import a splat first: rulers and levelling measure the splat.");
        return;
    };
    let Some(splat) = app.editor.scene().get(target) else { return };
    let local = splat.transform.matrix().inverse().transform_point3(world);
    app.tool_points.push(local);
    if app.tool == Tool::Ruler && app.tool_points.len() == 2 {
        let ruler = Ruler { target, a: app.tool_points[0], b: app.tool_points[1], real_length_m: None };
        app.tool_points.clear();
        let id = app.editor.edit("Add ruler", |s| {
            let name = s.unique_name("Ruler");
            s.add(Entity::new(name, Transform::IDENTITY, EntityKind::Ruler(ruler)))
        });
        app.selection = Some(id);
        app.log(Severity::Info, "Ruler placed. Type its real length in the Inspector.");
    }
}

/// Rescales a splat so its rulers agree with their real lengths.
pub fn apply_ruler_scale(app: &mut App, target: EntityId) -> Result<s2t_scene::ScaleFit, String> {
    let fit = solve_scale(app.editor.scene().rulers_for(target));
    match fit {
        Ok(fit) => {
            app.editor.edit("Scale from rulers", |s| {
                if let Some(e) = s.get_mut(target) {
                    e.transform.scale = Vec3::splat(fit.scale);
                }
            });
            let worst = fit.residuals_m.iter().fold(0f32, |m, r| m.max(r.abs()));
            app.log(
                Severity::Info,
                format!("Scale set to {:.4}; worst ruler is off by {:.1} mm", fit.scale, worst * 1000.0),
            );
            Ok(fit)
        }
        Err(e) => {
            app.log(Severity::Warn, format!("Can't scale: {e}"));
            Err(e.to_string())
        }
    }
}

/// Levels the target splat on the clicked desk points, optionally adding a desk collider to match.
pub fn apply_level(app: &mut App, add_desk: bool) {
    let Some(target) = tool_target(app) else { return };
    let points = std::mem::take(&mut app.tool_points);
    if level(app, target, &points, add_desk).is_err() {
        app.tool_points = points;
    }
}

/// Levels splat `target` on desk points in its local frame, optionally adding a desk collider. Returns how flat
/// the points are (metres RMS) and the collider added.
pub fn level(
    app: &mut App,
    target: EntityId,
    points: &[Vec3],
    add_desk: bool,
) -> Result<(f32, Option<EntityId>), String> {
    let current = app.editor.scene().get(target).map(|e| e.transform).ok_or("no such splat")?;
    match level_splat(&current, points) {
        Ok(level) => {
            let world: Vec<Vec3> = points.iter().map(|p| level.transform.apply(*p)).collect();
            let desk = app.editor.edit("Level desk", |s| {
                if let Some(e) = s.get_mut(target) {
                    e.transform = level.transform;
                }
                add_desk.then(|| {
                    let (t, collider) = suggest_desk_collider(&world);
                    let name = s.unique_name("Desk");
                    s.add(Entity::new(name, t, EntityKind::Collider(collider)))
                })
            });
            app.log(Severity::Info, format!("Levelled; the desk points are flat to {:.1} mm", level.rms_m * 1000.0));
            Ok((level.rms_m, desk))
        }
        Err(e) => {
            app.log(Severity::Warn, format!("Can't level: {e}"));
            Err(e.to_string())
        }
    }
}

/// Where the robot base would go with the clicked points and typed offsets, if three points are in.
pub fn placement_preview(app: &App) -> Option<Transform> {
    let [corner, along, inside] = app.tool_points.as_slice().try_into().ok()?;
    let [along_mm, inward_mm, yaw_deg] = app.placement;
    base_from_edges(corner, along, inside, along_mm / 1000.0, inward_mm / 1000.0, yaw_deg.to_radians()).ok()
}

/// Puts the robot base where the placement tool says, and moves the world so the base is the origin.
pub fn apply_placement(app: &mut App) {
    let Some(base) = placement_preview(app) else {
        app.log(Severity::Warn, "Can't place the robot: the three points need a real edge and a side.");
        return;
    };
    place_base(app, base);
    app.tool_points.clear();
}

/// Puts the robot base at `base` (world space) and moves the world so the base is the origin.
pub fn place_base(app: &mut App, base: Transform) {
    app.editor.edit("Place robot base", |s| {
        for e in s.entities.iter_mut().filter(|e| matches!(e.kind, EntityKind::Robot(_))) {
            e.transform = base;
        }
        s.reanchor(&base);
    });
    app.camera.target = Vec3::ZERO;
    app.log(Severity::Info, "Robot base placed; the scene is now centred on it.");
}
