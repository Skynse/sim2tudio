//! The studio's side of the control API: [`UiApi`] implements `s2t_api::StudioApi` for extensions (the MCP
//! server). Calls arrive on other threads; each one is queued as a closure that the window runs at the start of
//! its next frame, with the app and the egui context, and the caller waits for the answer. Edits go through the
//! same `actions` functions the menus use, so they land in the undo history and the console like the user's own.
//! Work that waits (a splat loading, a screenshot, the worker rendering) waits on the caller's thread and asks
//! the window only for quick looks, so the window never stalls.

use crate::app::{App, Severity};
use crate::commands::{Command, actions};
use crate::panels::{outliner, viewport};
use crate::ui::theme::Tokens;
use glam::{Mat4, UVec2, Vec2, Vec3};
use s2t_api::{
    CommandInfo, EntityChange, Error, ExtensionStatus, Image, JobInfo, LevelInfo, LogLine, RecordAction, RecordStatus,
    Result, RulerInfo, SimAction, SimState, SplatSample, SplatStatus, Status, StudioApi, ViewInfo, ViewSpec,
};
use s2t_render::{OrbitCamera, Target, draw_segments, entity_lines, sample_points};
use s2t_scene::{Entity, EntityId, EntityKind, Eraser, Ruler, Scene, Transform, look_at};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

/// Work for the UI thread: runs once, with the app and the context, at the start of a frame.
pub type Request = Box<dyn FnOnce(&mut App, &egui::Context) + Send>;

/// How long a call waits for the window before giving up.
const ANSWER_TIMEOUT: Duration = Duration::from_secs(30);

/// What extensions said about themselves, for the status bar.
pub type Statuses = Arc<Mutex<Vec<ExtensionStatus>>>;

/// The API extensions get: a queue into the window.
pub struct UiApi {
    tx: mpsc::Sender<Request>,
    ctx: egui::Context,
    statuses: Statuses,
}

impl UiApi {
    /// An API that queues into `tx`, waking the window through `ctx`.
    pub fn new(tx: mpsc::Sender<Request>, ctx: egui::Context, statuses: Statuses) -> Self {
        Self { tx, ctx, statuses }
    }

    /// Runs `f` on the UI thread at the next frame and returns its answer.
    fn on_ui<T: Send + 'static>(
        &self,
        f: impl FnOnce(&mut App, &egui::Context) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let (tx, rx) = mpsc::channel();
        self.tx
            .send(Box::new(move |app, ctx| {
                let _ = tx.send(f(app, ctx));
            }))
            .map_err(|_| Error::from("the studio window has closed"))?;
        self.ctx.request_repaint();
        rx.recv_timeout(ANSWER_TIMEOUT).map_err(|_| Error::from("the studio didn't answer in 30 s: its window may be minimised or hidden (on Wayland a hidden window doesn't run until it is shown again), or it is busy or frozen"))?
    }
}

/// The entity called `key`: its id, or a name that only one entity has.
fn resolve(scene: &Scene, key: &str) -> Result<EntityId> {
    if let Some(e) = scene.entities.iter().find(|e| e.id.0.to_string() == key) {
        return Ok(e.id);
    }
    let mut named = scene.entities.iter().filter(|e| e.name == key);
    match (named.next(), named.next()) {
        (Some(e), None) => Ok(e.id),
        (Some(_), Some(_)) => Err(format!("several entities are called {key:?}; use an id from get_scene").into()),
        (None, _) => Err(format!("no entity {key:?}; get_scene lists them").into()),
    }
}

/// The splat called `key`, or the first splat when none.
fn splat_of(scene: &Scene, key: Option<&str>) -> Result<EntityId> {
    let id = match key {
        Some(key) => resolve(scene, key)?,
        None => scene
            .entities
            .iter()
            .find(|e| matches!(e.kind, EntityKind::Splat(_)))
            .map(|e| e.id)
            .ok_or("the scene has no splat; import_splat first")?,
    };
    match scene.get(id).map(|e| &e.kind) {
        Some(EntityKind::Splat(_)) => Ok(id),
        _ => Err(format!("{} isn't a splat", key.unwrap_or("that")).into()),
    }
}

/// An orbit camera at `spec`'s eye looking at its target. Looking straight up or down, the eye is nudged a
/// hair toward -Y so "up" on screen is +Y, as in the Top view.
fn orbit(spec: ViewSpec) -> OrbitCamera {
    let mut eye = spec.eye;
    let dir = (spec.target - eye).normalize_or_zero();
    if dir.cross(Vec3::Z).length() < 1e-4 {
        eye.y -= 1e-3 * spec.eye.distance(spec.target);
    }
    OrbitCamera {
        target: spec.target,
        rotation: look_at(eye, spec.target),
        distance: eye.distance(spec.target),
        fov_y: spec.fov_y_deg.to_radians(),
    }
}

/// PNG bytes of a tightly packed RGBA8 image.
fn encode_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(|e| e.to_string())?;
    writer.write_image_data(rgba).map_err(|e| e.to_string())?;
    writer.finish().map_err(|e| e.to_string())?;
    Ok(out)
}

/// Renders the first visible splat with the robot over it from `camera`, at `size` pixels, as the viewport
/// does, with the viewport's outlines on top when `overlays`.
fn render(app: &mut App, ctx: &egui::Context, camera: &OrbitCamera, size: UVec2, overlays: bool) -> Result<Image> {
    let gpu = app.gpu.clone().ok_or("the studio has no GPU")?;
    let size = size.clamp(UVec2::splat(16), UVec2::splat(4096));
    let t = Tokens::get(ctx);
    let target = Target::new(&gpu.device, size);
    let scene = app.editor.scene().clone();
    let splat = scene.entities.iter().find_map(|e| match &e.kind {
        EntityKind::Splat(s) if e.visible => Some((e.id, s.path.clone(), e.transform)),
        _ => None,
    });
    let mut drew_splat = false;
    if let Some((id, path, transform)) = splat {
        if let Some(e) = app.splats.error(&path) {
            return Err(format!("the splat failed to load: {e}").into());
        }
        if app.splats.count(&path).is_none() {
            return Err("the splat is still loading; status shows when it's ready".into());
        }
        app.splats.apply_erasers(&gpu, &path, &scene.eraser_volumes(id));
        drew_splat = app.splats.draw_into(&gpu, &path, camera, &transform, &target);
    }
    let [r, g, b, _] = t.viewport.to_array();
    let clear = [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, 1.0];
    let _ = app.physics.prepare(&scene);
    app.physics.draw_over(&gpu, &scene, camera, &target, (!drew_splat).then_some(clear));
    let mut rgba = target.read_rgba(&gpu.device, &gpu.queue)?;
    // The splat leaves partial alpha where it's faint; show it over black, as camera tiles and the worker do.
    for px in rgba.chunks_exact_mut(4) {
        px[3] = 255;
    }
    if overlays {
        for e in scene.entities.iter().filter(|e| e.visible) {
            let lines = entity_lines(&e.kind, viewport::world_matrix(&app.physics, &scene, e));
            draw_segments(&mut rgba, size.x, size.y, camera, &lines, outliner::kind_tint(&e.kind, &t).to_array());
        }
    }
    Ok(Image { width: size.x, height: size.y, png: encode_png(size.x, size.y, &rgba)? })
}

/// The world pose of an eraser stored in `splat`'s frame, without scale.
fn eraser_world(splat: &Transform, pose: &Transform) -> Transform {
    let (_, rotation, translation) = Eraser::world_matrix(splat, pose).to_scale_rotation_translation();
    Transform { translation, rotation, scale: Vec3::ONE }
}

/// Fits an entity given in world space and metres into how the scene stores it: erasers in their splat's frame
/// and units, and colliders, robots and cameras unscaled.
fn to_stored(scene: &Scene, kind: &mut EntityKind, world: Transform) -> Result<Transform> {
    match kind {
        EntityKind::Eraser(eraser) => {
            let splat = match scene.get(eraser.target) {
                Some(e) if matches!(e.kind, EntityKind::Splat(_)) => e.transform,
                _ => return Err("an eraser's target must be a splat's id".into()),
            };
            let shape = eraser.shape;
            eraser.set_shape_in_metres(shape, &splat);
            Ok(Eraser::pose_from_world(&splat, world.translation, world.rotation))
        }
        EntityKind::Ruler(r) if scene.get(r.target).is_none() => Err("a ruler's target must be a splat's id".into()),
        EntityKind::Collider(_) | EntityKind::Robot(_) | EntityKind::Camera(_) => {
            Ok(Transform { scale: Vec3::ONE, ..world })
        }
        _ => Ok(world),
    }
}

fn sim_state(app: &App) -> SimState {
    let state = match (&app.physics.running, app.physics.playing) {
        (None, _) => "stopped",
        (Some(_), true) => "playing",
        (Some(_), false) => "paused",
    };
    let sim = app.physics.running.as_ref();
    let controls = sim
        .map(|s| s.actuators().into_iter().map(|(n, _)| n).zip(s.controls().iter().copied()).collect())
        .unwrap_or_default();
    SimState { state: state.into(), time: sim.map(|s| s.time()), qpos: sim.map(|s| s.qpos()), controls }
}

/// Commands that open a file dialog, which an agent can't answer.
fn needs_dialog(app: &App, c: Command) -> bool {
    matches!(
        c,
        Command::Open
            | Command::SaveAs
            | Command::ImportSplat
            | Command::GenerateDemos
            | Command::TrainPolicy
            | Command::EvaluatePolicy
            | Command::ShowResultsFrom
    ) || (c == Command::Save && app.path.is_none())
}

impl StudioApi for UiApi {
    fn show_status(&self, status: ExtensionStatus) {
        if let Ok(mut all) = self.statuses.lock() {
            all.retain(|s| s.extension != status.extension);
            all.push(status);
        }
        self.ctx.request_repaint();
    }

    fn status(&self) -> Result<Status> {
        self.on_ui(|app, _| {
            let scene = app.editor.scene();
            let splats = scene
                .entities
                .iter()
                .filter_map(|e| match &e.kind {
                    EntityKind::Splat(s) => Some((e.id, s.path.clone())),
                    _ => None,
                })
                .map(|(id, path)| {
                    let state = match (app.splats.error(&path), app.splats.count(&path)) {
                        (Some(e), _) => format!("failed: {e}"),
                        (None, Some(_)) => "ready".into(),
                        (None, None) => "loading".into(),
                    };
                    let (gaussians, hidden) = (app.splats.count(&path), app.splats.hidden_count(&path));
                    SplatStatus { id: id.0.to_string(), path, state, gaussians, hidden }
                })
                .collect();
            let cam = &app.camera;
            Ok(Status {
                path: app.path.clone(),
                name: scene.name.clone(),
                unsaved: app.editor.is_dirty(),
                selection: app.selection.map(|id| id.0.to_string()),
                can_undo: app.editor.history().undo_label().map(str::to_string),
                can_redo: app.editor.history().redo_label().map(str::to_string),
                splats,
                simulation: sim_state(app).state,
                job_running: app.jobs.busy(),
                view: ViewInfo {
                    eye: cam.eye().to_array(),
                    target: cam.target.to_array(),
                    fov_y_deg: cam.fov_y.to_degrees(),
                },
            })
        })
    }

    fn scene(&self) -> Result<serde_json::Value> {
        self.on_ui(|app, _| serde_json::to_value(app.editor.scene()).map_err(|e| e.to_string().into()))
    }

    fn log(&self, count: usize) -> Result<Vec<LogLine>> {
        self.on_ui(move |app, _| {
            let from = app.log.len().saturating_sub(count);
            Ok(app.log[from..]
                .iter()
                .map(|(severity, text)| LogLine {
                    severity: match severity {
                        Severity::Info => "info",
                        Severity::Warn => "warn",
                        Severity::Error => "error",
                    }
                    .into(),
                    text: text.clone(),
                })
                .collect())
        })
    }

    fn commands(&self) -> Result<Vec<CommandInfo>> {
        self.on_ui(|app, _| {
            Ok(Command::ALL
                .iter()
                .map(|&c| CommandInfo {
                    name: format!("{c:?}"),
                    label: c.label().into(),
                    enabled: actions::enabled(app, c),
                    needs_dialog: needs_dialog(app, c),
                })
                .collect())
        })
    }

    fn new_scene(&self) -> Result<()> {
        self.on_ui(|app, ctx| {
            actions::run(app, ctx, Command::NewScene, "mcp");
            Ok(())
        })
    }

    fn open_scene(&self, path: PathBuf) -> Result<()> {
        self.on_ui(move |app, _| actions::open_path(app, path).map_err(Error))
    }

    fn save_scene(&self, path: Option<PathBuf>) -> Result<PathBuf> {
        self.on_ui(move |app, _| {
            let path = path.or_else(|| app.path.clone()).ok_or("the scene has no file yet; give a path")?;
            actions::save_to(app, path.clone())?;
            Ok(path)
        })
    }

    fn import_splat(&self, path: PathBuf, wait_s: f32) -> Result<String> {
        if !path.is_file() {
            return Err(format!("no file at {}", path.display()).into());
        }
        let watched = path.clone();
        let id = self.on_ui(move |app, _| {
            actions::import_splat(app, path);
            app.selection.map(|id| id.0.to_string()).ok_or_else(|| "the splat wasn't added".into())
        })?;
        let deadline = Instant::now() + Duration::from_secs_f32(wait_s.max(0.0));
        loop {
            let path = watched.clone();
            let state =
                self.on_ui(move |app, _| Ok((app.splats.count(&path), app.splats.error(&path).map(str::to_string))))?;
            match state {
                (_, Some(e)) => return Err(format!("added as {id}, but it failed to load: {e}").into()),
                (Some(_), None) => return Ok(id),
                (None, None) if Instant::now() >= deadline => {
                    return Err(
                        format!("added as {id}, still loading after {wait_s} s; status shows when it's ready").into()
                    );
                }
                (None, None) => std::thread::sleep(Duration::from_millis(250)),
            }
        }
    }

    fn add_entity(&self, name: &str, transform: Transform, kind: EntityKind) -> Result<String> {
        let name = name.to_string();
        self.on_ui(move |app, _| {
            let mut kind = kind;
            let stored = to_stored(app.editor.scene(), &mut kind, transform)?;
            let label = format!("Add {}", kind.label().to_lowercase());
            let id = app.editor.edit(&label, |s| {
                let name = s.unique_name(&name);
                s.add(Entity::new(name, stored, kind))
            });
            app.selection = Some(id);
            Ok(id.0.to_string())
        })
    }

    fn update_entity(&self, entity: &str, change: EntityChange) -> Result<()> {
        let key = entity.to_string();
        self.on_ui(move |app, _| {
            let scene = app.editor.scene();
            let id = resolve(scene, &key)?;
            let current = scene.get(id).cloned().ok_or("gone")?;
            let splat_of_eraser = |kind: &EntityKind| match kind {
                EntityKind::Eraser(r) => scene.get(r.target).map(|s| s.transform),
                _ => None,
            };
            // Work in world space and metres, then store as the scene does.
            let world = match splat_of_eraser(&current.kind) {
                Some(splat) => eraser_world(&splat, &current.transform),
                None => current.transform,
            };
            let world = change.pose.map(|p| p.apply(world)).unwrap_or(world);
            let mut kind = match (change.kind, &current.kind) {
                (Some(kind), _) => kind,
                // An eraser kept as it is: put its shape back in metres so storing it again is a no-op.
                (None, EntityKind::Eraser(r)) => {
                    let splat = splat_of_eraser(&current.kind).unwrap_or_default();
                    EntityKind::Eraser(Eraser { shape: r.shape_in_metres(&splat), ..*r })
                }
                (None, kind) => kind.clone(),
            };
            let stored = to_stored(scene, &mut kind, world)?;
            let label = format!("Edit {}", current.name);
            app.editor.edit(&label, |s| {
                if let Some(e) = s.get_mut(id) {
                    if let Some(name) = change.name {
                        e.name = name;
                    }
                    if let Some(visible) = change.visible {
                        e.visible = visible;
                    }
                    e.transform = stored;
                    e.kind = kind;
                }
            });
            Ok(())
        })
    }

    fn delete_entities(&self, entities: &[String]) -> Result<()> {
        let keys = entities.to_vec();
        self.on_ui(move |app, _| {
            let ids = keys.iter().map(|k| resolve(app.editor.scene(), k)).collect::<Result<Vec<_>>>()?;
            app.editor.edit("Delete", |s| {
                for id in &ids {
                    s.remove(*id);
                }
            });
            if app.selection.is_some_and(|s| ids.contains(&s)) {
                app.selection = None;
            }
            Ok(())
        })
    }

    fn select(&self, entity: Option<&str>) -> Result<()> {
        let key = entity.map(str::to_string);
        self.on_ui(move |app, _| {
            app.selection = key.map(|k| resolve(app.editor.scene(), &k)).transpose()?;
            Ok(())
        })
    }

    fn undo(&self) -> Result<Option<String>> {
        self.on_ui(|app, _| Ok(actions::undo(app)))
    }

    fn redo(&self) -> Result<Option<String>> {
        self.on_ui(|app, _| Ok(actions::redo(app)))
    }

    fn run_command(&self, name: &str) -> Result<()> {
        let name = name.to_string();
        self.on_ui(move |app, ctx| {
            let command = Command::ALL
                .iter()
                .copied()
                .find(|c| format!("{c:?}") == name)
                .ok_or_else(|| format!("no command {name:?}; list_commands has them"))?;
            if needs_dialog(app, command) {
                return Err(format!("{name} opens a file dialog; use the tool that takes a path").into());
            }
            if !actions::enabled(app, command) {
                return Err(format!("{name} isn't available right now").into());
            }
            actions::run(app, ctx, command, "mcp");
            Ok(())
        })
    }

    fn level_desk(&self, splat: Option<&str>, points: Vec<Vec3>, add_desk_collider: bool) -> Result<LevelInfo> {
        let key = splat.map(str::to_string);
        self.on_ui(move |app, _| {
            let target = splat_of(app.editor.scene(), key.as_deref())?;
            let model = app.editor.scene().get(target).map(|e| e.transform.matrix()).unwrap_or(Mat4::IDENTITY);
            let local: Vec<Vec3> = points.iter().map(|p| model.inverse().transform_point3(*p)).collect();
            let (rms, desk) = actions::level(app, target, &local, add_desk_collider)?;
            Ok(LevelInfo { rms_mm: rms * 1000.0, desk_collider: desk.map(|id| id.0.to_string()) })
        })
    }

    fn add_ruler(
        &self,
        splat: Option<&str>,
        a: Vec3,
        b: Vec3,
        real_length_m: Option<f32>,
        apply_scale: bool,
    ) -> Result<RulerInfo> {
        let key = splat.map(str::to_string);
        self.on_ui(move |app, _| {
            let target = splat_of(app.editor.scene(), key.as_deref())?;
            let model = app.editor.scene().get(target).map(|e| e.transform.matrix()).unwrap_or(Mat4::IDENTITY);
            let inv = model.inverse();
            let ruler = Ruler { target, a: inv.transform_point3(a), b: inv.transform_point3(b), real_length_m };
            let local_length = ruler.local_length();
            if local_length < 1e-6 {
                return Err("the ruler's ends are the same point".into());
            }
            let id = app.editor.edit("Add ruler", |s| {
                let name = s.unique_name("Ruler");
                s.add(Entity::new(name, Transform::IDENTITY, EntityKind::Ruler(ruler)))
            });
            let mut info = RulerInfo { id: id.0.to_string(), local_length, scale: None, residuals_mm: Vec::new() };
            if apply_scale && real_length_m.is_some() {
                let fit = actions::apply_ruler_scale(app, target)?;
                info.scale = Some(fit.scale);
                info.residuals_mm = fit.residuals_m.iter().map(|r| r * 1000.0).collect();
            }
            Ok(info)
        })
    }

    fn place_robot(&self, base: Transform) -> Result<()> {
        self.on_ui(move |app, _| {
            if !app.editor.scene().entities.iter().any(|e| matches!(e.kind, EntityKind::Robot(_))) {
                return Err("the scene has no robot".into());
            }
            actions::place_base(app, Transform { scale: Vec3::ONE, ..base });
            Ok(())
        })
    }

    fn set_view(&self, view: ViewSpec) -> Result<()> {
        self.on_ui(move |app, _| {
            app.camera = orbit(view);
            Ok(())
        })
    }

    fn render_view(&self, view: Option<ViewSpec>, width: u32, height: u32, overlays: bool) -> Result<Image> {
        self.on_ui(move |app, ctx| {
            let camera = view.map(orbit).unwrap_or(app.camera);
            render(app, ctx, &camera, UVec2::new(width, height), overlays)
        })
    }

    fn render_camera(&self, camera: &str, scale: f32) -> Result<Image> {
        let key = camera.to_string();
        self.on_ui(move |app, ctx| {
            let scene = app.editor.scene().clone();
            let e = scene.get(resolve(&scene, &key)?).ok_or("gone")?;
            let EntityKind::Camera(cam) = &e.kind else { return Err(format!("{key} isn't a camera").into()) };
            let pose = viewport::world_matrix(&app.physics, &scene, e);
            let view = OrbitCamera::from_pose(pose, cam.fov_y_deg.to_radians());
            let s = scale.clamp(0.1, 4.0);
            let size = UVec2::new((cam.width as f32 * s).round() as u32, (cam.height as f32 * s).round() as u32);
            render(app, ctx, &view, size, false)
        })
    }

    fn screenshot(&self) -> Result<Image> {
        let rx = self.on_ui(|app, ctx| {
            let (tx, rx) = mpsc::channel();
            app.screenshots.push(tx);
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
            Ok(rx)
        })?;
        self.ctx.request_repaint();
        let image = rx.recv_timeout(Duration::from_secs(10)).map_err(|_| Error::from("no screenshot came back"))?;
        let rgba: Vec<u8> = image.pixels.iter().flat_map(|c| c.to_srgba_unmultiplied()).collect();
        let (w, h) = (image.width() as u32, image.height() as u32);
        Ok(Image { width: w, height: h, png: encode_png(w, h, &rgba)? })
    }

    fn pick(&self, view: Option<ViewSpec>, width: u32, height: u32, x: f32, y: f32) -> Result<Option<Vec3>> {
        self.on_ui(move |app, _| {
            let camera = view.map(orbit).unwrap_or(app.camera);
            let size = Vec2::new(width.max(1) as f32, height.max(1) as f32);
            Ok(viewport::surface_point(app, &camera, Vec2::new(x, y), size))
        })
    }

    fn splat_points(
        &self,
        splat: Option<&str>,
        min: Vec3,
        max: Vec3,
        min_opacity: f32,
        limit: usize,
    ) -> Result<SplatSample> {
        let key = splat.map(str::to_string);
        self.on_ui(move |app, _| {
            let scene = app.editor.scene().clone();
            let id = splat_of(&scene, key.as_deref())?;
            let e = scene.get(id).ok_or("gone")?;
            let EntityKind::Splat(s) = &e.kind else { return Err("not a splat".into()) };
            if let Some(gpu) = app.gpu.clone() {
                app.splats.apply_erasers(&gpu, &s.path, &scene.eraser_volumes(id));
            }
            let (points, hidden) = app.splats.points(&s.path).ok_or("the splat isn't loaded yet")?;
            let (matched, points) =
                sample_points(points, hidden, e.transform.matrix(), min, max, min_opacity, limit.min(20_000));
            Ok(SplatSample { matched, points })
        })
    }

    fn simulation(&self, action: SimAction) -> Result<SimState> {
        self.on_ui(move |app, _| {
            let scene = app.editor.scene().clone();
            match action {
                SimAction::State => {}
                SimAction::Play => app.physics.play(&scene)?,
                SimAction::Pause => app.physics.playing = false,
                SimAction::Reset => app.physics.reset(&scene)?,
                SimAction::Stop => app.physics.stop(),
            }
            Ok(sim_state(app))
        })
    }

    fn render_policy_view(&self) -> Result<Vec<(String, PathBuf)>> {
        let (scene, qpos) =
            self.on_ui(|app, _| Ok((app.editor.scene().clone(), app.physics.running.as_ref().map(|s| s.qpos()))))?;
        let dir = crate::policy::work_dir().join("mcp");
        let bundle = s2t_jobs::write_bundle(&scene, qpos, &dir).map_err(|e| e.to_string())?;
        let paths = s2t_jobs::render(&bundle, &[], &dir.join("images")).map_err(|e| e.to_string())?;
        Ok(paths
            .into_iter()
            .map(|p| (p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(), p))
            .collect())
    }

    fn generate(&self, task: PathBuf, episodes: Option<u32>) -> Result<PathBuf> {
        self.on_ui(move |app, _| {
            if app.jobs.busy() {
                return Err("a job is already running; jobs shows it".into());
            }
            if let Some(n) = episodes {
                app.jobs.episodes = n.max(1);
            }
            Ok(actions::generate(app, &task)?)
        })
    }

    fn train(&self, dataset: PathBuf, steps: Option<u32>, policy: Option<String>) -> Result<PathBuf> {
        self.on_ui(move |app, _| {
            if app.jobs.busy() {
                return Err("a job is already running; jobs shows it".into());
            }
            if let Some(policy) = policy {
                if !matches!(policy.as_str(), "smolvla" | "act" | "vda") {
                    return Err(format!("unknown policy {policy:?}: smolvla, act or vda").into());
                }
                app.jobs.policy = policy;
            }
            if let Some(n) = steps {
                app.jobs.steps = n.max(1);
            }
            Ok(actions::train(app, &dataset)?)
        })
    }

    fn evaluate(&self, policy: PathBuf, task: PathBuf, episodes: Option<u32>) -> Result<PathBuf> {
        self.on_ui(move |app, _| {
            if app.jobs.busy() {
                return Err("a job is already running; jobs shows it".into());
            }
            if let Some(n) = episodes {
                app.jobs.eval_episodes = n.max(1);
            }
            Ok(actions::evaluate(app, &policy, &task)?)
        })
    }

    fn jobs(&self) -> Result<Vec<JobInfo>> {
        self.on_ui(|app, _| {
            Ok(app
                .jobs
                .runs
                .iter()
                .map(|r| JobInfo {
                    kind: match r.kind {
                        crate::jobs::Kind::Generate => "generate",
                        crate::jobs::Kind::Train => "train",
                        crate::jobs::Kind::Evaluate => "evaluate",
                    }
                    .into(),
                    title: r.title.clone(),
                    output: r.output.clone(),
                    progress: r.progress_text(),
                    done: r.done,
                    target: r.target,
                    seconds: r.seconds,
                    state: match &r.outcome {
                        None => "running".into(),
                        Some(s2t_jobs::Outcome::Succeeded) => "succeeded".into(),
                        Some(s2t_jobs::Outcome::Cancelled) => "cancelled".into(),
                        Some(s2t_jobs::Outcome::Failed(e)) => format!("failed: {e}"),
                    },
                    loss: r.losses.last().map(|l| l[1]),
                    policy: r.policy.clone(),
                    success_rate: r.success_rate,
                })
                .collect())
        })
    }

    fn cancel_job(&self) -> Result<bool> {
        self.on_ui(|app, _| {
            let busy = app.jobs.busy();
            app.jobs.cancel();
            Ok(busy)
        })
    }

    fn set_rig(&self, rig: s2t_jobs::rig::Rig) -> Result<()> {
        self.on_ui(move |app, _| {
            if app.recorder.connected() {
                return Err("disconnect the recording session before changing the rig".into());
            }
            app.recorder.setup.rig = rig;
            Ok(())
        })
    }

    fn devices(&self) -> Result<serde_json::Value> {
        let adapters = self.on_ui(|app, _| Ok(app.recorder.setup.rig.adapters.clone()))?;
        // The worker takes a few seconds to start: wait on this thread, not the UI's.
        let found = s2t_jobs::record::devices(&adapters).map_err(|e| Error::from(e.to_string()))?;
        let json = serde_json::to_value(&found).map_err(|e| Error::from(e.to_string()))?;
        self.on_ui(move |app, _| {
            app.recorder.devices = Some(Ok(found));
            Ok(())
        })?;
        Ok(json)
    }

    fn record_connect(&self, dataset: String, folder: Option<PathBuf>) -> Result<PathBuf> {
        self.on_ui(move |app, _| {
            if app.recorder.connected() {
                return Err("a recording session is already running; record_status shows it".into());
            }
            app.recorder.setup.dataset = dataset;
            if let Some(folder) = folder {
                app.recorder.setup.folder = folder;
            }
            Ok(actions::record_connect(app)?.unwrap_or_default())
        })
    }

    fn record(&self, action: RecordAction, task: Option<String>, max_s: Option<f32>) -> Result<RecordStatus> {
        use s2t_jobs::record::RecordCommand;
        self.on_ui(move |app, _| {
            if let Some(task) = task {
                app.recorder.setup.task = task;
            }
            if let Some(s) = max_s {
                app.recorder.max_s = s.max(0.0);
            }
            let r = &mut app.recorder;
            match action {
                RecordAction::Start if r.state == "teleop" => r.next()?,
                RecordAction::Start => {
                    return Err(format!("can't start an episode while {}", state_words(&r.state)).into());
                }
                RecordAction::Save if r.recording() => r.next()?,
                RecordAction::Discard if r.recording() => r.send(&RecordCommand::Discard)?,
                RecordAction::Save | RecordAction::Discard => return Err("no episode is being recorded".into()),
                RecordAction::Answer => r.answer("")?,
                RecordAction::Disconnect => r.disconnect(),
            }
            Ok(record_status(app))
        })
    }

    fn record_status(&self) -> Result<RecordStatus> {
        self.on_ui(|app, _| Ok(record_status(app)))
    }
}

/// The recording session as the API reports it.
fn record_status(app: &App) -> RecordStatus {
    let r = &app.recorder;
    RecordStatus {
        connected: r.connected(),
        state: r.state.clone(),
        episodes: r.episodes,
        frame: r.frame,
        dataset: Some(r.output.clone().filter(|_| r.connected()).or_else(|| r.setup.dataset_dir().ok())).flatten(),
        task: r.setup.task.clone(),
        prompt: r.prompt.clone(),
        joints: r.joints.clone(),
        rig: Some(r.setup.rig.clone()),
    }
}

/// A session state in words, for errors.
fn state_words(state: &str) -> &str {
    match state {
        "" => "not connected (record_connect first)",
        "connecting" => "connecting",
        "recording" => "recording (save or discard first)",
        "saving" => "saving the last episode",
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entities_resolve_by_id_or_unique_name() {
        let mut scene = Scene::default();
        let robot = scene.entities.iter().find(|e| matches!(e.kind, EntityKind::Robot(_))).unwrap().clone();
        assert_eq!(resolve(&scene, &robot.id.0.to_string()).unwrap(), robot.id);
        assert_eq!(resolve(&scene, &robot.name).unwrap(), robot.id);
        assert!(resolve(&scene, "nothing").is_err());
        let twin = Entity::new(robot.name.clone(), Transform::IDENTITY, robot.kind.clone());
        scene.entities.push(twin);
        assert!(resolve(&scene, &robot.name).unwrap_err().0.contains("several"));
    }

    #[test]
    fn erasers_given_in_world_metres_are_stored_in_the_splat_frame() {
        let mut scene = Scene::empty("t");
        let splat_t =
            Transform { translation: Vec3::new(1.0, 0.0, 0.0), scale: Vec3::splat(0.5), ..Transform::IDENTITY };
        let splat = scene.add(Entity::new("s", splat_t, EntityKind::Splat(s2t_scene::Splat::new("x.ply"))));
        let mut kind = EntityKind::Eraser(Eraser {
            target: splat,
            shape: s2t_scene::Shape::Sphere { radius: 0.1 },
            mode: Default::default(),
        });
        let stored = to_stored(&scene, &mut kind, Transform::from_translation(Vec3::new(1.5, 0.0, 0.0))).unwrap();
        // 0.5 m right of a half-scale splat's origin is one unit along its X, and 10 cm is 0.2 units.
        assert!(stored.translation.abs_diff_eq(Vec3::X, 1e-5));
        let EntityKind::Eraser(e) = kind else { unreachable!() };
        assert_eq!(e.shape, s2t_scene::Shape::Sphere { radius: 0.2 });
        assert!(eraser_world(&splat_t, &stored).translation.abs_diff_eq(Vec3::new(1.5, 0.0, 0.0), 1e-5));
    }

    #[test]
    fn straight_down_views_are_well_defined() {
        let cam = orbit(ViewSpec { eye: Vec3::new(0.0, 0.0, 2.0), target: Vec3::ZERO, fov_y_deg: 50.0 });
        assert!(cam.rotation.is_finite());
        assert!(cam.eye().abs_diff_eq(Vec3::new(0.0, -0.002, 2.0), 1e-4));
    }
}
