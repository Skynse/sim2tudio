//! The 3D viewport: the splat rendered on the GPU underneath, and lines on top for collision objects, camera
//! frustums, rulers and axis tripods for things that don't render yet (meshes, the robot). Without a splat
//! a ground grid stands in for the desk. Navigation follows Blender; see [`navigate`] and [`axis_widget`].

use crate::app::{App, Drag, Severity, Tool};
use crate::commands::actions;
use crate::physics::Physics;
use crate::ui::theme::Tokens;
use egui::{Color32, Pos2, Sense, Stroke};
use glam::{Mat4, Vec2, Vec3};
use s2t_render::{OrbitCamera, View, entity_lines, point_at, ray_hit_shape, screen_distance};
use s2t_scene::{Coalesce, Entity, EntityKind, Eraser, Mount};
use transform_gizmo_egui::config::GizmoModeKind;
use transform_gizmo_egui::{GizmoConfig, GizmoExt, GizmoMode, GizmoOrientation, GizmoResult};

/// The world matrix an entity is drawn with. Link-mounted cameras sit on the robot's base until the
/// simulator can report link poses.
pub fn world_matrix(physics: &Physics, scene: &s2t_scene::Scene, e: &Entity) -> Mat4 {
    match &e.kind {
        EntityKind::Camera(c) if let Mount::Link { body } = &c.mount => {
            // Where the link really is: from the running simulation, or the robot model at rest.
            let link = physics.link_pose(scene, body).unwrap_or_else(|| {
                let robot = scene.entities.iter().find(|r| matches!(r.kind, EntityKind::Robot(_)));
                robot.map(|r| r.transform.matrix()).unwrap_or(Mat4::IDENTITY)
            });
            link * e.transform.matrix()
        }
        EntityKind::Collider(_) => physics
            .collider_pose(e.id)
            .unwrap_or_else(|| Mat4::from_rotation_translation(e.transform.rotation, e.transform.translation)),
        EntityKind::Ruler(r) => scene.get(r.target).map(|t| t.transform.matrix()).unwrap_or(Mat4::IDENTITY),
        EntityKind::Eraser(r) => match scene.get(r.target) {
            Some(splat) => Eraser::world_matrix(&splat.transform, &e.transform),
            None => e.transform.matrix(),
        },
        _ => e.transform.matrix(),
    }
}

fn to_pos(rect: egui::Rect, v: Vec2) -> Pos2 {
    rect.min + egui::vec2(v.x, v.y)
}

/// Draws and drives the viewport.
pub fn show(app: &mut App, ui: &mut egui::Ui) {
    let t = Tokens::get(ui.ctx());
    let rect = ui.available_rect_before_wrap();
    let response = ui.allocate_rect(rect, Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 0.0, t.viewport);
    let size = Vec2::new(rect.width(), rect.height());

    navigate(&mut app.camera, ui, &response, size);
    if let Some(error) = app.physics.prepare(app.editor.scene()) {
        app.log(Severity::Error, format!("Can't load the robot model: {error}"));
    }
    if app.physics.playing {
        app.physics.tick(ui.input(|i| i.stable_dt) as f64);
        ui.ctx().request_repaint();
    }
    // A generate run's episodes are their own view, like cloned environments on a floor: the splat, the scene's
    // entities and its camera tiles would only float among them.
    let live = app.live.active();
    if live {
        draw_grid(&painter, &app.camera, rect, &t);
        draw_live(app, ui.ctx(), rect, &painter, &t);
    } else {
        if !draw_splat(app, ui.ctx(), rect, &painter, &t) {
            draw_grid(&painter, &app.camera, rect, &t);
        }
        draw_meshes(app, ui.ctx(), rect, &painter);
    }
    draw_axes(&painter, &app.camera, rect, &t);

    // Entities.
    let scene = app.editor.scene();
    let mut wires: Vec<(s2t_scene::EntityId, Vec<[Vec3; 2]>)> = Vec::new();
    for e in scene.entities.iter().filter(|e| e.visible && !live) {
        let lines = entity_lines(&e.kind, world_matrix(&app.physics, scene, e));
        let selected = app.selection == Some(e.id);
        let color = if selected { t.accent } else { super::outliner::kind_tint(&e.kind, &t) };
        let stroke = Stroke::new(if selected { 2.0 } else { 1.2 }, color);
        for [a, b] in &lines {
            if let Some((a, b)) = app.camera.project_segment(*a, *b, size) {
                painter.line_segment([to_pos(rect, a), to_pos(rect, b)], stroke);
            }
        }
        let label_at = match &e.kind {
            EntityKind::Ruler(r) => {
                let m = world_matrix(&app.physics, scene, e);
                Some(m.transform_point3((r.a + r.b) * 0.5))
            }
            EntityKind::Camera(_) | EntityKind::Robot(_) | EntityKind::Splat(_) => {
                Some(world_matrix(&app.physics, scene, e).transform_point3(Vec3::ZERO))
            }
            _ => None,
        };
        if let Some(p) = label_at.and_then(|p| app.camera.project(p, size)) {
            let text = match &e.kind {
                EntityKind::Ruler(r) => match r.real_length_m {
                    Some(m) => format!("{} · {:.0} mm", e.name, m * 1000.0),
                    None => format!("{} · set length", e.name),
                },
                _ => e.name.clone(),
            };
            painter.text(
                to_pos(rect, p) + egui::vec2(6.0, -6.0),
                egui::Align2::LEFT_BOTTOM,
                text,
                egui::FontId::proportional(11.0),
                color,
            );
        }
        wires.push((e.id, lines));
    }

    // Pending ruler / level / placement points.
    let frame = if app.tool == Tool::PlaceRobot {
        Some(Mat4::IDENTITY)
    } else {
        actions::tool_target(app).and_then(|id| app.editor.scene().get(id)).map(|t| t.transform.matrix())
    };
    if let Some(m) = frame {
        let pts: Vec<Pos2> = app
            .tool_points
            .iter()
            .filter_map(|p| app.camera.project(m.transform_point3(*p), size))
            .map(|p| to_pos(rect, p))
            .collect();
        for p in &pts {
            painter.circle(*p, 4.0, t.ruler, Stroke::new(1.5, t.viewport));
        }
        if app.tool == Tool::Ruler
            && let (Some(a), Some(hover)) = (pts.first(), response.hover_pos())
        {
            painter.line_segment([*a, hover], Stroke::new(1.5, t.ruler));
        }
    }

    if let Some(base) = actions::placement_preview(app) {
        let m = base.matrix();
        for (axis, color, len) in [(Vec3::X, t.axis_x, 0.12), (Vec3::Y, t.axis_y, 0.06), (Vec3::Z, t.axis_z, 0.06)] {
            if let Some((a, b)) =
                app.camera.project_segment(m.transform_point3(Vec3::ZERO), m.transform_point3(axis * len), size)
            {
                painter.line_segment([to_pos(rect, a), to_pos(rect, b)], Stroke::new(2.5, color));
            }
        }
        if let Some(p) = app.camera.project(base.translation, size) {
            painter.circle(to_pos(rect, p), 5.0, t.accent, Stroke::new(1.5, t.viewport));
        }
    }
    if !live {
        draw_tiles(app, ui.ctx(), rect, &painter, &t);
    }
    let widget_used = axis_widget(app, ui, rect, &painter, &t);
    let gizmo_used = !navigating(ui) && gizmo(app, ui, rect);

    // Clicks. Alt+click belongs to navigation.
    if response.clicked()
        && !gizmo_used
        && !widget_used
        && !ui.input(|i| i.modifiers.alt)
        && let Some(pos) = response.interact_pointer_pos()
    {
        let px = Vec2::new(pos.x - rect.min.x, pos.y - rect.min.y);
        match app.tool {
            Tool::Ruler | Tool::Level | Tool::PlaceRobot => {
                if let Some(p) = surface_point(app, &app.camera, px, size) {
                    actions::add_tool_point(app, p);
                }
            }
            _ => {
                let hit = wires
                    .iter()
                    .map(|(id, lines)| (*id, screen_distance(&app.camera, lines, px, size)))
                    .filter(|(_, d)| *d < 8.0)
                    .min_by(|a, b| a.1.total_cmp(&b.1));
                app.selection = hit.map(|(id, _)| id);
            }
        }
    }

    overlay(app, ui, rect, &t);
}

/// Blender-style navigation. Middle-drag orbits, Shift+middle pans, Ctrl+middle zooms; with Alt held the
/// left button does the same, for touchpads. Scroll or pinch zooms.
fn navigate(cam: &mut OrbitCamera, ui: &egui::Ui, response: &egui::Response, size: Vec2) {
    let delta = response.drag_delta();
    let d = Vec2::new(delta.x, delta.y);
    let (shift, ctrl, alt) = ui.input(|i| (i.modifiers.shift, i.modifiers.command, i.modifiers.alt));
    let navigating =
        response.dragged_by(egui::PointerButton::Middle) || (alt && response.dragged_by(egui::PointerButton::Primary));
    if navigating && d != Vec2::ZERO {
        if shift {
            cam.pan(d, size.y);
        } else if ctrl {
            cam.zoom_drag(d.y);
        } else {
            cam.orbit(d);
        }
    }
    if response.hovered() {
        let (scroll, pinch) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
        if scroll != 0.0 {
            cam.zoom(scroll / 60.0);
        }
        if pinch != 1.0 {
            cam.zoom(pinch.ln() * 10.0);
        }
    }
}

/// Whether the pointer is busy navigating, so clicks and gizmo drags leave it alone.
fn navigating(ui: &egui::Ui) -> bool {
    ui.input(|i| i.pointer.middle_down() || (i.modifiers.alt && i.pointer.primary_down()))
}

/// Blender's navigation gizmo: the world axes as seen from the camera, in the top-right corner. Clicking a
/// ball snaps to the view from that side. Returns whether it took the click.
fn axis_widget(app: &mut App, ui: &egui::Ui, rect: egui::Rect, painter: &egui::Painter, t: &Tokens) -> bool {
    const RADIUS: f32 = 40.0;
    const BALL: f32 = 8.0;
    let center = Pos2::new(rect.max.x - RADIUS - 16.0, rect.min.y + RADIUS + 16.0);
    let hover = ui.input(|i| i.pointer.hover_pos()).filter(|p| p.distance(center) < RADIUS + BALL);
    if hover.is_some() {
        painter.circle_filled(center, RADIUS + BALL + 2.0, t.card.gamma_multiply(0.6));
    }
    let view_rot = app.camera.rotation.inverse();
    // Each ball: its axis, the view you get from that side, its colour, and whether it's the labelled
    // positive end.
    let mut balls = [
        (Vec3::X, View::Right, t.axis_x, "X"),
        (Vec3::Y, View::Back, t.axis_y, "Y"),
        (Vec3::Z, View::Top, t.axis_z, "Z"),
        (-Vec3::X, View::Left, t.axis_x, ""),
        (-Vec3::Y, View::Front, t.axis_y, ""),
        (-Vec3::Z, View::Bottom, t.axis_z, ""),
    ]
    .map(|(axis, view, color, label)| {
        let v = view_rot * axis;
        (Pos2::new(center.x + v.x * RADIUS, center.y - v.y * RADIUS), v.z, view, color, label)
    });
    // Draw back to front.
    balls.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut clicked = None;
    for (pos, _, view, color, label) in balls {
        let hovered = hover.is_some_and(|h| h.distance(pos) <= BALL + 1.0);
        if label.is_empty() {
            painter.circle(pos, BALL - 2.0, color.gamma_multiply(0.35), Stroke::new(1.5, color.gamma_multiply(0.8)));
        } else {
            painter.line_segment([center, pos], Stroke::new(2.0, color));
            painter.circle_filled(pos, BALL, color);
            painter.text(pos, egui::Align2::CENTER_CENTER, label, egui::FontId::proportional(10.0), t.viewport);
        }
        if hovered {
            painter.circle_stroke(pos, BALL + 1.5, Stroke::new(1.5, t.text));
            if ui.input(|i| i.pointer.primary_clicked()) {
                clicked = Some(view);
            }
        }
    }
    if let Some(view) = clicked {
        app.camera.set_view(view);
    }
    clicked.is_some() || hover.is_some() && ui.input(|i| i.pointer.primary_down())
}

fn draw_grid(painter: &egui::Painter, cam: &OrbitCamera, rect: egui::Rect, t: &Tokens) {
    let size = Vec2::new(rect.width(), rect.height());
    const HALF: i32 = 20;
    const STEP: f32 = 0.05;
    let extent = HALF as f32 * STEP;
    for i in -HALF..=HALF {
        let v = i as f32 * STEP;
        let color = if i == 0 {
            Color32::TRANSPARENT
        } else if i % 5 == 0 {
            t.grid_major
        } else {
            t.grid
        };
        for (a, b) in [
            (Vec3::new(v, -extent, 0.0), Vec3::new(v, extent, 0.0)),
            (Vec3::new(-extent, v, 0.0), Vec3::new(extent, v, 0.0)),
        ] {
            if let Some((a, b)) = cam.project_segment(a, b, size) {
                painter.line_segment([to_pos(rect, a), to_pos(rect, b)], Stroke::new(1.0, color));
            }
        }
    }
}

fn draw_axes(painter: &egui::Painter, cam: &OrbitCamera, rect: egui::Rect, t: &Tokens) {
    let size = Vec2::new(rect.width(), rect.height());
    for (axis, color) in [(Vec3::X, t.axis_x), (Vec3::Y, t.axis_y), (Vec3::Z, t.axis_z)] {
        let len = if axis == Vec3::Z { 0.1 } else { 1.0 };
        if let Some((a, b)) = cam.project_segment(Vec3::ZERO, axis * len, size) {
            painter.line_segment([to_pos(rect, a), to_pos(rect, b)], Stroke::new(1.5, color.gamma_multiply(0.8)));
        }
    }
}

/// Renders the first visible splat under everything else. Returns whether one was drawn.
fn draw_splat(app: &mut App, ctx: &egui::Context, rect: egui::Rect, painter: &egui::Painter, t: &Tokens) -> bool {
    let Some(gpu) = app.gpu.clone() else { return false };
    let splat = app.editor.scene().entities.iter().find_map(|e| match &e.kind {
        EntityKind::Splat(s) if e.visible => Some((e.id, s.path.clone(), e.transform)),
        _ => None,
    });
    let Some((splat_id, path, transform)) = splat else { return false };
    let mut events = Vec::new();
    let loading = app.splats.poll(&gpu, &path, &mut events);
    for event in events {
        match event {
            crate::splats::Event::Loaded { path, count } => {
                app.log(Severity::Info, format!("Loaded {} ({count} Gaussians)", path.display()));
                if let Some((center, radius)) = app.splats.world_bounds(&path, &transform) {
                    // The core is the densest part of the desk; back off enough to see what surrounds it.
                    app.camera.frame(center, radius * 2.5);
                }
            }
            crate::splats::Event::Failed { path, error } => {
                app.log(Severity::Error, format!("Couldn't load {}: {error}", path.display()))
            }
        }
    }
    if loading {
        ctx.request_repaint_after(std::time::Duration::from_millis(100));
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "Loading splat…",
            egui::FontId::proportional(14.0),
            t.text_dim,
        );
        return false;
    }
    let volumes = app.editor.scene().eraser_volumes(splat_id);
    app.splats.apply_erasers(&gpu, &path, &volumes);
    let ppp = ctx.pixels_per_point();
    let size = glam::UVec2::new((rect.width() * ppp).round() as u32, (rect.height() * ppp).round() as u32);
    let Some(texture) = app.splats.draw(&gpu, &path, &app.camera, &transform, size) else { return false };
    let uv = egui::Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
    painter.image(texture, rect, uv, Color32::WHITE);
    true
}

/// Lays the robot's shaded meshes over the splat.
fn draw_meshes(app: &mut App, ctx: &egui::Context, rect: egui::Rect, painter: &egui::Painter) {
    let Some(gpu) = app.gpu.clone() else { return };
    let ppp = ctx.pixels_per_point();
    let size = glam::UVec2::new((rect.width() * ppp).round() as u32, (rect.height() * ppp).round() as u32);
    if let Some(texture) = app.physics.draw(&gpu, app.editor.scene(), &app.camera, size) {
        let uv = egui::Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
        painter.image(texture, rect, uv, Color32::WHITE);
    }
}

/// A generate run's episodes side by side (see [`crate::live`]), each labelled with its seed in the colour of
/// how it ended.
fn draw_live(app: &mut App, ctx: &egui::Context, rect: egui::Rect, painter: &egui::Painter, t: &Tokens) {
    let Some(gpu) = app.gpu.clone() else { return };
    let ppp = ctx.pixels_per_point();
    let size = glam::UVec2::new((rect.width() * ppp).round() as u32, (rect.height() * ppp).round() as u32);
    if let Some(texture) = app.live.draw(&gpu, &app.camera, size) {
        let uv = egui::Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
        painter.image(texture, rect, uv, Color32::WHITE);
    }
    let view = Vec2::new(rect.width(), rect.height());
    for state in app.live.grid.states() {
        // Just behind the robot's base, where the label doesn't cover the desk.
        let anchor = app.live.grid.origin(state.slot) + glam::Vec3::new(-0.08, 0.0, 0.0);
        let Some(p) = app.camera.project(anchor, view) else { continue };
        let colour = match state.success {
            Some(true) => t.success,
            Some(false) => t.danger,
            None => t.text_dim,
        };
        painter.text(
            to_pos(rect, p),
            egui::Align2::CENTER_CENTER,
            format!("seed {}", state.seed),
            egui::FontId::proportional(12.0),
            colour,
        );
    }
}

/// Each camera's view, small, along the bottom right of the viewport: the splat from the camera's pose with
/// the robot drawn over it. See [`crate::tiles`].
fn draw_tiles(app: &mut App, ctx: &egui::Context, rect: egui::Rect, painter: &egui::Painter, t: &Tokens) {
    let Some(gpu) = app.gpu.clone() else { return };
    let scene = app.editor.scene().clone();
    app.tiles.retain(&gpu, |id| scene.get(id).is_some_and(|e| matches!(e.kind, EntityKind::Camera(_))));
    if !app.tiles.shown {
        return;
    }
    const HEIGHT: f32 = 132.0;
    const GAP: f32 = 10.0;
    let ppp = ctx.pixels_per_point();
    let splat = scene.entities.iter().find_map(|e| match &e.kind {
        EntityKind::Splat(s) if e.visible => Some((s.path.clone(), e.transform)),
        _ => None,
    });
    let clear = {
        let [r, g, b, _] = t.viewport.to_array();
        [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, 1.0]
    };
    let mut right = rect.max.x - GAP;
    let bottom = rect.max.y - 30.0;
    for e in scene.entities.iter().filter(|e| e.visible) {
        let EntityKind::Camera(cam) = &e.kind else { continue };
        let width = HEIGHT * cam.aspect();
        if right - width < rect.min.x + GAP {
            break;
        }
        let tile = egui::Rect::from_min_max(Pos2::new(right - width, bottom - HEIGHT), Pos2::new(right, bottom));
        right -= width + GAP;

        let pose = world_matrix(&app.physics, &scene, e);
        let view = OrbitCamera::from_pose(pose, cam.fov_y_deg.to_radians());
        let size = glam::UVec2::new((width * ppp).round() as u32, (HEIGHT * ppp).round() as u32);
        let (target, texture) = app.tiles.slot(&gpu, e.id, size);
        let drew_splat =
            splat.as_ref().is_some_and(|(path, transform)| app.splats.draw_into(&gpu, path, &view, transform, target));
        app.physics.draw_over(&gpu, &scene, &view, target, (!drew_splat).then_some(clear));

        // The splat pass leaves partial alpha where it's faint; back the tile so the viewport doesn't show
        // through, matching the worker's renders over black.
        painter.rect_filled(tile, 4.0, Color32::BLACK);
        let uv = egui::Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
        painter.image(texture, tile, uv, Color32::WHITE);
        let selected = app.selection == Some(e.id);
        let stroke = if selected { Stroke::new(2.0, t.accent) } else { Stroke::new(1.0, t.card_border) };
        painter.rect_stroke(tile, 4.0, stroke, egui::StrokeKind::Outside);
        painter.text(
            tile.left_top() + egui::vec2(6.0, 4.0),
            egui::Align2::LEFT_TOP,
            &e.name,
            egui::FontId::proportional(11.0),
            Color32::WHITE,
        );
    }
}

/// The world point under the cursor for the ruler and level tools: the nearest of the splat surface and the
/// visible collider surfaces, else the desk plane `z = 0`.
pub fn surface_point(app: &App, camera: &OrbitCamera, px: Vec2, size: Vec2) -> Option<Vec3> {
    let ray = camera.ray(px, size);
    let scene = app.editor.scene();
    // Accept splat Gaussians within about 6 pixels of the cursor.
    let cone = 6.0 * 2.0 * (camera.fov_y * 0.5).tan() / size.y;
    let hits = scene.entities.iter().filter(|e| e.visible).filter_map(|e| match &e.kind {
        EntityKind::Collider(c) => {
            ray_hit_shape(&ray, &c.shape, world_matrix(&app.physics, scene, e)).map(|d| point_at(&ray, d))
        }
        EntityKind::Splat(s) => app.splats.pick(&s.path, &e.transform, &ray, cone),
        _ => None,
    });
    hits.min_by(|a, b| a.distance_squared(ray.origin).total_cmp(&b.distance_squared(ray.origin)))
        .or_else(|| ray.hit_plane(Vec3::ZERO, Vec3::Z))
}

/// Shows the transform gizmo on the selection and applies drags. Returns whether the gizmo took the pointer.
fn gizmo(app: &mut App, ui: &mut egui::Ui, rect: egui::Rect) -> bool {
    let kind = match app.tool {
        Tool::Move => GizmoModeKind::Translate,
        Tool::Rotate => GizmoModeKind::Rotate,
        Tool::Scale => GizmoModeKind::Scale,
        _ => {
            app.drag = None;
            return false;
        }
    };
    let Some(entity) = app.selection.and_then(|id| app.editor.scene().get(id)).cloned() else { return false };
    let scalable = matches!(
        entity.kind,
        EntityKind::Collider(_) | EntityKind::Eraser(_) | EntityKind::Splat(_) | EntityKind::Mesh(_)
    );
    // Erasers are stored in their splat's frame; the gizmo works on their world pose.
    let splat_of_eraser = match &entity.kind {
        EntityKind::Eraser(r) => app.editor.scene().get(r.target).map(|s| s.transform),
        _ => None,
    };
    let link_mounted = matches!(&entity.kind, EntityKind::Camera(c) if matches!(c.mount, Mount::Link { .. }));
    if matches!(entity.kind, EntityKind::Ruler(_)) || link_mounted || (kind == GizmoModeKind::Scale && !scalable) {
        return false;
    }

    let size = Vec2::new(rect.width(), rect.height());
    let modes = GizmoMode::all_from_kind(kind);
    app.gizmo.update_config(GizmoConfig {
        view_matrix: app.camera.view().as_dmat4().into(),
        projection_matrix: app.camera.projection(size.x / size.y).as_dmat4().into(),
        viewport: rect,
        modes,
        orientation: if kind == GizmoModeKind::Scale { GizmoOrientation::Local } else { GizmoOrientation::Global },
        ..*app.gizmo.config()
    });
    let world_pose = splat_of_eraser.map(|splat| {
        let (_, rotation, translation) =
            Eraser::world_matrix(&splat, &entity.transform).to_scale_rotation_translation();
        s2t_scene::Transform { translation, rotation, scale: Vec3::ONE }
    });
    let tr = world_pose.as_ref().unwrap_or(&entity.transform);
    let scale =
        if matches!(entity.kind, EntityKind::Collider(_) | EntityKind::Eraser(_)) { Vec3::ONE } else { tr.scale };
    let target = transform_gizmo_egui::math::Transform::from_scale_rotation_translation(
        scale.as_dvec3(),
        tr.rotation.as_dquat(),
        tr.translation.as_dvec3(),
    );
    let Some((result, transforms)) = app.gizmo.interact(ui, &[target]) else {
        if !ui.input(|i| i.pointer.primary_down()) {
            app.drag = None;
        }
        return app.gizmo.is_focused();
    };
    let new = transforms[0];
    let start = match &app.drag {
        Some(d) if d.entity == entity.id => d.start.clone(),
        _ => {
            app.drag = Some(Drag { entity: entity.id, start: entity.clone() });
            entity.clone()
        }
    };
    let first = app.drag.as_ref().map(|d| d.start == entity).unwrap_or(true) && start == entity;
    let mut next = entity.clone();
    next.transform.translation = glam::DVec3::from(new.translation).as_vec3();
    next.transform.rotation = glam::DQuat::from(new.rotation).as_quat().normalize();
    if let Some(splat) = splat_of_eraser {
        next.transform = Eraser::pose_from_world(&splat, next.transform.translation, next.transform.rotation);
    }
    if let GizmoResult::Scale { total } = result {
        let total = glam::DVec3::from(total).as_vec3();
        match (&mut next.kind, &start.kind) {
            (EntityKind::Collider(c), EntityKind::Collider(c0)) => c.shape = c0.shape.scaled(total),
            (EntityKind::Eraser(r), EntityKind::Eraser(r0)) => r.shape = r0.shape.scaled(total),
            _ => {
                // Splats and meshes keep a uniform scale: follow the axis dragged furthest.
                let k = [total.x, total.y, total.z]
                    .into_iter()
                    .max_by(|a, b| (a.ln().abs()).total_cmp(&b.ln().abs()))
                    .unwrap_or(1.0);
                next.transform.scale = start.transform.scale * k;
            }
        }
    }
    let mode = if first { Coalesce::Restart } else { Coalesce::Continue };
    let id = entity.id;
    let label = match kind {
        GizmoModeKind::Translate => "Move",
        GizmoModeKind::Rotate => "Rotate",
        _ => "Scale",
    };
    app.editor.edit_coalescing(&format!("gizmo:{id}"), mode, &format!("{label} {}", entity.name), |s| {
        if let Some(slot) = s.get_mut(id) {
            *slot = next;
        }
    });
    true
}

fn overlay(app: &mut App, ui: &mut egui::Ui, rect: egui::Rect, t: &Tokens) {
    ui.painter_at(rect).text(
        rect.left_bottom() + egui::vec2(12.0, -10.0),
        egui::Align2::LEFT_BOTTOM,
        "Middle-drag orbit · Shift pan · Ctrl zoom · Alt+left for touchpads · 1 3 7 views (Ctrl: opposite) · 9 flip · . frame · Home all",
        egui::FontId::proportional(10.5),
        t.text_faint,
    );
    let hint = match app.tool {
        Tool::Ruler => Some(match app.tool_points.len() {
            0 => "Ruler: click the first end of something you can measure".to_string(),
            _ => "Ruler: click the other end (Esc cancels)".to_string(),
        }),
        Tool::Level => Some(format!("Level: click 3+ points on the desk top ({} so far)", app.tool_points.len())),
        Tool::PlaceRobot => Some(
            match app.tool_points.len() {
                0 => "Place robot: click a desk corner",
                1 => "Place robot: click further along one edge from that corner",
                2 => "Place robot: click anywhere on the desk (which side is inside)",
                _ => "Place robot: type the base's offsets from that corner and edge",
            }
            .to_string(),
        ),
        _ => None,
    };
    let Some(hint) = hint else { return };
    let area = egui::Area::new(egui::Id::new("viewport-hint"))
        .fixed_pos(rect.min + egui::vec2(12.0, 12.0))
        .order(egui::Order::Foreground);
    area.show(ui.ctx(), |ui| {
        egui::Frame::new()
            .fill(t.card)
            .stroke(Stroke::new(1.0, t.card_border))
            .corner_radius(t.radius)
            .inner_margin(egui::Margin::symmetric(10, 8))
            .show(ui, |ui| {
                ui.label(hint);
                if app.tool == Tool::PlaceRobot && app.tool_points.len() == 3 {
                    let [along, inward, yaw] = &mut app.placement;
                    egui::Grid::new("placement").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
                        ui.label("Along the edge");
                        ui.add(egui::DragValue::new(along).speed(1.0).range(-5000.0..=5000.0).suffix(" mm"));
                        ui.end_row();
                        ui.label("In from the edge");
                        ui.add(egui::DragValue::new(inward).speed(1.0).range(-5000.0..=5000.0).suffix(" mm"));
                        ui.end_row();
                        ui.label("Heading");
                        ui.add(egui::DragValue::new(yaw).speed(0.5).range(-180.0..=180.0).suffix("°"));
                        ui.end_row();
                    });
                    if ui.button("Place robot here").clicked() {
                        actions::apply_placement(app);
                    }
                }
                if app.tool == Tool::Level && app.tool_points.len() >= 3 {
                    ui.horizontal(|ui| {
                        if ui.button("Level").clicked() {
                            actions::apply_level(app, false);
                        }
                        if ui.button("Level + desk collider").clicked() {
                            actions::apply_level(app, true);
                        }
                    });
                }
            });
    });
}
