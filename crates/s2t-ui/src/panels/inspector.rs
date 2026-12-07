//! The inspector: the selected entity's name, placement and kind-specific settings. Widgets edit a copy of
//! the entity, and any difference is committed as one undoable edit (a whole slider drag coalesces).

use crate::app::App;
use crate::commands::actions;
use crate::ui::theme::Tokens;
use glam::{EulerRot, Quat, Vec3};
use s2t_scene::{Coalesce, Entity, EntityKind, EraseMode, MeshCollision, Motion, Mount, Shape, solve_scale};

/// Draws the inspector.
pub fn show(app: &mut App, ui: &mut egui::Ui) {
    let t = Tokens::get(ui.ctx());
    let Some(original) = app.selection.and_then(|id| app.editor.scene().get(id)).cloned() else {
        ui.label(egui::RichText::new("Select something in the viewport or outliner.").color(t.text_faint));
        return;
    };
    let mut e = original.clone();

    super::heading(ui, e.kind.label());
    ui.add(egui::TextEdit::singleline(&mut e.name).desired_width(f32::INFINITY));
    if let EntityKind::Camera(_) = e.kind
        && !s2t_scene::Camera::valid_key(&e.name)
    {
        ui.label(
            egui::RichText::new("Camera names are LeRobot keys: lowercase letters, digits and _.")
                .color(t.warning)
                .small(),
        );
    }
    ui.add_space(8.0);

    // Rulers and erasers live in their splat's frame; they're placed by clicking and with the gizmo.
    if !matches!(e.kind, EntityKind::Ruler(_) | EntityKind::Eraser(_)) {
        super::heading(ui, "Transform");
        transform_ui(ui, &mut e);
        ui.add_space(8.0);
    }

    // A button that rescales a splat runs after this edit is committed, so the new ruler length counts.
    let mut rescale = None;
    match &mut e.kind {
        EntityKind::Collider(c) => {
            super::heading(ui, "Collision shape");
            shape_ui(ui, &mut c.shape);
            ui.add_space(8.0);
            super::heading(ui, "Physics");
            let mut dynamic = c.is_dynamic();
            ui.horizontal(|ui| {
                ui.selectable_value(&mut dynamic, false, "Static");
                ui.selectable_value(&mut dynamic, true, "Dynamic");
            });
            match (dynamic, c.motion) {
                (true, Motion::Static) => c.motion = Motion::Dynamic { mass_kg: 0.05 },
                (false, Motion::Dynamic { .. }) => c.motion = Motion::Static,
                _ => {}
            }
            if let Motion::Dynamic { mass_kg } = &mut c.motion {
                row(ui, "Mass", |ui| {
                    ui.add(egui::DragValue::new(mass_kg).speed(0.005).range(0.001..=50.0).suffix(" kg"))
                });
            }
            row(ui, "Friction", |ui| ui.add(egui::DragValue::new(&mut c.friction).speed(0.01).range(0.0..=3.0)));
            row(ui, "Colour", |ui| ui.color_edit_button_rgba_unmultiplied(&mut c.rgba));
        }
        EntityKind::Eraser(r) => {
            super::heading(ui, "Splat eraser");
            let splat = app.editor.scene().get(r.target).cloned();
            match &splat {
                Some(s) => ui.label(egui::RichText::new(format!("On “{}”", s.name)).small().color(t.text_dim)),
                None => ui.label(egui::RichText::new("Its splat is gone.").small().color(t.danger)),
            };
            ui.horizontal(|ui| {
                ui.selectable_value(&mut r.mode, EraseMode::Erase, EraseMode::Erase.label());
                ui.selectable_value(&mut r.mode, EraseMode::Keep, EraseMode::Keep.label());
            });
            if let Some(s) = &splat {
                let before = r.shape_in_metres(&s.transform);
                let mut shape = before;
                shape_ui(ui, &mut shape);
                if shape != before {
                    r.set_shape_in_metres(shape, &s.transform);
                }
                if let EntityKind::Splat(file) = &s.kind
                    && let (Some(hidden), Some(total)) =
                        (app.splats.hidden_count(&file.path), app.splats.count(&file.path))
                {
                    let text = format!("All erasers on this splat hide {hidden} of {total} Gaussians");
                    ui.label(egui::RichText::new(text).small().color(t.text_dim));
                }
            }
            ui.label(
                egui::RichText::new("Move, rotate and scale it with W, E and R. The worker leaves hidden Gaussians out of dataset renders too.")
                    .small()
                    .color(t.text_faint),
            );
        }
        EntityKind::Camera(cam) => {
            super::heading(ui, "Camera");
            row(ui, "Field of view", |ui| {
                ui.add(egui::DragValue::new(&mut cam.fov_y_deg).speed(0.2).range(10.0..=150.0).suffix("°"))
            });
            row(ui, "Resolution", |ui| {
                ui.add(egui::DragValue::new(&mut cam.width).range(32..=4096));
                ui.label("×");
                ui.add(egui::DragValue::new(&mut cam.height).range(32..=4096))
            });
            let mounted = match &cam.mount {
                Mount::World => "World".to_string(),
                Mount::Link { body } => format!("Robot link “{body}”"),
            };
            row(ui, "Mount", |ui| ui.label(mounted));
        }
        EntityKind::Splat(splat) => {
            super::heading(ui, "Splat");
            ui.label(egui::RichText::new(splat.path.display().to_string()).small().color(t.text_dim));
            match (app.splats.count(&splat.path), app.splats.error(&splat.path)) {
                (Some(n), _) => ui.label(egui::RichText::new(format!("{n} Gaussians")).small().color(t.text_dim)),
                (_, Some(e)) => ui.label(egui::RichText::new(e).small().color(t.danger)),
                _ => ui.label(egui::RichText::new("Loading…").small().color(t.text_dim)),
            };
            let mut snap_mm = splat.surface_snap_m * 1000.0;
            row(ui, "Surface snap", |ui| ui.add(egui::DragValue::new(&mut snap_mm).speed(0.5).range(0.0..=200.0).suffix(" mm")))
                .on_hover_text("Dataset renders treat splat pixels this close to a static collider as that surface. Raise it for foggy scans of plain desks; keep it small so real clutter still hides simulated objects.");
            splat.surface_snap_m = snap_mm / 1000.0;
            ui.add_space(6.0);
            super::heading(ui, "Metric scale");
            let id = e.id;
            match solve_scale(app.editor.scene().rulers_for(id)) {
                Ok(fit) => {
                    ui.label(format!("Rulers agree on a scale of {:.4}", fit.scale));
                    for (i, r) in fit.residuals_m.iter().enumerate() {
                        let color = if r.abs() > 0.01 { t.warning } else { t.text_dim };
                        ui.label(
                            egui::RichText::new(format!("  ruler {}: {:+.1} mm", i + 1, r * 1000.0))
                                .color(color)
                                .small(),
                        );
                    }
                    if ui.button("Apply scale").clicked() {
                        rescale = Some(id);
                    }
                }
                Err(_) => {
                    ui.label(egui::RichText::new("Use the Ruler tool (M): click two points you can measure on your desk, then type the real distance.").color(t.text_dim));
                }
            }
        }
        EntityKind::Ruler(r) => {
            super::heading(ui, "Reference ruler");
            let scale = app.editor.scene().get(r.target).map(|s| s.transform.scale.x).unwrap_or(1.0);
            let measured = r.local_length() * scale;
            row(ui, "Measures now", |ui| ui.label(format!("{:.1} mm", measured * 1000.0)));
            let mut known = r.real_length_m.is_some();
            let mut mm = r.real_length_m.unwrap_or(measured) * 1000.0;
            row(ui, "Real length", |ui| {
                ui.checkbox(&mut known, "");
                ui.add_enabled(known, egui::DragValue::new(&mut mm).speed(0.5).range(0.1..=10_000.0).suffix(" mm"))
            });
            r.real_length_m = known.then_some(mm / 1000.0);
            let target = r.target;
            if r.real_length_m.is_some() && ui.button("Apply scale to splat").clicked() {
                rescale = Some(target);
            }
        }
        EntityKind::Robot(robot) => {
            super::heading(ui, "Robot");
            row(ui, "Model", |ui| ui.label(robot.model.label()));
            ui.label(
                egui::RichText::new(
                    "Its base is the world origin for datasets; place it where the real base sits on the desk.",
                )
                .color(t.text_dim)
                .small(),
            );
            ui.add_space(8.0);
            super::heading(ui, "Joints");
            match &mut app.physics.running {
                Some(sim) => {
                    for (i, (name, [lo, hi])) in sim.actuators().into_iter().enumerate() {
                        let mut deg = sim.controls()[i].to_degrees();
                        let slider = egui::Slider::new(&mut deg, lo.to_degrees()..=hi.to_degrees()).suffix("°");
                        if row(ui, &name, |ui| ui.add(slider)).changed() {
                            sim.set_control(i, deg.to_radians());
                        }
                    }
                }
                None => {
                    ui.label(
                        egui::RichText::new("Press Play (Space) to drive the joints in the simulation.")
                            .color(t.text_dim)
                            .small(),
                    );
                }
            }
        }
        EntityKind::Mesh(mesh) => {
            super::heading(ui, "Mesh");
            ui.label(egui::RichText::new(mesh.path.display().to_string()).small().color(t.text_dim));
            row(ui, "Collision", |ui| {
                egui::ComboBox::from_id_salt("mesh-collision")
                    .selected_text(format!("{:?}", mesh.collision))
                    .show_ui(ui, |ui| {
                        for c in [MeshCollision::None, MeshCollision::ConvexHull, MeshCollision::Decomposed] {
                            ui.selectable_value(&mut mesh.collision, c, format!("{c:?}"));
                        }
                    })
                    .response
            });
        }
    }

    if e != original {
        let dragging = ui.input(|i| i.pointer.any_down());
        let mode = if dragging { Coalesce::Continue } else { Coalesce::Restart };
        let id = e.id;
        app.editor.edit_coalescing(&format!("inspector:{id}"), mode, &format!("Edit {}", original.name), |s| {
            if let Some(slot) = s.get_mut(id) {
                *slot = e;
            }
        });
    }
    if let Some(target) = rescale {
        let _ = actions::apply_ruler_scale(app, target);
    }
}

fn row<R>(ui: &mut egui::Ui, label: &str, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    let t = Tokens::get(ui.ctx());
    ui.horizontal(|ui| {
        ui.add_sized([90.0, 20.0], egui::Label::new(egui::RichText::new(label).color(t.text_dim)).truncate());
        add(ui)
    })
    .inner
}

fn vec3_row(ui: &mut egui::Ui, label: &str, v: &mut Vec3, speed: f32, suffix: &str) {
    let t = Tokens::get(ui.ctx());
    row(ui, label, |ui| {
        for (value, color) in [(&mut v.x, t.axis_x), (&mut v.y, t.axis_y), (&mut v.z, t.axis_z)] {
            ui.scope(|ui| {
                ui.visuals_mut().widgets.inactive.bg_stroke = egui::Stroke::new(1.0, color.gamma_multiply(0.6));
                ui.add(egui::DragValue::new(value).speed(speed).max_decimals(4).suffix(suffix));
            });
        }
    });
}

fn transform_ui(ui: &mut egui::Ui, e: &mut Entity) {
    let tr = &mut e.transform;
    vec3_row(ui, "Position", &mut tr.translation, 0.002, " m");
    let (x, y, z) = tr.rotation.to_euler(EulerRot::XYZ);
    let mut deg = Vec3::new(x, y, z) * (180.0 / std::f32::consts::PI);
    let before = deg;
    vec3_row(ui, "Rotation", &mut deg, 0.5, "°");
    if deg != before {
        let r = deg * (std::f32::consts::PI / 180.0);
        tr.rotation = Quat::from_euler(EulerRot::XYZ, r.x, r.y, r.z);
    }
    if let EntityKind::Splat(_) | EntityKind::Mesh(_) = e.kind {
        let mut s = tr.scale.x;
        row(ui, "Scale", |ui| ui.add(egui::DragValue::new(&mut s).speed(0.001).range(1e-4..=1e4).max_decimals(5)));
        tr.scale = Vec3::splat(s);
    }
}

fn shape_ui(ui: &mut egui::Ui, shape: &mut Shape) {
    fn mm(v: &mut f32) -> egui::DragValue<'_> {
        egui::DragValue::new(v).speed(0.0005).range(0.0005..=10.0).max_decimals(4).suffix(" m")
    }
    match shape {
        Shape::Box { half_extents } => {
            let mut size = *half_extents * 2.0;
            vec3_row(ui, "Size", &mut size, 0.001, " m");
            *half_extents = size.max(Vec3::splat(0.0005)) * 0.5;
        }
        Shape::Sphere { radius } => {
            row(ui, "Radius", |ui| ui.add(mm(radius)));
        }
        Shape::Capsule { radius, half_length } | Shape::Cylinder { radius, half_length } => {
            row(ui, "Radius", |ui| ui.add(mm(radius)));
            let mut length = *half_length * 2.0;
            row(ui, "Length", |ui| ui.add(mm(&mut length)));
            *half_length = length * 0.5;
        }
        Shape::Plane { half_size } => {
            let mut size = *half_size * 2.0;
            row(ui, "Size", |ui| {
                ui.add(egui::DragValue::new(&mut size.x).speed(0.002).range(0.0..=100.0).suffix(" m"));
                ui.add(egui::DragValue::new(&mut size.y).speed(0.002).range(0.0..=100.0).suffix(" m"))
            });
            ui.label(egui::RichText::new("0 × 0 is an infinite plane.").small());
            *half_size = size * 0.5;
        }
    }
}
