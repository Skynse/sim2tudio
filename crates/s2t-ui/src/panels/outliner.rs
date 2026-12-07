//! The outliner: every entity in the scene, click to select, eye to hide.

use crate::app::App;
use crate::ui::theme::{self, Tokens};
use egui_phosphor::regular as icon;
use s2t_scene::EntityKind;

fn glyph(kind: &EntityKind) -> &'static str {
    match kind {
        EntityKind::Splat(_) => icon::SPARKLE,
        EntityKind::Mesh(_) => icon::CUBE_TRANSPARENT,
        EntityKind::Collider(c) => match c.shape {
            s2t_scene::Shape::Box { .. } => icon::CUBE,
            s2t_scene::Shape::Sphere { .. } => icon::SPHERE,
            s2t_scene::Shape::Capsule { .. } => icon::PILL,
            s2t_scene::Shape::Cylinder { .. } => icon::CYLINDER,
            s2t_scene::Shape::Plane { .. } => icon::SQUARE,
        },
        EntityKind::Robot(_) => icon::ROBOT,
        EntityKind::Camera(_) => icon::VIDEO_CAMERA,
        EntityKind::Ruler(_) => icon::RULER,
        EntityKind::Eraser(_) => icon::ERASER,
    }
}

/// Draws the outliner.
pub fn show(app: &mut App, ui: &mut egui::Ui) {
    let t = Tokens::get(ui.ctx());
    super::heading(ui, &app.editor.scene().name.clone());
    ui.add_space(4.0);
    let rows: Vec<_> = app
        .editor
        .scene()
        .entities
        .iter()
        .map(|e| (e.id, e.name.clone(), glyph(&e.kind), e.visible, e.kind.label(), kind_tint(&e.kind, &t)))
        .collect();
    for (id, name, glyph, visible, label, tint) in rows {
        let selected = app.selection == Some(id);
        ui.horizontal(|ui| {
            let width = ui.available_width() - 26.0;
            let color = if visible { t.text } else { t.text_faint };
            let text = (theme::icon(glyph).color(color), egui::RichText::new(name).color(color));
            let row = ui.add(
                // An empty right side grows to fill the row, which keeps the icon and name on the left.
                egui::Button::selectable(selected, text)
                    .right_text(())
                    .min_size(egui::vec2(width, 24.0))
                    .frame_when_inactive(false),
            );
            let row = row.on_hover_text(label);
            if row.clicked() {
                app.selection = Some(id);
            }
            let eye = if visible { icon::EYE } else { icon::EYE_SLASH };
            if ui
                .add(egui::Button::new(theme::icon(eye).color(if visible { tint } else { t.text_faint })).frame(false))
                .on_hover_text("Show or hide in the viewport")
                .clicked()
            {
                app.editor.edit(if visible { "Hide" } else { "Show" }, |s| {
                    if let Some(e) = s.get_mut(id) {
                        e.visible = !visible;
                    }
                });
            }
        });
    }
}

/// The overlay colour the viewport uses for this kind of entity.
pub fn kind_tint(kind: &EntityKind, t: &Tokens) -> egui::Color32 {
    match kind {
        EntityKind::Collider(c) if c.is_dynamic() => t.collider_dynamic,
        EntityKind::Collider(_) => t.collider_static,
        EntityKind::Camera(_) => t.camera,
        EntityKind::Ruler(_) => t.ruler,
        EntityKind::Eraser(_) => t.eraser,
        _ => t.text_dim,
    }
}
