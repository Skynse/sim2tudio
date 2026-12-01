//! The Policy View tab: the worker's composited camera images, side by side at their aspect ratio.

use crate::app::App;
use crate::commands::{Command, actions};
use crate::ui::theme::{self, Tokens};

/// Draws the tab.
pub fn show(app: &mut App, ui: &mut egui::Ui) {
    let t = Tokens::get(ui.ctx());
    ui.horizontal(|ui| {
        let busy = app.policy.busy();
        let label = if busy { "Rendering…" } else { "Render" };
        let button = egui::Button::new((theme::icon(Command::RenderPolicyView.icon()), label));
        if ui.add_enabled(!busy, button).on_hover_text("Render every camera with the worker (P)").clicked() {
            actions::run(app, ui.ctx(), Command::RenderPolicyView, "policy tab");
        }
        if busy {
            ui.spinner();
        }
        let note = match (&app.physics.running, app.policy.took) {
            (Some(_), _) => "Renders the running simulation's current state.".to_string(),
            (None, Some(s)) => format!("Last render took {s:.1} s. Renders the scene's initial state."),
            (None, None) => "MuJoCo composited over the splat by depth: what datasets will contain.".to_string(),
        };
        ui.label(egui::RichText::new(note).color(t.text_dim).small());
    });
    if let Some(e) = &app.policy.error {
        ui.label(egui::RichText::new(e).color(t.danger).small().monospace());
    }
    ui.add_space(6.0);
    let images = &app.policy.images;
    if images.is_empty() {
        return;
    }
    let gap = 8.0;
    let avail = ui.available_size();
    let total_aspect: f32 = images.iter().map(|(_, tex)| tex.aspect_ratio()).sum();
    let height = ((avail.x - gap * images.len() as f32) / total_aspect).min(avail.y - 20.0).max(40.0);
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        for (name, texture) in images {
            ui.vertical(|ui| {
                ui.label(egui::RichText::new(name).color(t.text_dim).small());
                ui.add(
                    egui::Image::new((texture.id(), egui::vec2(height * texture.aspect_ratio(), height)))
                        .corner_radius(4.0),
                );
            });
        }
    });
}
