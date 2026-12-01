//! The Jobs tab: start a demonstration run, and follow every run's progress (newest first).

use crate::app::App;
use crate::commands::{Command, actions};
use crate::ui::theme::{self, Tokens};
use s2t_jobs::Outcome;

/// Draws the tab.
pub fn show(app: &mut App, ui: &mut egui::Ui) {
    let t = Tokens::get(ui.ctx());
    ui.horizontal(|ui| {
        let busy = app.jobs.busy();
        let button = egui::Button::new((theme::icon(Command::GenerateDemos.icon()), "Generate…"));
        let hint = "Pick a task spec (.toml) and record that many successful episodes as a LeRobot dataset";
        if ui.add_enabled(!busy, button).on_hover_text(hint).clicked() {
            actions::run(app, ui.ctx(), Command::GenerateDemos, "jobs tab");
        }
        ui.add_enabled(!busy, egui::DragValue::new(&mut app.jobs.episodes).range(1..=10_000).suffix(" episodes"));
        if busy {
            let cancel = egui::Button::new((theme::icon(Command::CancelJob.icon()), "Cancel"));
            if ui.add(cancel).clicked() {
                actions::run(app, ui.ctx(), Command::CancelJob, "jobs tab");
            }
        }
    });
    if app.jobs.runs.is_empty() {
        let note = "Runs use the scene as it is when they start, with the task's scripted expert in MuJoCo, \
                    rendered as the Policy View shows.";
        ui.label(egui::RichText::new(note).color(t.text_dim).small());
        return;
    }
    ui.add_space(6.0);
    egui::ScrollArea::vertical().auto_shrink([false, true]).show(ui, |ui| {
        for run in app.jobs.runs.iter().rev() {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(&run.title).font(theme::semibold(12.5)));
                let (status, color) = match &run.outcome {
                    None => ("running", t.accent),
                    Some(Outcome::Succeeded) => ("done", t.success),
                    Some(Outcome::Cancelled) => ("cancelled", t.text_dim),
                    Some(Outcome::Failed(_)) => ("failed", t.danger),
                };
                ui.label(egui::RichText::new(status).color(color).small());
                let rate = if run.attempts > 0 { 100.0 * run.kept as f32 / run.attempts as f32 } else { 0.0 };
                let detail = format!("{} tried, {rate:.0}% succeeded, {:.0} s", run.attempts, run.seconds);
                ui.label(egui::RichText::new(detail).color(t.text_dim).small());
            });
            let fraction = run.kept as f32 / run.target.max(1) as f32;
            ui.add(egui::ProgressBar::new(fraction).text(format!("{} / {} episodes", run.kept, run.target)));
            if !run.last.is_empty() && run.outcome.is_none() {
                ui.label(egui::RichText::new(format!("“{}”", run.last)).color(t.text_dim).small().italics());
            }
            if let Some(Outcome::Failed(e)) = &run.outcome {
                ui.label(egui::RichText::new(e).color(t.danger).small().monospace());
            }
            ui.label(egui::RichText::new(run.dataset.display().to_string()).color(t.text_dim).small().monospace());
            ui.add_space(8.0);
        }
    });
}
