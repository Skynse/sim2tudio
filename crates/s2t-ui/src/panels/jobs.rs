//! The Jobs tab: start a run (generate demonstrations, train a policy, evaluate it), follow every run's
//! progress, newest first, and look back at the results already on disk: datasets, training runs with their
//! loss curves, and evaluations with a video per episode. Training runs plot their loss.

use crate::app::App;
use crate::app::Severity;
use crate::commands::{Command, actions};
use crate::jobs::{Kind, Run};
use crate::ui::theme::{self, Tokens};
use s2t_jobs::{Outcome, Results};
use std::path::{Path, PathBuf};

/// Draws the tab.
pub fn show(app: &mut App, ui: &mut egui::Ui) {
    let t = Tokens::get(ui.ctx());
    let busy = app.jobs.busy();
    ui.horizontal_wrapped(|ui| {
        let start = |ui: &mut egui::Ui, app: &mut App, command: Command, label: &str, hint: &str| {
            let button = egui::Button::new((theme::icon(command.icon()), label));
            if ui.add_enabled(!busy, button).on_hover_text(hint).clicked() {
                actions::run(app, ui.ctx(), command, "jobs tab");
            }
        };
        start(
            ui,
            app,
            Command::GenerateDemos,
            "Generate…",
            "Pick a task spec and record successful episodes as a LeRobot dataset",
        );
        ui.add_enabled(!busy, egui::DragValue::new(&mut app.jobs.episodes).range(1..=10_000).suffix(" episodes"));
        ui.separator();
        start(ui, app, Command::TrainPolicy, "Train…", "Pick a dataset and train a policy on it, locally");
        ui.add_enabled_ui(!busy, |ui| {
            egui::ComboBox::from_id_salt("policy-kind").selected_text(app.jobs.policy.as_str()).width(80.0).show_ui(
                ui,
                |ui| {
                    ui.selectable_value(&mut app.jobs.policy, "smolvla".to_string(), "smolvla")
                        .on_hover_text("Fine-tunes lerobot/smolvla_base; follows instructions");
                    ui.selectable_value(&mut app.jobs.policy, "act".to_string(), "act")
                        .on_hover_text("Trains from scratch; ignores instructions; quicker");
                    ui.selectable_value(&mut app.jobs.policy, "vda".to_string(), "vda").on_hover_text(
                        "Sees objects as 3D tokens around the gripper, so skills work anywhere on the desk; \
                         pick it before generating, which then records the tokens it trains on",
                    );
                },
            );
            ui.add(egui::DragValue::new(&mut app.jobs.steps).range(100..=1_000_000).speed(100).suffix(" steps"));
        });
        ui.separator();
        start(
            ui,
            app,
            Command::EvaluatePolicy,
            "Evaluate…",
            "Pick a trained run and a task; it runs in sim with new layouts",
        );
        ui.add_enabled(!busy, egui::DragValue::new(&mut app.jobs.eval_episodes).range(1..=1000).suffix(" episodes"));
        if busy {
            ui.separator();
            let cancel = egui::Button::new((theme::icon(Command::CancelJob.icon()), "Cancel"));
            if ui.add(cancel).clicked() {
                actions::run(app, ui.ctx(), Command::CancelJob, "jobs tab");
            }
        }
    });
    if app.jobs.runs.is_empty() && app.jobs.results.is_empty() {
        let note = "Generate and Evaluate use the scene as it is when they start, rendered as the Policy View \
                    shows. Train runs LeRobot on this machine's GPU; nothing is uploaded. Results beside the \
                    scene file are listed here; Show Results From Folder… lists another folder's.";
        ui.label(egui::RichText::new(note).color(t.text_dim).small());
    }
    let mut open = None;
    egui::ScrollArea::vertical().auto_shrink([false, true]).show(ui, |ui| {
        for (i, run) in app.jobs.runs.iter().enumerate().rev() {
            ui.add_space(6.0);
            show_run(ui, &t, i, run);
        }
        // A run still going is shown above; its folder isn't a result yet.
        let running: Vec<PathBuf> =
            app.jobs.runs.iter().filter(|r| r.outcome.is_none()).map(|r| r.output.clone()).collect();
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Results").font(theme::semibold(13.0)));
            for command in [Command::RefreshResults, Command::ShowResultsFrom] {
                let button = egui::Button::new(theme::icon(command.icon())).frame(false);
                if ui.add(button).on_hover_text(command.label()).clicked() {
                    actions::run(app, ui.ctx(), command, "jobs tab");
                }
            }
        });
        open = show_results(ui, &t, &app.jobs.results, &running);
    });
    if let Some(path) = open
        && let Err(e) = crate::jobs::open_path(&path)
    {
        app.log(Severity::Error, e);
    }
}

/// The name a result is listed by.
fn name(path: &Path) -> String {
    path.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_else(|| path.display().to_string())
}

/// A button that opens `path` (a folder or a video) in the desktop's default app.
fn open_button(ui: &mut egui::Ui, path: &Path, hint: &str, open: &mut Option<PathBuf>) {
    let button = egui::Button::new(theme::icon(egui_phosphor::regular::FOLDER_OPEN)).frame(false);
    if ui.add(button).on_hover_text(format!("{hint}\n{}", path.display())).clicked() {
        *open = Some(path.to_path_buf());
    }
}

/// Lists the results; returns a path to open if one was clicked.
fn show_results(ui: &mut egui::Ui, t: &Tokens, results: &Results, running: &[PathBuf]) -> Option<PathBuf> {
    let mut open = None;
    if results.is_empty() {
        ui.label(egui::RichText::new("None beside this scene yet.").color(t.text_dim).small());
        return None;
    }
    let dim = |s: String| egui::RichText::new(s).color(t.text_dim).small();

    let evals = &results.evals;
    egui::CollapsingHeader::new(format!("Evaluations ({})", evals.len())).default_open(true).show(ui, |ui| {
        for e in evals.iter().filter(|e| !running.contains(&e.path)) {
            ui.horizontal(|ui| {
                open_button(ui, &e.path, "Open the folder", &mut open);
                ui.label(egui::RichText::new(name(&e.path)).font(theme::semibold(12.5)));
                let n = e.episodes.len() as u32;
                let rate = if n > 0 { 100.0 * e.successes() as f32 / n as f32 } else { 0.0 };
                let mut detail = format!("{} / {n} succeeded ({rate:.0}%)", e.successes());
                if !e.complete() {
                    detail += ", stopped early";
                }
                if let Some(policy) = &e.policy {
                    detail += &format!(" · {}", short_policy(policy));
                }
                ui.label(dim(detail));
            });
            ui.horizontal_wrapped(|ui| {
                for ep in &e.episodes {
                    let (glyph, color) = if ep.success {
                        (egui_phosphor::regular::CHECK_CIRCLE, t.success)
                    } else {
                        (egui_phosphor::regular::X_CIRCLE, t.danger)
                    };
                    let label = (theme::icon(glyph).color(color), format!("{}", ep.index));
                    let hint = match &ep.instruction {
                        Some(i) => format!("Play episode {}: “{i}”", ep.index),
                        None => format!("Play episode {}", ep.index),
                    };
                    if ui.add(egui::Button::new(label).small()).on_hover_text(hint).clicked() {
                        open = Some(ep.video.clone());
                    }
                }
            });
            ui.add_space(4.0);
        }
    });

    let trainings = &results.trainings;
    egui::CollapsingHeader::new(format!("Training runs ({})", trainings.len())).default_open(true).show(ui, |ui| {
        for (i, r) in trainings.iter().enumerate().filter(|(_, r)| !running.contains(&r.path)) {
            ui.horizontal(|ui| {
                open_button(ui, &r.path, "Open the folder", &mut open);
                ui.label(egui::RichText::new(name(&r.path)).font(theme::semibold(12.5)));
                let mut detail = r.policy_type.clone().unwrap_or_default();
                match (r.checkpoint_step, r.total_steps) {
                    (Some(step), Some(total)) => detail += &format!(" · checkpoint {step} of {total} steps"),
                    (Some(step), None) => detail += &format!(" · checkpoint {step}"),
                    (None, _) => detail += " · no checkpoint yet",
                }
                if let Some(loss) = r.losses.last() {
                    detail += &format!(" · loss {:.3}", loss[1]);
                }
                ui.label(dim(detail));
            });
            if r.losses.len() > 1 {
                egui_plot::Plot::new(("past-loss", i))
                    .height(70.0)
                    .allow_scroll(false)
                    .allow_drag(false)
                    .allow_zoom(false)
                    .show(ui, |plot| {
                        plot.line(egui_plot::Line::new("loss", r.losses.clone()).color(t.accent));
                    });
            }
            if let Some(policy) = &r.policy {
                ui.label(dim(format!("policy: {}", policy.display())).monospace());
            }
            ui.add_space(4.0);
        }
    });

    let datasets = &results.datasets;
    egui::CollapsingHeader::new(format!("Datasets ({})", datasets.len())).default_open(true).show(ui, |ui| {
        for d in datasets.iter().filter(|d| !running.contains(&d.path)) {
            ui.horizontal(|ui| {
                open_button(ui, &d.path, "Open the folder", &mut open);
                ui.label(egui::RichText::new(name(&d.path)).font(theme::semibold(12.5)));
                let minutes = d.frames as f32 / d.fps.max(1) as f32 / 60.0;
                ui.label(dim(format!("{} episodes · {minutes:.0} min at {} fps", d.episodes, d.fps)));
            });
        }
    });
    open
}

/// A policy folder by the part that tells runs apart: `place_cube-smolvla/015000` for a checkpoint.
fn short_policy(policy: &Path) -> String {
    let parts: Vec<String> = policy
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .filter(|c| c != "pretrained_model" && c != "checkpoints")
        .collect();
    parts[parts.len().saturating_sub(2)..].join("/")
}

fn show_run(ui: &mut egui::Ui, t: &Tokens, i: usize, run: &Run) {
    ui.horizontal(|ui| {
        let kind = match run.kind {
            Kind::Generate => "generate",
            Kind::Train => "train",
            Kind::Evaluate => "evaluate",
        };
        ui.label(egui::RichText::new(kind).color(t.text_dim).small());
        ui.label(egui::RichText::new(&run.title).font(theme::semibold(12.5)));
        let (status, color) = match &run.outcome {
            None => ("running", t.accent),
            Some(Outcome::Succeeded) => ("done", t.success),
            Some(Outcome::Cancelled) => ("cancelled", t.text_dim),
            Some(Outcome::Failed(_)) => ("failed", t.danger),
        };
        ui.label(egui::RichText::new(status).color(color).small());
        let detail = match run.kind {
            Kind::Generate if run.attempts > 0 => {
                format!("{} tried, {:.0}% succeeded", run.attempts, 100.0 * run.done as f32 / run.attempts as f32)
            }
            Kind::Train => run.losses.last().map(|l| format!("loss {:.3}", l[1])).unwrap_or_default(),
            Kind::Evaluate => match run.success_rate {
                Some(rate) => format!("success rate {:.0}%", 100.0 * rate),
                None => format!("{} of {} episodes run", run.attempts, run.target),
            },
            _ => String::new(),
        };
        ui.label(egui::RichText::new(format!("{detail}  {:.0} s", run.seconds)).color(t.text_dim).small());
    });
    let of = run.target.max(1) as f32;
    let (fraction, text) = match run.kind {
        // Evaluation moves by episodes run, plus how far the current one has got (an episode can take
        // minutes); `done` counts the ones that succeeded.
        Kind::Evaluate => {
            let (frame, frames) = run.frame;
            let partial = if frames > 0 && run.outcome.is_none() { frame as f32 / frames as f32 } else { 0.0 };
            let mut text = run.progress_text();
            if frames > 0 && run.outcome.is_none() {
                text += &format!(" · episode {}: {frame} / {frames} frames", run.attempts + 1);
            } else if run.attempts == 0 && run.outcome.is_none() {
                text += " · loading the policy…";
            }
            ((run.attempts as f32 + partial) / of, text)
        }
        _ => (run.done as f32 / of, run.progress_text()),
    };
    ui.add(egui::ProgressBar::new(fraction.min(1.0)).text(text));
    if let Some((_, texture)) = &run.preview {
        // What the policy sees right now, cameras side by side, as wide as the tab allows.
        let size = texture.size_vec2();
        let width = ui.available_width().min(size.x).min(900.0);
        ui.image((texture.id(), size * (width / size.x)));
    }
    if run.kind == Kind::Train && run.losses.len() > 1 {
        egui_plot::Plot::new(("loss", i))
            .height(90.0)
            .allow_scroll(false)
            .allow_drag(false)
            .allow_zoom(false)
            .show_axes([true, true])
            .show(ui, |plot| {
                plot.line(egui_plot::Line::new("loss", run.losses.clone()).color(t.accent));
            });
    }
    if !run.last.is_empty() && run.outcome.is_none() {
        ui.label(egui::RichText::new(format!("“{}”", run.last)).color(t.text_dim).small().italics());
    }
    if let Some(Outcome::Failed(e)) = &run.outcome {
        ui.label(egui::RichText::new(e).color(t.danger).small().monospace());
    }
    let path = run.policy.as_ref().unwrap_or(&run.output);
    ui.label(egui::RichText::new(path.display().to_string()).color(t.text_dim).small().monospace());
}
