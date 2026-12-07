//! The dockable panels and the dock's tab viewer.

mod inspector;
mod jobs;
pub(crate) mod outliner;
mod policy;
pub(crate) mod record;
pub(crate) mod viewport;

use crate::app::{App, Severity};
use crate::ui::theme::Tokens;
use egui_phosphor::regular as icon;

/// A dockable panel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tab {
    Viewport,
    Outliner,
    Inspector,
    Console,
    Tasks,
    Jobs,
    Policy,
    Record,
}

/// Draws each tab against the app state.
pub struct Viewer<'a> {
    pub app: &'a mut App,
    /// The current theme, for tab titles (the dock asks for those without a context).
    pub tokens: Tokens,
}

impl egui_dock::TabViewer for Viewer<'_> {
    type Tab = Tab;

    fn title(&mut self, tab: &mut Tab) -> egui::WidgetText {
        let (glyph, name) = match tab {
            Tab::Viewport => (icon::CUBE_FOCUS, "Viewport"),
            Tab::Outliner => (icon::LIST_CHECKS, "Outliner"),
            Tab::Inspector => (icon::SLIDERS, "Inspector"),
            Tab::Console => (icon::TERMINAL, "Console"),
            Tab::Tasks => (icon::STAIRS, "Tasks"),
            Tab::Jobs => (icon::SPEEDOMETER, "Jobs"),
            Tab::Policy => (icon::APERTURE, "Policy View"),
            Tab::Record => (icon::RECORD, "Record"),
        };
        crate::ui::theme::icon_label(glyph, name, 12.5, self.tokens.text).into()
    }

    fn ui(&mut self, ui: &mut egui::Ui, tab: &mut Tab) {
        match tab {
            Tab::Viewport => viewport::show(self.app, ui),
            Tab::Outliner => padded(ui, |ui| outliner::show(self.app, ui)),
            Tab::Inspector => padded(ui, |ui| inspector::show(self.app, ui)),
            Tab::Console => padded(ui, |ui| console(self.app, ui)),
            Tab::Tasks => padded(ui, |ui| {
                placeholder(
                    ui,
                    "Task specs",
                    "Tasks are TOML files (see tasks/ in the repository): an instruction template, the object and where it \
                     starts, colours, targets, the scripted expert and the success check. Run one from the Jobs tab. \
                     Editing them here comes later.",
                )
            }),
            Tab::Policy => padded(ui, |ui| policy::show(self.app, ui)),
            Tab::Jobs => padded(ui, |ui| jobs::show(self.app, ui)),
            Tab::Record => padded(ui, |ui| record::show(self.app, ui)),
        }
    }

    fn id(&mut self, tab: &mut Tab) -> egui::Id {
        egui::Id::new(("s2t-tab", *tab as u8))
    }

    fn is_closeable(&self, _tab: &Tab) -> bool {
        false
    }

    fn scroll_bars(&self, tab: &Tab) -> [bool; 2] {
        if *tab == Tab::Viewport { [false, false] } else { [false, true] }
    }
}

fn padded(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new().inner_margin(egui::Margin::same(10)).show(ui, add);
}

/// A section heading in a panel.
pub fn heading(ui: &mut egui::Ui, text: &str) {
    let t = Tokens::get(ui.ctx());
    ui.label(
        egui::RichText::new(text.to_uppercase()).size(10.5).color(t.text_faint).font(crate::ui::theme::semibold(10.5)),
    );
}

fn placeholder(ui: &mut egui::Ui, title: &str, body: &str) {
    let t = Tokens::get(ui.ctx());
    ui.label(egui::RichText::new(title).font(crate::ui::theme::semibold(13.0)));
    ui.label(egui::RichText::new(body).color(t.text_dim));
}

fn console(app: &mut App, ui: &mut egui::Ui) {
    let t = Tokens::get(ui.ctx());
    egui::ScrollArea::vertical().stick_to_bottom(true).auto_shrink([false, false]).show(ui, |ui| {
        if app.log.is_empty() {
            ui.label(egui::RichText::new("Nothing yet.").color(t.text_faint));
        }
        for (severity, msg) in &app.log {
            let color = match severity {
                Severity::Info => t.text_dim,
                Severity::Warn => t.warning,
                Severity::Error => t.danger,
            };
            ui.label(egui::RichText::new(msg).monospace().color(color));
        }
    });
}
