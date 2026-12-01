//! The application state and the frame loop: menu bar, toolbar, the docked panels and the status bar.

use crate::commands::{Command, actions};
use crate::panels::{self, Tab};
use crate::ui::theme::{self, ThemeKind, Tokens};
use egui_dock::{DockArea, DockState, NodeIndex};
use glam::Vec3;
use s2t_render::OrbitCamera;
use s2t_scene::{Editor, EntityId, Scene};
use std::path::PathBuf;
use transform_gizmo_egui::Gizmo;

/// What a left click in the viewport does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tool {
    Select,
    Move,
    Rotate,
    Scale,
    /// Click two points on the splat, then type the real distance.
    Ruler,
    /// Click three or more points on the desk, then apply.
    Level,
    /// Click a desk corner, a point along an edge and a point on the desk, then type the base's offsets.
    PlaceRobot,
}

impl Tool {
    /// The command that switches to this tool.
    pub fn command(self) -> Command {
        match self {
            Tool::Select => Command::ToolSelect,
            Tool::Move => Command::ToolMove,
            Tool::Rotate => Command::ToolRotate,
            Tool::Scale => Command::ToolScale,
            Tool::Ruler => Command::ToolRuler,
            Tool::Level => Command::ToolLevel,
            Tool::PlaceRobot => Command::ToolPlaceRobot,
        }
    }
}

/// How serious a console line is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Severity {
    Info,
    Warn,
    Error,
}

/// The state of an in-progress gizmo drag, so a whole drag becomes one undo step and collider scaling can
/// be measured from where the drag began.
#[derive(Clone, Debug)]
pub struct Drag {
    pub entity: EntityId,
    pub start: s2t_scene::Entity,
}

/// Everything the studio window holds.
pub struct App {
    pub editor: Editor,
    pub path: Option<PathBuf>,
    pub selection: Option<EntityId>,
    pub tool: Tool,
    pub theme: ThemeKind,
    pub camera: OrbitCamera,
    pub gizmo: Gizmo,
    pub drag: Option<Drag>,
    /// Points clicked so far with the ruler or level tool (in the target splat's local frame), or with the
    /// robot placement tool (in world space).
    pub tool_points: Vec<Vec3>,
    /// The robot placement tool's typed values: millimetres along the edge, millimetres in from it, and the
    /// heading in degrees.
    pub placement: [f32; 3],
    pub log: Vec<(Severity, String)>,
    /// The GPU, shared with egui; `None` only if the app somehow started without wgpu.
    pub gpu: Option<eframe::egui_wgpu::RenderState>,
    pub splats: crate::splats::Splats,
    pub physics: crate::physics::Physics,
    pub capture: crate::capture::Capture,
    pub tiles: crate::tiles::Tiles,
    pub policy: crate::policy::Policy,
    pub jobs: crate::jobs::Jobs,
    dock: Option<DockState<Tab>>,
    title: String,
}

impl App {
    /// Opens the studio, with `path` loaded if given.
    pub fn new(cc: &eframe::CreationContext<'_>, path: Option<PathBuf>) -> Self {
        theme::install_fonts(&cc.egui_ctx);
        let theme = ThemeKind::Dark;
        theme::apply(&cc.egui_ctx, theme);
        let mut app = Self {
            editor: Editor::new(Scene::default()),
            path: None,
            selection: None,
            tool: Tool::Move,
            theme,
            camera: OrbitCamera::default(),
            gizmo: Gizmo::default(),
            drag: None,
            tool_points: Vec::new(),
            placement: [150.0, 50.0, 0.0],
            log: Vec::new(),
            gpu: cc.wgpu_render_state.clone(),
            splats: Default::default(),
            physics: Default::default(),
            capture: crate::capture::Capture::from_env(),
            tiles: Default::default(),
            policy: Default::default(),
            jobs: Default::default(),
            dock: Some(default_layout()),
            title: String::new(),
        };
        if let Some(path) = path {
            actions::open_path(&mut app, path);
        }
        app
    }

    /// Adds a line to the console (and stderr).
    pub fn log(&mut self, severity: Severity, msg: impl Into<String>) {
        let msg = msg.into();
        eprintln!("sim2tudio: {msg}");
        self.log.push((severity, msg));
    }

    /// The window title: scene name, unsaved marker and app name.
    fn window_title(&self) -> String {
        let name = self.path.as_ref().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned());
        let dirty = if self.editor.is_dirty() { " •" } else { "" };
        format!("{}{dirty} — sim2tudio", name.unwrap_or_else(|| self.editor.scene().name.clone()))
    }

    fn menu_bar(&mut self, ui: &mut egui::Ui) {
        egui::MenuBar::new().ui(ui, |ui| {
            let menus: [(&str, &[Command]); 6] = [
                ("File", &[Command::NewScene, Command::Open, Command::Save, Command::SaveAs]),
                ("Edit", &[Command::Undo, Command::Redo, Command::Duplicate, Command::Delete]),
                (
                    "Add",
                    &[
                        Command::ImportSplat,
                        Command::AddBox,
                        Command::AddSphere,
                        Command::AddCapsule,
                        Command::AddCylinder,
                        Command::AddPlane,
                        Command::AddCamera,
                    ],
                ),
                (
                    "Tools",
                    &[
                        Command::ToolSelect,
                        Command::ToolMove,
                        Command::ToolRotate,
                        Command::ToolScale,
                        Command::ToolRuler,
                        Command::ToolLevel,
                        Command::ToolPlaceRobot,
                    ],
                ),
                (
                    "View",
                    &[
                        Command::FrameSelected,
                        Command::FrameAll,
                        Command::ViewFront,
                        Command::ViewBack,
                        Command::ViewRight,
                        Command::ViewLeft,
                        Command::ViewTop,
                        Command::ViewBottom,
                        Command::ViewFlip,
                        Command::ToggleCameraTiles,
                        Command::ToggleTheme,
                    ],
                ),
                (
                    "Simulate",
                    &[
                        Command::SimPlay,
                        Command::SimReset,
                        Command::SimStop,
                        Command::RenderPolicyView,
                        Command::GenerateDemos,
                        Command::CancelJob,
                    ],
                ),
            ];
            for (title, commands) in menus {
                ui.menu_button(title, |ui| {
                    for &command in commands {
                        let mut button = egui::Button::new((theme::icon(command.icon()), command.label()));
                        if let Some(shortcut) = command.shortcut() {
                            button = button.shortcut_text(ui.ctx().format_shortcut(&shortcut));
                        }
                        if ui.add_enabled(actions::enabled(self, command), button).clicked() {
                            actions::run(self, ui.ctx(), command, "menu");
                            ui.close();
                        }
                    }
                });
            }
        });
    }

    fn toolbar(&mut self, ui: &mut egui::Ui) {
        let t = Tokens::get(ui.ctx());
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            let groups: [&[Command]; 5] = [
                &[Command::Undo, Command::Redo],
                &[
                    Command::ToolSelect,
                    Command::ToolMove,
                    Command::ToolRotate,
                    Command::ToolScale,
                    Command::ToolRuler,
                    Command::ToolLevel,
                    Command::ToolPlaceRobot,
                ],
                &[
                    Command::ImportSplat,
                    Command::AddBox,
                    Command::AddSphere,
                    Command::AddCapsule,
                    Command::AddCylinder,
                    Command::AddPlane,
                    Command::AddCamera,
                ],
                &[Command::FrameSelected],
                &[Command::SimPlay, Command::SimReset, Command::SimStop, Command::RenderPolicyView],
            ];
            for (i, group) in groups.into_iter().enumerate() {
                if i > 0 {
                    ui.add_space(6.0);
                    ui.separator();
                    ui.add_space(6.0);
                }
                for &command in group {
                    let playing = command == Command::SimPlay && self.physics.playing;
                    let active = self.tool.command() == command || playing;
                    let glyph = if playing { egui_phosphor::regular::PAUSE } else { command.icon() };
                    let text = theme::icon(glyph).size(16.0);
                    let text = if active { text.color(t.accent_text) } else { text };
                    let button = egui::Button::new(text)
                        .min_size(egui::vec2(28.0, 28.0))
                        .fill(if active { t.accent_soft } else { egui::Color32::TRANSPARENT })
                        .stroke(egui::Stroke::NONE);
                    let hint = match command.shortcut() {
                        Some(s) => format!("{}  ({})", command.label(), ui.ctx().format_shortcut(&s)),
                        None => command.label().to_string(),
                    };
                    if ui.add_enabled(actions::enabled(self, command), button).on_hover_text(hint).clicked() {
                        actions::run(self, ui.ctx(), command, "toolbar");
                    }
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let icon = if self.theme == ThemeKind::Dark {
                    egui_phosphor::regular::SUN
                } else {
                    egui_phosphor::regular::MOON
                };
                if ui
                    .add(egui::Button::new(theme::icon(icon).size(16.0)).frame(false))
                    .on_hover_text("Toggle light/dark")
                    .clicked()
                {
                    actions::run(self, ui.ctx(), Command::ToggleTheme, "toolbar");
                }
            });
        });
    }

    fn status_bar(&mut self, ui: &mut egui::Ui) {
        let t = Tokens::get(ui.ctx());
        ui.horizontal(|ui| {
            let scene = self.editor.scene();
            let colliders =
                scene.entities.iter().filter(|e| matches!(e.kind, s2t_scene::EntityKind::Collider(_))).count();
            ui.label(
                egui::RichText::new(format!("{} entities · {colliders} colliders", scene.entities.len()))
                    .color(t.text_dim),
            );
            if let Some(label) = self.editor.history().undo_label() {
                ui.label(egui::RichText::new(format!("·  last edit: {label}")).color(t.text_faint));
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if let Some((severity, msg)) = self.log.last() {
                    let color = match severity {
                        Severity::Info => t.text_dim,
                        Severity::Warn => t.warning,
                        Severity::Error => t.danger,
                    };
                    ui.label(egui::RichText::new(msg).color(color));
                }
            });
        });
    }
}

/// Outliner on the left, viewport in the middle, inspector on the right, console/tasks/jobs underneath.
fn default_layout() -> DockState<Tab> {
    let mut dock = DockState::new(vec![Tab::Viewport]);
    let tree = dock.main_surface_mut();
    let [view, _] = tree.split_left(NodeIndex::root(), 0.18, vec![Tab::Outliner]);
    let [view, _] = tree.split_right(view, 0.76, vec![Tab::Inspector]);
    tree.split_below(view, 0.74, vec![Tab::Console, Tab::Policy, Tab::Tasks, Tab::Jobs]);
    dock
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let t = Tokens::get(&ctx);
        crate::capture::Capture::update(self, &ctx);
        match self.policy.poll(&ctx) {
            Some(Ok(line)) => self.log(Severity::Info, line),
            Some(Err(e)) => self.log(Severity::Error, format!("Policy view failed: {e}")),
            None => {}
        }
        for (severity, line) in self.jobs.poll(&ctx) {
            self.log(severity, line);
        }

        // Shortcuts, unless a text field has the keyboard.
        if !ctx.egui_wants_keyboard_input() {
            for (command, shortcut) in crate::commands::by_shortcut() {
                if ctx.input_mut(|i| i.consume_shortcut(&shortcut)) && actions::enabled(self, command) {
                    actions::run(self, &ctx, command, "key");
                }
            }
            if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                self.tool_points.clear();
            }
        }

        let title = self.window_title();
        if title != self.title {
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title.clone()));
            self.title = title;
        }

        let chrome = egui::Frame::new().fill(t.chrome).inner_margin(egui::Margin::symmetric(8, 4));
        egui::Panel::top("menu").frame(chrome).show(ui, |ui| self.menu_bar(ui));
        egui::Panel::top("toolbar")
            .frame(chrome.inner_margin(egui::Margin::symmetric(8, 6)))
            .show(ui, |ui| self.toolbar(ui));
        egui::Panel::bottom("status").frame(chrome).show(ui, |ui| self.status_bar(ui));

        let mut dock = self.dock.take().unwrap_or_else(default_layout);
        let mut style = egui_dock::Style::from_egui(ui.style());
        style.tab_bar.bg_fill = t.chrome;
        style.tab_bar.hline_color = t.separator;
        style.separator.color_idle = t.chrome;
        style.separator.color_hovered = t.accent;
        style.separator.width = 3.0;
        style.tab.tab_body.bg_fill = t.panel;
        style.tab.tab_body.stroke = egui::Stroke::NONE;
        style.tab.active.bg_fill = t.panel;
        style.tab.focused.bg_fill = t.panel;
        style.tab.inactive.bg_fill = t.chrome;
        style.tab.active.text_color = t.text;
        style.tab.focused.text_color = t.text;
        style.tab.inactive.text_color = t.text_dim;
        style.tab.hovered.text_color = t.text;
        egui::CentralPanel::default().frame(egui::Frame::new().fill(t.chrome)).show(ui, |ui| {
            DockArea::new(&mut dock)
                .style(style)
                .show_close_buttons(false)
                .show_leaf_close_all_buttons(false)
                .show_leaf_collapse_buttons(false)
                .show_inside(ui, &mut panels::Viewer { app: self, tokens: t });
        });
        self.dock = Some(dock);
    }
}

impl App {
    /// Brings a tab to the front, wherever it's docked.
    pub fn focus_tab(&mut self, tab: Tab) {
        if let Some(dock) = &mut self.dock
            && let Some(found) = dock.find_tab(&tab)
        {
            // A tab that was just found can always be activated.
            let _ = dock.set_active_tab(found);
        }
    }
}
