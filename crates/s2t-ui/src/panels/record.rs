//! The Record tab: teleoperate the real arm and record episodes into a LeRobot dataset, without a command
//! line. The live camera feeds fill the tab, with the episode controls beside them: → starts an episode and
//! saves it, ← throws it away. Below is the hardware setup (robot, teleoperator, cameras, adapter
//! packages), saved for next time.
//!
//! Recording has nothing to do with the open scene; the setup and the session are `crate::recorder`'s.

use crate::app::{App, Severity};
use crate::commands::{Command, actions};
use crate::ui::theme::{self, Tokens};
use s2t_jobs::record::{DeviceType, Devices};
use s2t_jobs::rig::{Adapter, RigCamera};
use std::collections::BTreeMap;

/// Draws the tab.
pub fn show(app: &mut App, ui: &mut egui::Ui) {
    let t = Tokens::get(ui.ctx());
    egui::ScrollArea::vertical().auto_shrink([false, true]).show(ui, |ui| {
        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                ui.set_width(320.0);
                session(app, ui, &t);
            });
            ui.add_space(12.0);
            ui.vertical(|ui| cameras(app, ui, &t));
        });
        ui.add_space(12.0);
        let locked = app.recorder.connected();
        egui::CollapsingHeader::new(egui::RichText::new("Setup").font(theme::semibold(13.0)))
            .default_open(app.recorder.setup.rig.cameras.is_empty())
            .show(ui, |ui| {
                if locked {
                    ui.label(egui::RichText::new("Disconnect to change the setup.").color(t.text_dim));
                }
                ui.add_enabled_ui(!locked, |ui| setup(app, ui, &t));
            });
    });
}

/// Connect, the dataset, the instruction and the episode controls.
fn session(app: &mut App, ui: &mut egui::Ui, t: &Tokens) {
    let connected = app.recorder.connected();
    let (label, hint) = if connected {
        ("Disconnect", "Stop teleoperating; an episode being recorded is thrown away")
    } else {
        ("Connect", "Connect the robot and teleoperator; the robot follows as soon as they're up")
    };
    let button =
        egui::Button::new((theme::icon(Command::RecordConnect.icon()), label)).min_size(egui::vec2(130.0, 28.0));
    ui.horizontal(|ui| {
        if ui.add(button).on_hover_text(hint).clicked() {
            actions::run(app, ui.ctx(), Command::RecordConnect, "record tab");
        }
        let state = match app.recorder.state.as_str() {
            "" => egui::RichText::new("not connected").color(t.text_dim),
            "recording" => egui::RichText::new("● recording").color(t.danger),
            "teleop" => egui::RichText::new("teleoperating").color(t.success),
            other => egui::RichText::new(other).color(t.text_dim),
        };
        ui.label(state);
    });
    // While connecting, what the devices last said ("waiting... no serial data yet").
    if app.recorder.state == "connecting"
        && let Some(message) = &app.recorder.message
    {
        ui.label(egui::RichText::new(message.trim()).color(t.warning));
    }
    ui.add_space(8.0);
    let setup = &mut app.recorder.setup;
    ui.add_enabled_ui(!connected, |ui| {
        ui.horizontal(|ui| {
            ui.label("Folder");
            let folder = setup.folder.display().to_string();
            ui.label(egui::RichText::new(short_folder(&folder)).color(t.text_dim)).on_hover_text(&folder);
            if ui.small_button("Change…").clicked()
                && let Some(dir) = rfd::FileDialog::new().set_directory(&setup.folder).pick_folder()
            {
                setup.folder = dir;
            }
        });
        ui.horizontal(|ui| {
            ui.label("Dataset");
            ui.add(egui::TextEdit::singleline(&mut setup.dataset).desired_width(200.0))
                .on_hover_text("A folder name; recording into one that exists adds to it");
        });
    });
    ui.label(egui::RichText::new(format!("{} episodes", app.recorder.episodes)).color(t.text_dim));
    ui.add_space(8.0);
    ui.label("Instruction");
    ui.add(
        egui::TextEdit::multiline(&mut app.recorder.setup.task)
            .hint_text("put the white cube on the left")
            .desired_rows(2)
            .desired_width(f32::INFINITY),
    )
    .on_hover_text("What the policy will be told for these episodes; change it between episodes");
    ui.add(egui::DragValue::new(&mut app.recorder.max_s).range(0.0..=600.0).prefix("end after ").suffix(" s"))
        .on_hover_text("Episodes end and save by themselves after this long; 0 for no limit");
    ui.add_space(8.0);
    ui.horizontal(|ui| {
        let recording = app.recorder.recording();
        let (label, color) =
            if recording { ("Save episode  →", t.success) } else { ("Start episode  →", t.danger) };
        let next =
            egui::Button::new((theme::icon(Command::RecordNext.icon()), egui::RichText::new(label).color(color)))
                .min_size(egui::vec2(170.0, 34.0));
        if ui.add_enabled(actions::enabled(app, Command::RecordNext), next).clicked() {
            actions::run(app, ui.ctx(), Command::RecordNext, "record tab");
        }
        let discard = egui::Button::new("←  Discard").min_size(egui::vec2(100.0, 34.0));
        if ui.add_enabled(actions::enabled(app, Command::RecordDiscard), discard).clicked() {
            actions::run(app, ui.ctx(), Command::RecordDiscard, "record tab");
        }
    });
    if app.recorder.recording() {
        let seconds = app.recorder.frame as f32 / app.recorder.setup.rig.fps.max(1) as f32;
        ui.label(egui::RichText::new(format!("{seconds:.1} s")).font(theme::semibold(18.0)));
    }
    if connected {
        ui.label(
            egui::RichText::new("Click outside the instruction box before using the arrow keys.")
                .color(t.text_faint)
                .small(),
        );
    }
    if !app.recorder.joints.is_empty() {
        ui.add_space(8.0);
        egui::Grid::new("record-joints").num_columns(2).spacing([12.0, 2.0]).show(ui, |ui| {
            for (name, value) in &app.recorder.joints {
                ui.label(egui::RichText::new(name.trim_end_matches(".pos")).color(t.text_dim).small());
                ui.label(egui::RichText::new(format!("{value:.1}")).small());
                ui.end_row();
            }
        });
    }
}

/// The live feed of each camera.
fn cameras(app: &mut App, ui: &mut egui::Ui, t: &Tokens) {
    let cams = app.recorder.setup.rig.cameras.clone();
    if cams.is_empty() {
        ui.label(egui::RichText::new("No cameras yet: add them under Setup.").color(t.text_dim));
        return;
    }
    let width = ((ui.available_width() - 12.0 * (cams.len() as f32 - 1.0)) / cams.len() as f32).clamp(200.0, 560.0);
    ui.horizontal_wrapped(|ui| {
        for cam in cams {
            ui.vertical(|ui| {
                ui.label(egui::RichText::new(&cam.name).font(theme::semibold(12.5)));
                let size = egui::vec2(width, width * cam.height.max(1) as f32 / cam.width.max(1) as f32);
                let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
                match app.recorder.previews.get(&cam.name) {
                    Some((_, texture)) => {
                        let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
                        ui.painter().image(texture.id(), rect, uv, egui::Color32::WHITE);
                    }
                    None => {
                        ui.painter().rect_filled(rect, 4.0, t.chrome);
                        let text =
                            if app.recorder.connected() { "waiting for the camera…" } else { "connect to see it" };
                        ui.painter().text(
                            rect.center(),
                            egui::Align2::CENTER_CENTER,
                            text,
                            egui::FontId::proportional(12.0),
                            t.text_dim,
                        );
                    }
                }
            });
        }
    });
}

/// The robot, teleoperator, cameras and adapters.
fn setup(app: &mut App, ui: &mut egui::Ui, t: &Tokens) {
    let devices = match &app.recorder.devices {
        Some(Ok(d)) => Some(d.clone()),
        _ => None,
    };
    ui.horizontal(|ui| {
        let scan = egui::Button::new((theme::icon(egui_phosphor::regular::MAGNIFYING_GLASS), "Find devices"));
        if ui
            .add_enabled(!app.recorder.scanning(), scan)
            .on_hover_text("Ask LeRobot (with the adapters below) what it can drive, and list ports and cameras")
            .clicked()
        {
            let adapters = app.recorder.setup.rig.adapters.clone();
            app.recorder.scan_devices(adapters, ui.ctx());
        }
        if app.recorder.scanning() {
            ui.spinner();
        }
        ui.add(egui::DragValue::new(&mut app.recorder.setup.rig.fps).range(1..=120).suffix(" fps"));
    });
    if devices.is_none() && !app.recorder.scanning() {
        ui.label(egui::RichText::new("Find devices fills the lists from what's plugged in.").color(t.text_dim).small());
    }
    let rig = &mut app.recorder.setup.rig;
    device(ui, t, "Robot", &mut rig.robot, devices.as_ref(), |d| &d.robots);
    device(ui, t, "Teleoperator", &mut rig.teleop, devices.as_ref(), |d| &d.teleoperators);
    camera_list(ui, t, &mut rig.cameras, devices.as_ref());
    adapters(ui, t, &mut rig.adapters);
}

/// One device's type, id, port and extra fields.
fn device(
    ui: &mut egui::Ui,
    t: &Tokens,
    label: &str,
    a: &mut Adapter,
    devices: Option<&Devices>,
    types: impl Fn(&Devices) -> &BTreeMap<String, DeviceType>,
) {
    ui.add_space(6.0);
    ui.label(egui::RichText::new(label).font(theme::semibold(12.5)));
    egui::Grid::new(format!("rig-{label}")).num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
        ui.label("Type");
        match devices {
            Some(d) => {
                egui::ComboBox::from_id_salt(format!("{label}-type")).selected_text(&a.kind).width(220.0).show_ui(
                    ui,
                    |ui| {
                        for name in types(d).keys() {
                            ui.selectable_value(&mut a.kind, name.clone(), name);
                        }
                    },
                );
            }
            None => {
                ui.text_edit_singleline(&mut a.kind);
            }
        }
        ui.end_row();
        ui.label("Calibration id");
        ui.text_edit_singleline(&mut a.id).on_hover_text("LeRobot keeps this device's calibration under this name");
        ui.end_row();
        ui.label("Port");
        ui.horizontal(|ui| {
            ui.add(egui::TextEdit::singleline(&mut a.port).desired_width(300.0));
            if let Some(d) = devices {
                egui::ComboBox::from_id_salt(format!("{label}-port")).selected_text("").width(24.0).show_ui(ui, |ui| {
                    for port in &d.ports {
                        ui.selectable_value(&mut a.port, port.clone(), short(port));
                    }
                });
            }
        });
        ui.end_row();
    });
    // The type's other fields, with their defaults as hints; only fields given a value are passed on.
    let Some(kind) = devices.and_then(|d| types(d).get(&a.kind)) else { return };
    let extra: Vec<_> = kind
        .fields
        .iter()
        .filter(|f| !matches!(f.name.as_str(), "id" | "port" | "calibration_dir" | "cameras"))
        .collect();
    if extra.is_empty() {
        return;
    }
    egui::CollapsingHeader::new(egui::RichText::new("More settings").color(t.text_dim))
        .id_salt(format!("{label}-extra"))
        .show(ui, |ui| {
            egui::Grid::new(format!("rig-{label}-extra")).num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
                for f in extra {
                    ui.label(&f.name).on_hover_text(&f.ty);
                    let mut text = a.extra.get(&f.name).map(|v| v.to_string()).unwrap_or_default();
                    let hint = if f.default.is_null() { String::new() } else { f.default.to_string() };
                    if ui.add(egui::TextEdit::singleline(&mut text).hint_text(hint).desired_width(300.0)).changed() {
                        if text.trim().is_empty() {
                            a.extra.remove(&f.name);
                        } else {
                            // JSON where it parses (numbers, booleans, dicts), else the text itself.
                            let value = serde_json::from_str(&text).unwrap_or(serde_json::Value::String(text));
                            a.extra.insert(f.name.clone(), value);
                        }
                    }
                    ui.end_row();
                }
            });
        });
}

/// The cameras: each one's dataset name, device and resolution.
fn camera_list(ui: &mut egui::Ui, t: &Tokens, cams: &mut Vec<RigCamera>, devices: Option<&Devices>) {
    ui.add_space(6.0);
    ui.label(egui::RichText::new("Cameras").font(theme::semibold(12.5))).on_hover_text(
        "The name is the dataset key (observation.images.<name>). To train alongside sim data, use the sim \
         camera's name (wrist, front).",
    );
    let mut remove = None;
    egui::Grid::new("rig-cameras").num_columns(4).spacing([8.0, 4.0]).show(ui, |ui| {
        for (i, cam) in cams.iter_mut().enumerate() {
            ui.add(egui::TextEdit::singleline(&mut cam.name).hint_text("name").desired_width(90.0));
            ui.horizontal(|ui| {
                ui.add(egui::TextEdit::singleline(&mut cam.device).hint_text("device").desired_width(300.0));
                if let Some(d) = devices {
                    egui::ComboBox::from_id_salt(("cam", i)).selected_text("").width(24.0).show_ui(ui, |ui| {
                        for dev in &d.cameras {
                            ui.selectable_value(&mut cam.device, dev.clone(), short(dev));
                        }
                    });
                }
            });
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut cam.width).range(16..=4096));
                ui.label("×");
                ui.add(egui::DragValue::new(&mut cam.height).range(16..=4096));
            });
            if ui.add(egui::Button::new(theme::icon(egui_phosphor::regular::X)).frame(false)).clicked() {
                remove = Some(i);
            }
            ui.end_row();
        }
    });
    if let Some(i) = remove {
        cams.remove(i);
    }
    if ui.button((theme::icon(egui_phosphor::regular::PLUS), "Add camera")).clicked() {
        let name = ["wrist", "front", "side", "top"].into_iter().find(|n| !cams.iter().any(|c| c.name == *n));
        cams.push(RigCamera::new(name.unwrap_or_default(), ""));
    }
    if cams.is_empty() {
        ui.label(egui::RichText::new("None: only joint states will be recorded.").color(t.text_dim).small());
    }
}

/// The adapter packages the worker runs with.
fn adapters(ui: &mut egui::Ui, t: &Tokens, list: &mut Vec<String>) {
    ui.add_space(6.0);
    ui.label(egui::RichText::new("Adapters").font(theme::semibold(12.5))).on_hover_text(
        "LeRobot plugin packages (lerobot_robot_*, lerobot_teleoperator_*, lerobot_camera_*): a local folder, or \
         anything pip installs. They add device types; Find devices again after changing them.",
    );
    let mut remove = None;
    for (i, a) in list.iter_mut().enumerate() {
        ui.horizontal(|ui| {
            ui.add(egui::TextEdit::singleline(a).desired_width(420.0));
            if ui.add(egui::Button::new(theme::icon(egui_phosphor::regular::X)).frame(false)).clicked() {
                remove = Some(i);
            }
        });
    }
    if let Some(i) = remove {
        list.remove(i);
    }
    ui.horizontal(|ui| {
        if ui.button((theme::icon(egui_phosphor::regular::FOLDER_OPEN), "Add folder…")).clicked()
            && let Some(dir) = rfd::FileDialog::new().set_title("A LeRobot plugin package folder").pick_folder()
        {
            list.push(dir.display().to_string());
        }
        if ui.button("Add package").on_hover_text("A pip requirement, e.g. lerobot_teleoperator_foo==1.0").clicked() {
            list.push(String::new());
        }
    });
    if list.is_empty() {
        ui.label(egui::RichText::new("None: LeRobot's built-in devices only.").color(t.text_dim).small());
    }
}

/// A device path without its long by-id folder, for menus.
fn short(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// A folder with the home folder written as `~`.
fn short_folder(path: &str) -> String {
    match std::env::var("HOME") {
        Ok(home) if path.starts_with(&home) => format!("~{}", &path[home.len()..]),
        _ => path.to_owned(),
    }
}

/// The window a device's prompt shows in (calibration steps, "press ENTER"), over everything else.
pub fn prompt(app: &mut App, ctx: &egui::Context) {
    let Some(text) = app.recorder.prompt.clone() else { return };
    let t = Tokens::get(ctx);
    let mut answer = None;
    egui::Window::new("The robot is waiting")
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
        .show(ctx, |ui| {
            ui.set_max_width(420.0);
            ui.label(egui::RichText::new(text.trim()).font(theme::semibold(14.0)));
            ui.add_space(4.0);
            ui.label(
                egui::RichText::new("Do what it asks, then continue. Calibration steps may ask several times.")
                    .color(t.text_dim),
            );
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if ui.add(egui::Button::new("Continue").min_size(egui::vec2(110.0, 28.0))).clicked()
                    || ui.input(|i| i.key_pressed(egui::Key::Enter))
                {
                    answer = Some(String::new());
                }
                if ui.button("Disconnect").clicked() {
                    app.recorder.disconnect();
                }
            });
        });
    if let Some(text) = answer
        && let Err(e) = app.recorder.answer(&text)
    {
        app.log(Severity::Error, e);
    }
}
