//! Every action the studio has, in one table. Menus, the toolbar, keyboard shortcuts and (later) the MCP
//! server all read this table, and [`actions::run`] is the one place that does each thing.

pub mod actions;

use egui::{Key, KeyboardShortcut, Modifiers};
use egui_phosphor::regular as icon;

/// An action the user or an agent can trigger.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Command {
    // Scene files.
    NewScene,
    Open,
    Save,
    SaveAs,
    // Editing.
    Undo,
    Redo,
    Delete,
    Duplicate,
    // Adding things.
    ImportSplat,
    AddBox,
    AddSphere,
    AddCapsule,
    AddCylinder,
    AddPlane,
    AddCamera,
    // Tools.
    ToolSelect,
    ToolMove,
    ToolRotate,
    ToolScale,
    ToolRuler,
    ToolLevel,
    ToolPlaceRobot,
    // View (Blender's keys; the top-row digits stand in for the numpad, which egui can't tell apart).
    FrameSelected,
    FrameAll,
    ViewFront,
    ViewBack,
    ViewRight,
    ViewLeft,
    ViewTop,
    ViewBottom,
    ViewFlip,
    ToggleCameraTiles,
    ToggleTheme,
    // Simulation.
    SimPlay,
    SimReset,
    SimStop,
    RenderPolicyView,
    // Data.
    GenerateDemos,
    CancelJob,
}

impl Command {
    /// Every command, in menu order.
    pub const ALL: &[Command] = &[
        Command::NewScene,
        Command::Open,
        Command::Save,
        Command::SaveAs,
        Command::Undo,
        Command::Redo,
        Command::Delete,
        Command::Duplicate,
        Command::ImportSplat,
        Command::AddBox,
        Command::AddSphere,
        Command::AddCapsule,
        Command::AddCylinder,
        Command::AddPlane,
        Command::AddCamera,
        Command::ToolSelect,
        Command::ToolMove,
        Command::ToolRotate,
        Command::ToolScale,
        Command::ToolRuler,
        Command::ToolLevel,
        Command::ToolPlaceRobot,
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
        Command::SimPlay,
        Command::SimReset,
        Command::SimStop,
        Command::RenderPolicyView,
        Command::GenerateDemos,
        Command::CancelJob,
    ];

    /// The menu and tooltip text.
    pub fn label(self) -> &'static str {
        match self {
            Command::NewScene => "New Scene",
            Command::Open => "Open…",
            Command::Save => "Save",
            Command::SaveAs => "Save As…",
            Command::Undo => "Undo",
            Command::Redo => "Redo",
            Command::Delete => "Delete",
            Command::Duplicate => "Duplicate",
            Command::ImportSplat => "Import Splat…",
            Command::AddBox => "Box Collider",
            Command::AddSphere => "Sphere Collider",
            Command::AddCapsule => "Capsule Collider",
            Command::AddCylinder => "Cylinder Collider",
            Command::AddPlane => "Plane Collider",
            Command::AddCamera => "Camera",
            Command::ToolSelect => "Select",
            Command::ToolMove => "Move",
            Command::ToolRotate => "Rotate",
            Command::ToolScale => "Scale",
            Command::ToolRuler => "Ruler",
            Command::ToolLevel => "Level Desk",
            Command::ToolPlaceRobot => "Place Robot Base",
            Command::FrameSelected => "Frame Selected",
            Command::FrameAll => "Frame All",
            Command::ViewFront => "Front View",
            Command::ViewBack => "Back View",
            Command::ViewRight => "Right View",
            Command::ViewLeft => "Left View",
            Command::ViewTop => "Top View",
            Command::ViewBottom => "Bottom View",
            Command::ViewFlip => "Opposite View",
            Command::ToggleTheme => "Toggle Light/Dark",
            Command::ToggleCameraTiles => "Camera Previews",
            Command::SimPlay => "Play / Pause",
            Command::SimReset => "Reset Simulation",
            Command::SimStop => "Stop Simulation",
            Command::RenderPolicyView => "Render Policy View",
            Command::GenerateDemos => "Generate Demonstrations…",
            Command::CancelJob => "Cancel Job",
        }
    }

    /// A Phosphor icon for toolbars and menus.
    pub fn icon(self) -> &'static str {
        match self {
            Command::NewScene => icon::FILE_PLUS,
            Command::Open => icon::FOLDER_OPEN,
            Command::Save | Command::SaveAs => icon::FLOPPY_DISK,
            Command::Undo => icon::ARROW_U_UP_LEFT,
            Command::Redo => icon::ARROW_U_UP_RIGHT,
            Command::Delete => icon::TRASH,
            Command::Duplicate => icon::COPY,
            Command::ImportSplat => icon::SPARKLE,
            Command::AddBox => icon::CUBE,
            Command::AddSphere => icon::SPHERE,
            Command::AddCapsule => icon::PILL,
            Command::AddCylinder => icon::CYLINDER,
            Command::AddPlane => icon::SQUARE,
            Command::AddCamera => icon::VIDEO_CAMERA,
            Command::ToolSelect => icon::CURSOR,
            Command::ToolMove => icon::ARROWS_OUT_CARDINAL,
            Command::ToolRotate => icon::ARROW_CLOCKWISE,
            Command::ToolScale => icon::ARROWS_OUT,
            Command::ToolRuler => icon::RULER,
            Command::ToolLevel => icon::ALIGN_BOTTOM,
            Command::ToolPlaceRobot => icon::ROBOT,
            Command::FrameSelected => icon::CROSSHAIR,
            Command::FrameAll => icon::CORNERS_OUT,
            Command::ViewFront | Command::ViewBack | Command::ViewRight | Command::ViewLeft => icon::CUBE,
            Command::ViewTop | Command::ViewBottom => icon::SQUARE,
            Command::ViewFlip => icon::ARROWS_CLOCKWISE,
            Command::ToggleTheme => icon::MOON,
            Command::ToggleCameraTiles => icon::SQUARES_FOUR,
            Command::SimPlay => icon::PLAY,
            Command::SimReset => icon::ARROW_COUNTER_CLOCKWISE,
            Command::SimStop => icon::STOP,
            Command::RenderPolicyView => icon::APERTURE,
            Command::GenerateDemos => icon::FILM_STRIP,
            Command::CancelJob => icon::X_CIRCLE,
        }
    }

    /// The keyboard shortcuts; the first is the one menus show.
    pub fn shortcuts(self) -> Vec<KeyboardShortcut> {
        let cmd = |k| KeyboardShortcut::new(Modifiers::COMMAND, k);
        let cmd_shift = |k| KeyboardShortcut::new(Modifiers::COMMAND | Modifiers::SHIFT, k);
        let plain = |k| KeyboardShortcut::new(Modifiers::NONE, k);
        match self {
            Command::NewScene => vec![cmd(Key::N)],
            Command::Open => vec![cmd(Key::O)],
            Command::Save => vec![cmd(Key::S)],
            Command::SaveAs => vec![cmd_shift(Key::S)],
            Command::Undo => vec![cmd(Key::Z)],
            Command::Redo => vec![cmd_shift(Key::Z), cmd(Key::Y)],
            Command::Delete => vec![plain(Key::Delete), plain(Key::X)],
            Command::Duplicate => vec![cmd(Key::D)],
            Command::ToolSelect => vec![plain(Key::Q)],
            Command::ToolMove => vec![plain(Key::W)],
            Command::ToolRotate => vec![plain(Key::E)],
            Command::ToolScale => vec![plain(Key::R)],
            Command::ToolRuler => vec![plain(Key::M)],
            Command::ToolLevel => vec![plain(Key::L)],
            Command::ToolPlaceRobot => vec![plain(Key::B)],
            Command::FrameSelected => vec![plain(Key::Period), plain(Key::F)],
            Command::FrameAll => vec![plain(Key::Home)],
            Command::ViewFront => vec![plain(Key::Num1)],
            Command::ViewBack => vec![cmd(Key::Num1)],
            Command::ViewRight => vec![plain(Key::Num3)],
            Command::ViewLeft => vec![cmd(Key::Num3)],
            Command::ViewTop => vec![plain(Key::Num7)],
            Command::ViewBottom => vec![cmd(Key::Num7)],
            Command::ViewFlip => vec![plain(Key::Num9)],
            Command::SimPlay => vec![plain(Key::Space)],
            Command::ToggleCameraTiles => vec![plain(Key::C)],
            Command::RenderPolicyView => vec![plain(Key::P)],
            _ => Vec::new(),
        }
    }

    /// The shortcut menus and tooltips show.
    pub fn shortcut(self) -> Option<KeyboardShortcut> {
        self.shortcuts().into_iter().next()
    }
}

/// Every command with a shortcut, most specific first. egui ignores extra Shift and Alt when matching, so
/// Ctrl+Shift+S has to be tried before Ctrl+S or Save As would also save.
pub fn by_shortcut() -> Vec<(Command, KeyboardShortcut)> {
    let mut list: Vec<_> = Command::ALL.iter().flat_map(|c| c.shortcuts().into_iter().map(|s| (*c, s))).collect();
    let weight = |m: Modifiers| [m.shift, m.alt, m.ctrl, m.command, m.mac_cmd].iter().filter(|b| **b).count();
    list.sort_by_key(|(_, s)| std::cmp::Reverse(weight(s.modifiers)));
    list
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn the_table_is_complete_and_shortcuts_are_unique() {
        assert_eq!(Command::ALL.iter().collect::<HashSet<_>>().len(), Command::ALL.len());
        let keys: Vec<_> = Command::ALL.iter().flat_map(|c| c.shortcuts()).collect();
        assert_eq!(keys.iter().collect::<HashSet<_>>().len(), keys.len());
    }

    #[test]
    fn shifted_shortcuts_are_matched_first() {
        let order: Vec<_> = by_shortcut().into_iter().map(|(c, _)| c).collect();
        let at = |c| order.iter().position(|x| *x == c).unwrap();
        assert!(at(Command::SaveAs) < at(Command::Save));
        assert!(at(Command::Redo) < at(Command::Undo));
    }
}
