//! Undoable editing. Every change goes through [`Editor::edit`], which snapshots the scene before the change,
//! so every edit undoes the same way and no edit needs its own undo code. Scenes are small (the splat and
//! meshes live in files, not in the document), so whole-scene snapshots are cheap.

use crate::Scene;

/// How a coalescing edit relates to the one before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coalesce {
    /// Start a new undo step, e.g. when a gizmo drag begins.
    Restart,
    /// Fold into the previous step if it had the same key, e.g. every frame of the same drag.
    Continue,
}

#[derive(Clone, Debug)]
struct Step {
    label: String,
    before: Scene,
}

/// The undo and redo stacks.
#[derive(Clone, Debug, Default)]
pub struct History {
    undo: Vec<Step>,
    redo: Vec<Step>,
    /// The key of the edit that may still absorb further `Coalesce::Continue` edits.
    open: Option<String>,
}

impl History {
    /// Steps kept before the oldest is dropped.
    pub const LIMIT: usize = 200;

    /// The label of the step `undo` would revert.
    pub fn undo_label(&self) -> Option<&str> {
        self.undo.last().map(|s| s.label.as_str())
    }

    /// The label of the step `redo` would reapply.
    pub fn redo_label(&self) -> Option<&str> {
        self.redo.last().map(|s| s.label.as_str())
    }
}

/// The scene being edited, with its history and whether it has unsaved changes.
#[derive(Clone, Debug, Default)]
pub struct Editor {
    scene: Scene,
    history: History,
    dirty: bool,
}

impl Editor {
    /// Starts editing `scene` with an empty history.
    pub fn new(scene: Scene) -> Self {
        Self { scene, history: History::default(), dirty: false }
    }

    /// The scene, read-only. Changes go through [`Editor::edit`].
    pub fn scene(&self) -> &Scene {
        &self.scene
    }

    /// The undo history.
    pub fn history(&self) -> &History {
        &self.history
    }

    /// Whether the scene changed since it was loaded or last marked saved.
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Records that the scene was just saved.
    pub fn mark_saved(&mut self) {
        self.dirty = false;
    }

    /// Applies `f` as one undo step. If `f` leaves the scene unchanged no step is recorded.
    pub fn edit<R>(&mut self, label: &str, f: impl FnOnce(&mut Scene) -> R) -> R {
        self.history.open = None;
        let before = self.scene.clone();
        let r = f(&mut self.scene);
        if self.scene != before {
            self.push(label, before);
        }
        r
    }

    /// Like [`Editor::edit`], but consecutive `Continue` edits with the same key share one undo step, so a
    /// whole gizmo drag or slider scrub undoes at once.
    pub fn edit_coalescing<R>(&mut self, key: &str, mode: Coalesce, label: &str, f: impl FnOnce(&mut Scene) -> R) -> R {
        let joins = mode == Coalesce::Continue && self.history.open.as_deref() == Some(key);
        let before = self.scene.clone();
        let r = f(&mut self.scene);
        if self.scene != before {
            if !joins {
                self.push(label, before);
            }
            self.dirty = true;
            self.history.redo.clear();
            self.history.open = Some(key.to_string());
        }
        r
    }

    /// Replaces the whole scene, as opening a file does, clearing the history.
    pub fn replace(&mut self, scene: Scene) {
        *self = Self::new(scene);
    }

    /// Reverts the last step. Returns its label.
    pub fn undo(&mut self) -> Option<String> {
        let step = self.history.undo.pop()?;
        self.history.open = None;
        let after = std::mem::replace(&mut self.scene, step.before);
        self.history.redo.push(Step { label: step.label.clone(), before: after });
        self.dirty = true;
        Some(step.label)
    }

    /// Reapplies the last undone step. Returns its label.
    pub fn redo(&mut self) -> Option<String> {
        let step = self.history.redo.pop()?;
        self.history.open = None;
        let before = std::mem::replace(&mut self.scene, step.before);
        self.history.undo.push(Step { label: step.label.clone(), before });
        self.dirty = true;
        Some(step.label)
    }

    fn push(&mut self, label: &str, before: Scene) {
        self.history.undo.push(Step { label: label.to_string(), before });
        if self.history.undo.len() > History::LIMIT {
            self.history.undo.remove(0);
        }
        self.history.redo.clear();
        self.dirty = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Collider, Entity, EntityKind, Shape, Transform};
    use glam::Vec3;

    fn cube() -> Entity {
        Entity::new("Box", Transform::IDENTITY, EntityKind::Collider(Collider::fixed(Shape::DEFAULTS[0])))
    }

    #[test]
    fn undo_and_redo_restore_scenes() {
        let mut ed = Editor::new(Scene::empty("t"));
        let id = ed.edit("Add box", |s| s.add(cube()));
        ed.edit("Move box", |s| s.get_mut(id).unwrap().transform.translation = Vec3::X);
        assert!(ed.is_dirty());

        assert_eq!(ed.undo().as_deref(), Some("Move box"));
        assert_eq!(ed.scene().get(id).unwrap().transform.translation, Vec3::ZERO);
        assert_eq!(ed.undo().as_deref(), Some("Add box"));
        assert!(ed.scene().entities.is_empty());
        assert_eq!(ed.undo(), None);

        assert_eq!(ed.redo().as_deref(), Some("Add box"));
        assert_eq!(ed.redo().as_deref(), Some("Move box"));
        assert_eq!(ed.scene().get(id).unwrap().transform.translation, Vec3::X);
    }

    #[test]
    fn no_op_edits_leave_no_step() {
        let mut ed = Editor::new(Scene::empty("t"));
        ed.edit("Nothing", |_| ());
        assert_eq!(ed.history().undo_label(), None);
        assert!(!ed.is_dirty());
    }

    #[test]
    fn a_drag_undoes_in_one_step() {
        let mut ed = Editor::new(Scene::empty("t"));
        let id = ed.edit("Add box", |s| s.add(cube()));
        for (i, mode) in [Coalesce::Restart, Coalesce::Continue, Coalesce::Continue].into_iter().enumerate() {
            ed.edit_coalescing("drag", mode, "Move box", |s| {
                s.get_mut(id).unwrap().transform.translation = Vec3::splat(i as f32 + 1.0)
            });
        }
        assert_eq!(ed.undo().as_deref(), Some("Move box"));
        assert_eq!(ed.scene().get(id).unwrap().transform.translation, Vec3::ZERO);
        assert_eq!(ed.history().undo_label(), Some("Add box"));
    }

    #[test]
    fn a_new_edit_clears_redo() {
        let mut ed = Editor::new(Scene::empty("t"));
        ed.edit("Add box", |s| s.add(cube()));
        ed.undo();
        ed.edit("Add other", |s| s.add(cube()));
        assert_eq!(ed.redo(), None);
    }
}
