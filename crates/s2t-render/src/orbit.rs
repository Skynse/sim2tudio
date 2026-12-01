//! The viewport's orbit camera, navigated like Blender's: turntable orbit with no clamp, pan, zoom, and the
//! numpad's standard views.

use glam::{Mat3, Mat4, Quat, Vec2, Vec3, Vec4Swizzles};

/// A ray in world space, as cast from the mouse.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    pub origin: Vec3,
    /// Unit length.
    pub dir: Vec3,
}

impl Ray {
    /// Where the ray crosses the plane through `point` with normal `normal`, if it does so in front of the
    /// origin.
    pub fn hit_plane(&self, point: Vec3, normal: Vec3) -> Option<Vec3> {
        let denom = self.dir.dot(normal);
        if denom.abs() < 1e-8 {
            return None;
        }
        let t = (point - self.origin).dot(normal) / denom;
        (t > 0.0).then(|| self.origin + self.dir * t)
    }
}

/// A standard view, as on Blender's numpad.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    /// From -Y looking toward +Y.
    Front,
    Back,
    /// From +X looking toward -X.
    Right,
    Left,
    /// From +Z looking down.
    Top,
    Bottom,
}

impl View {
    /// The camera orientation for this view (the camera looks down its local -Z with +Y up).
    pub fn rotation(self) -> Quat {
        let from_axes = |x: Vec3, y: Vec3, z: Vec3| Quat::from_mat3(&Mat3::from_cols(x, y, z));
        match self {
            View::Top => Quat::IDENTITY,
            View::Bottom => from_axes(Vec3::X, -Vec3::Y, -Vec3::Z),
            View::Front => from_axes(Vec3::X, Vec3::Z, -Vec3::Y),
            View::Back => from_axes(-Vec3::X, Vec3::Z, Vec3::Y),
            View::Right => from_axes(Vec3::Y, Vec3::Z, Vec3::X),
            View::Left => from_axes(-Vec3::Y, Vec3::Z, -Vec3::X),
        }
    }

    /// The view looking at `target` from the side the camera is on now, opposite to this one.
    pub fn opposite(self) -> View {
        match self {
            View::Front => View::Back,
            View::Back => View::Front,
            View::Right => View::Left,
            View::Left => View::Right,
            View::Top => View::Bottom,
            View::Bottom => View::Top,
        }
    }
}

/// A camera orbiting `target` at `distance`, oriented by `rotation` (camera-to-world; the camera looks down
/// its local -Z with +Y up). Orbiting is Blender's turntable: horizontal drags turn about world Z, vertical
/// drags about the camera's own right axis, with no clamp, so the view can roll over the top.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbitCamera {
    pub target: Vec3,
    pub rotation: Quat,
    pub distance: f32,
    /// Vertical field of view in radians.
    pub fov_y: f32,
}

impl Default for OrbitCamera {
    /// Looking at the arm from the front right, a little above the desk.
    fn default() -> Self {
        let target = Vec3::new(0.15, 0.0, 0.1);
        let eye = target + Vec3::new(0.75, 0.5, 0.58);
        Self {
            target,
            rotation: s2t_scene::look_at(eye, target),
            distance: eye.distance(target),
            fov_y: 45f32.to_radians(),
        }
    }
}

impl OrbitCamera {
    const NEAR: f32 = 0.005;
    const FAR: f32 = 200.0;
    /// Radians of turn per pixel dragged.
    const ORBIT_SPEED: f32 = 0.008;

    /// The camera position.
    /// A camera that sees exactly what a scene camera at `pose` sees (a rigid world transform; the camera
    /// looks down its local -Z with +Y up, as MuJoCo's do). The orbit target is put a metre ahead.
    pub fn from_pose(pose: Mat4, fov_y: f32) -> Self {
        let (_, rotation, eye) = pose.to_scale_rotation_translation();
        let rotation = rotation.normalize();
        Self { target: eye - rotation * Vec3::Z, rotation, distance: 1.0, fov_y }
    }

    pub fn eye(&self) -> Vec3 {
        self.target + self.rotation * Vec3::Z * self.distance
    }

    /// World-to-view. The up vector comes from the camera's own orientation, so looking straight down (or
    /// past the pole) is as well-defined as any other view.
    pub fn view(&self) -> Mat4 {
        glam::camera::rh::view::look_to_mat4(self.eye(), self.rotation * -Vec3::Z, self.rotation * Vec3::Y)
    }

    /// View-to-clip for a viewport of this aspect ratio (wgpu depth range 0..1).
    pub fn projection(&self, aspect: f32) -> Mat4 {
        glam::camera::rh::proj::directx::perspective(self.fov_y, aspect.max(1e-3), Self::NEAR, Self::FAR)
    }

    /// Turns the camera around the target by a mouse drag in pixels.
    pub fn orbit(&mut self, drag: Vec2) {
        let turn = Quat::from_rotation_z(-drag.x * Self::ORBIT_SPEED);
        let tilt = Quat::from_rotation_x(-drag.y * Self::ORBIT_SPEED);
        self.rotation = (turn * self.rotation * tilt).normalize();
    }

    /// Snaps to a standard view, keeping the target and distance.
    pub fn set_view(&mut self, view: View) {
        self.rotation = view.rotation();
    }

    /// Looks at the target from directly behind the current view (Blender's numpad 9).
    pub fn flip(&mut self) {
        self.rotation =
            (Quat::from_axis_angle(self.rotation * Vec3::Y, std::f32::consts::PI) * self.rotation).normalize();
    }

    /// Projects a world point to viewport pixels (origin top left), or `None` if it is behind the camera.
    pub fn project(&self, p: Vec3, size: Vec2) -> Option<Vec2> {
        let clip = self.projection(size.x / size.y) * self.view() * p.extend(1.0);
        if clip.w <= Self::NEAR {
            return None;
        }
        let ndc = clip.xy() / clip.w;
        Some(Vec2::new((ndc.x + 1.0) * 0.5 * size.x, (1.0 - ndc.y) * 0.5 * size.y))
    }

    /// Projects a segment to viewport pixels, clipped at the near plane so lines that pass behind the camera
    /// still draw their visible part. `None` if it is entirely behind.
    pub fn project_segment(&self, a: Vec3, b: Vec3, size: Vec2) -> Option<(Vec2, Vec2)> {
        let view = self.view();
        let (mut va, mut vb) = (view.transform_point3(a), view.transform_point3(b));
        // In view space the camera looks down -Z; keep the part with z <= -NEAR.
        let limit = -Self::NEAR * 2.0;
        match (va.z <= limit, vb.z <= limit) {
            (false, false) => return None,
            (true, false) => vb = va + (vb - va) * ((limit - va.z) / (vb.z - va.z)),
            (false, true) => va = vb + (va - vb) * ((limit - vb.z) / (va.z - vb.z)),
            (true, true) => {}
        }
        let proj = self.projection(size.x / size.y);
        let to_px = |v: Vec3| {
            let ndc = proj.project_point3(v);
            Vec2::new((ndc.x + 1.0) * 0.5 * size.x, (1.0 - ndc.y) * 0.5 * size.y)
        };
        Some((to_px(va), to_px(vb)))
    }

    /// The ray through a viewport pixel.
    pub fn ray(&self, px: Vec2, size: Vec2) -> Ray {
        let ndc = Vec2::new(px.x / size.x * 2.0 - 1.0, 1.0 - px.y / size.y * 2.0);
        let inv = (self.projection(size.x / size.y) * self.view()).inverse();
        let near = inv.project_point3(ndc.extend(0.0));
        let far = inv.project_point3(ndc.extend(1.0));
        Ray { origin: near, dir: (far - near).normalize() }
    }

    /// Slides the camera and target sideways by a mouse drag in pixels, so the point under the cursor
    /// follows it.
    pub fn pan(&mut self, drag: Vec2, viewport_height: f32) {
        let view = self.view();
        let right = view.row(0).xyz();
        let up = view.row(1).xyz();
        let per_px = 2.0 * self.distance * (self.fov_y * 0.5).tan() / viewport_height.max(1.0);
        self.target += (-drag.x * right + drag.y * up) * per_px;
    }

    /// Moves toward the target by a vertical mouse drag in pixels (drag up to zoom in), as Ctrl+middle-drag.
    pub fn zoom_drag(&mut self, drag_y: f32) {
        self.zoom(-drag_y / 40.0);
    }

    /// Moves toward the target; positive `steps` zoom in.
    pub fn zoom(&mut self, steps: f32) {
        self.distance = (self.distance * (-steps * 0.1).exp()).clamp(0.02, 100.0);
    }

    /// Centres on a sphere and backs off until it fills the view.
    pub fn frame(&mut self, center: Vec3, radius: f32) {
        self.target = center;
        self.distance = (radius.max(0.01) / (self.fov_y * 0.5).sin()).clamp(0.02, 100.0);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_camera_from_a_pose_sees_what_the_pose_sees() {
        let pose = Mat4::from_rotation_translation(
            Quat::from_rotation_x(0.6) * Quat::from_rotation_z(1.1),
            Vec3::new(0.3, -0.2, 0.5),
        );
        let cam = OrbitCamera::from_pose(pose, 1.0);
        assert!(cam.eye().abs_diff_eq(pose.w_axis.truncate(), 1e-5));
        // The view matrix is the inverse of the pose.
        assert!((cam.view() * pose).abs_diff_eq(Mat4::IDENTITY, 1e-4));
    }

    use super::*;

    #[test]
    fn the_target_projects_to_the_centre() {
        let cam = OrbitCamera::default();
        let size = Vec2::new(800.0, 600.0);
        let px = cam.project(cam.target, size).unwrap();
        assert!(px.abs_diff_eq(size * 0.5, 1e-2));
        assert_eq!(cam.project(cam.eye() + (cam.eye() - cam.target), size), None);
    }

    #[test]
    fn rays_hit_what_projects_under_them() {
        let mut cam = OrbitCamera::default();
        cam.orbit(Vec2::new(80.0, -30.0));
        let size = Vec2::new(640.0, 480.0);
        let p = Vec3::new(0.3, -0.2, 0.0);
        let ray = cam.ray(cam.project(p, size).unwrap(), size);
        let hit = ray.hit_plane(Vec3::ZERO, Vec3::Z).unwrap();
        assert!(hit.abs_diff_eq(p, 1e-3), "{hit}");
    }

    #[test]
    fn segments_are_clipped_at_the_near_plane() {
        let cam = OrbitCamera::default();
        let size = Vec2::new(800.0, 600.0);
        let behind = cam.eye() + (cam.eye() - cam.target);
        let (a, _) = cam.project_segment(cam.target, behind, size).unwrap();
        assert!(a.abs_diff_eq(size * 0.5, 1e-2));
        assert_eq!(cam.project_segment(behind, behind + Vec3::X, size), None);
    }

    #[test]
    fn orbiting_rolls_over_the_pole() {
        let mut cam = OrbitCamera { rotation: View::Front.rotation(), ..Default::default() };
        // A quarter turn up looks straight down; another quarter goes over the top to look from behind.
        let quarter = std::f32::consts::FRAC_PI_2 / OrbitCamera::ORBIT_SPEED;
        cam.orbit(Vec2::new(0.0, quarter));
        assert!(cam.view().is_finite());
        assert!(((cam.eye() - cam.target).normalize() - Vec3::Z).length() < 1e-3, "{}", cam.eye());
        cam.orbit(Vec2::new(0.0, quarter));
        assert!(((cam.eye() - cam.target).normalize() - Vec3::Y).length() < 1e-3, "{}", cam.eye());
        assert!(cam.view().is_finite());
    }

    #[test]
    fn standard_views_look_the_right_way() {
        for (view, from) in [
            (View::Front, -Vec3::Y),
            (View::Right, Vec3::X),
            (View::Top, Vec3::Z),
            (View::Back, Vec3::Y),
            (View::Left, -Vec3::X),
            (View::Bottom, -Vec3::Z),
        ] {
            let rot = view.rotation();
            assert!((rot * Vec3::Z).abs_diff_eq(from, 1e-5), "{view:?} looks from {}", rot * Vec3::Z);
            assert!((rot.length() - 1.0).abs() < 1e-5);
            if from.z == 0.0 {
                assert!((rot * Vec3::Y).abs_diff_eq(Vec3::Z, 1e-5), "{view:?} keeps Z up");
            }
        }
        let mut cam = OrbitCamera { rotation: View::Front.rotation(), ..Default::default() };
        cam.flip();
        assert!(
            cam.rotation.abs_diff_eq(View::Back.rotation(), 1e-4)
                || cam.rotation.abs_diff_eq(-View::Back.rotation(), 1e-4)
        );
    }
}
