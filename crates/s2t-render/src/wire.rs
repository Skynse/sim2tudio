//! Line wireframes for things a splat can't show: collision objects, splat erasers, camera frustums and rulers. Shapes are
//! traced in their own frame and then moved into the world by the entity's matrix.

use glam::{Mat4, Vec3};
use s2t_scene::{Camera, EntityKind, Shape};
use std::f32::consts::TAU;

/// One line segment in world space.
pub type Segment = [Vec3; 2];

const CIRCLE: usize = 32;

fn circle(out: &mut Vec<Segment>, center: Vec3, a: Vec3, b: Vec3, from: f32, to: f32) {
    let steps = ((CIRCLE as f32) * (to - from).abs() / TAU).ceil().max(1.0) as usize;
    let at = |t: f32| center + a * t.cos() + b * t.sin();
    for i in 0..steps {
        let t0 = from + (to - from) * i as f32 / steps as f32;
        let t1 = from + (to - from) * (i + 1) as f32 / steps as f32;
        out.push([at(t0), at(t1)]);
    }
}

/// The wireframe of a shape in its own frame.
pub fn shape_lines(shape: &Shape) -> Vec<Segment> {
    let mut out = Vec::new();
    match *shape {
        Shape::Box { half_extents: h } => {
            let c = |x: f32, y: f32, z: f32| Vec3::new(x * h.x, y * h.y, z * h.z);
            for (x, y) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                out.push([c(x, y, -1.0), c(x, y, 1.0)]);
            }
            for z in [-1.0, 1.0] {
                out.push([c(-1.0, -1.0, z), c(1.0, -1.0, z)]);
                out.push([c(1.0, -1.0, z), c(1.0, 1.0, z)]);
                out.push([c(1.0, 1.0, z), c(-1.0, 1.0, z)]);
                out.push([c(-1.0, 1.0, z), c(-1.0, -1.0, z)]);
            }
        }
        Shape::Sphere { radius: r } => {
            circle(&mut out, Vec3::ZERO, Vec3::X * r, Vec3::Y * r, 0.0, TAU);
            circle(&mut out, Vec3::ZERO, Vec3::X * r, Vec3::Z * r, 0.0, TAU);
            circle(&mut out, Vec3::ZERO, Vec3::Y * r, Vec3::Z * r, 0.0, TAU);
        }
        Shape::Cylinder { radius: r, half_length: l } => {
            for z in [-l, l] {
                circle(&mut out, Vec3::Z * z, Vec3::X * r, Vec3::Y * r, 0.0, TAU);
            }
            for d in [Vec3::X, Vec3::Y, -Vec3::X, -Vec3::Y] {
                out.push([d * r - Vec3::Z * l, d * r + Vec3::Z * l]);
            }
        }
        Shape::Capsule { radius: r, half_length: l } => {
            for z in [-l, l] {
                circle(&mut out, Vec3::Z * z, Vec3::X * r, Vec3::Y * r, 0.0, TAU);
            }
            for d in [Vec3::X, Vec3::Y, -Vec3::X, -Vec3::Y] {
                out.push([d * r - Vec3::Z * l, d * r + Vec3::Z * l]);
            }
            for side in [Vec3::X, Vec3::Y] {
                circle(&mut out, Vec3::Z * l, side * r, Vec3::Z * r, 0.0, TAU / 2.0);
                circle(&mut out, -Vec3::Z * l, side * r, -Vec3::Z * r, 0.0, TAU / 2.0);
            }
        }
        Shape::Plane { .. } => {
            let h = shape.half_bounds();
            const LINES: usize = 10;
            for i in 0..=LINES {
                let t = i as f32 / LINES as f32 * 2.0 - 1.0;
                out.push([Vec3::new(t * h.x, -h.y, 0.0), Vec3::new(t * h.x, h.y, 0.0)]);
                out.push([Vec3::new(-h.x, t * h.y, 0.0), Vec3::new(h.x, t * h.y, 0.0)]);
            }
        }
    }
    out
}

/// A camera's view pyramid out to `depth` metres in its own frame (looking down -Z, +Y up), with a small
/// tick on top so you can tell which way is up.
pub fn frustum_lines(camera: &Camera, depth: f32) -> Vec<Segment> {
    let hy = (camera.fov_y_deg.to_radians() * 0.5).tan() * depth;
    let hx = hy * camera.aspect();
    let c = [
        Vec3::new(-hx, -hy, -depth),
        Vec3::new(hx, -hy, -depth),
        Vec3::new(hx, hy, -depth),
        Vec3::new(-hx, hy, -depth),
    ];
    let mut out: Vec<Segment> = c.iter().map(|p| [Vec3::ZERO, *p]).collect();
    for i in 0..4 {
        out.push([c[i], c[(i + 1) % 4]]);
    }
    let top = Vec3::new(0.0, hy * 1.4, -depth);
    out.push([c[3], top]);
    out.push([top, c[2]]);
    out
}

/// The wireframe of an entity in world space, given its local-to-world matrix. Splats, meshes and robots
/// draw themselves and get only a small axis tripod here.
pub fn entity_lines(kind: &EntityKind, world: Mat4) -> Vec<Segment> {
    let local = match kind {
        EntityKind::Collider(c) => shape_lines(&c.shape),
        EntityKind::Camera(c) => frustum_lines(c, 0.06),
        EntityKind::Ruler(r) => vec![[r.a, r.b]],
        EntityKind::Eraser(e) => {
            let mut lines = shape_lines(&e.shape);
            if let Shape::Plane { .. } = e.shape {
                // A tick on the side the plane erases (local -Z).
                lines.push([Vec3::ZERO, -Vec3::Z * 0.05]);
            }
            lines
        }
        EntityKind::Splat(_) | EntityKind::Mesh(_) | EntityKind::Robot(_) => {
            vec![[Vec3::ZERO, Vec3::X * 0.05], [Vec3::ZERO, Vec3::Y * 0.05], [Vec3::ZERO, Vec3::Z * 0.05]]
        }
    };
    local.into_iter().map(|[a, b]| [world.transform_point3(a), world.transform_point3(b)]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec2;

    fn bounds(lines: &[Segment]) -> (Vec3, Vec3) {
        lines.iter().flatten().fold((Vec3::MAX, Vec3::MIN), |(lo, hi), p| (lo.min(*p), hi.max(*p)))
    }

    #[test]
    fn wireframes_fill_the_shape_bounds() {
        for shape in Shape::DEFAULTS {
            let (lo, hi) = bounds(&shape_lines(&shape));
            let h = shape.half_bounds();
            assert!(hi.abs_diff_eq(h, 1e-4), "{shape:?}: {hi} vs {h}");
            assert!(lo.abs_diff_eq(-h, 1e-4), "{shape:?}: {lo} vs {}", -h);
        }
        assert_eq!(shape_lines(&Shape::Box { half_extents: Vec3::ONE }).len(), 12);
        assert!(!shape_lines(&Shape::Plane { half_size: Vec2::ZERO }).is_empty());
    }

    #[test]
    fn frustums_open_down_minus_z() {
        let cam = Camera { fov_y_deg: 90.0, width: 200, height: 100, mount: s2t_scene::Mount::World };
        let (lo, hi) = bounds(&frustum_lines(&cam, 1.0));
        assert!((lo.z + 1.0).abs() < 1e-5 && hi.z.abs() < 1e-5);
        assert!((hi.x - 2.0).abs() < 1e-4, "aspect 2 at 90 degrees gives half width 2, got {}", hi.x);
    }
}
