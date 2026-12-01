//! Clicking on things in 3D: the nearest wireframe under the cursor for selection, and the nearest surface
//! under the cursor for placing ruler and level points. Splats get their own picking once they render.

use crate::{OrbitCamera, Ray, Segment};
use glam::{Mat4, Vec2, Vec3};
use s2t_scene::Shape;

/// Distance in pixels from `p` to the screen segment `a`–`b`.
pub fn distance_to_segment(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let t = if ab.length_squared() > 0.0 { ((p - a).dot(ab) / ab.length_squared()).clamp(0.0, 1.0) } else { 0.0 };
    p.distance(a + ab * t)
}

/// How close, in pixels, the cursor at `px` is to any of `lines`.
pub fn screen_distance(cam: &OrbitCamera, lines: &[Segment], px: Vec2, size: Vec2) -> f32 {
    lines
        .iter()
        .filter_map(|[a, b]| cam.project_segment(*a, *b, size))
        .map(|(a, b)| distance_to_segment(px, a, b))
        .fold(f32::INFINITY, f32::min)
}

/// Where `ray` first hits `shape` placed by `world`, as a distance along the ray. Round shapes are treated
/// as their bounding box, which is close enough for dropping a ruler point on them.
pub fn ray_hit_shape(ray: &Ray, shape: &Shape, world: Mat4) -> Option<f32> {
    let inv = world.inverse();
    let o = inv.transform_point3(ray.origin);
    let d = inv.transform_vector3(ray.dir);
    let h = shape.half_bounds();
    let t = if let Shape::Plane { .. } = shape {
        if d.z.abs() < 1e-9 {
            return None;
        }
        let t = -o.z / d.z;
        let p = o + d * t;
        (p.x.abs() <= h.x && p.y.abs() <= h.y).then_some(t)?
    } else {
        // Slab test against the box [-h, h].
        let (mut t0, mut t1) = (f32::NEG_INFINITY, f32::INFINITY);
        for i in 0..3 {
            if d[i].abs() < 1e-12 {
                if o[i].abs() > h[i] {
                    return None;
                }
                continue;
            }
            let (a, b) = ((-h[i] - o[i]) / d[i], (h[i] - o[i]) / d[i]);
            t0 = t0.max(a.min(b));
            t1 = t1.min(a.max(b));
        }
        if t0 > t1 || t1 < 0.0 {
            return None;
        }
        if t0 >= 0.0 { t0 } else { t1 }
    };
    // `t` is in local units; convert to a world distance.
    (t >= 0.0).then(|| world.transform_vector3(d * t).length())
}

/// The world point a distance `t` along the ray.
pub fn point_at(ray: &Ray, t: f32) -> Vec3 {
    ray.origin + ray.dir * t
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;

    #[test]
    fn segment_distance() {
        let (a, b) = (Vec2::ZERO, Vec2::new(10.0, 0.0));
        assert_eq!(distance_to_segment(Vec2::new(5.0, 3.0), a, b), 3.0);
        assert_eq!(distance_to_segment(Vec2::new(-4.0, 3.0), a, b), 5.0);
    }

    #[test]
    fn rays_hit_the_top_of_a_rotated_scaled_box() {
        let shape = Shape::Box { half_extents: Vec3::new(0.5, 0.5, 0.1) };
        let world = Mat4::from_rotation_translation(Quat::from_rotation_z(0.8), Vec3::new(1.0, 2.0, -0.1));
        let ray = Ray { origin: Vec3::new(1.1, 2.1, 5.0), dir: -Vec3::Z };
        let t = ray_hit_shape(&ray, &shape, world).unwrap();
        assert!(point_at(&ray, t).z.abs() < 1e-5);
        let miss = Ray { origin: Vec3::new(5.0, 5.0, 5.0), dir: -Vec3::Z };
        assert_eq!(ray_hit_shape(&miss, &shape, world), None);
    }

    #[test]
    fn rays_hit_finite_planes_only_inside() {
        let plane = Shape::Plane { half_size: Vec2::splat(1.0) };
        let down = |x: f32| Ray { origin: Vec3::new(x, 0.0, 1.0), dir: -Vec3::Z };
        assert!(ray_hit_shape(&down(0.5), &plane, Mat4::IDENTITY).is_some());
        assert_eq!(ray_hit_shape(&down(1.5), &plane, Mat4::IDENTITY), None);
    }
}
