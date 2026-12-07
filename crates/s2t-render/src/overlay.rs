//! Lines drawn straight into an RGBA image: the wireframes (colliders, erasers, camera frustums) laid over an
//! offscreen render, so a picture handed to an agent shows the same outlines the viewport does.

use crate::{OrbitCamera, Segment};
use glam::Vec2;

/// Draws world-space `segments`, seen through `camera`, into a tightly packed RGBA8 image of `width` by
/// `height` pixels. Segments behind the camera are clipped as the viewport clips them.
pub fn draw_segments(
    rgba: &mut [u8],
    width: u32,
    height: u32,
    camera: &OrbitCamera,
    segments: &[Segment],
    color: [u8; 4],
) {
    let size = Vec2::new(width as f32, height as f32);
    for [a, b] in segments {
        if let Some((a, b)) = camera.project_segment(*a, *b, size) {
            draw_line(rgba, width, height, a, b, color);
        }
    }
}

/// A one-pixel line from `a` to `b` (pixel coordinates), clipped to the image.
pub fn draw_line(rgba: &mut [u8], width: u32, height: u32, a: Vec2, b: Vec2, color: [u8; 4]) {
    let steps = (b - a).abs().max_element().ceil().clamp(1.0, 16_384.0) as usize;
    for i in 0..=steps {
        let p = a + (b - a) * (i as f32 / steps as f32);
        let (x, y) = (p.x.round(), p.y.round());
        if x < 0.0 || y < 0.0 || x >= width as f32 || y >= height as f32 {
            continue;
        }
        let at = (y as usize * width as usize + x as usize) * 4;
        rgba[at..at + 4].copy_from_slice(&color);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn a_line_colours_the_pixels_between_its_ends_and_nothing_outside() {
        let mut img = vec![0u8; 8 * 4 * 4];
        draw_line(&mut img, 8, 4, Vec2::new(1.0, 2.0), Vec2::new(5.0, 2.0), [255, 0, 0, 255]);
        let red = |x: usize, y: usize| img[(y * 8 + x) * 4] == 255;
        assert!((1..=5).all(|x| red(x, 2)));
        assert!(!red(0, 2) && !red(6, 2) && !red(3, 1));
        // Off-image ends are clipped rather than wrapping or panicking.
        draw_line(&mut img, 8, 4, Vec2::new(-20.0, 0.0), Vec2::new(30.0, 0.0), [0, 255, 0, 255]);
        assert!((0..8).all(|x| img[x * 4 + 1] == 255));
    }

    #[test]
    fn segments_are_projected_through_the_camera() {
        // Looking straight down from 1 m: a segment through the target crosses the middle of the image.
        let camera = OrbitCamera {
            target: Vec3::ZERO,
            rotation: s2t_scene::look_at(Vec3::new(0.0, -1e-4, 1.0), Vec3::ZERO),
            distance: 1.0,
            fov_y: 1.0,
        };
        let mut img = vec![0u8; 32 * 32 * 4];
        draw_segments(&mut img, 32, 32, &camera, &[[Vec3::new(-0.1, 0.0, 0.0), Vec3::new(0.1, 0.0, 0.0)]], [9; 4]);
        assert_eq!(img[(16 * 32 + 16) * 4], 9);
        assert_eq!(img[(2 * 32 + 2) * 4], 0);
    }
}
