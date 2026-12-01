//! Metric calibration for splats. A splat from COLMAP has an arbitrary scale and orientation. Rulers fix the
//! scale (you click two points and type the real distance), and levelling fixes the orientation and height
//! (you click points on the desk, and the fitted plane becomes `z = 0`, the plane the robot base sits on).

use crate::{Collider, Ruler, Shape, Transform};
use glam::{Quat, Vec3};

/// Why a calibration couldn't be computed.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum CalibError {
    #[error("no ruler has a real length yet")]
    NoRulers,
    #[error("a ruler's two points are on top of each other")]
    DegenerateRuler,
    #[error("need at least 3 points that aren't on one line to fit a plane")]
    TooFewPoints,
}

/// The scale that best agrees with every ruler, and how far each ruler is from agreeing.
#[derive(Clone, Debug, PartialEq)]
pub struct ScaleFit {
    /// The uniform scale to give the target entity.
    pub scale: f32,
    /// For each ruler with a real length, in order: scaled length minus real length, in metres. A large
    /// residual on one ruler usually means a misplaced click.
    pub residuals_m: Vec<f32>,
}

/// Solves for the uniform scale `s` minimising `sum((s * local_i - real_i)^2)` over rulers with a real
/// length, which is `s = sum(local_i * real_i) / sum(local_i^2)`.
pub fn solve_scale<'a>(rulers: impl IntoIterator<Item = &'a Ruler>) -> Result<ScaleFit, CalibError> {
    let pairs: Vec<(f32, f32)> =
        rulers.into_iter().filter_map(|r| r.real_length_m.map(|real| (r.local_length(), real))).collect();
    if pairs.is_empty() {
        return Err(CalibError::NoRulers);
    }
    if pairs.iter().any(|(local, _)| *local <= f32::EPSILON) {
        return Err(CalibError::DegenerateRuler);
    }
    let num: f32 = pairs.iter().map(|(l, r)| l * r).sum();
    let den: f32 = pairs.iter().map(|(l, _)| l * l).sum();
    let scale = num / den;
    Ok(ScaleFit { scale, residuals_m: pairs.iter().map(|(l, r)| scale * l - r).collect() })
}

/// A least-squares plane through some points.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plane {
    pub centroid: Vec3,
    /// Unit normal; its sign is arbitrary.
    pub normal: Vec3,
    /// Root-mean-square distance of the points from the plane.
    pub rms: f32,
}

/// Fits a plane by principal component analysis: the normal is the direction of least variance.
pub fn fit_plane(points: &[Vec3]) -> Result<Plane, CalibError> {
    if points.len() < 3 {
        return Err(CalibError::TooFewPoints);
    }
    let centroid = points.iter().copied().sum::<Vec3>() / points.len() as f32;
    let mut cov = nalgebra::Matrix3::<f64>::zeros();
    for p in points {
        let d = (*p - centroid).as_dvec3();
        let d = nalgebra::Vector3::new(d.x, d.y, d.z);
        cov += d * d.transpose();
    }
    let eig = nalgebra::SymmetricEigen::new(cov);
    let mut order = [0, 1, 2];
    order.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));
    // Collinear points spread along one axis only, leaving two near-zero eigenvalues.
    if eig.eigenvalues[order[1]] <= 1e-12 * eig.eigenvalues[order[2]].max(1e-30) {
        return Err(CalibError::TooFewPoints);
    }
    let n = eig.eigenvectors.column(order[0]);
    let normal = Vec3::new(n.x as f32, n.y as f32, n.z as f32).normalize();
    let rms = (points.iter().map(|p| (*p - centroid).dot(normal).powi(2)).sum::<f32>() / points.len() as f32).sqrt();
    Ok(Plane { centroid, normal, rms })
}

/// The result of levelling a splat on its desk.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Level {
    /// The splat's new transform: the desk plane is horizontal at `z = 0`, and scale and horizontal position
    /// are kept.
    pub transform: Transform,
    /// How flat the clicked points were, in metres at the current scale.
    pub rms_m: f32,
}

/// Levels a splat so the plane through `points_local` (clicked on the desk, in the splat's local frame)
/// becomes the world plane `z = 0`. Of the two possible normals, the one closer to the splat's current
/// up direction is taken as up, so levelling an already-level splat never flips it upside down.
pub fn level_splat(current: &Transform, points_local: &[Vec3]) -> Result<Level, CalibError> {
    let plane = fit_plane(points_local)?;
    let up_local = (current.rotation.inverse() * Vec3::Z).normalize();
    let normal = if plane.normal.dot(up_local) < 0.0 { -plane.normal } else { plane.normal };

    // Tilt the current orientation just enough to bring the desk normal to world +Z; heading is kept.
    let normal_world = current.rotation * normal;
    let rotation = (Quat::from_rotation_arc(normal_world, Vec3::Z) * current.rotation).normalize();

    let mut transform = Transform { rotation, ..*current };
    let centroid_world = transform.apply(plane.centroid);
    transform.translation.z -= centroid_world.z;
    Ok(Level { transform, rms_m: plane.rms * current.scale.max_element() })
}

/// A similarity transform (uniform scale, rotation, translation) that best maps one point set onto
/// another, and how well it fits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimilarityFit {
    /// The transform taking source points to target points; its scale is uniform.
    pub transform: Transform,
    /// Root-mean-square distance between mapped source points and their targets, in target units.
    pub rms: f32,
}

/// Fits the similarity transform taking `source[i]` to `target[i]` in the least-squares sense (Umeyama's
/// method). Used to register a splat against the true-scale robot model: click matching points on the arm
/// in the splat (`source`, splat-local) and on the MJCF arm (`target`, world metres), and the result is the
/// splat's transform, giving metric scale, orientation and the robot base as origin in one step.
pub fn fit_similarity(source: &[Vec3], target: &[Vec3]) -> Result<SimilarityFit, CalibError> {
    use nalgebra::{Matrix3, Vector3};
    if source.len() != target.len() || source.len() < 3 {
        return Err(CalibError::TooFewPoints);
    }
    let n = source.len() as f64;
    let v = |p: &Vec3| Vector3::new(p.x as f64, p.y as f64, p.z as f64);
    let mu_s = source.iter().map(v).sum::<Vector3<f64>>() / n;
    let mu_t = target.iter().map(v).sum::<Vector3<f64>>() / n;
    let var_s = source.iter().map(|p| (v(p) - mu_s).norm_squared()).sum::<f64>() / n;
    let cov =
        source.iter().zip(target).map(|(s, t)| (v(t) - mu_t) * (v(s) - mu_s).transpose()).sum::<Matrix3<f64>>() / n;
    let svd = cov.svd(true, true);
    let (Some(u), Some(vt)) = (svd.u, svd.v_t) else { return Err(CalibError::TooFewPoints) };
    // Three points on a line leave rotation about that line undetermined.
    let sv = svd.singular_values;
    let mut order = [0, 1, 2];
    order.sort_by(|&a, &b| sv[b].total_cmp(&sv[a]));
    if var_s <= 1e-18 || sv[order[1]] <= 1e-9 * sv[order[0]] {
        return Err(CalibError::TooFewPoints);
    }
    // Guard against a reflection.
    let mut d = Matrix3::identity();
    if (u * vt).determinant() < 0.0 {
        d[(2, 2)] = -1.0;
    }
    let r = u * d * vt;
    let scale =
        (svd.singular_values.iter().zip([d[(0, 0)], d[(1, 1)], d[(2, 2)]]).map(|(s, k)| s * k).sum::<f64>()) / var_s;
    let t = mu_t - scale * r * mu_s;
    let rot = nalgebra::Rotation3::from_matrix_unchecked(r);
    let q = nalgebra::UnitQuaternion::from_rotation_matrix(&rot);
    let transform = Transform {
        translation: Vec3::new(t.x as f32, t.y as f32, t.z as f32),
        rotation: Quat::from_xyzw(q.i as f32, q.j as f32, q.k as f32, q.w as f32).normalize(),
        scale: Vec3::splat(scale as f32),
    };
    let rms = (source.iter().zip(target).map(|(s, t)| transform.apply(*s).distance_squared(*t)).sum::<f32>()
        / source.len() as f32)
        .sqrt();
    Ok(SimilarityFit { transform, rms })
}

/// Where the robot base sits, from tape-measure offsets against the desk's edges: `corner` is a desk corner,
/// `along` any point further along one edge from it, and `inside` any point on the desk (which says which
/// side of that edge is the desk). The base is `along_m` metres along the edge and `inward_m` metres in from
/// it, and the robot's +X (its forward) points straight into the desk, turned by `yaw` radians about +Z.
///
/// All points are in world space after levelling, and the result sits on the desk plane at the corner's
/// height.
pub fn base_from_edges(
    corner: Vec3,
    along: Vec3,
    inside: Vec3,
    along_m: f32,
    inward_m: f32,
    yaw: f32,
) -> Result<Transform, CalibError> {
    let flat = |v: Vec3| Vec3::new(v.x, v.y, 0.0);
    let u = flat(along - corner);
    if u.length() < 1e-6 {
        return Err(CalibError::TooFewPoints);
    }
    let u = u.normalize();
    let mut v = Vec3::Z.cross(u);
    let side = flat(inside - corner).dot(v);
    if side.abs() < 1e-6 {
        return Err(CalibError::TooFewPoints);
    }
    if side < 0.0 {
        v = -v;
    }
    let translation = corner + u * along_m + v * inward_m;
    let heading = v.y.atan2(v.x) + yaw;
    Ok(Transform { translation, rotation: Quat::from_rotation_z(heading), scale: Vec3::ONE })
}

/// A static box collider for the desk: its top at `z = 0` and covering the clicked points (world frame), with
/// a small margin.
pub fn suggest_desk_collider(points_world: &[Vec3]) -> (Transform, Collider) {
    const THICKNESS: f32 = 0.04;
    const MARGIN: f32 = 0.05;
    let (min, max) = points_world
        .iter()
        .fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
    let half_xy = ((max - min) * 0.5).truncate() + MARGIN;
    let centre = (min + max) * 0.5;
    let shape = Shape::Box { half_extents: half_xy.extend(THICKNESS * 0.5) };
    (Transform::from_translation(Vec3::new(centre.x, centre.y, -THICKNESS * 0.5)), Collider::fixed(shape))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::EntityId;

    fn ruler(len: f32, real: Option<f32>) -> Ruler {
        Ruler { target: EntityId::new(), a: Vec3::ZERO, b: Vec3::new(len, 0.0, 0.0), real_length_m: real }
    }

    #[test]
    fn one_ruler_sets_the_scale_exactly() {
        let fit = solve_scale(&[ruler(4.0, Some(1.2))]).unwrap();
        assert!((fit.scale - 0.3).abs() < 1e-6);
        assert!(fit.residuals_m[0].abs() < 1e-6);
    }

    #[test]
    fn a_bad_ruler_stands_out_in_the_residuals() {
        let rulers = [ruler(2.0, Some(1.0)), ruler(4.0, Some(2.0)), ruler(1.0, Some(0.9))];
        let fit = solve_scale(&rulers).unwrap();
        let worst = fit.residuals_m.iter().map(|r| r.abs()).enumerate().max_by(|a, b| a.1.total_cmp(&b.1));
        assert_eq!(worst.unwrap().0, 2);
    }

    #[test]
    fn rulers_without_lengths_are_ignored() {
        assert_eq!(solve_scale(&[ruler(1.0, None)]), Err(CalibError::NoRulers));
        assert_eq!(solve_scale(&[ruler(0.0, Some(1.0))]), Err(CalibError::DegenerateRuler));
    }

    #[test]
    fn plane_fit_finds_the_normal() {
        let tilt = Quat::from_rotation_x(0.4);
        let pts: Vec<Vec3> = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.5, 0.3)]
            .map(|(x, y)| tilt * Vec3::new(x, y, 0.0))
            .into();
        let plane = fit_plane(&pts).unwrap();
        assert!(plane.normal.dot(tilt * Vec3::Z).abs() > 0.9999);
        assert!(plane.rms < 1e-5);
        assert_eq!(fit_plane(&[Vec3::ZERO, Vec3::X, Vec3::X * 2.0]), Err(CalibError::TooFewPoints));
    }

    #[test]
    fn levelling_puts_the_desk_at_z_zero() {
        // A splat that is scaled, tilted and offset; its desk is the local plane y = 2 (COLMAP-style, Y up).
        let current = Transform {
            translation: Vec3::new(0.3, -0.2, 1.5),
            rotation: Quat::from_rotation_x(std::f32::consts::FRAC_PI_2 + 0.2),
            scale: Vec3::splat(0.5),
        };
        let desk: Vec<Vec3> =
            [(0.0, 0.0), (3.0, 0.0), (0.0, 2.0), (3.0, 2.0), (1.0, 1.0)].map(|(x, z)| Vec3::new(x, 2.0, z)).into();
        let level = level_splat(&current, &desk).unwrap();
        for p in &desk {
            assert!(level.transform.apply(*p).z.abs() < 1e-4, "{p} -> {}", level.transform.apply(*p));
        }
        // Something above the desk in the splat stays above it.
        assert!(level.transform.apply(Vec3::new(1.0, 3.0, 1.0)).z > 0.0);
        assert_eq!(level.transform.scale, current.scale);
    }

    #[test]
    fn similarity_fit_recovers_scale_rotation_and_offset() {
        let truth = Transform {
            translation: Vec3::new(0.2, -0.1, 0.05),
            rotation: Quat::from_euler(glam::EulerRot::XYZ, 1.4, -0.3, 2.0),
            scale: Vec3::splat(0.137),
        };
        let source = [
            Vec3::ZERO,
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 2.0, 0.0),
            Vec3::new(0.3, 0.4, 1.5),
            Vec3::new(-1.0, 0.5, 0.2),
        ];
        let target: Vec<Vec3> = source.iter().map(|p| truth.apply(*p)).collect();
        let fit = fit_similarity(&source, &target).unwrap();
        assert!((fit.transform.scale.x - 0.137).abs() < 1e-4, "{}", fit.transform.scale);
        assert!(
            fit.transform.rotation.abs_diff_eq(truth.rotation, 1e-4)
                || fit.transform.rotation.abs_diff_eq(-truth.rotation, 1e-4)
        );
        assert!(fit.transform.translation.abs_diff_eq(truth.translation, 1e-4));
        assert!(fit.rms < 1e-4);
    }

    #[test]
    fn similarity_fit_needs_three_spread_points() {
        let line = [Vec3::ZERO, Vec3::X, Vec3::X * 2.0];
        assert_eq!(fit_similarity(&line, &line), Err(CalibError::TooFewPoints));
        assert_eq!(fit_similarity(&line[..2], &line[..2]), Err(CalibError::TooFewPoints));
    }

    #[test]
    fn base_offsets_follow_the_edges() {
        // Corner at (1, 1); the edge runs toward -X; the desk lies toward -Y from it.
        let corner = Vec3::new(1.0, 1.0, 0.0);
        let base = base_from_edges(corner, Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.5, 0.2, 0.0), 0.3, 0.1, 0.0).unwrap();
        assert!(base.translation.abs_diff_eq(Vec3::new(0.7, 0.9, 0.0), 1e-5), "{}", base.translation);
        // Forward points into the desk (-Y).
        assert!((base.rotation * Vec3::X).abs_diff_eq(-Vec3::Y, 1e-5));
        let turned = base_from_edges(
            corner,
            Vec3::ZERO.with_y(1.0),
            Vec3::new(0.5, 0.2, 0.0),
            0.3,
            0.1,
            std::f32::consts::FRAC_PI_2,
        )
        .unwrap();
        assert!((turned.rotation * Vec3::X).abs_diff_eq(Vec3::X, 1e-5));
        assert_eq!(base_from_edges(corner, corner, Vec3::ZERO, 0.0, 0.0, 0.0), Err(CalibError::TooFewPoints));
    }

    #[test]
    fn desk_collider_top_is_flush_with_z_zero() {
        let (t, c) = suggest_desk_collider(&[Vec3::new(-0.5, -0.3, 0.0), Vec3::new(0.7, 0.4, 0.0)]);
        let Shape::Box { half_extents } = c.shape else { panic!("expected a box") };
        assert!((t.translation.z + half_extents.z).abs() < 1e-6);
        assert!((half_extents.x - 0.65).abs() < 1e-6);
    }
}
