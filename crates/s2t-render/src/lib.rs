//! Viewport rendering for the studio: Gaussian splats on the GPU (through `wgpu-3dgs-viewer`), the orbit
//! camera with its projection and picking rays, and the line wireframes that show collision objects, camera
//! frustums and rulers over the splat. Nothing here depends on the UI library.

mod mesh;
mod orbit;
mod overlay;
mod pick;
mod splat;
mod target;
mod wire;

pub use mesh::{MeshInstance, MeshRenderer, Vertex, flat_vertices, mip_chain};
pub use orbit::{OrbitCamera, Ray, View};
pub use overlay::{draw_line, draw_segments};
pub use pick::{distance_to_segment, point_at, ray_hit_shape, screen_distance};
pub use splat::{SplatCloud, SplatError, SplatRenderer, pick_splat, robust_bounds, sample_points};
pub use target::Target;
pub use wire::{Segment, entity_lines, frustum_lines, shape_lines};
