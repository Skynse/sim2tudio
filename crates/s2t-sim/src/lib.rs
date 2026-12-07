//! Physics for sim2tudio: compiles a scene document into a MuJoCo model and steps it with mujoco-rs.
//!
//! The scene is the source of truth. [`build`] turns it into an `MjSpec` (the robot's own MJCF plus a geom
//! or body for every collision object and a camera for every camera entity), which compiles to the model
//! the viewport plays and exports to the MJCF the Python worker runs. Nothing here is UI.

mod assets;
mod build;
mod live;
mod sim;

pub use assets::{AssetError, assets_dir, robot_xml};
pub use build::{BuildError, Built, GeomSource, HIDDEN_GROUP, build, build_robot, export_xml};
pub use live::{LiveGeom, LiveGrid, LiveInstance, LiveShape, SURFACE, SlotState, TextureData, read_mesh, read_texture};
pub use sim::{GeomPose, MeshData, Sim, Visual};
