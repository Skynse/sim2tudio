//! Where the bundled robot models live. The app looks in `$S2T_ASSETS`, then in an `assets` folder next to
//! the executable, then in the source tree it was built from, so `cargo run` works without setup.

use s2t_scene::RobotModel;
use std::path::PathBuf;

/// The bundled assets folder couldn't be found.
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum AssetError {
    #[error("can't find the assets folder; set S2T_ASSETS to the sim2tudio assets directory")]
    NotFound,
}

/// The bundled assets folder (the one holding `robots/`).
pub fn assets_dir() -> Result<PathBuf, AssetError> {
    let from_env = std::env::var_os("S2T_ASSETS").map(PathBuf::from);
    let next_to_exe = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("assets")));
    let source_tree = Some(PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets")));
    [from_env, next_to_exe, source_tree]
        .into_iter()
        .flatten()
        .find(|d| d.join("robots").is_dir())
        .ok_or(AssetError::NotFound)
}

/// The MJCF file for a robot model.
pub fn robot_xml(model: RobotModel) -> Result<PathBuf, AssetError> {
    let dir = assets_dir()?;
    Ok(match model {
        RobotModel::So101 => dir.join("robots/so101/so101.xml"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bundled_so101_is_found() {
        assert!(robot_xml(RobotModel::So101).unwrap().is_file());
    }
}
