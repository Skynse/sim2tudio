//! sim2tudio: a small studio for sim-to-real robot learning. Import a splat of your desk, give it real-world
//! scale, add collision objects and cameras, generate demos and train VLAs. Agents drive the open window over
//! MCP (`sim2tudio mcp` is the stdio bridge to it).

mod api;
mod app;
mod capture;
mod commands;
mod jobs;
mod live;
mod panels;
mod physics;
mod policy;
mod recorder;
mod splats;
mod teleop;
mod tiles;
mod ui;

/// What plugs into the studio: the MCP server, for now.
fn extensions() -> Vec<Box<dyn s2t_api::Extension>> {
    vec![Box::new(s2t_mcp::Mcp)]
}

fn main() -> eframe::Result {
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    if args.first().is_some_and(|a| a == "export") {
        std::process::exit(export(&args[1..]));
    }
    // `sim2tudio mcp` and other extension commands run without a window.
    let text: Vec<String> = args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
    for extension in extensions() {
        if let Some(code) = extension.run_cli(&text) {
            std::process::exit(code);
        }
    }
    let path = args.first().map(std::path::PathBuf::from);
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("sim2tudio")
            .with_app_id("sim2tudio")
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([960.0, 600.0]),
        renderer: eframe::Renderer::Wgpu,
        wgpu_options: wgpu_options(),
        ..Default::default()
    };
    eframe::run_native("sim2tudio", options, Box::new(move |cc| Ok(Box::new(app::App::new(cc, path, extensions())))))
}

/// `sim2tudio export <scene.s2t.json> <dir>`: writes the worker's render bundle (the scene as MJCF, the
/// splat and the cameras) without opening a window, for agents and scripts.
fn export(args: &[std::ffi::OsString]) -> i32 {
    let [scene, dir] = args else {
        eprintln!("usage: sim2tudio export <scene.s2t.json> <dir>");
        return 2;
    };
    let result = s2t_scene::Scene::load(std::path::Path::new(scene))
        .map_err(|e| e.to_string())
        .and_then(|scene| s2t_jobs::write_bundle(&scene, None, std::path::Path::new(dir)).map_err(|e| e.to_string()));
    match result {
        Ok(bundle) => {
            println!("{}", bundle.display());
            0
        }
        Err(e) => {
            eprintln!("sim2tudio: {e}");
            1
        }
    }
}

/// Asks for the adapter's own limits instead of wgpu's conservative defaults: a desk splat is around 1.5M
/// Gaussians, several hundred megabytes in one storage buffer, far over the default 128 MB binding limit.
fn wgpu_options() -> eframe::egui_wgpu::WgpuConfiguration {
    use eframe::egui_wgpu::{WgpuConfiguration, WgpuSetup, WgpuSetupCreateNew};
    use std::sync::Arc;
    let mut setup = WgpuSetupCreateNew::without_display_handle();
    setup.power_preference = eframe::wgpu::PowerPreference::HighPerformance;
    setup.device_descriptor = Arc::new(|adapter| {
        let mut limits = adapter.limits();
        limits.max_texture_dimension_2d = limits.max_texture_dimension_2d.max(8192);
        eframe::wgpu::DeviceDescriptor {
            label: Some("sim2tudio device"),
            required_limits: limits,
            ..Default::default()
        }
    });
    WgpuConfiguration { wgpu_setup: WgpuSetup::CreateNew(setup), ..Default::default() }
}
