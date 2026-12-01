//! Development hooks for checking the app without a person at the keyboard. `S2T_RUN=SimPlay,ViewFront`
//! runs commands (by their names in the command table) once the first frame is up, and
//! `S2T_SCREENSHOT=shot.png` saves the window to a PNG after `S2T_SCREENSHOT_DELAY` seconds (default 4)
//! and quits.

use crate::app::App;
use crate::commands::{Command, actions};
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// The hooks' state, read from the environment at startup.
pub struct Capture {
    run: Vec<Command>,
    shot: Option<(PathBuf, Duration)>,
    started: Instant,
    requested: bool,
}

impl Capture {
    /// Reads the hooks from the environment; with neither variable set they do nothing.
    pub fn from_env() -> Self {
        let run = std::env::var("S2T_RUN").unwrap_or_default();
        let run = run
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .filter_map(|name| {
                let found = Command::ALL.iter().copied().find(|c| format!("{c:?}") == name);
                if found.is_none() {
                    eprintln!("sim2tudio: S2T_RUN: no command called {name}");
                }
                found
            })
            .collect();
        let delay = std::env::var("S2T_SCREENSHOT_DELAY").ok().and_then(|s| s.parse().ok()).unwrap_or(4.0);
        let shot = std::env::var_os("S2T_SCREENSHOT").map(|p| (PathBuf::from(p), Duration::from_secs_f64(delay)));
        Self { run, shot, started: Instant::now(), requested: false }
    }

    /// Runs pending commands, asks for the screenshot when it's due, and saves it once it arrives.
    pub fn update(app: &mut App, ctx: &egui::Context) {
        for command in std::mem::take(&mut app.capture.run) {
            actions::run(app, ctx, command, "S2T_RUN");
        }
        let Some((path, delay)) = app.capture.shot.clone() else { return };
        if !app.capture.requested {
            if app.capture.started.elapsed() >= delay {
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
                app.capture.requested = true;
            }
            ctx.request_repaint_after(Duration::from_millis(100));
            return;
        }
        let image = ctx.input(|i| {
            i.events.iter().find_map(|e| match e {
                egui::Event::Screenshot { image, .. } => Some(image.clone()),
                _ => None,
            })
        });
        if let Some(image) = image {
            match save_png(&path, &image) {
                Ok(()) => eprintln!("sim2tudio: saved screenshot to {}", path.display()),
                Err(e) => eprintln!("sim2tudio: couldn't save screenshot to {}: {e}", path.display()),
            }
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        ctx.request_repaint();
    }
}

fn save_png(path: &std::path::Path, image: &egui::ColorImage) -> Result<(), Box<dyn std::error::Error>> {
    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut encoder = png::Encoder::new(file, image.width() as u32, image.height() as u32);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let bytes: Vec<u8> = image.pixels.iter().flat_map(|c| c.to_srgba_unmultiplied()).collect();
    encoder.write_header()?.write_image_data(&bytes)?;
    Ok(())
}
