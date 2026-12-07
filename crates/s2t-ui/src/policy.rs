//! The Policy View: what each camera's images will look like in a dataset, rendered by the Python worker
//! (MuJoCo composited over gsplat) from a bundle of the scene as it is now, in the running simulation's
//! state if one is running. Rendering runs on a thread; the tab shows the images when they arrive.

use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Instant;

/// What the render thread sends back: the images it wrote, or why it failed.
type RenderResult = Result<Vec<PathBuf>, String>;

/// The Policy View's state.
#[derive(Default)]
pub struct Policy {
    pending: Option<(mpsc::Receiver<RenderResult>, Instant)>,
    /// Camera name and texture, in render order.
    pub images: Vec<(String, egui::TextureHandle)>,
    pub error: Option<String>,
    /// How long the last render took, in seconds.
    pub took: Option<f32>,
}

/// Where bundles and images go: a per-user cache folder, not the scene's folder.
pub fn work_dir() -> PathBuf {
    std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .unwrap_or_else(std::env::temp_dir)
        .join("sim2tudio/policy-view")
}

impl Policy {
    /// Whether a render is running.
    pub fn busy(&self) -> bool {
        self.pending.is_some()
    }

    /// Starts rendering every camera of `scene`, in `qpos` if given.
    pub fn start(&mut self, scene: &s2t_scene::Scene, qpos: Option<Vec<f64>>) -> Result<(), String> {
        let dir = work_dir();
        let bundle = s2t_jobs::write_bundle(scene, qpos, &dir).map_err(|e| e.to_string())?;
        let out = dir.join("images");
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(s2t_jobs::render(&bundle, &[], &out).map_err(|e| e.to_string()));
        });
        self.pending = Some((rx, Instant::now()));
        self.error = None;
        Ok(())
    }

    /// Picks up a finished render. Returns a line for the console when one finished.
    pub fn poll(&mut self, ctx: &egui::Context) -> Option<Result<String, String>> {
        let (rx, started) = self.pending.as_ref()?;
        let result = match rx.try_recv() {
            Ok(r) => r,
            Err(mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(std::time::Duration::from_millis(200));
                return None;
            }
            Err(mpsc::TryRecvError::Disconnected) => Err("the render thread stopped".into()),
        };
        self.took = Some(started.elapsed().as_secs_f32());
        self.pending = None;
        let loaded = result.and_then(|paths| paths.iter().map(|p| load(ctx, p)).collect::<Result<Vec<_>, String>>());
        match loaded {
            Ok(images) => {
                let n = images.len();
                self.images = images;
                Some(Ok(format!("Rendered {n} policy views in {:.1} s", self.took.unwrap_or(0.0))))
            }
            Err(e) => {
                self.error = Some(e.clone());
                Some(Err(e))
            }
        }
    }
}

/// Reads one of the worker's PNGs into a texture named after its camera.
fn load(ctx: &egui::Context, path: &Path) -> Result<(String, egui::TextureHandle), String> {
    let name = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    Ok((name.clone(), load_png(ctx, path, &format!("policy-{name}"))?))
}

/// Reads a PNG the worker wrote into a texture called `texture`.
pub fn load_png(ctx: &egui::Context, path: &Path, texture: &str) -> Result<egui::TextureHandle, String> {
    let err = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let file = std::fs::File::open(path).map_err(|e| err(&e))?;
    let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(|e| err(&e))?;
    let mut buf = vec![0; reader.output_buffer_size().ok_or_else(|| err(&"image too large"))?];
    let info = reader.next_frame(&mut buf).map_err(|e| err(&e))?;
    let size = [info.width as usize, info.height as usize];
    let bytes = &buf[..info.buffer_size()];
    let image = match info.color_type {
        png::ColorType::Rgb => egui::ColorImage::from_rgb(size, bytes),
        png::ColorType::Rgba => egui::ColorImage::from_rgba_unmultiplied(size, bytes),
        other => return Err(err(&format!("unsupported PNG colour type {other:?}"))),
    };
    Ok(ctx.load_texture(texture, image, egui::TextureOptions::LINEAR))
}
