//! An offscreen render target with colour and depth, for views composed from several passes: a camera tile
//! is the splat drawn into it, then meshes drawn over it with a depth test.

use glam::UVec2;

/// Colour (shown by the UI) plus depth (for the mesh pass), both `size` pixels.
pub struct Target {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    depth: wgpu::TextureView,
    size: UVec2,
}

impl Target {
    /// The colour format; the same as the splat and mesh passes write.
    pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
    /// The depth format.
    pub const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

    /// A target of `size` pixels (at least one).
    pub fn new(device: &wgpu::Device, size: UVec2) -> Self {
        let size = size.max(UVec2::ONE);
        let make = |format, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("s2t target"),
                size: wgpu::Extent3d { width: size.x, height: size.y, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let attach = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let texture = make(Self::FORMAT, attach | wgpu::TextureUsages::TEXTURE_BINDING);
        let view = texture.create_view(&Default::default());
        let depth = make(Self::DEPTH, attach).create_view(&Default::default());
        Self { texture, view, depth, size }
    }

    /// Recreates the target at `size` if it differs. Returns whether it did (so a UI handle is stale).
    pub fn resize(&mut self, device: &wgpu::Device, size: UVec2) -> bool {
        if size.max(UVec2::ONE) == self.size {
            return false;
        }
        self.texture.destroy();
        *self = Self::new(device, size);
        true
    }

    /// The colour view.
    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// The depth view.
    pub fn depth(&self) -> &wgpu::TextureView {
        &self.depth
    }

    /// The size in pixels.
    pub fn size(&self) -> UVec2 {
        self.size
    }
}
