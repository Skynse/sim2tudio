//! An offscreen render target with colour and depth, for views composed from several passes: a camera tile
//! is the splat drawn into it, then meshes drawn over it with a depth test. Its colour can be read back to the
//! CPU, which is how the control API hands an agent a picture of the scene.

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
        let texture = make(Self::FORMAT, attach | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC);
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

    /// Reads the colour back as tightly packed RGBA8 rows, top row first. Blocks until the GPU has finished
    /// everything submitted so far, so call it after the passes that draw into the target.
    pub fn read_rgba(&self, device: &wgpu::Device, queue: &wgpu::Queue) -> Result<Vec<u8>, String> {
        let (w, h) = (self.size.x, self.size.y);
        let row = w * 4;
        let padded = padded_row(row);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("s2t target readback"),
            size: u64::from(padded) * u64::from(h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("s2t readback") });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded), rows_per_image: Some(h) },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        queue.submit(std::iter::once(encoder.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        // A failed poll means the device is lost; the map callback then reports the error below.
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap_or(Err(wgpu::BufferAsyncError)).map_err(|e| e.to_string())?;
        let data = buffer.slice(..).get_mapped_range().map_err(|e| e.to_string())?.to_vec();
        buffer.unmap();
        Ok(unpad_rows(&data, padded as usize, row as usize, h as usize))
    }
}

/// A row of `row` bytes rounded up to wgpu's buffer-copy row alignment.
fn padded_row(row: u32) -> u32 {
    row.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT
}

/// Drops the padding wgpu puts at the end of each copied row.
fn unpad_rows(data: &[u8], padded: usize, row: usize, rows: usize) -> Vec<u8> {
    (0..rows).flat_map(|r| &data[r * padded..r * padded + row]).copied().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_padded_to_the_copy_alignment_and_unpadded_back() {
        assert_eq!(padded_row(4), 256);
        assert_eq!(padded_row(256), 256);
        assert_eq!(padded_row(260), 512);
        // Two 3-byte rows padded to 5 bytes each.
        let data = [1, 2, 3, 0, 0, 4, 5, 6, 0, 0];
        assert_eq!(unpad_rows(&data, 5, 3, 2), [1, 2, 3, 4, 5, 6]);
    }
}
