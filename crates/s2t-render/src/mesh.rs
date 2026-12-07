//! Shaded triangle meshes on the GPU: the robot's links now, imported meshes later.
//!
//! Meshes render offscreen, with their own depth buffer and 4x MSAA, into a transparent texture the UI lays
//! over the splat. Splats have no depth to test against, so a mesh always draws in front of the splat;
//! that's right for a robot standing on the desk, which is what the viewport is for. Shading is a simple
//! headlight so shapes read clearly; what the policy sees comes from the worker's compositor, not this.
//!
//! A mesh instance may name a texture (scanned objects carry one); its colour then tints the texture. Textures
//! get a mipmap chain on upload, so a 1024-pixel scan seen across the viewport doesn't shimmer.

use crate::OrbitCamera;
use glam::{Mat4, UVec2, Vec3};
use wgpu::util::DeviceExt;

/// One vertex: position, the flat normal of its triangle, and its texture coordinates.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

/// Unshares vertices so each triangle carries its own face normal. CAD meshes like the SO-101's are faceted,
/// so flat shading shows their real shape where averaged normals would smear it. `uvs` holds three texture
/// coordinates per triangle, one per corner in order, or is empty for an untextured mesh.
pub fn flat_vertices(positions: &[[f32; 3]], triangles: &[[u32; 3]], uvs: &[[f32; 2]]) -> Vec<Vertex> {
    let mut out = Vec::with_capacity(triangles.len() * 3);
    for (n, t) in triangles.iter().enumerate() {
        let Some([a, b, c]) = t
            .iter()
            .map(|&i| positions.get(i as usize).map(|&p| Vec3::from(p)))
            .collect::<Option<Vec<_>>>()
            .map(|v| [v[0], v[1], v[2]])
        else {
            continue;
        };
        let normal = (b - a).cross(c - a).normalize_or_zero().to_array();
        let uv = |corner: usize| uvs.get(3 * n + corner).copied().unwrap_or_default();
        out.extend([(a, 0), (b, 1), (c, 2)].map(|(p, k)| Vertex { position: p.to_array(), normal, uv: uv(k) }));
    }
    out
}

/// One mesh to draw this frame: which mesh, where, and in what colour.
#[derive(Clone, Copy, Debug)]
pub struct MeshInstance {
    pub mesh: usize,
    pub world: Mat4,
    /// Linear RGBA; with a texture, the tint it's multiplied by.
    pub color: [f32; 4],
    /// A texture added with [`MeshRenderer::add_texture`], by its index.
    pub texture: Option<usize>,
}

/// The mipmap chain of an sRGB RGBA image, from the image itself down to one pixel: each level averages 2x2
/// texels of the one before (a lone row or column at an odd edge is dropped). Averaging in sRGB rather than
/// linear darkens fine detail a little, which doesn't matter for a viewport.
pub fn mip_chain(width: u32, height: u32, rgba: &[u8]) -> Vec<(u32, u32, Vec<u8>)> {
    let mut levels = vec![(width, height, rgba.to_vec())];
    while let Some((w, h, data)) = levels.last().filter(|(w, h, _)| *w > 1 || *h > 1) {
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let (w, h) = (*w as usize, *h as usize);
        let mut next = vec![0u8; nw as usize * nh as usize * 4];
        for y in 0..nh as usize {
            for x in 0..nw as usize {
                for c in 0..4 {
                    let texel = |dx: usize, dy: usize| {
                        let (sx, sy) = ((2 * x + dx).min(w - 1), (2 * y + dy).min(h - 1));
                        data[(sy * w + sx) * 4 + c] as u32
                    };
                    let sum = texel(0, 0) + texel(1, 0) + texel(0, 1) + texel(1, 1);
                    next[(y * nw as usize + x) * 4 + c] = ((sum + 2) / 4) as u8;
                }
            }
        }
        levels.push((nw, nh, next));
    }
    levels
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Instance {
    world: [[f32; 4]; 4],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Globals {
    view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
}

struct GpuMesh {
    vertices: wgpu::Buffer,
    count: u32,
}

/// Renders mesh instances into an offscreen texture.
pub struct MeshRenderer {
    pipeline: wgpu::RenderPipeline,
    /// The single-sample variant, for drawing over a [`crate::Target`].
    pipeline_over: wgpu::RenderPipeline,
    globals: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    texture_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    /// The texture of untextured instances: one white texel.
    white: wgpu::BindGroup,
    textures: Vec<wgpu::BindGroup>,
    meshes: Vec<GpuMesh>,
    instances: Option<(wgpu::Buffer, usize)>,
    msaa: wgpu::TextureView,
    depth: wgpu::TextureView,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    size: UVec2,
}

const SAMPLES: u32 = 4;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

impl MeshRenderer {
    /// The colour format of the offscreen texture.
    pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

    /// A renderer with no meshes yet.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("s2t mesh shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("s2t mesh globals"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("s2t mesh globals"),
            size: size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("s2t mesh globals"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: globals.as_entire_binding() }],
        });
        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("s2t mesh texture"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("s2t mesh texture"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 8,
            ..Default::default()
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("s2t mesh"),
            bind_group_layouts: &[Some(&layout), Some(&texture_layout)],
            ..Default::default()
        });
        let white = texture_bind_group(device, queue, &texture_layout, &sampler, 1, 1, &[255; 4]);
        let pipeline = make_pipeline(device, &shader, &pipeline_layout, SAMPLES);
        let pipeline_over = make_pipeline(device, &shader, &pipeline_layout, 1);
        let (texture, view, msaa, depth) = Self::targets(device, UVec2::ONE);
        Self {
            pipeline,
            pipeline_over,
            globals,
            bind_group,
            texture_layout,
            sampler,
            white,
            textures: Vec::new(),
            meshes: Vec::new(),
            instances: None,
            msaa,
            depth,
            texture,
            view,
            size: UVec2::ONE,
        }
    }

    fn targets(
        device: &wgpu::Device,
        size: UVec2,
    ) -> (wgpu::Texture, wgpu::TextureView, wgpu::TextureView, wgpu::TextureView) {
        let make = |format, samples, usage| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("s2t mesh target"),
                size: wgpu::Extent3d { width: size.x, height: size.y, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let attach = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let texture = make(Self::FORMAT, 1, attach | wgpu::TextureUsages::TEXTURE_BINDING);
        let view = texture.create_view(&Default::default());
        let msaa = make(Self::FORMAT, SAMPLES, attach).create_view(&Default::default());
        let depth = make(DEPTH, SAMPLES, attach).create_view(&Default::default());
        (texture, view, msaa, depth)
    }

    /// Replaces the mesh set. Instances refer to meshes by their index here.
    pub fn set_meshes(&mut self, device: &wgpu::Device, meshes: &[Vec<Vertex>]) {
        self.meshes = meshes
            .iter()
            .map(|v| GpuMesh {
                vertices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("s2t mesh vertices"),
                    contents: bytemuck::cast_slice(v),
                    usage: wgpu::BufferUsages::VERTEX,
                }),
                count: v.len() as u32,
            })
            .collect();
    }

    /// Adds meshes after those already loaded; instances refer to them by their index in the whole set.
    pub fn add_meshes(&mut self, device: &wgpu::Device, meshes: &[Vec<Vertex>]) {
        self.meshes.extend(meshes.iter().map(|v| GpuMesh {
            vertices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("s2t mesh vertices"),
                contents: bytemuck::cast_slice(v),
                usage: wgpu::BufferUsages::VERTEX,
            }),
            count: v.len() as u32,
        }));
    }

    /// Adds a texture (sRGB RGBA bytes, `width` by `height`, row by row from v = 0) and returns its index for
    /// [`MeshInstance::texture`].
    pub fn add_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> usize {
        let group = texture_bind_group(device, queue, &self.texture_layout, &self.sampler, width, height, rgba);
        self.textures.push(group);
        self.textures.len() - 1
    }

    /// How many meshes are loaded.
    pub fn mesh_count(&self) -> usize {
        self.meshes.len()
    }

    /// The texture view holding the last render, for the UI to display.
    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// Resizes the targets to `size` pixels. Returns whether the texture was recreated (so any handle the UI
    /// registered for it is stale).
    pub fn resize(&mut self, device: &wgpu::Device, size: UVec2) -> bool {
        let size = size.max(UVec2::ONE);
        if size == self.size {
            return false;
        }
        self.texture.destroy();
        (self.texture, self.view, self.msaa, self.depth) = Self::targets(device, size);
        self.size = size;
        true
    }

    /// Writes the camera and instances for the next pass. Returns how many instances are drawable.
    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &OrbitCamera,
        aspect: f32,
        instances: &[MeshInstance],
    ) -> usize {
        let globals = Globals {
            view_proj: (camera.projection(aspect) * camera.view()).to_cols_array_2d(),
            eye: camera.eye().extend(1.0).to_array(),
        };
        queue.write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));
        let data: Vec<Instance> = instances
            .iter()
            .filter(|i| i.mesh < self.meshes.len())
            .map(|i| Instance { world: i.world.to_cols_array_2d(), color: i.color })
            .collect();
        if self.instances.as_ref().is_none_or(|(_, n)| *n < data.len()) {
            let capacity = data.len().next_power_of_two().max(16);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("s2t mesh instances"),
                size: (capacity * size_of::<Instance>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.instances = Some((buffer, capacity));
        }
        let (buffer, _) = self.instances.as_ref().expect("allocated above");
        queue.write_buffer(buffer, 0, bytemuck::cast_slice(&data));
        data.len()
    }

    fn draw(&self, pass: &mut wgpu::RenderPass<'_>, pipeline: &wgpu::RenderPipeline, instances: &[MeshInstance]) {
        let Some((buffer, _)) = &self.instances else { return };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.set_vertex_buffer(1, buffer.slice(..));
        let visible = instances.iter().filter(|i| i.mesh < self.meshes.len());
        for (n, instance) in visible.enumerate() {
            let texture = instance.texture.and_then(|t| self.textures.get(t)).unwrap_or(&self.white);
            pass.set_bind_group(1, texture, &[]);
            let mesh = &self.meshes[instance.mesh];
            pass.set_vertex_buffer(0, mesh.vertices.slice(..));
            pass.draw(0..mesh.count, n as u32..n as u32 + 1);
        }
    }

    /// Draws `instances` as seen from `camera` into this renderer's own texture, cleared to transparent.
    pub fn render(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &OrbitCamera,
        instances: &[MeshInstance],
    ) {
        let aspect = self.size.x as f32 / self.size.y as f32;
        self.upload(device, queue, camera, aspect, instances);
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("s2t mesh pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.msaa,
                    resolve_target: Some(&self.view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Discard,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            self.draw(&mut pass, &self.pipeline, instances);
        }
        queue.submit([encoder.finish()]);
    }

    /// Draws `instances` over what `target` already holds (a splat, say), or over `clear` if given.
    pub fn render_over(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera: &OrbitCamera,
        instances: &[MeshInstance],
        target: &crate::Target,
        clear: Option<[f32; 4]>,
    ) {
        let size = target.size();
        self.upload(device, queue, camera, size.x as f32 / size.y as f32, instances);
        let load = match clear {
            Some([r, g, b, a]) => {
                wgpu::LoadOp::Clear(wgpu::Color { r: r as f64, g: g as f64, b: b as f64, a: a as f64 })
            }
            None => wgpu::LoadOp::Load,
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("s2t mesh over"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target.view(),
                    resolve_target: None,
                    ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: target.depth(),
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            self.draw(&mut pass, &self.pipeline_over, instances);
        }
        queue.submit([encoder.finish()]);
    }
}

/// A texture with its mipmaps, uploaded and bound with `sampler`.
fn texture_bind_group(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> wgpu::BindGroup {
    let levels = mip_chain(width, height, rgba);
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("s2t mesh texture"),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: levels.len() as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (level, (w, h, data)) in levels.iter().enumerate() {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: level as u32,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * w), rows_per_image: Some(*h) },
            wgpu::Extent3d { width: *w, height: *h, depth_or_array_layers: 1 },
        );
    }
    let view = texture.create_view(&Default::default());
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("s2t mesh texture"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
        ],
    })
}

/// The mesh pipeline for a target with `samples` samples per pixel.
fn make_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    samples: u32,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("s2t mesh"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs"),
            buffers: &[
                Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 7 => Float32x2],
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<Instance>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![
                        2 => Float32x4, 3 => Float32x4, 4 => Float32x4, 5 => Float32x4, 6 => Float32x4
                    ],
                }),
            ],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs"),
            targets: &[Some(wgpu::ColorTargetState {
                format: MeshRenderer::FORMAT,
                blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
        multiview_mask: None,
        cache: None,
    })
}

const SHADER: &str = r#"
struct Globals { view_proj: mat4x4<f32>, eye: vec4<f32> };
@group(0) @binding(0) var<uniform> g: Globals;
@group(1) @binding(0) var tex: texture_2d<f32>;
@group(1) @binding(1) var samp: sampler;

struct Out {
    @builtin(position) clip: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) world: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv: vec2<f32>,
};

@vertex
fn vs(
    @location(0) position: vec3<f32>, @location(1) normal: vec3<f32>,
    @location(2) m0: vec4<f32>, @location(3) m1: vec4<f32>, @location(4) m2: vec4<f32>, @location(5) m3: vec4<f32>,
    @location(6) color: vec4<f32>, @location(7) uv: vec2<f32>,
) -> Out {
    let m = mat4x4<f32>(m0, m1, m2, m3);
    let world = m * vec4<f32>(position, 1.0);
    var out: Out;
    out.clip = g.view_proj * world;
    // Instances are rigid, so the model matrix turns normals correctly.
    out.normal = (m * vec4<f32>(normal, 0.0)).xyz;
    out.world = world.xyz;
    out.color = color;
    out.uv = uv;
    return out;
}

@fragment
fn fs(in: Out) -> @location(0) vec4<f32> {
    // The texture is sRGB, so this sample is linear like the tint. Untextured meshes sample one white texel.
    let base = in.color * textureSample(tex, samp, in.uv);
    let n = normalize(in.normal);
    let v = normalize(g.eye.xyz - in.world);
    // A headlight lifted a little towards the sky, lighting both faces so open meshes still read.
    let key = normalize(v + vec3<f32>(0.0, 0.0, 0.5));
    let diffuse = abs(dot(n, key));
    let sky = 0.5 + 0.5 * n.z;
    let rim = pow(1.0 - abs(dot(n, v)), 3.0) * 0.12;
    let rgb = base.rgb * (0.18 + 0.12 * sky + 0.7 * diffuse) + vec3<f32>(rim);
    return vec4<f32>(rgb * base.a, base.a);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_vertices_carry_face_normals() {
        let positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let v = flat_vertices(&positions, &[[0, 1, 2], [0, 2, 1], [0, 1, 9]], &[]);
        // The out-of-range triangle is skipped; the two others face opposite ways.
        assert_eq!(v.len(), 6);
        assert_eq!(v[0].normal, [0.0, 0.0, 1.0]);
        assert_eq!(v[3].normal, [0.0, 0.0, -1.0]);
        assert_eq!(v[4].uv, [0.0, 0.0], "untextured meshes get zero UVs");
    }

    #[test]
    fn flat_vertices_keep_each_corners_uv_even_past_a_skipped_triangle() {
        let positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let uvs =
            [[0.1, 0.1], [0.2, 0.1], [0.1, 0.2], [0.0; 2], [0.0; 2], [0.0; 2], [0.5, 0.5], [0.6, 0.5], [0.5, 0.6]];
        let v = flat_vertices(&positions, &[[0, 1, 2], [0, 1, 9], [0, 1, 2]], &uvs);
        assert_eq!(v.len(), 6);
        assert_eq!([v[1].uv, v[3].uv, v[5].uv], [[0.2, 0.1], [0.5, 0.5], [0.5, 0.6]]);
    }

    #[test]
    fn the_shader_compiles() {
        use wgpu::naga;
        let module = naga::front::wgsl::parse_str(SHADER).expect("WGSL parses");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .expect("WGSL validates");
    }

    #[test]
    fn mip_chains_halve_down_to_one_texel_averaging_blocks() {
        // A 4x2 image: the left half black, the right half white.
        let mut rgba = Vec::new();
        for _ in 0..2 {
            for x in 0..4 {
                rgba.extend(if x < 2 { [0, 0, 0, 255] } else { [255, 255, 255, 255] });
            }
        }
        let levels = mip_chain(4, 2, &rgba);
        let sizes: Vec<_> = levels.iter().map(|(w, h, d)| (*w, *h, d.len())).collect();
        assert_eq!(sizes, vec![(4, 2, 32), (2, 1, 8), (1, 1, 4)]);
        assert_eq!(levels[1].2, vec![0, 0, 0, 255, 255, 255, 255, 255]);
        assert_eq!(levels[2].2, vec![128, 128, 128, 255]);
        // Odd sizes round down and still reach one texel.
        assert_eq!(mip_chain(5, 3, &[7; 60]).last().map(|(w, h, _)| (*w, *h)), Some((1, 1)));
    }
}
