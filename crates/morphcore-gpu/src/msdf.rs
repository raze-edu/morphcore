//! GPU Multi-Channel Signed Distance Field (MSDF) text rendering pipeline.

use std::mem::size_of;

use bytemuck::{Pod, Zeroable};
use morphcore_core::gpu_types::FrameUniforms;

use crate::context::{GpuContext, GpuError};

/// Visibility flag bit matching `shaders/msdf_text.wgsl`.
pub const MSDF_FLAG_VISIBLE: u32 = 1 << 0;

/// Standalone POD GPU glyph instance (`#[repr(C)]`, 64 bytes, 16-byte aligned).
///
/// Binary-compatible with `morphcore_media::text::MsdfGlyphQuad` so callers can
/// pass `&[MsdfGlyphInstance]` without `morphcore-gpu` depending on `morphcore-media`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct MsdfGlyphInstance {
    /// `[center_x, center_y, half_width, half_height]` in logical coordinates.
    pub pos_size: [f32; 4],
    /// Normalized atlas UV rectangle `[u0, v0, u1, v1]`.
    pub uv_rect: [f32; 4],
    /// Fill color in perceptual OKLab `[L, a, b, alpha]`.
    pub color_oklab: [f32; 4],
    /// `[glyph_flags, px_range_bits, rotation_rad_bits, reserved]`.
    pub flags: [u32; 4],
}

impl Default for MsdfGlyphInstance {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl MsdfGlyphInstance {
    /// Construct a visible MSDF glyph instance from center/half-size coordinates.
    #[inline]
    pub fn new(
        pos_size: [f32; 4],
        uv_rect: [f32; 4],
        color_oklab: [f32; 4],
        px_range: f32,
        rotation_rad: f32,
    ) -> Self {
        Self {
            pos_size,
            uv_rect,
            color_oklab,
            flags: [
                MSDF_FLAG_VISIBLE,
                px_range.to_bits(),
                rotation_rad.to_bits(),
                0,
            ],
        }
    }

    /// Construct a visible MSDF glyph instance from top-left `(x, y)` and `(width, height)`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn from_top_left(
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        uv_rect: [f32; 4],
        color_oklab: [f32; 4],
        px_range: f32,
        rotation_rad: f32,
    ) -> Self {
        Self::new(
            [x + 0.5 * width, y + 0.5 * height, 0.5 * width, 0.5 * height],
            uv_rect,
            color_oklab,
            px_range,
            rotation_rad,
        )
    }
}

/// GPU MSDF text rendering pipeline with pre-allocated instance SSBO and linear `Rgba8Unorm` atlas.
pub struct MsdfPipeline {
    uniform_buffer: wgpu::Buffer,
    instance_buffer: wgpu::Buffer,
    instance_capacity: usize,
    atlas_width: u32,
    atlas_height: u32,
    atlas_texture: wgpu::Texture,
    atlas_view: wgpu::TextureView,
    atlas_sampler: wgpu::Sampler,
    bind_group_layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    pipeline_layout: wgpu::PipelineLayout,
    shader_module: wgpu::ShaderModule,
    pipelines: Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
}

impl MsdfPipeline {
    pub const DEFAULT_INITIAL_CAPACITY: usize = 4096;

    /// Create a new MSDF text pipeline targeting `initial_format` (e.g. `Rgba8UnormSrgb`).
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        initial_capacity: usize,
        initial_format: wgpu::TextureFormat,
    ) -> Self {
        let initial_capacity = initial_capacity.max(64);

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("morphcore_msdf_frame_uniforms"),
            size: size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let instance_buffer = Self::create_instance_buffer(device, initial_capacity);
        let (atlas_texture, atlas_view) = Self::create_atlas_texture(device, 4, 4);
        queue.write_texture(
            atlas_texture.as_image_copy(),
            &[0u8; 4 * 4 * 4],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * 4),
                rows_per_image: Some(4),
            },
            wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
        );

        let atlas_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("morphcore_msdf_atlas_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("morphcore_msdf_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<FrameUniforms>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            size_of::<MsdfGlyphInstance>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let bind_group = Self::create_bind_group(
            device,
            &bind_group_layout,
            &uniform_buffer,
            &instance_buffer,
            &atlas_view,
            &atlas_sampler,
        );

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("morphcore_msdf_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("morphcore_msdf_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/msdf_text.wgsl").into()),
        });

        let mut this = Self {
            uniform_buffer,
            instance_buffer,
            instance_capacity: initial_capacity,
            atlas_width: 4,
            atlas_height: 4,
            atlas_texture,
            atlas_view,
            atlas_sampler,
            bind_group_layout,
            bind_group,
            pipeline_layout,
            shader_module,
            pipelines: Vec::with_capacity(2),
        };
        this.ensure_pipeline(device, initial_format);
        this
    }

    fn create_instance_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("morphcore_msdf_instance_ssbo"),
            size: (capacity * size_of::<MsdfGlyphInstance>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn create_atlas_texture(
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        // Linear Rgba8Unorm is essential so signed distance values around 0.5 are not sRGB-decoded.
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("morphcore_msdf_atlas_texture"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            texture_binding_view_dimension: None,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        (texture, view)
    }

    fn create_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniform_buffer: &wgpu::Buffer,
        instance_buffer: &wgpu::Buffer,
        atlas_view: &wgpu::TextureView,
        atlas_sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("morphcore_msdf_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: instance_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(atlas_sampler),
                },
            ],
        })
    }

    /// Ensure a compiled `RenderPipeline` exists for `format` (cached, zero steady-state alloc).
    pub fn ensure_pipeline(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> &wgpu::RenderPipeline {
        if let Some(pos) = self.pipelines.iter().position(|(f, _)| *f == format) {
            return &self.pipelines[pos].1;
        }
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("morphcore_msdf_pipeline"),
            layout: Some(&self.pipeline_layout),
            vertex: wgpu::VertexState {
                module: &self.shader_module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &self.shader_module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        self.pipelines.push((format, pipeline));
        &self.pipelines.last().expect("just pushed").1
    }

    /// Current pre-allocated SSBO glyph instance capacity.
    #[inline]
    pub fn instance_capacity(&self) -> usize {
        self.instance_capacity
    }

    /// Current MSDF atlas texture dimensions `(width, height)`.
    #[inline]
    pub fn atlas_dimensions(&self) -> (u32, u32) {
        (self.atlas_width, self.atlas_height)
    }

    /// Upload an RGBA8 MSDF glyph atlas texture (reusing GPU texture when dimensions match).
    pub fn upload_atlas(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        rgba8: &[u8],
    ) {
        if width == 0 || height == 0 {
            return;
        }
        let expected = (width as usize) * (height as usize) * 4;
        assert!(
            rgba8.len() >= expected,
            "MSDF atlas buffer too small: got {} bytes, expected at least {expected}",
            rgba8.len()
        );

        if self.atlas_width != width || self.atlas_height != height {
            let (tex, view) = Self::create_atlas_texture(device, width, height);
            self.atlas_texture = tex;
            self.atlas_view = view;
            self.atlas_width = width;
            self.atlas_height = height;
            self.bind_group = Self::create_bind_group(
                device,
                &self.bind_group_layout,
                &self.uniform_buffer,
                &self.instance_buffer,
                &self.atlas_view,
                &self.atlas_sampler,
            );
        }

        queue.write_texture(
            self.atlas_texture.as_image_copy(),
            &rgba8[..expected],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Upload frame uniforms and glyph instances to pre-allocated GPU buffers.
    pub fn upload_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: &FrameUniforms,
        instances: &[MsdfGlyphInstance],
    ) {
        if instances.len() > self.instance_capacity {
            let new_capacity = instances.len().next_power_of_two();
            self.instance_buffer = Self::create_instance_buffer(device, new_capacity);
            self.instance_capacity = new_capacity;
            self.bind_group = Self::create_bind_group(
                device,
                &self.bind_group_layout,
                &self.uniform_buffer,
                &self.instance_buffer,
                &self.atlas_view,
                &self.atlas_sampler,
            );
        }

        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(uniforms));
        if !instances.is_empty() {
            queue.write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(instances));
        }
    }

    /// Encode an MSDF text render pass into `encoder` (zero steady-state heap allocations).
    ///
    /// Pass `clear_color: None` to composite text over an existing render pass (`LoadOp::Load`).
    pub fn record_pass(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        clear_color: Option<wgpu::Color>,
        format: wgpu::TextureFormat,
        instance_count: u32,
    ) {
        self.record_pass_range(
            device,
            encoder,
            target_view,
            clear_color,
            format,
            0..instance_count,
        );
    }

    /// Encode an MSDF text render pass for a sub-range of uploaded glyph instances.
    pub fn record_pass_range(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        clear_color: Option<wgpu::Color>,
        format: wgpu::TextureFormat,
        instance_range: std::ops::Range<u32>,
    ) {
        let _ = self.ensure_pipeline(device, format);
        let pipeline = &self
            .pipelines
            .iter()
            .find(|(f, _)| *f == format)
            .expect("pipeline ensured")
            .1;

        let load = match clear_color {
            Some(c) => wgpu::LoadOp::Clear(c),
            None => wgpu::LoadOp::Load,
        };

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("morphcore_msdf_render_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        if instance_range.start < instance_range.end {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.draw(0..6, instance_range);
        }
    }

    /// Upload `uniforms` + `instances` and render onto `ctx.offscreen` in one call.
    pub fn render_offscreen(
        &mut self,
        ctx: &GpuContext,
        uniforms: &FrameUniforms,
        instances: &[MsdfGlyphInstance],
        clear_color: Option<wgpu::Color>,
    ) -> Result<(), GpuError> {
        let offscreen = ctx
            .offscreen
            .as_ref()
            .ok_or(GpuError::MissingOffscreenTarget)?;

        self.upload_frame(&ctx.device, &ctx.queue, uniforms, instances);

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("morphcore_msdf_offscreen_encoder"),
            });

        self.record_pass(
            &ctx.device,
            &mut encoder,
            &offscreen.view,
            clear_color,
            offscreen.format,
            instances.len() as u32,
        );

        ctx.queue.submit(Some(encoder.finish()));
        Ok(())
    }
}
