use std::mem::size_of;

use bytemuck::{Pod, Zeroable};
use morphcore_core::gpu_types::{FrameUniforms, GpuNodeInstance};
pub use morphcore_theme::ThemeUbo;

/// Analytical SDF + OKLab/OKLCH instanced render pipeline with pre-allocated SSBO/UBOs.
pub struct SdfPipeline {
    uniform_buffer: wgpu::Buffer,
    theme_buffer: wgpu::Buffer,
    instance_buffer: wgpu::Buffer,
    instance_capacity: usize,
    _atlas_texture: wgpu::Texture,
    atlas_view: wgpu::TextureView,
    atlas_sampler: wgpu::Sampler,
    bind_group_layout: wgpu::BindGroupLayout,
    bind_group: wgpu::BindGroup,
    pipeline_layout: wgpu::PipelineLayout,
    shader_module: wgpu::ShaderModule,
    pipelines: Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
}

impl SdfPipeline {
    pub const DEFAULT_INITIAL_CAPACITY: usize = 16_384;

    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        initial_capacity: usize,
        initial_format: wgpu::TextureFormat,
    ) -> Self {
        let initial_capacity = initial_capacity.max(64);

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("morphcore_frame_uniforms"),
            size: size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let theme_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("morphcore_theme_ubo"),
            size: size_of::<ThemeUbo>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let default_theme = ThemeUbo::default();
        queue.write_buffer(&theme_buffer, 0, bytemuck::bytes_of(&default_theme));

        let instance_buffer = Self::create_instance_buffer(device, initial_capacity);

        let (atlas_texture, atlas_view, atlas_sampler) =
            Self::create_placeholder_atlas(device, queue);

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("morphcore_sdf_bgl"),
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
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<ThemeUbo>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<GpuNodeInstance>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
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
            &theme_buffer,
            &instance_buffer,
            &atlas_view,
            &atlas_sampler,
        );

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("morphcore_sdf_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("morphcore_sdf_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/sdf_render.wgsl").into()),
        });

        let mut this = Self {
            uniform_buffer,
            theme_buffer,
            instance_buffer,
            instance_capacity: initial_capacity,
            _atlas_texture: atlas_texture,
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
            label: Some("morphcore_instance_ssbo"),
            size: (capacity * size_of::<GpuNodeInstance>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn create_placeholder_atlas(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (wgpu::Texture, wgpu::TextureView, wgpu::Sampler) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("morphcore_placeholder_atlas"),
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            texture_binding_view_dimension: None,
            view_formats: &[],
        });

        let mut pixels = [0u8; 4 * 4 * 4];
        for y in 0..4usize {
            for x in 0..4usize {
                let idx = (y * 4 + x) * 4;
                let checker = (x + y) % 2 == 0;
                pixels[idx] = if checker { 240 } else { 120 };
                pixels[idx + 1] = if checker { 180 } else { 220 };
                pixels[idx + 2] = if checker { 100 } else { 245 };
                pixels[idx + 3] = 255;
            }
        }
        queue.write_texture(
            tex.as_image_copy(),
            &pixels,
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

        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("morphcore_atlas_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        (tex, view, sampler)
    }

    fn create_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniform_buffer: &wgpu::Buffer,
        theme_buffer: &wgpu::Buffer,
        instance_buffer: &wgpu::Buffer,
        atlas_view: &wgpu::TextureView,
        atlas_sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("morphcore_sdf_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: theme_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: instance_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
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
            label: Some("morphcore_sdf_pipeline"),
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

    /// Current pre-allocated SSBO instance capacity.
    #[inline]
    pub fn instance_capacity(&self) -> usize {
        self.instance_capacity
    }

    /// Upload frame uniforms and instance slice to GPU buffers (zero allocations in steady state).
    pub fn upload_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: &FrameUniforms,
        instances: &[GpuNodeInstance],
    ) {
        if instances.len() > self.instance_capacity {
            let new_capacity = instances.len().next_power_of_two();
            self.instance_buffer = Self::create_instance_buffer(device, new_capacity);
            self.instance_capacity = new_capacity;
            self.bind_group = Self::create_bind_group(
                device,
                &self.bind_group_layout,
                &self.uniform_buffer,
                &self.theme_buffer,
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

    /// Upload an updated 4KB `ThemeUbo` token table.
    pub fn upload_theme(&self, queue: &wgpu::Queue, theme: &ThemeUbo) {
        queue.write_buffer(&self.theme_buffer, 0, bytemuck::bytes_of(theme));
    }

    /// Replace the bound texture view used for `FillKind::TextureRgba` sampling.
    pub fn set_atlas_view(&mut self, device: &wgpu::Device, view: wgpu::TextureView) {
        self.atlas_view = view;
        self.bind_group = Self::create_bind_group(
            device,
            &self.bind_group_layout,
            &self.uniform_buffer,
            &self.theme_buffer,
            &self.instance_buffer,
            &self.atlas_view,
            &self.atlas_sampler,
        );
    }

    /// Encode the instanced SDF render pass into `encoder` (zero allocations).
    pub fn record_pass(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        clear_color: wgpu::Color,
        format: wgpu::TextureFormat,
        instance_count: u32,
    ) {
        self.record_pass_range(
            device,
            encoder,
            target_view,
            Some(clear_color),
            format,
            0..instance_count,
        );
    }

    /// Encode an instanced SDF render pass for a sub-range of uploaded instances.
    ///
    /// Pass `clear_color: None` to composite a higher UI layer (such as sliding drawers
    /// or floating dropdown menus) over existing rendered content (`LoadOp::Load`).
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
            label: Some("morphcore_sdf_render_pass"),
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
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BlurParams {
    half_texel_and_offset: [f32; 4],
}

struct BlurLevel {
    width: u32,
    height: u32,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

struct BlurStepBinding {
    _uniform: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

/// Dual-filter Kawase downsample/upsample blur pass for real-time glassmorphism.
pub struct KawaseBlurPass {
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    max_levels: u32,
    sampler: wgpu::Sampler,
    bind_group_layout: wgpu::BindGroupLayout,
    downsample_pipeline: wgpu::RenderPipeline,
    upsample_pipeline: wgpu::RenderPipeline,
    mips: Vec<BlurLevel>,
    down_steps: Vec<BlurStepBinding>,
    up_steps: Vec<BlurStepBinding>,
}

impl KawaseBlurPass {
    pub const DEFAULT_LEVELS: u32 = 3;

    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        levels: u32,
    ) -> Self {
        let max_levels = levels.clamp(1, 5);

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("morphcore_kawase_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("morphcore_kawase_bgl"),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<BlurParams>() as u64),
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("morphcore_kawase_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("morphcore_kawase_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/kawase_blur.wgsl").into()),
        });

        let make_pipeline = |label: &str, entry: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_fullscreen"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };

        let downsample_pipeline = make_pipeline("morphcore_kawase_down", "fs_downsample");
        let upsample_pipeline = make_pipeline("morphcore_kawase_up", "fs_upsample");

        let mut pass = Self {
            width: 0,
            height: 0,
            format,
            max_levels,
            sampler,
            bind_group_layout,
            downsample_pipeline,
            upsample_pipeline,
            mips: Vec::new(),
            down_steps: Vec::new(),
            up_steps: Vec::new(),
        };
        pass.resize(device, width, height);
        pass
    }

    /// Resize the internal ping-pong mip chain if dimensions changed.
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        if self.width == width && self.height == height && !self.mips.is_empty() {
            return;
        }
        self.width = width;
        self.height = height;
        self.mips.clear();
        self.down_steps.clear();
        self.up_steps.clear();

        // Level 0 is full resolution; levels 1..=max_levels are half-res steps.
        let mut lw = width;
        let mut lh = height;
        for level in 0..=self.max_levels {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("morphcore_kawase_mip"),
                size: wgpu::Extent3d {
                    width: lw,
                    height: lh,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                texture_binding_view_dimension: None,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.mips.push(BlurLevel {
                width: lw,
                height: lh,
                texture,
                view,
            });
            if level < self.max_levels {
                lw = (lw / 2).max(1);
                lh = (lh / 2).max(1);
            }
        }

        for i in 0..self.max_levels as usize {
            let src = &self.mips[i];
            self.down_steps.push(self.create_step_binding(
                device,
                &src.view,
                src.width,
                src.height,
                1.0,
            ));
        }
        for i in 0..self.max_levels as usize {
            let src = &self.mips[i + 1];
            self.up_steps.push(self.create_step_binding(
                device,
                &src.view,
                src.width,
                src.height,
                1.0,
            ));
        }
    }

    fn create_step_binding(
        &self,
        device: &wgpu::Device,
        src_view: &wgpu::TextureView,
        src_w: u32,
        src_h: u32,
        offset: f32,
    ) -> BlurStepBinding {
        let params = BlurParams {
            half_texel_and_offset: [0.5 / (src_w as f32), 0.5 / (src_h as f32), offset, 0.0],
        };
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("morphcore_kawase_params"),
            size: size_of::<BlurParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: true,
        });
        uniform
            .slice(..)
            .get_mapped_range_mut()
            .expect("mapped at creation")
            .copy_from_slice(bytemuck::bytes_of(&params));
        uniform.unmap();

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("morphcore_kawase_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform.as_entire_binding(),
                },
            ],
        });

        BlurStepBinding {
            _uniform: uniform,
            bind_group,
        }
    }

    /// Encode the dual-filter Kawase blur from `src_texture` into `output_texture()` (zero allocations).
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        src_texture: &wgpu::Texture,
        active_levels: u32,
    ) {
        let levels = (active_levels.clamp(1, self.max_levels)) as usize;

        encoder.copy_texture_to_texture(
            src_texture.as_image_copy(),
            self.mips[0].texture.as_image_copy(),
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );

        // Downsample chain: mips[0] -> mips[1] -> ... -> mips[levels]
        for i in 0..levels {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("morphcore_kawase_down_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.mips[i + 1].view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.downsample_pipeline);
            pass.set_bind_group(0, &self.down_steps[i].bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        // Upsample chain: mips[levels] -> ... -> mips[0]
        for i in (0..levels).rev() {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("morphcore_kawase_up_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.mips[i].view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.upsample_pipeline);
            pass.set_bind_group(0, &self.up_steps[i].bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    /// Texture holding the final blurred output at full resolution.
    #[inline]
    pub fn output_texture(&self) -> &wgpu::Texture {
        &self.mips[0].texture
    }

    /// Texture view holding the final blurred output at full resolution.
    #[inline]
    pub fn output_view(&self) -> &wgpu::TextureView {
        &self.mips[0].view
    }
}
