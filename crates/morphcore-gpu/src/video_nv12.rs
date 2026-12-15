//! GPU NV12 YUV->RGB zero-copy video fill + arbitrary SDF/Bezier masking pipeline.

use std::mem::size_of;

use morphcore_core::gpu_types::{FrameUniforms, GpuNodeInstance};

use crate::context::{GpuContext, GpuError};
use crate::pipeline::ThemeUbo;

/// Source and target normalized `N`-vertex point-ring pair for live Bézier mask morphing.
pub type MorphRingPair<'a> = (&'a [[f32; 2]], &'a [[f32; 2]]);

/// GPU NV12 (`R8Unorm` Y + `Rg8Unorm` UV) video pipeline with BT.709 -> linear sRGB
/// conversion and arbitrary analytical SDF or live-morphing N-vertex Bézier point-ring masking.
pub struct VideoNv12Pipeline {
    video_width: u32,
    video_height: u32,
    ring_n: u32,
    instance_capacity: usize,
    vertex_capacity: usize,
    uniform_buffer: wgpu::Buffer,
    theme_buffer: wgpu::Buffer,
    instance_buffer: wgpu::Buffer,
    src_vertex_buffer: wgpu::Buffer,
    dst_vertex_buffer: wgpu::Buffer,
    morphed_vertex_buffer: wgpu::Buffer,
    y_texture: wgpu::Texture,
    y_view: wgpu::TextureView,
    uv_texture: wgpu::Texture,
    uv_view: wgpu::TextureView,
    nv12_sampler: wgpu::Sampler,
    compute_bgl: wgpu::BindGroupLayout,
    compute_bg: wgpu::BindGroup,
    compute_pipeline: wgpu::ComputePipeline,
    render_bgl: wgpu::BindGroupLayout,
    render_bg: wgpu::BindGroup,
    render_pipeline_layout: wgpu::PipelineLayout,
    shader_module: wgpu::ShaderModule,
    render_pipelines: Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
}

impl VideoNv12Pipeline {
    /// Default canonical point-ring vertex count per masked path.
    pub const DEFAULT_RING_N: u32 = 64;
    /// Default initial instance SSBO capacity.
    pub const DEFAULT_INITIAL_CAPACITY: usize = 64;
    /// Compute workgroup size matching `@workgroup_size(64)` in `video_nv12.wgsl`.
    pub const WORKGROUP_SIZE: u32 = 64;

    /// Create a new [`VideoNv12Pipeline`] with pre-allocated NV12 textures at `(video_width, video_height)`
    /// and pre-allocated SSBOs for instances and morphing point-rings.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        video_width: u32,
        video_height: u32,
        initial_format: wgpu::TextureFormat,
    ) -> Self {
        Self::with_capacities(
            device,
            queue,
            video_width,
            video_height,
            Self::DEFAULT_RING_N,
            Self::DEFAULT_INITIAL_CAPACITY,
            initial_format,
        )
    }

    /// Create a [`VideoNv12Pipeline`] with explicit ring vertex count and instance capacity.
    pub fn with_capacities(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        video_width: u32,
        video_height: u32,
        ring_n: u32,
        initial_capacity: usize,
        initial_format: wgpu::TextureFormat,
    ) -> Self {
        let video_width = video_width.max(2);
        let video_height = video_height.max(2);
        let ring_n = ring_n.max(3);
        let instance_capacity = initial_capacity.max(16);
        let vertex_capacity =
            (instance_capacity * ring_n as usize).max(Self::WORKGROUP_SIZE as usize);

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("morphcore_video_nv12_uniforms"),
            size: size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let theme_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("morphcore_video_nv12_theme_ubo"),
            size: size_of::<ThemeUbo>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let default_theme = ThemeUbo::default();
        queue.write_buffer(&theme_buffer, 0, bytemuck::bytes_of(&default_theme));

        let instance_buffer = Self::create_instance_buffer(device, instance_capacity);
        let src_vertex_buffer = Self::create_vertex_buffer(
            device,
            "morphcore_video_nv12_src_vertices",
            vertex_capacity,
            false,
        );
        let dst_vertex_buffer = Self::create_vertex_buffer(
            device,
            "morphcore_video_nv12_dst_vertices",
            vertex_capacity,
            false,
        );
        let morphed_vertex_buffer = Self::create_vertex_buffer(
            device,
            "morphcore_video_nv12_morphed_vertices",
            vertex_capacity,
            true,
        );

        let (y_texture, y_view, uv_texture, uv_view) =
            Self::create_nv12_textures(device, video_width, video_height);

        let nv12_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("morphcore_video_nv12_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let compute_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("morphcore_video_nv12_compute_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<FrameUniforms>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<GpuNodeInstance>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<[f32; 2]>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<[f32; 2]>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<[f32; 2]>() as u64),
                    },
                    count: None,
                },
            ],
        });

        let render_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("morphcore_video_nv12_render_bgl"),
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
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(size_of::<[f32; 2]>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let compute_bg = Self::create_compute_bind_group(
            device,
            &compute_bgl,
            &uniform_buffer,
            &instance_buffer,
            &src_vertex_buffer,
            &dst_vertex_buffer,
            &morphed_vertex_buffer,
        );
        let render_bg = Self::create_render_bind_group(
            device,
            &render_bgl,
            &uniform_buffer,
            &theme_buffer,
            &instance_buffer,
            &morphed_vertex_buffer,
            &y_view,
            &uv_view,
            &nv12_sampler,
        );

        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("morphcore_video_nv12_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/video_nv12.wgsl").into()),
        });

        let compute_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("morphcore_video_nv12_compute_layout"),
                bind_group_layouts: &[Some(&compute_bgl)],
                immediate_size: 0,
            });
        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("morphcore_video_nv12_compute"),
            layout: Some(&compute_pipeline_layout),
            module: &shader_module,
            entry_point: Some("cs_morph"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let render_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("morphcore_video_nv12_render_layout"),
                bind_group_layouts: &[Some(&render_bgl)],
                immediate_size: 0,
            });

        let mut this = Self {
            video_width,
            video_height,
            ring_n,
            instance_capacity,
            vertex_capacity,
            uniform_buffer,
            theme_buffer,
            instance_buffer,
            src_vertex_buffer,
            dst_vertex_buffer,
            morphed_vertex_buffer,
            y_texture,
            y_view,
            uv_texture,
            uv_view,
            nv12_sampler,
            compute_bgl,
            compute_bg,
            compute_pipeline,
            render_bgl,
            render_bg,
            render_pipeline_layout,
            shader_module,
            render_pipelines: Vec::with_capacity(2),
        };
        this.ensure_render_pipeline(device, initial_format);
        this
    }

    fn create_instance_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("morphcore_video_nv12_instances"),
            size: (capacity * size_of::<GpuNodeInstance>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn create_vertex_buffer(
        device: &wgpu::Device,
        label: &str,
        vertex_capacity: usize,
        allow_copy_src: bool,
    ) -> wgpu::Buffer {
        let mut usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        if allow_copy_src {
            usage |= wgpu::BufferUsages::COPY_SRC;
        }
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (vertex_capacity * size_of::<[f32; 2]>()) as u64,
            usage,
            mapped_at_creation: false,
        })
    }

    fn create_nv12_textures(
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> (
        wgpu::Texture,
        wgpu::TextureView,
        wgpu::Texture,
        wgpu::TextureView,
    ) {
        let uv_w = width.div_ceil(2);
        let uv_h = height.div_ceil(2);

        let y_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("morphcore_video_nv12_y"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            texture_binding_view_dimension: None,
            view_formats: &[],
        });
        let y_view = y_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let uv_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("morphcore_video_nv12_uv"),
            size: wgpu::Extent3d {
                width: uv_w,
                height: uv_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            texture_binding_view_dimension: None,
            view_formats: &[],
        });
        let uv_view = uv_texture.create_view(&wgpu::TextureViewDescriptor::default());

        (y_texture, y_view, uv_texture, uv_view)
    }

    fn create_compute_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniform_buffer: &wgpu::Buffer,
        instance_buffer: &wgpu::Buffer,
        src_vertex_buffer: &wgpu::Buffer,
        dst_vertex_buffer: &wgpu::Buffer,
        morphed_vertex_buffer: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("morphcore_video_nv12_compute_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: instance_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: src_vertex_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: dst_vertex_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: morphed_vertex_buffer.as_entire_binding(),
                },
            ],
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn create_render_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniform_buffer: &wgpu::Buffer,
        theme_buffer: &wgpu::Buffer,
        instance_buffer: &wgpu::Buffer,
        morphed_vertex_buffer: &wgpu::Buffer,
        y_view: &wgpu::TextureView,
        uv_view: &wgpu::TextureView,
        nv12_sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("morphcore_video_nv12_render_bg"),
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
                    binding: 6,
                    resource: morphed_vertex_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(y_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(uv_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::Sampler(nv12_sampler),
                },
            ],
        })
    }

    /// Ensure a cached `RenderPipeline` exists for `format`.
    pub fn ensure_render_pipeline(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> &wgpu::RenderPipeline {
        if let Some(pos) = self.render_pipelines.iter().position(|(f, _)| *f == format) {
            return &self.render_pipelines[pos].1;
        }
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("morphcore_video_nv12_render_pipeline"),
            layout: Some(&self.render_pipeline_layout),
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
        self.render_pipelines.push((format, pipeline));
        &self.render_pipelines.last().expect("just pushed").1
    }

    /// Current allocated NV12 video dimensions `(width, height)`.
    #[inline]
    pub fn video_dimensions(&self) -> (u32, u32) {
        (self.video_width, self.video_height)
    }

    /// Current configured ring vertex count.
    #[inline]
    pub fn ring_n(&self) -> u32 {
        self.ring_n
    }

    /// Resize pre-allocated NV12 Y (`R8Unorm`) and UV (`Rg8Unorm`) textures only when dimensions change.
    pub fn ensure_video_size(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let width = width.max(2);
        let height = height.max(2);
        if self.video_width == width && self.video_height == height {
            return;
        }
        let (y_texture, y_view, uv_texture, uv_view) =
            Self::create_nv12_textures(device, width, height);
        self.video_width = width;
        self.video_height = height;
        self.y_texture = y_texture;
        self.y_view = y_view;
        self.uv_texture = uv_texture;
        self.uv_view = uv_view;
        self.render_bg = Self::create_render_bind_group(
            device,
            &self.render_bgl,
            &self.uniform_buffer,
            &self.theme_buffer,
            &self.instance_buffer,
            &self.morphed_vertex_buffer,
            &self.y_view,
            &self.uv_view,
            &self.nv12_sampler,
        );
    }

    /// Upload tightly-packed NV12 Y (`R8Unorm`) and UV (`Rg8Unorm`) planes into the pre-allocated textures.
    ///
    /// Steady-state uploads perform zero texture or heap allocations. If video resolution changes,
    /// call [`Self::ensure_video_size`] or [`Self::upload_nv12_resized`] first.
    pub fn upload_nv12(
        &self,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        y_plane: &[u8],
        uv_plane: &[u8],
    ) {
        let uv_stride = width.div_ceil(2) * 2;
        self.upload_nv12_strided(queue, width, height, width, y_plane, uv_stride, uv_plane);
    }

    /// Resize NV12 textures if `(width, height)` changed, then upload Y + UV planes.
    pub fn upload_nv12_resized(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        y_plane: &[u8],
        uv_plane: &[u8],
    ) {
        self.ensure_video_size(device, width, height);
        self.upload_nv12(queue, width, height, y_plane, uv_plane);
    }

    /// Upload strided NV12 Y + UV planes into the pre-allocated textures.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_nv12_strided(
        &self,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        y_stride: u32,
        y_plane: &[u8],
        uv_stride: u32,
        uv_plane: &[u8],
    ) {
        assert_eq!(
            (width, height),
            (self.video_width, self.video_height),
            "NV12 dimensions ({width}x{height}) do not match allocated textures ({}x{}); call ensure_video_size first",
            self.video_width,
            self.video_height
        );

        let uv_w = width.div_ceil(2);
        let uv_h = height.div_ceil(2);

        queue.write_texture(
            self.y_texture.as_image_copy(),
            y_plane,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(y_stride),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        queue.write_texture(
            self.uv_texture.as_image_copy(),
            uv_plane,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(uv_stride),
                rows_per_image: Some(uv_h),
            },
            wgpu::Extent3d {
                width: uv_w,
                height: uv_h,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Upload an updated 4KB `ThemeUbo` token table.
    pub fn upload_theme(&self, queue: &wgpu::Queue, theme: &ThemeUbo) {
        queue.write_buffer(&self.theme_buffer, 0, bytemuck::bytes_of(theme));
    }

    /// Upload frame uniforms and analytical SDF masked video instances (zero steady-state allocations).
    pub fn upload_instances(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: &FrameUniforms,
        instances: &[GpuNodeInstance],
    ) {
        self.upload_instances_and_rings(device, queue, uniforms, instances, &[], &[]);
    }

    /// Upload frame uniforms, masked video instances, and optional `N`-vertex normalized Bézier point-rings.
    pub fn upload_instances_and_rings(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: &FrameUniforms,
        instances: &[GpuNodeInstance],
        src_rings: &[[f32; 2]],
        dst_rings: &[[f32; 2]],
    ) {
        let active_ring_n = if uniforms.counts[1] >= 3 {
            uniforms.counts[1]
        } else {
            self.ring_n
        };
        self.ring_n = active_ring_n;

        let instance_count = instances.len();
        let expected_vertices = instance_count * (self.ring_n as usize);
        let max_src_dst = src_rings.len().min(dst_rings.len());
        let upload_vertices = expected_vertices.min(max_src_dst);

        let mut rebind = false;
        if instance_count > self.instance_capacity {
            let new_cap = instance_count.next_power_of_two();
            self.instance_buffer = Self::create_instance_buffer(device, new_cap);
            self.instance_capacity = new_cap;
            rebind = true;
        }
        if upload_vertices > self.vertex_capacity {
            let new_vcap = upload_vertices.next_power_of_two();
            self.src_vertex_buffer = Self::create_vertex_buffer(
                device,
                "morphcore_video_nv12_src_vertices",
                new_vcap,
                false,
            );
            self.dst_vertex_buffer = Self::create_vertex_buffer(
                device,
                "morphcore_video_nv12_dst_vertices",
                new_vcap,
                false,
            );
            self.morphed_vertex_buffer = Self::create_vertex_buffer(
                device,
                "morphcore_video_nv12_morphed_vertices",
                new_vcap,
                true,
            );
            self.vertex_capacity = new_vcap;
            rebind = true;
        }

        if rebind {
            self.compute_bg = Self::create_compute_bind_group(
                device,
                &self.compute_bgl,
                &self.uniform_buffer,
                &self.instance_buffer,
                &self.src_vertex_buffer,
                &self.dst_vertex_buffer,
                &self.morphed_vertex_buffer,
            );
            self.render_bg = Self::create_render_bind_group(
                device,
                &self.render_bgl,
                &self.uniform_buffer,
                &self.theme_buffer,
                &self.instance_buffer,
                &self.morphed_vertex_buffer,
                &self.y_view,
                &self.uv_view,
                &self.nv12_sampler,
            );
        }

        let mut gpu_uniforms = *uniforms;
        gpu_uniforms.counts[0] = instance_count as u32;
        gpu_uniforms.counts[1] = self.ring_n;
        gpu_uniforms.counts[2] = upload_vertices as u32;

        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&gpu_uniforms));
        if !instances.is_empty() {
            queue.write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(instances));
        }
        if upload_vertices > 0 {
            queue.write_buffer(
                &self.src_vertex_buffer,
                0,
                bytemuck::cast_slice(&src_rings[..upload_vertices]),
            );
            queue.write_buffer(
                &self.dst_vertex_buffer,
                0,
                bytemuck::cast_slice(&dst_rings[..upload_vertices]),
            );
        }
    }

    /// Encode the GPU compute morph pass (`cs_morph`) for `N`-vertex point-ring masks.
    pub fn record_compute_pass(&self, encoder: &mut wgpu::CommandEncoder, total_vertices: u32) {
        if total_vertices == 0 {
            return;
        }
        let workgroups = total_vertices.div_ceil(Self::WORKGROUP_SIZE);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("morphcore_video_nv12_compute_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.compute_pipeline);
        pass.set_bind_group(0, &self.compute_bg, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }

    /// Encode the NV12 masked video render pass for a sub-range of uploaded instances.
    pub fn record_render_pass_range(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        clear_color: Option<wgpu::Color>,
        format: wgpu::TextureFormat,
        instance_range: core::ops::Range<u32>,
    ) {
        let _ = self.ensure_render_pipeline(device, format);
        let pipeline = &self
            .render_pipelines
            .iter()
            .find(|(f, _)| *f == format)
            .expect("pipeline ensured")
            .1;

        let load = match clear_color {
            Some(c) => wgpu::LoadOp::Clear(c),
            None => wgpu::LoadOp::Load,
        };

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("morphcore_video_nv12_render_pass"),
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

        if !instance_range.is_empty() {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.render_bg, &[]);
            pass.draw(0..6, instance_range);
        }
    }

    /// Encode the NV12 masked video render pass into `encoder` (zero heap allocations).
    pub fn record_render_pass(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        clear_color: Option<wgpu::Color>,
        format: wgpu::TextureFormat,
        instance_count: u32,
    ) {
        self.record_render_pass_range(device, encoder, target_view, clear_color, format, 0..instance_count);
    }

    /// Upload uniforms, instances, optional point-rings, run `cs_morph` (when rings are given),
    /// and render NV12 masked video onto `GpuContext`'s offscreen `Rgba8UnormSrgb` target.
    pub fn render_offscreen(
        &mut self,
        ctx: &GpuContext,
        uniforms: &FrameUniforms,
        instances: &[GpuNodeInstance],
        rings: Option<MorphRingPair<'_>>,
        clear_color: Option<wgpu::Color>,
    ) -> Result<(), GpuError> {
        let offscreen = ctx
            .offscreen
            .as_ref()
            .ok_or(GpuError::MissingOffscreenTarget)?;

        let (src_rings, dst_rings) = rings.unwrap_or((&[], &[]));
        self.upload_instances_and_rings(
            &ctx.device,
            &ctx.queue,
            uniforms,
            instances,
            src_rings,
            dst_rings,
        );

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("morphcore_video_nv12_offscreen"),
            });

        let instance_count = instances.len() as u32;
        let expected_vertices = (instance_count as usize) * (self.ring_n as usize);
        let uploaded_vertices = expected_vertices.min(src_rings.len().min(dst_rings.len())) as u32;
        if uploaded_vertices > 0 {
            self.record_compute_pass(&mut encoder, uploaded_vertices);
        }

        self.record_render_pass(
            &ctx.device,
            &mut encoder,
            &offscreen.view,
            clear_color,
            offscreen.format,
            instance_count,
        );

        ctx.queue.submit(Some(encoder.finish()));
        Ok(())
    }
}
