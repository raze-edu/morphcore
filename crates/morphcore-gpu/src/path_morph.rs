use std::mem::size_of;

use morphcore_core::gpu_types::{FrameUniforms, GpuNodeInstance};

use crate::context::{GpuContext, GpuError};
use crate::pipeline::ThemeUbo;

/// GPU compute + analytical winding-number vector path morphing pipeline.
///
/// Interpolates normalized `ring_n`-vertex source and target point-rings on the GPU
/// via `@compute @workgroup_size(64)` into a morphed vertex SSBO, then renders the
/// closed paths using exact winding-number and segment-distance `fwidth` AA with
/// OKLab/OKLCH solid & gradient fills.
pub struct PathMorphPipeline {
    ring_n: u32,
    path_capacity: usize,
    vertex_capacity: usize,
    uniform_buffer: wgpu::Buffer,
    theme_buffer: wgpu::Buffer,
    instance_buffer: wgpu::Buffer,
    src_vertex_buffer: wgpu::Buffer,
    dst_vertex_buffer: wgpu::Buffer,
    morphed_vertex_buffer: wgpu::Buffer,
    compute_bgl: wgpu::BindGroupLayout,
    compute_bg: wgpu::BindGroup,
    compute_pipeline: wgpu::ComputePipeline,
    render_bgl: wgpu::BindGroupLayout,
    render_bg: wgpu::BindGroup,
    render_pipeline_layout: wgpu::PipelineLayout,
    shader_module: wgpu::ShaderModule,
    render_pipelines: Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
}

impl PathMorphPipeline {
    /// Default canonical point-ring vertex count per shape.
    pub const DEFAULT_RING_N: u32 = 64;
    /// Default initial pre-allocated path instance capacity.
    pub const DEFAULT_INITIAL_PATH_CAPACITY: usize = 256;
    /// Compute workgroup size matching `@workgroup_size(64)` in `path_morph.wgsl`.
    pub const WORKGROUP_SIZE: u32 = 64;

    /// Create a new [`PathMorphPipeline`] with pre-allocated buffers for `initial_path_capacity`
    /// shapes of `ring_n` vertices each.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        ring_n: u32,
        initial_path_capacity: usize,
        initial_format: wgpu::TextureFormat,
    ) -> Self {
        let ring_n = ring_n.max(3);
        let path_capacity = initial_path_capacity.max(16);
        let vertex_capacity = (path_capacity * ring_n as usize).max(Self::WORKGROUP_SIZE as usize);

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("morphcore_path_morph_uniforms"),
            size: size_of::<FrameUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let theme_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("morphcore_path_morph_theme_ubo"),
            size: size_of::<ThemeUbo>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let default_theme = ThemeUbo::default();
        queue.write_buffer(&theme_buffer, 0, bytemuck::bytes_of(&default_theme));

        let instance_buffer = Self::create_instance_buffer(device, path_capacity);
        let src_vertex_buffer =
            Self::create_vertex_buffer(device, "morphcore_path_src_vertices", vertex_capacity, false);
        let dst_vertex_buffer =
            Self::create_vertex_buffer(device, "morphcore_path_dst_vertices", vertex_capacity, false);
        let morphed_vertex_buffer =
            Self::create_vertex_buffer(device, "morphcore_path_morphed_vertices", vertex_capacity, true);

        let compute_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("morphcore_path_morph_compute_bgl"),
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
            label: Some("morphcore_path_morph_render_bgl"),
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
        );

        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("morphcore_path_morph_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/path_morph.wgsl").into()),
        });

        let compute_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("morphcore_path_morph_compute_layout"),
                bind_group_layouts: &[Some(&compute_bgl)],
                immediate_size: 0,
            });

        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("morphcore_path_morph_compute"),
            layout: Some(&compute_pipeline_layout),
            module: &shader_module,
            entry_point: Some("cs_morph"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let render_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("morphcore_path_morph_render_layout"),
                bind_group_layouts: &[Some(&render_bgl)],
                immediate_size: 0,
            });

        let mut this = Self {
            ring_n,
            path_capacity,
            vertex_capacity,
            uniform_buffer,
            theme_buffer,
            instance_buffer,
            src_vertex_buffer,
            dst_vertex_buffer,
            morphed_vertex_buffer,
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
            label: Some("morphcore_path_morph_instances"),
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
            label: Some("morphcore_path_morph_compute_bg"),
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

    fn create_render_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniform_buffer: &wgpu::Buffer,
        theme_buffer: &wgpu::Buffer,
        instance_buffer: &wgpu::Buffer,
        morphed_vertex_buffer: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("morphcore_path_morph_render_bg"),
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
            ],
        })
    }

    /// Ensure a cached `RenderPipeline` exists for `format` (zero steady-state alloc).
    pub fn ensure_render_pipeline(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> &wgpu::RenderPipeline {
        if let Some(pos) = self.render_pipelines.iter().position(|(f, _)| *f == format) {
            return &self.render_pipelines[pos].1;
        }
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("path_morph_render"),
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
                entry_point: Some("path_morph_render"),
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

    /// Configured vertex count per closed point-ring.
    #[inline]
    pub fn ring_n(&self) -> u32 {
        self.ring_n
    }

    /// Update the active vertex count per closed point-ring (clamped to `>= 3`).
    #[inline]
    pub fn set_ring_n(&mut self, ring_n: u32) {
        self.ring_n = ring_n.max(3);
    }

    /// Current pre-allocated path instance capacity.
    #[inline]
    pub fn path_capacity(&self) -> usize {
        self.path_capacity
    }

    /// Current pre-allocated vertex capacity across all rings.
    #[inline]
    pub fn vertex_capacity(&self) -> usize {
        self.vertex_capacity
    }

    /// Underlying morphed vertex SSBO produced by `cs_morph`.
    #[inline]
    pub fn morphed_vertices_buffer(&self) -> &wgpu::Buffer {
        &self.morphed_vertex_buffer
    }

    /// Upload an updated 4KB `ThemeUbo` token table.
    pub fn upload_theme(&self, queue: &wgpu::Queue, theme: &ThemeUbo) {
        queue.write_buffer(&self.theme_buffer, 0, bytemuck::bytes_of(theme));
    }

    /// Upload frame uniforms, path instances, and source/target normalized point-rings.
    ///
    /// `src_rings` and `dst_rings` must contain at least `instances.len() * ring_n` vertices
    /// (packed consecutively per path). Steady-state calls perform zero heap allocations.
    pub fn upload_paths(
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

        let path_count = instances.len();
        let expected_vertices = path_count * (self.ring_n as usize);
        let max_src_dst = src_rings.len().min(dst_rings.len());
        let upload_vertices = expected_vertices.min(max_src_dst);

        let mut rebind = false;
        if path_count > self.path_capacity {
            let new_cap = path_count.next_power_of_two();
            self.instance_buffer = Self::create_instance_buffer(device, new_cap);
            self.path_capacity = new_cap;
            rebind = true;
        }
        if upload_vertices > self.vertex_capacity {
            let new_vcap = upload_vertices.next_power_of_two();
            self.src_vertex_buffer =
                Self::create_vertex_buffer(device, "morphcore_path_src_vertices", new_vcap, false);
            self.dst_vertex_buffer =
                Self::create_vertex_buffer(device, "morphcore_path_dst_vertices", new_vcap, false);
            self.morphed_vertex_buffer =
                Self::create_vertex_buffer(device, "morphcore_path_morphed_vertices", new_vcap, true);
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
            );
        }

        let mut gpu_uniforms = *uniforms;
        gpu_uniforms.counts[0] = path_count as u32;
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

    /// Encode the GPU compute pass (`cs_morph`) interpolating `src_rings` -> `dst_rings`
    /// into `morphed_vertex_buffer` (zero heap allocations).
    pub fn record_compute_pass(&self, encoder: &mut wgpu::CommandEncoder, path_count: u32) {
        let total_vertices = path_count.saturating_mul(self.ring_n);
        if total_vertices == 0 {
            return;
        }
        let workgroups = total_vertices.div_ceil(Self::WORKGROUP_SIZE);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("morphcore_path_morph_compute_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.compute_pipeline);
        pass.set_bind_group(0, &self.compute_bg, &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }

    /// Encode the `path_morph_render` pass into `encoder` (zero heap allocations).
    ///
    /// Pass `Some(color)` for `clear_color` to clear `target_view`, or `None` to composite
    /// over existing contents (`LoadOp::Load`).
    pub fn path_morph_render(
        &mut self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        clear_color: Option<wgpu::Color>,
        format: wgpu::TextureFormat,
        path_count: u32,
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
            label: Some("path_morph_render"),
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

        if path_count > 0 {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.render_bg, &[]);
            pass.draw(0..6, 0..path_count);
        }
    }

    /// Upload, dispatch compute morph, and render morphed closed vector paths onto
    /// `GpuContext`'s offscreen texture (`Rgba8UnormSrgb`).
    pub fn render_paths_offscreen(
        &mut self,
        ctx: &GpuContext,
        uniforms: &FrameUniforms,
        instances: &[GpuNodeInstance],
        src_rings: &[[f32; 2]],
        dst_rings: &[[f32; 2]],
        clear_color: Option<wgpu::Color>,
    ) -> Result<(), GpuError> {
        let offscreen = ctx
            .offscreen
            .as_ref()
            .ok_or(GpuError::MissingOffscreenTarget)?;

        self.upload_paths(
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
                label: Some("morphcore_render_paths_offscreen"),
            });

        let path_count = instances.len() as u32;
        self.record_compute_pass(&mut encoder, path_count);
        self.path_morph_render(
            &ctx.device,
            &mut encoder,
            &offscreen.view,
            clear_color,
            offscreen.format,
            path_count,
        );

        ctx.queue.submit(Some(encoder.finish()));
        Ok(())
    }
}
