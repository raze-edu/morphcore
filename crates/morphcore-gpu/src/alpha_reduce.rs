use std::mem::size_of;
use std::sync::mpsc;

use bytemuck::{Pod, Zeroable};

use crate::context::{GpuContext, GpuError};

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct AlphaReduceParams {
    width: u32,
    height: u32,
    alpha_eps: f32,
    _pad: u32,
}

/// GPU alpha reduction output containing the tight non-transparent pixel AABB
/// and a compact `64x64` 1-bit alpha bitmask (`128` `u32` words = 512 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, PartialEq, Eq)]
pub struct AlphaReduceOutput {
    /// Minimum inclusive non-transparent X pixel coordinate (`u32::MAX` if empty).
    pub min_x: u32,
    /// Minimum inclusive non-transparent Y pixel coordinate (`u32::MAX` if empty).
    pub min_y: u32,
    /// Maximum inclusive non-transparent X pixel coordinate (`0` if empty).
    pub max_x: u32,
    /// Maximum inclusive non-transparent Y pixel coordinate (`0` if empty).
    pub max_y: u32,
    /// Row-major `64x64` 1-bit alpha mask (`bit = gy * 64 + gx`, word `bit >> 5`, mask `1 << (bit & 31)`).
    pub bitmask: [u32; 128],
}

impl AlphaReduceOutput {
    /// Sentinel value representing a completely transparent or zero-sized texture.
    pub const fn empty() -> Self {
        Self {
            min_x: u32::MAX,
            min_y: u32::MAX,
            max_x: 0,
            max_y: 0,
            bitmask: [0u32; 128],
        }
    }

    /// Returns `true` when no non-transparent pixels (`alpha > eps`) were found.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.min_x > self.max_x || self.min_y > self.max_y
    }

    /// Returns `Some([min_x, min_y, max_x, max_y])` (inclusive pixel bounds) if non-empty.
    #[inline]
    pub const fn bounds(&self) -> Option<[u32; 4]> {
        if self.is_empty() {
            None
        } else {
            Some([self.min_x, self.min_y, self.max_x, self.max_y])
        }
    }

    /// Returns `Some([min_x, min_y, max_x + 1, max_y + 1])` in `f32` exclusive-max region
    /// coordinates suitable for OS click-through window region syncing, or `None` if empty.
    #[inline]
    pub fn to_region_rect(&self) -> Option<[f32; 4]> {
        if self.is_empty() {
            None
        } else {
            Some([
                self.min_x as f32,
                self.min_y as f32,
                self.max_x.saturating_add(1) as f32,
                self.max_y.saturating_add(1) as f32,
            ])
        }
    }

    /// Queries grid cell `(gx, gy)` in `0..64 x 0..64` from the 512-byte bitmask.
    #[inline]
    pub const fn sample_cell(&self, gx: u32, gy: u32) -> bool {
        if gx >= 64 || gy >= 64 {
            return false;
        }
        let bit_idx = gy * 64 + gx;
        let word = self.bitmask[(bit_idx >> 5) as usize];
        ((word >> (bit_idx & 31)) & 1) != 0
    }

    /// Queries normalized UV coordinates `(u, v)` in `[0.0, 1.0]^2` against the `64x64` bitmask.
    #[inline]
    pub fn sample_uv(&self, u: f32, v: f32) -> bool {
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return false;
        }
        let gx = ((u * 64.0).floor() as u32).min(63);
        let gy = ((v * 64.0).floor() as u32).min(63);
        self.sample_cell(gx, gy)
    }

    /// Queries pixel `(x, y)` in a `(width, height)` texture against the `64x64` bitmask.
    #[inline]
    pub fn sample_pixel(&self, x: u32, y: u32, width: u32, height: u32) -> bool {
        if width == 0 || height == 0 || x >= width || y >= height {
            return false;
        }
        let gx = ((x * 64) / width).min(63);
        let gy = ((y * 64) / height).min(63);
        self.sample_cell(gx, gy)
    }
}

impl Default for AlphaReduceOutput {
    fn default() -> Self {
        Self::empty()
    }
}

/// GPU Compute Shader reduction pipeline computing a tight non-transparent pixel AABB
/// and a compact 512-byte `64x64` alpha bitmask from `Rgba8Unorm` / `Rgba8UnormSrgb` textures.
pub struct AlphaReducePipeline {
    params_buffer: wgpu::Buffer,
    result_buffer: wgpu::Buffer,
    staging_buffer: wgpu::Buffer,
    bind_group_layout: wgpu::BindGroupLayout,
    compute_pipeline: wgpu::ComputePipeline,
}

impl AlphaReducePipeline {
    /// Default alpha threshold (`~0.5 / 255.0`), treating any `alpha_u8 >= 1` as non-transparent.
    pub const DEFAULT_ALPHA_EPS: f32 = 1.0 / 510.0;

    /// Create a new [`AlphaReducePipeline`] with pre-allocated parameter, SSBO, and staging buffers.
    pub fn new(device: &wgpu::Device) -> Self {
        let params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("morphcore_alpha_reduce_params"),
            size: size_of::<AlphaReduceParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let result_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("morphcore_alpha_reduce_result"),
            size: size_of::<AlphaReduceOutput>() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("morphcore_alpha_reduce_staging"),
            size: size_of::<AlphaReduceOutput>() as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("morphcore_alpha_reduce_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            size_of::<AlphaReduceParams>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            size_of::<AlphaReduceOutput>() as u64,
                        ),
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("morphcore_alpha_reduce_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("morphcore_alpha_reduce_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/alpha_reduce.wgsl").into()),
        });

        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("morphcore_alpha_reduce_compute"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_alpha_reduce"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Self {
            params_buffer,
            result_buffer,
            staging_buffer,
            bind_group_layout,
            compute_pipeline,
        }
    }

    /// Encode the alpha reduction compute pass and copy into the internal staging buffer.
    ///
    /// Resets the result SSBO via `queue.write_buffer` prior to dispatch.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_reduce(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        width: u32,
        height: u32,
        alpha_eps: f32,
    ) {
        let empty = AlphaReduceOutput::empty();
        queue.write_buffer(&self.result_buffer, 0, bytemuck::bytes_of(&empty));

        let params = AlphaReduceParams {
            width,
            height,
            alpha_eps,
            _pad: 0,
        };
        queue.write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&params));

        if width > 0 && height > 0 {
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("morphcore_alpha_reduce_bg"),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.params_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.result_buffer.as_entire_binding(),
                    },
                ],
            });

            let wg_x = width.div_ceil(8);
            let wg_y = height.div_ceil(8);
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("morphcore_alpha_reduce_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.compute_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        encoder.copy_buffer_to_buffer(
            &self.result_buffer,
            0,
            &self.staging_buffer,
            0,
            size_of::<AlphaReduceOutput>() as u64,
        );
    }

    /// Map the staging buffer and read back the [`AlphaReduceOutput`].
    pub fn readback_staging(&self, device: &wgpu::Device) -> Result<AlphaReduceOutput, GpuError> {
        let (tx, rx) = mpsc::sync_channel(1);
        self.staging_buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        device.poll(wgpu::PollType::wait_indefinitely())?;
        rx.recv().map_err(|_| GpuError::ReadbackChannelClosed)??;

        let out = {
            let view = self.staging_buffer.slice(..).get_mapped_range()?;
            *bytemuck::from_bytes::<AlphaReduceOutput>(&view)
        };
        self.staging_buffer.unmap();
        Ok(out)
    }

    /// Run the GPU alpha reduction pass on `view` (`width x height`) using [`Self::DEFAULT_ALPHA_EPS`]
    /// and synchronously read back [`AlphaReduceOutput`].
    pub fn reduce_texture(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        view: &wgpu::TextureView,
        width: u32,
        height: u32,
    ) -> Result<AlphaReduceOutput, GpuError> {
        self.reduce_texture_with_eps(device, queue, view, width, height, Self::DEFAULT_ALPHA_EPS)
    }

    /// Run the GPU alpha reduction pass on `view` with a custom `alpha_eps` threshold
    /// and synchronously read back [`AlphaReduceOutput`].
    pub fn reduce_texture_with_eps(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        view: &wgpu::TextureView,
        width: u32,
        height: u32,
        alpha_eps: f32,
    ) -> Result<AlphaReduceOutput, GpuError> {
        if width == 0 || height == 0 {
            return Ok(AlphaReduceOutput::empty());
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("morphcore_alpha_reduce_encoder"),
        });
        self.encode_reduce(device, queue, &mut encoder, view, width, height, alpha_eps);
        queue.submit(Some(encoder.finish()));
        self.readback_staging(device)
    }

    /// Run the GPU alpha reduction pass over `GpuContext`'s offscreen texture.
    pub fn reduce_offscreen(&self, ctx: &GpuContext) -> Result<AlphaReduceOutput, GpuError> {
        let offscreen = ctx
            .offscreen
            .as_ref()
            .ok_or(GpuError::MissingOffscreenTarget)?;
        self.reduce_texture(
            &ctx.device,
            &ctx.queue,
            &offscreen.view,
            offscreen.width,
            offscreen.height,
        )
    }
}
