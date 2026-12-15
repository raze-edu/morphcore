use std::fmt;
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;
use std::sync::mpsc;

/// Errors produced by MorphCore GPU initialization, rendering, or readback.
#[derive(Debug)]
pub enum GpuError {
    AdapterNotFound(wgpu::RequestAdapterError),
    DeviceRequest(wgpu::RequestDeviceError),
    CreateSurface(wgpu::CreateSurfaceError),
    SurfaceUnsupported,
    MissingOffscreenTarget,
    Poll(wgpu::PollError),
    BufferMap(wgpu::BufferAsyncError),
    MapRange(wgpu::MapRangeError),
    ReadbackChannelClosed,
    Io(std::io::Error),
    Png(png::EncodingError),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AdapterNotFound(e) => write!(f, "no suitable GPU adapter found: {e}"),
            Self::DeviceRequest(e) => write!(f, "failed to create GPU device: {e}"),
            Self::CreateSurface(e) => write!(f, "failed to create window surface: {e}"),
            Self::SurfaceUnsupported => write!(f, "surface has no supported formats or present modes"),
            Self::MissingOffscreenTarget => write!(f, "offscreen render target is not initialized"),
            Self::Poll(e) => write!(f, "device poll failed: {e}"),
            Self::BufferMap(e) => write!(f, "staging buffer map failed: {e}"),
            Self::MapRange(e) => write!(f, "buffer mapped range failed: {e}"),
            Self::ReadbackChannelClosed => write!(f, "GPU readback callback channel closed"),
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Png(e) => write!(f, "PNG encoding error: {e}"),
        }
    }
}

impl std::error::Error for GpuError {}

impl From<wgpu::RequestAdapterError> for GpuError {
    fn from(e: wgpu::RequestAdapterError) -> Self {
        Self::AdapterNotFound(e)
    }
}

impl From<wgpu::RequestDeviceError> for GpuError {
    fn from(e: wgpu::RequestDeviceError) -> Self {
        Self::DeviceRequest(e)
    }
}

impl From<wgpu::CreateSurfaceError> for GpuError {
    fn from(e: wgpu::CreateSurfaceError) -> Self {
        Self::CreateSurface(e)
    }
}

impl From<wgpu::PollError> for GpuError {
    fn from(e: wgpu::PollError) -> Self {
        Self::Poll(e)
    }
}

impl From<wgpu::BufferAsyncError> for GpuError {
    fn from(e: wgpu::BufferAsyncError) -> Self {
        Self::BufferMap(e)
    }
}

impl From<wgpu::MapRangeError> for GpuError {
    fn from(e: wgpu::MapRangeError) -> Self {
        Self::MapRange(e)
    }
}

impl From<std::io::Error> for GpuError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<png::EncodingError> for GpuError {
    fn from(e: png::EncodingError) -> Self {
        Self::Png(e)
    }
}

/// Headless offscreen `Rgba8UnormSrgb` render target with a reused staging readback buffer.
pub struct OffscreenTarget {
    pub width: u32,
    pub height: u32,
    pub format: wgpu::TextureFormat,
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    padded_bytes_per_row: u32,
    staging_buffer: wgpu::Buffer,
    readback_scratch: Vec<u8>,
}

impl OffscreenTarget {
    pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let width = width.max(1);
        let height = height.max(1);
        let (texture, view, padded_bytes_per_row, staging_buffer) =
            Self::create_resources(device, width, height);
        let readback_scratch = Vec::with_capacity((width * height * 4) as usize);

        Self {
            width,
            height,
            format: Self::FORMAT,
            texture,
            view,
            padded_bytes_per_row,
            staging_buffer,
            readback_scratch,
        }
    }

    fn create_resources(
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> (wgpu::Texture, wgpu::TextureView, u32, wgpu::Buffer) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("morphcore_offscreen_target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: Self::FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::TEXTURE_BINDING,
            texture_binding_view_dimension: None,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let unpadded = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded.div_ceil(align) * align;

        let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("morphcore_offscreen_readback_staging"),
            size: (padded_bytes_per_row as u64) * (height as u64),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        (texture, view, padded_bytes_per_row, staging_buffer)
    }

    /// Resize the offscreen target and staging buffer if dimensions changed.
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        if self.width == width && self.height == height {
            return;
        }
        let (texture, view, padded_bytes_per_row, staging_buffer) =
            Self::create_resources(device, width, height);
        self.width = width;
        self.height = height;
        self.texture = texture;
        self.view = view;
        self.padded_bytes_per_row = padded_bytes_per_row;
        self.staging_buffer = staging_buffer;
        let needed = (width * height * 4) as usize;
        if self.readback_scratch.capacity() < needed {
            self.readback_scratch
                .reserve(needed - self.readback_scratch.capacity());
        }
    }

    /// Copy the offscreen texture into the reused staging buffer and download RGBA8 pixels into `out`.
    pub fn readback_into(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        out: &mut Vec<u8>,
    ) -> Result<(), GpuError> {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("morphcore_offscreen_readback"),
        });
        encoder.copy_texture_to_buffer(
            self.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &self.staging_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));

        let (tx, rx) = mpsc::sync_channel(1);
        self.staging_buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        device.poll(wgpu::PollType::wait_indefinitely())?;
        rx.recv().map_err(|_| GpuError::ReadbackChannelClosed)??;

        {
            let view = self.staging_buffer.slice(..).get_mapped_range()?;
            let unpadded = (self.width * 4) as usize;
            let padded = self.padded_bytes_per_row as usize;
            out.clear();
            out.reserve(unpadded * self.height as usize);
            for row in 0..self.height as usize {
                let start = row * padded;
                out.extend_from_slice(&view[start..start + unpadded]);
            }
        }
        self.staging_buffer.unmap();
        Ok(())
    }

    /// Read back RGBA8 pixels using the pre-allocated internal scratch buffer (zero steady-state scratch resize).
    pub fn readback_rgba_slice(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<&[u8], GpuError> {
        let mut scratch = std::mem::take(&mut self.readback_scratch);
        let res = self.readback_into(device, queue, &mut scratch);
        self.readback_scratch = scratch;
        res?;
        Ok(&self.readback_scratch)
    }

    /// Read back an owned RGBA8 byte vector.
    pub fn readback_rgba(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Vec<u8>, GpuError> {
        self.readback_rgba_slice(device, queue)?;
        Ok(self.readback_scratch.clone())
    }

    /// Read back the offscreen texture and save it as an 8-bit RGBA PNG file.
    pub fn save_png(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        path: impl AsRef<Path>,
    ) -> Result<(), GpuError> {
        let width = self.width;
        let height = self.height;
        let pixels = self.readback_rgba_slice(device, queue)?;
        let file = File::create(path)?;
        let writer = BufWriter::new(file);
        let mut encoder = png::Encoder::new(writer, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut png_writer = encoder.write_header()?;
        png_writer.write_image_data(pixels)?;
        png_writer.finish()?;
        Ok(())
    }
}

/// Configured window surface paired with its current `SurfaceConfiguration`.
pub struct GpuSurface<'window> {
    pub surface: wgpu::Surface<'window>,
    pub config: wgpu::SurfaceConfiguration,
}

impl<'window> GpuSurface<'window> {
    /// Reconfigure the surface when the window resizes.
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        if self.config.width == width && self.config.height == height {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(device, &self.config);
    }

    /// Reconfigure the surface with its existing configuration (e.g. after `Outdated`/`Lost`).
    pub fn reconfigure(&self, device: &wgpu::Device) {
        self.surface.configure(device, &self.config);
    }
}

/// Shared `wgpu` v31.0.1 context preferring a high-performance discrete GPU.
pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub adapter_info: wgpu::AdapterInfo,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub offscreen: Option<OffscreenTarget>,
}

impl GpuContext {
    /// Initialize a headless GPU context with an `Rgba8UnormSrgb` offscreen target.
    pub fn new_headless(width: u32, height: u32) -> Result<Self, GpuError> {
        let instance = Self::create_instance();
        let adapter = Self::select_adapter(&instance, None)?;
        let (device, queue) = Self::create_device(&adapter)?;
        let adapter_info = adapter.get_info();
        let offscreen = Some(OffscreenTarget::new(&device, width, height));

        Ok(Self {
            instance,
            adapter,
            adapter_info,
            device,
            queue,
            offscreen,
        })
    }

    /// Initialize a GPU context alongside a configured windowed `wgpu::Surface`.
    pub fn new_with_surface<'window>(
        target: impl Into<wgpu::SurfaceTarget<'window>>,
        width: u32,
        height: u32,
    ) -> Result<(Self, GpuSurface<'window>), GpuError> {
        let instance = Self::create_instance();
        let surface = instance.create_surface(target)?;
        let adapter = Self::select_adapter(&instance, Some(&surface))?;
        let (device, queue) = Self::create_device(&adapter)?;
        let adapter_info = adapter.get_info();

        let gpu_surface = Self::configure_surface(&adapter, &device, surface, width, height)?;

        let ctx = Self {
            instance,
            adapter,
            adapter_info,
            device,
            queue,
            offscreen: None,
        };
        Ok((ctx, gpu_surface))
    }

    /// Create and configure a new surface on an existing `GpuContext`.
    pub fn create_surface<'window>(
        &self,
        target: impl Into<wgpu::SurfaceTarget<'window>>,
        width: u32,
        height: u32,
    ) -> Result<GpuSurface<'window>, GpuError> {
        let surface = self.instance.create_surface(target)?;
        Self::configure_surface(&self.adapter, &self.device, surface, width, height)
    }

    /// Ensure an offscreen target of at least `(width, height)` exists on this context.
    pub fn ensure_offscreen(&mut self, width: u32, height: u32) -> &mut OffscreenTarget {
        match &mut self.offscreen {
            Some(target) => {
                target.resize(&self.device, width, height);
                target
            }
            slot @ None => slot.insert(OffscreenTarget::new(&self.device, width, height)),
        }
    }

    fn create_instance() -> wgpu::Instance {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::PRIMARY;
        wgpu::Instance::new(desc)
    }

    fn select_adapter(
        instance: &wgpu::Instance,
        compatible_surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<wgpu::Adapter, GpuError> {
        let primary_req = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface,
            ..Default::default()
        }));

        if let Ok(adapter) = primary_req {
            // If we got an integrated GPU while a discrete GPU is also available, prefer the discrete GPU.
            if adapter.get_info().device_type != wgpu::DeviceType::DiscreteGpu {
                let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::PRIMARY));
                if let Some(discrete) = adapters.into_iter().find(|a| {
                    a.get_info().device_type == wgpu::DeviceType::DiscreteGpu
                        && compatible_surface
                            .map(|s| a.is_surface_supported(s))
                            .unwrap_or(true)
                }) {
                    return Ok(discrete);
                }
            }
            return Ok(adapter);
        }

        let fallback = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: true,
            compatible_surface,
            ..Default::default()
        }))?;
        Ok(fallback)
    }

    fn create_device(adapter: &wgpu::Adapter) -> Result<(wgpu::Device, wgpu::Queue), GpuError> {
        let desc = wgpu::DeviceDescriptor {
            label: Some("morphcore_device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            ..Default::default()
        };
        let pair = pollster::block_on(adapter.request_device(&desc))?;
        Ok(pair)
    }

    fn configure_surface<'window>(
        adapter: &wgpu::Adapter,
        device: &wgpu::Device,
        surface: wgpu::Surface<'window>,
        width: u32,
        height: u32,
    ) -> Result<GpuSurface<'window>, GpuError> {
        let caps = surface.get_capabilities(adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| {
                matches!(
                    f,
                    wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Rgba8UnormSrgb
                )
            })
            .or_else(|| caps.formats.first().copied())
            .ok_or(GpuError::SurfaceUnsupported)?;

        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else if caps.present_modes.contains(&wgpu::PresentMode::Fifo) {
            wgpu::PresentMode::Fifo
        } else {
            *caps
                .present_modes
                .first()
                .ok_or(GpuError::SurfaceUnsupported)?
        };

        let alpha_mode = if caps
            .alpha_modes
            .contains(&wgpu::CompositeAlphaMode::PreMultiplied)
        {
            wgpu::CompositeAlphaMode::PreMultiplied
        } else if caps
            .alpha_modes
            .contains(&wgpu::CompositeAlphaMode::PostMultiplied)
        {
            wgpu::CompositeAlphaMode::PostMultiplied
        } else {
            *caps
                .alpha_modes
                .first()
                .unwrap_or(&wgpu::CompositeAlphaMode::Auto)
        };

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: width.max(1),
            height: height.max(1),
            present_mode,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: vec![],
        };
        surface.configure(device, &config);
        Ok(GpuSurface { surface, config })
    }
}
