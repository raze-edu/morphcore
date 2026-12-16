use std::path::Path;

use morphcore_core::gpu_types::{FrameUniforms, GpuNodeInstance};

use crate::context::{GpuContext, GpuError, GpuSurface, OffscreenTarget};
use crate::pipeline::{KawaseBlurPass, SdfPipeline, ThemeUbo};

/// Outcome of a windowed surface render call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceFrameOutcome {
    Presented,
    PresentedSuboptimal,
    Skipped,
    Reconfigured,
}

/// High-level MorphCore GPU SDF & Kawase blur renderer.
///
/// Steady-state calls to [`MorphRenderer::render_offscreen`] and
/// [`MorphRenderer::render_to_surface`] perform zero heap allocations.
pub struct MorphRenderer {
    pub context: GpuContext,
    pub sdf_pipeline: SdfPipeline,
    pub kawase_blur: Option<KawaseBlurPass>,
    pub clear_color: wgpu::Color,
}

impl MorphRenderer {
    /// Create a headless renderer backed by an `Rgba8UnormSrgb` offscreen target.
    pub fn new_headless(width: u32, height: u32) -> Result<Self, GpuError> {
        let context = GpuContext::new_headless(width, height)?;
        let sdf_pipeline = SdfPipeline::new(
            &context.device,
            &context.queue,
            SdfPipeline::DEFAULT_INITIAL_CAPACITY,
            OffscreenTarget::FORMAT,
        );
        let kawase_blur = Some(KawaseBlurPass::new(
            &context.device,
            width,
            height,
            OffscreenTarget::FORMAT,
            KawaseBlurPass::DEFAULT_LEVELS,
        ));

        Ok(Self {
            context,
            sdf_pipeline,
            kawase_blur,
            clear_color: wgpu::Color::TRANSPARENT,
        })
    }

    /// Create a renderer attached to a windowed `wgpu::Surface`.
    pub fn new_with_surface<'window>(
        target: impl Into<wgpu::SurfaceTarget<'window>>,
        width: u32,
        height: u32,
    ) -> Result<(Self, GpuSurface<'window>), GpuError> {
        let (context, gpu_surface) = GpuContext::new_with_surface(target, width, height)?;
        let sdf_pipeline = SdfPipeline::new(
            &context.device,
            &context.queue,
            SdfPipeline::DEFAULT_INITIAL_CAPACITY,
            gpu_surface.config.format,
        );
        Ok((
            Self {
                context,
                sdf_pipeline,
                kawase_blur: None,
                clear_color: wgpu::Color::TRANSPARENT,
            },
            gpu_surface,
        ))
    }

    /// Wrap an existing [`GpuContext`] into a `MorphRenderer`.
    pub fn from_context(context: GpuContext, initial_format: wgpu::TextureFormat) -> Self {
        let sdf_pipeline = SdfPipeline::new(
            &context.device,
            &context.queue,
            SdfPipeline::DEFAULT_INITIAL_CAPACITY,
            initial_format,
        );
        let kawase_blur = context.offscreen.as_ref().map(|off| {
            KawaseBlurPass::new(
                &context.device,
                off.width,
                off.height,
                off.format,
                KawaseBlurPass::DEFAULT_LEVELS,
            )
        });
        Self {
            context,
            sdf_pipeline,
            kawase_blur,
            clear_color: wgpu::Color::TRANSPARENT,
        }
    }

    /// Set the render pass clear color.
    pub fn set_clear_color(&mut self, color: wgpu::Color) {
        self.clear_color = color;
    }

    /// Upload a 4KB semantic OKLab theme token table (`ThemeUbo`).
    pub fn update_theme(&self, theme: &ThemeUbo) {
        self.sdf_pipeline.upload_theme(&self.context.queue, theme);
    }

    /// Render SDF instances into the headless offscreen texture (zero steady-state heap allocations).
    pub fn render_offscreen(
        &mut self,
        uniforms: &FrameUniforms,
        instances: &[GpuNodeInstance],
    ) -> Result<(), GpuError> {
        let offscreen = self
            .context
            .offscreen
            .as_ref()
            .ok_or(GpuError::MissingOffscreenTarget)?;

        self.sdf_pipeline.upload_frame(
            &self.context.device,
            &self.context.queue,
            uniforms,
            instances,
        );

        let mut encoder =
            self.context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("morphcore_offscreen_encoder"),
                });

        self.sdf_pipeline.record_pass(
            &self.context.device,
            &mut encoder,
            &offscreen.view,
            self.clear_color,
            offscreen.format,
            instances.len() as u32,
        );

        self.context.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// Render SDF instances into the offscreen texture and apply a Dual-Filter Kawase blur pass.
    pub fn render_offscreen_blurred(
        &mut self,
        uniforms: &FrameUniforms,
        instances: &[GpuNodeInstance],
        blur_levels: u32,
    ) -> Result<(), GpuError> {
        let offscreen = self
            .context
            .offscreen
            .as_ref()
            .ok_or(GpuError::MissingOffscreenTarget)?;

        self.sdf_pipeline.upload_frame(
            &self.context.device,
            &self.context.queue,
            uniforms,
            instances,
        );

        let blur = self.kawase_blur.get_or_insert_with(|| {
            KawaseBlurPass::new(
                &self.context.device,
                offscreen.width,
                offscreen.height,
                offscreen.format,
                KawaseBlurPass::DEFAULT_LEVELS,
            )
        });
        blur.resize(&self.context.device, offscreen.width, offscreen.height);

        let mut encoder =
            self.context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("morphcore_offscreen_blurred_encoder"),
                });

        self.sdf_pipeline.record_pass(
            &self.context.device,
            &mut encoder,
            &offscreen.view,
            self.clear_color,
            offscreen.format,
            instances.len() as u32,
        );

        blur.encode(&mut encoder, &offscreen.texture, blur_levels);

        encoder.copy_texture_to_texture(
            blur.output_texture().as_image_copy(),
            offscreen.texture.as_image_copy(),
            wgpu::Extent3d {
                width: offscreen.width,
                height: offscreen.height,
                depth_or_array_layers: 1,
            },
        );

        self.context.queue.submit(Some(encoder.finish()));
        Ok(())
    }

    /// Render SDF instances directly to a windowed `GpuSurface` (zero steady-state heap allocations).
    pub fn render_to_surface(
        &mut self,
        gpu_surface: &GpuSurface<'_>,
        uniforms: &FrameUniforms,
        instances: &[GpuNodeInstance],
    ) -> Result<SurfaceFrameOutcome, GpuError> {
        let (frame, suboptimal) = match gpu_surface.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => (frame, false),
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => (frame, true),
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                gpu_surface.reconfigure(&self.context.device);
                return Ok(SurfaceFrameOutcome::Reconfigured);
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return Ok(SurfaceFrameOutcome::Skipped);
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                return Err(GpuError::SurfaceUnsupported);
            }
        };

        self.sdf_pipeline.upload_frame(
            &self.context.device,
            &self.context.queue,
            uniforms,
            instances,
        );

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder =
            self.context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("morphcore_surface_encoder"),
                });

        self.sdf_pipeline.record_pass(
            &self.context.device,
            &mut encoder,
            &view,
            self.clear_color,
            gpu_surface.config.format,
            instances.len() as u32,
        );

        self.context.queue.submit(Some(encoder.finish()));
        self.context.queue.present(frame);

        Ok(if suboptimal {
            SurfaceFrameOutcome::PresentedSuboptimal
        } else {
            SurfaceFrameOutcome::Presented
        })
    }

    /// Read back the offscreen texture as tight `width * height * 4` RGBA8 bytes.
    pub fn readback_rgba(&mut self) -> Result<Vec<u8>, GpuError> {
        let offscreen = self
            .context
            .offscreen
            .as_mut()
            .ok_or(GpuError::MissingOffscreenTarget)?;
        offscreen.readback_rgba(&self.context.device, &self.context.queue)
    }

    /// Read back the offscreen texture into a caller-provided buffer (zero alloc if already sized).
    pub fn readback_rgba_into(&mut self, out: &mut Vec<u8>) -> Result<(), GpuError> {
        let offscreen = self
            .context
            .offscreen
            .as_ref()
            .ok_or(GpuError::MissingOffscreenTarget)?;
        offscreen.readback_into(&self.context.device, &self.context.queue, out)
    }

    /// Save the current offscreen texture to a PNG file using the `png` crate.
    pub fn save_offscreen_png(&mut self, path: impl AsRef<Path>) -> Result<(), GpuError> {
        let offscreen = self
            .context
            .offscreen
            .as_mut()
            .ok_or(GpuError::MissingOffscreenTarget)?;
        offscreen.save_png(&self.context.device, &self.context.queue, path)
    }

    /// Read back the current offscreen texture as tight 8-bit RGBA bytes without disk I/O.
    pub fn readback_offscreen_rgba(&mut self) -> Result<&[u8], GpuError> {
        let offscreen = self
            .context
            .offscreen
            .as_mut()
            .ok_or(GpuError::MissingOffscreenTarget)?;
        offscreen.readback_rgba_slice(&self.context.device, &self.context.queue)
    }
}

#[cfg(test)]
mod tests {
    use morphcore_core::gpu_types::{node_flags, CsgOp, FillKind, FrameUniforms, GpuNodeInstance, ShapeKind};
    use morphcore_theme::{ThemeTransition, ThemeUbo, TokenId, DARK_OKLCH, LIGHT_OKLCH};

    use super::*;
    use crate::PathMorphPipeline;

    #[test]
    fn gpu_renderer_and_path_morph_accept_morphcore_theme_ubo() {
        let mut renderer = MorphRenderer::new_headless(64, 64).expect("headless GPU init");
        let path_pipeline = PathMorphPipeline::new(
            &renderer.context.device,
            &renderer.context.queue,
            16,
            4,
            OffscreenTarget::FORMAT,
        );

        let mut ubo: ThemeUbo = DARK_OKLCH.to_ubo();
        renderer.update_theme(&ubo);
        path_pipeline.upload_theme(&renderer.context.queue, &ubo);

        let node = GpuNodeInstance {
            pos_size: [32.0, 32.0, 24.0, 24.0],
            params_a: [0.0; 4],
            params_b: [0.0; 4],
            color_a: [0.0; 4],
            color_b: [0.0; 4],
            grad_geom: [-1.0, -1.0, 1.0, 1.0],
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            flags: [
                GpuNodeInstance::pack_kinds(
                    ShapeKind::Circle,
                    ShapeKind::Circle,
                    FillKind::Solid,
                    CsgOp::None,
                ),
                GpuNodeInstance::pack_tokens(
                    TokenId::SurfacePrimary.as_u16(),
                    TokenId::AccentPrimary.as_u16(),
                ),
                node_flags::VISIBLE | node_flags::USE_TOKEN_A,
                0,
            ],
        };
        let uniforms = FrameUniforms {
            viewport: [64.0, 64.0, 1.0, 0.0],
            counts: [1, 16, 0, 0],
            ..Default::default()
        };

        renderer.render_offscreen(&uniforms, &[node]).expect("dark render");
        let dark_rgba = renderer.readback_rgba().expect("dark readback");

        let mut tr = ThemeTransition::new(&DARK_OKLCH, &LIGHT_OKLCH, 0.2);
        while tr.advance(1.0 / 120.0, &mut ubo) {}
        renderer.update_theme(&ubo);
        path_pipeline.upload_theme(&renderer.context.queue, &ubo);
        renderer.render_offscreen(&uniforms, &[node]).expect("light render");
        let light_rgba = renderer.readback_rgba().expect("light readback");

        let idx = ((32 * 64 + 32) * 4) as usize;
        assert!(
            light_rgba[idx] > dark_rgba[idx],
            "LIGHT_OKLCH SurfacePrimary should render brighter than DARK_OKLCH: dark={:?}, light={:?}",
            &dark_rgba[idx..idx + 4],
            &light_rgba[idx..idx + 4]
        );
    }
}
