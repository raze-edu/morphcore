//! Image decoding (PNG, JPEG, BMP, GIF, WebP) and aspect-preserving UV fit helpers.

use std::fmt;
use std::path::{Path, PathBuf};

/// How an image or video texture maps into an element's bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ImageFit {
    /// Scales uniformly to fill the target box, cropping excess edges.
    #[default]
    Cover,
    /// Scales uniformly so the entire image fits inside the target box.
    Contain,
    /// Stretches non-uniformly to match `[0, 1]^2`.
    Fill,
}

impl ImageFit {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "contain" => Self::Contain,
            "fill" | "stretch" => Self::Fill,
            _ => Self::Cover,
        }
    }
}

/// Errors returned by [`DecodedImage`].
#[derive(Debug)]
pub enum ImageError {
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    Decode(image::ImageError),
    InvalidDimensions {
        width: u32,
        height: u32,
        byte_len: usize,
    },
}

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => {
                write!(f, "failed to read image '{}': {source}", path.display())
            }
            Self::Decode(err) => write!(f, "image decode error: {err}"),
            Self::InvalidDimensions {
                width,
                height,
                byte_len,
            } => write!(
                f,
                "invalid RGBA8 dimensions {width}x{height} for {byte_len} bytes"
            ),
        }
    }
}

impl std::error::Error for ImageError {}

/// Decoded RGBA8 image pixel buffer ready for GPU texture/atlas upload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

impl DecodedImage {
    /// Decodes an image file (PNG, JPEG, BMP, GIF, WebP) from disk into RGBA8.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, ImageError> {
        let path_ref = path.as_ref();
        let bytes = std::fs::read(path_ref).map_err(|source| ImageError::Io {
            path: path_ref.to_path_buf(),
            source,
        })?;
        Self::from_bytes(&bytes)
    }

    /// Decodes encoded image bytes into RGBA8.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ImageError> {
        let img = image::load_from_memory(bytes).map_err(ImageError::Decode)?;
        let rgba = img.to_rgba8();
        let (width, height) = rgba.dimensions();
        Ok(Self {
            width,
            height,
            rgba8: rgba.into_raw(),
        })
    }

    /// Wraps a raw RGBA8 pixel buffer after validating its byte length.
    pub fn from_rgba8(width: u32, height: u32, rgba8: Vec<u8>) -> Result<Self, ImageError> {
        let expected = (width as usize).saturating_mul(height as usize).saturating_mul(4);
        if width == 0 || height == 0 || rgba8.len() < expected {
            return Err(ImageError::InvalidDimensions {
                width,
                height,
                byte_len: rgba8.len(),
            });
        }
        let mut buf = rgba8;
        buf.truncate(expected);
        Ok(Self {
            width,
            height,
            rgba8: buf,
        })
    }

    /// Computes a normalized `[u0, v0, u1, v1]` crop/fit rect for a target box `(target_w, target_h)`.
    pub fn compute_uv_rect(&self, target_w: f32, target_h: f32, fit: ImageFit) -> [f32; 4] {
        if self.width == 0 || self.height == 0 || target_w <= 0.0 || target_h <= 0.0 {
            return [0.0, 0.0, 1.0, 1.0];
        }
        let img_aspect = self.width as f32 / self.height as f32;
        let box_aspect = target_w / target_h;
        match fit {
            ImageFit::Fill => [0.0, 0.0, 1.0, 1.0],
            ImageFit::Cover => {
                if (img_aspect - box_aspect).abs() < 1e-4 {
                    [0.0, 0.0, 1.0, 1.0]
                } else if img_aspect > box_aspect {
                    let frac = (box_aspect / img_aspect).clamp(0.0, 1.0);
                    let pad = 0.5 * (1.0 - frac);
                    [pad, 0.0, 1.0 - pad, 1.0]
                } else {
                    let frac = (img_aspect / box_aspect).clamp(0.0, 1.0);
                    let pad = 0.5 * (1.0 - frac);
                    [0.0, pad, 1.0, 1.0 - pad]
                }
            }
            ImageFit::Contain => {
                if (img_aspect - box_aspect).abs() < 1e-4 {
                    [0.0, 0.0, 1.0, 1.0]
                } else if img_aspect > box_aspect {
                    let scale = img_aspect / box_aspect;
                    let pad = 0.5 * (1.0 - scale);
                    [0.0, pad, 1.0, 1.0 - pad]
                } else {
                    let scale = box_aspect / img_aspect;
                    let pad = 0.5 * (1.0 - scale);
                    [pad, 0.0, 1.0 - pad, 1.0]
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn decodes_png_bytes_and_computes_cover_vs_fill_uvs() {
        let mut img = image::RgbaImage::new(200, 100);
        for (x, y, px) in img.enumerate_pixels_mut() {
            *px = image::Rgba([(x % 255) as u8, (y % 255) as u8, 200, 255]);
        }
        let mut encoded = Vec::new();
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut Cursor::new(&mut encoded), image::ImageFormat::Png)
            .expect("encode png");

        let decoded = DecodedImage::from_bytes(&encoded).expect("decode png");
        assert_eq!(decoded.width, 200);
        assert_eq!(decoded.height, 100);
        assert_eq!(decoded.rgba8.len(), 200 * 100 * 4);

        let fill_uv = decoded.compute_uv_rect(100.0, 100.0, ImageFit::Fill);
        assert_eq!(fill_uv, [0.0, 0.0, 1.0, 1.0]);

        // 2:1 image covered into 1:1 square crops horizontally to [0.25, 0.0, 0.75, 1.0]
        let cover_uv = decoded.compute_uv_rect(100.0, 100.0, ImageFit::Cover);
        assert!((cover_uv[0] - 0.25).abs() < 1e-4);
        assert_eq!(cover_uv[1], 0.0);
        assert!((cover_uv[2] - 0.75).abs() < 1e-4);
        assert_eq!(cover_uv[3], 1.0);
    }
}
