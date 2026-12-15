use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use super::TextError;

static NEXT_FONT_ID: AtomicU32 = AtomicU32::new(1);

/// Default Windows system font candidates checked in priority order by [`load_system_font`].
pub const SYSTEM_FONT_CANDIDATES: &[&str] = &[
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\tahoma.ttf",
];

/// Basic font vertical and scaling metrics extracted from the `head` / `hhea` tables.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FontMetrics {
    pub units_per_em: u16,
    pub ascender: i16,
    pub descender: i16,
    pub line_gap: i16,
}

impl FontMetrics {
    /// Scale factor converting font design units to pixels at `font_size_px`.
    #[inline]
    pub fn scale_for_px(&self, font_size_px: f32) -> f32 {
        font_size_px / (self.units_per_em.max(1) as f32)
    }

    /// Scaled ascender in pixels (positive upward).
    #[inline]
    pub fn ascent_px(&self, font_size_px: f32) -> f32 {
        self.ascender as f32 * self.scale_for_px(font_size_px)
    }

    /// Scaled descender in pixels (typically negative).
    #[inline]
    pub fn descent_px(&self, font_size_px: f32) -> f32 {
        self.descender as f32 * self.scale_for_px(font_size_px)
    }

    /// Scaled total line height in pixels.
    #[inline]
    pub fn line_height_px(&self, font_size_px: f32) -> f32 {
        let raw = (self.ascender as f32) - (self.descender as f32) + (self.line_gap as f32);
        raw.max(self.units_per_em as f32) * self.scale_for_px(font_size_px)
    }
}

/// Loaded TrueType/OpenType font face backed by owned or borrowed bytes.
#[derive(Debug, Clone)]
pub struct FontFace<'a> {
    id: u32,
    face_index: u32,
    bytes: Cow<'a, [u8]>,
    metrics: FontMetrics,
    source_path: Option<PathBuf>,
}

impl<'a> FontFace<'a> {
    /// Parse a font face from borrowed font file bytes (`face_index = 0`).
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, TextError> {
        Self::from_bytes_with_index(bytes, 0)
    }

    /// Parse a font face from borrowed bytes at the specified TTC `face_index`.
    pub fn from_bytes_with_index(bytes: &'a [u8], face_index: u32) -> Result<Self, TextError> {
        let metrics = validate_and_extract_metrics(bytes, face_index)?;
        Ok(Self {
            id: NEXT_FONT_ID.fetch_add(1, Ordering::Relaxed),
            face_index,
            bytes: Cow::Borrowed(bytes),
            metrics,
            source_path: None,
        })
    }

    /// Parse a font face from owned bytes (`face_index = 0`).
    pub fn from_vec(bytes: Vec<u8>) -> Result<FontFace<'static>, TextError> {
        Self::from_vec_with_index(bytes, 0)
    }

    /// Parse a font face from owned bytes at the specified TTC `face_index`.
    pub fn from_vec_with_index(bytes: Vec<u8>, face_index: u32) -> Result<FontFace<'static>, TextError> {
        let metrics = validate_and_extract_metrics(&bytes, face_index)?;
        Ok(FontFace {
            id: NEXT_FONT_ID.fetch_add(1, Ordering::Relaxed),
            face_index,
            bytes: Cow::Owned(bytes),
            metrics,
            source_path: None,
        })
    }

    /// Load a font face from a file path on disk.
    pub fn from_file(path: impl AsRef<Path>) -> Result<FontFace<'static>, TextError> {
        let path_ref = path.as_ref();
        let bytes = std::fs::read(path_ref).map_err(|source| TextError::Io {
            path: path_ref.to_path_buf(),
            source,
        })?;
        let mut face = Self::from_vec_with_index(bytes, 0)?;
        face.source_path = Some(path_ref.to_path_buf());
        Ok(face)
    }

    /// Unique runtime font identifier used for atlas glyph caching.
    #[inline]
    pub fn id(&self) -> u32 {
        self.id
    }

    /// Font collection index.
    #[inline]
    pub fn face_index(&self) -> u32 {
        self.face_index
    }

    /// Raw TrueType/OpenType bytes.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Extracted vertical/scaling metrics.
    #[inline]
    pub fn metrics(&self) -> FontMetrics {
        self.metrics
    }

    /// Source file path if loaded from disk.
    #[inline]
    pub fn source_path(&self) -> Option<&Path> {
        self.source_path.as_deref()
    }

    /// Borrow a `ttf_parser::Face` view over the font bytes.
    #[inline]
    pub fn ttf_face(&self) -> Result<ttf_parser::Face<'_>, TextError> {
        ttf_parser::Face::parse(&self.bytes, self.face_index).map_err(TextError::FontParse)
    }

    /// Borrow a `rustybuzz::Face` view over the font bytes.
    #[inline]
    pub fn rustybuzz_face(&self) -> Result<rustybuzz::Face<'_>, TextError> {
        rustybuzz::Face::from_slice(&self.bytes, self.face_index)
            .ok_or(TextError::InvalidRustybuzzFace)
    }

    /// Look up the nominal glyph index for a Unicode codepoint, if mapped.
    #[inline]
    pub fn glyph_index(&self, ch: char) -> Option<u16> {
        self.ttf_face()
            .ok()
            .and_then(|f| f.glyph_index(ch))
            .map(|gid| gid.0)
    }

    /// Convert to an owned `'static` font face.
    pub fn into_owned(self) -> FontFace<'static> {
        FontFace {
            id: self.id,
            face_index: self.face_index,
            bytes: Cow::Owned(self.bytes.into_owned()),
            metrics: self.metrics,
            source_path: self.source_path,
        }
    }
}

fn validate_and_extract_metrics(bytes: &[u8], face_index: u32) -> Result<FontMetrics, TextError> {
    let ttf = ttf_parser::Face::parse(bytes, face_index).map_err(TextError::FontParse)?;
    let _ = rustybuzz::Face::from_slice(bytes, face_index).ok_or(TextError::InvalidRustybuzzFace)?;
    Ok(FontMetrics {
        units_per_em: ttf.units_per_em(),
        ascender: ttf.ascender(),
        descender: ttf.descender(),
        line_gap: ttf.line_gap(),
    })
}

/// Load the default system font by checking `segoeui.ttf`, `arial.ttf`, and `tahoma.ttf`.
pub fn load_system_font() -> Result<FontFace<'static>, TextError> {
    load_system_font_from_candidates(SYSTEM_FONT_CANDIDATES)
}

/// Load the first valid font from a caller-provided ordered list of candidate paths.
pub fn load_system_font_from_candidates(candidates: &[&str]) -> Result<FontFace<'static>, TextError> {
    let mut tried = Vec::with_capacity(candidates.len());
    for &candidate in candidates {
        let path = Path::new(candidate);
        tried.push(path.to_path_buf());
        if path.is_file()
            && let Ok(face) = FontFace::from_file(path)
        {
            return Ok(face);
        }
    }
    Err(TextError::NoSystemFontFound { tried })
}

/// Metadata descriptor for a discovered or registered TrueType/OpenType font face.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FontDescriptor {
    pub family: String,
    pub bold: bool,
    pub italic: bool,
    pub path: PathBuf,
    pub face_index: u32,
}

/// System & custom TrueType/OpenType/TTC font registry with on-demand face caching.
#[derive(Debug, Default)]
pub struct FontRegistry {
    entries: Vec<FontDescriptor>,
    cache: HashMap<(String, bool, bool), FontFace<'static>>,
    fallback_order: Vec<String>,
    lazy_system: bool,
}

static SYSTEM_FONT_DESCRIPTORS: OnceLock<Vec<FontDescriptor>> = OnceLock::new();

fn cached_system_descriptors() -> &'static [FontDescriptor] {
    SYSTEM_FONT_DESCRIPTORS.get_or_init(|| {
        let mut found = Vec::new();
        let mut dirs = Vec::new();
        #[cfg(windows)]
        {
            dirs.push(PathBuf::from(r"C:\Windows\Fonts"));
            if let Ok(local) = std::env::var("LOCALAPPDATA") {
                dirs.push(PathBuf::from(local).join("Microsoft").join("Windows").join("Fonts"));
            }
        }
        #[cfg(not(windows))]
        {
            dirs.push(PathBuf::from("/usr/share/fonts"));
            dirs.push(PathBuf::from("/System/Library/Fonts"));
        }
        for dir in dirs {
            scan_font_dir_recursive(&dir, 0, &mut found);
        }
        found
    })
}

impl FontRegistry {
    /// Creates an empty font registry with standard fallback families.
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            cache: HashMap::new(),
            fallback_order: vec![
                String::from("Segoe UI"),
                String::from("Arial"),
                String::from("Tahoma"),
                String::from("Consolas"),
            ],
            lazy_system: false,
        }
    }

    /// Creates a registry that discovers system fonts lazily on first `list_families()` or `load()`.
    pub fn new_lazy_system() -> Self {
        let mut reg = Self::new();
        reg.lazy_system = true;
        reg
    }

    /// Discovers installed system fonts (cached process-wide for fast Engine startup).
    pub fn discover_system() -> Self {
        let mut reg = Self::new();
        reg.entries = cached_system_descriptors().to_vec();
        reg
    }

    fn ensure_system_discovered(&mut self) {
        if self.lazy_system {
            self.lazy_system = false;
            self.entries.extend_from_slice(cached_system_descriptors());
        }
    }

    /// Registers all `.ttf`, `.otf`, and `.ttc` font files inside `dir`.
    pub fn register_dir(&mut self, dir: impl AsRef<Path>) -> usize {
        let before = self.entries.len();
        scan_font_dir_recursive(dir.as_ref(), 0, &mut self.entries);
        self.entries.len().saturating_sub(before)
    }

    /// Registers a single font file (including all faces inside a `.ttc` collection).
    pub fn register_file(&mut self, path: impl AsRef<Path>) -> Result<usize, TextError> {
        let p = path.as_ref();
        let before = self.entries.len();
        inspect_font_file(p, &mut self.entries)?;
        Ok(self.entries.len().saturating_sub(before))
    }

    /// Lists all discovered font family names in sorted, deduplicated order.
    pub fn list_families(&mut self) -> Vec<String> {
        self.ensure_system_discovered();
        let mut set = BTreeSet::new();
        for e in &self.entries {
            if !e.family.is_empty() {
                set.insert(e.family.clone());
            }
        }
        set.into_iter().collect()
    }

    /// Returns all raw descriptors registered in this registry.
    pub fn descriptors(&mut self) -> &[FontDescriptor] {
        self.ensure_system_discovered();
        &self.entries
    }

    /// Loads (and caches) a font face by file path or family name + style, falling back cleanly.
    pub fn load(
        &mut self,
        family_or_path: &str,
        bold: bool,
        italic: bool,
    ) -> Result<FontFace<'static>, TextError> {
        self.ensure_system_discovered();
        let trimmed = family_or_path.trim();
        let key = (trimmed.to_ascii_lowercase(), bold, italic);
        if let Some(cached) = self.cache.get(&key) {
            return Ok(cached.clone());
        }

        // 1. Direct file path check
        let direct_path = Path::new(trimmed);
        if direct_path.is_file() {
            let face = FontFace::from_file(direct_path)?;
            self.cache.insert(key, face.clone());
            return Ok(face);
        }

        // 2. Exact family + style match in registry
        if let Some(desc) = self.find_descriptor(trimmed, bold, italic) {
            if let Ok(face) = load_face_from_descriptor(&desc) {
                self.cache.insert(key, face.clone());
                return Ok(face);
            }
        }

        // 3. Fallback chain
        for fb in self.fallback_order.clone() {
            if fb.eq_ignore_ascii_case(trimmed) {
                continue;
            }
            if let Some(desc) = self.find_descriptor(&fb, bold, italic) {
                if let Ok(face) = load_face_from_descriptor(&desc) {
                    self.cache.insert(key, face.clone());
                    return Ok(face);
                }
            }
        }

        // 4. Last resort: system font candidates
        let face = load_system_font()?;
        self.cache.insert(key, face.clone());
        Ok(face)
    }

    fn find_descriptor(&self, family: &str, bold: bool, italic: bool) -> Option<FontDescriptor> {
        // Exact style match
        if let Some(d) = self.entries.iter().find(|d| {
            d.family.eq_ignore_ascii_case(family) && d.bold == bold && d.italic == italic
        }) {
            return Some(d.clone());
        }
        // Regular weight match if styled variant unavailable
        if let Some(d) = self
            .entries
            .iter()
            .find(|d| d.family.eq_ignore_ascii_case(family) && !d.bold && !d.italic)
        {
            return Some(d.clone());
        }
        // Any style of the requested family
        self.entries
            .iter()
            .find(|d| d.family.eq_ignore_ascii_case(family))
            .cloned()
    }
}

fn load_face_from_descriptor(desc: &FontDescriptor) -> Result<FontFace<'static>, TextError> {
    let bytes = std::fs::read(&desc.path).map_err(|source| TextError::Io {
        path: desc.path.clone(),
        source,
    })?;
    let mut face = FontFace::from_vec_with_index(bytes, desc.face_index)?;
    face.source_path = Some(desc.path.clone());
    Ok(face)
}

fn scan_font_dir_recursive(dir: &Path, depth: u32, out: &mut Vec<FontDescriptor>) {
    if depth > 2 || !dir.is_dir() {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let path = entry.path();
        if path.is_dir() {
            scan_font_dir_recursive(&path, depth + 1, out);
        } else if path.is_file() {
            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.to_ascii_lowercase());
            if matches!(ext.as_deref(), Some("ttf" | "otf" | "ttc")) {
                let _ = inspect_font_file(&path, out);
            }
        }
    }
}

fn inspect_font_file(path: &Path, out: &mut Vec<FontDescriptor>) -> Result<(), TextError> {
    let bytes = std::fs::read(path).map_err(|source| TextError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let face_count = ttf_parser::fonts_in_collection(&bytes).unwrap_or(1).min(16);
    for idx in 0..face_count {
        let Ok(face) = ttf_parser::Face::parse(&bytes, idx) else {
            continue;
        };
        let mut preferred_family: Option<String> = None;
        let mut legacy_family: Option<String> = None;
        for name in face.names() {
            if name.name_id == ttf_parser::name_id::TYPOGRAPHIC_FAMILY && preferred_family.is_none()
            {
                preferred_family = name.to_string();
            } else if name.name_id == ttf_parser::name_id::FAMILY && legacy_family.is_none() {
                legacy_family = name.to_string();
            }
        }
        let family = preferred_family
            .or(legacy_family)
            .unwrap_or_else(|| {
                path.file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("Unknown")
                    .to_string()
            });
        out.push(FontDescriptor {
            family,
            bold: face.is_bold(),
            italic: face.is_italic(),
            path: path.to_path_buf(),
            face_index: idx,
        });
    }
    Ok(())
}
