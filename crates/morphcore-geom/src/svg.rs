//! Full SVG path `d` attribute parser producing cubic Bézier curves and subpaths.
//!
//! Supports all SVG path commands (`M/m, L/l, H/h, V/v, C/c, S/s, Q/q, T/t, A/a, Z/z`),
//! implicit repeated commands, scientific notation, sign/decimal number concatenation,
//! compact arc flags (`0`/`1` without whitespace), and W3C-compliant elliptical arc
//! to cubic Bézier conversion.

use core::fmt;
use bytemuck::{Pod, Zeroable};
use crate::bvh::Aabb2;

/// 5-point Gauss-Legendre quadrature abscissae mapped to `[0, 1]`.
const GL5_T: [f32; 5] = [
    0.046910077,
    0.23076534,
    0.5,
    0.76923466,
    0.9530899,
];

/// 5-point Gauss-Legendre quadrature weights mapped to `[0, 1]`.
const GL5_W: [f32; 5] = [
    0.11846344,
    0.23931434,
    0.28444443,
    0.23931434,
    0.11846344,
];

/// Cubic Bézier curve segment with endpoints `p0`, `p3` and control points `p1`, `p2`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct CubicBezier {
    pub p0: [f32; 2],
    pub p1: [f32; 2],
    pub p2: [f32; 2],
    pub p3: [f32; 2],
}

impl CubicBezier {
    /// Creates a new cubic Bézier segment.
    #[inline]
    pub const fn new(p0: [f32; 2], p1: [f32; 2], p2: [f32; 2], p3: [f32; 2]) -> Self {
        Self { p0, p1, p2, p3 }
    }

    /// Creates an exact degree-elevated cubic Bézier representing the line `p0 -> p1`.
    #[inline]
    pub fn from_line(p0: [f32; 2], p1: [f32; 2]) -> Self {
        let c1 = [
            p0[0] + (p1[0] - p0[0]) / 3.0,
            p0[1] + (p1[1] - p0[1]) / 3.0,
        ];
        let c2 = [
            p0[0] + 2.0 * (p1[0] - p0[0]) / 3.0,
            p0[1] + 2.0 * (p1[1] - p0[1]) / 3.0,
        ];
        Self { p0, p1: c1, p2: c2, p3: p1 }
    }

    /// Creates an exact degree-elevated cubic Bézier from quadratic `(p0, q1, p2)`.
    #[inline]
    pub fn from_quadratic(p0: [f32; 2], q1: [f32; 2], p2: [f32; 2]) -> Self {
        let c1 = [
            p0[0] + (2.0 / 3.0) * (q1[0] - p0[0]),
            p0[1] + (2.0 / 3.0) * (q1[1] - p0[1]),
        ];
        let c2 = [
            p2[0] + (2.0 / 3.0) * (q1[0] - p2[0]),
            p2[1] + (2.0 / 3.0) * (q1[1] - p2[1]),
        ];
        Self { p0, p1: c1, p2: c2, p3: p2 }
    }

    /// Evaluates the curve at parameter `t in [0, 1]`.
    #[inline]
    pub fn eval(&self, t: f32) -> [f32; 2] {
        let u = 1.0 - t;
        let uu = u * u;
        let tt = t * t;
        let b0 = uu * u;
        let b1 = 3.0 * uu * t;
        let b2 = 3.0 * u * tt;
        let b3 = tt * t;
        [
            b0 * self.p0[0] + b1 * self.p1[0] + b2 * self.p2[0] + b3 * self.p3[0],
            b0 * self.p0[1] + b1 * self.p1[1] + b2 * self.p2[1] + b3 * self.p3[1],
        ]
    }

    /// Evaluates the first derivative `B'(t)` at `t in [0, 1]`.
    #[inline]
    pub fn derivative(&self, t: f32) -> [f32; 2] {
        let u = 1.0 - t;
        let a = 3.0 * u * u;
        let b = 6.0 * u * t;
        let c = 3.0 * t * t;
        [
            a * (self.p1[0] - self.p0[0])
                + b * (self.p2[0] - self.p1[0])
                + c * (self.p3[0] - self.p2[0]),
            a * (self.p1[1] - self.p0[1])
                + b * (self.p2[1] - self.p1[1])
                + c * (self.p3[1] - self.p2[1]),
        ]
    }

    /// Evaluates speed `||B'(t)||` at `t`.
    #[inline]
    pub fn speed(&self, t: f32) -> f32 {
        let d = self.derivative(t);
        (d[0] * d[0] + d[1] * d[1]).sqrt()
    }

    /// Splits the cubic Bézier at `t` using de Casteljau's algorithm.
    #[inline]
    pub fn split(&self, t: f32) -> (Self, Self) {
        let lerp = |a: [f32; 2], b: [f32; 2]| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
        let q0 = lerp(self.p0, self.p1);
        let q1 = lerp(self.p1, self.p2);
        let q2 = lerp(self.p2, self.p3);
        let r0 = lerp(q0, q1);
        let r1 = lerp(q1, q2);
        let s = lerp(r0, r1);
        (
            Self::new(self.p0, q0, r0, s),
            Self::new(s, r1, q2, self.p3),
        )
    }

    /// Computes arc length over `[t0, t1]` using 5-point Gauss-Legendre quadrature.
    #[inline]
    pub fn arc_length_interval(&self, t0: f32, t1: f32) -> f32 {
        let dt = t1 - t0;
        if dt.abs() <= 1e-12 {
            return 0.0;
        }
        let mut sum = 0.0f32;
        for i in 0..5 {
            let t = t0 + dt * GL5_T[i];
            sum += GL5_W[i] * self.speed(t);
        }
        sum * dt
    }

    /// Computes total arc length via subdivided 5-point Gauss-Legendre quadrature.
    pub fn arc_length(&self, subdivisions: usize) -> f32 {
        let n = subdivisions.max(1);
        let inv_n = 1.0 / n as f32;
        let mut total = 0.0f32;
        for i in 0..n {
            let t0 = i as f32 * inv_n;
            let t1 = (i + 1) as f32 * inv_n;
            total += self.arc_length_interval(t0, t1);
        }
        total
    }

    /// Tight bounding box of the curve segment (including analytical extrema).
    pub fn bounds(&self) -> Aabb2 {
        let mut aabb = Aabb2::EMPTY;
        aabb.expand_point(self.p0);
        aabb.expand_point(self.p3);

        for axis in 0..2 {
            let a = -self.p0[axis] + 3.0 * self.p1[axis] - 3.0 * self.p2[axis] + self.p3[axis];
            let b = 2.0 * (self.p0[axis] - 2.0 * self.p1[axis] + self.p2[axis]);
            let c = self.p1[axis] - self.p0[axis];

            if a.abs() < 1e-7 {
                if b.abs() > 1e-7 {
                    let t = -c / b;
                    if t > 0.0 && t < 1.0 {
                        aabb.expand_point(self.eval(t));
                    }
                }
            } else {
                let disc = b * b - 4.0 * a * c;
                if disc >= 0.0 {
                    let sq = disc.sqrt();
                    let t1 = (-b + sq) / (2.0 * a);
                    let t2 = (-b - sq) / (2.0 * a);
                    if t1 > 0.0 && t1 < 1.0 {
                        aabb.expand_point(self.eval(t1));
                    }
                    if t2 > 0.0 && t2 < 1.0 {
                        aabb.expand_point(self.eval(t2));
                    }
                }
            }
        }
        aabb
    }
}

/// A single SVG subpath starting at `start` and consisting of cubic Bézier segments.
#[derive(Debug, Clone, PartialEq)]
pub struct Subpath {
    pub start: [f32; 2],
    pub segments: Vec<CubicBezier>,
    pub closed: bool,
}

impl Subpath {
    /// Returns `true` if this subpath contains no curve segments.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }

    /// Tight bounding box of all segments in this subpath (or `start` if empty).
    pub fn bounds(&self) -> Aabb2 {
        if self.segments.is_empty() {
            return Aabb2::new(self.start, self.start);
        }
        let mut aabb = Aabb2::EMPTY;
        for seg in &self.segments {
            aabb = aabb.union(seg.bounds());
        }
        aabb
    }
}

/// Parsed SVG `d` path consisting of one or more subpaths of cubic Bézier curves.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SvgPath {
    pub subpaths: Vec<Subpath>,
}

impl SvgPath {
    /// Parses an SVG path `d` attribute string.
    pub fn parse(d: &str) -> Result<Self, SvgParseError> {
        parse_svg_path(d)
    }

    /// Iterates over all cubic Bézier segments across all subpaths.
    pub fn all_cubics(&self) -> impl Iterator<Item = &CubicBezier> {
        self.subpaths.iter().flat_map(|s| s.segments.iter())
    }

    /// Total number of cubic Bézier segments across all subpaths.
    pub fn total_cubics(&self) -> usize {
        self.subpaths.iter().map(|s| s.segments.len()).sum()
    }

    /// Returns `true` if the path has no curve segments.
    pub fn is_empty(&self) -> bool {
        self.subpaths.iter().all(|s| s.segments.is_empty())
    }

    /// Combined tight bounding box across all subpaths, or `None` if empty.
    pub fn bounds(&self) -> Option<Aabb2> {
        if self.subpaths.is_empty() {
            return None;
        }
        let mut aabb = Aabb2::EMPTY;
        for sp in &self.subpaths {
            aabb = aabb.union(sp.bounds());
        }
        if aabb.is_empty() { None } else { Some(aabb) }
    }
}

/// Errors produced by [`parse_svg_path`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SvgParseError {
    UnexpectedChar { pos: usize, ch: char },
    UnexpectedEof { pos: usize },
    MissingMoveCommand { pos: usize },
    InvalidNumber { pos: usize },
    InvalidArcFlag { pos: usize, ch: char },
}

impl fmt::Display for SvgParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedChar { pos, ch } => {
                write!(f, "unexpected character '{ch}' at byte {pos}")
            }
            Self::UnexpectedEof { pos } => write!(f, "unexpected end of path at byte {pos}"),
            Self::MissingMoveCommand { pos } => {
                write!(f, "path must begin with 'M' or 'm' command at byte {pos}")
            }
            Self::InvalidNumber { pos } => write!(f, "invalid floating-point number at byte {pos}"),
            Self::InvalidArcFlag { pos, ch } => {
                write!(f, "invalid SVG arc flag '{ch}' (expected '0' or '1') at byte {pos}")
            }
        }
    }
}

impl std::error::Error for SvgParseError {}

struct PathLexer<'a> {
    bytes: &'a [u8],
    src: &'a str,
    pos: usize,
}

impl<'a> PathLexer<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            src,
            pos: 0,
        }
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_whitespace() {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn skip_ws_comma(&mut self) {
        let mut seen_comma = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_whitespace() {
                self.pos += 1;
            } else if b == b',' && !seen_comma {
                seen_comma = true;
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn peek_byte(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn is_number_start(&mut self) -> bool {
        self.skip_ws_comma();
        matches!(self.peek_byte(), Some(b'0'..=b'9' | b'+' | b'-' | b'.'))
    }

    fn next_command(&mut self) -> Option<u8> {
        self.skip_ws();
        let b = self.peek_byte()?;
        if b.is_ascii_alphabetic() {
            self.pos += 1;
            Some(b)
        } else {
            None
        }
    }

    fn next_number(&mut self) -> Result<f32, SvgParseError> {
        self.skip_ws_comma();
        let start = self.pos;
        if start >= self.bytes.len() {
            return Err(SvgParseError::UnexpectedEof { pos: start });
        }

        if matches!(self.bytes[self.pos], b'+' | b'-') {
            self.pos += 1;
        }

        let mut has_digits = false;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            has_digits = true;
            self.pos += 1;
        }

        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'.' {
            self.pos += 1;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                has_digits = true;
                self.pos += 1;
            }
        }

        if !has_digits {
            return Err(SvgParseError::InvalidNumber { pos: start });
        }

        if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'e' | b'E') {
            let exp_start = self.pos;
            self.pos += 1;
            if self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b'+' | b'-') {
                self.pos += 1;
            }
            let mut exp_digits = false;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                exp_digits = true;
                self.pos += 1;
            }
            if !exp_digits {
                return Err(SvgParseError::InvalidNumber { pos: exp_start });
            }
        }

        let num_str = &self.src[start..self.pos];
        let val: f32 = num_str
            .parse()
            .map_err(|_| SvgParseError::InvalidNumber { pos: start })?;
        if !val.is_finite() {
            return Err(SvgParseError::InvalidNumber { pos: start });
        }
        Ok(val)
    }

    /// SVG arc flags are single `'0'` or `'1'` characters that may have no separator after them.
    fn next_flag(&mut self) -> Result<bool, SvgParseError> {
        self.skip_ws_comma();
        if self.pos >= self.bytes.len() {
            return Err(SvgParseError::UnexpectedEof { pos: self.pos });
        }
        let b = self.bytes[self.pos];
        self.pos += 1;
        match b {
            b'0' => Ok(false),
            b'1' => Ok(true),
            _ => Err(SvgParseError::InvalidArcFlag {
                pos: self.pos - 1,
                ch: b as char,
            }),
        }
    }
}

/// Parses an SVG path `d` attribute string into subpaths of cubic Bézier curves.
pub fn parse_svg_path(d: &str) -> Result<SvgPath, SvgParseError> {
    let mut lexer = PathLexer::new(d);
    let mut subpaths: Vec<Subpath> = Vec::new();
    let mut cur_subpath: Option<Subpath> = None;

    let mut cur = [0.0f32, 0.0f32];
    let mut subpath_start = [0.0f32, 0.0f32];
    let mut last_cubic_ctrl: Option<[f32; 2]> = None;
    let mut last_quad_ctrl: Option<[f32; 2]> = None;

    loop {
        lexer.skip_ws();
        if lexer.pos >= lexer.bytes.len() {
            break;
        }

        let cmd = match lexer.next_command() {
            Some(c) => c,
            None => {
                let ch = d[lexer.pos..].chars().next().unwrap_or('\0');
                return Err(SvgParseError::UnexpectedChar {
                    pos: lexer.pos,
                    ch,
                });
            }
        };

        if cur_subpath.is_none() && !matches!(cmd, b'M' | b'm') {
            return Err(SvgParseError::MissingMoveCommand {
                pos: lexer.pos.saturating_sub(1),
            });
        }

        match cmd {
            b'M' | b'm' => {
                let rel = cmd == b'm';
                let x = lexer.next_number()?;
                let y = lexer.next_number()?;
                let next_pt = if rel { [cur[0] + x, cur[1] + y] } else { [x, y] };

                if let Some(sp) = cur_subpath.take() {
                    subpaths.push(sp);
                }
                cur = next_pt;
                subpath_start = next_pt;
                cur_subpath = Some(Subpath {
                    start: next_pt,
                    segments: Vec::new(),
                    closed: false,
                });
                last_cubic_ctrl = None;
                last_quad_ctrl = None;

                // Subsequent coordinate pairs after M/m are implicit L/l.
                while lexer.is_number_start() {
                    let lx = lexer.next_number()?;
                    let ly = lexer.next_number()?;
                    let end = if rel { [cur[0] + lx, cur[1] + ly] } else { [lx, ly] };
                    cur_subpath
                        .as_mut()
                        .unwrap()
                        .segments
                        .push(CubicBezier::from_line(cur, end));
                    cur = end;
                }
            }
            b'L' | b'l' => {
                let rel = cmd == b'l';
                loop {
                    let x = lexer.next_number()?;
                    let y = lexer.next_number()?;
                    let end = if rel { [cur[0] + x, cur[1] + y] } else { [x, y] };
                    cur_subpath
                        .as_mut()
                        .unwrap()
                        .segments
                        .push(CubicBezier::from_line(cur, end));
                    cur = end;
                    if !lexer.is_number_start() {
                        break;
                    }
                }
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            b'H' | b'h' => {
                let rel = cmd == b'h';
                loop {
                    let x = lexer.next_number()?;
                    let end = [if rel { cur[0] + x } else { x }, cur[1]];
                    cur_subpath
                        .as_mut()
                        .unwrap()
                        .segments
                        .push(CubicBezier::from_line(cur, end));
                    cur = end;
                    if !lexer.is_number_start() {
                        break;
                    }
                }
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            b'V' | b'v' => {
                let rel = cmd == b'v';
                loop {
                    let y = lexer.next_number()?;
                    let end = [cur[0], if rel { cur[1] + y } else { y }];
                    cur_subpath
                        .as_mut()
                        .unwrap()
                        .segments
                        .push(CubicBezier::from_line(cur, end));
                    cur = end;
                    if !lexer.is_number_start() {
                        break;
                    }
                }
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            b'C' | b'c' => {
                let rel = cmd == b'c';
                loop {
                    let x1 = lexer.next_number()?;
                    let y1 = lexer.next_number()?;
                    let x2 = lexer.next_number()?;
                    let y2 = lexer.next_number()?;
                    let x = lexer.next_number()?;
                    let y = lexer.next_number()?;

                    let c1 = if rel { [cur[0] + x1, cur[1] + y1] } else { [x1, y1] };
                    let c2 = if rel { [cur[0] + x2, cur[1] + y2] } else { [x2, y2] };
                    let end = if rel { [cur[0] + x, cur[1] + y] } else { [x, y] };

                    cur_subpath
                        .as_mut()
                        .unwrap()
                        .segments
                        .push(CubicBezier::new(cur, c1, c2, end));
                    cur = end;
                    last_cubic_ctrl = Some(c2);
                    if !lexer.is_number_start() {
                        break;
                    }
                }
                last_quad_ctrl = None;
            }
            b'S' | b's' => {
                let rel = cmd == b's';
                loop {
                    let x2 = lexer.next_number()?;
                    let y2 = lexer.next_number()?;
                    let x = lexer.next_number()?;
                    let y = lexer.next_number()?;

                    let c1 = match last_cubic_ctrl {
                        Some(prev) => [2.0 * cur[0] - prev[0], 2.0 * cur[1] - prev[1]],
                        None => cur,
                    };
                    let c2 = if rel { [cur[0] + x2, cur[1] + y2] } else { [x2, y2] };
                    let end = if rel { [cur[0] + x, cur[1] + y] } else { [x, y] };

                    cur_subpath
                        .as_mut()
                        .unwrap()
                        .segments
                        .push(CubicBezier::new(cur, c1, c2, end));
                    cur = end;
                    last_cubic_ctrl = Some(c2);
                    if !lexer.is_number_start() {
                        break;
                    }
                }
                last_quad_ctrl = None;
            }
            b'Q' | b'q' => {
                let rel = cmd == b'q';
                loop {
                    let x1 = lexer.next_number()?;
                    let y1 = lexer.next_number()?;
                    let x = lexer.next_number()?;
                    let y = lexer.next_number()?;

                    let q1 = if rel { [cur[0] + x1, cur[1] + y1] } else { [x1, y1] };
                    let end = if rel { [cur[0] + x, cur[1] + y] } else { [x, y] };

                    cur_subpath
                        .as_mut()
                        .unwrap()
                        .segments
                        .push(CubicBezier::from_quadratic(cur, q1, end));
                    cur = end;
                    last_quad_ctrl = Some(q1);
                    if !lexer.is_number_start() {
                        break;
                    }
                }
                last_cubic_ctrl = None;
            }
            b'T' | b't' => {
                let rel = cmd == b't';
                loop {
                    let x = lexer.next_number()?;
                    let y = lexer.next_number()?;

                    let q1 = match last_quad_ctrl {
                        Some(prev) => [2.0 * cur[0] - prev[0], 2.0 * cur[1] - prev[1]],
                        None => cur,
                    };
                    let end = if rel { [cur[0] + x, cur[1] + y] } else { [x, y] };

                    cur_subpath
                        .as_mut()
                        .unwrap()
                        .segments
                        .push(CubicBezier::from_quadratic(cur, q1, end));
                    cur = end;
                    last_quad_ctrl = Some(q1);
                    if !lexer.is_number_start() {
                        break;
                    }
                }
                last_cubic_ctrl = None;
            }
            b'A' | b'a' => {
                let rel = cmd == b'a';
                loop {
                    let rx = lexer.next_number()?;
                    let ry = lexer.next_number()?;
                    let x_rot = lexer.next_number()?;
                    let large_arc = lexer.next_flag()?;
                    let sweep = lexer.next_flag()?;
                    let x = lexer.next_number()?;
                    let y = lexer.next_number()?;

                    let end = if rel { [cur[0] + x, cur[1] + y] } else { [x, y] };
                    let segs = &mut cur_subpath.as_mut().unwrap().segments;
                    arc_to_cubics(cur, rx, ry, x_rot, large_arc, sweep, end, segs);
                    cur = end;
                    if !lexer.is_number_start() {
                        break;
                    }
                }
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            b'Z' | b'z' => {
                let sp = cur_subpath.as_mut().unwrap();
                let dx = subpath_start[0] - cur[0];
                let dy = subpath_start[1] - cur[1];
                if dx * dx + dy * dy > 1e-10 {
                    sp.segments.push(CubicBezier::from_line(cur, subpath_start));
                }
                sp.closed = true;
                cur = subpath_start;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            }
            _ => {
                return Err(SvgParseError::UnexpectedChar {
                    pos: lexer.pos.saturating_sub(1),
                    ch: cmd as char,
                });
            }
        }
    }

    if let Some(sp) = cur_subpath {
        subpaths.push(sp);
    }

    Ok(SvgPath { subpaths })
}

/// Converts an SVG elliptical arc `(p0 -> p1)` into 1..=4 cubic Bézier segments
/// per W3C SVG 1.1 Appendix F.6.5 & F.6.6.
#[allow(clippy::too_many_arguments)]
fn arc_to_cubics(
    p0: [f32; 2],
    rx_in: f32,
    ry_in: f32,
    x_axis_rotation_deg: f32,
    large_arc: bool,
    sweep: bool,
    p1: [f32; 2],
    out: &mut Vec<CubicBezier>,
) {
    let dx = p0[0] - p1[0];
    let dy = p0[1] - p1[1];
    if dx * dx + dy * dy <= 1e-12 {
        return;
    }

    let mut rx = rx_in.abs() as f64;
    let mut ry = ry_in.abs() as f64;
    if rx <= 1e-9 || ry <= 1e-9 {
        out.push(CubicBezier::from_line(p0, p1));
        return;
    }

    let phi = (x_axis_rotation_deg as f64).to_radians();
    let cos_phi = phi.cos();
    let sin_phi = phi.sin();

    let dx2 = 0.5 * (p0[0] as f64 - p1[0] as f64);
    let dy2 = 0.5 * (p0[1] as f64 - p1[1] as f64);
    let x1p = cos_phi * dx2 + sin_phi * dy2;
    let y1p = -sin_phi * dx2 + cos_phi * dy2;

    // Ensure radii are large enough.
    let rx2 = rx * rx;
    let ry2 = ry * ry;
    let x1p2 = x1p * x1p;
    let y1p2 = y1p * y1p;
    let lambda = x1p2 / rx2 + y1p2 / ry2;
    if lambda > 1.0 {
        let s = lambda.sqrt();
        rx *= s;
        ry *= s;
    }

    let rx2 = rx * rx;
    let ry2 = ry * ry;
    let num = (rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2).max(0.0);
    let den = rx2 * y1p2 + ry2 * x1p2;
    let coef_mag = if den > 1e-18 { (num / den).sqrt() } else { 0.0 };
    let coef = if large_arc == sweep { -coef_mag } else { coef_mag };

    let cxp = coef * (rx * y1p / ry);
    let cyp = coef * (-ry * x1p / rx);

    let mx = 0.5 * (p0[0] as f64 + p1[0] as f64);
    let my = 0.5 * (p0[1] as f64 + p1[1] as f64);
    let cx = cos_phi * cxp - sin_phi * cyp + mx;
    let cy = sin_phi * cxp + cos_phi * cyp + my;

    let vector_angle = |ux: f64, uy: f64, vx: f64, vy: f64| -> f64 {
        let dot = ux * vx + uy * vy;
        let len = ((ux * ux + uy * uy) * (vx * vx + vy * vy)).sqrt();
        if len <= 1e-18 {
            return 0.0;
        }
        let ratio = (dot / len).clamp(-1.0, 1.0);
        let ang = ratio.acos();
        if ux * vy - uy * vx < 0.0 { -ang } else { ang }
    };

    let ux = (x1p - cxp) / rx;
    let uy = (y1p - cyp) / ry;
    let vx = (-x1p - cxp) / rx;
    let vy = (-y1p - cyp) / ry;

    let theta1 = vector_angle(1.0, 0.0, ux, uy);
    let mut dtheta = vector_angle(ux, uy, vx, vy);
    if !sweep && dtheta > 0.0 {
        dtheta -= core::f64::consts::TAU;
    } else if sweep && dtheta < 0.0 {
        dtheta += core::f64::consts::TAU;
    }

    let seg_count = ((dtheta.abs() / core::f64::consts::FRAC_PI_2).ceil() as usize).max(1);
    let delta = dtheta / seg_count as f64;
    let alpha = (4.0 / 3.0) * (0.25 * delta).tan();

    let transform = |x: f64, y: f64| -> [f32; 2] {
        let sx = x * rx;
        let sy = y * ry;
        [
            (cos_phi * sx - sin_phi * sy + cx) as f32,
            (sin_phi * sx + cos_phi * sy + cy) as f32,
        ]
    };

    let mut prev_pt = p0;
    for i in 0..seg_count {
        let t0 = theta1 + i as f64 * delta;
        let t1 = theta1 + (i + 1) as f64 * delta;
        let (s0, c0) = t0.sin_cos();
        let (s1, c1) = t1.sin_cos();

        let p1_ctrl = transform(c0 - alpha * s0, s0 + alpha * c0);
        let p2_ctrl = transform(c1 + alpha * s1, s1 - alpha * c1);
        let end_pt = if i + 1 == seg_count {
            p1
        } else {
            transform(c1, s1)
        };

        out.push(CubicBezier::new(prev_pt, p1_ctrl, p2_ctrl, end_pt));
        prev_pt = end_pt;
    }
}
