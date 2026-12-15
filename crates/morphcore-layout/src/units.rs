//! Relative unit types, zero-allocation string parser, and stack-based `calc()` bytecode VM.

use core::fmt;

/// Maximum number of bytecode instructions in a compiled [`CalcProgram`].
pub const CALC_MAX_OPS: usize = 32;

/// Fixed evaluation stack depth for [`CalcProgram::eval`].
pub const CALC_STACK_DEPTH: usize = 16;

/// Resolution context passed when evaluating a [`Length`] or [`CalcProgram`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnitContext {
    /// Inner content-box size of the parent along the axis being evaluated (logical dp).
    pub parent_size: f32,
    /// Viewport width in logical dp.
    pub viewport_width: f32,
    /// Viewport height in logical dp.
    pub viewport_height: f32,
    /// Element font size in logical dp (used by `em`).
    pub element_font_px: f32,
    /// Root font size in logical dp (used by `rem`).
    pub root_font_px: f32,
    /// Resolved size of `1fr` in logical dp (used when evaluating `fr` tracks/lengths).
    pub fr_unit_px: f32,
}

impl Default for UnitContext {
    #[inline]
    fn default() -> Self {
        Self {
            parent_size: 0.0,
            viewport_width: 0.0,
            viewport_height: 0.0,
            element_font_px: 16.0,
            root_font_px: 16.0,
            fr_unit_px: 0.0,
        }
    }
}

/// A scalar relative or density-independent length without compound expressions.
///
/// Used inline inside [`Length::Clamp`] so [`Length`] remains `Copy` and zero-allocation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SimpleLength {
    /// Percentage of parent's inner content box (`%`).
    Percent(f32),
    /// Percentage of viewport width (`vw`).
    Vw(f32),
    /// Percentage of viewport height (`vh`).
    Vh(f32),
    /// Percentage of smaller viewport dimension (`vmin`).
    Vmin(f32),
    /// Percentage of larger viewport dimension (`vmax`).
    Vmax(f32),
    /// Fractional share of remaining free space (`fr`).
    Fr(f32),
    /// Relative to element font size (`em`).
    Em(f32),
    /// Relative to root font size (`rem`).
    Rem(f32),
    /// Density-independent logical pixel (`dp`).
    Dp(f32),
}

impl SimpleLength {
    /// Evaluates this simple length to logical dp under `ctx`.
    #[inline]
    pub fn eval(self, ctx: &UnitContext) -> f32 {
        match self {
            Self::Percent(v) => v * 0.01 * ctx.parent_size,
            Self::Vw(v) => v * 0.01 * ctx.viewport_width,
            Self::Vh(v) => v * 0.01 * ctx.viewport_height,
            Self::Vmin(v) => v * 0.01 * ctx.viewport_width.min(ctx.viewport_height),
            Self::Vmax(v) => v * 0.01 * ctx.viewport_width.max(ctx.viewport_height),
            Self::Fr(v) => v * ctx.fr_unit_px,
            Self::Em(v) => v * ctx.element_font_px,
            Self::Rem(v) => v * ctx.root_font_px,
            Self::Dp(v) => v,
        }
    }
}

impl From<SimpleLength> for Length {
    #[inline]
    fn from(value: SimpleLength) -> Self {
        match value {
            SimpleLength::Percent(v) => Length::Percent(v),
            SimpleLength::Vw(v) => Length::Vw(v),
            SimpleLength::Vh(v) => Length::Vh(v),
            SimpleLength::Vmin(v) => Length::Vmin(v),
            SimpleLength::Vmax(v) => Length::Vmax(v),
            SimpleLength::Fr(v) => Length::Fr(v),
            SimpleLength::Em(v) => Length::Em(v),
            SimpleLength::Rem(v) => Length::Rem(v),
            SimpleLength::Dp(v) => Length::Dp(v),
        }
    }
}

/// Stack-VM opcode for [`CalcProgram`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CalcOp {
    /// Push a unitless scalar number.
    PushNumber(f32),
    /// Push a `dp` literal.
    PushDp(f32),
    /// Push a `%` literal.
    PushPercent(f32),
    /// Push a `vw` literal.
    PushVw(f32),
    /// Push a `vh` literal.
    PushVh(f32),
    /// Push a `vmin` literal.
    PushVmin(f32),
    /// Push a `vmax` literal.
    PushVmax(f32),
    /// Push an `em` literal.
    PushEm(f32),
    /// Push a `rem` literal.
    PushRem(f32),
    /// Pop `b`, pop `a`, push `a + b`.
    Add,
    /// Pop `b`, pop `a`, push `a - b`.
    Sub,
    /// Pop `b`, pop `a`, push `a * b`.
    Mul,
    /// Pop `b`, pop `a`, push `a / b` (or `0.0` if `b == 0.0`).
    Div,
    /// Negate top of stack.
    Neg,
    /// Pop `b`, pop `a`, push `a.min(b)`.
    Min,
    /// Pop `b`, pop `a`, push `a.max(b)`.
    Max,
    /// Pop `max_v`, `pref_v`, `min_v`; push `pref_v.min(max_v).max(min_v)`.
    Clamp,
}

/// Error returned by [`CalcProgram::try_eval`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalcEvalError {
    /// Program exceeded [`CALC_STACK_DEPTH`] during evaluation.
    StackOverflow,
    /// Program attempted to pop from an empty stack.
    StackUnderflow,
    /// Program produced zero values on the stack.
    EmptyProgram,
    /// Division by zero encountered.
    DivisionByZero,
}

impl fmt::Display for CalcEvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StackOverflow => f.write_str("calc VM stack overflow"),
            Self::StackUnderflow => f.write_str("calc VM stack underflow"),
            Self::EmptyProgram => f.write_str("calc VM program is empty"),
            Self::DivisionByZero => f.write_str("calc VM division by zero"),
        }
    }
}

impl std::error::Error for CalcEvalError {}

/// Zero-allocation stack-based bytecode VM for `calc()` and compound expressions.
///
/// Stores up to [`CALC_MAX_OPS`] (32) instructions inline and evaluates using a fixed
/// `[f32; 16]` stack with zero heap allocations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CalcProgram {
    ops: [CalcOp; CALC_MAX_OPS],
    len: u8,
}

impl Default for CalcProgram {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl CalcProgram {
    /// Creates an empty bytecode program.
    #[inline]
    pub const fn new() -> Self {
        Self {
            ops: [CalcOp::PushNumber(0.0); CALC_MAX_OPS],
            len: 0,
        }
    }

    /// Creates a program from a slice of opcodes (up to [`CALC_MAX_OPS`]).
    pub fn from_ops(slice: &[CalcOp]) -> Result<Self, ParseLengthError> {
        if slice.len() > CALC_MAX_OPS {
            return Err(ParseLengthError::ProgramTooLong);
        }
        let mut prog = Self::new();
        for &op in slice {
            prog.push_op(op)?;
        }
        Ok(prog)
    }

    /// Appends a single instruction to the fixed buffer.
    #[inline]
    pub fn push_op(&mut self, op: CalcOp) -> Result<(), ParseLengthError> {
        let idx = self.len as usize;
        if idx >= CALC_MAX_OPS {
            return Err(ParseLengthError::ProgramTooLong);
        }
        self.ops[idx] = op;
        self.len += 1;
        Ok(())
    }

    /// Returns the number of bytecode instructions in this program.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Returns `true` if the program contains no instructions.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the active instruction slice.
    #[inline]
    pub fn ops(&self) -> &[CalcOp] {
        &self.ops[..self.len as usize]
    }

    /// Evaluates the bytecode program against `ctx`, returning `0.0` on VM error or division by zero.
    #[inline]
    pub fn eval(&self, ctx: &UnitContext) -> f32 {
        self.try_eval_inner(ctx, false).unwrap_or(0.0)
    }

    /// Evaluates the bytecode program against `ctx`, reporting any stack or division error.
    #[inline]
    pub fn try_eval(&self, ctx: &UnitContext) -> Result<f32, CalcEvalError> {
        self.try_eval_inner(ctx, true)
    }

    fn try_eval_inner(&self, ctx: &UnitContext, strict_div_zero: bool) -> Result<f32, CalcEvalError> {
        if self.len == 0 {
            return Err(CalcEvalError::EmptyProgram);
        }
        let mut stack = [0.0f32; CALC_STACK_DEPTH];
        let mut sp: usize = 0;

        for &op in self.ops() {
            match op {
                CalcOp::PushNumber(v) | CalcOp::PushDp(v) => {
                    if sp >= CALC_STACK_DEPTH {
                        return Err(CalcEvalError::StackOverflow);
                    }
                    stack[sp] = v;
                    sp += 1;
                }
                CalcOp::PushPercent(v) => {
                    if sp >= CALC_STACK_DEPTH {
                        return Err(CalcEvalError::StackOverflow);
                    }
                    stack[sp] = v * 0.01 * ctx.parent_size;
                    sp += 1;
                }
                CalcOp::PushVw(v) => {
                    if sp >= CALC_STACK_DEPTH {
                        return Err(CalcEvalError::StackOverflow);
                    }
                    stack[sp] = v * 0.01 * ctx.viewport_width;
                    sp += 1;
                }
                CalcOp::PushVh(v) => {
                    if sp >= CALC_STACK_DEPTH {
                        return Err(CalcEvalError::StackOverflow);
                    }
                    stack[sp] = v * 0.01 * ctx.viewport_height;
                    sp += 1;
                }
                CalcOp::PushVmin(v) => {
                    if sp >= CALC_STACK_DEPTH {
                        return Err(CalcEvalError::StackOverflow);
                    }
                    stack[sp] = v * 0.01 * ctx.viewport_width.min(ctx.viewport_height);
                    sp += 1;
                }
                CalcOp::PushVmax(v) => {
                    if sp >= CALC_STACK_DEPTH {
                        return Err(CalcEvalError::StackOverflow);
                    }
                    stack[sp] = v * 0.01 * ctx.viewport_width.max(ctx.viewport_height);
                    sp += 1;
                }
                CalcOp::PushEm(v) => {
                    if sp >= CALC_STACK_DEPTH {
                        return Err(CalcEvalError::StackOverflow);
                    }
                    stack[sp] = v * ctx.element_font_px;
                    sp += 1;
                }
                CalcOp::PushRem(v) => {
                    if sp >= CALC_STACK_DEPTH {
                        return Err(CalcEvalError::StackOverflow);
                    }
                    stack[sp] = v * ctx.root_font_px;
                    sp += 1;
                }
                CalcOp::Add => {
                    if sp < 2 {
                        return Err(CalcEvalError::StackUnderflow);
                    }
                    stack[sp - 2] += stack[sp - 1];
                    sp -= 1;
                }
                CalcOp::Sub => {
                    if sp < 2 {
                        return Err(CalcEvalError::StackUnderflow);
                    }
                    stack[sp - 2] -= stack[sp - 1];
                    sp -= 1;
                }
                CalcOp::Mul => {
                    if sp < 2 {
                        return Err(CalcEvalError::StackUnderflow);
                    }
                    stack[sp - 2] *= stack[sp - 1];
                    sp -= 1;
                }
                CalcOp::Div => {
                    if sp < 2 {
                        return Err(CalcEvalError::StackUnderflow);
                    }
                    let rhs = stack[sp - 1];
                    if rhs == 0.0 {
                        if strict_div_zero {
                            return Err(CalcEvalError::DivisionByZero);
                        }
                        stack[sp - 2] = 0.0;
                    } else {
                        stack[sp - 2] /= rhs;
                    }
                    sp -= 1;
                }
                CalcOp::Neg => {
                    if sp < 1 {
                        return Err(CalcEvalError::StackUnderflow);
                    }
                    stack[sp - 1] = -stack[sp - 1];
                }
                CalcOp::Min => {
                    if sp < 2 {
                        return Err(CalcEvalError::StackUnderflow);
                    }
                    stack[sp - 2] = stack[sp - 2].min(stack[sp - 1]);
                    sp -= 1;
                }
                CalcOp::Max => {
                    if sp < 2 {
                        return Err(CalcEvalError::StackUnderflow);
                    }
                    stack[sp - 2] = stack[sp - 2].max(stack[sp - 1]);
                    sp -= 1;
                }
                CalcOp::Clamp => {
                    if sp < 3 {
                        return Err(CalcEvalError::StackUnderflow);
                    }
                    let min_v = stack[sp - 3];
                    let pref_v = stack[sp - 2];
                    let max_v = stack[sp - 1];
                    // CSS clamp(min, val, max) == max(min, min(val, max)), safe even if min > max.
                    stack[sp - 3] = pref_v.min(max_v).max(min_v);
                    sp -= 2;
                }
            }
        }

        if sp == 0 {
            Err(CalcEvalError::EmptyProgram)
        } else {
            Ok(stack[sp - 1])
        }
    }
}

/// Resolution-independent relative length unit.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Length {
    /// Automatic size determined by content or layout constraints.
    #[default]
    Auto,
    /// Percentage of parent's inner content box (`%`).
    Percent(f32),
    /// Percentage of viewport width (`vw`).
    Vw(f32),
    /// Percentage of viewport height (`vh`).
    Vh(f32),
    /// Percentage of smaller viewport dimension (`vmin`).
    Vmin(f32),
    /// Percentage of larger viewport dimension (`vmax`).
    Vmax(f32),
    /// Fractional share of remaining free space (`fr`).
    Fr(f32),
    /// Relative to element font size (`em`).
    Em(f32),
    /// Relative to root font size (`rem`).
    Rem(f32),
    /// Density-independent logical pixel (`dp`).
    Dp(f32),
    /// Compiled zero-allocation bytecode expression (`calc(...)`).
    Calc(CalcProgram),
    /// Clamped fluid length (`clamp(min, preferred, max)`).
    Clamp {
        min: SimpleLength,
        preferred: SimpleLength,
        max: SimpleLength,
    },
}

impl Length {
    /// Zero logical dp (`Length::Dp(0.0)`).
    pub const ZERO: Self = Self::Dp(0.0);

    /// Constructs a `Clamp` length from three [`Length`] bounds when representable.
    ///
    /// If any bound is a compound `Calc` or nested `Clamp`, falls back to compiling into
    /// [`Length::Calc`] when within [`CALC_MAX_OPS`].
    pub fn clamp(min: Length, preferred: Length, max: Length) -> Result<Self, ParseLengthError> {
        if let (Some(a), Some(b), Some(c)) = (
            min.to_simple(),
            preferred.to_simple(),
            max.to_simple(),
        ) {
            return Ok(Self::Clamp {
                min: a,
                preferred: b,
                max: c,
            });
        }
        let mut prog = CalcProgram::new();
        min.emit_ops(&mut prog)?;
        preferred.emit_ops(&mut prog)?;
        max.emit_ops(&mut prog)?;
        prog.push_op(CalcOp::Clamp)?;
        Ok(Self::Calc(prog))
    }

    /// Converts a scalar unit `Length` into [`SimpleLength`], returning `None` for `Auto`/`Calc`/`Clamp`.
    #[inline]
    pub const fn to_simple(self) -> Option<SimpleLength> {
        match self {
            Self::Percent(v) => Some(SimpleLength::Percent(v)),
            Self::Vw(v) => Some(SimpleLength::Vw(v)),
            Self::Vh(v) => Some(SimpleLength::Vh(v)),
            Self::Vmin(v) => Some(SimpleLength::Vmin(v)),
            Self::Vmax(v) => Some(SimpleLength::Vmax(v)),
            Self::Fr(v) => Some(SimpleLength::Fr(v)),
            Self::Em(v) => Some(SimpleLength::Em(v)),
            Self::Rem(v) => Some(SimpleLength::Rem(v)),
            Self::Dp(v) => Some(SimpleLength::Dp(v)),
            Self::Auto | Self::Calc(_) | Self::Clamp { .. } => None,
        }
    }

    fn emit_ops(self, prog: &mut CalcProgram) -> Result<(), ParseLengthError> {
        match self {
            Self::Dp(v) => prog.push_op(CalcOp::PushDp(v)),
            Self::Percent(v) => prog.push_op(CalcOp::PushPercent(v)),
            Self::Vw(v) => prog.push_op(CalcOp::PushVw(v)),
            Self::Vh(v) => prog.push_op(CalcOp::PushVh(v)),
            Self::Vmin(v) => prog.push_op(CalcOp::PushVmin(v)),
            Self::Vmax(v) => prog.push_op(CalcOp::PushVmax(v)),
            Self::Em(v) => prog.push_op(CalcOp::PushEm(v)),
            Self::Rem(v) => prog.push_op(CalcOp::PushRem(v)),
            Self::Calc(inner) => {
                for &op in inner.ops() {
                    prog.push_op(op)?;
                }
                Ok(())
            }
            Self::Clamp {
                min,
                preferred,
                max,
            } => {
                Length::from(min).emit_ops(prog)?;
                Length::from(preferred).emit_ops(prog)?;
                Length::from(max).emit_ops(prog)?;
                prog.push_op(CalcOp::Clamp)
            }
            Self::Fr(_) | Self::Auto => Err(ParseLengthError::UnsupportedUnitInCalc),
        }
    }

    /// Returns `true` if this length is [`Length::Auto`].
    #[inline]
    pub const fn is_auto(self) -> bool {
        matches!(self, Self::Auto)
    }

    /// Returns `Some(weight)` if this length is [`Length::Fr`].
    #[inline]
    pub const fn fr_value(self) -> Option<f32> {
        match self {
            Self::Fr(v) => Some(v),
            _ => None,
        }
    }

    /// Returns `true` if resolving this length depends on the parent's axis size (`%`).
    #[inline]
    pub fn depends_on_parent(self) -> bool {
        match self {
            Self::Percent(_) => true,
            Self::Clamp {
                min,
                preferred,
                max,
            } => {
                matches!(min, SimpleLength::Percent(_))
                    || matches!(preferred, SimpleLength::Percent(_))
                    || matches!(max, SimpleLength::Percent(_))
            }
            Self::Calc(prog) => prog
                .ops()
                .iter()
                .any(|op| matches!(op, CalcOp::PushPercent(_))),
            _ => false,
        }
    }

    /// Resolves a definite length to logical dp, returning `None` for `Auto` or `Fr`.
    #[inline]
    pub fn resolve(self, ctx: &UnitContext) -> Option<f32> {
        match self {
            Self::Auto | Self::Fr(_) => None,
            Self::Percent(v) => Some(v * 0.01 * ctx.parent_size),
            Self::Vw(v) => Some(v * 0.01 * ctx.viewport_width),
            Self::Vh(v) => Some(v * 0.01 * ctx.viewport_height),
            Self::Vmin(v) => Some(v * 0.01 * ctx.viewport_width.min(ctx.viewport_height)),
            Self::Vmax(v) => Some(v * 0.01 * ctx.viewport_width.max(ctx.viewport_height)),
            Self::Em(v) => Some(v * ctx.element_font_px),
            Self::Rem(v) => Some(v * ctx.root_font_px),
            Self::Dp(v) => Some(v),
            Self::Calc(prog) => Some(prog.eval(ctx)),
            Self::Clamp {
                min,
                preferred,
                max,
            } => {
                let min_v = min.eval(ctx);
                let pref_v = preferred.eval(ctx);
                let max_v = max.eval(ctx);
                Some(pref_v.min(max_v).max(min_v))
            }
        }
    }

    /// Resolves any length including `Fr` (using `ctx.fr_unit_px`), or returns `default` if `Auto`.
    #[inline]
    pub fn resolve_or(self, ctx: &UnitContext, default: f32) -> f32 {
        match self {
            Self::Auto => default,
            Self::Fr(v) => v * ctx.fr_unit_px,
            _ => self.resolve(ctx).unwrap_or(default),
        }
    }
}

/// Errors produced while parsing a length string with [`parse_length`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParseLengthError {
    EmptyInput,
    InvalidNumber,
    UnknownUnit,
    MissingUnit,
    UnexpectedToken,
    UnclosedParen,
    InvalidArgumentCount,
    UnsupportedUnitInCalc,
    ProgramTooLong,
}

impl fmt::Display for ParseLengthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput => f.write_str("empty length string"),
            Self::InvalidNumber => f.write_str("invalid numeric literal"),
            Self::UnknownUnit => f.write_str("unknown length unit"),
            Self::MissingUnit => f.write_str("missing unit on non-zero length"),
            Self::UnexpectedToken => f.write_str("unexpected token in expression"),
            Self::UnclosedParen => f.write_str("unclosed parenthesis in expression"),
            Self::InvalidArgumentCount => f.write_str("invalid argument count in function"),
            Self::UnsupportedUnitInCalc => f.write_str("unsupported unit inside calc()/clamp()"),
            Self::ProgramTooLong => f.write_str("calc program exceeds 32 instructions"),
        }
    }
}

impl std::error::Error for ParseLengthError {}

/// Parses a relative length string with zero heap allocations.
///
/// Supported syntax:
/// - `"auto"`
/// - `"0"` (bare zero -> `Length::Dp(0.0)`)
/// - `"12vmin"`, `"50vw"`, `"25vh"`, `"80vmax"`, `"50%"`, `"1.5rem"`, `"2em"`, `"1.5fr"`, `"16dp"`
/// - `"calc(50% - 2vmin)"`, nested arithmetic (`+`, `-`, `*`, `/`, unary `-`, parentheses, `min()`, `max()`, `clamp()`)
/// - `"clamp(12dp, 2vw, 24dp)"` (and compound expressions inside `clamp()`)
/// - `"min(...)"` / `"max(...)"`
pub fn parse_length(input: &str) -> Result<Length, ParseLengthError> {
    let s = input.trim();
    if s.is_empty() {
        return Err(ParseLengthError::EmptyInput);
    }
    if s.eq_ignore_ascii_case("auto") {
        return Ok(Length::Auto);
    }

    let mut parser = ExprParser::new(s);
    if parser.starts_with_fn("calc") {
        parser.expect_fn("calc")?;
        let mut prog = CalcProgram::new();
        parser.parse_expr(&mut prog)?;
        parser.expect_char(b')')?;
        parser.expect_eof()?;
        return Ok(Length::Calc(prog));
    }
    if parser.starts_with_fn("clamp") {
        return parser.parse_top_clamp();
    }
    if parser.starts_with_fn("min") || parser.starts_with_fn("max") {
        let mut prog = CalcProgram::new();
        parser.parse_expr(&mut prog)?;
        parser.expect_eof()?;
        return Ok(Length::Calc(prog));
    }

    // Try simple unit literal first (supports `fr` as well as all other units).
    let simple = parser.parse_simple_length()?;
    parser.expect_eof()?;
    Ok(Length::from(simple))
}

struct ExprParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ExprParser<'a> {
    #[inline]
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    #[inline]
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn expect_eof(&mut self) -> Result<(), ParseLengthError> {
        self.skip_ws();
        if self.pos == self.bytes.len() {
            Ok(())
        } else {
            Err(ParseLengthError::UnexpectedToken)
        }
    }

    #[inline]
    fn expect_char(&mut self, expected: u8) -> Result<(), ParseLengthError> {
        self.skip_ws();
        match self.bytes.get(self.pos).copied() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(_) => Err(ParseLengthError::UnexpectedToken),
            None => Err(ParseLengthError::UnclosedParen),
        }
    }

    fn starts_with_fn(&mut self, name: &str) -> bool {
        self.skip_ws();
        let rem = &self.bytes[self.pos..];
        let name_bytes = name.as_bytes();
        if rem.len() <= name_bytes.len() {
            return false;
        }
        if !rem[..name_bytes.len()].eq_ignore_ascii_case(name_bytes) {
            return false;
        }
        let mut p = name_bytes.len();
        while p < rem.len() && rem[p].is_ascii_whitespace() {
            p += 1;
        }
        p < rem.len() && rem[p] == b'('
    }

    fn expect_fn(&mut self, name: &str) -> Result<(), ParseLengthError> {
        self.skip_ws();
        self.pos += name.len();
        self.expect_char(b'(')
    }

    fn parse_top_clamp(&mut self) -> Result<Length, ParseLengthError> {
        self.expect_fn("clamp")?;
        let saved = self.pos;

        // Fast path: if all 3 arguments are single SimpleLengths, emit Length::Clamp directly.
        if let Ok((min, preferred, max)) = self.try_parse_simple_clamp_args() {
            self.expect_eof()?;
            return Ok(Length::Clamp {
                min,
                preferred,
                max,
            });
        }

        // General path: compile compound expressions into CalcProgram + CalcOp::Clamp.
        self.pos = saved;
        let mut prog = CalcProgram::new();
        self.parse_expr(&mut prog)?;
        self.expect_char(b',')?;
        self.parse_expr(&mut prog)?;
        self.expect_char(b',')?;
        self.parse_expr(&mut prog)?;
        self.expect_char(b')')?;
        self.expect_eof()?;
        prog.push_op(CalcOp::Clamp)?;
        Ok(Length::Calc(prog))
    }

    fn try_parse_simple_clamp_args(
        &mut self,
    ) -> Result<(SimpleLength, SimpleLength, SimpleLength), ParseLengthError> {
        let min = self.parse_simple_length()?;
        self.expect_char(b',')?;
        let preferred = self.parse_simple_length()?;
        self.expect_char(b',')?;
        let max = self.parse_simple_length()?;
        self.expect_char(b')')?;
        Ok((min, preferred, max))
    }

    fn parse_simple_length(&mut self) -> Result<SimpleLength, ParseLengthError> {
        self.skip_ws();
        let val = self.parse_number()?;
        let unit = self.parse_unit_ident();
        if unit.is_empty() {
            if val == 0.0 {
                return Ok(SimpleLength::Dp(0.0));
            }
            return Err(ParseLengthError::MissingUnit);
        }
        unit_to_simple(val, unit)
    }

    fn parse_expr(&mut self, prog: &mut CalcProgram) -> Result<(), ParseLengthError> {
        self.parse_term(prog)?;
        while let Some(op) = self.peek() {
            match op {
                b'+' => {
                    self.pos += 1;
                    self.parse_term(prog)?;
                    prog.push_op(CalcOp::Add)?;
                }
                b'-' => {
                    self.pos += 1;
                    self.parse_term(prog)?;
                    prog.push_op(CalcOp::Sub)?;
                }
                _ => break,
            }
        }
        Ok(())
    }

    fn parse_term(&mut self, prog: &mut CalcProgram) -> Result<(), ParseLengthError> {
        self.parse_unary(prog)?;
        while let Some(op) = self.peek() {
            match op {
                b'*' => {
                    self.pos += 1;
                    self.parse_unary(prog)?;
                    prog.push_op(CalcOp::Mul)?;
                }
                b'/' => {
                    self.pos += 1;
                    self.parse_unary(prog)?;
                    prog.push_op(CalcOp::Div)?;
                }
                _ => break,
            }
        }
        Ok(())
    }

    fn parse_unary(&mut self, prog: &mut CalcProgram) -> Result<(), ParseLengthError> {
        match self.peek() {
            Some(b'+') => {
                self.pos += 1;
                self.parse_unary(prog)
            }
            Some(b'-') => {
                // Fold unary minus directly into numeric literal if adjacent, otherwise emit Neg.
                let next_is_num_start = self
                    .bytes
                    .get(self.pos + 1)
                    .is_some_and(|b| b.is_ascii_digit() || *b == b'.');
                if next_is_num_start {
                    self.parse_primary(prog)
                } else {
                    self.pos += 1;
                    self.parse_unary(prog)?;
                    prog.push_op(CalcOp::Neg)
                }
            }
            _ => self.parse_primary(prog),
        }
    }

    fn parse_primary(&mut self, prog: &mut CalcProgram) -> Result<(), ParseLengthError> {
        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return Err(ParseLengthError::UnexpectedToken);
        }
        if self.bytes[self.pos] == b'(' {
            self.pos += 1;
            self.parse_expr(prog)?;
            self.expect_char(b')')?;
            return Ok(());
        }
        if self.starts_with_fn("calc") {
            self.expect_fn("calc")?;
            self.parse_expr(prog)?;
            self.expect_char(b')')?;
            return Ok(());
        }
        if self.starts_with_fn("clamp") {
            self.expect_fn("clamp")?;
            self.parse_expr(prog)?;
            self.expect_char(b',')?;
            self.parse_expr(prog)?;
            self.expect_char(b',')?;
            self.parse_expr(prog)?;
            self.expect_char(b')')?;
            prog.push_op(CalcOp::Clamp)?;
            return Ok(());
        }
        if self.starts_with_fn("min") {
            return self.parse_variadic_fn("min", CalcOp::Min, prog);
        }
        if self.starts_with_fn("max") {
            return self.parse_variadic_fn("max", CalcOp::Max, prog);
        }

        let val = self.parse_number()?;
        let unit = self.parse_unit_ident();
        if unit.is_empty() {
            prog.push_op(CalcOp::PushNumber(val))
        } else {
            let op = unit_to_calc_op(val, unit)?;
            prog.push_op(op)
        }
    }

    fn parse_variadic_fn(
        &mut self,
        name: &str,
        op: CalcOp,
        prog: &mut CalcProgram,
    ) -> Result<(), ParseLengthError> {
        self.expect_fn(name)?;
        self.parse_expr(prog)?;
        let mut count = 1usize;
        while self.peek() == Some(b',') {
            self.pos += 1;
            self.parse_expr(prog)?;
            prog.push_op(op)?;
            count += 1;
        }
        if count < 2 {
            return Err(ParseLengthError::InvalidArgumentCount);
        }
        self.expect_char(b')')
    }

    fn parse_number(&mut self) -> Result<f32, ParseLengthError> {
        self.skip_ws();
        let start = self.pos;
        if self.pos < self.bytes.len()
            && (self.bytes[self.pos] == b'+' || self.bytes[self.pos] == b'-')
        {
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
            return Err(ParseLengthError::InvalidNumber);
        }

        // Only consume scientific notation `e`/`E` if followed by an optional sign and digit,
        // so `1.5em` does not greedily consume `e`!
        if self.pos < self.bytes.len()
            && (self.bytes[self.pos] == b'e' || self.bytes[self.pos] == b'E')
        {
            let mut exp_pos = self.pos + 1;
            if exp_pos < self.bytes.len()
                && (self.bytes[exp_pos] == b'+' || self.bytes[exp_pos] == b'-')
            {
                exp_pos += 1;
            }
            if exp_pos < self.bytes.len() && self.bytes[exp_pos].is_ascii_digit() {
                self.pos = exp_pos;
                while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
            }
        }

        let num_str = core::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| ParseLengthError::InvalidNumber)?;
        let val = num_str
            .parse::<f32>()
            .map_err(|_| ParseLengthError::InvalidNumber)?;
        if !val.is_finite() {
            return Err(ParseLengthError::InvalidNumber);
        }
        Ok(val)
    }

    fn parse_unit_ident(&mut self) -> &'a str {
        let start = self.pos;
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'%' {
            self.pos += 1;
            return "%";
        }
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_alphabetic() {
            self.pos += 1;
        }
        core::str::from_utf8(&self.bytes[start..self.pos]).unwrap_or("")
    }
}

fn unit_to_simple(val: f32, unit: &str) -> Result<SimpleLength, ParseLengthError> {
    if unit == "%" {
        Ok(SimpleLength::Percent(val))
    } else if unit.eq_ignore_ascii_case("vw") {
        Ok(SimpleLength::Vw(val))
    } else if unit.eq_ignore_ascii_case("vh") {
        Ok(SimpleLength::Vh(val))
    } else if unit.eq_ignore_ascii_case("vmin") {
        Ok(SimpleLength::Vmin(val))
    } else if unit.eq_ignore_ascii_case("vmax") {
        Ok(SimpleLength::Vmax(val))
    } else if unit.eq_ignore_ascii_case("fr") {
        Ok(SimpleLength::Fr(val))
    } else if unit.eq_ignore_ascii_case("em") {
        Ok(SimpleLength::Em(val))
    } else if unit.eq_ignore_ascii_case("rem") {
        Ok(SimpleLength::Rem(val))
    } else if unit.eq_ignore_ascii_case("dp") {
        Ok(SimpleLength::Dp(val))
    } else {
        Err(ParseLengthError::UnknownUnit)
    }
}

fn unit_to_calc_op(val: f32, unit: &str) -> Result<CalcOp, ParseLengthError> {
    if unit == "%" {
        Ok(CalcOp::PushPercent(val))
    } else if unit.eq_ignore_ascii_case("vw") {
        Ok(CalcOp::PushVw(val))
    } else if unit.eq_ignore_ascii_case("vh") {
        Ok(CalcOp::PushVh(val))
    } else if unit.eq_ignore_ascii_case("vmin") {
        Ok(CalcOp::PushVmin(val))
    } else if unit.eq_ignore_ascii_case("vmax") {
        Ok(CalcOp::PushVmax(val))
    } else if unit.eq_ignore_ascii_case("em") {
        Ok(CalcOp::PushEm(val))
    } else if unit.eq_ignore_ascii_case("rem") {
        Ok(CalcOp::PushRem(val))
    } else if unit.eq_ignore_ascii_case("dp") {
        Ok(CalcOp::PushDp(val))
    } else if unit.eq_ignore_ascii_case("fr") {
        Err(ParseLengthError::UnsupportedUnitInCalc)
    } else {
        Err(ParseLengthError::UnknownUnit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    #[test]
    fn parse_all_scalar_units() {
        assert_eq!(parse_length("auto"), Ok(Length::Auto));
        assert_eq!(parse_length("AUTO"), Ok(Length::Auto));
        assert_eq!(parse_length("0"), Ok(Length::Dp(0.0)));
        assert_eq!(parse_length("12vmin"), Ok(Length::Vmin(12.0)));
        assert_eq!(parse_length("80VMAX"), Ok(Length::Vmax(80.0)));
        assert_eq!(parse_length("50vw"), Ok(Length::Vw(50.0)));
        assert_eq!(parse_length("33.75vh"), Ok(Length::Vh(33.75)));
        assert_eq!(parse_length("75%"), Ok(Length::Percent(75.0)));
        assert_eq!(parse_length("1.5rem"), Ok(Length::Rem(1.5)));
        assert_eq!(parse_length("-2.25em"), Ok(Length::Em(-2.25)));
        assert_eq!(parse_length("2fr"), Ok(Length::Fr(2.0)));
        assert_eq!(parse_length("16dp"), Ok(Length::Dp(16.0)));
        assert_eq!(parse_length("1.5e2dp"), Ok(Length::Dp(150.0)));
    }

    #[test]
    fn parse_errors_for_invalid_inputs() {
        assert_eq!(parse_length(""), Err(ParseLengthError::EmptyInput));
        assert_eq!(parse_length("   "), Err(ParseLengthError::EmptyInput));
        assert_eq!(parse_length("12"), Err(ParseLengthError::MissingUnit));
        assert_eq!(parse_length("12px"), Err(ParseLengthError::UnknownUnit));
        assert_eq!(
            parse_length("calc(50% + 1fr)"),
            Err(ParseLengthError::UnsupportedUnitInCalc)
        );
        assert_eq!(parse_length("calc(50%"), Err(ParseLengthError::UnclosedParen));
    }

    #[test]
    fn evaluate_units_in_context() {
        let ctx = UnitContext {
            parent_size: 400.0,
            viewport_width: 1280.0,
            viewport_height: 720.0,
            element_font_px: 20.0,
            root_font_px: 16.0,
            fr_unit_px: 100.0,
        };
        assert!(approx_eq(Length::Percent(50.0).resolve(&ctx).unwrap(), 200.0));
        assert!(approx_eq(Length::Vw(25.0).resolve(&ctx).unwrap(), 320.0));
        assert!(approx_eq(Length::Vh(50.0).resolve(&ctx).unwrap(), 360.0));
        assert!(approx_eq(Length::Vmin(10.0).resolve(&ctx).unwrap(), 72.0));
        assert!(approx_eq(Length::Vmax(10.0).resolve(&ctx).unwrap(), 128.0));
        assert!(approx_eq(Length::Em(1.5).resolve(&ctx).unwrap(), 30.0));
        assert!(approx_eq(Length::Rem(1.5).resolve(&ctx).unwrap(), 24.0));
        assert!(approx_eq(Length::Dp(44.0).resolve(&ctx).unwrap(), 44.0));
        assert_eq!(Length::Fr(2.0).resolve(&ctx), None);
        assert!(approx_eq(Length::Fr(2.0).resolve_or(&ctx, 0.0), 200.0));
    }

    #[test]
    fn calc_bytecode_vm_arithmetic_and_precedence() {
        let ctx = UnitContext {
            parent_size: 600.0,
            viewport_width: 1000.0,
            viewport_height: 500.0,
            element_font_px: 18.0,
            root_font_px: 16.0,
            fr_unit_px: 0.0,
        };

        let len = parse_length("calc(50% - 2vmin)").unwrap();
        // 50% of 600 = 300; 2vmin of 500 = 10 -> 290
        assert!(approx_eq(len.resolve(&ctx).unwrap(), 290.0));

        // Precedence: 10dp + 2 * 3rem = 10 + 2 * 48 = 106
        let len2 = parse_length("calc(10dp + 2 * 3rem)").unwrap();
        assert!(approx_eq(len2.resolve(&ctx).unwrap(), 106.0));

        // Parentheses + division + unary negation: -(100vw / 4 - 50dp) = -(250 - 50) = -200
        let len3 = parse_length("calc(-(100vw / 4 - 50dp))").unwrap();
        assert!(approx_eq(len3.resolve(&ctx).unwrap(), -200.0));

        // Nested calc + min/max
        let len4 = parse_length("calc(max(20dp, min(10vw, 80dp)) + 1em)").unwrap();
        // min(100, 80) = 80; max(20, 80) = 80; + 18 = 98
        assert!(approx_eq(len4.resolve(&ctx).unwrap(), 98.0));
    }

    #[test]
    fn clamp_simple_and_compound() {
        let simple = parse_length("clamp(12dp, 2vw, 24dp)").unwrap();
        assert!(matches!(simple, Length::Clamp { .. }));

        // Small viewport: 2vw = 6.4 -> clamped to 12dp
        let small = UnitContext {
            viewport_width: 320.0,
            ..Default::default()
        };
        assert!(approx_eq(simple.resolve(&small).unwrap(), 12.0));

        // Medium viewport: 2vw = 20 -> 20dp
        let mid = UnitContext {
            viewport_width: 1000.0,
            ..Default::default()
        };
        assert!(approx_eq(simple.resolve(&mid).unwrap(), 20.0));

        // Large viewport: 2vw = 76.8 -> clamped to 24dp
        let large = UnitContext {
            viewport_width: 3840.0,
            ..Default::default()
        };
        assert!(approx_eq(simple.resolve(&large).unwrap(), 24.0));

        // Compound clamp expression
        let compound = parse_length("clamp(16dp, 50% - 10dp, 200dp)").unwrap();
        assert!(matches!(compound, Length::Calc(_)));
        let ctx = UnitContext {
            parent_size: 300.0,
            ..Default::default()
        };
        assert!(approx_eq(compound.resolve(&ctx).unwrap(), 140.0));
    }

    #[test]
    fn calc_vm_stack_bounds_and_errors() {
        let mut prog = CalcProgram::new();
        assert_eq!(prog.try_eval(&UnitContext::default()), Err(CalcEvalError::EmptyProgram));

        prog.push_op(CalcOp::PushDp(10.0)).unwrap();
        prog.push_op(CalcOp::PushNumber(0.0)).unwrap();
        prog.push_op(CalcOp::Div).unwrap();
        assert_eq!(prog.try_eval(&UnitContext::default()), Err(CalcEvalError::DivisionByZero));
        assert_eq!(prog.eval(&UnitContext::default()), 0.0);

        let mut overflow = CalcProgram::new();
        for _ in 0..=CALC_STACK_DEPTH {
            overflow.push_op(CalcOp::PushDp(1.0)).unwrap();
        }
        assert_eq!(
            overflow.try_eval(&UnitContext::default()),
            Err(CalcEvalError::StackOverflow)
        );
    }
}
