//! Importer for real `rustc --emit=mir` text output into `gpurustc_ir::MirModule`.
//!
//! Supports:
//! - All signed/unsigned integer & boolean constants (decimal, negative, hex,
//!   binary, octal, char literals, and named `MIN`/`MAX` constants like `i64::MIN`)
//! - Integer casts (`as i64`, `as u64`, `as u32`, `as i32`, `as u16`, `as i16`,
//!   `as u8`, `as i8`, `as usize`, `as isize` with `(IntToInt)`)
//! - Checked arithmetic (`AddWithOverflow`, `SubWithOverflow`, `MulWithOverflow`
//!   + `_tmp.0` extraction), `Div`/`Rem` zero & overflow asserts, and shift
//!   bounds asserts
//! - Unary `Not` (boolean logical NOT and integer bitwise NOT) and `Neg`
//! - Single-arm and multi-arm `switchInt`, `goto`, `assert`, `falseEdge`,
//!   `falseUnwind`, and `return`
//! - Intra-module function calls with dense index remapping
//! - Fallthrough elision & dead-label pruning (keeps large `rustc -C opt-level=0`
//!   functions well within `MAX_LABELS = 64` / `MAX_FIXUPS = 128`)
//! - Resilient per-function skipping of unsupported / non-scalar functions so
//!   real-world crate MIR files (e.g. ripgrep) import all compatible functions.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use gpurustc_ir::{MirFuncHeader, MirInst, MirModule, MirOp, TargetAbi};

thread_local! {
    static MCU_TARGET_ABI: Cell<Option<TargetAbi>> = const { Cell::new(None) };
}

struct McuTargetGuard(Option<TargetAbi>);

impl McuTargetGuard {
    fn enter(abi: Option<TargetAbi>) -> Self {
        let prev = MCU_TARGET_ABI.with(|c| {
            let p = c.get();
            c.set(abi);
            p
        });
        Self(prev)
    }
}

impl Drop for McuTargetGuard {
    fn drop(&mut self) {
        MCU_TARGET_ABI.with(|c| c.set(self.0));
    }
}

#[inline]
fn current_mcu_abi() -> Option<TargetAbi> {
    MCU_TARGET_ABI.with(|c| c.get())
}

#[inline]
fn is_mcu_32bit_mode() -> bool {
    current_mcu_abi().is_some()
}

#[inline]
fn is_thumb_mcu_mode() -> bool {
    current_mcu_abi()
        .map(|a| a.is_thumb() || a.is_xtensa())
        .unwrap_or(false)
}

#[inline]
fn is_hw_f32_mcu_mode() -> bool {
    matches!(
        current_mcu_abi(),
        Some(TargetAbi::Thumbv7em | TargetAbi::XtensaEsp32s3)
    )
}

#[inline]
fn max_params_for_mode() -> usize {
    if is_mcu_32bit_mode() { 8 } else { 4 }
}

fn is_unsupported_mcu_scalar(ty: ScalarTy) -> bool {
    match ty {
        ScalarTy::F64 => true,
        ScalarTy::F32 => !is_hw_f32_mcu_mode(),
        ScalarTy::Ptr(pt) | ScalarTy::Slice(pt) => {
            matches!(pt, PointeeTy::F64) || (pt == PointeeTy::F32 && !is_hw_f32_mcu_mode())
        }
        _ => false,
    }
}

fn is_unsupported_mcu_compound_inner(ty: ScalarTy) -> bool {
    is_unsupported_mcu_scalar(ty) || matches!(ty, ScalarTy::I64 | ScalarTy::U64 | ScalarTy::F32)
}

fn is_unsupported_mcu_param(pty: &ParamTy) -> bool {
    match pty {
        ParamTy::Scalar(ty) => is_unsupported_mcu_scalar(*ty),
        ParamTy::Tuple(fields) => fields.iter().any(|ty| is_unsupported_mcu_compound_inner(*ty)),
        ParamTy::Option(inner) | ParamTy::Poll(inner) => is_unsupported_mcu_compound_inner(*inner),
        ParamTy::Result(ok_ty, err_ty) => {
            is_unsupported_mcu_compound_inner(*ok_ty) || is_unsupported_mcu_compound_inner(*err_ty)
        }
    }
}

fn raw_type_has_unsupported_mcu_64bit(ty_str: &str) -> bool {
    let allow_f32 = is_hw_f32_mcu_mode();
    ty_str
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .any(|tok| {
            matches!(
                tok,
                "f64" | "u128" | "i128" | "NonZeroU128" | "NonZeroI128"
            ) || (!allow_f32 && tok == "f32")
        })
}

fn fn_uses_unsupported_mcu_64bit(raw: &ParsedFnRaw) -> bool {
    if is_unsupported_mcu_scalar(raw.ret_ty)
        || raw.params.iter().any(|(_, pty)| is_unsupported_mcu_param(pty))
    {
        return true;
    }
    for raw_line in raw.body.lines() {
        let line = strip_line_comment(raw_line).trim();
        if let Some(rest) = line
            .strip_prefix("let mut ")
            .or_else(|| line.strip_prefix("let "))
        {
            if let Some(colon) = rest.find(':') {
                let ty_str = rest[colon + 1..].trim().trim_end_matches(';').trim();
                if raw_type_has_unsupported_mcu_64bit(ty_str) {
                    return true;
                }
            }
        }
    }
    false
}

/// Codegen limits (matching `gpurustc_codegen` / CUDA kernels).
const MAX_LABELS: usize = 64;
const MAX_FIXUPS: usize = 128;
/// Maximum number of scalar fields in an SROA-decomposed struct or tuple.
const MAX_SROA_FIELDS: usize = 4;

/// Summary report produced when importing a `rustc --emit=mir` file.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MirImportReport {
    pub total_fns: usize,
    pub imported_fns: usize,
    pub skipped_fns: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PointeeTy {
    Bool,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
    Unit,
}

impl PointeeTy {
    fn parse(raw: &str) -> Option<Self> {
        match raw.trim() {
            "bool" => Some(Self::Bool),
            "i8" => Some(Self::I8),
            "i16" => Some(Self::I16),
            "i32" => Some(Self::I32),
            "isize" => Some(if is_mcu_32bit_mode() { Self::I32 } else { Self::I64 }),
            "i64" => Some(Self::I64),
            "u8" => Some(Self::U8),
            "u16" => Some(Self::U16),
            "u32" | "char" => Some(Self::U32),
            "usize" => Some(if is_mcu_32bit_mode() { Self::U32 } else { Self::U64 }),
            "u64" => Some(Self::U64),
            "f32" => Some(Self::F32),
            "f64" => Some(Self::F64),
            "()" => Some(Self::Unit),
            _ => None,
        }
    }

    fn byte_size(self) -> Option<u64> {
        match self {
            Self::Bool | Self::I8 | Self::U8 => Some(1),
            Self::I16 | Self::U16 => Some(2),
            Self::I32 | Self::U32 | Self::F32 => Some(4),
            Self::I64 | Self::U64 | Self::F64 => Some(8),
            Self::Unit => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScalarTy {
    Bool,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
    Ptr(PointeeTy),
    /// Fat-pointer slice (`&[T]`, `&mut [T]`, `*const [T]`, `*mut [T]`, `&str`) lowered as `(ptr, len)`.
    Slice(PointeeTy),
    Unit,
    /// Simple C-like enum parameter represented as a scalar discriminant tag.
    EnumTag,
}

/// Parse fat-pointer slice types: `&[T]`, `&mut [T]`, `&'a [T]`, `&'a mut [T]`,
/// `*const [T]`, `*mut [T]`, and `&str` / `&'a str`.
fn parse_slice_type(raw: &str) -> Option<PointeeTy> {
    let t = raw.trim();
    if let Some(rest) = t.strip_prefix('&') {
        let mut r = rest.trim_start();
        if r.starts_with('\'') {
            let ws = r.find(char::is_whitespace)?;
            r = r[ws..].trim_start();
        }
        if let Some(after_mut) = r.strip_prefix("mut ") {
            r = after_mut.trim_start();
        }
        if r == "str" {
            return Some(PointeeTy::U8);
        }
        if let Some(inner) = r.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            return PointeeTy::parse(inner).filter(|pt| *pt != PointeeTy::Unit);
        }
        return None;
    }
    if let Some(rest) = t.strip_prefix("*const ").or_else(|| t.strip_prefix("*mut ")) {
        let r = rest.trim();
        if r == "str" {
            return Some(PointeeTy::U8);
        }
        if let Some(inner) = r.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            return PointeeTy::parse(inner).filter(|pt| *pt != PointeeTy::Unit);
        }
    }
    None
}

/// Parse a small fixed-size scalar array type `[T; N]` (`1 <= N <= MAX_SROA_FIELDS`).
fn parse_array_type(raw: &str) -> Option<Vec<ScalarTy>> {
    let t = raw.trim().strip_prefix('[')?.strip_suffix(']')?;
    let (elem_str, len_str) = t.rsplit_once(';')?;
    let n = len_str.trim().parse::<usize>().ok()?;
    if n == 0 || n > MAX_SROA_FIELDS {
        return None;
    }
    let ty = ScalarTy::parse(elem_str.trim())?;
    if matches!(ty, ScalarTy::Unit | ScalarTy::Slice(_) | ScalarTy::EnumTag) {
        return None;
    }
    Some(vec![ty; n])
}

/// Parse a small flat scalar tuple type like `(i64, i64)` or `(i64, u32, i64)` (up to `MAX_SROA_FIELDS`).
fn parse_tuple_type(raw: &str) -> Option<Vec<ScalarTy>> {
    let t = raw.trim();
    let inner = t.strip_prefix('(')?.strip_suffix(')')?;
    if inner.trim().is_empty() {
        return None;
    }
    let parts = split_top_level_commas(inner);
    if parts.is_empty() || parts.len() > MAX_SROA_FIELDS {
        return None;
    }
    if parts.len() == 1 && !inner.contains(',') {
        return None;
    }
    let mut fields = Vec::with_capacity(parts.len());
    for p in parts {
        let ty = ScalarTy::parse(p)?;
        if matches!(ty, ScalarTy::Unit | ScalarTy::Slice(_) | ScalarTy::EnumTag) {
            return None;
        }
        fields.push(ty);
    }
    Some(fields)
}

/// Parse a `NonZero<T>` or `NonZeroU*`/`NonZeroI*` transparent scalar wrapper into its underlying integer `ScalarTy`.
fn parse_nonzero_type(raw: &str) -> Option<ScalarTy> {
    let t = raw.trim();
    let stripped = t
        .strip_prefix("core::num::")
        .or_else(|| t.strip_prefix("std::num::"))
        .unwrap_or(t);
    match stripped {
        "NonZeroU8" => return Some(ScalarTy::U8),
        "NonZeroU16" => return Some(ScalarTy::U16),
        "NonZeroU32" => return Some(ScalarTy::U32),
        "NonZeroUsize" => return Some(if is_mcu_32bit_mode() { ScalarTy::U32 } else { ScalarTy::U64 }),
        "NonZeroU64" => return Some(ScalarTy::U64),
        "NonZeroI8" => return Some(ScalarTy::I8),
        "NonZeroI16" => return Some(ScalarTy::I16),
        "NonZeroI32" => return Some(ScalarTy::I32),
        "NonZeroIsize" => return Some(if is_mcu_32bit_mode() { ScalarTy::I32 } else { ScalarTy::I64 }),
        "NonZeroI64" => return Some(ScalarTy::I64),
        _ => {}
    }
    if let Some(rest) = stripped.strip_prefix("NonZero<") {
        let inner = rest.strip_suffix('>')?.trim();
        let ty = ScalarTy::parse(inner)?;
        if ty.is_int() {
            return Some(ty);
        }
    }
    None
}

/// Parse a `Poll<T>` type where `T` is a supported scalar (or `()`).
/// Handles `Poll<T>`, `core::task::Poll<T>`, `std::task::Poll<T>`.
fn parse_poll_type(raw: &str) -> Option<ScalarTy> {
    let t = raw.trim();
    let rest = t
        .strip_prefix("core::task::Poll<")
        .or_else(|| t.strip_prefix("std::task::Poll<"))
        .or_else(|| t.strip_prefix("Poll<"))?;
    let inner = rest.strip_suffix('>')?.trim();
    let ty = ScalarTy::parse(inner)?;
    if matches!(ty, ScalarTy::Slice(_) | ScalarTy::EnumTag) {
        return None;
    }
    Some(ty)
}

/// Parse a `Range<T>` type where `T` is a supported integer scalar.
/// Handles `Range<T>`, `core::ops::Range<T>`, `std::ops::Range<T>`, `core::ops::range::Range<T>`, `std::ops::range::Range<T>`.
fn parse_range_type(raw: &str) -> Option<ScalarTy> {
    let t = raw.trim();
    let rest = t
        .strip_prefix("core::ops::range::Range<")
        .or_else(|| t.strip_prefix("std::ops::range::Range<"))
        .or_else(|| t.strip_prefix("core::ops::Range<"))
        .or_else(|| t.strip_prefix("std::ops::Range<"))
        .or_else(|| t.strip_prefix("Range<"))?;
    let inner = rest.strip_suffix('>')?.trim();
    let ty = ScalarTy::parse(inner)?;
    if ty.is_int() {
        Some(ty)
    } else {
        None
    }
}

/// Parse an `Option<T>` type where `T` is a supported scalar (or `()`).
/// Handles `Option<T>`, `core::option::Option<T>`, `std::option::Option<T>`.
fn parse_option_type(raw: &str) -> Option<ScalarTy> {
    let t = raw.trim();
    let rest = t
        .strip_prefix("core::option::Option<")
        .or_else(|| t.strip_prefix("std::option::Option<"))
        .or_else(|| t.strip_prefix("Option<"))?;
    let inner = rest.strip_suffix('>')?.trim();
    let ty = ScalarTy::parse(inner)?;
    if matches!(ty, ScalarTy::Slice(_) | ScalarTy::EnumTag) {
        return None;
    }
    Some(ty)
}

/// Parse a `Result<T, E>` type where `T` and `E` are supported scalars (or `()`).
/// Handles `Result<T, E>`, `core::result::Result<T, E>`, `std::result::Result<T, E>`.
fn parse_result_type(raw: &str) -> Option<(ScalarTy, ScalarTy)> {
    let t = raw.trim();
    let rest = t
        .strip_prefix("core::result::Result<")
        .or_else(|| t.strip_prefix("std::result::Result<"))
        .or_else(|| t.strip_prefix("Result<"))?;
    let inner = rest.strip_suffix('>')?.trim();
    let parts = split_top_level_commas(inner);
    if parts.len() != 2 {
        return None;
    }
    let ok_ty = ScalarTy::parse(parts[0])?;
    let err_ty = ScalarTy::parse(parts[1])?;
    if matches!(ok_ty, ScalarTy::Slice(_) | ScalarTy::EnumTag)
        || matches!(err_ty, ScalarTy::Slice(_) | ScalarTy::EnumTag)
    {
        return None;
    }
    Some((ok_ty, err_ty))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ParamTy {
    Scalar(ScalarTy),
    /// Small flat tuple parameter `(T0, T1, ...)` flattened into `N` scalar ABI registers.
    Tuple(Vec<ScalarTy>),
    /// `Option<T>` flattened into 2 scalar ABI registers `(tag, payload)` (`0 = None`, `1 = Some`).
    Option(ScalarTy),
    /// `Result<T, E>` flattened into 2 scalar ABI registers `(tag, payload)` (`0 = Ok`, `1 = Err`).
    Result(ScalarTy, ScalarTy),
    /// `Poll<T>` flattened into 2 scalar ABI registers `(tag, payload)` (`0 = Ready`, `1 = Pending`).
    Poll(ScalarTy),
}

impl ParamTy {
    fn parse(raw: &str) -> Option<Self> {
        if let Some(inner) = parse_option_type(raw) {
            return Some(Self::Option(inner));
        }
        if let Some((ok_ty, err_ty)) = parse_result_type(raw) {
            return Some(Self::Result(ok_ty, err_ty));
        }
        if let Some(inner) = parse_poll_type(raw) {
            return Some(Self::Poll(inner));
        }
        if let Some(ty) = parse_range_type(raw) {
            return Some(Self::Tuple(vec![ty, ty]));
        }
        if let Some(fields) = parse_array_type(raw) {
            return Some(Self::Tuple(fields));
        }
        if let Some(fields) = parse_tuple_type(raw) {
            return Some(Self::Tuple(fields));
        }
        ScalarTy::parse_param(raw).map(Self::Scalar)
    }

    fn abi_reg_count(&self) -> usize {
        match self {
            Self::Scalar(ScalarTy::Slice(_)) => 2,
            Self::Scalar(_) => 1,
            Self::Tuple(fields) => fields.len(),
            Self::Option(_) | Self::Result(_, _) | Self::Poll(_) => 2,
        }
    }
}

impl ScalarTy {
    fn parse(raw: &str) -> Option<Self> {
        let t = raw.trim();
        if let Some(nz) = parse_nonzero_type(t) {
            return Some(nz);
        }
        if let Some(pt) = parse_slice_type(t) {
            return Some(Self::Slice(pt));
        }
        if let Some(rest) = t.strip_prefix("*const ").or_else(|| t.strip_prefix("*mut ")) {
            return PointeeTy::parse(rest).map(Self::Ptr);
        }
        if let Some(rest) = t.strip_prefix("&mut ").or_else(|| t.strip_prefix('&')) {
            return PointeeTy::parse(rest.trim()).map(Self::Ptr);
        }
        match t {
            "bool" => Some(Self::Bool),
            "i8" | "Ordering" | "core::cmp::Ordering" | "std::cmp::Ordering" => Some(Self::I8),
            "i16" => Some(Self::I16),
            "i32" => Some(Self::I32),
            "isize" => Some(if is_mcu_32bit_mode() { Self::I32 } else { Self::I64 }),
            "i64" => Some(Self::I64),
            "u8" => Some(Self::U8),
            "u16" => Some(Self::U16),
            "u32" | "char" => Some(Self::U32),
            "usize" => Some(if is_mcu_32bit_mode() { Self::U32 } else { Self::U64 }),
            "u64" => Some(Self::U64),
            "f32" => Some(Self::F32),
            "f64" => Some(Self::F64),
            "()" => Some(Self::Unit),
            _ => None,
        }
    }

    fn size_and_align(self) -> Option<(u64, u64)> {
        match self {
            Self::Bool | Self::I8 | Self::U8 => Some((1, 1)),
            Self::I16 | Self::U16 => Some((2, 2)),
            Self::I32 | Self::U32 | Self::F32 => Some((4, 4)),
            Self::Ptr(_) => Some(if is_mcu_32bit_mode() { (4, 4) } else { (8, 8) }),
            Self::I64 | Self::U64 | Self::F64 => Some((8, 8)),
            Self::Slice(_) => Some(if is_mcu_32bit_mode() { (8, 4) } else { (16, 8) }),
            Self::Unit => Some((0, 1)),
            Self::EnumTag => None,
        }
    }

    fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    fn is_narrow_int(self) -> bool {
        matches!(
            self,
            Self::I8 | Self::I16 | Self::I32 | Self::U8 | Self::U16 | Self::U32
        )
    }

    /// Parse a parameter type, allowing simple path-named C-like enums as `EnumTag`
    /// (verified during lowering via `discriminant(_param)`).
    fn parse_param(raw: &str) -> Option<Self> {
        if let Some(ty) = Self::parse(raw) {
            return if ty.is_param_supported() {
                Some(ty)
            } else {
                None
            };
        }
        let t = raw.trim();
        if !t.is_empty()
            && !t.contains('&')
            && !t.contains('*')
            && !t.contains('[')
            && !t.contains('<')
            && !t.contains('(')
            && !t.contains('{')
            && !t.contains(' ')
            && t.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b':')
        {
            Some(Self::EnumTag)
        } else {
            None
        }
    }

    fn is_param_supported(self) -> bool {
        !matches!(self, Self::Unit)
    }

    fn is_unsigned_int(self) -> bool {
        matches!(self, Self::U8 | Self::U16 | Self::U32 | Self::U64)
    }

    fn is_signed_int(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    fn is_pair64_mcu(self) -> bool {
        is_mcu_32bit_mode() && matches!(self, Self::I64 | Self::U64)
    }

    fn narrow_unsigned_mask(self) -> Option<u32> {
        match self {
            Self::Bool => Some(0x1),
            Self::U8 => Some(0xFF),
            Self::U16 => Some(0xFFFF),
            _ => None,
        }
    }

    fn is_int(self) -> bool {
        matches!(
            self,
            Self::I8
                | Self::I16
                | Self::I32
                | Self::I64
                | Self::U8
                | Self::U16
                | Self::U32
                | Self::U64
        )
    }

    fn bit_width(self) -> Option<u32> {
        match self {
            Self::I8 | Self::U8 => Some(8),
            Self::I16 | Self::U16 => Some(16),
            Self::I32 | Self::U32 => Some(32),
            Self::I64 | Self::U64 => Some(64),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BuiltinIntOp {
    WrappingAdd,
    WrappingSub,
    WrappingMul,
    WrappingNeg,
    WrappingShl,
    WrappingShr,
    RotateLeft,
    RotateRight,
    SaturatingAdd,
    SaturatingSub,
    Min,
    Max,
    Clamp,
    Abs,
    UnsignedAbs,
    AbsDiff,
    Midpoint,
    Ilog2,
    Isqrt,
    CountOnes,
    CountZeros,
    LeadingZeros,
    TrailingZeros,
    LeadingOnes,
    TrailingOnes,
    IsPowerOfTwo,
    NextPowerOfTwo,
    DivCeil,
    SwapBytes,
    ToLe,
    OrdCmp,
    IsAscii,
    IsAsciiAlphabetic,
    IsAsciiUppercase,
    IsAsciiLowercase,
    IsAsciiAlphanumeric,
    IsAsciiDigit,
    IsAsciiHexdigit,
    IsAsciiWhitespace,
    IsAsciiControl,
    IsAsciiGraphic,
    IsAsciiPunctuation,
    ToAsciiLowercase,
    ToAsciiUppercase,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BuiltinCheckedOp {
    CheckedAdd,
    CheckedSub,
    CheckedMul,
    CheckedDiv,
    CheckedRem,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BuiltinOptionOp {
    OptionUnwrapOr,
    OptionUnwrap,
    OptionIsSome,
    OptionIsNone,
    OptionOkOr,
    OptionOr,
    OptionAnd,
    ResultUnwrapOr,
    ResultUnwrap,
    ResultIsOk,
    ResultIsErr,
    ResultOk,
    ResultErr,
    PollIsReady,
    PollIsPending,
    OptionEq,
    OptionNe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BuiltinClosureCombinator {
    OptionMap,
    OptionAndThen,
    OptionUnwrapOrElse,
    OptionIsSomeAnd,
    ResultMap,
    ResultUnwrapOrElse,
}

/// Split `rest` immediately after `Prefix::<` at the matching `>::`, respecting nested `<...>`.
/// Returns `(type_args, after_method_sep)`.
fn split_generic_method_tail(rest: &str) -> Option<(&str, &str)> {
    let bytes = rest.as_bytes();
    let mut depth = 1i32;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'<' => depth += 1,
            b'>' => {
                depth -= 1;
                if depth == 0 {
                    let after = &rest[i..];
                    if let Some(tail) = after.strip_prefix(">::") {
                        return Some((rest[..i].trim(), tail.trim()));
                    }
                    return None;
                }
            }
            _ => {}
        }
    }
    None
}

/// Recognize closure combinator methods on `Option<T>` and `Result<T, E>`:
/// - `Option::<T>::{map, and_then, unwrap_or_else, is_some_and}::<...>`
/// - `Result::<T, E>::{map, unwrap_or_else}::<...>`
fn parse_builtin_closure_combinator_callee(callee: &str) -> Option<BuiltinClosureCombinator> {
    let c = callee.trim();

    for prefix in [
        "core::option::Option::<",
        "std::option::Option::<",
        "Option::<",
    ] {
        if let Some(rest) = c.strip_prefix(prefix) {
            if let Some((inner, method_tail)) = split_generic_method_tail(rest) {
                if ScalarTy::parse(inner)
                    .filter(|t| !matches!(t, ScalarTy::Slice(_) | ScalarTy::EnumTag))
                    .is_some()
                {
                    let method = method_tail.split("::<").next().unwrap_or(method_tail).trim();
                    return match method {
                        "map" => Some(BuiltinClosureCombinator::OptionMap),
                        "and_then" => Some(BuiltinClosureCombinator::OptionAndThen),
                        "unwrap_or_else" => Some(BuiltinClosureCombinator::OptionUnwrapOrElse),
                        "is_some_and" => Some(BuiltinClosureCombinator::OptionIsSomeAnd),
                        _ => None,
                    };
                }
            }
        }
    }

    for prefix in [
        "core::result::Result::<",
        "std::result::Result::<",
        "Result::<",
    ] {
        if let Some(rest) = c.strip_prefix(prefix) {
            if let Some((inner, method_tail)) = split_generic_method_tail(rest) {
                let parts = split_top_level_commas(inner);
                if parts.len() == 2
                    && ScalarTy::parse(parts[0])
                        .filter(|t| !matches!(t, ScalarTy::Slice(_) | ScalarTy::EnumTag))
                        .is_some()
                    && ScalarTy::parse(parts[1])
                        .filter(|t| !matches!(t, ScalarTy::Slice(_) | ScalarTy::EnumTag))
                        .is_some()
                {
                    let method = method_tail.split("::<").next().unwrap_or(method_tail).trim();
                    return match method {
                        "map" => Some(BuiltinClosureCombinator::ResultMap),
                        "unwrap_or_else" => Some(BuiltinClosureCombinator::ResultUnwrapOrElse),
                        _ => None,
                    };
                }
            }
        }
    }

    None
}

/// Extract `{closure@...}` from a zero-sized closure argument like `const ZeroSized: {closure@file:line:col}`.
fn parse_zero_sized_closure_arg(arg: &str) -> Option<&str> {
    let t = arg.trim();
    let rest = t.strip_prefix("const ZeroSized:")?.trim();
    if rest.starts_with("{closure@") && rest.ends_with('}') {
        Some(rest)
    } else {
        None
    }
}

/// Recognize `core::bool::<impl bool>::then_some::<T>` / `std::bool::<impl bool>::then_some::<T>`.
fn parse_builtin_bool_then_some_callee(callee: &str) -> Option<ScalarTy> {
    let c = callee.trim();
    for prefix in [
        "core::bool::<impl bool>::then_some::<",
        "std::bool::<impl bool>::then_some::<",
        "bool::then_some::<",
    ] {
        if let Some(rest) = c.strip_prefix(prefix) {
            let inner = rest.strip_suffix('>')?.trim();
            let ty = ScalarTy::parse(inner)?;
            if !matches!(ty, ScalarTy::Slice(_) | ScalarTy::EnumTag) {
                return Some(ty);
            }
        }
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BuiltinNonZeroOp {
    New,
    NewUnchecked,
    Get,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BuiltinRangeOp {
    IsEmpty,
    Contains,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BuiltinPtrOp {
    Add,
    Sub,
    ByteAdd,
    ByteSub,
    Cast,
    Read,
    Write,
    CopyNonOverlapping,
    CopyFromNonOverlapping,
    WriteBytes,
}

/// Recognize checked integer arithmetic methods returning `Option<T>`:
/// `core::num::<impl T>::checked_{add,sub,mul}` / `std::num::<impl T>::checked_{add,sub,mul}`.
fn parse_builtin_checked_callee(callee: &str) -> Option<(BuiltinCheckedOp, ScalarTy)> {
    let c = callee.trim();
    if let Some(impl_pos) = c.find("<impl ") {
        let after_impl = &c[impl_pos + 6..];
        if let Some(end_ty) = after_impl.find(">::") {
            let ty_str = after_impl[..end_ty].trim();
            let method = after_impl[end_ty + 3..].trim();
            let ty = ScalarTy::parse(ty_str).filter(|t| t.is_int())?;
            let op = match method {
                "checked_add" => BuiltinCheckedOp::CheckedAdd,
                "checked_sub" => BuiltinCheckedOp::CheckedSub,
                "checked_mul" => BuiltinCheckedOp::CheckedMul,
                "checked_div" => BuiltinCheckedOp::CheckedDiv,
                "checked_rem" => BuiltinCheckedOp::CheckedRem,
                _ => return None,
            };
            return Some((op, ty));
        }
    }
    None
}

/// Recognize `Option<T>` and `Result<T, E>` methods emitted by `rustc --emit=mir`:
/// - `Option::<T>::{unwrap_or, unwrap, unwrap_unchecked, is_some, is_none}`
/// - `Result::<T, E>::{unwrap_or, unwrap, unwrap_unchecked, is_ok, is_err}`
/// - `<Option<T> as PartialEq>::{eq, ne}`
fn parse_builtin_option_callee(callee: &str) -> Option<BuiltinOptionOp> {
    let c = callee.trim();

    // `<Option<T> as PartialEq>::eq` / `ne`
    if let Some(rest) = c.strip_prefix('<') {
        if let Some(as_pos) = rest.find(" as ") {
            let ty_str = rest[..as_pos].trim();
            let after_as = &rest[as_pos + 4..];
            if let Some(close_pos) = after_as.find(">::") {
                let trait_part = after_as[..close_pos].trim();
                let method = after_as[close_pos + 3..].trim();
                if (trait_part == "PartialEq" || trait_part.ends_with("::PartialEq"))
                    && parse_option_type(ty_str).is_some()
                {
                    return match method {
                        "eq" => Some(BuiltinOptionOp::OptionEq),
                        "ne" => Some(BuiltinOptionOp::OptionNe),
                        _ => None,
                    };
                }
            }
        }
    }

    // `Option::<T>::method` / `core::option::Option::<T>::method` / `std::option::Option::<T>::method`
    for prefix in [
        "core::option::Option::<",
        "std::option::Option::<",
        "Option::<",
    ] {
        if let Some(rest) = c.strip_prefix(prefix) {
            if let Some(close) = rest.rfind(">::") {
                let inner = rest[..close].trim();
                let method_raw = rest[close + 3..].trim();
                let method = method_raw.split("::<").next().unwrap_or(method_raw).trim();
                if ScalarTy::parse(inner)
                    .filter(|t| !matches!(t, ScalarTy::Slice(_) | ScalarTy::EnumTag))
                    .is_some()
                {
                    return match method {
                        "unwrap_or" => Some(BuiltinOptionOp::OptionUnwrapOr),
                        "unwrap" | "unwrap_unchecked" => Some(BuiltinOptionOp::OptionUnwrap),
                        "is_some" => Some(BuiltinOptionOp::OptionIsSome),
                        "is_none" => Some(BuiltinOptionOp::OptionIsNone),
                        "ok_or" => Some(BuiltinOptionOp::OptionOkOr),
                        "or" => Some(BuiltinOptionOp::OptionOr),
                        "and" => Some(BuiltinOptionOp::OptionAnd),
                        _ => None,
                    };
                }
            }
        }
    }

    // `Result::<T, E>::method` / `core::result::Result::<T, E>::method` / `std::result::Result::<T, E>::method`
    for prefix in [
        "core::result::Result::<",
        "std::result::Result::<",
        "Result::<",
    ] {
        if let Some(rest) = c.strip_prefix(prefix) {
            if let Some(close) = rest.rfind(">::") {
                let inner = rest[..close].trim();
                let method_raw = rest[close + 3..].trim();
                let method = method_raw.split("::<").next().unwrap_or(method_raw).trim();
                let parts = split_top_level_commas(inner);
                if parts.len() == 2
                    && ScalarTy::parse(parts[0])
                        .filter(|t| !matches!(t, ScalarTy::Slice(_) | ScalarTy::EnumTag))
                        .is_some()
                    && ScalarTy::parse(parts[1])
                        .filter(|t| !matches!(t, ScalarTy::Slice(_) | ScalarTy::EnumTag))
                        .is_some()
                {
                    return match method {
                        "unwrap_or" => Some(BuiltinOptionOp::ResultUnwrapOr),
                        "unwrap" | "unwrap_unchecked" => Some(BuiltinOptionOp::ResultUnwrap),
                        "is_ok" => Some(BuiltinOptionOp::ResultIsOk),
                        "is_err" => Some(BuiltinOptionOp::ResultIsErr),
                        "ok" => Some(BuiltinOptionOp::ResultOk),
                        "err" => Some(BuiltinOptionOp::ResultErr),
                        _ => None,
                    };
                }
            }
        }
    }

    // `Poll::<T>::method` / `core::task::Poll::<T>::method` / `std::task::Poll::<T>::method`
    for prefix in [
        "core::task::Poll::<",
        "std::task::Poll::<",
        "Poll::<",
    ] {
        if let Some(rest) = c.strip_prefix(prefix) {
            if let Some(close) = rest.rfind(">::") {
                let inner = rest[..close].trim();
                let method = rest[close + 3..].trim();
                if ScalarTy::parse(inner)
                    .filter(|t| !matches!(t, ScalarTy::Slice(_) | ScalarTy::EnumTag))
                    .is_some()
                {
                    return match method {
                        "is_ready" => Some(BuiltinOptionOp::PollIsReady),
                        "is_pending" => Some(BuiltinOptionOp::PollIsPending),
                        _ => None,
                    };
                }
            }
        }
    }

    None
}

/// Recognize `NonZero<T>` / `NonZeroU*` / `NonZeroI*` methods:
/// `new`, `new_unchecked`, `get`.
fn parse_builtin_nonzero_callee(callee: &str) -> Option<(BuiltinNonZeroOp, ScalarTy)> {
    let c = callee.trim();
    let stripped = c
        .strip_prefix("core::num::")
        .or_else(|| c.strip_prefix("std::num::"))
        .unwrap_or(c);
    // Generic form: `NonZero::<u64>::get`
    if let Some(rest) = stripped.strip_prefix("NonZero::<") {
        if let Some(close) = rest.rfind(">::") {
            let inner = rest[..close].trim();
            let method = rest[close + 3..].trim();
            let ty = ScalarTy::parse(inner).filter(|t| t.is_int())?;
            let op = match method {
                "new" => BuiltinNonZeroOp::New,
                "new_unchecked" => BuiltinNonZeroOp::NewUnchecked,
                "get" => BuiltinNonZeroOp::Get,
                _ => return None,
            };
            return Some((op, ty));
        }
    }
    // Alias form: `NonZeroU64::new`, `NonZeroUsize::get`, etc.
    if let Some(sep) = stripped.rfind("::") {
        let ty_str = stripped[..sep].trim();
        let method = stripped[sep + 2..].trim();
        let ty = parse_nonzero_type(ty_str)?;
        let op = match method {
            "new" => BuiltinNonZeroOp::New,
            "new_unchecked" => BuiltinNonZeroOp::NewUnchecked,
            "get" => BuiltinNonZeroOp::Get,
            _ => return None,
        };
        return Some((op, ty));
    }
    None
}

/// Recognize `Range<T>` methods: `is_empty`, `contains`.
fn parse_builtin_range_callee(callee: &str) -> Option<(BuiltinRangeOp, ScalarTy)> {
    let c = callee.trim();
    for prefix in [
        "core::ops::range::Range::<",
        "std::ops::range::Range::<",
        "core::ops::Range::<",
        "std::ops::Range::<",
        "Range::<",
    ] {
        if let Some(rest) = c.strip_prefix(prefix) {
            if let Some(close) = rest.find(">::") {
                let inner = rest[..close].trim();
                let method_raw = rest[close + 3..].trim();
                let method = method_raw.split("::<").next().unwrap_or(method_raw).trim();
                let ty = ScalarTy::parse(inner).filter(|t| t.is_int())?;
                let op = match method {
                    "is_empty" => BuiltinRangeOp::IsEmpty,
                    "contains" => BuiltinRangeOp::Contains,
                    _ => return None,
                };
                return Some((op, ty));
            }
        }
    }
    None
}

/// Recognize `<DstTy as From<SrcTy>>::from` for scalar integer/bool conversions.
fn parse_builtin_from_callee(callee: &str) -> Option<(ScalarTy, ScalarTy)> {
    let c = callee.trim();
    let rest = c.strip_prefix('<')?;
    let as_pos = rest.find(" as ")?;
    let dst_str = rest[..as_pos].trim();
    let after_as = &rest[as_pos + 4..];
    let close_pos = after_as.rfind(">::")?;
    let trait_part = after_as[..close_pos].trim();
    let method = after_as[close_pos + 3..].trim();
    if method != "from" {
        return None;
    }
    let src_inner = trait_part
        .strip_prefix("core::convert::From<")
        .or_else(|| trait_part.strip_prefix("std::convert::From<"))
        .or_else(|| trait_part.strip_prefix("From<"))?
        .strip_suffix('>')?
        .trim();
    let dst_ty = ScalarTy::parse(dst_str).filter(|t| t.is_int() || *t == ScalarTy::Bool)?;
    let src_ty = ScalarTy::parse(src_inner).filter(|t| t.is_int() || *t == ScalarTy::Bool)?;
    Some((src_ty, dst_ty))
}

/// Recognize `[core::|std::]slice::<impl [T]>::{first, last, get::<usize>}` returning `Option<&T>`.
/// Mode: `0 = first`, `1 = last`, `2 = get`.
fn parse_builtin_slice_opt_callee(callee: &str) -> Option<(u8, PointeeTy)> {
    let c = callee.trim();
    let impl_pos = c.find("<impl ")?;
    let before = c[..impl_pos].trim();
    if !(before == "slice::"
        || before.ends_with("::slice::")
        || before == "core::slice::"
        || before == "std::slice::")
    {
        return None;
    }
    let after_impl = &c[impl_pos + 6..];
    let end_ty = after_impl.find(">::")?;
    let ty_str = after_impl[..end_ty].trim();
    let method_raw = after_impl[end_ty + 3..].trim();
    let elem = ty_str.strip_prefix('[')?.strip_suffix(']')?.trim();
    let pt = PointeeTy::parse(elem)?;
    if matches!(pt, PointeeTy::Unit) {
        return None;
    }
    let method = method_raw.split("::<").next().unwrap_or(method_raw).trim();
    match method {
        "first" => Some((0, pt)),
        "last" => Some((1, pt)),
        "get" => {
            if let Some(idx_ty) = method_raw.strip_prefix("get::<").and_then(|s| s.strip_suffix('>')) {
                if idx_ty.trim() != "usize" {
                    return None;
                }
            }
            Some((2, pt))
        }
        _ => None,
    }
}

/// Recognize `<&[T] as PartialEq>::{eq, ne}`, `<[T] as PartialEq>::{eq, ne}`, and
/// `[core::|std::]slice::<impl [T]>::{starts_with, ends_with}` for integer/bool slices.
/// Mode: `0 = eq`, `1 = ne`, `2 = starts_with`, `3 = ends_with`.
fn parse_builtin_slice_eq_callee(callee: &str) -> Option<(u8, PointeeTy)> {
    let c = callee.trim();
    // Form 1: `[core::|std::]slice::<impl [T]>::{starts_with, ends_with}`
    if let Some(impl_pos) = c.find("<impl ") {
        let before = c[..impl_pos].trim();
        if before == "slice::"
            || before.ends_with("::slice::")
            || before == "core::slice::"
            || before == "std::slice::"
        {
            let after_impl = &c[impl_pos + 6..];
            if let Some(end_ty) = after_impl.find(">::") {
                let ty_str = after_impl[..end_ty].trim();
                let method = after_impl[end_ty + 3..].trim();
                if let Some(elem) = ty_str.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
                    let pt = PointeeTy::parse(elem.trim())?;
                    if !matches!(pt, PointeeTy::Unit | PointeeTy::F32 | PointeeTy::F64) {
                        return match method {
                            "starts_with" => Some((2, pt)),
                            "ends_with" => Some((3, pt)),
                            _ => None,
                        };
                    }
                }
            }
        }
    }
    // Form 2: `<&[T] as PartialEq>::{eq, ne}`
    let rest = c.strip_prefix('<')?;
    let as_pos = rest.find(" as ")?;
    let ty_str = rest[..as_pos].trim();
    let after_as = &rest[as_pos + 4..];
    let close_pos = after_as.rfind(">::")?;
    let trait_part = after_as[..close_pos].trim();
    let method = after_as[close_pos + 3..].trim();
    let trait_base = trait_part.split('<').next().unwrap_or(trait_part).trim();
    if trait_base != "PartialEq" && !trait_base.ends_with("::PartialEq") {
        return None;
    }
    let slice_inner = ty_str
        .strip_prefix("&mut ")
        .or_else(|| ty_str.strip_prefix('&'))
        .unwrap_or(ty_str)
        .trim();
    let elem = slice_inner.strip_prefix('[')?.strip_suffix(']')?.trim();
    let pt = PointeeTy::parse(elem)?;
    if matches!(pt, PointeeTy::Unit | PointeeTy::F32 | PointeeTy::F64) {
        return None;
    }
    match method {
        "eq" => Some((0, pt)),
        "ne" => Some((1, pt)),
        _ => None,
    }
}

/// Recognize `<T as PartialEq>::eq` / `ne` for scalar types.
fn parse_builtin_scalar_eq_callee(callee: &str) -> Option<(bool, ScalarTy)> {
    let c = callee.trim();
    let rest = c.strip_prefix('<')?;
    let as_pos = rest.find(" as ")?;
    let ty_str = rest[..as_pos].trim();
    let after_as = &rest[as_pos + 4..];
    let close_pos = after_as.find(">::")?;
    let trait_part = after_as[..close_pos].trim();
    let method = after_as[close_pos + 3..].trim();
    if !(trait_part == "PartialEq" || trait_part.ends_with("::PartialEq")) {
        return None;
    }
    let ty = ScalarTy::parse(ty_str).filter(|t| t.is_int() || *t == ScalarTy::Bool)?;
    match method {
        "eq" => Some((true, ty)),
        "ne" => Some((false, ty)),
        _ => None,
    }
}

/// Recognize raw pointer arithmetic, cast, and read/write calls emitted by `rustc --emit=mir`:
/// - `std::ptr::const_ptr::<impl *const T>::{add,sub,offset,wrapping_add,wrapping_sub,wrapping_offset,byte_add,byte_sub,cast::<U>,cast_mut,cast_const,read,read_unaligned}`
/// - `core::ptr::mut_ptr::<impl *mut T>::{add,sub,...,write,write_unaligned}`
fn parse_builtin_ptr_callee(callee: &str) -> Option<(BuiltinPtrOp, PointeeTy)> {
    let c = callee.trim();
    if let Some(impl_pos) = c.find("<impl ") {
        let after_impl = &c[impl_pos + 6..];
        if let Some(end_ty) = after_impl.find(">::") {
            let ty_str = after_impl[..end_ty].trim();
            let method_raw = after_impl[end_ty + 3..].trim();
            let ScalarTy::Ptr(pt) = ScalarTy::parse(ty_str)? else {
                return None;
            };
            let method = method_raw.split("::<").next().unwrap_or(method_raw).trim();
            let op = match method {
                "add" | "wrapping_add" | "offset" | "wrapping_offset" => BuiltinPtrOp::Add,
                "sub" | "wrapping_sub" => BuiltinPtrOp::Sub,
                "byte_add" | "wrapping_byte_add" | "byte_offset" | "wrapping_byte_offset" => {
                    BuiltinPtrOp::ByteAdd
                }
                "byte_sub" | "wrapping_byte_sub" => BuiltinPtrOp::ByteSub,
                "cast" | "cast_const" | "cast_mut" => BuiltinPtrOp::Cast,
                "read" | "read_unaligned" | "read_volatile" if pt != PointeeTy::Unit => {
                    BuiltinPtrOp::Read
                }
                "write" | "write_unaligned" | "write_volatile" if pt != PointeeTy::Unit => {
                    BuiltinPtrOp::Write
                }
                "copy_to_nonoverlapping" if pt != PointeeTy::Unit => {
                    BuiltinPtrOp::CopyNonOverlapping
                }
                "copy_from_nonoverlapping" if pt != PointeeTy::Unit => {
                    BuiltinPtrOp::CopyFromNonOverlapping
                }
                "write_bytes" if pt != PointeeTy::Unit => BuiltinPtrOp::WriteBytes,
                _ => return None,
            };
            return Some((op, pt));
        }
    }
    // Free-function forms: `read_volatile::<u32>`, `core::ptr::read_volatile::<u32>`,
    // `write_volatile::<u32>`, `std::ptr::read::<u16>`, `volatile_load::<u32>`, etc.
    let base = c.rsplit("::").find(|seg| !seg.starts_with('<')).unwrap_or(c);
    if let Some(turbo_pos) = c.find("::<") {
        let before = &c[..turbo_pos];
        let fn_name = before.rsplit("::").next().unwrap_or(before).trim();
        let after = &c[turbo_pos + 3..];
        let end_ty = after.find('>')?;
        let ty_str = after[..end_ty].trim();
        let pt = match ty_str {
            "u8" => PointeeTy::U8,
            "i8" => PointeeTy::I8,
            "bool" => PointeeTy::Bool,
            "u16" => PointeeTy::U16,
            "i16" => PointeeTy::I16,
            "u32" => PointeeTy::U32,
            "i32" => PointeeTy::I32,
            "u64" => PointeeTy::U64,
            "i64" => PointeeTy::I64,
            "f32" => PointeeTy::F32,
            "f64" => PointeeTy::F64,
            _ => return None,
        };
        let op = match fn_name {
            "read" | "read_unaligned" | "read_volatile" | "volatile_load" => BuiltinPtrOp::Read,
            "write" | "write_unaligned" | "write_volatile" | "volatile_store" => {
                BuiltinPtrOp::Write
            }
            "copy_nonoverlapping" => BuiltinPtrOp::CopyNonOverlapping,
            "write_bytes" => BuiltinPtrOp::WriteBytes,
            _ => return None,
        };
        let _ = base;
        return Some((op, pt));
    }
    None
}

/// Recognize common Rust integer/Ord method calls emitted in `rustc --emit=mir`:
/// - `core::num::<impl T>::wrapping_{add,sub,mul,neg,shl,shr}`
/// - `core::num::<impl T>::rotate_{left,right}`
/// - `core::num::<impl T>::saturating_{add,sub}`
/// - `<T as Ord>::{min,max}`, `std::cmp::{min,max}::<T>`, `core::cmp::{min,max}::<T>`
fn parse_builtin_int_callee(callee: &str, fallback_ty: Option<ScalarTy>) -> Option<(BuiltinIntOp, ScalarTy)> {
    let c = callee.trim();

    // Form 1: `core::num::<impl T>::method` or `std::num::<impl T>::method`
    if let Some(impl_pos) = c.find("<impl ") {
        let after_impl = &c[impl_pos + 6..];
        if let Some(end_ty) = after_impl.find(">::") {
            let ty_str = after_impl[..end_ty].trim();
            let method = after_impl[end_ty + 3..].trim();
            let ty = ScalarTy::parse(ty_str).filter(|t| t.is_int())?;
            let op = match method {
                "wrapping_add" => BuiltinIntOp::WrappingAdd,
                "wrapping_sub" => BuiltinIntOp::WrappingSub,
                "wrapping_mul" => BuiltinIntOp::WrappingMul,
                "wrapping_neg" => BuiltinIntOp::WrappingNeg,
                "wrapping_shl" => BuiltinIntOp::WrappingShl,
                "wrapping_shr" => BuiltinIntOp::WrappingShr,
                "rotate_left" => BuiltinIntOp::RotateLeft,
                "rotate_right" => BuiltinIntOp::RotateRight,
                "saturating_add" => BuiltinIntOp::SaturatingAdd,
                "saturating_sub" => BuiltinIntOp::SaturatingSub,
                "abs" | "wrapping_abs" if !ty.is_unsigned_int() => BuiltinIntOp::Abs,
                "unsigned_abs" if !ty.is_unsigned_int() => BuiltinIntOp::UnsignedAbs,
                "abs_diff" => BuiltinIntOp::AbsDiff,
                "midpoint" => BuiltinIntOp::Midpoint,
                "ilog2" if ty.is_unsigned_int() => BuiltinIntOp::Ilog2,
                "isqrt" if ty.is_unsigned_int() => BuiltinIntOp::Isqrt,
                "count_ones" => BuiltinIntOp::CountOnes,
                "count_zeros" => BuiltinIntOp::CountZeros,
                "leading_zeros" => BuiltinIntOp::LeadingZeros,
                "trailing_zeros" => BuiltinIntOp::TrailingZeros,
                "leading_ones" => BuiltinIntOp::LeadingOnes,
                "trailing_ones" => BuiltinIntOp::TrailingOnes,
                "is_power_of_two" if ty.is_unsigned_int() => BuiltinIntOp::IsPowerOfTwo,
                "next_power_of_two" if ty.is_unsigned_int() => BuiltinIntOp::NextPowerOfTwo,
                "div_ceil" if ty.is_unsigned_int() => BuiltinIntOp::DivCeil,
                "swap_bytes" | "to_be" | "from_be" => BuiltinIntOp::SwapBytes,
                "to_le" | "from_le" => BuiltinIntOp::ToLe,
                "is_ascii" if matches!(ty, ScalarTy::U8 | ScalarTy::U32) => BuiltinIntOp::IsAscii,
                "is_ascii_alphabetic" if matches!(ty, ScalarTy::U8 | ScalarTy::U32) => {
                    BuiltinIntOp::IsAsciiAlphabetic
                }
                "is_ascii_uppercase" if matches!(ty, ScalarTy::U8 | ScalarTy::U32) => {
                    BuiltinIntOp::IsAsciiUppercase
                }
                "is_ascii_lowercase" if matches!(ty, ScalarTy::U8 | ScalarTy::U32) => {
                    BuiltinIntOp::IsAsciiLowercase
                }
                "is_ascii_alphanumeric" if matches!(ty, ScalarTy::U8 | ScalarTy::U32) => {
                    BuiltinIntOp::IsAsciiAlphanumeric
                }
                "is_ascii_digit" if matches!(ty, ScalarTy::U8 | ScalarTy::U32) => {
                    BuiltinIntOp::IsAsciiDigit
                }
                "is_ascii_hexdigit" if matches!(ty, ScalarTy::U8 | ScalarTy::U32) => {
                    BuiltinIntOp::IsAsciiHexdigit
                }
                "is_ascii_whitespace" if matches!(ty, ScalarTy::U8 | ScalarTy::U32) => {
                    BuiltinIntOp::IsAsciiWhitespace
                }
                "is_ascii_control" if matches!(ty, ScalarTy::U8 | ScalarTy::U32) => {
                    BuiltinIntOp::IsAsciiControl
                }
                "is_ascii_graphic" if matches!(ty, ScalarTy::U8 | ScalarTy::U32) => {
                    BuiltinIntOp::IsAsciiGraphic
                }
                "is_ascii_punctuation" if matches!(ty, ScalarTy::U8 | ScalarTy::U32) => {
                    BuiltinIntOp::IsAsciiPunctuation
                }
                "to_ascii_lowercase" if matches!(ty, ScalarTy::U8 | ScalarTy::U32) => {
                    BuiltinIntOp::ToAsciiLowercase
                }
                "to_ascii_uppercase" if matches!(ty, ScalarTy::U8 | ScalarTy::U32) => {
                    BuiltinIntOp::ToAsciiUppercase
                }
                _ => return None,
            };
            return Some((op, ty));
        }
    }

    // Form 2: `<T as Ord>::min` / `<T as core::cmp::Ord>::max` / `<T as Ord>::clamp`
    if let Some(rest) = c.strip_prefix('<') {
        if let Some(as_pos) = rest.find(" as ") {
            let ty_str = rest[..as_pos].trim();
            let after_as = &rest[as_pos + 4..];
            if let Some(close_pos) = after_as.find(">::") {
                let trait_part = after_as[..close_pos].trim();
                let method = after_as[close_pos + 3..].trim();
                if trait_part == "Ord" || trait_part.ends_with("::Ord") {
                    let ty = ScalarTy::parse(ty_str)
                        .filter(|t| t.is_int() || *t == ScalarTy::Bool)?;
                    let op = match method {
                        "min" => BuiltinIntOp::Min,
                        "max" => BuiltinIntOp::Max,
                        "clamp" => BuiltinIntOp::Clamp,
                        "cmp" => BuiltinIntOp::OrdCmp,
                        _ => return None,
                    };
                    return Some((op, ty));
                }
            }
        }
    }

    // Form 3: `std::cmp::min::<T>` / `core::cmp::max::<T>` / `core::cmp::Ord::clamp::<T>`
    for (prefix, op) in [
        ("std::cmp::min", BuiltinIntOp::Min),
        ("core::cmp::min", BuiltinIntOp::Min),
        ("std::cmp::Ord::min", BuiltinIntOp::Min),
        ("core::cmp::Ord::min", BuiltinIntOp::Min),
        ("std::cmp::max", BuiltinIntOp::Max),
        ("core::cmp::max", BuiltinIntOp::Max),
        ("std::cmp::Ord::max", BuiltinIntOp::Max),
        ("core::cmp::Ord::max", BuiltinIntOp::Max),
        ("std::cmp::Ord::clamp", BuiltinIntOp::Clamp),
        ("core::cmp::Ord::clamp", BuiltinIntOp::Clamp),
        ("std::cmp::Ord::cmp", BuiltinIntOp::OrdCmp),
        ("core::cmp::Ord::cmp", BuiltinIntOp::OrdCmp),
    ] {
        if let Some(tail) = c.strip_prefix(prefix) {
            if tail.is_empty() {
                let ty = fallback_ty.filter(|t| t.is_int() || *t == ScalarTy::Bool)?;
                return Some((op, ty));
            }
            if let Some(ty_str) = tail.strip_prefix("::<").and_then(|s| s.strip_suffix('>')) {
                let ty = ScalarTy::parse(ty_str)
                    .filter(|t| t.is_int() || *t == ScalarTy::Bool)?;
                return Some((op, ty));
            }
        }
    }

    None
}

#[derive(Debug)]
struct ParsedFnRaw {
    name: String,
    params: Vec<(u32, ParamTy)>, // (local_index, param_type)
    ret_ty: ScalarTy,
    body: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClosureRetTy {
    Scalar(ScalarTy),
    Option(ScalarTy),
    Result(ScalarTy, ScalarTy),
}

#[derive(Debug)]
struct ParsedClosureRaw {
    key: String,
    arg_param: Option<(u32, ParamTy)>,
    ret_ty: ClosureRetTy,
    body: String,
}

/// Extract `{closure@...}` from a closure self-parameter type (`{closure@...}`, `&{closure@...}`, `&mut {closure@...}`).
fn extract_closure_type_key(raw: &str) -> Option<&str> {
    let mut t = raw.trim();
    if let Some(rest) = t.strip_prefix('&') {
        t = rest.trim_start();
        if t.starts_with('\'') {
            let ws = t.find(char::is_whitespace)?;
            t = t[ws..].trim_start();
        }
        if let Some(after_mut) = t.strip_prefix("mut ") {
            t = after_mut.trim_start();
        }
    }
    if t.starts_with("{closure@") && t.ends_with('}') {
        Some(t)
    } else {
        None
    }
}

/// Parse a closure MIR signature like `(_1: {closure@...}, _2: NonZero<u64>) -> u64`
/// or `(_1: &{closure@...}) -> i64` or `(_1: {closure@...}, _2: i64) -> Option<i64>`.
fn parse_closure_signature(
    params_inner: &str,
    ret_part: &str,
) -> Result<(String, Option<(u32, ParamTy)>, ClosureRetTy), String> {
    let inner = params_inner.trim();
    let parts = split_top_level_commas(inner);
    if parts.is_empty() || parts.len() > 2 {
        return Err("closure must have 1 or 2 params".into());
    }
    let p0 = parts[0].trim();
    let colon0 = p0.find(':').ok_or_else(|| "malformed closure self param".to_string())?;
    let lhs0 = p0[..colon0].trim();
    let rhs0 = p0[colon0 + 1..].trim();
    if parse_local_index(lhs0) != Some(1) {
        return Err("closure self param must be _1".into());
    }
    let key = extract_closure_type_key(rhs0)
        .ok_or_else(|| format!("not a closure self type '{rhs0}'"))?
        .to_string();

    let arg_param = if parts.len() == 2 {
        let p1 = parts[1].trim();
        let colon1 = p1.find(':').ok_or_else(|| "malformed closure arg param".to_string())?;
        let lhs1 = p1[..colon1].trim();
        let rhs1 = p1[colon1 + 1..].trim();
        let idx = parse_local_index(lhs1)
            .ok_or_else(|| format!("expected local `_N` in closure param '{p1}'"))?;
        let pty = ParamTy::parse(rhs1)
            .ok_or_else(|| format!("unsupported closure param type '{rhs1}'"))?;
        if pty.abi_reg_count() > 2 {
            return Err(format!("closure param type '{rhs1}' exceeds 2 regs"));
        }
        Some((idx, pty))
    } else {
        None
    };

    let ret_trim = ret_part.trim();
    let ret_ty = if ret_trim.is_empty() {
        ClosureRetTy::Scalar(ScalarTy::Unit)
    } else if let Some(arrow) = ret_trim.find("->") {
        let after = ret_trim[arrow + 2..].trim();
        let ty_str = after.split("where").next().unwrap_or(after).trim();
        if let Some(inner) = parse_option_type(ty_str) {
            ClosureRetTy::Option(inner)
        } else if let Some((ok_ty, err_ty)) = parse_result_type(ty_str) {
            ClosureRetTy::Result(ok_ty, err_ty)
        } else {
            let ty = ScalarTy::parse(ty_str)
                .ok_or_else(|| format!("unsupported closure return type '{ty_str}'"))?;
            if matches!(ty, ScalarTy::Slice(_) | ScalarTy::EnumTag) {
                return Err(format!("unsupported closure return type '{ty_str}'"));
            }
            ClosureRetTy::Scalar(ty)
        }
    } else {
        ClosureRetTy::Scalar(ScalarTy::Unit)
    };

    Ok((key, arg_param, ret_ty))
}

/// Strip `// ...` line comments outside of string literals.
fn strip_line_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_str = false;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
        } else {
            if b == b'"' {
                in_str = true;
            } else if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                return &line[..i];
            }
        }
        i += 1;
    }
    line
}

/// Check if `bytes[i]` starts a Rust character literal (e.g. `'a'`, `'\n'`, `'{'`, `'\x7f'`, `'\u{1234}'`)
/// rather than a lifetime like `'a` or `'_`. Returns the index of the closing `'` if so.
fn scan_char_literal(bytes: &[u8], i: usize) -> Option<usize> {
    if i >= bytes.len() || bytes[i] != b'\'' {
        return None;
    }
    if i + 1 >= bytes.len() {
        return None;
    }
    if bytes[i + 1] == b'\\' {
        // Escaped char literal: '\n', '\'', '\\', '\xNN', '\u{...}'
        let mut j = i + 2;
        if j >= bytes.len() {
            return None;
        }
        if bytes[j] == b'x' && j + 3 < bytes.len() && bytes[j + 3] == b'\'' {
            return Some(j + 3);
        }
        if bytes[j] == b'u' && j + 1 < bytes.len() && bytes[j + 1] == b'{' {
            j += 2;
            while j < bytes.len() && bytes[j] != b'}' && j - i < 16 {
                j += 1;
            }
            if j + 1 < bytes.len() && bytes[j] == b'}' && bytes[j + 1] == b'\'' {
                return Some(j + 1);
            }
            return None;
        }
        if j + 1 < bytes.len() && bytes[j + 1] == b'\'' {
            return Some(j + 1);
        }
        None
    } else if i + 2 < bytes.len() && bytes[i + 2] == b'\'' && bytes[i + 1] != b'\'' {
        Some(i + 2)
    } else {
        None
    }
}

/// Strip leading Rust function qualifiers (`pub`, `const`, `unsafe`, `extern "..."`)
/// and return the slice immediately following `fn `.
fn strip_fn_prefix(trimmed: &str) -> Option<&str> {
    let mut s = trimmed;
    loop {
        if let Some(rest) = s.strip_prefix("pub ") {
            s = rest.trim_start();
        } else if let Some(rest) = s.strip_prefix("pub(") {
            if let Some(rp) = rest.find(')') {
                s = rest[rp + 1..].trim_start();
            } else {
                return None;
            }
        } else if let Some(rest) = s.strip_prefix("const ") {
            s = rest.trim_start();
        } else if let Some(rest) = s.strip_prefix("unsafe ") {
            s = rest.trim_start();
        } else if let Some(rest) = s.strip_prefix("extern \"") {
            if let Some(q) = rest.find('"') {
                s = rest[q + 1..].trim_start();
            } else {
                return None;
            }
        } else {
            break;
        }
    }
    s.strip_prefix("fn ")
}

/// Extract all top-level `fn <name>(...) ... { ... }` blocks from `rustc --emit=mir` text.
/// Returns `(compatible_fns, closure_map, total_top_level_fns)`.
/// Functions with unsupported/non-scalar signatures are skipped cleanly without aborting.
fn extract_functions(text: &str) -> (Vec<ParsedFnRaw>, HashMap<String, ParsedClosureRaw>, usize) {
    let mut funcs = Vec::new();
    let mut closures: HashMap<String, ParsedClosureRaw> = HashMap::new();
    let mut total_fns = 0usize;
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut pos = 0usize;
    let mut prev_was_ctfe_marker = false;

    while pos < len {
        let line_start = pos;
        let mut line_end = pos;
        while line_end < len && bytes[line_end] != b'\n' {
            line_end += 1;
        }
        let line = &text[line_start..line_end];

        // Top-level MIR items in rustc output are never indented.
        let is_top_level = !line.starts_with(' ') && !line.starts_with('\t');
        let raw_trimmed = line.trim();
        if raw_trimmed == "// MIR FOR CTFE" {
            prev_was_ctfe_marker = true;
            pos = if line_end < len { line_end + 1 } else { len };
            continue;
        }
        let trimmed = strip_line_comment(line).trim();
        let is_ctfe = prev_was_ctfe_marker;
        if !trimmed.is_empty() {
            prev_was_ctfe_marker = false;
        }

        if is_top_level {
            if let Some(after_fn) = strip_fn_prefix(trimmed) {
                // Compute byte offset of `after_fn` inside `text`
                let after_fn_offset = (after_fn.as_ptr() as usize) - (text.as_ptr() as usize);

                // 1. Scan function name until parameter-list `(` at brace/angle/bracket depth 0.
                //    This handles `{closure#0}`, `<impl at ...>::method`, etc.
                let mut cur = after_fn_offset;
                let mut brace_d = 0i32;
                let mut angle_d = 0i32;
                let mut bracket_d = 0i32;
                let mut lparen_pos = None;
                while cur < len {
                    let b = bytes[cur];
                    if b == b'\n' && brace_d == 0 && angle_d == 0 && bracket_d == 0 {
                        break;
                    }
                    match b {
                        b'{' => brace_d += 1,
                        b'}' => brace_d -= 1,
                        b'<' => angle_d += 1,
                        b'>' => angle_d -= 1,
                        b'[' => bracket_d += 1,
                        b']' => bracket_d -= 1,
                        b'(' if brace_d == 0 && angle_d == 0 && bracket_d == 0 => {
                            lparen_pos = Some(cur);
                            break;
                        }
                        _ => {}
                    }
                    cur += 1;
                }

                if let Some(lp) = lparen_pos {
                    let raw_name = text[after_fn_offset..lp].trim();

                    // 2. Find matching `)` of parameter list
                    let mut pcur = lp;
                    let mut pdepth = 0i32;
                    let mut in_str = false;
                    let mut rparen_pos = None;
                    while pcur < len {
                        let b = bytes[pcur];
                        if in_str {
                            if b == b'\\' {
                                pcur += 2;
                                continue;
                            }
                            if b == b'"' {
                                in_str = false;
                            }
                        } else if b == b'"' {
                            in_str = true;
                        } else if b == b'/' && pcur + 1 < len && bytes[pcur + 1] == b'/' {
                            while pcur < len && bytes[pcur] != b'\n' {
                                pcur += 1;
                            }
                            continue;
                        } else if b == b'(' {
                            pdepth += 1;
                        } else if b == b')' {
                            pdepth -= 1;
                            if pdepth == 0 {
                                rparen_pos = Some(pcur);
                                break;
                            }
                        }
                        pcur += 1;
                    }

                    if let Some(rp) = rparen_pos {
                        // 3. Scan from after `)` to opening `{` of function body
                        let mut bcur = rp + 1;
                        let mut open_brace = None;
                        let mut hit_semi = false;
                        let mut in_s = false;
                        while bcur < len {
                            let b = bytes[bcur];
                            if in_s {
                                if b == b'\\' {
                                    bcur += 2;
                                    continue;
                                }
                                if b == b'"' {
                                    in_s = false;
                                }
                            } else if b == b'"' {
                                in_s = true;
                            } else if b == b'/' && bcur + 1 < len && bytes[bcur + 1] == b'/' {
                                while bcur < len && bytes[bcur] != b'\n' {
                                    bcur += 1;
                                }
                                continue;
                            } else if b == b'{' {
                                open_brace = Some(bcur);
                                break;
                            } else if b == b';' {
                                hit_semi = true;
                                break;
                            }
                            bcur += 1;
                        }

                        if !hit_semi {
                            if let Some(brace_start) = open_brace {
                                // 4. Match closing `}` of function body
                                let mut depth = 0i32;
                                let mut j = brace_start;
                                let mut in_str_body = false;
                                let mut brace_end = None;
                                while j < len {
                                    let b = bytes[j];
                                    if in_str_body {
                                        if b == b'\\' {
                                            j += 2;
                                            continue;
                                        }
                                        if b == b'"' {
                                            in_str_body = false;
                                        }
                                    } else if b == b'"' {
                                        in_str_body = true;
                                    } else if b == b'\'' {
                                        if let Some(end_c) = scan_char_literal(bytes, j) {
                                            j = end_c + 1;
                                            continue;
                                        }
                                    } else if b == b'/' && j + 1 < len && bytes[j + 1] == b'/' {
                                        while j < len && bytes[j] != b'\n' {
                                            j += 1;
                                        }
                                        continue;
                                    } else if b == b'{' {
                                        depth += 1;
                                    } else if b == b'}' {
                                        depth -= 1;
                                        if depth == 0 {
                                            brace_end = Some(j);
                                            break;
                                        }
                                    }
                                    j += 1;
                                }

                                if let Some(be) = brace_end {
                                    if !is_ctfe {
                                        total_fns += 1;
                                        let params_str = &text[lp + 1..rp];
                                        let ret_part = &text[rp + 1..brace_start];
                                        if !raw_name.is_empty() {
                                            if let Ok((params, ret_ty)) =
                                                parse_fn_signature(params_str, ret_part)
                                            {
                                                if params_fit_abi(&params) {
                                                    let body = text[brace_start + 1..be].to_string();
                                                    funcs.push(ParsedFnRaw {
                                                        name: raw_name.to_string(),
                                                        params,
                                                        ret_ty,
                                                        body,
                                                    });
                                                }
                                            } else if let Ok((key, arg_param, ret_ty)) =
                                                parse_closure_signature(params_str, ret_part)
                                            {
                                                let body = text[brace_start + 1..be].to_string();
                                                closures.insert(
                                                    key.clone(),
                                                    ParsedClosureRaw {
                                                        key,
                                                        arg_param,
                                                        ret_ty,
                                                        body,
                                                    },
                                                );
                                            }
                                        }
                                    }
                                    pos = be + 1;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
        }

        pos = if line_end < len { line_end + 1 } else { len };
    }

    (funcs, closures, total_fns)
}

fn params_fit_abi(params: &[(u32, ParamTy)]) -> bool {
    if !is_mcu_32bit_mode() {
        let total: usize = params.iter().map(|(_, ty)| ty.abi_reg_count()).sum();
        return total <= max_params_for_mode();
    }
    let mut int_slot = 0usize;
    let mut f32_slot = 0usize;
    for (_, pty) in params {
        match pty {
            ParamTy::Scalar(ScalarTy::F32) if is_hw_f32_mcu_mode() => {
                f32_slot += 1;
                if f32_slot > 16 {
                    return false;
                }
            }
            ParamTy::Scalar(sty) if sty.is_pair64_mcu() => {
                if is_thumb_mcu_mode() {
                    int_slot = (int_slot + 1) & !1;
                }
                int_slot += 2;
                if int_slot > 8 {
                    return false;
                }
            }
            other => {
                int_slot += other.abi_reg_count();
                if int_slot > 8 {
                    return false;
                }
            }
        }
    }
    true
}

/// Parse parameter locals + types (scalars, fat-pointer slices, small flat tuples)
/// and scalar return type from `(_1: &[u8], _2: u8)` and `-> usize`.
fn parse_fn_signature(
    params_inner: &str,
    ret_part: &str,
) -> Result<(Vec<(u32, ParamTy)>, ScalarTy), String> {
    let mut params = Vec::new();
    let inner = params_inner.trim();
    if !inner.is_empty() {
        for part in split_top_level_commas(inner) {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            let colon = p
                .find(':')
                .ok_or_else(|| format!("malformed MIR param '{p}'"))?;
            let lhs = p[..colon].trim();
            let rhs_ty = p[colon + 1..].trim();
            let idx = parse_local_index(lhs)
                .ok_or_else(|| format!("expected local `_N` in param '{p}'"))?;
            let ty = ParamTy::parse(rhs_ty)
                .ok_or_else(|| format!("unsupported param type '{rhs_ty}'"))?;
            params.push((idx, ty));
        }
    }

    let ret_trim = ret_part.trim();
    let ret_ty = if ret_trim.is_empty() {
        ScalarTy::Unit
    } else if let Some(arrow) = ret_trim.find("->") {
        let after = ret_trim[arrow + 2..].trim();
        // Strip optional `where ...` clause
        let ty_str = after.split("where").next().unwrap_or(after).trim();
        let ty = ScalarTy::parse(ty_str)
            .ok_or_else(|| format!("unsupported return type '{ty_str}'"))?;
        if matches!(ty, ScalarTy::Slice(_) | ScalarTy::EnumTag) {
            return Err(format!("unsupported multi-register return type '{ty_str}'"));
        }
        ty
    } else {
        ScalarTy::Unit
    };

    Ok((params, ret_ty))
}

/// Parse `_123` -> `Some(123)`.
fn parse_local_index(s: &str) -> Option<u32> {
    let s = s.trim();
    let rest = s.strip_prefix('_')?;
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    rest.parse::<u32>().ok()
}

/// Parse `bb12` -> `Some(12)`.
fn parse_bb_index(s: &str) -> Option<u32> {
    let s = s.trim();
    let rest = s.strip_prefix("bb")?;
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    rest.parse::<u32>().ok()
}

/// Parse a Rust character literal like `'a'`, `'\n'`, `'\x0b'`, `'\u{1f600}'`.
fn parse_char_literal(s: &str) -> Option<i64> {
    let inner = s.strip_prefix('\'')?.strip_suffix('\'')?;
    if let Some(esc) = inner.strip_prefix('\\') {
        match esc {
            "n" => Some(b'\n' as i64),
            "r" => Some(b'\r' as i64),
            "t" => Some(b'\t' as i64),
            "0" => Some(0),
            "\\" => Some(b'\\' as i64),
            "'" => Some(b'\'' as i64),
            "\"" => Some(b'"' as i64),
            _ => {
                if let Some(hex) = esc.strip_prefix('x') {
                    u32::from_str_radix(hex, 16).ok().map(|v| v as i64)
                } else if let Some(u) = esc.strip_prefix("u{").and_then(|x| x.strip_suffix('}')) {
                    u32::from_str_radix(u, 16).ok().map(|v| v as i64)
                } else {
                    None
                }
            }
        }
    } else {
        let mut chars = inner.chars();
        let ch = chars.next()?;
        if chars.next().is_none() {
            Some(ch as u32 as i64)
        } else {
            None
        }
    }
}

/// Check whether a MIR constant operand is an `f64` literal or named `f64` constant.
fn is_f64_const(s: &str) -> bool {
    let s = s.trim();
    let s = s.strip_prefix("const ").unwrap_or(s).trim();
    if matches!(
        s,
        "f64::INFINITY" | "f64::NEG_INFINITY" | "f64::NAN" | "f64::MIN" | "f64::MAX"
    ) {
        return true;
    }
    let is_radix = s.starts_with("0x")
        || s.starts_with("0X")
        || s.starts_with("-0x")
        || s.starts_with("-0X")
        || s.starts_with("0b")
        || s.starts_with("0B")
        || s.starts_with("0o")
        || s.starts_with("0O");
    !is_radix && s.ends_with("f64")
}

/// Check whether a MIR constant operand is an `f32` literal or named `f32` constant.
fn is_f32_const(s: &str) -> bool {
    let s = s.trim();
    let s = s.strip_prefix("const ").unwrap_or(s).trim();
    if matches!(
        s,
        "f32::INFINITY" | "f32::NEG_INFINITY" | "f32::NAN" | "f32::MIN" | "f32::MAX"
    ) {
        return true;
    }
    let is_radix = s.starts_with("0x")
        || s.starts_with("0X")
        || s.starts_with("-0x")
        || s.starts_with("-0X")
        || s.starts_with("0b")
        || s.starts_with("0B")
        || s.starts_with("0o")
        || s.starts_with("0O");
    !is_radix && s.ends_with("f32")
}

fn is_float_const(s: &str) -> bool {
    is_f64_const(s) || is_f32_const(s)
}

/// Parse an integer/bool/char/f64/named MIR constant like:
/// `const 42_i64`, `const -1_i64`, `const 0xff_u32`, `const true`, `const false`,
/// `const 0_usize`, `const i64::MIN`, `const 'a'`, `const 0.5f64`, `const ()`, or bare `42`.
fn parse_mir_const(s: &str) -> Result<i64, String> {
    let s = s.trim();
    let s = s.strip_prefix("const ").unwrap_or(s).trim();

    // `<T as std::mem::SizedTypeProperties>::SIZE` / `::ALIGN`
    if let Some(rest) = s.strip_prefix('<') {
        if let Some(as_pos) = rest.find(" as ") {
            let ty_str = rest[..as_pos].trim();
            let after_as = &rest[as_pos + 4..];
            if let Some(close_pos) = after_as.find(">::") {
                let trait_part = after_as[..close_pos].trim();
                let assoc = after_as[close_pos + 3..].trim();
                if trait_part.ends_with("SizedTypeProperties") {
                    if let Some(ty) = ScalarTy::parse(ty_str) {
                        if let Some((sz, align)) = ty.size_and_align() {
                            match assoc {
                                "SIZE" => return Ok(sz as i64),
                                "ALIGN" => return Ok(align as i64),
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
    }

    match s {
        "true" => return Ok(1),
        "false" => return Ok(0),
        "()" => return Ok(0),
        "Ordering::Less" | "core::cmp::Ordering::Less" | "std::cmp::Ordering::Less" => {
            return Ok(-1)
        }
        "Ordering::Equal" | "core::cmp::Ordering::Equal" | "std::cmp::Ordering::Equal" => {
            return Ok(0)
        }
        "Ordering::Greater" | "core::cmp::Ordering::Greater" | "std::cmp::Ordering::Greater" => {
            return Ok(1)
        }
        "f64::INFINITY" => return Ok(f64::INFINITY.to_bits() as i64),
        "f64::NEG_INFINITY" => return Ok(f64::NEG_INFINITY.to_bits() as i64),
        "f64::NAN" => return Ok(f64::NAN.to_bits() as i64),
        "f64::MIN" => return Ok(f64::MIN.to_bits() as i64),
        "f64::MAX" => return Ok(f64::MAX.to_bits() as i64),
        "f32::INFINITY" => {
            return Ok(if is_hw_f32_mcu_mode() {
                (f32::INFINITY.to_bits() as i32) as i64
            } else {
                (f32::INFINITY as f64).to_bits() as i64
            })
        }
        "f32::NEG_INFINITY" => {
            return Ok(if is_hw_f32_mcu_mode() {
                (f32::NEG_INFINITY.to_bits() as i32) as i64
            } else {
                (f32::NEG_INFINITY as f64).to_bits() as i64
            })
        }
        "f32::NAN" => {
            return Ok(if is_hw_f32_mcu_mode() {
                (f32::NAN.to_bits() as i32) as i64
            } else {
                (f32::NAN as f64).to_bits() as i64
            })
        }
        "f32::MIN" => {
            return Ok(if is_hw_f32_mcu_mode() {
                (f32::MIN.to_bits() as i32) as i64
            } else {
                (f32::MIN as f64).to_bits() as i64
            })
        }
        "f32::MAX" => {
            return Ok(if is_hw_f32_mcu_mode() {
                (f32::MAX.to_bits() as i32) as i64
            } else {
                (f32::MAX as f64).to_bits() as i64
            })
        }
        "i8::MIN" => return Ok(i8::MIN as i64),
        "i8::MAX" => return Ok(i8::MAX as i64),
        "u8::MIN" => return Ok(0),
        "u8::MAX" => return Ok(u8::MAX as i64),
        "i16::MIN" => return Ok(i16::MIN as i64),
        "i16::MAX" => return Ok(i16::MAX as i64),
        "u16::MIN" => return Ok(0),
        "u16::MAX" => return Ok(u16::MAX as i64),
        "i32::MIN" => return Ok(i32::MIN as i64),
        "i32::MAX" => return Ok(i32::MAX as i64),
        "u32::MIN" => return Ok(0),
        "u32::MAX" => return Ok(u32::MAX as i64),
        "i64::MIN" | "isize::MIN" => return Ok(i64::MIN),
        "i64::MAX" | "isize::MAX" => return Ok(i64::MAX),
        "u64::MIN" | "usize::MIN" => return Ok(0),
        "u64::MAX" | "usize::MAX" => return Ok(u64::MAX as i64),
        _ => {}
    }

    if is_f64_const(s) {
        let num_part = s.strip_suffix("f64").unwrap().trim_end_matches('_');
        let clean: String = num_part.chars().filter(|&c| c != '_').collect();
        return clean
            .parse::<f64>()
            .map(|v| v.to_bits() as i64)
            .map_err(|e| format!("invalid f64 MIR const '{s}': {e}"));
    }

    if is_f32_const(s) {
        let num_part = s.strip_suffix("f32").unwrap().trim_end_matches('_');
        let clean: String = num_part.chars().filter(|&c| c != '_').collect();
        return clean
            .parse::<f32>()
            .map(|v| {
                if is_hw_f32_mcu_mode() {
                    (v.to_bits() as i32) as i64
                } else {
                    (v as f64).to_bits() as i64
                }
            })
            .map_err(|e| format!("invalid f32 MIR const '{s}': {e}"));
    }

    if s.starts_with('\'') && s.ends_with('\'') {
        if let Some(v) = parse_char_literal(s) {
            return Ok(v);
        }
    }

    // Strip type suffix like `_i64`, `_u64`, `_i32`, `_u32`, `_isize`, `_usize`, `_i8`, `_u8`, `_i16`, `_u16`, `_i128`, `_u128`
    let num_part = if let Some(idx) = s.rfind('_') {
        let suffix = &s[idx + 1..];
        if matches!(
            suffix,
            "i8" | "i16"
                | "i32"
                | "i64"
                | "i128"
                | "isize"
                | "u8"
                | "u16"
                | "u32"
                | "u64"
                | "u128"
                | "usize"
        ) {
            &s[..idx]
        } else {
            s
        }
    } else {
        s
    };

    let clean: String = num_part.chars().filter(|&c| c != '_').collect();
    if let Some(hex) = clean.strip_prefix("0x").or_else(|| clean.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16)
            .map(|v| v as i64)
            .map_err(|e| format!("invalid hex MIR const '{s}': {e}"))
    } else if let Some(hex) = clean
        .strip_prefix("-0x")
        .or_else(|| clean.strip_prefix("-0X"))
    {
        u64::from_str_radix(hex, 16)
            .map(|v| (v as i64).wrapping_neg())
            .map_err(|e| format!("invalid hex MIR const '{s}': {e}"))
    } else if let Some(bin) = clean.strip_prefix("0b").or_else(|| clean.strip_prefix("0B")) {
        u64::from_str_radix(bin, 2)
            .map(|v| v as i64)
            .map_err(|e| format!("invalid bin MIR const '{s}': {e}"))
    } else if let Some(oct) = clean.strip_prefix("0o").or_else(|| clean.strip_prefix("0O")) {
        u64::from_str_radix(oct, 8)
            .map(|v| v as i64)
            .map_err(|e| format!("invalid oct MIR const '{s}': {e}"))
    } else if let Ok(v) = clean.parse::<i64>() {
        Ok(v)
    } else if let Ok(v) = clean.parse::<u64>() {
        Ok(v as i64)
    } else {
        Err(format!("unsupported MIR constant '{s}'"))
    }
}

/// Split top-level comma-separated arguments respecting `(...)`, `[...]`, `{...}`, `<...>`, and `"..."`.
fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let bytes = s.as_bytes();
    let mut depth = 0i32;
    let mut in_str = false;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
        } else {
            match b {
                b'"' => in_str = true,
                b'\'' => {
                    if let Some(end_c) = scan_char_literal(bytes, i) {
                        i = end_c + 1;
                        continue;
                    }
                }
                b'(' | b'[' | b'{' | b'<' => depth += 1,
                b')' | b']' | b'}' | b'>' => depth -= 1,
                b',' if depth == 0 => {
                    parts.push(s[start..i].trim());
                    start = i + 1;
                }
                _ => {}
            }
        }
        i += 1;
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

/// A scalar place or single-level SROA field projection, e.g. `_7`, `(_3.1: i64)`, `move (_10.0: i64)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PlaceRef {
    local: u32,
    field: Option<u32>,
    ty_hint: Option<ScalarTy>,
}

/// Extract an enum downcast field projection like `((_1 as Some).0: usize)` or `((_2 as Running).0: i64)`.
/// Maps variant field `k` (`0..MAX_SROA_FIELDS-1`) to SROA field `k + 1` (since field 0 is the discriminant tag).
fn extract_downcast_place(t: &str) -> Option<PlaceRef> {
    if !t.contains(" as ") || t.contains('*') || t.contains('[') {
        return None;
    }
    let mut inner = t.trim();
    // Split optional trailing `: Type` (finding the single `:`, not `::` in paths like `std::num::NonZero<u64>`)
    let mut ty_hint = None;
    let bytes = inner.as_bytes();
    let mut single_colon = None;
    for i in 0..bytes.len() {
        if bytes[i] == b':' {
            let prev_colon = i > 0 && bytes[i - 1] == b':';
            let next_colon = i + 1 < bytes.len() && bytes[i + 1] == b':';
            if !prev_colon && !next_colon {
                single_colon = Some(i);
                break;
            }
        }
    }
    if let Some(colon) = single_colon {
        let ty_part = inner[colon + 1..].trim();
        ty_hint = ScalarTy::parse(ty_part);
        inner = inner[..colon].trim();
    }
    if inner.contains('&') {
        return None;
    }
    // Expect `(_N as VariantName).<field_idx>`
    let dot = inner.rfind('.')?;
    let field_str = inner[dot + 1..].trim();
    if field_str.is_empty() || !field_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let field_idx = field_str.parse::<u32>().ok()?;
    let sroa_field = field_idx.checked_add(1)?;
    if sroa_field as usize >= MAX_SROA_FIELDS {
        return None;
    }
    let downcast = inner[..dot].trim();
    let downcast_inner = downcast.strip_prefix('(')?.strip_suffix(')')?.trim();
    let as_pos = downcast_inner.find(" as ")?;
    let loc_str = downcast_inner[..as_pos].trim();
    let variant = downcast_inner[as_pos + 4..].trim();
    if variant.is_empty()
        || !variant
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return None;
    }
    let local = parse_local_index(loc_str)?;
    Some(PlaceRef {
        local,
        field: Some(sroa_field),
        ty_hint,
    })
}

/// Extract a scalar local or SROA field projection (`_7`, `(_3.0: i64)`, `(_3.1: i64)`, `copy _2`,
/// or enum downcast `copy ((_1 as Some).0: usize)`).
/// Rejects dereferences (`*_1`), references (`&_1`), array indexing (`[i]`),
/// and nested projections (`_1.0.1`).
fn extract_place(s: &str) -> Option<PlaceRef> {
    let mut t = s.trim();
    if let Some(r) = t.strip_prefix("no_retag ") {
        t = r.trim();
    }
    if let Some(r) = t.strip_prefix("copy ") {
        t = r.trim();
    } else if let Some(r) = t.strip_prefix("move ") {
        t = r.trim();
    }
    // Unwrap outer parens: `(_10.0: i64)` -> `_10.0: i64`, `((_1 as Some).0: usize)` -> `(_1 as Some).0: usize`
    while t.starts_with('(') && t.ends_with(')') {
        let inner = &t[1..t.len() - 1];
        // Make sure outer parens are a matching pair (not `(a) + (b)` or tuple `(a, b)`)
        if inner.contains(',') {
            return None;
        }
        // Verify that the opening `(` at index 0 matches the closing `)` at the very end.
        let mut depth = 0i32;
        let mut matches_end = true;
        for (idx, b) in t.bytes().enumerate() {
            if b == b'(' {
                depth += 1;
            } else if b == b')' {
                depth -= 1;
                if depth == 0 && idx + 1 < t.len() {
                    matches_end = false;
                    break;
                }
            }
        }
        if !matches_end {
            break;
        }
        t = inner.trim();
    }
    if t.contains(" as ") {
        return extract_downcast_place(t);
    }
    // Reject dereferences, references, indexing
    if t.contains('*') || t.contains('&') || t.contains('[') {
        return None;
    }
    // Split optional type annotation `: i64`
    let mut ty_hint = None;
    if let Some(colon) = t.find(':') {
        let ty_part = t[colon + 1..].trim();
        ty_hint = ScalarTy::parse(ty_part);
        t = t[..colon].trim();
    }
    // Optional single-level field projection `.0`..`.3`
    let mut field = None;
    if let Some(dot) = t.find('.') {
        let field_str = t[dot + 1..].trim();
        if field_str.contains('.') || field_str.is_empty() || !field_str.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let idx = field_str.parse::<u32>().ok()?;
        if idx as usize >= MAX_SROA_FIELDS {
            return None;
        }
        field = Some(idx);
        t = t[..dot].trim();
    }
    let local = parse_local_index(t)?;
    Some(PlaceRef {
        local,
        field,
        ty_hint,
    })
}

/// Extract the base local `_N` from a simple scalar place expression without field projections
/// (or `.0` for checked-op value field).
fn extract_place_local(s: &str) -> Option<u32> {
    let p = extract_place(s)?;
    match p.field {
        None | Some(0) => Some(p.local),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SliceIndex {
    Local(u32),
    Const(i64),
}

/// Extract `(arr_local, index)` from a local fixed-size array element place like:
/// `copy _5[_9]`, `move _5[_9]`, `_3[_8]`, `_3[0]`.
fn extract_local_array_index(s: &str) -> Option<(u32, SliceIndex)> {
    let mut t = s.trim();
    if let Some(r) = t.strip_prefix("copy ") {
        t = r.trim();
    } else if let Some(r) = t.strip_prefix("move ") {
        t = r.trim();
    }
    if !t.ends_with(']') {
        return None;
    }
    let lb = t.rfind('[')?;
    let base_str = t[..lb].trim();
    let idx_str = t[lb + 1..t.len() - 1].trim();
    let arr_local = parse_local_index(base_str)?;
    if let Some(idx_local) = parse_local_index(idx_str) {
        return Some((arr_local, SliceIndex::Local(idx_local)));
    }
    if let Ok(c) = idx_str.parse::<i64>() {
        return Some((arr_local, SliceIndex::Const(c)));
    }
    None
}

/// Extract `(slice_local, index)` from a slice element place like:
/// `copy (*_1)[_10]`, `move (*_1)[_10]`, `(*_1)[_8]`, `copy (*_1)[0]`.
fn extract_slice_index(s: &str) -> Option<(u32, SliceIndex)> {
    let mut t = s.trim();
    if let Some(r) = t.strip_prefix("copy ") {
        t = r.trim();
    } else if let Some(r) = t.strip_prefix("move ") {
        t = r.trim();
    }
    if !t.ends_with(']') {
        return None;
    }
    let lb = t.rfind('[')?;
    let base_str = t[..lb].trim();
    let idx_str = t[lb + 1..t.len() - 1].trim();
    let slice_local = extract_deref_local(base_str)?;
    if let Some(idx_local) = parse_local_index(idx_str) {
        return Some((slice_local, SliceIndex::Local(idx_local)));
    }
    if let Ok(c) = idx_str.parse::<i64>() {
        return Some((slice_local, SliceIndex::Const(c)));
    }
    None
}

/// Extract the target local `_N` from a simple local reference Rvalue like `&_1` or `&mut _1`.
fn extract_local_ref(s: &str) -> Option<u32> {
    let mut t = s.trim();
    t = t.strip_prefix('&')?.trim_start();
    if let Some(rest) = t.strip_prefix("mut ") {
        t = rest.trim_start();
    }
    parse_local_index(t)
}

/// Well-known standard enum variant discriminants.
fn known_variant_discriminant(variant: &str) -> Option<i64> {
    match variant {
        "None" => Some(0),
        "Some" => Some(1),
        "Ok" => Some(0),
        "Err" => Some(1),
        "Ready" => Some(0),
        "Pending" => Some(1),
        "Continue" => Some(0),
        "Break" => Some(1),
        "Less" => Some(-1),
        "Equal" => Some(0),
        "Greater" => Some(1),
        _ => None,
    }
}

/// Parse an enum variant constructor RHS (no `->`):
/// - Payload variant: `Option::<usize>::Some(copy _2)`, `Result::<i64, i64>::Ok(move _6)`, `State::Running(move _8)`
/// - Unit variant: `Option::<usize>::None`, `Option::None`, `State::Idle`
/// Returns `(type_prefix, variant_name, payload_operands)`.
fn parse_enum_variant_rhs<'a>(rhs: &'a str) -> Option<(&'a str, &'a str, Vec<&'a str>)> {
    let t = rhs.trim();
    if t.is_empty()
        || t.starts_with("const ")
        || t.starts_with("copy ")
        || t.starts_with("move ")
        || t.starts_with('&')
        || t.starts_with('*')
        || t.starts_with('(')
        || t.contains("->")
    {
        return None;
    }
    // Payload variant: `Path::Variant(op0, ...)`
    if t.ends_with(')') {
        // Find opening `(` matching the final `)` at angle-bracket depth 0
        let bytes = t.as_bytes();
        let mut depth = 0i32;
        let mut lp = None;
        for (i, &b) in bytes.iter().enumerate() {
            match b {
                b'<' => depth += 1,
                b'>' => depth -= 1,
                b'(' if depth == 0 => {
                    lp = Some(i);
                    break;
                }
                _ => {}
            }
        }
        let lp = lp?;
        let path = t[..lp].trim();
        let sep = path.rfind("::")?;
        let type_prefix = path[..sep].trim();
        let variant = path[sep + 2..].trim();
        if type_prefix.is_empty()
            || variant.is_empty()
            || !variant
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            return None;
        }
        let body = t[lp + 1..t.len() - 1].trim();
        let ops = if body.is_empty() {
            Vec::new()
        } else {
            split_top_level_commas(body)
        };
        if ops.len() + 1 > MAX_SROA_FIELDS {
            return None;
        }
        return Some((type_prefix, variant, ops));
    }

    // Unit variant: `Path::Variant` (no whitespace, no parens/braces/brackets)
    if !t.contains(' ') && !t.contains('{') && !t.contains('[') {
        let sep = t.rfind("::")?;
        let type_prefix = t[..sep].trim();
        let variant = t[sep + 2..].trim();
        if type_prefix.is_empty()
            || variant.is_empty()
            || !variant
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            return None;
        }
        return Some((type_prefix, variant, Vec::new()));
    }

    None
}

/// Pre-scan a raw MIR function body to infer discriminant tags for user-defined enum variants
/// by matching `discriminant(_x)` + `switchInt(...) -> [k: bbTarget, ...]` with `((_x as Variant).0:`
/// inside `bbTarget`.
fn infer_enum_variant_tags(body: &str) -> HashMap<String, i64> {
    let mut tags: HashMap<String, i64> = HashMap::new();
    // Collect per-block lines
    let mut bb_lines: HashMap<u32, Vec<String>> = HashMap::new();
    let mut in_bb = false;
    let mut cur_bb = 0u32;
    let mut skip_cleanup = false;
    let mut seen_variants: Vec<(String, bool)> = Vec::new(); // (variant_name, has_payload)
    let mut seen_set: HashSet<String> = HashSet::new();

    for raw_line in body.lines() {
        let line = strip_line_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if !in_bb {
            if line.starts_with("bb") && line.ends_with('{') {
                let bb_tok: String = line
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric())
                    .collect();
                if let Some(bb) = parse_bb_index(&bb_tok) {
                    in_bb = true;
                    cur_bb = bb;
                    skip_cleanup = line.contains("(cleanup)");
                }
            }
        } else if line == "}" {
            in_bb = false;
            skip_cleanup = false;
        } else if !skip_cleanup {
            let clean = line.trim_end_matches(';').trim();
            if let Some(eq) = clean.find('=') {
                let rhs = clean[eq + 1..].trim();
                if let Some((_, variant, ops)) = parse_enum_variant_rhs(rhs) {
                    if known_variant_discriminant(variant).is_none()
                        && seen_set.insert(variant.to_string())
                    {
                        seen_variants.push((variant.to_string(), !ops.is_empty()));
                    }
                }
            }
            bb_lines.entry(cur_bb).or_default().push(clean.to_string());
        }
    }

    // Match `discriminant(_x)` -> `switchInt(...) -> [k: bbT, ...]` against `(_x as Variant)` in `bbT`
    let mut switch_arms_seen: Vec<i64> = Vec::new();
    for lines in bb_lines.values() {
        let mut disc_src: Option<(u32, u32)> = None; // (disc_local, enum_local)
        for line in lines {
            if let Some(eq) = line.find('=') {
                let lhs = line[..eq].trim();
                let rhs = line[eq + 1..].trim();
                if let Some(inner) = rhs
                    .strip_prefix("discriminant(")
                    .and_then(|r| r.strip_suffix(')'))
                {
                    if let (Some(dl), Some(el)) = (parse_local_index(lhs), extract_place_local(inner)) {
                        disc_src = Some((dl, el));
                    }
                }
            }
            if let Some(rest) = line.strip_prefix("switchInt(") {
                if let Some((dl, el)) = disc_src {
                    if let Some(arrow) = rest.find("->") {
                        let discr_str = rest[..arrow].trim().trim_end_matches(')').trim();
                        if extract_place_local(discr_str) == Some(dl) {
                            let targets = rest[arrow + 2..].trim();
                            if let Some(inner) =
                                targets.strip_prefix('[').and_then(|x| x.strip_suffix(']'))
                            {
                                let needle = format!("(_{el} as ");
                                for arm in split_top_level_commas(inner) {
                                    if let Some(colon) = arm.find(':') {
                                        let k = arm[..colon].trim();
                                        let v = arm[colon + 1..].trim();
                                        if k == "otherwise" {
                                            continue;
                                        }
                                        if let (Ok(val), Some(target_bb)) =
                                            (parse_mir_const(k), parse_bb_index(v))
                                        {
                                            if !switch_arms_seen.contains(&val) {
                                                switch_arms_seen.push(val);
                                            }
                                            if let Some(tlines) = bb_lines.get(&target_bb) {
                                                for tl in tlines {
                                                    if let Some(pos) = tl.find(&needle) {
                                                        let after = &tl[pos + needle.len()..];
                                                        if let Some(rp) = after.find(')') {
                                                            let vname = after[..rp].trim();
                                                            if !vname.is_empty() {
                                                                tags.insert(vname.to_string(), val);
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // If exactly 1 user variant remains untagged (e.g. unit variant `Idle` alongside `Running => 1`),
    // assign it the unused discriminant from `switchInt` (or `1 - other`).
    let untagged: Vec<String> = seen_variants
        .iter()
        .filter(|(v, _)| !tags.contains_key(v))
        .map(|(v, _)| v.clone())
        .collect();
    if untagged.len() == 1 {
        let used: HashSet<i64> = tags.values().copied().collect();
        if let Some(&unused_arm) = switch_arms_seen.iter().find(|v| !used.contains(v)) {
            tags.insert(untagged[0].clone(), unused_arm);
        } else if tags.len() == 1 {
            let only = *tags.values().next().unwrap();
            tags.insert(untagged[0].clone(), if only == 0 { 1 } else { 0 });
        }
    }

    tags
}

/// Extract the source slice local `_N` from a MIR slice reborrow Rvalue such as:
/// `&(*_1)`, `&mut (*_1)`, `&raw const (*_1)`, `&raw const (fake) (*_1)`, `&raw mut (*_1)`.
fn extract_slice_reborrow(s: &str) -> Option<u32> {
    let mut t = s.trim();
    t = t.strip_prefix('&')?.trim_start();
    if let Some(rest) = t.strip_prefix("raw ") {
        t = rest.trim_start();
    }
    if let Some(rest) = t.strip_prefix("const ") {
        t = rest.trim_start();
    } else if let Some(rest) = t.strip_prefix("mut ") {
        t = rest.trim_start();
    }
    if let Some(rest) = t.strip_prefix("(fake)") {
        t = rest.trim_start();
    }
    extract_deref_local(t)
}

/// Check if an aggregate constructor path matches the local's declared type name.
fn type_name_matches(ctor: &str, declared: &str) -> bool {
    let c = ctor.trim();
    let d = declared.trim();
    if c.is_empty() || d.is_empty() {
        return false;
    }
    if c == d {
        return true;
    }
    let c_base = c
        .split("::<")
        .next()
        .unwrap_or(c)
        .split('<')
        .next()
        .unwrap_or(c);
    let d_base = d
        .split("::<")
        .next()
        .unwrap_or(d)
        .split('<')
        .next()
        .unwrap_or(d);
    if c_base == d_base {
        return true;
    }
    let c_tail = c_base.rsplit("::").next().unwrap_or(c_base);
    let d_tail = d_base.rsplit("::").next().unwrap_or(d_base);
    c_tail == d_tail
}

/// Parse an SROA aggregate initialization RHS:
/// - Tuple: `(copy _1, copy _2)` or `(move _5, move _6, move _7)`
/// - Named struct: `Acc { sum: copy _2, xor: const 0_i64 }` or `std::ops::Range::<usize> { start: copy _2, end: copy _3 }`
/// - Tuple struct: `Pair(copy _1, copy _2)` (verified against `declared_raw_ty`)
/// Returns the field operand strings in field order `0..N` (`1 <= N <= MAX_SROA_FIELDS`).
fn parse_aggregate_rhs<'a>(rhs: &'a str, declared_raw_ty: Option<&str>) -> Option<Vec<&'a str>> {
    let t = rhs.trim();

    // 0. Fixed-size array literal `[op0, op1, ...]` or repeat literal `[op; N]`
    if t.starts_with('[') && t.ends_with(']') {
        let inner = t[1..t.len() - 1].trim();
        if inner.is_empty() {
            return None;
        }
        if let Some((val_str, count_str)) = inner.rsplit_once(';') {
            let n = count_str.trim().parse::<usize>().ok()?;
            let v = val_str.trim();
            if n == 0 || n > MAX_SROA_FIELDS || v.is_empty() {
                return None;
            }
            return Some(vec![v; n]);
        }
        let parts = split_top_level_commas(inner);
        if parts.is_empty() || parts.len() > MAX_SROA_FIELDS {
            return None;
        }
        return Some(parts);
    }

    // 1. Tuple literal `(op0, op1, ...)`
    if t.starts_with('(') && t.ends_with(')') {
        let inner = &t[1..t.len() - 1];
        if inner.trim().is_empty() {
            return None; // `()` is Unit
        }
        let parts = split_top_level_commas(inner);
        if parts.is_empty() || parts.len() > MAX_SROA_FIELDS {
            return None;
        }
        // Single-element tuple requires a trailing comma `(x,)` so we don't match parenthesized places
        if parts.len() == 1 && !inner.contains(',') {
            return None;
        }
        return Some(parts);
    }

    // 2. Named struct literal `StructName { f0: op0, f1: op1, ... }`
    if t.ends_with('}') {
        let lb = t.find('{')?;
        let name = t[..lb].trim();
        let name_base = name.split("::<").next().unwrap_or(name).trim();
        if name_base.is_empty()
            || !name_base
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b':')
        {
            return None;
        }
        if let Some(decl) = declared_raw_ty {
            if !type_name_matches(name, decl) {
                return None;
            }
        }
        let body = t[lb + 1..t.len() - 1].trim();
        if body.is_empty() {
            return None;
        }
        let parts = split_top_level_commas(body);
        if parts.is_empty() || parts.len() > MAX_SROA_FIELDS {
            return None;
        }
        let mut operands = Vec::with_capacity(parts.len());
        for part in parts {
            let colon = part.find(':')?;
            let field_name = part[..colon].trim();
            let op = part[colon + 1..].trim();
            if field_name.is_empty()
                || op.is_empty()
                || !field_name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_')
            {
                return None;
            }
            operands.push(op);
        }
        return Some(operands);
    }

    // 3. Tuple struct literal `Pair(op0, op1, ...)` — require declared type match so
    //    we never misparse unknown MIR Rvalues (`Repeat(...)`, `CopyForDeref(...)`, etc.).
    if t.ends_with(')') {
        let lp = t.find('(')?;
        let name = t[..lp].trim();
        let decl = declared_raw_ty?;
        if !type_name_matches(name, decl) {
            return None;
        }
        let body = t[lp + 1..t.len() - 1].trim();
        if body.is_empty() {
            return None;
        }
        let parts = split_top_level_commas(body);
        if parts.is_empty() || parts.len() > MAX_SROA_FIELDS {
            return None;
        }
        return Some(parts);
    }

    None
}

/// Find `" as "` at top-level (outside `(...)`, `<...>`, `[...]`), so Rvalues like
/// `Ne(const <u8 as std::mem::SizedTypeProperties>::SIZE, const 0_usize)` are not
/// mistaken for cast expressions.
fn find_top_level_as(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0i32;
    let mut i = 0usize;
    while i + 4 <= bytes.len() {
        match bytes[i] {
            b'(' | b'<' | b'[' => depth += 1,
            b')' | b'>' | b']' => depth -= 1,
            b' ' if depth == 0 && &bytes[i..i + 4] == b" as " => return Some(i),
            _ => {}
        }
        i += 1;
    }
    None
}

/// Extract the pointer local `_N` from a simple dereference place such as
/// `(*_9)`, `copy (*_9)`, `move (*_9)`, or `*_1`.
fn extract_deref_local(s: &str) -> Option<u32> {
    let mut t = s.trim();
    if let Some(r) = t.strip_prefix("copy ") {
        t = r.trim();
    } else if let Some(r) = t.strip_prefix("move ") {
        t = r.trim();
    }
    while t.starts_with('(') && t.ends_with(')') {
        t = t[1..t.len() - 1].trim();
    }
    let rest = t.strip_prefix('*')?.trim();
    parse_local_index(rest)
}

/// Fold a constant value through an integer cast `val as target_ty`.
fn fold_const_cast(val: i64, target_ty: ScalarTy) -> i64 {
    match target_ty {
        ScalarTy::Bool => if val != 0 { 1 } else { 0 },
        ScalarTy::U8 => val & 0xFF,
        ScalarTy::U16 => val & 0xFFFF,
        ScalarTy::U32 => val & 0xFFFF_FFFF,
        ScalarTy::I8 => (val as i8) as i64,
        ScalarTy::I16 => (val as i16) as i64,
        ScalarTy::I32 => (val as i32) as i64,
        ScalarTy::I64
        | ScalarTy::U64
        | ScalarTy::F32
        | ScalarTy::F64
        | ScalarTy::Ptr(_)
        | ScalarTy::Slice(_)
        | ScalarTy::Unit
        | ScalarTy::EnumTag => val,
    }
}

struct LoweredBlock {
    bb: u32,
    insts: Vec<MirInst>,
    /// `(inst_index_within_block, callee_name)`
    call_sites: Vec<(usize, String)>,
}

struct LoweredFn {
    name: String,
    param_count: u16,
    reg_count: u16,
    flags: u32,
    insts: Vec<MirInst>,
    /// `(inst_index_within_fn, callee_name)`
    call_sites: Vec<(usize, String)>,
}

/// Shift all register operands in a `MirInst` by `offset` (used when splicing an inlined closure).
fn remap_inst_regs(inst: &mut MirInst, offset: u16) {
    let op = inst.op;
    if op == MirOp::Nop as u16
        || op == MirOp::Label as u16
        || op == MirOp::Jmp as u16
        || op == MirOp::Fence as u16
    {
        return;
    }
    if op == MirOp::ConstI64 as u16
        || op == MirOp::Param as u16
        || op == MirOp::FParam32 as u16
        || op == MirOp::Call as u16
    {
        inst.dst = inst.dst.saturating_add(offset);
        return;
    }
    if op == MirOp::BrIfZero as u16
        || op == MirOp::Ret as u16
        || op == MirOp::FRet32 as u16
        || op == MirOp::Arg as u16
    {
        inst.lhs = inst.lhs.saturating_add(offset);
        return;
    }
    if op == MirOp::Ret2 as u16 {
        inst.lhs = inst.lhs.saturating_add(offset);
        inst.rhs = inst.rhs.saturating_add(offset);
        return;
    }
    if op == MirOp::Copy as u16
        || op == MirOp::Neg as u16
        || op == MirOp::I64ToF64 as u16
        || op == MirOp::F64ToI64 as u16
        || op == MirOp::I32ToF32 as u16
        || op == MirOp::F32ToI32 as u16
        || op == MirOp::Load8 as u16
        || op == MirOp::Load16 as u16
        || op == MirOp::Load32 as u16
        || op == MirOp::Rotr32 as u16
    {
        inst.dst = inst.dst.saturating_add(offset);
        inst.lhs = inst.lhs.saturating_add(offset);
        return;
    }
    if op == MirOp::Store8 as u16 || op == MirOp::Store16 as u16 || op == MirOp::Store32 as u16 {
        inst.lhs = inst.lhs.saturating_add(offset);
        inst.rhs = inst.rhs.saturating_add(offset);
        return;
    }
    // Binary ops (incl. FAdd32..FCmpLt32, MulHiU, BitClear), Load64, Store64, F64 ops: all three are registers.
    inst.dst = inst.dst.saturating_add(offset);
    inst.lhs = inst.lhs.saturating_add(offset);
    inst.rhs = inst.rhs.saturating_add(offset);
}

struct LoweredClosure {
    entry_bb: u32,
    arg_regs: Vec<u16>,
    arg_tys: Vec<ScalarTy>,
    ret_regs: Vec<u16>,
    ret_ty: ClosureRetTy,
    reg_count: u16,
    blocks: Vec<LoweredBlock>,
}

struct FnLowerer<'a> {
    closures: &'a HashMap<String, ParsedClosureRaw>,
    inline_depth: usize,
    next_synth_bb: u32,
    inlined_blocks: Vec<LoweredBlock>,
    local_to_reg: HashMap<u32, u16>,
    /// Upper 32-bit vreg for two-register `(lo, hi)` `u64`/`i64` locals on 32-bit MCU targets.
    local_hi: HashMap<u32, u16>,
    local_types: HashMap<u32, ScalarTy>,
    /// Raw declared type string per local (e.g. `"Acc"`, `"Pair"`, `"(i64, i64)"`) for SROA matching.
    local_raw_types: HashMap<u32, String>,
    /// Fat-pointer slice length vreg per slice local (its `ptr` vreg is `local_to_reg[local]`).
    slice_len_reg: HashMap<u32, u16>,
    /// SROA: maps `(local, field_idx)` -> dedicated scalar vreg (field 0 reuses `local_to_reg[local]`).
    sroa_field_regs: HashMap<(u32, u32), u16>,
    /// SROA: known scalar type per `(local, field_idx)`.
    sroa_field_types: HashMap<(u32, u32), ScalarTy>,
    /// SROA: known field count per aggregate local (`1..=MAX_SROA_FIELDS`).
    sroa_arity: HashMap<u32, u32>,
    /// Locals representing SROA-lowered `Option<T>`, `Result<T, E>`, or 2-variant scalar enums `(tag, payload)`.
    enum_sroa_locals: HashSet<u32>,
    /// Local reference aliases (`_r = &_x` -> `ref_alias[r] = x`) for scalar/enum `&self` method calls.
    ref_alias: HashMap<u32, u32>,
    /// Inferred discriminant tags for user-defined enum variants (e.g. `"Running" => 1`, `"Idle" => 0`).
    inferred_enum_tags: HashMap<String, i64>,
    enum_discriminant_locals: HashSet<u32>,
    /// Locals verified as single-field scalar newtype parameters via `(_loc.0: ScalarTy)`.
    newtype_field0_locals: HashSet<u32>,
    next_reg: u16,
    blocks: Vec<LoweredBlock>,
    cur_insts: Vec<MirInst>,
    cur_calls: Vec<(usize, String)>,
}

impl<'a> FnLowerer<'a> {
    fn new(closures: &'a HashMap<String, ParsedClosureRaw>, inline_depth: usize) -> Self {
        Self {
            closures,
            inline_depth,
            next_synth_bb: 100_000,
            inlined_blocks: Vec::new(),
            local_to_reg: HashMap::new(),
            local_hi: HashMap::new(),
            local_types: HashMap::new(),
            local_raw_types: HashMap::new(),
            slice_len_reg: HashMap::new(),
            sroa_field_regs: HashMap::new(),
            sroa_field_types: HashMap::new(),
            sroa_arity: HashMap::new(),
            enum_sroa_locals: HashSet::new(),
            ref_alias: HashMap::new(),
            inferred_enum_tags: HashMap::new(),
            enum_discriminant_locals: HashSet::new(),
            newtype_field0_locals: HashSet::new(),
            next_reg: 0,
            blocks: Vec::new(),
            cur_insts: Vec::new(),
            cur_calls: Vec::new(),
        }
    }

    fn emit_const(&mut self, val: i64) -> u16 {
        let r = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::ConstI64, r, 0, 0, val));
        r
    }

    /// Normalize a 64-bit register to the canonical representation of `ty`
    /// (zero-extended for unsigned narrow ints, sign-extended for signed narrow ints,
    /// `{0, 1}` for `Bool`).
    fn emit_normalize(&mut self, dst: u16, src: u16, ty: ScalarTy) {
        match ty {
            ScalarTy::Bool => {
                let zero = self.emit_const(0);
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpNe, dst, src, zero, 0));
            }
            ScalarTy::U8 => {
                let mask = self.emit_const(0xFF);
                self.cur_insts
                    .push(MirInst::new(MirOp::BitAnd, dst, src, mask, 0));
            }
            ScalarTy::U16 => {
                let mask = self.emit_const(0xFFFF);
                self.cur_insts
                    .push(MirInst::new(MirOp::BitAnd, dst, src, mask, 0));
            }
            ScalarTy::U32 => {
                if is_mcu_32bit_mode() {
                    if dst != src {
                        self.cur_insts
                            .push(MirInst::new(MirOp::Copy, dst, src, 0, 0));
                    }
                } else {
                    let mask = self.emit_const(0xFFFF_FFFF);
                    self.cur_insts
                        .push(MirInst::new(MirOp::BitAnd, dst, src, mask, 0));
                }
            }
            ScalarTy::I8 => {
                let sh_val = if is_mcu_32bit_mode() { 24 } else { 56 };
                let sh = self.emit_const(sh_val);
                let tmp = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Shl, tmp, src, sh, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Shr, dst, tmp, sh, 0));
            }
            ScalarTy::I16 => {
                let sh_val = if is_mcu_32bit_mode() { 16 } else { 48 };
                let sh = self.emit_const(sh_val);
                let tmp = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Shl, tmp, src, sh, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Shr, dst, tmp, sh, 0));
            }
            ScalarTy::I32 => {
                if is_mcu_32bit_mode() {
                    if dst != src {
                        self.cur_insts
                            .push(MirInst::new(MirOp::Copy, dst, src, 0, 0));
                    }
                } else {
                    let sh = self.emit_const(32);
                    let tmp = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::Shl, tmp, src, sh, 0));
                    self.cur_insts
                        .push(MirInst::new(MirOp::Shr, dst, tmp, sh, 0));
                }
            }
            ScalarTy::I64
            | ScalarTy::U64
            | ScalarTy::F32
            | ScalarTy::F64
            | ScalarTy::Ptr(_)
            | ScalarTy::Slice(_)
            | ScalarTy::Unit
            | ScalarTy::EnumTag => {
                if dst != src {
                    self.cur_insts
                        .push(MirInst::new(MirOp::Copy, dst, src, 0, 0));
                }
            }
        }
    }

    /// Branchless select: `dst = if cond != 0 { if_true } else { if_false }`, where `cond` is `0` or `1`.
    fn emit_select(&mut self, dst: u16, cond: u16, if_true: u16, if_false: u16) {
        let mask = self.alloc_tmp();
        let diff = self.alloc_tmp();
        let masked = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::Neg, mask, cond, 0, 0));
        self.cur_insts
            .push(MirInst::new(MirOp::BitXor, diff, if_true, if_false, 0));
        self.cur_insts
            .push(MirInst::new(MirOp::BitAnd, masked, diff, mask, 0));
        self.cur_insts
            .push(MirInst::new(MirOp::BitXor, dst, if_false, masked, 0));
    }

    /// Unsigned 64-bit less-than: `(a ^ i64::MIN) <s (b ^ i64::MIN)`.
    fn emit_ult64(&mut self, a: u16, b: u16) -> u16 {
        let sign = self.emit_const(i64::MIN);
        let ax = self.alloc_tmp();
        let bx = self.alloc_tmp();
        let res = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::BitXor, ax, a, sign, 0));
        self.cur_insts
            .push(MirInst::new(MirOp::BitXor, bx, b, sign, 0));
        self.cur_insts
            .push(MirInst::new(MirOp::CmpLt, res, ax, bx, 0));
        res
    }

    /// Exact branchless 64-bit logical right shift `val >>> (shift & 63)` using arithmetic `MirOp::Shr`.
    fn emit_lshr64(&mut self, dst: u16, val: u16, shift: u16) {
        let mask63 = self.emit_const(63);
        let s = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::BitAnd, s, shift, mask63, 0));
        let zero = self.emit_const(0);
        let is_zero = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::CmpEq, is_zero, s, zero, 0));
        let one = self.emit_const(1);
        let s_m1 = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::Sub, s_m1, s, one, 0));
        let half = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::Shr, half, val, one, 0));
        let clear_msb = self.emit_const(i64::MAX);
        let cleared = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::BitAnd, cleared, half, clear_msb, 0));
        let shifted = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::Shr, shifted, cleared, s_m1, 0));
        self.emit_select(dst, is_zero, val, shifted);
    }

    /// Logical right shift for unsigned integer types (`U8`/`U16`/`U32`/`U64`).
    fn emit_lshr(
        &mut self,
        dst: u16,
        val: u16,
        shift: u16,
        ty: ScalarTy,
        _const_shift: Option<i64>,
    ) {
        match ty {
            ScalarTy::U8 | ScalarTy::U16 | ScalarTy::U32 => {
                let clean = self.alloc_tmp();
                self.emit_normalize(clean, val, ty);
                self.cur_insts
                    .push(MirInst::new(MirOp::ShrU, dst, clean, shift, 0));
            }
            ScalarTy::U64 => {
                self.cur_insts
                    .push(MirInst::new(MirOp::ShrU, dst, val, shift, 0));
            }
            _ => {
                self.cur_insts
                    .push(MirInst::new(MirOp::Shr, dst, val, shift, 0));
            }
        }
    }

    /// Branchless 64-bit SWAR popcount of `val` (assuming upper bits above width are already cleared).
    fn emit_popcount64(&mut self, dst: u16, val: u16) {
        let one = self.emit_const(1);
        let two = self.emit_const(2);
        let four = self.emit_const(4);
        let s56 = self.emit_const(56);
        let m1 = self.emit_const(0x5555_5555_5555_5555_u64 as i64);
        let m2 = self.emit_const(0x3333_3333_3333_3333_u64 as i64);
        let m4 = self.emit_const(0x0F0F_0F0F_0F0F_0F0F_u64 as i64);
        let h01 = self.emit_const(0x0101_0101_0101_0101_u64 as i64);

        // x = x - ((x >>> 1) & m1)
        let r1 = self.alloc_tmp();
        self.emit_lshr(r1, val, one, ScalarTy::U64, Some(1));
        let t1 = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::BitAnd, t1, r1, m1, 0));
        let x1 = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::Sub, x1, val, t1, 0));

        // x = (x & m2) + ((x >>> 2) & m2)
        let a2 = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::BitAnd, a2, x1, m2, 0));
        let r2 = self.alloc_tmp();
        self.emit_lshr(r2, x1, two, ScalarTy::U64, Some(2));
        let b2 = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::BitAnd, b2, r2, m2, 0));
        let x2 = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::Add, x2, a2, b2, 0));

        // x = (x + (x >>> 4)) & m4
        let r4 = self.alloc_tmp();
        self.emit_lshr(r4, x2, four, ScalarTy::U64, Some(4));
        let s4 = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::Add, s4, x2, r4, 0));
        let x3 = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::BitAnd, x3, s4, m4, 0));

        // dst = (x * h01) >>> 56
        let prod = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::Mul, prod, x3, h01, 0));
        self.emit_lshr(dst, prod, s56, ScalarTy::U64, Some(56));
    }

    /// Zero-extend any integer `val` of type `ty` to its unsigned bit width (`u8`/`u16`/`u32`/`u64`).
    fn emit_zero_extend_width(&mut self, val: u16, ty: ScalarTy) -> u16 {
        match ty.bit_width().unwrap_or(64) {
            8 => {
                let r = self.alloc_tmp();
                self.emit_normalize(r, val, ScalarTy::U8);
                r
            }
            16 => {
                let r = self.alloc_tmp();
                self.emit_normalize(r, val, ScalarTy::U16);
                r
            }
            32 => {
                let r = self.alloc_tmp();
                self.emit_normalize(r, val, ScalarTy::U32);
                r
            }
            _ => val,
        }
    }

    /// Emit inclusive unsigned range check `lo <= x && x <= hi` (for small non-negative bounds like ASCII).
    fn emit_in_range(&mut self, x: u16, lo: i64, hi: i64) -> u16 {
        let c_lo = self.emit_const(lo);
        let c_hi = self.emit_const(hi);
        let ge = self.alloc_tmp();
        let le = self.alloc_tmp();
        let res = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::CmpGe, ge, x, c_lo, 0));
        self.cur_insts
            .push(MirInst::new(MirOp::CmpLe, le, x, c_hi, 0));
        self.cur_insts
            .push(MirInst::new(MirOp::BitAnd, res, ge, le, 0));
        res
    }

    /// Lower checked integer arithmetic (`checked_add`, `checked_sub`, `checked_mul`) into
    /// SROA `Option<T>` registers `(tag_reg, payload_reg)` (`tag = 1` for `Some`, `0` for `None`).
    fn emit_builtin_checked_op(
        &mut self,
        tag_reg: u16,
        payload_reg: u16,
        op: BuiltinCheckedOp,
        ty: ScalarTy,
        args: &[u16],
    ) -> Result<(), String> {
        if args.len() != 2 {
            return Err(format!("checked op expects 2 args, got {}", args.len()));
        }
        let a = args[0];
        let b = args[1];
        let zero = self.emit_const(0);

        let ovf = match op {
            BuiltinCheckedOp::CheckedAdd => {
                let sum = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Add, sum, a, b, 0));
                self.emit_normalize(payload_reg, sum, ty);
                match ty {
                    ScalarTy::U8 | ScalarTy::U16 | ScalarTy::U32 => {
                        let max_v = match ty {
                            ScalarTy::U8 => u8::MAX as i64,
                            ScalarTy::U16 => u16::MAX as i64,
                            _ => u32::MAX as i64,
                        };
                        let max_r = self.emit_const(max_v);
                        let c = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpGt, c, sum, max_r, 0));
                        c
                    }
                    ScalarTy::U64 => self.emit_ult64(sum, a),
                    ScalarTy::I8 | ScalarTy::I16 | ScalarTy::I32 => {
                        let (min_v, max_v) = match ty {
                            ScalarTy::I8 => (i8::MIN as i64, i8::MAX as i64),
                            ScalarTy::I16 => (i16::MIN as i64, i16::MAX as i64),
                            _ => (i32::MIN as i64, i32::MAX as i64),
                        };
                        let min_r = self.emit_const(min_v);
                        let max_r = self.emit_const(max_v);
                        let lo = self.alloc_tmp();
                        let hi = self.alloc_tmp();
                        let c = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpLt, lo, sum, min_r, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpGt, hi, sum, max_r, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitOr, c, lo, hi, 0));
                        c
                    }
                    ScalarTy::I64 => {
                        let x1 = self.alloc_tmp();
                        let x2 = self.alloc_tmp();
                        let bits = self.alloc_tmp();
                        let c = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitXor, x1, a, sum, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitXor, x2, b, sum, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitAnd, bits, x1, x2, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpLt, c, bits, zero, 0));
                        c
                    }
                    _ => return Err("unsupported type for checked_add".into()),
                }
            }
            BuiltinCheckedOp::CheckedSub => {
                let diff = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Sub, diff, a, b, 0));
                self.emit_normalize(payload_reg, diff, ty);
                match ty {
                    ScalarTy::U8 | ScalarTy::U16 | ScalarTy::U32 => {
                        let c = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpLt, c, diff, zero, 0));
                        c
                    }
                    ScalarTy::U64 => self.emit_ult64(a, b),
                    ScalarTy::I8 | ScalarTy::I16 | ScalarTy::I32 => {
                        let (min_v, max_v) = match ty {
                            ScalarTy::I8 => (i8::MIN as i64, i8::MAX as i64),
                            ScalarTy::I16 => (i16::MIN as i64, i16::MAX as i64),
                            _ => (i32::MIN as i64, i32::MAX as i64),
                        };
                        let min_r = self.emit_const(min_v);
                        let max_r = self.emit_const(max_v);
                        let lo = self.alloc_tmp();
                        let hi = self.alloc_tmp();
                        let c = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpLt, lo, diff, min_r, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpGt, hi, diff, max_r, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitOr, c, lo, hi, 0));
                        c
                    }
                    ScalarTy::I64 => {
                        let x1 = self.alloc_tmp();
                        let x2 = self.alloc_tmp();
                        let bits = self.alloc_tmp();
                        let c = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitXor, x1, a, b, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitXor, x2, a, diff, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitAnd, bits, x1, x2, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpLt, c, bits, zero, 0));
                        c
                    }
                    _ => return Err("unsupported type for checked_sub".into()),
                }
            }
            BuiltinCheckedOp::CheckedMul => {
                let prod = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Mul, prod, a, b, 0));
                self.emit_normalize(payload_reg, prod, ty);
                match ty {
                    ScalarTy::U8 | ScalarTy::U16 | ScalarTy::U32 => {
                        let max_v = match ty {
                            ScalarTy::U8 => u8::MAX as i64,
                            ScalarTy::U16 => u16::MAX as i64,
                            _ => u32::MAX as i64,
                        };
                        let max_r = self.emit_const(max_v);
                        self.emit_ult64(max_r, prod)
                    }
                    ScalarTy::I8 | ScalarTy::I16 | ScalarTy::I32 => {
                        let (min_v, max_v) = match ty {
                            ScalarTy::I8 => (i8::MIN as i64, i8::MAX as i64),
                            ScalarTy::I16 => (i16::MIN as i64, i16::MAX as i64),
                            _ => (i32::MIN as i64, i32::MAX as i64),
                        };
                        let min_r = self.emit_const(min_v);
                        let max_r = self.emit_const(max_v);
                        let lo = self.alloc_tmp();
                        let hi = self.alloc_tmp();
                        let c = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpLt, lo, prod, min_r, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpGt, hi, prod, max_r, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitOr, c, lo, hi, 0));
                        c
                    }
                    ScalarTy::I64 => {
                        // Branchless & trap-free exact i64 checked_mul:
                        // guard both a == 0 and a == -1 before idiv.
                        let one = self.emit_const(1);
                        let neg1 = self.emit_const(-1);
                        let min64 = self.emit_const(i64::MIN);
                        let a_zero = self.alloc_tmp();
                        let a_neg1 = self.alloc_tmp();
                        let b_min = self.alloc_tmp();
                        let neg1_ovf = self.alloc_tmp();
                        let skip_div = self.alloc_tmp();
                        let safe_a = self.alloc_tmp();
                        let quot = self.alloc_tmp();
                        let quot_ne_b = self.alloc_tmp();
                        let do_div = self.alloc_tmp();
                        let div_ovf = self.alloc_tmp();
                        let c = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpEq, a_zero, a, zero, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpEq, a_neg1, a, neg1, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpEq, b_min, b, min64, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitAnd, neg1_ovf, a_neg1, b_min, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitOr, skip_div, a_zero, a_neg1, 0));
                        self.emit_select(safe_a, skip_div, one, a);
                        self.cur_insts
                            .push(MirInst::new(MirOp::Div, quot, prod, safe_a, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpNe, quot_ne_b, quot, b, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpEq, do_div, skip_div, zero, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitAnd, div_ovf, do_div, quot_ne_b, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitOr, c, neg1_ovf, div_ovf, 0));
                        c
                    }
                    ScalarTy::U64 => {
                        // Branchless & division-free exact u64 checked_mul via 32-bit halves.
                        let s32 = self.emit_const(32);
                        let mask32 = self.emit_const(0xFFFF_FFFF);
                        let a_hi = self.alloc_tmp();
                        let b_hi = self.alloc_tmp();
                        let a_lo = self.alloc_tmp();
                        let b_lo = self.alloc_tmp();
                        self.emit_lshr(a_hi, a, s32, ScalarTy::U64, Some(32));
                        self.emit_lshr(b_hi, b, s32, ScalarTy::U64, Some(32));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitAnd, a_lo, a, mask32, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitAnd, b_lo, b, mask32, 0));

                        let a_hi_nz = self.alloc_tmp();
                        let b_hi_nz = self.alloc_tmp();
                        let both_hi = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpNe, a_hi_nz, a_hi, zero, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpNe, b_hi_nz, b_hi, zero, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitAnd, both_hi, a_hi_nz, b_hi_nz, 0));

                        let lo_prod = self.alloc_tmp();
                        let lo_carry = self.alloc_tmp();
                        let m1 = self.alloc_tmp();
                        let m2 = self.alloc_tmp();
                        let cross1 = self.alloc_tmp();
                        let cross = self.alloc_tmp();
                        let cross_hi = self.alloc_tmp();
                        let cross_ovf = self.alloc_tmp();
                        let c = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::Mul, lo_prod, a_lo, b_lo, 0));
                        self.emit_lshr(lo_carry, lo_prod, s32, ScalarTy::U64, Some(32));
                        self.cur_insts
                            .push(MirInst::new(MirOp::Mul, m1, a_hi, b_lo, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::Mul, m2, b_hi, a_lo, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::Add, cross1, m1, m2, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::Add, cross, cross1, lo_carry, 0));
                        self.emit_lshr(cross_hi, cross, s32, ScalarTy::U64, Some(32));
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpNe, cross_ovf, cross_hi, zero, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitOr, c, both_hi, cross_ovf, 0));
                        c
                    }
                    _ => return Err("unsupported type for checked_mul".into()),
                }
            }
            BuiltinCheckedOp::CheckedDiv | BuiltinCheckedOp::CheckedRem => {
                let na = self.alloc_tmp();
                let nb = self.alloc_tmp();
                self.emit_normalize(na, a, ty);
                self.emit_normalize(nb, b, ty);
                let b_zero = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, b_zero, nb, zero, 0));
                let ovf_c = if ty.is_unsigned_int() {
                    b_zero
                } else {
                    let min_v = match ty {
                        ScalarTy::I8 => i8::MIN as i64,
                        ScalarTy::I16 => i16::MIN as i64,
                        ScalarTy::I32 => i32::MIN as i64,
                        _ => i64::MIN,
                    };
                    let min_r = self.emit_const(min_v);
                    let neg1 = self.emit_const(-1);
                    let a_min = self.alloc_tmp();
                    let b_neg1 = self.alloc_tmp();
                    let min_ovf = self.alloc_tmp();
                    let c = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::CmpEq, a_min, na, min_r, 0));
                    self.cur_insts
                        .push(MirInst::new(MirOp::CmpEq, b_neg1, nb, neg1, 0));
                    self.cur_insts
                        .push(MirInst::new(MirOp::BitAnd, min_ovf, a_min, b_neg1, 0));
                    self.cur_insts
                        .push(MirInst::new(MirOp::BitOr, c, b_zero, min_ovf, 0));
                    c
                };
                let one = self.emit_const(1);
                let safe_b = self.alloc_tmp();
                self.emit_select(safe_b, ovf_c, one, nb);
                let mir_op = match (op, ty.is_unsigned_int()) {
                    (BuiltinCheckedOp::CheckedDiv, true) => MirOp::DivU,
                    (BuiltinCheckedOp::CheckedDiv, false) => MirOp::Div,
                    (BuiltinCheckedOp::CheckedRem, true) => MirOp::RemU,
                    _ => MirOp::Rem,
                };
                let raw = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(mir_op, raw, na, safe_b, 0));
                self.emit_normalize(payload_reg, raw, ty);
                ovf_c
            }
        };

        // tag = (ovf == 0) ? 1 (Some) : 0 (None)
        self.cur_insts
            .push(MirInst::new(MirOp::CmpEq, tag_reg, ovf, zero, 0));
        Ok(())
    }

    /// Lower enum-producing `Option`/`Result` combinators (`Option::ok_or`, `Option::or`,
    /// `Option::and`, `Result::ok`, `Result::err`) into SROA `(tag_reg, payload_reg)`.
    fn emit_builtin_option_enum_op(
        &mut self,
        tag_reg: u16,
        payload_reg: u16,
        op: BuiltinOptionOp,
        args: &[u16],
    ) -> Result<(), String> {
        let zero = self.emit_const(0);
        match op {
            BuiltinOptionOp::OptionOkOr => {
                // args = [opt_tag, opt_val, err_val] -> Result (tag=0 Ok, 1 Err)
                if args.len() != 3 {
                    return Err(format!("Option::ok_or expects 3 flat regs, got {}", args.len()));
                }
                let is_some = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpNe, is_some, args[0], zero, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, tag_reg, args[0], zero, 0));
                self.emit_select(payload_reg, is_some, args[1], args[2]);
            }
            BuiltinOptionOp::OptionOr => {
                // args = [a_tag, a_val, b_tag, b_val]
                if args.len() != 4 {
                    return Err(format!("Option::or expects 4 flat regs, got {}", args.len()));
                }
                let is_a_some = self.alloc_tmp();
                let is_b_some = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpNe, is_a_some, args[0], zero, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpNe, is_b_some, args[2], zero, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BitOr, tag_reg, is_a_some, is_b_some, 0));
                self.emit_select(payload_reg, is_a_some, args[1], args[3]);
            }
            BuiltinOptionOp::OptionAnd => {
                // args = [a_tag, a_val, b_tag, b_val]
                if args.len() != 4 {
                    return Err(format!("Option::and expects 4 flat regs, got {}", args.len()));
                }
                let is_a_some = self.alloc_tmp();
                let is_b_some = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpNe, is_a_some, args[0], zero, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpNe, is_b_some, args[2], zero, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BitAnd, tag_reg, is_a_some, is_b_some, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Copy, payload_reg, args[3], 0, 0));
            }
            BuiltinOptionOp::ResultOk => {
                // args = [res_tag, res_val] -> Option (tag=1 Some when res_tag==0)
                if args.len() != 2 {
                    return Err(format!("Result::ok expects 2 flat regs, got {}", args.len()));
                }
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, tag_reg, args[0], zero, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Copy, payload_reg, args[1], 0, 0));
            }
            BuiltinOptionOp::ResultErr => {
                // args = [res_tag, res_val] -> Option (tag=1 Some when res_tag!=0)
                if args.len() != 2 {
                    return Err(format!("Result::err expects 2 flat regs, got {}", args.len()));
                }
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpNe, tag_reg, args[0], zero, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Copy, payload_reg, args[1], 0, 0));
            }
            _ => return Err(format!("unexpected non-enum option op {op:?}")),
        }
        Ok(())
    }

    /// Lower `slice::{first, last, get::<usize>}` into SROA `Option<&T>` `(tag_reg, ptr_reg)`.
    /// `mode`: `0 = first`, `1 = last`, `2 = get`.
    fn emit_builtin_slice_opt_op(
        &mut self,
        tag_reg: u16,
        ptr_reg: u16,
        mode: u8,
        pt: PointeeTy,
        args: &[u16],
    ) -> Result<(), String> {
        let elem_sz = pt
            .byte_size()
            .ok_or_else(|| format!("unsized slice pointee {:?} in slice opt", pt))?;
        let zero = self.emit_const(0);
        match mode {
            0 => {
                // first(ptr, len)
                if args.len() != 2 {
                    return Err(format!("slice::first expects 2 flat regs, got {}", args.len()));
                }
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpNe, tag_reg, args[1], zero, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Copy, ptr_reg, args[0], 0, 0));
            }
            1 => {
                // last(ptr, len)
                if args.len() != 2 {
                    return Err(format!("slice::last expects 2 flat regs, got {}", args.len()));
                }
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpNe, tag_reg, args[1], zero, 0));
                let one = self.emit_const(1);
                let last_idx = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Sub, last_idx, args[1], one, 0));
                let off = if elem_sz == 1 {
                    last_idx
                } else {
                    let sh = self.emit_const(elem_sz.trailing_zeros() as i64);
                    let scaled = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::Shl, scaled, last_idx, sh, 0));
                    scaled
                };
                self.cur_insts
                    .push(MirInst::new(MirOp::Add, ptr_reg, args[0], off, 0));
            }
            2 => {
                // get(ptr, len, idx)
                if args.len() != 3 {
                    return Err(format!("slice::get expects 3 flat regs, got {}", args.len()));
                }
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpLtU, tag_reg, args[2], args[1], 0));
                let off = if elem_sz == 1 {
                    args[2]
                } else {
                    let sh = self.emit_const(elem_sz.trailing_zeros() as i64);
                    let scaled = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::Shl, scaled, args[2], sh, 0));
                    scaled
                };
                self.cur_insts
                    .push(MirInst::new(MirOp::Add, ptr_reg, args[0], off, 0));
            }
            _ => return Err(format!("unknown slice opt mode {mode}")),
        }
        Ok(())
    }

    /// Lower `<&[T] as PartialEq>::{eq, ne}` and `slice::{starts_with, ends_with}` into `dst`.
    /// `mode`: `0 = eq`, `1 = ne`, `2 = starts_with`, `3 = ends_with`.
    fn emit_builtin_slice_eq_op(
        &mut self,
        dst: u16,
        mode: u8,
        pt: PointeeTy,
        args: &[u16],
    ) -> Result<(), String> {
        if args.len() != 4 {
            return Err(format!("slice pred expects 4 flat regs, got {}", args.len()));
        }
        let (a_ptr, a_len, b_ptr, b_len) = (args[0], args[1], args[2], args[3]);
        let elem_sz = pt
            .byte_size()
            .ok_or_else(|| format!("unsized slice pointee {:?} in slice pred", pt))?;
        let res = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::ConstI64, res, 0, 0, 0));
        let lbl_hdr = self.alloc_synth_bb() as i64;
        let lbl_match = self.alloc_synth_bb() as i64;
        let lbl_done = self.alloc_synth_bb() as i64;
        let len_ok = self.alloc_tmp();
        let (cmp_len, base_a_ptr) = if mode <= 1 {
            // eq / ne: require a_len == b_len
            self.cur_insts
                .push(MirInst::new(MirOp::CmpEq, len_ok, a_len, b_len, 0));
            self.cur_insts
                .push(MirInst::new(MirOp::BrIfZero, 0, len_ok, 0, lbl_done));
            (a_len, a_ptr)
        } else {
            // starts_with / ends_with: require b_len <=u a_len
            self.cur_insts
                .push(MirInst::new(MirOp::CmpLeU, len_ok, b_len, a_len, 0));
            self.cur_insts
                .push(MirInst::new(MirOp::BrIfZero, 0, len_ok, 0, lbl_done));
            let base_ptr = if mode == 3 {
                let delta = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Sub, delta, a_len, b_len, 0));
                let byte_delta = if elem_sz == 1 {
                    delta
                } else {
                    let sh = self.emit_const(elem_sz.trailing_zeros() as i64);
                    let scaled = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::Shl, scaled, delta, sh, 0));
                    scaled
                };
                let shifted = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Add, shifted, a_ptr, byte_delta, 0));
                shifted
            } else {
                a_ptr
            };
            (b_len, base_ptr)
        };
        let i = self.alloc_tmp();
        self.cur_insts.push(MirInst::new(MirOp::ConstI64, i, 0, 0, 0));
        let one = self.emit_const(1);
        self.cur_insts
            .push(MirInst::new(MirOp::Label, 0, 0, 0, lbl_hdr));
        let cond = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::CmpLtU, cond, i, cmp_len, 0));
        self.cur_insts
            .push(MirInst::new(MirOp::BrIfZero, 0, cond, 0, lbl_match));
        let off = if elem_sz == 1 {
            i
        } else {
            let sh = self.emit_const(elem_sz.trailing_zeros() as i64);
            let scaled = self.alloc_tmp();
            self.cur_insts
                .push(MirInst::new(MirOp::Shl, scaled, i, sh, 0));
            scaled
        };
        let a_addr = self.alloc_tmp();
        let b_addr = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::Add, a_addr, base_a_ptr, off, 0));
        self.cur_insts
            .push(MirInst::new(MirOp::Add, b_addr, b_ptr, off, 0));
        let va = self.alloc_tmp();
        let vb = self.alloc_tmp();
        self.emit_load_from_addr(va, a_addr, pt)?;
        self.emit_load_from_addr(vb, b_addr, pt)?;
        let elem_eq = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::CmpEq, elem_eq, va, vb, 0));
        self.cur_insts
            .push(MirInst::new(MirOp::BrIfZero, 0, elem_eq, 0, lbl_done));
        self.cur_insts.push(MirInst::new(MirOp::Add, i, i, one, 0));
        self.cur_insts
            .push(MirInst::new(MirOp::Jmp, 0, 0, 0, lbl_hdr));
        self.cur_insts
            .push(MirInst::new(MirOp::Label, 0, 0, 0, lbl_match));
        self.cur_insts
            .push(MirInst::new(MirOp::ConstI64, res, 0, 0, 1));
        self.cur_insts
            .push(MirInst::new(MirOp::Label, 0, 0, 0, lbl_done));
        if mode != 1 {
            self.cur_insts
                .push(MirInst::new(MirOp::Copy, dst, res, 0, 0));
        } else {
            let zero = self.emit_const(0);
            self.cur_insts
                .push(MirInst::new(MirOp::CmpEq, dst, res, zero, 0));
        }
        Ok(())
    }

    /// Lower `Option<T>` / `Result<T, E>` method calls (`unwrap_or`, `unwrap`, `is_some`, `is_none`,
    /// `is_ok`, `is_err`, `PartialEq::eq`, `PartialEq::ne`).
    fn emit_builtin_option_op(
        &mut self,
        dst: u16,
        op: BuiltinOptionOp,
        args: &[u16],
    ) -> Result<(), String> {
        let zero = self.emit_const(0);
        match op {
            BuiltinOptionOp::OptionUnwrapOr => {
                // args = [tag, payload, default]
                if args.len() != 3 {
                    return Err(format!("Option::unwrap_or expects 3 flat regs, got {}", args.len()));
                }
                let is_some = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpNe, is_some, args[0], zero, 0));
                self.emit_select(dst, is_some, args[1], args[2]);
            }
            BuiltinOptionOp::OptionUnwrap | BuiltinOptionOp::ResultUnwrap => {
                // args = [tag, payload]
                if args.len() != 2 {
                    return Err(format!("unwrap expects 2 flat regs, got {}", args.len()));
                }
                self.cur_insts
                    .push(MirInst::new(MirOp::Copy, dst, args[1], 0, 0));
            }
            BuiltinOptionOp::OptionIsSome
            | BuiltinOptionOp::ResultIsErr
            | BuiltinOptionOp::PollIsPending => {
                // args = [tag, payload] -> tag != 0
                if args.len() != 2 {
                    return Err(format!("is_some/is_err/is_pending expects 2 flat regs, got {}", args.len()));
                }
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpNe, dst, args[0], zero, 0));
            }
            BuiltinOptionOp::OptionIsNone
            | BuiltinOptionOp::ResultIsOk
            | BuiltinOptionOp::PollIsReady => {
                // args = [tag, payload] -> tag == 0
                if args.len() != 2 {
                    return Err(format!("is_none/is_ok/is_ready expects 2 flat regs, got {}", args.len()));
                }
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, dst, args[0], zero, 0));
            }
            BuiltinOptionOp::ResultUnwrapOr => {
                // args = [tag, payload, default] -> if tag == 0 { payload } else { default }
                if args.len() != 3 {
                    return Err(format!("Result::unwrap_or expects 3 flat regs, got {}", args.len()));
                }
                let is_ok = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, is_ok, args[0], zero, 0));
                self.emit_select(dst, is_ok, args[1], args[2]);
            }
            BuiltinOptionOp::OptionEq | BuiltinOptionOp::OptionNe => {
                // args = [a_tag, a_val, b_tag, b_val]
                if args.len() != 4 {
                    return Err(format!("Option::eq expects 4 flat regs, got {}", args.len()));
                }
                let tags_eq = self.alloc_tmp();
                let vals_eq = self.alloc_tmp();
                let is_none = self.alloc_tmp();
                let val_ok = self.alloc_tmp();
                let eq = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, tags_eq, args[0], args[2], 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, vals_eq, args[1], args[3], 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, is_none, args[0], zero, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BitOr, val_ok, is_none, vals_eq, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BitAnd, eq, tags_eq, val_ok, 0));
                if op == BuiltinOptionOp::OptionEq {
                    self.cur_insts
                        .push(MirInst::new(MirOp::Copy, dst, eq, 0, 0));
                } else {
                    self.cur_insts
                        .push(MirInst::new(MirOp::CmpEq, dst, eq, zero, 0));
                }
            }
            BuiltinOptionOp::OptionOkOr
            | BuiltinOptionOp::OptionOr
            | BuiltinOptionOp::OptionAnd
            | BuiltinOptionOp::ResultOk
            | BuiltinOptionOp::ResultErr => {
                return Err(format!("enum-producing op {op:?} routed to scalar emitter"));
            }
        }
        Ok(())
    }

    /// Lower `Range<T>` method calls (`is_empty`, `contains`).
    fn emit_builtin_range_op(
        &mut self,
        dst: u16,
        op: BuiltinRangeOp,
        ty: ScalarTy,
        args: &[u16],
    ) -> Result<(), String> {
        match op {
            BuiltinRangeOp::IsEmpty => {
                // args = [start, end] -> !(start < end) == (start >= end)
                if args.len() != 2 {
                    return Err(format!("Range::is_empty expects 2 flat regs, got {}", args.len()));
                }
                if ty == ScalarTy::U64 {
                    let lt = self.emit_ult64(args[0], args[1]);
                    let zero = self.emit_const(0);
                    self.cur_insts
                        .push(MirInst::new(MirOp::CmpEq, dst, lt, zero, 0));
                } else {
                    self.cur_insts
                        .push(MirInst::new(MirOp::CmpGe, dst, args[0], args[1], 0));
                }
            }
            BuiltinRangeOp::Contains => {
                // args = [start, end, x] -> (x >= start) && (x < end)
                if args.len() != 3 {
                    return Err(format!("Range::contains expects 3 flat regs, got {}", args.len()));
                }
                if ty == ScalarTy::U64 {
                    let lt_start = self.emit_ult64(args[2], args[0]);
                    let zero = self.emit_const(0);
                    let ge_start = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::CmpEq, ge_start, lt_start, zero, 0));
                    let lt_end = self.emit_ult64(args[2], args[1]);
                    self.cur_insts
                        .push(MirInst::new(MirOp::BitAnd, dst, ge_start, lt_end, 0));
                } else {
                    let ge_start = self.alloc_tmp();
                    let lt_end = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::CmpGe, ge_start, args[2], args[0], 0));
                    self.cur_insts
                        .push(MirInst::new(MirOp::CmpLt, lt_end, args[2], args[1], 0));
                    self.cur_insts
                        .push(MirInst::new(MirOp::BitAnd, dst, ge_start, lt_end, 0));
                }
            }
        }
        Ok(())
    }

    /// Lower a recognized Rust integer/Ord method call into a flat branchless `MirOp` sequence.
    fn emit_builtin_int_op(
        &mut self,
        dst: u16,
        op: BuiltinIntOp,
        ty: ScalarTy,
        args: &[u16],
    ) -> Result<(), String> {
        match op {
            BuiltinIntOp::WrappingNeg => {
                if args.len() != 1 {
                    return Err(format!("wrapping_neg expects 1 arg, got {}", args.len()));
                }
                let tmp = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Neg, tmp, args[0], 0, 0));
                self.emit_normalize(dst, tmp, ty);
                Ok(())
            }
            BuiltinIntOp::WrappingAdd => {
                if args.len() != 2 {
                    return Err(format!("wrapping_add expects 2 args, got {}", args.len()));
                }
                let tmp = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Add, tmp, args[0], args[1], 0));
                self.emit_normalize(dst, tmp, ty);
                Ok(())
            }
            BuiltinIntOp::WrappingSub => {
                if args.len() != 2 {
                    return Err(format!("wrapping_sub expects 2 args, got {}", args.len()));
                }
                let tmp = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Sub, tmp, args[0], args[1], 0));
                self.emit_normalize(dst, tmp, ty);
                Ok(())
            }
            BuiltinIntOp::WrappingMul => {
                if args.len() != 2 {
                    return Err(format!("wrapping_mul expects 2 args, got {}", args.len()));
                }
                let tmp = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Mul, tmp, args[0], args[1], 0));
                self.emit_normalize(dst, tmp, ty);
                Ok(())
            }
            BuiltinIntOp::WrappingShl => {
                if args.len() != 2 {
                    return Err(format!("wrapping_shl expects 2 args, got {}", args.len()));
                }
                let w = ty.bit_width().unwrap_or(64) as i64;
                let mask = self.emit_const(w - 1);
                let s = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::BitAnd, s, args[1], mask, 0));
                let tmp = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Shl, tmp, args[0], s, 0));
                self.emit_normalize(dst, tmp, ty);
                Ok(())
            }
            BuiltinIntOp::WrappingShr => {
                if args.len() != 2 {
                    return Err(format!("wrapping_shr expects 2 args, got {}", args.len()));
                }
                let w = ty.bit_width().unwrap_or(64) as i64;
                let mask = self.emit_const(w - 1);
                let s = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::BitAnd, s, args[1], mask, 0));
                if ty.is_unsigned_int() {
                    self.emit_lshr(dst, args[0], s, ty, None);
                } else {
                    let clean = self.alloc_tmp();
                    self.emit_normalize(clean, args[0], ty);
                    self.cur_insts
                        .push(MirInst::new(MirOp::Shr, dst, clean, s, 0));
                }
                Ok(())
            }
            BuiltinIntOp::RotateLeft | BuiltinIntOp::RotateRight => {
                if args.len() != 2 {
                    return Err(format!("rotate expects 2 args, got {}", args.len()));
                }
                let w = ty.bit_width().unwrap_or(64) as i64;
                let mask = self.emit_const(w - 1);
                let s = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::BitAnd, s, args[1], mask, 0));
                let wc = self.emit_const(w);
                let diff = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Sub, diff, wc, s, 0));
                let other = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::BitAnd, other, diff, mask, 0));

                let (l_sh, r_sh) = if op == BuiltinIntOp::RotateLeft {
                    (s, other)
                } else {
                    (other, s)
                };

                if w < 64 {
                    let u_mask = self.emit_const((1i64 << w) - 1);
                    let xu = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::BitAnd, xu, args[0], u_mask, 0));
                    let lo = self.alloc_tmp();
                    let hi = self.alloc_tmp();
                    let comb = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::Shl, lo, xu, l_sh, 0));
                    self.cur_insts
                        .push(MirInst::new(MirOp::Shr, hi, xu, r_sh, 0));
                    self.cur_insts
                        .push(MirInst::new(MirOp::BitOr, comb, lo, hi, 0));
                    self.emit_normalize(dst, comb, ty);
                } else {
                    let lo = self.alloc_tmp();
                    let hi = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::Shl, lo, args[0], l_sh, 0));
                    self.emit_lshr64(hi, args[0], r_sh);
                    self.cur_insts
                        .push(MirInst::new(MirOp::BitOr, dst, lo, hi, 0));
                }
                Ok(())
            }
            BuiltinIntOp::Min | BuiltinIntOp::Max => {
                if args.len() != 2 {
                    return Err(format!("min/max expects 2 args, got {}", args.len()));
                }
                let lt = if ty == ScalarTy::U64 {
                    self.emit_ult64(args[0], args[1])
                } else {
                    let c = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::CmpLt, c, args[0], args[1], 0));
                    c
                };
                if op == BuiltinIntOp::Min {
                    self.emit_select(dst, lt, args[0], args[1]);
                } else {
                    self.emit_select(dst, lt, args[1], args[0]);
                }
                Ok(())
            }
            BuiltinIntOp::SaturatingAdd => {
                if args.len() != 2 {
                    return Err(format!("saturating_add expects 2 args, got {}", args.len()));
                }
                match ty {
                    ScalarTy::U8 | ScalarTy::U16 | ScalarTy::U32 => {
                        let max_v = match ty {
                            ScalarTy::U8 => u8::MAX as i64,
                            ScalarTy::U16 => u16::MAX as i64,
                            _ => u32::MAX as i64,
                        };
                        let sum = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::Add, sum, args[0], args[1], 0));
                        let max_r = self.emit_const(max_v);
                        let over = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpGt, over, sum, max_r, 0));
                        self.emit_select(dst, over, max_r, sum);
                    }
                    ScalarTy::U64 => {
                        let sum = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::Add, sum, args[0], args[1], 0));
                        let ovf = self.emit_ult64(sum, args[0]);
                        let max_r = self.emit_const(-1);
                        self.emit_select(dst, ovf, max_r, sum);
                    }
                    ScalarTy::I8 | ScalarTy::I16 | ScalarTy::I32 => {
                        let (min_v, max_v) = match ty {
                            ScalarTy::I8 => (i8::MIN as i64, i8::MAX as i64),
                            ScalarTy::I16 => (i16::MIN as i64, i16::MAX as i64),
                            _ => (i32::MIN as i64, i32::MAX as i64),
                        };
                        let sum = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::Add, sum, args[0], args[1], 0));
                        let min_r = self.emit_const(min_v);
                        let max_r = self.emit_const(max_v);
                        let under = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpLt, under, sum, min_r, 0));
                        let clamped_lo = self.alloc_tmp();
                        self.emit_select(clamped_lo, under, min_r, sum);
                        let over = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpGt, over, clamped_lo, max_r, 0));
                        self.emit_select(dst, over, max_r, clamped_lo);
                    }
                    ScalarTy::I64 => {
                        let sum = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::Add, sum, args[0], args[1], 0));
                        let x1 = self.alloc_tmp();
                        let x2 = self.alloc_tmp();
                        let ovf_bits = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitXor, x1, args[0], sum, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitXor, x2, args[1], sum, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitAnd, ovf_bits, x1, x2, 0));
                        let zero = self.emit_const(0);
                        let ovf = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpLt, ovf, ovf_bits, zero, 0));
                        let a_neg = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpLt, a_neg, args[0], zero, 0));
                        let min_r = self.emit_const(i64::MIN);
                        let max_r = self.emit_const(i64::MAX);
                        let sat = self.alloc_tmp();
                        self.emit_select(sat, a_neg, min_r, max_r);
                        self.emit_select(dst, ovf, sat, sum);
                    }
                    _ => return Err("unsupported type for saturating_add".into()),
                }
                Ok(())
            }
            BuiltinIntOp::SaturatingSub => {
                if args.len() != 2 {
                    return Err(format!("saturating_sub expects 2 args, got {}", args.len()));
                }
                match ty {
                    ScalarTy::U8 | ScalarTy::U16 | ScalarTy::U32 => {
                        let diff = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::Sub, diff, args[0], args[1], 0));
                        let zero = self.emit_const(0);
                        let under = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpLt, under, diff, zero, 0));
                        self.emit_select(dst, under, zero, diff);
                    }
                    ScalarTy::U64 => {
                        let diff = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::Sub, diff, args[0], args[1], 0));
                        let under = self.emit_ult64(args[0], args[1]);
                        let zero = self.emit_const(0);
                        self.emit_select(dst, under, zero, diff);
                    }
                    ScalarTy::I8 | ScalarTy::I16 | ScalarTy::I32 => {
                        let (min_v, max_v) = match ty {
                            ScalarTy::I8 => (i8::MIN as i64, i8::MAX as i64),
                            ScalarTy::I16 => (i16::MIN as i64, i16::MAX as i64),
                            _ => (i32::MIN as i64, i32::MAX as i64),
                        };
                        let diff = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::Sub, diff, args[0], args[1], 0));
                        let min_r = self.emit_const(min_v);
                        let max_r = self.emit_const(max_v);
                        let under = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpLt, under, diff, min_r, 0));
                        let clamped_lo = self.alloc_tmp();
                        self.emit_select(clamped_lo, under, min_r, diff);
                        let over = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpGt, over, clamped_lo, max_r, 0));
                        self.emit_select(dst, over, max_r, clamped_lo);
                    }
                    ScalarTy::I64 => {
                        let diff = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::Sub, diff, args[0], args[1], 0));
                        let x1 = self.alloc_tmp();
                        let x2 = self.alloc_tmp();
                        let ovf_bits = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitXor, x1, args[0], args[1], 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitXor, x2, args[0], diff, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitAnd, ovf_bits, x1, x2, 0));
                        let zero = self.emit_const(0);
                        let ovf = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpLt, ovf, ovf_bits, zero, 0));
                        let a_neg = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpLt, a_neg, args[0], zero, 0));
                        let min_r = self.emit_const(i64::MIN);
                        let max_r = self.emit_const(i64::MAX);
                        let sat = self.alloc_tmp();
                        self.emit_select(sat, a_neg, min_r, max_r);
                        self.emit_select(dst, ovf, sat, diff);
                    }
                    _ => return Err("unsupported type for saturating_sub".into()),
                }
                Ok(())
            }
            BuiltinIntOp::Clamp => {
                if args.len() != 3 {
                    return Err(format!("clamp expects 3 args, got {}", args.len()));
                }
                let lt_min = if ty == ScalarTy::U64 {
                    self.emit_ult64(args[0], args[1])
                } else {
                    let c = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::CmpLt, c, args[0], args[1], 0));
                    c
                };
                let lo = self.alloc_tmp();
                self.emit_select(lo, lt_min, args[1], args[0]);
                let gt_max = if ty == ScalarTy::U64 {
                    self.emit_ult64(args[2], lo)
                } else {
                    let c = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::CmpGt, c, lo, args[2], 0));
                    c
                };
                self.emit_select(dst, gt_max, args[2], lo);
                Ok(())
            }
            BuiltinIntOp::AbsDiff => {
                if args.len() != 2 {
                    return Err(format!("abs_diff expects 2 args, got {}", args.len()));
                }
                let a = self.alloc_tmp();
                let b = self.alloc_tmp();
                self.emit_normalize(a, args[0], ty);
                self.emit_normalize(b, args[1], ty);
                let ge = self.alloc_tmp();
                let cmp_op = if ty.is_unsigned_int() {
                    MirOp::CmpGeU
                } else {
                    MirOp::CmpGe
                };
                self.cur_insts.push(MirInst::new(cmp_op, ge, a, b, 0));
                let ab = self.alloc_tmp();
                let ba = self.alloc_tmp();
                let raw = self.alloc_tmp();
                self.cur_insts.push(MirInst::new(MirOp::Sub, ab, a, b, 0));
                self.cur_insts.push(MirInst::new(MirOp::Sub, ba, b, a, 0));
                self.emit_select(raw, ge, ab, ba);
                let uty = match ty {
                    ScalarTy::I8 | ScalarTy::U8 => ScalarTy::U8,
                    ScalarTy::I16 | ScalarTy::U16 => ScalarTy::U16,
                    ScalarTy::I32 | ScalarTy::U32 => ScalarTy::U32,
                    _ => ScalarTy::U64,
                };
                self.emit_normalize(dst, raw, uty);
                Ok(())
            }
            BuiltinIntOp::Midpoint => {
                if args.len() != 2 {
                    return Err(format!("midpoint expects 2 args, got {}", args.len()));
                }
                let a = self.alloc_tmp();
                let b = self.alloc_tmp();
                self.emit_normalize(a, args[0], ty);
                self.emit_normalize(b, args[1], ty);
                let one = self.emit_const(1);
                let ab_and = self.alloc_tmp();
                let ab_xor = self.alloc_tmp();
                let half = self.alloc_tmp();
                let avg = self.alloc_tmp();
                self.cur_insts.push(MirInst::new(MirOp::BitAnd, ab_and, a, b, 0));
                self.cur_insts.push(MirInst::new(MirOp::BitXor, ab_xor, a, b, 0));
                if ty.is_unsigned_int() {
                    self.cur_insts.push(MirInst::new(MirOp::ShrU, half, ab_xor, one, 0));
                    self.cur_insts.push(MirInst::new(MirOp::Add, avg, ab_and, half, 0));
                    self.emit_normalize(dst, avg, ty);
                } else {
                    self.cur_insts.push(MirInst::new(MirOp::Shr, half, ab_xor, one, 0));
                    self.cur_insts.push(MirInst::new(MirOp::Add, avg, ab_and, half, 0));
                    let zero = self.emit_const(0);
                    let is_neg = self.alloc_tmp();
                    let odd = self.alloc_tmp();
                    let corr = self.alloc_tmp();
                    let res = self.alloc_tmp();
                    self.cur_insts.push(MirInst::new(MirOp::CmpLt, is_neg, avg, zero, 0));
                    self.cur_insts.push(MirInst::new(MirOp::BitAnd, odd, ab_xor, one, 0));
                    self.cur_insts.push(MirInst::new(MirOp::BitAnd, corr, is_neg, odd, 0));
                    self.cur_insts.push(MirInst::new(MirOp::Add, res, avg, corr, 0));
                    self.emit_normalize(dst, res, ty);
                }
                Ok(())
            }
            BuiltinIntOp::Abs | BuiltinIntOp::UnsignedAbs => {
                if args.len() != 1 {
                    return Err(format!("abs expects 1 arg, got {}", args.len()));
                }
                let clean = self.alloc_tmp();
                self.emit_normalize(clean, args[0], ty);
                let zero = self.emit_const(0);
                let is_neg = self.alloc_tmp();
                let neg_x = self.alloc_tmp();
                let res = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpLt, is_neg, clean, zero, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Neg, neg_x, clean, 0, 0));
                self.emit_select(res, is_neg, neg_x, clean);
                let out_ty = if op == BuiltinIntOp::UnsignedAbs {
                    match ty {
                        ScalarTy::I8 => ScalarTy::U8,
                        ScalarTy::I16 => ScalarTy::U16,
                        ScalarTy::I32 => ScalarTy::U32,
                        _ => ScalarTy::U64,
                    }
                } else {
                    ty
                };
                self.emit_normalize(dst, res, out_ty);
                Ok(())
            }
            BuiltinIntOp::CountOnes => {
                if args.len() != 1 {
                    return Err(format!("count_ones expects 1 arg, got {}", args.len()));
                }
                let x = self.emit_zero_extend_width(args[0], ty);
                self.emit_popcount64(dst, x);
                Ok(())
            }
            BuiltinIntOp::CountZeros => {
                if args.len() != 1 {
                    return Err(format!("count_zeros expects 1 arg, got {}", args.len()));
                }
                let w = ty.bit_width().unwrap_or(64) as i64;
                let x = self.emit_zero_extend_width(args[0], ty);
                let pop = self.alloc_tmp();
                self.emit_popcount64(pop, x);
                let wc = self.emit_const(w);
                self.cur_insts
                    .push(MirInst::new(MirOp::Sub, dst, wc, pop, 0));
                Ok(())
            }
            BuiltinIntOp::Ilog2 => {
                if args.len() != 1 {
                    return Err(format!("ilog2 expects 1 arg, got {}", args.len()));
                }
                let w = ty.bit_width().unwrap_or(64);
                let mut y = self.emit_zero_extend_width(args[0], ty);
                for &sh in &[1i64, 2, 4, 8, 16, 32] {
                    if (sh as u32) < w {
                        let sh_r = self.emit_const(sh);
                        let shifted = self.alloc_tmp();
                        self.emit_lshr(shifted, y, sh_r, ScalarTy::U64, Some(sh));
                        let next_y = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitOr, next_y, y, shifted, 0));
                        y = next_y;
                    }
                }
                let pop = self.alloc_tmp();
                self.emit_popcount64(pop, y);
                let one = self.emit_const(1);
                self.cur_insts
                    .push(MirInst::new(MirOp::Sub, dst, pop, one, 0));
                Ok(())
            }
            BuiltinIntOp::Isqrt => {
                if args.len() != 1 {
                    return Err(format!("isqrt expects 1 arg, got {}", args.len()));
                }
                let w = ty.bit_width().unwrap_or(64);
                let rem = self.alloc_tmp();
                let x = self.emit_zero_extend_width(args[0], ty);
                self.cur_insts.push(MirInst::new(MirOp::Copy, rem, x, 0, 0));
                let res = self.alloc_tmp();
                self.cur_insts.push(MirInst::new(MirOp::ConstI64, res, 0, 0, 0));
                let bit = self.alloc_tmp();
                let init_bit = 1i64 << (w - 2);
                self.cur_insts
                    .push(MirInst::new(MirOp::ConstI64, bit, 0, 0, init_bit));
                let one = self.emit_const(1);
                let two = self.emit_const(2);
                let lbl_hdr = self.alloc_synth_bb() as i64;
                let lbl_else = self.alloc_synth_bb() as i64;
                let lbl_step = self.alloc_synth_bb() as i64;
                let lbl_done = self.alloc_synth_bb() as i64;
                self.cur_insts
                    .push(MirInst::new(MirOp::Label, 0, 0, 0, lbl_hdr));
                self.cur_insts
                    .push(MirInst::new(MirOp::BrIfZero, 0, bit, 0, lbl_done));
                let sum = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Add, sum, res, bit, 0));
                let ge = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpGeU, ge, rem, sum, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BrIfZero, 0, ge, 0, lbl_else));
                self.cur_insts
                    .push(MirInst::new(MirOp::Sub, rem, rem, sum, 0));
                let hr = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::ShrU, hr, res, one, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Add, res, hr, bit, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Jmp, 0, 0, 0, lbl_step));
                self.cur_insts
                    .push(MirInst::new(MirOp::Label, 0, 0, 0, lbl_else));
                self.cur_insts
                    .push(MirInst::new(MirOp::ShrU, res, res, one, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Label, 0, 0, 0, lbl_step));
                self.cur_insts
                    .push(MirInst::new(MirOp::ShrU, bit, bit, two, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Jmp, 0, 0, 0, lbl_hdr));
                self.cur_insts
                    .push(MirInst::new(MirOp::Label, 0, 0, 0, lbl_done));
                self.emit_normalize(dst, res, ty);
                Ok(())
            }
            BuiltinIntOp::LeadingZeros | BuiltinIntOp::LeadingOnes => {
                if args.len() != 1 {
                    return Err(format!("leading_zeros/ones expects 1 arg, got {}", args.len()));
                }
                let w = ty.bit_width().unwrap_or(64);
                let mut y = self.emit_zero_extend_width(args[0], ty);
                if op == BuiltinIntOp::LeadingOnes {
                    let mask = if w >= 64 { -1i64 } else { (1i64 << w) - 1 };
                    let mc = self.emit_const(mask);
                    let inv = self.alloc_tmp();
                    self.cur_insts.push(MirInst::new(MirOp::BitXor, inv, y, mc, 0));
                    y = inv;
                }
                for &sh in &[1i64, 2, 4, 8, 16, 32] {
                    if (sh as u32) < w {
                        let sh_r = self.emit_const(sh);
                        let shifted = self.alloc_tmp();
                        self.emit_lshr(shifted, y, sh_r, ScalarTy::U64, Some(sh));
                        let next_y = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitOr, next_y, y, shifted, 0));
                        y = next_y;
                    }
                }
                let pop = self.alloc_tmp();
                self.emit_popcount64(pop, y);
                let wc = self.emit_const(w as i64);
                self.cur_insts
                    .push(MirInst::new(MirOp::Sub, dst, wc, pop, 0));
                Ok(())
            }
            BuiltinIntOp::TrailingZeros | BuiltinIntOp::TrailingOnes => {
                if args.len() != 1 {
                    return Err(format!("trailing_zeros/ones expects 1 arg, got {}", args.len()));
                }
                let w = ty.bit_width().unwrap_or(64) as i64;
                let mut x = self.emit_zero_extend_width(args[0], ty);
                if op == BuiltinIntOp::TrailingOnes {
                    let mask = if w >= 64 { -1i64 } else { (1i64 << w) - 1 };
                    let mc = self.emit_const(mask);
                    let inv = self.alloc_tmp();
                    self.cur_insts.push(MirInst::new(MirOp::BitXor, inv, x, mc, 0));
                    x = inv;
                }
                let zero = self.emit_const(0);
                let one = self.emit_const(1);
                let wc = self.emit_const(w);
                let is_zero = self.alloc_tmp();
                let neg_x = self.alloc_tmp();
                let low_bit = self.alloc_tmp();
                let low_mask = self.alloc_tmp();
                let pop = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, is_zero, x, zero, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Neg, neg_x, x, 0, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BitAnd, low_bit, x, neg_x, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Sub, low_mask, low_bit, one, 0));
                self.emit_popcount64(pop, low_mask);
                self.emit_select(dst, is_zero, wc, pop);
                Ok(())
            }
            BuiltinIntOp::IsPowerOfTwo => {
                if args.len() != 1 {
                    return Err(format!("is_power_of_two expects 1 arg, got {}", args.len()));
                }
                let x = self.emit_zero_extend_width(args[0], ty);
                let zero = self.emit_const(0);
                let one = self.emit_const(1);
                let nz = self.alloc_tmp();
                let xm1 = self.alloc_tmp();
                let anded = self.alloc_tmp();
                let is_pow = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpNe, nz, x, zero, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Sub, xm1, x, one, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BitAnd, anded, x, xm1, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, is_pow, anded, zero, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BitAnd, dst, nz, is_pow, 0));
                Ok(())
            }
            BuiltinIntOp::NextPowerOfTwo => {
                if args.len() != 1 {
                    return Err(format!("next_power_of_two expects 1 arg, got {}", args.len()));
                }
                let w = ty.bit_width().unwrap_or(64);
                let x = self.emit_zero_extend_width(args[0], ty);
                let one = self.emit_const(1);
                let is_le1 = if ty == ScalarTy::U64 {
                    let gt1 = self.emit_ult64(one, x);
                    let zero = self.emit_const(0);
                    let r = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::CmpEq, r, gt1, zero, 0));
                    r
                } else {
                    let r = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::CmpLe, r, x, one, 0));
                    r
                };
                let mut y = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Sub, y, x, one, 0));
                for &sh in &[1i64, 2, 4, 8, 16, 32] {
                    if (sh as u32) < w {
                        let sh_r = self.emit_const(sh);
                        let shifted = self.alloc_tmp();
                        self.emit_lshr(shifted, y, sh_r, ScalarTy::U64, Some(sh));
                        let next_y = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitOr, next_y, y, shifted, 0));
                        y = next_y;
                    }
                }
                let yp1 = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Add, yp1, y, one, 0));
                let res = self.alloc_tmp();
                self.emit_select(res, is_le1, one, yp1);
                self.emit_normalize(dst, res, ty);
                Ok(())
            }
            BuiltinIntOp::DivCeil => {
                if args.len() != 2 {
                    return Err(format!("div_ceil expects 2 args, got {}", args.len()));
                }
                let zero = self.emit_const(0);
                if ty != ScalarTy::U64 {
                    let a = self.emit_zero_extend_width(args[0], ty);
                    let b = self.emit_zero_extend_width(args[1], ty);
                    let q = self.alloc_tmp();
                    let r = self.alloc_tmp();
                    let has_rem = self.alloc_tmp();
                    let res = self.alloc_tmp();
                    self.cur_insts.push(MirInst::new(MirOp::Div, q, a, b, 0));
                    self.cur_insts.push(MirInst::new(MirOp::Rem, r, a, b, 0));
                    self.cur_insts
                        .push(MirInst::new(MirOp::CmpNe, has_rem, r, zero, 0));
                    self.cur_insts
                        .push(MirInst::new(MirOp::Add, res, q, has_rem, 0));
                    self.emit_normalize(dst, res, ty);
                    return Ok(());
                }
                // Exact branchless unsigned 64-bit `a.div_ceil(b)` (for all `b > 0`).
                let a = args[0];
                let b = args[1];
                let one = self.emit_const(1);
                let two = self.emit_const(2);

                // Case 1: b >= 2^63 (signed b < 0)
                // If a == 0 => 0; else if a <= b (unsigned) => 1; else => 2.
                let b_is_neg = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpLt, b_is_neg, b, zero, 0));
                let a_is_zero = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, a_is_zero, a, zero, 0));
                let b_lt_a = self.emit_ult64(b, a);
                let nz_big_res = self.alloc_tmp();
                self.emit_select(nz_big_res, b_lt_a, two, one);
                let res_big_b = self.alloc_tmp();
                self.emit_select(res_big_b, a_is_zero, zero, nz_big_res);

                // Guard signed Div/Rem when b < 0 (use safe_b = 1)
                let safe_b = self.alloc_tmp();
                self.emit_select(safe_b, b_is_neg, one, b);

                // Case 2: b < 2^63 and a < 2^63 (both non-negative signed)
                let a_is_neg = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpLt, a_is_neg, a, zero, 0));
                let safe_a = self.alloc_tmp();
                self.emit_select(safe_a, a_is_neg, zero, a);
                let q_pos = self.alloc_tmp();
                let r_pos = self.alloc_tmp();
                let has_r_pos = self.alloc_tmp();
                let res_pos = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Div, q_pos, safe_a, safe_b, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Rem, r_pos, safe_a, safe_b, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpNe, has_r_pos, r_pos, zero, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Add, res_pos, q_pos, has_r_pos, 0));

                // Case 3: b < 2^63 and a >= 2^63:
                // a_half = a >>> 1 (< 2^63), q1 = a_half / safe_b, r1 = a_half % safe_b
                // q = 2*q1, r = 2*r1 + (a & 1); if r >= safe_b { q += 1; r -= safe_b; }
                // res = (b == 1) ? a : q + (r != 0)
                let a_half = self.alloc_tmp();
                self.emit_lshr(a_half, a, one, ScalarTy::U64, Some(1));
                let q1 = self.alloc_tmp();
                let r1 = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Div, q1, a_half, safe_b, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Rem, r1, a_half, safe_b, 0));
                let q2 = self.alloc_tmp();
                let r2 = self.alloc_tmp();
                let a_lsb = self.alloc_tmp();
                let r_full = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Shl, q2, q1, one, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Shl, r2, r1, one, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BitAnd, a_lsb, a, one, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Add, r_full, r2, a_lsb, 0));

                let r_lt_b = self.emit_ult64(r_full, safe_b);
                let r_ge_b = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, r_ge_b, r_lt_b, zero, 0));
                let q_adj = self.alloc_tmp();
                let r_sub = self.alloc_tmp();
                let r_adj = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Add, q_adj, q2, r_ge_b, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Sub, r_sub, r_full, safe_b, 0));
                self.emit_select(r_adj, r_ge_b, r_sub, r_full);
                let has_r_big = self.alloc_tmp();
                let q_ceil_big = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpNe, has_r_big, r_adj, zero, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Add, q_ceil_big, q_adj, has_r_big, 0));

                let b_is_one = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, b_is_one, b, one, 0));
                let res_big_a = self.alloc_tmp();
                self.emit_select(res_big_a, b_is_one, a, q_ceil_big);

                let res_small_b = self.alloc_tmp();
                self.emit_select(res_small_b, a_is_neg, res_big_a, res_pos);
                self.emit_select(dst, b_is_neg, res_big_b, res_small_b);
                Ok(())
            }
            BuiltinIntOp::ToLe => {
                if args.len() != 1 {
                    return Err(format!("to_le/from_le expects 1 arg, got {}", args.len()));
                }
                self.emit_normalize(dst, args[0], ty);
                Ok(())
            }
            BuiltinIntOp::SwapBytes => {
                if args.len() != 1 {
                    return Err(format!("swap_bytes expects 1 arg, got {}", args.len()));
                }
                match ty.bit_width().unwrap_or(64) {
                    8 => {
                        self.emit_normalize(dst, args[0], ty);
                    }
                    16 => {
                        let x = self.emit_zero_extend_width(args[0], ty);
                        let mask_ff = self.emit_const(0xFF);
                        let s8 = self.emit_const(8);
                        let lo_byte = self.alloc_tmp();
                        let lo_sh = self.alloc_tmp();
                        let hi_sh = self.alloc_tmp();
                        let hi_byte = self.alloc_tmp();
                        let comb = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitAnd, lo_byte, x, mask_ff, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::Shl, lo_sh, lo_byte, s8, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::Shr, hi_sh, x, s8, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitAnd, hi_byte, hi_sh, mask_ff, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitOr, comb, lo_sh, hi_byte, 0));
                        self.emit_normalize(dst, comb, ty);
                    }
                    32 => {
                        let x = self.emit_zero_extend_width(args[0], ty);
                        let m_ff = self.emit_const(0x0000_00FF);
                        let m_ff00 = self.emit_const(0x0000_FF00);
                        let s8 = self.emit_const(8);
                        let s24 = self.emit_const(24);
                        let a0 = self.alloc_tmp();
                        let b0 = self.alloc_tmp();
                        let a1 = self.alloc_tmp();
                        let b1 = self.alloc_tmp();
                        let r2 = self.alloc_tmp();
                        let b2 = self.alloc_tmp();
                        let r3 = self.alloc_tmp();
                        let b3 = self.alloc_tmp();
                        let o01 = self.alloc_tmp();
                        let o23 = self.alloc_tmp();
                        let comb = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitAnd, a0, x, m_ff, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::Shl, b0, a0, s24, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitAnd, a1, x, m_ff00, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::Shl, b1, a1, s8, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::Shr, r2, x, s8, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitAnd, b2, r2, m_ff00, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::Shr, r3, x, s24, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitAnd, b3, r3, m_ff, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitOr, o01, b0, b1, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitOr, o23, b2, b3, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitOr, comb, o01, o23, 0));
                        self.emit_normalize(dst, comb, ty);
                    }
                    _ => {
                        let x = args[0];
                        let s8 = self.emit_const(8);
                        let s16 = self.emit_const(16);
                        let s32 = self.emit_const(32);
                        let m1 = self.emit_const(0x00FF_00FF_00FF_00FF_u64 as i64);
                        let m2 = self.emit_const(0x0000_FFFF_0000_FFFF_u64 as i64);

                        // Stage 1: swap adjacent bytes
                        let a1 = self.alloc_tmp();
                        let l1 = self.alloc_tmp();
                        let r1 = self.alloc_tmp();
                        let b1 = self.alloc_tmp();
                        let x1 = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitAnd, a1, x, m1, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::Shl, l1, a1, s8, 0));
                        self.emit_lshr(r1, x, s8, ScalarTy::U64, Some(8));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitAnd, b1, r1, m1, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitOr, x1, l1, b1, 0));

                        // Stage 2: swap 16-bit pairs
                        let a2 = self.alloc_tmp();
                        let l2 = self.alloc_tmp();
                        let r2 = self.alloc_tmp();
                        let b2 = self.alloc_tmp();
                        let x2 = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitAnd, a2, x1, m2, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::Shl, l2, a2, s16, 0));
                        self.emit_lshr(r2, x1, s16, ScalarTy::U64, Some(16));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitAnd, b2, r2, m2, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitOr, x2, l2, b2, 0));

                        // Stage 3: swap 32-bit halves
                        let l3 = self.alloc_tmp();
                        let r3 = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::Shl, l3, x2, s32, 0));
                        self.emit_lshr(r3, x2, s32, ScalarTy::U64, Some(32));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitOr, dst, l3, r3, 0));
                    }
                }
                Ok(())
            }
            BuiltinIntOp::OrdCmp => {
                if args.len() != 2 {
                    return Err(format!("Ord::cmp expects 2 args, got {}", args.len()));
                }
                let (lt, gt) = if ty == ScalarTy::U64 {
                    (
                        self.emit_ult64(args[0], args[1]),
                        self.emit_ult64(args[1], args[0]),
                    )
                } else {
                    let a = self.alloc_tmp();
                    let b = self.alloc_tmp();
                    self.emit_normalize(a, args[0], ty);
                    self.emit_normalize(b, args[1], ty);
                    let lt = self.alloc_tmp();
                    let gt = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::CmpLt, lt, a, b, 0));
                    self.cur_insts
                        .push(MirInst::new(MirOp::CmpGt, gt, a, b, 0));
                    (lt, gt)
                };
                // Ordering: Less = -1, Equal = 0, Greater = 1 => gt - lt
                self.cur_insts
                    .push(MirInst::new(MirOp::Sub, dst, gt, lt, 0));
                Ok(())
            }
            BuiltinIntOp::IsAscii => {
                if args.len() != 1 {
                    return Err("is_ascii expects 1 arg".into());
                }
                let b = self.emit_zero_extend_width(args[0], ty);
                let r = self.emit_in_range(b, 0, 0x7F);
                self.cur_insts
                    .push(MirInst::new(MirOp::Copy, dst, r, 0, 0));
                Ok(())
            }
            BuiltinIntOp::IsAsciiUppercase => {
                if args.len() != 1 {
                    return Err("is_ascii_uppercase expects 1 arg".into());
                }
                let b = self.emit_zero_extend_width(args[0], ty);
                let r = self.emit_in_range(b, b'A' as i64, b'Z' as i64);
                self.cur_insts
                    .push(MirInst::new(MirOp::Copy, dst, r, 0, 0));
                Ok(())
            }
            BuiltinIntOp::IsAsciiLowercase => {
                if args.len() != 1 {
                    return Err("is_ascii_lowercase expects 1 arg".into());
                }
                let b = self.emit_zero_extend_width(args[0], ty);
                let r = self.emit_in_range(b, b'a' as i64, b'z' as i64);
                self.cur_insts
                    .push(MirInst::new(MirOp::Copy, dst, r, 0, 0));
                Ok(())
            }
            BuiltinIntOp::IsAsciiAlphabetic => {
                if args.len() != 1 {
                    return Err("is_ascii_alphabetic expects 1 arg".into());
                }
                let b = self.emit_zero_extend_width(args[0], ty);
                let c20 = self.emit_const(0x20);
                let lowered = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::BitOr, lowered, b, c20, 0));
                let r = self.emit_in_range(lowered, b'a' as i64, b'z' as i64);
                self.cur_insts
                    .push(MirInst::new(MirOp::Copy, dst, r, 0, 0));
                Ok(())
            }
            BuiltinIntOp::IsAsciiDigit => {
                if args.len() != 1 {
                    return Err("is_ascii_digit expects 1 arg".into());
                }
                let b = self.emit_zero_extend_width(args[0], ty);
                let r = self.emit_in_range(b, b'0' as i64, b'9' as i64);
                self.cur_insts
                    .push(MirInst::new(MirOp::Copy, dst, r, 0, 0));
                Ok(())
            }
            BuiltinIntOp::IsAsciiAlphanumeric => {
                if args.len() != 1 {
                    return Err("is_ascii_alphanumeric expects 1 arg".into());
                }
                let b = self.emit_zero_extend_width(args[0], ty);
                let c20 = self.emit_const(0x20);
                let lowered = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::BitOr, lowered, b, c20, 0));
                let is_alpha = self.emit_in_range(lowered, b'a' as i64, b'z' as i64);
                let is_digit = self.emit_in_range(b, b'0' as i64, b'9' as i64);
                self.cur_insts
                    .push(MirInst::new(MirOp::BitOr, dst, is_alpha, is_digit, 0));
                Ok(())
            }
            BuiltinIntOp::IsAsciiHexdigit => {
                if args.len() != 1 {
                    return Err("is_ascii_hexdigit expects 1 arg".into());
                }
                let b = self.emit_zero_extend_width(args[0], ty);
                let c20 = self.emit_const(0x20);
                let lowered = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::BitOr, lowered, b, c20, 0));
                let is_hex_alpha = self.emit_in_range(lowered, b'a' as i64, b'f' as i64);
                let is_digit = self.emit_in_range(b, b'0' as i64, b'9' as i64);
                self.cur_insts
                    .push(MirInst::new(MirOp::BitOr, dst, is_hex_alpha, is_digit, 0));
                Ok(())
            }
            BuiltinIntOp::IsAsciiWhitespace => {
                if args.len() != 1 {
                    return Err("is_ascii_whitespace expects 1 arg".into());
                }
                let b = self.emit_zero_extend_width(args[0], ty);
                let c_sp = self.emit_const(0x20);
                let c_ht = self.emit_const(0x09);
                let c_lf = self.emit_const(0x0A);
                let c_ff = self.emit_const(0x0C);
                let c_cr = self.emit_const(0x0D);
                let e1 = self.alloc_tmp();
                let e2 = self.alloc_tmp();
                let e3 = self.alloc_tmp();
                let e4 = self.alloc_tmp();
                let e5 = self.alloc_tmp();
                let o1 = self.alloc_tmp();
                let o2 = self.alloc_tmp();
                let o3 = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, e1, b, c_sp, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, e2, b, c_ht, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, e3, b, c_lf, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, e4, b, c_ff, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, e5, b, c_cr, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BitOr, o1, e1, e2, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BitOr, o2, e3, e4, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BitOr, o3, o1, o2, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BitOr, dst, o3, e5, 0));
                Ok(())
            }
            BuiltinIntOp::IsAsciiControl => {
                if args.len() != 1 {
                    return Err("is_ascii_control expects 1 arg".into());
                }
                let b = self.emit_zero_extend_width(args[0], ty);
                let lo = self.emit_in_range(b, 0x00, 0x1F);
                let c7f = self.emit_const(0x7F);
                let del = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, del, b, c7f, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BitOr, dst, lo, del, 0));
                Ok(())
            }
            BuiltinIntOp::IsAsciiGraphic => {
                if args.len() != 1 {
                    return Err("is_ascii_graphic expects 1 arg".into());
                }
                let b = self.emit_zero_extend_width(args[0], ty);
                let r = self.emit_in_range(b, 0x21, 0x7E);
                self.cur_insts
                    .push(MirInst::new(MirOp::Copy, dst, r, 0, 0));
                Ok(())
            }
            BuiltinIntOp::IsAsciiPunctuation => {
                if args.len() != 1 {
                    return Err("is_ascii_punctuation expects 1 arg".into());
                }
                let b = self.emit_zero_extend_width(args[0], ty);
                let r1 = self.emit_in_range(b, 0x21, 0x2F);
                let r2 = self.emit_in_range(b, 0x3A, 0x40);
                let r3 = self.emit_in_range(b, 0x5B, 0x60);
                let r4 = self.emit_in_range(b, 0x7B, 0x7E);
                let o1 = self.alloc_tmp();
                let o2 = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::BitOr, o1, r1, r2, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BitOr, o2, r3, r4, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BitOr, dst, o1, o2, 0));
                Ok(())
            }
            BuiltinIntOp::ToAsciiLowercase => {
                if args.len() != 1 {
                    return Err("to_ascii_lowercase expects 1 arg".into());
                }
                let b = self.emit_zero_extend_width(args[0], ty);
                let is_upper = self.emit_in_range(b, b'A' as i64, b'Z' as i64);
                let five = self.emit_const(5);
                let bit = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Shl, bit, is_upper, five, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BitOr, dst, b, bit, 0));
                Ok(())
            }
            BuiltinIntOp::ToAsciiUppercase => {
                if args.len() != 1 {
                    return Err("to_ascii_uppercase expects 1 arg".into());
                }
                let b = self.emit_zero_extend_width(args[0], ty);
                let is_lower = self.emit_in_range(b, b'a' as i64, b'z' as i64);
                let five = self.emit_const(5);
                let bit = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Shl, bit, is_lower, five, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BitXor, dst, b, bit, 0));
                Ok(())
            }
        }
    }

    fn reg_for_local(&mut self, local: u32) -> u16 {
        if let Some(&r) = self.local_to_reg.get(&local) {
            return r;
        }
        let r = self.next_reg;
        self.next_reg = self.next_reg.saturating_add(1);
        self.local_to_reg.insert(local, r);
        r
    }

    fn hi_for_local(&mut self, local: u32) -> u16 {
        if let Some(&r) = self.local_hi.get(&local) {
            return r;
        }
        let r = self.next_reg;
        self.next_reg = self.next_reg.saturating_add(1);
        self.local_hi.insert(local, r);
        r
    }

    fn alloc_synth_bb(&mut self) -> u32 {
        let bb = self.next_synth_bb;
        self.next_synth_bb = self.next_synth_bb.saturating_add(1);
        bb
    }

    fn emit_copy_reg(&mut self, dst: u16, src: u16) {
        if dst != src {
            self.cur_insts
                .push(MirInst::new(MirOp::Copy, dst, src, 0, 0));
        }
    }

    fn emit_const_pair64(&mut self, val: u64) -> (u16, u16) {
        let lo = self.emit_const((val as u32) as i32 as i64);
        let hi = self.emit_const(((val >> 32) as u32) as i32 as i64);
        (lo, hi)
    }

    fn emit_load_pair64_from_addr(&mut self, dst_lo: u16, dst_hi: u16, addr_reg: u16) {
        let four = self.emit_const(4);
        let p4 = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::Load32, dst_lo, addr_reg, 0, 0));
        self.cur_insts
            .push(MirInst::new(MirOp::Add, p4, addr_reg, four, 0));
        self.cur_insts
            .push(MirInst::new(MirOp::Load32, dst_hi, p4, 0, 0));
    }

    fn emit_store_pair64_to_addr(&mut self, addr_reg: u16, val_lo: u16, val_hi: u16) {
        let four = self.emit_const(4);
        let p4 = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::Store32, 0, addr_reg, val_lo, 0));
        self.cur_insts
            .push(MirInst::new(MirOp::Add, p4, addr_reg, four, 0));
        self.cur_insts
            .push(MirInst::new(MirOp::Store32, 0, p4, val_hi, 0));
    }

    fn slice_elem_addr(&mut self, slice_local: u32, idx: SliceIndex, elem_sz: u64) -> u16 {
        let (ptr_reg, _) = self.slice_regs_for_local(slice_local);
        let idx_reg = match idx {
            SliceIndex::Local(l) => self.reg_for_local(l),
            SliceIndex::Const(c) => self.emit_const(c),
        };
        let offset = if elem_sz == 1 {
            idx_reg
        } else {
            let sh = self.emit_const(elem_sz.trailing_zeros() as i64);
            let scaled = self.alloc_tmp();
            self.cur_insts
                .push(MirInst::new(MirOp::Shl, scaled, idx_reg, sh, 0));
            scaled
        };
        let addr = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::Add, addr, ptr_reg, offset, 0));
        addr
    }

    fn lower_operand_pair64(&mut self, op_str: &str) -> Result<(u16, u16), String> {
        let t = op_str.trim();
        if t.starts_with("const ") {
            let v = parse_mir_const(t)? as u64;
            return Ok(self.emit_const_pair64(v));
        }
        if let Some((slice_loc, idx)) = extract_slice_index(t) {
            if !matches!(
                self.local_types.get(&slice_loc),
                Some(ScalarTy::Slice(PointeeTy::I64 | PointeeTy::U64))
            ) {
                return Err(format!("pair64 indexed load on non-64bit slice _{slice_loc}"));
            }
            let addr = self.slice_elem_addr(slice_loc, idx, 8);
            let lo = self.alloc_tmp();
            let hi = self.alloc_tmp();
            self.emit_load_pair64_from_addr(lo, hi, addr);
            return Ok((lo, hi));
        }
        if let Some(ptr_loc) = extract_deref_local(t) {
            if let Some(&orig_loc) = self.ref_alias.get(&ptr_loc) {
                return Ok((self.reg_for_local(orig_loc), self.hi_for_local(orig_loc)));
            }
            if !matches!(
                self.local_types.get(&ptr_loc),
                Some(ScalarTy::Ptr(PointeeTy::I64 | PointeeTy::U64))
            ) {
                return Err(format!("pair64 deref load on non-64bit ptr _{ptr_loc}"));
            }
            let ptr_reg = self.reg_for_local(ptr_loc);
            let lo = self.alloc_tmp();
            let hi = self.alloc_tmp();
            self.emit_load_pair64_from_addr(lo, hi, ptr_reg);
            return Ok((lo, hi));
        }
        if let Some(place) = extract_place(t) {
            if matches!(place.field, None | Some(0)) {
                return Ok((self.reg_for_local(place.local), self.hi_for_local(place.local)));
            }
            return Err(format!("pair64 unsupported in SROA field .{:?}", place.field));
        }
        if let Ok(v) = parse_mir_const(t) {
            return Ok(self.emit_const_pair64(v as u64));
        }
        Err(format!("unsupported pair64 operand '{t}'"))
    }

    fn emit_neg64(&mut self, dst_lo: u16, dst_hi: u16, src_lo: u16, src_hi: u16) {
        let z = self.emit_const(0);
        let borrow = self.alloc_tmp();
        let nlo = self.alloc_tmp();
        let nhi0 = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::CmpNe, borrow, src_lo, z, 0));
        self.cur_insts
            .push(MirInst::new(MirOp::Neg, nlo, src_lo, 0, 0));
        self.cur_insts
            .push(MirInst::new(MirOp::Neg, nhi0, src_hi, 0, 0));
        self.cur_insts
            .push(MirInst::new(MirOp::Sub, dst_hi, nhi0, borrow, 0));
        self.emit_copy_reg(dst_lo, nlo);
    }

    fn emit_dyn_shift64(
        &mut self,
        is_shl: bool,
        is_signed: bool,
        l_lo: u16,
        l_hi: u16,
        r_lo: u16,
        dst_lo: u16,
        dst_hi: u16,
    ) {
        let m63 = self.emit_const(63);
        let sh = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::BitAnd, sh, r_lo, m63, 0));
        let lbl_zero = self.alloc_synth_bb() as i64;
        let lbl_ge32 = self.alloc_synth_bb() as i64;
        let lbl_done = self.alloc_synth_bb() as i64;
        let t_lo = self.alloc_tmp();
        let t_hi = self.alloc_tmp();
        let c32 = self.emit_const(32);
        self.cur_insts
            .push(MirInst::new(MirOp::BrIfZero, 0, sh, 0, lbl_zero));
        let lt32 = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::CmpLtU, lt32, sh, c32, 0));
        self.cur_insts
            .push(MirInst::new(MirOp::BrIfZero, 0, lt32, 0, lbl_ge32));
        // 1..=31
        let rsh = self.alloc_tmp();
        let p1 = self.alloc_tmp();
        let p2 = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::Sub, rsh, c32, sh, 0));
        if is_shl {
            self.cur_insts
                .push(MirInst::new(MirOp::Shl, p1, l_hi, sh, 0));
            self.cur_insts
                .push(MirInst::new(MirOp::ShrU, p2, l_lo, rsh, 0));
            self.cur_insts
                .push(MirInst::new(MirOp::BitOr, t_hi, p1, p2, 0));
            self.cur_insts
                .push(MirInst::new(MirOp::Shl, t_lo, l_lo, sh, 0));
        } else {
            let hi_op = if is_signed { MirOp::Shr } else { MirOp::ShrU };
            self.cur_insts
                .push(MirInst::new(MirOp::ShrU, p1, l_lo, sh, 0));
            self.cur_insts
                .push(MirInst::new(MirOp::Shl, p2, l_hi, rsh, 0));
            self.cur_insts
                .push(MirInst::new(MirOp::BitOr, t_lo, p1, p2, 0));
            self.cur_insts
                .push(MirInst::new(hi_op, t_hi, l_hi, sh, 0));
        }
        self.cur_insts
            .push(MirInst::new(MirOp::Jmp, 0, 0, 0, lbl_done));
        // sh == 0
        self.cur_insts
            .push(MirInst::new(MirOp::Label, 0, 0, 0, lbl_zero));
        self.cur_insts
            .push(MirInst::new(MirOp::Copy, t_lo, l_lo, 0, 0));
        self.cur_insts
            .push(MirInst::new(MirOp::Copy, t_hi, l_hi, 0, 0));
        self.cur_insts
            .push(MirInst::new(MirOp::Jmp, 0, 0, 0, lbl_done));
        // 32..=63
        self.cur_insts
            .push(MirInst::new(MirOp::Label, 0, 0, 0, lbl_ge32));
        let sm = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::Sub, sm, sh, c32, 0));
        if is_shl {
            let z = self.emit_const(0);
            self.cur_insts
                .push(MirInst::new(MirOp::Shl, t_hi, l_lo, sm, 0));
            self.cur_insts
                .push(MirInst::new(MirOp::Copy, t_lo, z, 0, 0));
        } else if is_signed {
            let s31 = self.emit_const(31);
            self.cur_insts
                .push(MirInst::new(MirOp::Shr, t_lo, l_hi, sm, 0));
            self.cur_insts
                .push(MirInst::new(MirOp::Shr, t_hi, l_hi, s31, 0));
        } else {
            let z = self.emit_const(0);
            self.cur_insts
                .push(MirInst::new(MirOp::ShrU, t_lo, l_hi, sm, 0));
            self.cur_insts
                .push(MirInst::new(MirOp::Copy, t_hi, z, 0, 0));
        }
        self.cur_insts
            .push(MirInst::new(MirOp::Label, 0, 0, 0, lbl_done));
        self.emit_copy_reg(dst_lo, t_lo);
        self.emit_copy_reg(dst_hi, t_hi);
    }

    fn emit_pair64_binop(
        &mut self,
        op_name: &str,
        l_lo: u16,
        l_hi: u16,
        r_lo: u16,
        r_hi: u16,
        r_const: Option<u64>,
        ty: ScalarTy,
        dst_lo: u16,
        dst_hi: Option<u16>,
    ) -> Result<(), String> {
        let is_u = ty.is_unsigned_int();
        match op_name {
            "BitAnd" | "BitOr" | "BitXor" => {
                let d_hi = dst_hi.ok_or("missing dst_hi for 64-bit bitop")?;
                let mop = match op_name {
                    "BitAnd" => MirOp::BitAnd,
                    "BitOr" => MirOp::BitOr,
                    _ => MirOp::BitXor,
                };
                self.cur_insts
                    .push(MirInst::new(mop, dst_lo, l_lo, r_lo, 0));
                self.cur_insts
                    .push(MirInst::new(mop, d_hi, l_hi, r_hi, 0));
                Ok(())
            }
            "Add" | "AddUnchecked" | "AddWithOverflow" => {
                let d_hi = dst_hi.ok_or("missing dst_hi for 64-bit add")?;
                let sum_lo = self.alloc_tmp();
                let carry = self.alloc_tmp();
                let sum_hi0 = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Add, sum_lo, l_lo, r_lo, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpLtU, carry, sum_lo, l_lo, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Add, sum_hi0, l_hi, r_hi, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Add, d_hi, sum_hi0, carry, 0));
                self.emit_copy_reg(dst_lo, sum_lo);
                Ok(())
            }
            "Sub" | "SubUnchecked" | "SubWithOverflow" => {
                let d_hi = dst_hi.ok_or("missing dst_hi for 64-bit sub")?;
                let borrow = self.alloc_tmp();
                let diff_lo = self.alloc_tmp();
                let diff_hi0 = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpLtU, borrow, l_lo, r_lo, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Sub, diff_lo, l_lo, r_lo, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Sub, diff_hi0, l_hi, r_hi, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Sub, d_hi, diff_hi0, borrow, 0));
                self.emit_copy_reg(dst_lo, diff_lo);
                Ok(())
            }
            "Mul" | "MulUnchecked" | "MulWithOverflow" => {
                let d_hi = dst_hi.ok_or("missing dst_hi for 64-bit mul")?;
                let lo_prod = self.alloc_tmp();
                let hi_u = self.alloc_tmp();
                let t1 = self.alloc_tmp();
                let t2 = self.alloc_tmp();
                let s1 = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Mul, lo_prod, l_lo, r_lo, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::MulHiU, hi_u, l_lo, r_lo, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Mul, t1, l_lo, r_hi, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Mul, t2, l_hi, r_lo, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Add, s1, hi_u, t1, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Add, d_hi, s1, t2, 0));
                self.emit_copy_reg(dst_lo, lo_prod);
                Ok(())
            }
            "Shl" | "ShlUnchecked" => {
                let d_hi = dst_hi.ok_or("missing dst_hi for 64-bit shl")?;
                if let Some(cv) = r_const {
                    let s = (cv & 63) as i64;
                    if s == 0 {
                        self.emit_copy_reg(dst_lo, l_lo);
                        self.emit_copy_reg(d_hi, l_hi);
                    } else if s < 32 {
                        let sh = self.emit_const(s);
                        let rsh = self.emit_const(32 - s);
                        let p1 = self.alloc_tmp();
                        let p2 = self.alloc_tmp();
                        let nlo = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::Shl, p1, l_hi, sh, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::ShrU, p2, l_lo, rsh, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitOr, d_hi, p1, p2, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::Shl, nlo, l_lo, sh, 0));
                        self.emit_copy_reg(dst_lo, nlo);
                    } else if s == 32 {
                        let z = self.emit_const(0);
                        self.emit_copy_reg(d_hi, l_lo);
                        self.emit_copy_reg(dst_lo, z);
                    } else {
                        let sh = self.emit_const(s - 32);
                        let z = self.emit_const(0);
                        self.cur_insts
                            .push(MirInst::new(MirOp::Shl, d_hi, l_lo, sh, 0));
                        self.emit_copy_reg(dst_lo, z);
                    }
                } else {
                    self.emit_dyn_shift64(true, false, l_lo, l_hi, r_lo, dst_lo, d_hi);
                }
                Ok(())
            }
            "Shr" | "ShrUnchecked" => {
                let d_hi = dst_hi.ok_or("missing dst_hi for 64-bit shr")?;
                if let Some(cv) = r_const {
                    let s = (cv & 63) as i64;
                    if s == 0 {
                        self.emit_copy_reg(dst_lo, l_lo);
                        self.emit_copy_reg(d_hi, l_hi);
                    } else if s < 32 {
                        let sh = self.emit_const(s);
                        let rsh = self.emit_const(32 - s);
                        let p1 = self.alloc_tmp();
                        let p2 = self.alloc_tmp();
                        let hi_op = if is_u { MirOp::ShrU } else { MirOp::Shr };
                        let nhi = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::ShrU, p1, l_lo, sh, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::Shl, p2, l_hi, rsh, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitOr, dst_lo, p1, p2, 0));
                        self.cur_insts
                            .push(MirInst::new(hi_op, nhi, l_hi, sh, 0));
                        self.emit_copy_reg(d_hi, nhi);
                    } else if s == 32 {
                        if is_u {
                            let z = self.emit_const(0);
                            self.emit_copy_reg(dst_lo, l_hi);
                            self.emit_copy_reg(d_hi, z);
                        } else {
                            let s31 = self.emit_const(31);
                            self.emit_copy_reg(dst_lo, l_hi);
                            self.cur_insts
                                .push(MirInst::new(MirOp::Shr, d_hi, l_hi, s31, 0));
                        }
                    } else {
                        let sh = self.emit_const(s - 32);
                        if is_u {
                            let z = self.emit_const(0);
                            self.cur_insts
                                .push(MirInst::new(MirOp::ShrU, dst_lo, l_hi, sh, 0));
                            self.emit_copy_reg(d_hi, z);
                        } else {
                            let s31 = self.emit_const(31);
                            self.cur_insts
                                .push(MirInst::new(MirOp::Shr, dst_lo, l_hi, sh, 0));
                            self.cur_insts
                                .push(MirInst::new(MirOp::Shr, d_hi, l_hi, s31, 0));
                        }
                    }
                } else {
                    self.emit_dyn_shift64(false, !is_u, l_lo, l_hi, r_lo, dst_lo, d_hi);
                }
                Ok(())
            }
            "Eq" => {
                let c0 = self.alloc_tmp();
                let c1 = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, c0, l_lo, r_lo, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, c1, l_hi, r_hi, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BitAnd, dst_lo, c0, c1, 0));
                Ok(())
            }
            "Ne" => {
                let c0 = self.alloc_tmp();
                let c1 = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpNe, c0, l_lo, r_lo, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpNe, c1, l_hi, r_hi, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BitOr, dst_lo, c0, c1, 0));
                Ok(())
            }
            "Lt" | "Gt" | "Le" | "Ge" => {
                let (al, ah, bl, bh, neg) = match op_name {
                    "Lt" => (l_lo, l_hi, r_lo, r_hi, false),
                    "Gt" => (r_lo, r_hi, l_lo, l_hi, false),
                    "Le" => (r_lo, r_hi, l_lo, l_hi, true),
                    _ => (l_lo, l_hi, r_lo, r_hi, true),
                };
                let hi_lt = self.alloc_tmp();
                let hi_eq = self.alloc_tmp();
                let lo_lt = self.alloc_tmp();
                let tied = self.alloc_tmp();
                let lt_op = if is_u { MirOp::CmpLtU } else { MirOp::CmpLt };
                self.cur_insts
                    .push(MirInst::new(lt_op, hi_lt, ah, bh, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, hi_eq, ah, bh, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpLtU, lo_lt, al, bl, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BitAnd, tied, hi_eq, lo_lt, 0));
                if neg {
                    let lt_res = self.alloc_tmp();
                    let z = self.emit_const(0);
                    self.cur_insts
                        .push(MirInst::new(MirOp::BitOr, lt_res, hi_lt, tied, 0));
                    self.cur_insts
                        .push(MirInst::new(MirOp::CmpEq, dst_lo, lt_res, z, 0));
                } else {
                    self.cur_insts
                        .push(MirInst::new(MirOp::BitOr, dst_lo, hi_lt, tied, 0));
                }
                Ok(())
            }
            _ => Err(format!("unsupported 64-bit MCU binop '{op_name}'")),
        }
    }

    fn emit_f32_not_nan_pair(&mut self, a: u16, b: u16) -> u16 {
        let abs_m = self.emit_const(0x7FFF_FFFF);
        let inf = self.emit_const(0x7F80_0000);
        let aa = self.alloc_tmp();
        let ba = self.alloc_tmp();
        let ok_a = self.alloc_tmp();
        let ok_b = self.alloc_tmp();
        let both = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::BitAnd, aa, a, abs_m, 0));
        self.cur_insts
            .push(MirInst::new(MirOp::BitAnd, ba, b, abs_m, 0));
        self.cur_insts
            .push(MirInst::new(MirOp::CmpLeU, ok_a, aa, inf, 0));
        self.cur_insts
            .push(MirInst::new(MirOp::CmpLeU, ok_b, ba, inf, 0));
        self.cur_insts
            .push(MirInst::new(MirOp::BitAnd, both, ok_a, ok_b, 0));
        both
    }

    fn emit_f32_cmp(&mut self, dst: u16, op_name: &str, a: u16, b: u16) {
        match op_name {
            "Lt" => {
                self.cur_insts
                    .push(MirInst::new(MirOp::FCmpLt32, dst, a, b, 0));
            }
            "Gt" => {
                self.cur_insts
                    .push(MirInst::new(MirOp::FCmpLt32, dst, b, a, 0));
            }
            "Le" => {
                let nn = self.emit_f32_not_nan_pair(a, b);
                let gt = self.alloc_tmp();
                let z = self.emit_const(0);
                let not_gt = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::FCmpLt32, gt, b, a, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, not_gt, gt, z, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BitAnd, dst, nn, not_gt, 0));
            }
            "Ge" => {
                let nn = self.emit_f32_not_nan_pair(a, b);
                let lt = self.alloc_tmp();
                let z = self.emit_const(0);
                let not_lt = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::FCmpLt32, lt, a, b, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, not_lt, lt, z, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BitAnd, dst, nn, not_lt, 0));
            }
            "Eq" | "Ne" => {
                let nn = self.emit_f32_not_nan_pair(a, b);
                let lt = self.alloc_tmp();
                let gt = self.alloc_tmp();
                let ord = self.alloc_tmp();
                let z = self.emit_const(0);
                let eq0 = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::FCmpLt32, lt, a, b, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::FCmpLt32, gt, b, a, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BitOr, ord, lt, gt, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, eq0, ord, z, 0));
                if op_name == "Eq" {
                    self.cur_insts
                        .push(MirInst::new(MirOp::BitAnd, dst, nn, eq0, 0));
                } else {
                    let eq = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::BitAnd, eq, nn, eq0, 0));
                    self.cur_insts
                        .push(MirInst::new(MirOp::CmpEq, dst, eq, z, 0));
                }
            }
            _ => {}
        }
    }

    fn emit_builtin_int_op_pair64(
        &mut self,
        dst_lo: u16,
        dst_hi: u16,
        op: BuiltinIntOp,
        ty: ScalarTy,
        raw_args: &[&str],
    ) -> Result<(), String> {
        match op {
            BuiltinIntOp::WrappingAdd | BuiltinIntOp::WrappingSub | BuiltinIntOp::WrappingMul => {
                if raw_args.len() != 2 {
                    return Err("pair64 wrapping arith expects 2 args".into());
                }
                let (l_lo, l_hi) = self.lower_operand_pair64(raw_args[0])?;
                let (r_lo, r_hi) = self.lower_operand_pair64(raw_args[1])?;
                let name = match op {
                    BuiltinIntOp::WrappingAdd => "Add",
                    BuiltinIntOp::WrappingSub => "Sub",
                    _ => "Mul",
                };
                self.emit_pair64_binop(name, l_lo, l_hi, r_lo, r_hi, None, ty, dst_lo, Some(dst_hi))
            }
            BuiltinIntOp::WrappingNeg => {
                if raw_args.len() != 1 {
                    return Err("pair64 wrapping_neg expects 1 arg".into());
                }
                let (s_lo, s_hi) = self.lower_operand_pair64(raw_args[0])?;
                self.emit_neg64(dst_lo, dst_hi, s_lo, s_hi);
                Ok(())
            }
            BuiltinIntOp::WrappingShl | BuiltinIntOp::WrappingShr => {
                if raw_args.len() != 2 {
                    return Err("pair64 wrapping shift expects 2 args".into());
                }
                let (l_lo, l_hi) = self.lower_operand_pair64(raw_args[0])?;
                let r_lo = self.lower_operand(raw_args[1])?;
                let r_cv = if raw_args[1].trim().starts_with("const ") {
                    parse_mir_const(raw_args[1]).ok().map(|v| v as u64)
                } else {
                    None
                };
                let name = if op == BuiltinIntOp::WrappingShl { "Shl" } else { "Shr" };
                self.emit_pair64_binop(name, l_lo, l_hi, r_lo, r_lo, r_cv, ty, dst_lo, Some(dst_hi))
            }
            BuiltinIntOp::RotateLeft | BuiltinIntOp::RotateRight => {
                if raw_args.len() != 2 {
                    return Err("pair64 rotate expects 2 args".into());
                }
                let (l_lo, l_hi) = self.lower_operand_pair64(raw_args[0])?;
                let a1 = self.lower_operand(raw_args[1])?;
                let m63 = self.emit_const(63);
                let c64 = self.emit_const(64);
                let sh = self.alloc_tmp();
                let rev = self.alloc_tmp();
                let revm = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::BitAnd, sh, a1, m63, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Sub, rev, c64, sh, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BitAnd, revm, rev, m63, 0));
                let p1l = self.alloc_tmp();
                let p1h = self.alloc_tmp();
                let p2l = self.alloc_tmp();
                let p2h = self.alloc_tmp();
                if op == BuiltinIntOp::RotateRight {
                    self.emit_dyn_shift64(false, false, l_lo, l_hi, sh, p1l, p1h);
                    self.emit_dyn_shift64(true, false, l_lo, l_hi, revm, p2l, p2h);
                } else {
                    self.emit_dyn_shift64(true, false, l_lo, l_hi, sh, p1l, p1h);
                    self.emit_dyn_shift64(false, false, l_lo, l_hi, revm, p2l, p2h);
                }
                self.cur_insts
                    .push(MirInst::new(MirOp::BitOr, dst_lo, p1l, p2l, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BitOr, dst_hi, p1h, p2h, 0));
                Ok(())
            }
            _ => Err(format!("unsupported 64-bit MCU builtin {op:?}")),
        }
    }

    fn alloc_tmp(&mut self) -> u16 {
        let r = self.next_reg;
        self.next_reg = self.next_reg.saturating_add(1);
        r
    }

    /// Return `(ptr_reg, len_reg)` for a fat-pointer slice local `_k`.
    fn slice_regs_for_local(&mut self, local: u32) -> (u16, u16) {
        let ptr_reg = self.reg_for_local(local);
        let len_reg = if let Some(&r) = self.slice_len_reg.get(&local) {
            r
        } else {
            let r = self.alloc_tmp();
            self.slice_len_reg.insert(local, r);
            r
        };
        (ptr_reg, len_reg)
    }

    /// Return the dedicated scalar vreg for SROA field `(local, field)`.
    /// Field 0 reuses `reg_for_local(local)` so checked-overflow tuples `(_10.0: i64)` stay unified.
    fn reg_for_field(&mut self, local: u32, field: u32) -> Result<u16, String> {
        if field as usize >= MAX_SROA_FIELDS {
            return Err(format!(
                "SROA field .{field} on local _{local} exceeds limit {MAX_SROA_FIELDS}"
            ));
        }
        if field == 0 {
            let r = self.reg_for_local(local);
            self.sroa_field_regs.insert((local, 0), r);
            return Ok(r);
        }
        if let Some(&r) = self.sroa_field_regs.get(&(local, field)) {
            return Ok(r);
        }
        let r = self.alloc_tmp();
        self.sroa_field_regs.insert((local, field), r);
        Ok(r)
    }

    fn resolve_place_reg(&mut self, p: PlaceRef) -> Result<u16, String> {
        if let Some(f) = p.field {
            if let Some(ty) = p.ty_hint {
                self.sroa_field_types.entry((p.local, f)).or_insert(ty);
                if f == 0 {
                    self.newtype_field0_locals.insert(p.local);
                }
            }
            let arity = self.sroa_arity.entry(p.local).or_insert(0);
            if f + 1 > *arity {
                *arity = f + 1;
            }
            self.reg_for_field(p.local, f)
        } else {
            Ok(self.reg_for_local(p.local))
        }
    }

    fn place_type(&self, p: PlaceRef) -> Option<ScalarTy> {
        if let Some(f) = p.field {
            p.ty_hint
                .or_else(|| self.sroa_field_types.get(&(p.local, f)).copied())
        } else {
            self.local_types
                .get(&p.local)
                .copied()
                .or_else(|| self.sroa_field_types.get(&(p.local, 0)).copied())
        }
    }

    /// Emit a scalar load from raw byte address `addr_reg` for element type `pointee`.
    fn emit_load_from_addr(
        &mut self,
        dst: u16,
        addr_reg: u16,
        pointee: PointeeTy,
    ) -> Result<(), String> {
        match pointee {
            PointeeTy::U8 | PointeeTy::Bool => {
                self.cur_insts
                    .push(MirInst::new(MirOp::Load8, dst, addr_reg, 0, 0));
            }
            PointeeTy::I8 => {
                let tmp = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Load8, tmp, addr_reg, 0, 0));
                self.emit_normalize(dst, tmp, ScalarTy::I8);
            }
            PointeeTy::U16 => {
                self.cur_insts
                    .push(MirInst::new(MirOp::Load16, dst, addr_reg, 0, 0));
            }
            PointeeTy::I16 => {
                let tmp = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Load16, tmp, addr_reg, 0, 0));
                self.emit_normalize(dst, tmp, ScalarTy::I16);
            }
            PointeeTy::U32 | PointeeTy::F32 => {
                self.cur_insts
                    .push(MirInst::new(MirOp::Load32, dst, addr_reg, 0, 0));
            }
            PointeeTy::I32 => {
                let tmp = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Load32, tmp, addr_reg, 0, 0));
                self.emit_normalize(dst, tmp, ScalarTy::I32);
            }
            PointeeTy::U64 | PointeeTy::I64 | PointeeTy::F64 => {
                let zero = self.emit_const(0);
                self.cur_insts
                    .push(MirInst::new(MirOp::Load64, dst, addr_reg, zero, 0));
            }
            PointeeTy::Unit => {
                return Err("cannot load unsized/unit pointee".into());
            }
        }
        Ok(())
    }

    /// Emit a scalar store of `val_reg` to raw byte address `addr_reg` for element type `pointee`.
    fn emit_store_to_addr(
        &mut self,
        addr_reg: u16,
        val_reg: u16,
        pointee: PointeeTy,
    ) -> Result<(), String> {
        match pointee {
            PointeeTy::U8 | PointeeTy::I8 | PointeeTy::Bool => {
                self.cur_insts
                    .push(MirInst::new(MirOp::Store8, 0, addr_reg, val_reg, 0));
            }
            PointeeTy::U16 | PointeeTy::I16 => {
                self.cur_insts
                    .push(MirInst::new(MirOp::Store16, 0, addr_reg, val_reg, 0));
            }
            PointeeTy::U32 | PointeeTy::I32 | PointeeTy::F32 => {
                self.cur_insts
                    .push(MirInst::new(MirOp::Store32, 0, addr_reg, val_reg, 0));
            }
            PointeeTy::U64 | PointeeTy::I64 | PointeeTy::F64 => {
                let zero = self.emit_const(0);
                self.cur_insts
                    .push(MirInst::new(MirOp::Store64, val_reg, addr_reg, zero, 0));
            }
            PointeeTy::Unit => {
                return Err("cannot store unsized/unit pointee".into());
            }
        }
        Ok(())
    }

    /// Lower an SROA fixed-size local array load `_arr[idx]` into `dst`.
    fn emit_sroa_array_load(
        &mut self,
        dst: u16,
        arr_local: u32,
        idx: SliceIndex,
    ) -> Result<(), String> {
        let arity = (*self.sroa_arity.get(&arr_local).ok_or_else(|| {
            format!("indexed load on non-SROA local array _{arr_local}")
        })?) as usize;
        if arity == 0 || arity > MAX_SROA_FIELDS {
            return Err(format!("invalid SROA array arity {arity} on _{arr_local}"));
        }
        match idx {
            SliceIndex::Const(c) => {
                if c < 0 || (c as usize) >= arity {
                    return Err(format!(
                        "constant index {c} out of bounds for SROA array _{arr_local} of len {arity}"
                    ));
                }
                let f = self.reg_for_field(arr_local, c as u32)?;
                self.cur_insts.push(MirInst::new(MirOp::Copy, dst, f, 0, 0));
            }
            SliceIndex::Local(idx_loc) => {
                let idx_reg = self.reg_for_local(idx_loc);
                let f0 = self.reg_for_field(arr_local, 0)?;
                self.cur_insts.push(MirInst::new(MirOp::Copy, dst, f0, 0, 0));
                for k in 1..arity {
                    let ck = self.emit_const(k as i64);
                    let eq = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::CmpEq, eq, idx_reg, ck, 0));
                    let skip = self.alloc_synth_bb() as i64;
                    self.cur_insts
                        .push(MirInst::new(MirOp::BrIfZero, 0, eq, 0, skip));
                    let fk = self.reg_for_field(arr_local, k as u32)?;
                    self.cur_insts.push(MirInst::new(MirOp::Copy, dst, fk, 0, 0));
                    self.cur_insts
                        .push(MirInst::new(MirOp::Label, 0, 0, 0, skip));
                }
            }
        }
        Ok(())
    }

    /// Lower an SROA fixed-size local array store `_arr[idx] = val_reg`.
    fn emit_sroa_array_store(
        &mut self,
        arr_local: u32,
        idx: SliceIndex,
        val_reg: u16,
    ) -> Result<(), String> {
        let arity = (*self.sroa_arity.get(&arr_local).ok_or_else(|| {
            format!("indexed store on non-SROA local array _{arr_local}")
        })?) as usize;
        if arity == 0 || arity > MAX_SROA_FIELDS {
            return Err(format!("invalid SROA array arity {arity} on _{arr_local}"));
        }
        match idx {
            SliceIndex::Const(c) => {
                if c < 0 || (c as usize) >= arity {
                    return Err(format!(
                        "constant index {c} out of bounds for SROA array _{arr_local} of len {arity}"
                    ));
                }
                let f = self.reg_for_field(arr_local, c as u32)?;
                self.cur_insts
                    .push(MirInst::new(MirOp::Copy, f, val_reg, 0, 0));
            }
            SliceIndex::Local(idx_loc) => {
                let idx_reg = self.reg_for_local(idx_loc);
                for k in 0..arity {
                    let ck = self.emit_const(k as i64);
                    let eq = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::CmpEq, eq, idx_reg, ck, 0));
                    let skip = self.alloc_synth_bb() as i64;
                    self.cur_insts
                        .push(MirInst::new(MirOp::BrIfZero, 0, eq, 0, skip));
                    let fk = self.reg_for_field(arr_local, k as u32)?;
                    self.cur_insts
                        .push(MirInst::new(MirOp::Copy, fk, val_reg, 0, 0));
                    self.cur_insts
                        .push(MirInst::new(MirOp::Label, 0, 0, 0, skip));
                }
            }
        }
        Ok(())
    }

    /// Lower a slice element load `(*_slice_local)[idx]` into `dst`.
    fn emit_slice_load(
        &mut self,
        dst: u16,
        slice_local: u32,
        idx: SliceIndex,
    ) -> Result<(), String> {
        let Some(ScalarTy::Slice(pt)) = self.local_types.get(&slice_local).copied() else {
            return Err(format!(
                "indexed load on non-slice local _{slice_local}"
            ));
        };
        let (ptr_reg, _) = self.slice_regs_for_local(slice_local);
        let idx_reg = match idx {
            SliceIndex::Local(l) => self.reg_for_local(l),
            SliceIndex::Const(c) => self.emit_const(c),
        };
        if matches!(pt, PointeeTy::U64 | PointeeTy::I64 | PointeeTy::F64) {
            self.cur_insts
                .push(MirInst::new(MirOp::Load64, dst, ptr_reg, idx_reg, 0));
            return Ok(());
        }
        let elem_sz = pt
            .byte_size()
            .ok_or_else(|| format!("unsized slice element {:?}", pt))?;
        let offset = if elem_sz == 1 {
            idx_reg
        } else {
            let sh = self.emit_const(elem_sz.trailing_zeros() as i64);
            let scaled = self.alloc_tmp();
            self.cur_insts
                .push(MirInst::new(MirOp::Shl, scaled, idx_reg, sh, 0));
            scaled
        };
        let addr = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::Add, addr, ptr_reg, offset, 0));
        self.emit_load_from_addr(dst, addr, pt)
    }

    /// Lower a slice element store `(*_slice_local)[idx] = val_reg`.
    fn emit_slice_store(
        &mut self,
        slice_local: u32,
        idx: SliceIndex,
        val_reg: u16,
    ) -> Result<(), String> {
        let Some(ScalarTy::Slice(pt)) = self.local_types.get(&slice_local).copied() else {
            return Err(format!(
                "indexed store on non-slice local _{slice_local}"
            ));
        };
        let (ptr_reg, _) = self.slice_regs_for_local(slice_local);
        let idx_reg = match idx {
            SliceIndex::Local(l) => self.reg_for_local(l),
            SliceIndex::Const(c) => self.emit_const(c),
        };
        if matches!(pt, PointeeTy::U64 | PointeeTy::I64 | PointeeTy::F64) {
            self.cur_insts
                .push(MirInst::new(MirOp::Store64, val_reg, ptr_reg, idx_reg, 0));
            return Ok(());
        }
        let elem_sz = pt
            .byte_size()
            .ok_or_else(|| format!("unsized slice element {:?}", pt))?;
        let offset = if elem_sz == 1 {
            idx_reg
        } else {
            let sh = self.emit_const(elem_sz.trailing_zeros() as i64);
            let scaled = self.alloc_tmp();
            self.cur_insts
                .push(MirInst::new(MirOp::Shl, scaled, idx_reg, sh, 0));
            scaled
        };
        let addr = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::Add, addr, ptr_reg, offset, 0));
        self.emit_store_to_addr(addr, val_reg, pt)
    }

    /// Load from a raw pointer local `(*_ptr_local)` using `Load8`/`Load32`/`Load64`.
    fn emit_load_from_ptr(
        &mut self,
        dst: u16,
        ptr_local: u32,
        hint_ty: Option<ScalarTy>,
    ) -> Result<(), String> {
        let pointee = match self.local_types.get(&ptr_local).copied() {
            Some(ScalarTy::Ptr(pt)) if pt != PointeeTy::Unit => pt,
            _ => match hint_ty {
                Some(ScalarTy::U8) => PointeeTy::U8,
                Some(ScalarTy::I8) => PointeeTy::I8,
                Some(ScalarTy::U16) => PointeeTy::U16,
                Some(ScalarTy::I16) => PointeeTy::I16,
                Some(ScalarTy::Bool) => PointeeTy::Bool,
                Some(ScalarTy::U32) => PointeeTy::U32,
                Some(ScalarTy::I32) => PointeeTy::I32,
                Some(ScalarTy::F32) => PointeeTy::F32,
                Some(ScalarTy::U64) => PointeeTy::U64,
                Some(ScalarTy::I64) => PointeeTy::I64,
                Some(ScalarTy::F64) => PointeeTy::F64,
                _ => {
                    return Err(format!(
                        "unsupported pointer deref load from local _{ptr_local}"
                    ));
                }
            },
        };
        let ptr_reg = self.reg_for_local(ptr_local);
        self.emit_load_from_addr(dst, ptr_reg, pointee)
    }

    /// Store to a raw pointer local `(*_ptr_local) = val_reg` using `Store8`/`Store32`/`Store64`.
    fn emit_store_to_ptr(&mut self, ptr_local: u32, val_reg: u16) -> Result<(), String> {
        let pointee = match self.local_types.get(&ptr_local).copied() {
            Some(ScalarTy::Ptr(pt)) => pt,
            _ => {
                return Err(format!(
                    "unsupported pointer deref store to local _{ptr_local}"
                ));
            }
        };
        let ptr_reg = self.reg_for_local(ptr_local);
        self.emit_store_to_addr(ptr_reg, val_reg, pointee)
    }

    /// Lower raw pointer arithmetic, casts, and reads/writes
    /// (`ptr.add(n)`, `ptr.sub(n)`, `ptr.byte_add(n)`, `ptr.cast::<U>()`, `ptr.read_unaligned()`, `ptr.write_unaligned(v)`).
    fn emit_builtin_ptr_op(
        &mut self,
        dst: u16,
        op: BuiltinPtrOp,
        pt: PointeeTy,
        args: &[u16],
    ) -> Result<(), String> {
        match op {
            BuiltinPtrOp::Cast => {
                if args.len() != 1 {
                    return Err(format!("ptr cast expects 1 arg, got {}", args.len()));
                }
                self.cur_insts
                    .push(MirInst::new(MirOp::Copy, dst, args[0], 0, 0));
                return Ok(());
            }
            BuiltinPtrOp::Read => {
                if args.len() != 1 {
                    return Err(format!("ptr read expects 1 arg, got {}", args.len()));
                }
                return self.emit_load_from_addr(dst, args[0], pt);
            }
            BuiltinPtrOp::Write => {
                if args.len() != 2 {
                    return Err(format!("ptr write expects 2 args, got {}", args.len()));
                }
                return self.emit_store_to_addr(args[0], args[1], pt);
            }
            BuiltinPtrOp::CopyNonOverlapping | BuiltinPtrOp::CopyFromNonOverlapping => {
                if args.len() != 3 {
                    return Err(format!(
                        "ptr copy_nonoverlapping expects 3 args, got {}",
                        args.len()
                    ));
                }
                let (src_ptr, dst_ptr, count) = if op == BuiltinPtrOp::CopyNonOverlapping {
                    (args[0], args[1], args[2])
                } else {
                    (args[1], args[0], args[2])
                };
                let elem_sz = pt
                    .byte_size()
                    .ok_or_else(|| format!("unsized pointee {:?} in copy_nonoverlapping", pt))?;
                let i = self.alloc_tmp();
                self.cur_insts.push(MirInst::new(MirOp::ConstI64, i, 0, 0, 0));
                let one = self.emit_const(1);
                let lbl_hdr = self.alloc_synth_bb() as i64;
                let lbl_exit = self.alloc_synth_bb() as i64;
                self.cur_insts
                    .push(MirInst::new(MirOp::Label, 0, 0, 0, lbl_hdr));
                let cond = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpLtU, cond, i, count, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BrIfZero, 0, cond, 0, lbl_exit));
                let off = if elem_sz == 1 {
                    i
                } else {
                    let sh = self.emit_const(elem_sz.trailing_zeros() as i64);
                    let scaled = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::Shl, scaled, i, sh, 0));
                    scaled
                };
                let s_addr = self.alloc_tmp();
                let d_addr = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Add, s_addr, src_ptr, off, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Add, d_addr, dst_ptr, off, 0));
                let val = self.alloc_tmp();
                self.emit_load_from_addr(val, s_addr, pt)?;
                self.emit_store_to_addr(d_addr, val, pt)?;
                self.cur_insts.push(MirInst::new(MirOp::Add, i, i, one, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Jmp, 0, 0, 0, lbl_hdr));
                self.cur_insts
                    .push(MirInst::new(MirOp::Label, 0, 0, 0, lbl_exit));
                self.cur_insts
                    .push(MirInst::new(MirOp::ConstI64, dst, 0, 0, 0));
                return Ok(());
            }
            BuiltinPtrOp::WriteBytes => {
                if args.len() != 3 {
                    return Err(format!("ptr write_bytes expects 3 args, got {}", args.len()));
                }
                let (dst_ptr, val_u8, count) = (args[0], args[1], args[2]);
                let elem_sz = pt
                    .byte_size()
                    .ok_or_else(|| format!("unsized pointee {:?} in write_bytes", pt))?;
                let total_bytes = if elem_sz == 1 {
                    count
                } else {
                    let sh = self.emit_const(elem_sz.trailing_zeros() as i64);
                    let scaled = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::Shl, scaled, count, sh, 0));
                    scaled
                };
                let i = self.alloc_tmp();
                self.cur_insts.push(MirInst::new(MirOp::ConstI64, i, 0, 0, 0));
                let one = self.emit_const(1);
                let lbl_hdr = self.alloc_synth_bb() as i64;
                let lbl_exit = self.alloc_synth_bb() as i64;
                self.cur_insts
                    .push(MirInst::new(MirOp::Label, 0, 0, 0, lbl_hdr));
                let cond = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpLtU, cond, i, total_bytes, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BrIfZero, 0, cond, 0, lbl_exit));
                let d_addr = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Add, d_addr, dst_ptr, i, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Store8, 0, d_addr, val_u8, 0));
                self.cur_insts.push(MirInst::new(MirOp::Add, i, i, one, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Jmp, 0, 0, 0, lbl_hdr));
                self.cur_insts
                    .push(MirInst::new(MirOp::Label, 0, 0, 0, lbl_exit));
                self.cur_insts
                    .push(MirInst::new(MirOp::ConstI64, dst, 0, 0, 0));
                return Ok(());
            }
            _ => {}
        }
        if args.len() != 2 {
            return Err(format!("ptr op expects 2 args, got {}", args.len()));
        }
        let (is_sub, scale) = match op {
            BuiltinPtrOp::Add => (
                false,
                pt.byte_size()
                    .ok_or_else(|| format!("unsized pointee {:?} in ptr add", pt))?,
            ),
            BuiltinPtrOp::Sub => (
                true,
                pt.byte_size()
                    .ok_or_else(|| format!("unsized pointee {:?} in ptr sub", pt))?,
            ),
            BuiltinPtrOp::ByteAdd => (false, 1),
            BuiltinPtrOp::ByteSub => (true, 1),
            BuiltinPtrOp::Cast
            | BuiltinPtrOp::Read
            | BuiltinPtrOp::Write
            | BuiltinPtrOp::CopyNonOverlapping
            | BuiltinPtrOp::CopyFromNonOverlapping
            | BuiltinPtrOp::WriteBytes => unreachable!(),
        };
        let offset_reg = if scale == 1 {
            args[1]
        } else {
            let shift = self.emit_const(scale.trailing_zeros() as i64);
            let scaled = self.alloc_tmp();
            self.cur_insts
                .push(MirInst::new(MirOp::Shl, scaled, args[1], shift, 0));
            scaled
        };
        let mir_op = if is_sub { MirOp::Sub } else { MirOp::Add };
        self.cur_insts
            .push(MirInst::new(mir_op, dst, args[0], offset_reg, 0));
        Ok(())
    }

    /// IEEE-754 `!is_nan(a)`: `(a & i64::MAX) <= 0x7FF0_0000_0000_0000`.
    fn emit_f64_not_nan(&mut self, a: u16) -> u16 {
        let abs_mask = self.emit_const(i64::MAX);
        let inf_bits = self.emit_const(0x7FF0_0000_0000_0000_u64 as i64);
        let abs_val = self.alloc_tmp();
        let res = self.alloc_tmp();
        self.cur_insts
            .push(MirInst::new(MirOp::BitAnd, abs_val, a, abs_mask, 0));
        self.cur_insts
            .push(MirInst::new(MirOp::CmpLe, res, abs_val, inf_bits, 0));
        res
    }

    /// IEEE-754 `f64` comparisons (`Lt`/`Le`/`Gt`/`Ge`/`Eq`/`Ne`), NaN-compliant.
    fn emit_f64_cmp(&mut self, dst: u16, op_name: &str, a: u16, b: u16) {
        match op_name {
            "Lt" => {
                self.cur_insts
                    .push(MirInst::new(MirOp::FCmpLt64, dst, a, b, 0));
            }
            "Gt" => {
                self.cur_insts
                    .push(MirInst::new(MirOp::FCmpLt64, dst, b, a, 0));
            }
            "Le" | "Ge" => {
                let (x, y) = if op_name == "Le" { (b, a) } else { (a, b) };
                let gt = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::FCmpLt64, gt, x, y, 0));
                let zero = self.emit_const(0);
                let not_gt = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, not_gt, gt, zero, 0));
                let ok_a = self.emit_f64_not_nan(a);
                let ok_b = self.emit_f64_not_nan(b);
                let ok_ab = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::BitAnd, ok_ab, ok_a, ok_b, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BitAnd, dst, not_gt, ok_ab, 0));
            }
            "Eq" | "Ne" => {
                let lt = self.alloc_tmp();
                let gt = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::FCmpLt64, lt, a, b, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::FCmpLt64, gt, b, a, 0));
                let any_ord_ne = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::BitOr, any_ord_ne, lt, gt, 0));
                let zero = self.emit_const(0);
                let neither = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, neither, any_ord_ne, zero, 0));
                let ok_a = self.emit_f64_not_nan(a);
                let ok_b = self.emit_f64_not_nan(b);
                let ok_ab = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::BitAnd, ok_ab, ok_a, ok_b, 0));
                if op_name == "Eq" {
                    self.cur_insts
                        .push(MirInst::new(MirOp::BitAnd, dst, neither, ok_ab, 0));
                } else {
                    let eq = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::BitAnd, eq, neither, ok_ab, 0));
                    self.cur_insts
                        .push(MirInst::new(MirOp::CmpEq, dst, eq, zero, 0));
                }
            }
            _ => {}
        }
    }

    /// Lower an operand (`const ...`, `copy _N`, `move _N`, `copy (*_N)[_M]`, `copy (*_N)`, `move (_N.1: i64)`, `_N`) into a register.
    fn lower_operand(&mut self, op_str: &str) -> Result<u16, String> {
        let t = op_str.trim();
        if t.starts_with("const ") {
            let val = parse_mir_const(t)?;
            let tmp = self.alloc_tmp();
            self.cur_insts
                .push(MirInst::new(MirOp::ConstI64, tmp, 0, 0, val));
            return Ok(tmp);
        }
        if let Some((slice_loc, idx)) = extract_slice_index(t) {
            let tmp = self.alloc_tmp();
            self.emit_slice_load(tmp, slice_loc, idx)?;
            return Ok(tmp);
        }
        if let Some((arr_loc, idx)) = extract_local_array_index(t) {
            let tmp = self.alloc_tmp();
            self.emit_sroa_array_load(tmp, arr_loc, idx)?;
            return Ok(tmp);
        }
        if let Some(ptr_loc) = extract_deref_local(t) {
            if let Some(&orig_loc) = self.ref_alias.get(&ptr_loc) {
                return Ok(self.reg_for_local(orig_loc));
            }
            let tmp = self.alloc_tmp();
            self.emit_load_from_ptr(tmp, ptr_loc, None)?;
            return Ok(tmp);
        }
        if let Some(place) = extract_place(t) {
            return self.resolve_place_reg(place);
        }
        if let Ok(val) = parse_mir_const(t) {
            let tmp = self.alloc_tmp();
            self.cur_insts
                .push(MirInst::new(MirOp::ConstI64, tmp, 0, 0, val));
            return Ok(tmp);
        }
        Err(format!("unsupported MIR operand '{t}'"))
    }

    /// Inline a zero-sized closure combinator (`Option::map`, `Option::and_then`,
    /// `Option::unwrap_or_else`, `Option::is_some_and`, `Result::map`, `Result::unwrap_or_else`)
    /// directly into the caller's CFG, splicing the closure's lowered basic blocks.
    fn emit_inlined_closure_combinator(
        &mut self,
        dst_local: u32,
        comb: BuiltinClosureCombinator,
        opt_arg: &str,
        closure_key: &str,
        bb_cont: u32,
    ) -> Result<(), String> {
        if self.inline_depth >= 8 {
            return Err("closure inlining recursion limit exceeded".into());
        }
        let closure = self
            .closures
            .get(closure_key)
            .ok_or_else(|| format!("unknown zero-sized closure '{closure_key}'"))?;

        // Extract receiver `(tag_reg, payload_reg)` from `opt_arg`
        let recv_place = extract_place(opt_arg)
            .ok_or_else(|| format!("unsupported combinator receiver '{opt_arg}'"))?;
        if recv_place.field.is_some() {
            return Err(format!("unexpected field projection on combinator receiver '{opt_arg}'"));
        }
        let recv_loc = self
            .ref_alias
            .get(&recv_place.local)
            .copied()
            .unwrap_or(recv_place.local);
        if self.sroa_arity.get(&recv_loc) != Some(&2) && !self.enum_sroa_locals.contains(&recv_loc) {
            return Err(format!("combinator receiver _{recv_loc} is not an SROA Option/Result"));
        }
        let recv_tag = self.reg_for_field(recv_loc, 0)?;
        let recv_payload = self.reg_for_field(recv_loc, 1)?;

        // Lower closure body into its own fresh blocks
        let lc = lower_closure_blocks(closure, self.closures, self.inline_depth + 1)?;
        if lc.blocks.is_empty() {
            return Err(format!("closure '{closure_key}' has no basic blocks"));
        }

        // Validate arg/return arity compatibility
        match comb {
            BuiltinClosureCombinator::OptionUnwrapOrElse => {
                if !lc.arg_regs.is_empty() {
                    return Err("Option::unwrap_or_else closure must take 0 args".into());
                }
                if lc.ret_regs.len() != 1 {
                    return Err("Option::unwrap_or_else closure must return a scalar".into());
                }
            }
            BuiltinClosureCombinator::OptionMap
            | BuiltinClosureCombinator::OptionIsSomeAnd
            | BuiltinClosureCombinator::ResultMap
            | BuiltinClosureCombinator::ResultUnwrapOrElse => {
                if lc.arg_regs.len() != 1 {
                    return Err("combinator closure must take 1 scalar arg".into());
                }
                if lc.ret_regs.len() != 1 {
                    return Err("combinator closure must return a scalar".into());
                }
            }
            BuiltinClosureCombinator::OptionAndThen => {
                if lc.arg_regs.len() != 1 {
                    return Err("Option::and_then closure must take 1 scalar arg".into());
                }
                if lc.ret_regs.len() != 2 || !matches!(lc.ret_ty, ClosureRetTy::Option(_)) {
                    return Err("Option::and_then closure must return Option<U>".into());
                }
            }
        }

        // Reserve register range and synthetic basic block IDs in caller
        let reg_offset = self.next_reg;
        self.next_reg = self
            .next_reg
            .checked_add(lc.reg_count)
            .ok_or_else(|| "register overflow while inlining closure".to_string())?;

        let mut bb_map: HashMap<u32, u32> = HashMap::new();
        for blk in &lc.blocks {
            let synth = self.next_synth_bb;
            self.next_synth_bb += 1;
            bb_map.insert(blk.bb, synth);
        }
        let closure_entry_bb = bb_map[&lc.entry_bb];
        let zero = self.emit_const(0);

        // Emit branch preamble in caller's current block and determine return destination regs
        let ret_dst_regs: Vec<u16> = match comb {
            BuiltinClosureCombinator::OptionMap => {
                let dst_tag = self.reg_for_field(dst_local, 0)?;
                let dst_payload = self.reg_for_field(dst_local, 1)?;
                self.sroa_arity.insert(dst_local, 2);
                self.sroa_field_types.insert((dst_local, 0), ScalarTy::I64);
                if let ClosureRetTy::Scalar(rty) = lc.ret_ty {
                    self.sroa_field_types.insert((dst_local, 1), rty);
                }
                self.enum_sroa_locals.insert(dst_local);

                self.cur_insts
                    .push(MirInst::new(MirOp::Copy, dst_tag, recv_tag, 0, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::ConstI64, dst_payload, 0, 0, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BrIfZero, 0, recv_tag, 0, bb_cont as i64));
                let arg_dst = lc.arg_regs[0].saturating_add(reg_offset);
                self.cur_insts
                    .push(MirInst::new(MirOp::Copy, arg_dst, recv_payload, 0, 0));
                if let Some(&aty) = lc.arg_tys.first() {
                    if aty.is_narrow_int() || aty == ScalarTy::Bool {
                        self.emit_normalize(arg_dst, arg_dst, aty);
                    }
                }
                self.cur_insts
                    .push(MirInst::new(MirOp::Jmp, 0, 0, 0, closure_entry_bb as i64));
                vec![dst_payload]
            }
            BuiltinClosureCombinator::OptionAndThen => {
                let dst_tag = self.reg_for_field(dst_local, 0)?;
                let dst_payload = self.reg_for_field(dst_local, 1)?;
                self.sroa_arity.insert(dst_local, 2);
                self.sroa_field_types.insert((dst_local, 0), ScalarTy::I64);
                if let ClosureRetTy::Option(inner) = lc.ret_ty {
                    self.sroa_field_types.insert((dst_local, 1), inner);
                }
                self.enum_sroa_locals.insert(dst_local);

                self.cur_insts
                    .push(MirInst::new(MirOp::ConstI64, dst_tag, 0, 0, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::ConstI64, dst_payload, 0, 0, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BrIfZero, 0, recv_tag, 0, bb_cont as i64));
                let arg_dst = lc.arg_regs[0].saturating_add(reg_offset);
                self.cur_insts
                    .push(MirInst::new(MirOp::Copy, arg_dst, recv_payload, 0, 0));
                if let Some(&aty) = lc.arg_tys.first() {
                    if aty.is_narrow_int() || aty == ScalarTy::Bool {
                        self.emit_normalize(arg_dst, arg_dst, aty);
                    }
                }
                self.cur_insts
                    .push(MirInst::new(MirOp::Jmp, 0, 0, 0, closure_entry_bb as i64));
                vec![dst_tag, dst_payload]
            }
            BuiltinClosureCombinator::OptionUnwrapOrElse => {
                let dst_reg = self.reg_for_local(dst_local);
                self.cur_insts
                    .push(MirInst::new(MirOp::Copy, dst_reg, recv_payload, 0, 0));
                let is_none = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, is_none, recv_tag, zero, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BrIfZero, 0, is_none, 0, bb_cont as i64));
                self.cur_insts
                    .push(MirInst::new(MirOp::Jmp, 0, 0, 0, closure_entry_bb as i64));
                vec![dst_reg]
            }
            BuiltinClosureCombinator::OptionIsSomeAnd => {
                let dst_reg = self.reg_for_local(dst_local);
                self.cur_insts
                    .push(MirInst::new(MirOp::ConstI64, dst_reg, 0, 0, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BrIfZero, 0, recv_tag, 0, bb_cont as i64));
                let arg_dst = lc.arg_regs[0].saturating_add(reg_offset);
                self.cur_insts
                    .push(MirInst::new(MirOp::Copy, arg_dst, recv_payload, 0, 0));
                if let Some(&aty) = lc.arg_tys.first() {
                    if aty.is_narrow_int() || aty == ScalarTy::Bool {
                        self.emit_normalize(arg_dst, arg_dst, aty);
                    }
                }
                self.cur_insts
                    .push(MirInst::new(MirOp::Jmp, 0, 0, 0, closure_entry_bb as i64));
                vec![dst_reg]
            }
            BuiltinClosureCombinator::ResultMap => {
                let dst_tag = self.reg_for_field(dst_local, 0)?;
                let dst_payload = self.reg_for_field(dst_local, 1)?;
                self.sroa_arity.insert(dst_local, 2);
                self.sroa_field_types.insert((dst_local, 0), ScalarTy::I64);
                if let ClosureRetTy::Scalar(rty) = lc.ret_ty {
                    self.sroa_field_types.insert((dst_local, 1), rty);
                }
                self.enum_sroa_locals.insert(dst_local);

                self.cur_insts
                    .push(MirInst::new(MirOp::Copy, dst_tag, recv_tag, 0, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Copy, dst_payload, recv_payload, 0, 0));
                let is_ok = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpEq, is_ok, recv_tag, zero, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::BrIfZero, 0, is_ok, 0, bb_cont as i64));
                let arg_dst = lc.arg_regs[0].saturating_add(reg_offset);
                self.cur_insts
                    .push(MirInst::new(MirOp::Copy, arg_dst, recv_payload, 0, 0));
                if let Some(&aty) = lc.arg_tys.first() {
                    if aty.is_narrow_int() || aty == ScalarTy::Bool {
                        self.emit_normalize(arg_dst, arg_dst, aty);
                    }
                }
                self.cur_insts
                    .push(MirInst::new(MirOp::Jmp, 0, 0, 0, closure_entry_bb as i64));
                vec![dst_payload]
            }
            BuiltinClosureCombinator::ResultUnwrapOrElse => {
                let dst_reg = self.reg_for_local(dst_local);
                self.cur_insts
                    .push(MirInst::new(MirOp::Copy, dst_reg, recv_payload, 0, 0));
                // tag == 0 means Ok -> skip closure; tag != 0 means Err -> run closure with Err payload
                self.cur_insts
                    .push(MirInst::new(MirOp::BrIfZero, 0, recv_tag, 0, bb_cont as i64));
                let arg_dst = lc.arg_regs[0].saturating_add(reg_offset);
                self.cur_insts
                    .push(MirInst::new(MirOp::Copy, arg_dst, recv_payload, 0, 0));
                if let Some(&aty) = lc.arg_tys.first() {
                    if aty.is_narrow_int() || aty == ScalarTy::Bool {
                        self.emit_normalize(arg_dst, arg_dst, aty);
                    }
                }
                self.cur_insts
                    .push(MirInst::new(MirOp::Jmp, 0, 0, 0, closure_entry_bb as i64));
                vec![dst_reg]
            }
        };

        // Splice remapped closure blocks into `self.inlined_blocks`
        for blk in lc.blocks {
            let new_bb = bb_map[&blk.bb];
            let mut new_insts = Vec::with_capacity(blk.insts.len() + 2);
            for mut inst in blk.insts {
                if inst.op == MirOp::Ret as u16 {
                    for (&dst_r, &src_r) in ret_dst_regs.iter().zip(lc.ret_regs.iter()) {
                        let mapped_src = src_r.saturating_add(reg_offset);
                        new_insts.push(MirInst::new(MirOp::Copy, dst_r, mapped_src, 0, 0));
                    }
                    new_insts.push(MirInst::new(MirOp::Jmp, 0, 0, 0, bb_cont as i64));
                } else {
                    remap_inst_regs(&mut inst, reg_offset);
                    if inst.op == MirOp::Jmp as u16 || inst.op == MirOp::BrIfZero as u16 {
                        let old_target = inst.imm as u32;
                        let &mapped_target = bb_map.get(&old_target).ok_or_else(|| {
                            format!("jump to undefined bb{old_target} in closure '{closure_key}'")
                        })?;
                        inst.imm = mapped_target as i64;
                    }
                    new_insts.push(inst);
                }
            }
            self.inlined_blocks.push(LoweredBlock {
                bb: new_bb,
                insts: new_insts,
                call_sites: blk.call_sites,
            });
        }

        Ok(())
    }

    /// Parse and lower all local declarations and `bbN: { ... }` blocks from a raw MIR body string.
    fn lower_body_text(&mut self, body: &str) -> Result<(), String> {
        let mut in_bb = false;
        let mut cur_bb = 0u32;
        let mut skip_cleanup_bb = false;
        let mut stmt_buf = String::new();

        for raw_line in body.lines() {
            let line = strip_line_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }

            if !in_bb {
                if let Some(rest) = line
                    .strip_prefix("let mut ")
                    .or_else(|| line.strip_prefix("let "))
                {
                    if let Some(colon) = rest.find(':') {
                        let lhs = rest[..colon].trim();
                        let ty_str = rest[colon + 1..].trim().trim_end_matches(';').trim();
                        if let Some(loc) = parse_local_index(lhs) {
                            self.local_raw_types.insert(loc, ty_str.to_string());
                            if let Some(ty) = ScalarTy::parse(ty_str) {
                                self.local_types.insert(loc, ty);
                            } else if let Some(inner) = parse_option_type(ty_str) {
                                if is_mcu_32bit_mode() && is_unsupported_mcu_compound_inner(inner) {
                                    return Err(format!("unsupported MCU Option local _{loc}: {ty_str}"));
                                }
                                self.sroa_arity.insert(loc, 2);
                                self.sroa_field_types.insert((loc, 0), ScalarTy::I64);
                                self.sroa_field_types.insert((loc, 1), inner);
                                self.enum_sroa_locals.insert(loc);
                            } else if let Some((ok_ty, err_ty)) = parse_result_type(ty_str) {
                                if is_mcu_32bit_mode()
                                    && (is_unsupported_mcu_compound_inner(ok_ty)
                                        || is_unsupported_mcu_compound_inner(err_ty))
                                {
                                    return Err(format!("unsupported MCU Result local _{loc}: {ty_str}"));
                                }
                                self.sroa_arity.insert(loc, 2);
                                self.sroa_field_types.insert((loc, 0), ScalarTy::I64);
                                self.sroa_field_types.insert((loc, 1), ok_ty);
                                self.enum_sroa_locals.insert(loc);
                            } else if let Some(inner) = parse_poll_type(ty_str) {
                                if is_mcu_32bit_mode() && is_unsupported_mcu_compound_inner(inner) {
                                    return Err(format!("unsupported MCU Poll local _{loc}: {ty_str}"));
                                }
                                self.sroa_arity.insert(loc, 2);
                                self.sroa_field_types.insert((loc, 0), ScalarTy::I64);
                                self.sroa_field_types.insert((loc, 1), inner);
                                self.enum_sroa_locals.insert(loc);
                            } else if let Some(ty) = parse_range_type(ty_str) {
                                if is_mcu_32bit_mode() && is_unsupported_mcu_compound_inner(ty) {
                                    return Err(format!("unsupported MCU Range local _{loc}: {ty_str}"));
                                }
                                self.sroa_arity.insert(loc, 2);
                                self.sroa_field_types.insert((loc, 0), ty);
                                self.sroa_field_types.insert((loc, 1), ty);
                            } else if let Some(ty) = parse_tuple_type(ty_str) {
                                if is_mcu_32bit_mode()
                                    && ty.iter().any(|t| t.is_pair64_mcu())
                                    && !(ty.len() == 2
                                        && ty[0].is_pair64_mcu()
                                        && ty[1] == ScalarTy::Bool)
                                {
                                    return Err(format!(
                                        "unsupported 64-bit tuple local _{loc}: {ty_str} on MCU"
                                    ));
                                }
                                self.sroa_arity.insert(loc, ty.len() as u32);
                                for (f_idx, f_ty) in ty.into_iter().enumerate() {
                                    self.sroa_field_types.insert((loc, f_idx as u32), f_ty);
                                }
                            }
                        }
                    }
                    continue;
                }

                if line.starts_with("bb") && line.ends_with('{') {
                    let bb_tok: String = line
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric())
                        .collect();
                    let bb = parse_bb_index(&bb_tok)
                        .ok_or_else(|| format!("invalid basic block header '{line}'"))?;
                    in_bb = true;
                    cur_bb = bb;
                    skip_cleanup_bb = line.contains("(cleanup)");
                    self.cur_insts.clear();
                    self.cur_calls.clear();
                    stmt_buf.clear();
                }
            } else {
                if line == "}" {
                    if !skip_cleanup_bb {
                        if !stmt_buf.trim().is_empty() {
                            self.lower_statement(&stmt_buf)?;
                            stmt_buf.clear();
                        }
                        let insts = std::mem::take(&mut self.cur_insts);
                        let call_sites = std::mem::take(&mut self.cur_calls);
                        self.blocks.push(LoweredBlock {
                            bb: cur_bb,
                            insts,
                            call_sites,
                        });
                    } else {
                        stmt_buf.clear();
                    }
                    in_bb = false;
                    skip_cleanup_bb = false;
                    continue;
                }
                if skip_cleanup_bb {
                    continue;
                }
                if !stmt_buf.is_empty() {
                    stmt_buf.push(' ');
                }
                stmt_buf.push_str(line);
                if line.ends_with(';') {
                    self.lower_statement(&stmt_buf)?;
                    stmt_buf.clear();
                }
            }
        }
        Ok(())
    }

    /// Extract a target basic block after a keyword like `"success:"`, `"return:"`, or `"real:"`.
    fn extract_named_bb(rhs: &str, key: &str) -> Option<u32> {
        let pos = rhs.find(key)?;
        let after = rhs[pos + key.len()..].trim();
        let bb_tok: String = after
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric())
            .collect();
        parse_bb_index(&bb_tok)
    }

    fn lower_statement(&mut self, stmt: &str) -> Result<(), String> {
        let s = stmt.trim().trim_end_matches(';').trim();
        if s.is_empty()
            || s.starts_with("StorageLive(")
            || s.starts_with("StorageDead(")
            || s.starts_with("FakeRead(")
            || s.starts_with("AscribeUserType(")
            || s.starts_with("PlaceMention(")
            || s.starts_with("Retag(")
            || s.starts_with("Coverage(")
            || s == "ConstEvalCounter"
            || s == "nop"
        {
            return Ok(());
        }

        // Terminator: return
        if s == "return" {
            let ret_reg = self.reg_for_local(0);
            let ret_ty = self.local_types.get(&0).copied();
            if is_hw_f32_mcu_mode() && ret_ty == Some(ScalarTy::F32) {
                self.cur_insts
                    .push(MirInst::new(MirOp::FRet32, 0, ret_reg, 0, 0));
            } else if ret_ty.map(|t| t.is_pair64_mcu()).unwrap_or(false) {
                let ret_hi = self.hi_for_local(0);
                self.cur_insts
                    .push(MirInst::new(MirOp::Ret2, 0, ret_reg, ret_hi, 0));
            } else {
                self.cur_insts
                    .push(MirInst::new(MirOp::Ret, 0, ret_reg, 0, 0));
            }
            return Ok(());
        }

        // Terminator: unreachable / resume / abort
        if s == "unreachable" || s == "resume" || s == "abort" {
            return Ok(());
        }

        // Terminator: goto -> bbZ
        if let Some(rest) = s.strip_prefix("goto") {
            let target = rest
                .trim()
                .strip_prefix("->")
                .ok_or_else(|| format!("malformed goto '{s}'"))?
                .trim();
            let bb = parse_bb_index(target)
                .ok_or_else(|| format!("invalid goto target '{target}'"))?;
            self.cur_insts
                .push(MirInst::new(MirOp::Jmp, 0, 0, 0, bb as i64));
            return Ok(());
        }

        // Terminator: falseEdge -> [real: bbX, imaginary: bbY]
        //             falseUnwind -> [real: bbX, unwind: ...]
        if s.starts_with("falseEdge") || s.starts_with("falseUnwind") {
            if let Some(arrow) = s.find("->") {
                if let Some(bb) = Self::extract_named_bb(&s[arrow + 2..], "real:") {
                    self.cur_insts
                        .push(MirInst::new(MirOp::Jmp, 0, 0, 0, bb as i64));
                    return Ok(());
                }
            }
            return Err(format!("could not find real target in '{s}'"));
        }

        // Terminator: assert(...) -> [success: bbX, unwind ...]
        if s.starts_with("assert(") {
            if let Some(arrow) = s.rfind("->") {
                if let Some(bb) = Self::extract_named_bb(&s[arrow + 2..], "success:") {
                    self.cur_insts
                        .push(MirInst::new(MirOp::Jmp, 0, 0, 0, bb as i64));
                    return Ok(());
                }
            }
            return Err(format!("could not find success target in assert '{s}'"));
        }

        // Terminator: switchInt(move _5) -> [0: bb5, otherwise: bb2]
        //             switchInt(copy _1) -> [9: bb2, 10: bb2, ..., otherwise: bb1]
        if let Some(rest) = s.strip_prefix("switchInt(") {
            let arrow = rest
                .find("->")
                .ok_or_else(|| format!("missing '->' in switchInt '{s}'"))?;
            let discr_part = rest[..arrow].trim();
            let discr_str = discr_part
                .strip_suffix(')')
                .ok_or_else(|| format!("missing ')' in switchInt '{s}'"))?
                .trim();
            let discr_ty = extract_place(discr_str).and_then(|p| self.place_type(p));
            let is_pair64_discr = discr_ty.map(|t| t.is_pair64_mcu()).unwrap_or(false);
            let (discr_reg, discr_hi) = if is_pair64_discr {
                let (lo, hi) = self.lower_operand_pair64(discr_str)?;
                (lo, Some(hi))
            } else {
                (self.lower_operand(discr_str)?, None)
            };

            let targets_part = rest[arrow + 2..].trim();
            let inner = targets_part
                .strip_prefix('[')
                .and_then(|x| x.strip_suffix(']'))
                .ok_or_else(|| format!("expected '[...]' in switchInt '{s}'"))?;

            let mut arms: Vec<(i64, u32)> = Vec::new();
            let mut otherwise_bb: Option<u32> = None;

            for arm in split_top_level_commas(inner) {
                let colon = arm
                    .find(':')
                    .ok_or_else(|| format!("malformed switchInt arm '{arm}'"))?;
                let k = arm[..colon].trim();
                let v = arm[colon + 1..].trim();
                let bb = parse_bb_index(v)
                    .ok_or_else(|| format!("invalid bb target '{v}' in switchInt"))?;
                if k == "otherwise" {
                    otherwise_bb = Some(bb);
                } else {
                    let mut val = parse_mir_const(k)?;
                    // rustc emits unsigned bit-pattern arm keys even for signed narrow types
                    // (e.g. `255` for `Ordering::Less` on `i8`), so sign-extend to match our i64 register.
                    if matches!(
                        discr_ty,
                        Some(ScalarTy::I8 | ScalarTy::I16 | ScalarTy::I32)
                    ) {
                        val = fold_const_cast(val, discr_ty.unwrap());
                    }
                    arms.push((val, bb));
                }
            }

            if let Some(dh) = discr_hi {
                for (val, bb) in arms {
                    let uv = val as u64;
                    let (clo, chi) = self.emit_const_pair64(uv);
                    let e0 = self.alloc_tmp();
                    let e1 = self.alloc_tmp();
                    let eq = self.alloc_tmp();
                    let z = self.emit_const(0);
                    let ne = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::CmpEq, e0, discr_reg, clo, 0));
                    self.cur_insts
                        .push(MirInst::new(MirOp::CmpEq, e1, dh, chi, 0));
                    self.cur_insts
                        .push(MirInst::new(MirOp::BitAnd, eq, e0, e1, 0));
                    self.cur_insts
                        .push(MirInst::new(MirOp::CmpEq, ne, eq, z, 0));
                    self.cur_insts
                        .push(MirInst::new(MirOp::BrIfZero, 0, ne, 0, bb as i64));
                }
            } else if arms.len() == 1 && arms[0].0 == 0 {
                // Fast path: [0: bbZero, otherwise: bbOther]
                self.cur_insts.push(MirInst::new(
                    MirOp::BrIfZero,
                    0,
                    discr_reg,
                    0,
                    arms[0].1 as i64,
                ));
            } else {
                for (val, bb) in arms {
                    if val == 0 {
                        self.cur_insts.push(MirInst::new(
                            MirOp::BrIfZero,
                            0,
                            discr_reg,
                            0,
                            bb as i64,
                        ));
                    } else {
                        let c_reg = self.alloc_tmp();
                        let ne_reg = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::ConstI64, c_reg, 0, 0, val));
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpNe, ne_reg, discr_reg, c_reg, 0));
                        self.cur_insts.push(MirInst::new(
                            MirOp::BrIfZero,
                            0,
                            ne_reg,
                            0,
                            bb as i64,
                        ));
                    }
                }
            }

            if let Some(obb) = otherwise_bb {
                self.cur_insts
                    .push(MirInst::new(MirOp::Jmp, 0, 0, 0, obb as i64));
            }
            return Ok(());
        }

        // Assignment or Call: `<lhs> = <rhs>`
        let eq_pos = s
            .find('=')
            .ok_or_else(|| format!("unrecognized MIR statement '{s}'"))?;
        let lhs_str = s[..eq_pos].trim();
        let rhs_str = s[eq_pos + 1..].trim();

        // Slice indexed store: `(*_slice)[_idx] = <operand>`
        if let Some((slice_local, idx)) = extract_slice_index(lhs_str) {
            if is_mcu_32bit_mode()
                && matches!(
                    self.local_types.get(&slice_local),
                    Some(ScalarTy::Slice(PointeeTy::I64 | PointeeTy::U64))
                )
            {
                let (v_lo, v_hi) = self.lower_operand_pair64(rhs_str)?;
                let addr = self.slice_elem_addr(slice_local, idx, 8);
                self.emit_store_pair64_to_addr(addr, v_lo, v_hi);
                return Ok(());
            }
            let val_reg = self.lower_operand(rhs_str)?;
            self.emit_slice_store(slice_local, idx, val_reg)?;
            return Ok(());
        }

        // Local fixed-size SROA array indexed store: `_arr[_idx] = <operand>`
        if let Some((arr_local, idx)) = extract_local_array_index(lhs_str) {
            let val_reg = self.lower_operand(rhs_str)?;
            self.emit_sroa_array_store(arr_local, idx, val_reg)?;
            return Ok(());
        }

        // Pointer deref store: `(*_ptr) = <operand>`
        if let Some(ptr_local) = extract_deref_local(lhs_str) {
            if is_mcu_32bit_mode()
                && matches!(
                    self.local_types.get(&ptr_local),
                    Some(ScalarTy::Ptr(PointeeTy::I64 | PointeeTy::U64))
                )
            {
                let (v_lo, v_hi) = self.lower_operand_pair64(rhs_str)?;
                let ptr_reg = self.reg_for_local(ptr_local);
                self.emit_store_pair64_to_addr(ptr_reg, v_lo, v_hi);
                return Ok(());
            }
            let val_reg = self.lower_operand(rhs_str)?;
            self.emit_store_to_ptr(ptr_local, val_reg)?;
            return Ok(());
        }

        let dst_place = extract_place(lhs_str)
            .ok_or_else(|| format!("unsupported MIR assignment LHS '{lhs_str}'"))?;
        let dst_local = dst_place.local;

        // Slice reborrow: `_7 = &(*_1)`, `_9 = &raw const (fake) (*_1)`, `_7 = &mut (*_1)`
        if dst_place.field.is_none() {
            if let Some(src_loc) = extract_slice_reborrow(rhs_str) {
                if let Some(ScalarTy::Slice(pt)) = self.local_types.get(&src_loc).copied() {
                    self.local_types.insert(dst_local, ScalarTy::Slice(pt));
                    let (src_ptr, src_len) = self.slice_regs_for_local(src_loc);
                    let (dst_ptr, dst_len) = self.slice_regs_for_local(dst_local);
                    self.cur_insts
                        .push(MirInst::new(MirOp::Copy, dst_ptr, src_ptr, 0, 0));
                    self.cur_insts
                        .push(MirInst::new(MirOp::Copy, dst_len, src_len, 0, 0));
                    return Ok(());
                }
            }
            // Local scalar or SROA enum reference alias: `_6 = &_1` or `_6 = &mut _1`
            if let Some(src_loc) = extract_local_ref(rhs_str) {
                let target = self.ref_alias.get(&src_loc).copied().unwrap_or(src_loc);
                if self.local_types.contains_key(&target)
                    || self.sroa_arity.contains_key(&target)
                    || self.enum_sroa_locals.contains(&target)
                {
                    self.ref_alias.insert(dst_local, target);
                    return Ok(());
                }
            }
        }

        // Enum variant construction (`Option::Some(v)`, `Option::None`, `Result::Ok(v)`,
        // `Result::Err(e)`, `Poll::Ready(v)`, `Poll::Pending`, `Ordering::Less/Equal/Greater`,
        // `State::Running(v)`, `State::Idle`) lowered to scalar (for `Ordering`) or SROA `(tag, payload...)`.
        if dst_place.field.is_none() && !rhs_str.contains("->") {
            if let Some((_type_prefix, variant, ops)) = parse_enum_variant_rhs(rhs_str) {
                let tag_opt = known_variant_discriminant(variant)
                    .or_else(|| self.inferred_enum_tags.get(variant).copied());
                if let Some(tag_val) = tag_opt {
                    if ops.is_empty()
                        && matches!(variant, "Less" | "Equal" | "Greater")
                        && self.local_types.get(&dst_local) == Some(&ScalarTy::I8)
                    {
                        let r = self.reg_for_local(dst_local);
                        self.cur_insts
                            .push(MirInst::new(MirOp::ConstI64, r, 0, 0, tag_val));
                        return Ok(());
                    }
                    let mut payload_regs = Vec::with_capacity(ops.len());
                    let mut payload_tys = Vec::with_capacity(ops.len());
                    for op in &ops {
                        let ty = extract_place(op).and_then(|p| self.place_type(p));
                        let r = self.lower_operand(op)?;
                        payload_regs.push(r);
                        payload_tys.push(ty);
                    }
                    let arity = (1 + payload_regs.len()).max(2) as u32;
                    let tag_reg = self.reg_for_field(dst_local, 0)?;
                    self.cur_insts
                        .push(MirInst::new(MirOp::ConstI64, tag_reg, 0, 0, tag_val));
                    self.sroa_field_types
                        .entry((dst_local, 0))
                        .or_insert(ScalarTy::I64);
                    if payload_regs.is_empty() {
                        let p_reg = self.reg_for_field(dst_local, 1)?;
                        self.cur_insts
                            .push(MirInst::new(MirOp::ConstI64, p_reg, 0, 0, 0));
                    } else {
                        for (idx, &src_r) in payload_regs.iter().enumerate() {
                            let f_idx = (idx + 1) as u32;
                            let dst_p = self.reg_for_field(dst_local, f_idx)?;
                            if dst_p != src_r {
                                self.cur_insts
                                    .push(MirInst::new(MirOp::Copy, dst_p, src_r, 0, 0));
                            }
                            if let Some(ty) = payload_tys[idx] {
                                self.sroa_field_types
                                    .entry((dst_local, f_idx))
                                    .or_insert(ty);
                            }
                        }
                    }
                    self.sroa_arity.insert(dst_local, arity);
                    self.enum_sroa_locals.insert(dst_local);
                    return Ok(());
                }
            }
        }

        // SROA aggregate initialization:
        // `_4 = (copy _1, copy _2)` / `_3 = Acc { sum: copy _2, xor: const 0_i64 }` / `_3 = Pair(copy _1, copy _2)`
        if dst_place.field.is_none() && !rhs_str.contains("->") {
            let decl_ty = self.local_raw_types.get(&dst_local).map(String::as_str);
            if let Some(field_ops) = parse_aggregate_rhs(rhs_str, decl_ty) {
                let mut src_regs = Vec::with_capacity(field_ops.len());
                let mut src_tys = Vec::with_capacity(field_ops.len());
                for op in &field_ops {
                    let ty = extract_place(op).and_then(|p| self.place_type(p));
                    let r = self.lower_operand(op)?;
                    src_regs.push(r);
                    src_tys.push(ty);
                }
                let mut dst_regs = Vec::with_capacity(field_ops.len());
                for f_idx in 0..field_ops.len() as u32 {
                    dst_regs.push(self.reg_for_field(dst_local, f_idx)?);
                }
                // Stage through temporaries if any source aliases a destination field (e.g. swap `(p.1, p.0)`).
                let has_alias = src_regs.iter().any(|r| dst_regs.contains(r));
                let write_regs = if has_alias {
                    let mut staged = Vec::with_capacity(src_regs.len());
                    for r in src_regs {
                        let t = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::Copy, t, r, 0, 0));
                        staged.push(t);
                    }
                    staged
                } else {
                    src_regs
                };
                for (f_idx, (&d, &s_reg)) in dst_regs.iter().zip(write_regs.iter()).enumerate() {
                    if d != s_reg {
                        self.cur_insts
                            .push(MirInst::new(MirOp::Copy, d, s_reg, 0, 0));
                    }
                    if let Some(ty) = src_tys[f_idx] {
                        self.sroa_field_types
                            .entry((dst_local, f_idx as u32))
                            .or_insert(ty);
                    }
                }
                self.sroa_arity.insert(dst_local, field_ops.len() as u32);
                return Ok(());
            }
        }

        let dst_reg = self.resolve_place_reg(dst_place)?;

        // Check for call terminator: `_dst = callee(args...) -> [return: bbX, unwind ...]`
        if let Some(arrow) = rhs_str.find("->") {
            let call_part = rhs_str[..arrow].trim();
            let cont_part = rhs_str[arrow + 2..].trim();
            if let Some(lp) = call_part.find('(') {
                if call_part.ends_with(')') {
                    let callee = call_part[..lp].trim();
                    let args_inner = &call_part[lp + 1..call_part.len() - 1];
                    let raw_args = split_top_level_commas(args_inner);

                    // Zero-sized closure combinators: `Option::{map, and_then, unwrap_or_else, is_some_and}`,
                    // `Result::{map, unwrap_or_else}` with `const ZeroSized: {closure@...}`.
                    if dst_place.field.is_none() && raw_args.len() == 2 {
                        if let (Some(comb), Some(closure_key)) = (
                            parse_builtin_closure_combinator_callee(callee),
                            parse_zero_sized_closure_arg(raw_args[1]),
                        ) {
                            let bb_cont = Self::extract_named_bb(cont_part, "return:")
                                .ok_or_else(|| {
                                    format!("combinator '{callee}' missing return target")
                                })?;
                            self.emit_inlined_closure_combinator(
                                dst_local,
                                comb,
                                raw_args[0],
                                closure_key,
                                bb_cont,
                            )?;
                            return Ok(());
                        }
                    }

                    // `core::str::<impl str>::as_bytes(copy _1)` is a fat-pointer identity copy `&str -> &[u8]`.
                    if dst_place.field.is_none()
                        && matches!(
                            callee,
                            "core::str::<impl str>::as_bytes" | "std::str::<impl str>::as_bytes"
                        )
                        && raw_args.len() == 1
                    {
                        if let Some(src_loc) = extract_place_local(raw_args[0]) {
                            if let Some(ScalarTy::Slice(_)) = self.local_types.get(&src_loc).copied() {
                                self.local_types
                                    .insert(dst_local, ScalarTy::Slice(PointeeTy::U8));
                                let (src_ptr, src_len) = self.slice_regs_for_local(src_loc);
                                let (dst_ptr, dst_len) = self.slice_regs_for_local(dst_local);
                                self.cur_insts
                                    .push(MirInst::new(MirOp::Copy, dst_ptr, src_ptr, 0, 0));
                                self.cur_insts
                                    .push(MirInst::new(MirOp::Copy, dst_len, src_len, 0, 0));
                                if let Some(bb) = Self::extract_named_bb(cont_part, "return:") {
                                    self.cur_insts
                                        .push(MirInst::new(MirOp::Jmp, 0, 0, 0, bb as i64));
                                }
                                return Ok(());
                            }
                        }
                    }

                    // `core::slice::<impl [T]>::{as_ptr, as_mut_ptr, is_empty}`
                    if dst_place.field.is_none()
                        && (callee.contains("slice::<impl [") && callee.contains("]>::"))
                        && raw_args.len() == 1
                    {
                        let method = callee.rsplit("::").next().unwrap_or("");
                        if matches!(method, "as_ptr" | "as_mut_ptr" | "is_empty") {
                            if let Some(src_loc) = extract_place_local(raw_args[0]) {
                                let resolved =
                                    self.ref_alias.get(&src_loc).copied().unwrap_or(src_loc);
                                if let Some(ScalarTy::Slice(_)) =
                                    self.local_types.get(&resolved).copied()
                                {
                                    let (src_ptr, src_len) = self.slice_regs_for_local(resolved);
                                    if method == "is_empty" {
                                        let zero = self.emit_const(0);
                                        self.cur_insts.push(MirInst::new(
                                            MirOp::CmpEq,
                                            dst_reg,
                                            src_len,
                                            zero,
                                            0,
                                        ));
                                    } else {
                                        self.cur_insts.push(MirInst::new(
                                            MirOp::Copy,
                                            dst_reg,
                                            src_ptr,
                                            0,
                                            0,
                                        ));
                                    }
                                    if let Some(bb) = Self::extract_named_bb(cont_part, "return:") {
                                        self.cur_insts
                                            .push(MirInst::new(MirOp::Jmp, 0, 0, 0, bb as i64));
                                    }
                                    return Ok(());
                                }
                            }
                        }
                    }

                    // Wave 15: handle pair64 integer builtins and ptr::read/write<u64|i64> on 32-bit MCUs
                    // directly from `raw_args` before flattening to single-register `arg_regs`.
                    if is_mcu_32bit_mode() {
                        if let Some((builtin_op, builtin_ty)) =
                            parse_builtin_int_callee(callee, self.place_type(dst_place))
                        {
                            if builtin_ty.is_pair64_mcu() {
                                if !matches!(dst_place.field, None | Some(0)) {
                                    return Err("pair64 builtin into SROA field >= 1".into());
                                }
                                let dst_hi = self.hi_for_local(dst_local);
                                self.emit_builtin_int_op_pair64(
                                    dst_reg,
                                    dst_hi,
                                    builtin_op,
                                    builtin_ty,
                                    &raw_args,
                                )?;
                                if let Some(bb) = Self::extract_named_bb(cont_part, "return:") {
                                    self.cur_insts
                                        .push(MirInst::new(MirOp::Jmp, 0, 0, 0, bb as i64));
                                }
                                return Ok(());
                            }
                        }
                        if let Some((ptr_op, pt @ (PointeeTy::I64 | PointeeTy::U64))) =
                            parse_builtin_ptr_callee(callee)
                        {
                            match ptr_op {
                                BuiltinPtrOp::Read if raw_args.len() == 1 => {
                                    if !matches!(dst_place.field, None | Some(0)) {
                                        return Err("pair64 ptr::read into SROA field >= 1".into());
                                    }
                                    let addr = self.lower_operand(raw_args[0])?;
                                    let dst_hi = self.hi_for_local(dst_local);
                                    self.emit_load_pair64_from_addr(dst_reg, dst_hi, addr);
                                    if let Some(bb) = Self::extract_named_bb(cont_part, "return:") {
                                        self.cur_insts
                                            .push(MirInst::new(MirOp::Jmp, 0, 0, 0, bb as i64));
                                    }
                                    return Ok(());
                                }
                                BuiltinPtrOp::Write if raw_args.len() == 2 => {
                                    let addr = self.lower_operand(raw_args[0])?;
                                    let (v_lo, v_hi) = self.lower_operand_pair64(raw_args[1])?;
                                    self.emit_store_pair64_to_addr(addr, v_lo, v_hi);
                                    if let Some(bb) = Self::extract_named_bb(cont_part, "return:") {
                                        self.cur_insts
                                            .push(MirInst::new(MirOp::Jmp, 0, 0, 0, bb as i64));
                                    }
                                    return Ok(());
                                }
                                _ => {}
                            }
                            let _ = pt;
                        }
                    }

                    // Expand slice/SROA-tuple/Option/Result/pair64 arguments (and `&self` local ref aliases)
                    // into their constituent scalar ABI registers.
                    let mut arg_regs: Vec<u16> = Vec::new();
                    let is_mcu_custom_call = is_mcu_32bit_mode()
                        && parse_builtin_checked_callee(callee).is_none()
                        && parse_builtin_nonzero_callee(callee).is_none()
                        && parse_builtin_bool_then_some_callee(callee).is_none()
                        && parse_builtin_range_callee(callee).is_none()
                        && parse_builtin_option_callee(callee).is_none()
                        && parse_builtin_from_callee(callee).is_none()
                        && parse_builtin_slice_opt_callee(callee).is_none()
                        && parse_builtin_slice_eq_callee(callee).is_none()
                        && parse_builtin_scalar_eq_callee(callee).is_none()
                        && parse_builtin_int_callee(callee, self.place_type(dst_place)).is_none()
                        && parse_builtin_ptr_callee(callee).is_none()
                        && !callee.trim().ends_with("::atomic::compiler_fence")
                        && !callee.trim().ends_with("::atomic::fence");
                    for a in raw_args {
                        if is_mcu_32bit_mode() {
                            let aty = extract_place(a).and_then(|p| self.place_type(p));
                            if aty.map(|t| t.is_pair64_mcu()).unwrap_or(false) {
                                if !is_mcu_custom_call {
                                    return Err(format!("64-bit arg unsupported for builtin '{callee}' on MCU"));
                                }
                                if is_thumb_mcu_mode() && (arg_regs.len() & 1) == 1 {
                                    // AAPCS even-register alignment padding slot.
                                    let pad = self.emit_const(0);
                                    arg_regs.push(pad);
                                }
                                let (lo, hi) = self.lower_operand_pair64(a)?;
                                arg_regs.push(lo);
                                arg_regs.push(hi);
                                continue;
                            }
                            if aty == Some(ScalarTy::F32) && is_mcu_custom_call {
                                return Err(format!("f32 call arg to '{callee}' unsupported on MCU"));
                            }
                        }
                        if let Some(p) = extract_place(a) {
                            if p.field.is_none() {
                                let loc = self.ref_alias.get(&p.local).copied().unwrap_or(p.local);
                                if matches!(self.local_types.get(&loc), Some(ScalarTy::Slice(_))) {
                                    let (ptr_r, len_r) = self.slice_regs_for_local(loc);
                                    arg_regs.push(ptr_r);
                                    arg_regs.push(len_r);
                                    continue;
                                }
                                if let Some(&arity) = self.sroa_arity.get(&loc) {
                                    if arity >= 1 && !self.local_types.contains_key(&loc) {
                                        for f_idx in 0..arity {
                                            arg_regs.push(self.reg_for_field(loc, f_idx)?);
                                        }
                                        continue;
                                    }
                                }
                                if loc != p.local {
                                    arg_regs.push(self.reg_for_local(loc));
                                    continue;
                                }
                            }
                        }
                        arg_regs.push(self.lower_operand(a)?);
                    }
                    let max_p = max_params_for_mode();
                    if arg_regs.len() > max_p {
                        return Err(format!(
                            "call to '{callee}' exceeds {max_p} register args"
                        ));
                    }
                    if is_mcu_custom_call {
                        let dty = self.place_type(dst_place);
                        if dty.map(|t| t.is_pair64_mcu()).unwrap_or(false)
                            || dty == Some(ScalarTy::F32)
                        {
                            return Err(format!(
                                "call to '{callee}' returning {dty:?} unsupported on MCU"
                            ));
                        }
                    }

                    // Lower recognized Rust checked/Option/Result/From/PartialEq/integer/Ord/ptr
                    // methods inline to flat MirOp sequences.
                    if dst_place.field.is_none()
                        && parse_builtin_checked_callee(callee).is_some()
                    {
                        let (chk_op, chk_ty) = parse_builtin_checked_callee(callee).unwrap();
                        let tag_reg = self.reg_for_field(dst_local, 0)?;
                        let payload_reg = self.reg_for_field(dst_local, 1)?;
                        self.emit_builtin_checked_op(tag_reg, payload_reg, chk_op, chk_ty, &arg_regs)?;
                        self.sroa_arity.insert(dst_local, 2);
                        self.sroa_field_types.insert((dst_local, 0), ScalarTy::I64);
                        self.sroa_field_types.insert((dst_local, 1), chk_ty);
                        self.enum_sroa_locals.insert(dst_local);
                    } else if dst_place.field.is_none()
                        && matches!(callee, "core::char::from_u32" | "std::char::from_u32" | "char::from_u32" | "from_u32")
                        && arg_regs.len() == 1
                        && self.enum_sroa_locals.contains(&dst_local)
                    {
                        let v = self.emit_zero_extend_width(arg_regs[0], ScalarTy::U32);
                        let in_max = self.emit_in_range(v, 0, 0x10_FFFF);
                        let in_surr = self.emit_in_range(v, 0xD800, 0xDFFF);
                        let zero = self.emit_const(0);
                        let not_surr = self.alloc_tmp();
                        let tag_reg = self.reg_for_field(dst_local, 0)?;
                        let payload_reg = self.reg_for_field(dst_local, 1)?;
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpEq, not_surr, in_surr, zero, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitAnd, tag_reg, in_max, not_surr, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::Copy, payload_reg, v, 0, 0));
                        self.sroa_arity.insert(dst_local, 2);
                        self.sroa_field_types.insert((dst_local, 0), ScalarTy::I64);
                        self.sroa_field_types.insert((dst_local, 1), ScalarTy::U32);
                    } else if dst_place.field.is_none()
                        && parse_builtin_nonzero_callee(callee).is_some()
                    {
                        let (nz_op, nz_ty) = parse_builtin_nonzero_callee(callee).unwrap();
                        if arg_regs.len() != 1 {
                            return Err(format!("NonZero op expects 1 arg, got {}", arg_regs.len()));
                        }
                        let norm = self.alloc_tmp();
                        self.emit_normalize(norm, arg_regs[0], nz_ty);
                        match nz_op {
                            BuiltinNonZeroOp::New => {
                                let zero = self.emit_const(0);
                                let tag_reg = self.reg_for_field(dst_local, 0)?;
                                let payload_reg = self.reg_for_field(dst_local, 1)?;
                                self.cur_insts
                                    .push(MirInst::new(MirOp::CmpNe, tag_reg, norm, zero, 0));
                                self.cur_insts
                                    .push(MirInst::new(MirOp::Copy, payload_reg, norm, 0, 0));
                                self.sroa_arity.insert(dst_local, 2);
                                self.sroa_field_types.insert((dst_local, 0), ScalarTy::I64);
                                self.sroa_field_types.insert((dst_local, 1), nz_ty);
                                self.enum_sroa_locals.insert(dst_local);
                            }
                            BuiltinNonZeroOp::NewUnchecked | BuiltinNonZeroOp::Get => {
                                self.cur_insts
                                    .push(MirInst::new(MirOp::Copy, dst_reg, norm, 0, 0));
                            }
                        }
                    } else if dst_place.field.is_none()
                        && parse_builtin_bool_then_some_callee(callee).is_some()
                    {
                        let inner_ty = parse_builtin_bool_then_some_callee(callee).unwrap();
                        if arg_regs.len() != 2 {
                            return Err(format!(
                                "bool::then_some expects 2 args, got {}",
                                arg_regs.len()
                            ));
                        }
                        let zero = self.emit_const(0);
                        let tag_reg = self.reg_for_field(dst_local, 0)?;
                        let payload_reg = self.reg_for_field(dst_local, 1)?;
                        self.cur_insts
                            .push(MirInst::new(MirOp::CmpNe, tag_reg, arg_regs[0], zero, 0));
                        self.cur_insts
                            .push(MirInst::new(MirOp::Copy, payload_reg, arg_regs[1], 0, 0));
                        self.sroa_arity.insert(dst_local, 2);
                        self.sroa_field_types.insert((dst_local, 0), ScalarTy::I64);
                        self.sroa_field_types.insert((dst_local, 1), inner_ty);
                        self.enum_sroa_locals.insert(dst_local);
                    } else if let Some((rng_op, rng_ty)) = parse_builtin_range_callee(callee) {
                        self.emit_builtin_range_op(dst_reg, rng_op, rng_ty, &arg_regs)?;
                    } else if let Some(opt_op) = parse_builtin_option_callee(callee) {
                        if matches!(
                            opt_op,
                            BuiltinOptionOp::OptionOkOr
                                | BuiltinOptionOp::OptionOr
                                | BuiltinOptionOp::OptionAnd
                                | BuiltinOptionOp::ResultOk
                                | BuiltinOptionOp::ResultErr
                        ) {
                            if dst_place.field.is_some() {
                                return Err(format!("{opt_op:?} into SROA field unsupported"));
                            }
                            let tag_reg = self.reg_for_field(dst_local, 0)?;
                            let payload_reg = self.reg_for_field(dst_local, 1)?;
                            self.emit_builtin_option_enum_op(tag_reg, payload_reg, opt_op, &arg_regs)?;
                            self.sroa_arity.insert(dst_local, 2);
                            self.sroa_field_types.insert((dst_local, 0), ScalarTy::I64);
                            self.enum_sroa_locals.insert(dst_local);
                        } else {
                            self.emit_builtin_option_op(dst_reg, opt_op, &arg_regs)?;
                        }
                    } else if let Some((src_ty, dst_ty)) = parse_builtin_from_callee(callee) {
                        if arg_regs.len() != 1 {
                            return Err(format!("From::from expects 1 arg, got {}", arg_regs.len()));
                        }
                        let norm_src = self.alloc_tmp();
                        self.emit_normalize(norm_src, arg_regs[0], src_ty);
                        self.emit_normalize(dst_reg, norm_src, dst_ty);
                    } else if let Some((sopt_mode, pt)) = parse_builtin_slice_opt_callee(callee) {
                        if dst_place.field.is_some() {
                            return Err("slice::get/first/last into SROA field unsupported".into());
                        }
                        let tag_reg = self.reg_for_field(dst_local, 0)?;
                        let ptr_reg = self.reg_for_field(dst_local, 1)?;
                        self.emit_builtin_slice_opt_op(tag_reg, ptr_reg, sopt_mode, pt, &arg_regs)?;
                        self.sroa_arity.insert(dst_local, 2);
                        self.sroa_field_types.insert((dst_local, 0), ScalarTy::I64);
                        self.sroa_field_types.insert((dst_local, 1), ScalarTy::Ptr(pt));
                        self.enum_sroa_locals.insert(dst_local);
                    } else if let Some((slice_mode, pt)) = parse_builtin_slice_eq_callee(callee) {
                        self.emit_builtin_slice_eq_op(dst_reg, slice_mode, pt, &arg_regs)?;
                    } else if let Some((is_eq, eq_ty)) = parse_builtin_scalar_eq_callee(callee) {
                        if arg_regs.len() != 2 {
                            return Err(format!("PartialEq expects 2 args, got {}", arg_regs.len()));
                        }
                        let a = self.alloc_tmp();
                        let b = self.alloc_tmp();
                        self.emit_normalize(a, arg_regs[0], eq_ty);
                        self.emit_normalize(b, arg_regs[1], eq_ty);
                        let cmp_op = if is_eq { MirOp::CmpEq } else { MirOp::CmpNe };
                        self.cur_insts.push(MirInst::new(cmp_op, dst_reg, a, b, 0));
                    } else if let Some((builtin_op, builtin_ty)) =
                        parse_builtin_int_callee(callee, self.place_type(dst_place))
                    {
                        self.emit_builtin_int_op(dst_reg, builtin_op, builtin_ty, &arg_regs)?;
                    } else if let Some((ptr_op, pt)) = parse_builtin_ptr_callee(callee) {
                        self.emit_builtin_ptr_op(dst_reg, ptr_op, pt, &arg_regs)?;
                    } else if matches!(
                        callee.trim(),
                        "core::sync::atomic::compiler_fence"
                            | "std::sync::atomic::compiler_fence"
                            | "core::sync::atomic::fence"
                            | "std::sync::atomic::fence"
                    ) || callee.trim().ends_with("::atomic::compiler_fence")
                        || callee.trim().ends_with("::atomic::fence")
                    {
                        self.cur_insts.push(MirInst::new(MirOp::Fence, 0, 0, 0, 0));
                        self.cur_insts.push(MirInst::new(MirOp::ConstI64, dst_reg, 0, 0, 0));
                    } else {
                        for (idx, reg) in arg_regs.into_iter().enumerate() {
                            self.cur_insts
                                .push(MirInst::new(MirOp::Arg, 0, reg, 0, idx as i64));
                        }
                        let call_inst_idx = self.cur_insts.len();
                        self.cur_insts
                            .push(MirInst::new(MirOp::Call, dst_reg, 0, 0, 0));
                        self.cur_calls.push((call_inst_idx, callee.to_string()));
                    }

                    if let Some(bb) = Self::extract_named_bb(cont_part, "return:") {
                        self.cur_insts
                            .push(MirInst::new(MirOp::Jmp, 0, 0, 0, bb as i64));
                    }
                    return Ok(());
                }
            }
        }

        // Nullary layout ops emitted by rustc 1.85..1.90: `AlignOf(T)` / `SizeOf(T)`
        if let Some(inner) = rhs_str
            .strip_prefix("AlignOf(")
            .and_then(|rest| rest.strip_suffix(')'))
        {
            let align = PointeeTy::parse(inner.trim())
                .and_then(|pt| pt.byte_size())
                .or_else(|| ScalarTy::parse(inner.trim()).and_then(|t| t.size_and_align()).map(|(_, a)| a));
            if let Some(sz) = align {
                self.cur_insts.push(MirInst::new(
                    MirOp::ConstI64,
                    dst_reg,
                    0,
                    0,
                    sz as i64,
                ));
                return Ok(());
            }
        }
        if let Some(inner) = rhs_str
            .strip_prefix("SizeOf(")
            .and_then(|rest| rest.strip_suffix(')'))
        {
            let size = PointeeTy::parse(inner.trim())
                .and_then(|pt| pt.byte_size())
                .or_else(|| ScalarTy::parse(inner.trim()).and_then(|t| t.size_and_align()).map(|(s, _)| s));
            if let Some(sz) = size {
                self.cur_insts.push(MirInst::new(
                    MirOp::ConstI64,
                    dst_reg,
                    0,
                    0,
                    sz as i64,
                ));
                return Ok(());
            }
        }

        // Cast: `move _1 as u32 (IntToInt)`, `copy _1 as f64 (IntToFloat)`, `move _2 as i64 (FloatToInt)`, `copy _9 as *const () (PtrToPtr)`
        if let Some(as_pos) = find_top_level_as(rhs_str) {
            let inner_op = rhs_str[..as_pos].trim();
            let after_as = rhs_str[as_pos + 4..].trim();

            // Parse `<target_ty>` and optional `(<cast_kind>)`
            let (ty_part, kind_part) = if let Some(lp) = after_as.rfind('(') {
                if after_as.ends_with(')') && after_as[lp + 1..after_as.len() - 1]
                    .bytes()
                    .all(|b| b.is_ascii_alphabetic())
                    && !after_as[lp + 1..after_as.len() - 1].is_empty()
                {
                    let kind = after_as[lp + 1..after_as.len() - 1].trim();
                    (after_as[..lp].trim(), Some(kind))
                } else {
                    (after_as, None)
                }
            } else {
                (after_as, None)
            };

            if let Some(kind) = kind_part {
                if !matches!(
                    kind,
                    "IntToInt"
                        | "IntToFloat"
                        | "FloatToInt"
                        | "FloatToFloat"
                        | "Transmute"
                        | "PtrToPtr"
                        | "PointerExposeProvenance"
                        | "PointerWithExposedProvenance"
                ) {
                    return Err(format!("unsupported MIR cast kind '({kind})' in '{s}'"));
                }
            }
            let target_ty = ScalarTy::parse(ty_part)
                .ok_or_else(|| format!("unsupported MIR cast target type '{ty_part}' in '{s}'"))?;

            if kind_part == Some("FloatToFloat") {
                if inner_op.starts_with("const ") {
                    let bits = parse_mir_const(inner_op)?;
                    self.cur_insts
                        .push(MirInst::new(MirOp::ConstI64, dst_reg, 0, 0, bits));
                    return Ok(());
                }
                let src_reg = self.lower_operand(inner_op)?;
                if dst_reg != src_reg {
                    self.cur_insts
                        .push(MirInst::new(MirOp::Copy, dst_reg, src_reg, 0, 0));
                }
                return Ok(());
            }

            if kind_part == Some("IntToFloat")
                || (target_ty.is_float() && kind_part != Some("Transmute"))
            {
                if is_hw_f32_mcu_mode() && target_ty == ScalarTy::F32 {
                    if inner_op.starts_with("const ") {
                        let val = parse_mir_const(inner_op)?;
                        let bits = ((val as i32 as f32).to_bits() as i32) as i64;
                        self.cur_insts
                            .push(MirInst::new(MirOp::ConstI64, dst_reg, 0, 0, bits));
                        return Ok(());
                    }
                    let src_ty = extract_place(inner_op).and_then(|p| self.place_type(p));
                    if src_ty.map(|t| t.is_pair64_mcu()).unwrap_or(false) {
                        return Err("64-bit int to f32 cast unsupported on MCU".into());
                    }
                    let src_reg = self.lower_operand(inner_op)?;
                    self.cur_insts
                        .push(MirInst::new(MirOp::I32ToF32, dst_reg, src_reg, 0, 0));
                    return Ok(());
                }
                if inner_op.starts_with("const ") {
                    let val = parse_mir_const(inner_op)?;
                    let bits = (val as f64).to_bits() as i64;
                    self.cur_insts
                        .push(MirInst::new(MirOp::ConstI64, dst_reg, 0, 0, bits));
                    return Ok(());
                }
                let src_reg = self.lower_operand(inner_op)?;
                self.cur_insts
                    .push(MirInst::new(MirOp::I64ToF64, dst_reg, src_reg, 0, 0));
                return Ok(());
            }

            if kind_part == Some("FloatToInt") {
                if is_hw_f32_mcu_mode() {
                    if target_ty.is_pair64_mcu() {
                        return Err("f32 to 64-bit int cast unsupported on MCU".into());
                    }
                    if inner_op.starts_with("const ") {
                        let bits = parse_mir_const(inner_op)?;
                        let iv = f32::from_bits(bits as u32) as i32 as i64;
                        let folded = fold_const_cast(iv, target_ty);
                        self.cur_insts
                            .push(MirInst::new(MirOp::ConstI64, dst_reg, 0, 0, folded));
                        return Ok(());
                    }
                    let src_reg = self.lower_operand(inner_op)?;
                    let tmp = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::F32ToI32, tmp, src_reg, 0, 0));
                    self.emit_normalize(dst_reg, tmp, target_ty);
                    return Ok(());
                }
                if inner_op.starts_with("const ") {
                    let bits = parse_mir_const(inner_op)?;
                    let iv = f64::from_bits(bits as u64) as i64;
                    let folded = fold_const_cast(iv, target_ty);
                    self.cur_insts
                        .push(MirInst::new(MirOp::ConstI64, dst_reg, 0, 0, folded));
                    return Ok(());
                }
                let src_reg = self.lower_operand(inner_op)?;
                if matches!(target_ty, ScalarTy::I64 | ScalarTy::U64) {
                    self.cur_insts
                        .push(MirInst::new(MirOp::F64ToI64, dst_reg, src_reg, 0, 0));
                } else {
                    let tmp = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::F64ToI64, tmp, src_reg, 0, 0));
                    self.emit_normalize(dst_reg, tmp, target_ty);
                }
                return Ok(());
            }

            if target_ty.is_pair64_mcu() {
                if !matches!(dst_place.field, None | Some(0)) {
                    return Err("pair64 cast into SROA field >= 1".into());
                }
                let dst_hi = self.hi_for_local(dst_local);
                if inner_op.starts_with("const ") {
                    let val = parse_mir_const(inner_op)? as u64;
                    let (clo, chi) = self.emit_const_pair64(val);
                    self.emit_copy_reg(dst_reg, clo);
                    self.emit_copy_reg(dst_hi, chi);
                    return Ok(());
                }
                let src_ty = extract_place(inner_op).and_then(|p| self.place_type(p));
                if src_ty.map(|t| t.is_pair64_mcu()).unwrap_or(false) {
                    let (s_lo, s_hi) = self.lower_operand_pair64(inner_op)?;
                    self.emit_copy_reg(dst_reg, s_lo);
                    self.emit_copy_reg(dst_hi, s_hi);
                } else {
                    let src_reg = self.lower_operand(inner_op)?;
                    let norm = self.alloc_tmp();
                    if let Some(st) = src_ty {
                        self.emit_normalize(norm, src_reg, st);
                    } else {
                        self.emit_copy_reg(norm, src_reg);
                    }
                    self.emit_copy_reg(dst_reg, norm);
                    if src_ty.map(|t| t.is_signed_int()).unwrap_or(false) {
                        let s31 = self.emit_const(31);
                        self.cur_insts
                            .push(MirInst::new(MirOp::Shr, dst_hi, norm, s31, 0));
                    } else {
                        self.cur_insts
                            .push(MirInst::new(MirOp::ConstI64, dst_hi, 0, 0, 0));
                    }
                }
                return Ok(());
            }

            // Constant-fold cast when operand is a literal
            if inner_op.starts_with("const ") {
                let val = parse_mir_const(inner_op)?;
                let folded = fold_const_cast(val, target_ty);
                self.cur_insts
                    .push(MirInst::new(MirOp::ConstI64, dst_reg, 0, 0, folded));
                return Ok(());
            }

            let src_ty = extract_place(inner_op).and_then(|p| self.place_type(p));
            let src_reg = if src_ty.map(|t| t.is_pair64_mcu()).unwrap_or(false) {
                self.lower_operand_pair64(inner_op)?.0
            } else {
                self.lower_operand(inner_op)?
            };
            // For widening or signedness-changing casts from narrow integer types (`u8`/`u16`/`u32`/`i8`/`i16`/`i32`),
            // ensure the source value is normalized to its source width before masking/extending to `target_ty`.
            let normalized_src = if let Some(st) = src_ty {
                if st.is_narrow_int()
                    && st.bit_width().unwrap_or(64) < target_ty.bit_width().unwrap_or(64)
                {
                    let tmp = self.alloc_tmp();
                    self.emit_normalize(tmp, src_reg, st);
                    tmp
                } else {
                    src_reg
                }
            } else {
                src_reg
            };
            self.emit_normalize(dst_reg, normalized_src, target_ty);
            return Ok(());
        }

        // Const assignment: `_2 = const 0_i64`
        if rhs_str.starts_with("const ") {
            let val = parse_mir_const(rhs_str)?;
            if self
                .place_type(dst_place)
                .map(|t| t.is_pair64_mcu())
                .unwrap_or(false)
            {
                if !matches!(dst_place.field, None | Some(0)) {
                    return Err("pair64 const into SROA field >= 1".into());
                }
                let uv = val as u64;
                let dst_hi = self.hi_for_local(dst_local);
                self.cur_insts.push(MirInst::new(
                    MirOp::ConstI64,
                    dst_reg,
                    0,
                    0,
                    (uv as u32) as i32 as i64,
                ));
                self.cur_insts.push(MirInst::new(
                    MirOp::ConstI64,
                    dst_hi,
                    0,
                    0,
                    ((uv >> 32) as u32) as i32 as i64,
                ));
                return Ok(());
            }
            self.cur_insts
                .push(MirInst::new(MirOp::ConstI64, dst_reg, 0, 0, val));
            return Ok(());
        }

        // Named unary or binary Rvalue: `OpName(args...)`
        if let Some(lp) = rhs_str.find('(') {
            if rhs_str.ends_with(')') {
                let op_name = rhs_str[..lp].trim();
                let args_inner = &rhs_str[lp + 1..rhs_str.len() - 1];
                let args = split_top_level_commas(args_inner);

                match op_name {
                    "PtrMetadata" if args.len() == 1 => {
                        let slice_loc = extract_place_local(args[0]).ok_or_else(|| {
                            format!("unsupported PtrMetadata operand '{}'", args[0])
                        })?;
                        if !matches!(self.local_types.get(&slice_loc), Some(ScalarTy::Slice(_))) {
                            return Err(format!(
                                "PtrMetadata on non-slice local _{slice_loc} in '{s}'"
                            ));
                        }
                        let (_, len_reg) = self.slice_regs_for_local(slice_loc);
                        self.cur_insts
                            .push(MirInst::new(MirOp::Copy, dst_reg, len_reg, 0, 0));
                        return Ok(());
                    }
                    "Len" if args.len() == 1 => {
                        let slice_loc = extract_deref_local(args[0])
                            .or_else(|| extract_place_local(args[0]))
                            .ok_or_else(|| format!("unsupported Len place '{}'", args[0]))?;
                        if !matches!(self.local_types.get(&slice_loc), Some(ScalarTy::Slice(_))) {
                            return Err(format!(
                                "Len on non-slice local _{slice_loc} in '{s}'"
                            ));
                        }
                        let (_, len_reg) = self.slice_regs_for_local(slice_loc);
                        self.cur_insts
                            .push(MirInst::new(MirOp::Copy, dst_reg, len_reg, 0, 0));
                        return Ok(());
                    }
                    "discriminant" if args.len() == 1 => {
                        let raw_loc = extract_deref_local(args[0])
                            .and_then(|r| self.ref_alias.get(&r).copied())
                            .or_else(|| extract_place_local(args[0]))
                            .ok_or_else(|| {
                                format!("unsupported discriminant place '{}'", args[0])
                            })?;
                        let src_loc = self.ref_alias.get(&raw_loc).copied().unwrap_or(raw_loc);
                        self.enum_discriminant_locals.insert(src_loc);
                        let src_reg = self.reg_for_local(src_loc);
                        let dst_ty = self
                            .local_types
                            .get(&dst_local)
                            .copied()
                            .unwrap_or(ScalarTy::I64);
                        self.emit_normalize(dst_reg, src_reg, dst_ty);
                        return Ok(());
                    }
                    "Neg" if args.len() == 1 => {
                        let is_float = self
                            .local_types
                            .get(&dst_local)
                            .map(|t| t.is_float())
                            .unwrap_or(false)
                            || extract_place_local(args[0])
                                .and_then(|l| self.local_types.get(&l))
                                .map(|t| t.is_float())
                                .unwrap_or(false)
                            || is_float_const(args[0]);
                        if is_float {
                            let a = self.lower_operand(args[0])?;
                            let sign_bit = if is_hw_f32_mcu_mode() {
                                self.emit_const((0x8000_0000u32 as i32) as i64)
                            } else {
                                self.emit_const(i64::MIN)
                            };
                            self.cur_insts
                                .push(MirInst::new(MirOp::BitXor, dst_reg, a, sign_bit, 0));
                        } else if self
                            .place_type(dst_place)
                            .map(|t| t.is_pair64_mcu())
                            .unwrap_or(false)
                        {
                            if !matches!(dst_place.field, None | Some(0)) {
                                return Err("pair64 Neg into SROA field >= 1".into());
                            }
                            let (s_lo, s_hi) = self.lower_operand_pair64(args[0])?;
                            let dst_hi = self.hi_for_local(dst_local);
                            self.emit_neg64(dst_reg, dst_hi, s_lo, s_hi);
                        } else {
                            let a = self.lower_operand(args[0])?;
                            self.cur_insts
                                .push(MirInst::new(MirOp::Neg, dst_reg, a, 0, 0));
                        }
                        return Ok(());
                    }
                    "Offset" if args.len() == 2 => {
                        let ptr_reg = self.lower_operand(args[0])?;
                        let cnt_reg = self.lower_operand(args[1])?;
                        let pt = extract_place_local(args[0])
                            .and_then(|l| self.local_types.get(&l).copied())
                            .or_else(|| self.local_types.get(&dst_local).copied());
                        let Some(ScalarTy::Ptr(pointee)) = pt else {
                            return Err(format!("unsupported Offset base in '{s}'"));
                        };
                        self.emit_builtin_ptr_op(
                            dst_reg,
                            BuiltinPtrOp::Add,
                            pointee,
                            &[ptr_reg, cnt_reg],
                        )?;
                        return Ok(());
                    }
                    "Not" if args.len() == 1 => {
                        if self
                            .place_type(dst_place)
                            .map(|t| t.is_pair64_mcu())
                            .unwrap_or(false)
                        {
                            if !matches!(dst_place.field, None | Some(0)) {
                                return Err("pair64 Not into SROA field >= 1".into());
                            }
                            let (s_lo, s_hi) = self.lower_operand_pair64(args[0])?;
                            let dst_hi = self.hi_for_local(dst_local);
                            let neg1 = self.emit_const(-1);
                            self.cur_insts
                                .push(MirInst::new(MirOp::BitXor, dst_reg, s_lo, neg1, 0));
                            self.cur_insts
                                .push(MirInst::new(MirOp::BitXor, dst_hi, s_hi, neg1, 0));
                            return Ok(());
                        }
                        let a = self.lower_operand(args[0])?;
                        match self.local_types.get(&dst_local).copied() {
                            Some(ScalarTy::Bool) => {
                                let zero = self.alloc_tmp();
                                self.cur_insts
                                    .push(MirInst::new(MirOp::ConstI64, zero, 0, 0, 0));
                                self.cur_insts
                                    .push(MirInst::new(MirOp::CmpEq, dst_reg, a, zero, 0));
                            }
                            Some(ScalarTy::U8) => {
                                let mask = self.alloc_tmp();
                                self.cur_insts
                                    .push(MirInst::new(MirOp::ConstI64, mask, 0, 0, 0xFF));
                                self.cur_insts
                                    .push(MirInst::new(MirOp::BitXor, dst_reg, a, mask, 0));
                            }
                            Some(ScalarTy::U16) => {
                                let mask = self.alloc_tmp();
                                self.cur_insts
                                    .push(MirInst::new(MirOp::ConstI64, mask, 0, 0, 0xFFFF));
                                self.cur_insts
                                    .push(MirInst::new(MirOp::BitXor, dst_reg, a, mask, 0));
                            }
                            Some(ScalarTy::U32) => {
                                let mask = self.alloc_tmp();
                                self.cur_insts.push(MirInst::new(
                                    MirOp::ConstI64,
                                    mask,
                                    0,
                                    0,
                                    0xFFFF_FFFF,
                                ));
                                self.cur_insts
                                    .push(MirInst::new(MirOp::BitXor, dst_reg, a, mask, 0));
                            }
                            _ => {
                                let neg1 = self.alloc_tmp();
                                self.cur_insts
                                    .push(MirInst::new(MirOp::ConstI64, neg1, 0, 0, -1));
                                self.cur_insts
                                    .push(MirInst::new(MirOp::BitXor, dst_reg, a, neg1, 0));
                            }
                        }
                        return Ok(());
                    }
                    _ => {
                        let bin_op = match op_name {
                            "Add" | "AddUnchecked" | "AddWithOverflow" => Some(MirOp::Add),
                            "Sub" | "SubUnchecked" | "SubWithOverflow" => Some(MirOp::Sub),
                            "Mul" | "MulUnchecked" | "MulWithOverflow" => Some(MirOp::Mul),
                            "Div" => Some(MirOp::Div),
                            "Rem" => Some(MirOp::Rem),
                            "BitAnd" => Some(MirOp::BitAnd),
                            "BitOr" => Some(MirOp::BitOr),
                            "BitXor" => Some(MirOp::BitXor),
                            "Shl" | "ShlUnchecked" => Some(MirOp::Shl),
                            "Shr" | "ShrUnchecked" => Some(MirOp::Shr),
                            "Eq" => Some(MirOp::CmpEq),
                            "Ne" => Some(MirOp::CmpNe),
                            "Lt" => Some(MirOp::CmpLt),
                            "Le" => Some(MirOp::CmpLe),
                            "Gt" => Some(MirOp::CmpGt),
                            "Ge" => Some(MirOp::CmpGe),
                            _ => None,
                        };
                        if let Some(mir_op) = bin_op {
                            if args.len() != 2 {
                                return Err(format!(
                                    "expected 2 args for MIR op '{op_name}', got {}",
                                    args.len()
                                ));
                            }
                            let lhs_ty = extract_place(args[0])
                                .and_then(|p| self.place_type(p))
                                .or_else(|| {
                                    if is_f64_const(args[0]) {
                                        Some(ScalarTy::F64)
                                    } else if is_f32_const(args[0]) {
                                        Some(ScalarTy::F32)
                                    } else {
                                        None
                                    }
                                });
                            let rhs_ty = extract_place(args[1])
                                .and_then(|p| self.place_type(p))
                                .or_else(|| {
                                    if is_f64_const(args[1]) {
                                        Some(ScalarTy::F64)
                                    } else if is_f32_const(args[1]) {
                                        Some(ScalarTy::F32)
                                    } else {
                                        None
                                    }
                                });
                            let dst_ty = self.place_type(dst_place);
                            let op_ty = dst_ty.or(lhs_ty).or(rhs_ty);

                            if lhs_ty.map(|t| t.is_pair64_mcu()).unwrap_or(false)
                                || (!matches!(
                                    op_name,
                                    "Eq" | "Ne" | "Lt" | "Le" | "Gt" | "Ge"
                                ) && dst_ty.map(|t| t.is_pair64_mcu()).unwrap_or(false))
                            {
                                let pair_ty = lhs_ty.or(dst_ty).unwrap_or(ScalarTy::U64);
                                let is_cmp = matches!(
                                    op_name,
                                    "Eq" | "Ne" | "Lt" | "Le" | "Gt" | "Ge"
                                );
                                let is_shift = matches!(
                                    op_name,
                                    "Shl" | "ShlUnchecked" | "Shr" | "ShrUnchecked"
                                );
                                let (l_lo, l_hi) = self.lower_operand_pair64(args[0])?;
                                let (r_lo, r_hi, r_cv) = if is_shift {
                                    let r = self.lower_operand(args[1])?;
                                    let cv = if args[1].trim().starts_with("const ") {
                                        parse_mir_const(args[1]).ok().map(|v| v as u64)
                                    } else {
                                        None
                                    };
                                    (r, r, cv)
                                } else {
                                    let (rl, rh) = self.lower_operand_pair64(args[1])?;
                                    (rl, rh, None)
                                };
                                let dst_hi = if is_cmp {
                                    None
                                } else {
                                    if !matches!(dst_place.field, None | Some(0)) {
                                        return Err("pair64 binop into SROA field >= 1".into());
                                    }
                                    Some(self.hi_for_local(dst_local))
                                };
                                self.emit_pair64_binop(
                                    op_name, l_lo, l_hi, r_lo, r_hi, r_cv, pair_ty, dst_reg, dst_hi,
                                )?;
                                if dst_place.field.is_none()
                                    && matches!(
                                        op_name,
                                        "AddWithOverflow" | "SubWithOverflow" | "MulWithOverflow"
                                    )
                                    && self.sroa_arity.get(&dst_local) == Some(&2)
                                {
                                    let ovf_r = self.reg_for_field(dst_local, 1)?;
                                    self.cur_insts
                                        .push(MirInst::new(MirOp::ConstI64, ovf_r, 0, 0, 0));
                                }
                                return Ok(());
                            }

                            let a = self.lower_operand(args[0])?;
                            let b = self.lower_operand(args[1])?;

                            let is_float_arith = matches!(
                                mir_op,
                                MirOp::Add | MirOp::Sub | MirOp::Mul | MirOp::Div
                            ) && (dst_ty.map(|t| t.is_float()).unwrap_or(false)
                                || lhs_ty.map(|t| t.is_float()).unwrap_or(false)
                                || rhs_ty.map(|t| t.is_float()).unwrap_or(false));
                            let is_float_cmp = matches!(
                                mir_op,
                                MirOp::CmpEq
                                    | MirOp::CmpNe
                                    | MirOp::CmpLt
                                    | MirOp::CmpLe
                                    | MirOp::CmpGt
                                    | MirOp::CmpGe
                            ) && (lhs_ty.map(|t| t.is_float()).unwrap_or(false)
                                || rhs_ty.map(|t| t.is_float()).unwrap_or(false));

                            if is_float_arith {
                                let fop = if is_hw_f32_mcu_mode() {
                                    match mir_op {
                                        MirOp::Add => MirOp::FAdd32,
                                        MirOp::Sub => MirOp::FSub32,
                                        MirOp::Mul => MirOp::FMul32,
                                        _ => MirOp::FDiv32,
                                    }
                                } else {
                                    match mir_op {
                                        MirOp::Add => MirOp::FAdd64,
                                        MirOp::Sub => MirOp::FSub64,
                                        MirOp::Mul => MirOp::FMul64,
                                        _ => MirOp::FDiv64,
                                    }
                                };
                                self.cur_insts
                                    .push(MirInst::new(fop, dst_reg, a, b, 0));
                            } else if is_float_cmp {
                                if is_hw_f32_mcu_mode() {
                                    self.emit_f32_cmp(dst_reg, op_name, a, b);
                                } else {
                                    self.emit_f64_cmp(dst_reg, op_name, a, b);
                                }
                            } else if mir_op == MirOp::Shr
                                && op_ty.map(|t| t.is_unsigned_int()).unwrap_or(false)
                            {
                                let const_shift = if args[1].trim().starts_with("const ") {
                                    parse_mir_const(args[1]).ok()
                                } else {
                                    None
                                };
                                self.emit_lshr(dst_reg, a, b, op_ty.unwrap(), const_shift);
                            } else if mir_op == MirOp::Shl
                                && matches!(
                                    op_ty,
                                    Some(
                                        ScalarTy::U8
                                            | ScalarTy::U16
                                            | ScalarTy::U32
                                            | ScalarTy::I8
                                            | ScalarTy::I16
                                            | ScalarTy::I32
                                    )
                                )
                            {
                                let tmp = self.alloc_tmp();
                                self.cur_insts
                                    .push(MirInst::new(MirOp::Shl, tmp, a, b, 0));
                                self.emit_normalize(dst_reg, tmp, op_ty.unwrap());
                            } else if mir_op == MirOp::Div
                                && op_ty.map(|t| t.is_unsigned_int()).unwrap_or(false)
                            {
                                self.cur_insts
                                    .push(MirInst::new(MirOp::DivU, dst_reg, a, b, 0));
                            } else if mir_op == MirOp::Rem
                                && op_ty.map(|t| t.is_unsigned_int()).unwrap_or(false)
                            {
                                self.cur_insts
                                    .push(MirInst::new(MirOp::RemU, dst_reg, a, b, 0));
                            } else if matches!(
                                mir_op,
                                MirOp::CmpLt | MirOp::CmpLe | MirOp::CmpGt | MirOp::CmpGe
                            ) && (lhs_ty.map(|t| t.is_unsigned_int()).unwrap_or(false)
                                || rhs_ty.map(|t| t.is_unsigned_int()).unwrap_or(false))
                            {
                                let uop = match mir_op {
                                    MirOp::CmpLt => MirOp::CmpLtU,
                                    MirOp::CmpLe => MirOp::CmpLeU,
                                    MirOp::CmpGt => MirOp::CmpGtU,
                                    _ => MirOp::CmpGeU,
                                };
                                self.cur_insts
                                    .push(MirInst::new(uop, dst_reg, a, b, 0));
                            } else if matches!(mir_op, MirOp::Add | MirOp::Sub | MirOp::Mul)
                                && op_ty.map(|t| t.is_narrow_int()).unwrap_or(false)
                            {
                                let tmp = self.alloc_tmp();
                                self.cur_insts
                                    .push(MirInst::new(mir_op, tmp, a, b, 0));
                                self.emit_normalize(dst_reg, tmp, op_ty.unwrap());
                            } else {
                                self.cur_insts
                                    .push(MirInst::new(mir_op, dst_reg, a, b, 0));
                            }
                            return Ok(());
                        }
                    }
                }
            }
        }

        // Slice element load: `_9 = copy (*_1)[_10]`
        if let Some((slice_local, idx)) = extract_slice_index(rhs_str) {
            if is_mcu_32bit_mode()
                && matches!(
                    self.local_types.get(&slice_local),
                    Some(ScalarTy::Slice(PointeeTy::I64 | PointeeTy::U64))
                )
            {
                if !matches!(dst_place.field, None | Some(0)) {
                    return Err("pair64 slice load into SROA field >= 1".into());
                }
                let addr = self.slice_elem_addr(slice_local, idx, 8);
                let dst_hi = self.hi_for_local(dst_local);
                self.emit_load_pair64_from_addr(dst_reg, dst_hi, addr);
                return Ok(());
            }
            self.emit_slice_load(dst_reg, slice_local, idx)?;
            return Ok(());
        }

        // Local fixed-size SROA array element load: `_5 = copy _3[_6]`
        if let Some((arr_local, idx)) = extract_local_array_index(rhs_str) {
            self.emit_sroa_array_load(dst_reg, arr_local, idx)?;
            return Ok(());
        }

        // Deref load: `_8 = copy (*_9)`, `_5 = move (*_1)`, `_0 = (*_3)`
        if let Some(ptr_local) = extract_deref_local(rhs_str) {
            if let Some(&orig_loc) = self.ref_alias.get(&ptr_local) {
                let src_reg = self.reg_for_local(orig_loc);
                self.cur_insts
                    .push(MirInst::new(MirOp::Copy, dst_reg, src_reg, 0, 0));
                if self
                    .local_types
                    .get(&orig_loc)
                    .map(|t| t.is_pair64_mcu())
                    .unwrap_or(false)
                {
                    let src_hi = self.hi_for_local(orig_loc);
                    let dst_hi = self.hi_for_local(dst_local);
                    self.emit_copy_reg(dst_hi, src_hi);
                }
                return Ok(());
            }
            if is_mcu_32bit_mode()
                && matches!(
                    self.local_types.get(&ptr_local),
                    Some(ScalarTy::Ptr(PointeeTy::I64 | PointeeTy::U64))
                )
            {
                if !matches!(dst_place.field, None | Some(0)) {
                    return Err("pair64 deref load into SROA field >= 1".into());
                }
                let ptr_reg = self.reg_for_local(ptr_local);
                let dst_hi = self.hi_for_local(dst_local);
                self.emit_load_pair64_from_addr(dst_reg, dst_hi, ptr_reg);
                return Ok(());
            }
            let hint_ty = self.place_type(dst_place);
            self.emit_load_from_ptr(dst_reg, ptr_local, hint_ty)?;
            return Ok(());
        }

        // Plain copy / move / SROA field extraction / whole-slice or whole-aggregate copy
        if let Some(src_place) = extract_place(rhs_str) {
            if self
                .place_type(dst_place)
                .map(|t| t.is_pair64_mcu())
                .unwrap_or(false)
                || self
                    .place_type(src_place)
                    .map(|t| t.is_pair64_mcu())
                    .unwrap_or(false)
            {
                if !matches!(dst_place.field, None | Some(0))
                    || !matches!(src_place.field, None | Some(0))
                {
                    return Err("pair64 copy with SROA field >= 1".into());
                }
                let src_reg = self.reg_for_local(src_place.local);
                let src_hi = self.hi_for_local(src_place.local);
                let dst_hi = self.hi_for_local(dst_local);
                self.emit_copy_reg(dst_reg, src_reg);
                self.emit_copy_reg(dst_hi, src_hi);
                return Ok(());
            }
            if dst_place.field.is_none() && src_place.field.is_none() {
                if let Some(&orig) = self.ref_alias.get(&src_place.local) {
                    self.ref_alias.insert(dst_local, orig);
                    return Ok(());
                }
                if let Some(ScalarTy::Slice(pt)) = self.local_types.get(&src_place.local).copied() {
                    self.local_types.insert(dst_local, ScalarTy::Slice(pt));
                    let (src_ptr, src_len) = self.slice_regs_for_local(src_place.local);
                    let (dst_ptr, dst_len) = self.slice_regs_for_local(dst_local);
                    self.cur_insts
                        .push(MirInst::new(MirOp::Copy, dst_ptr, src_ptr, 0, 0));
                    self.cur_insts
                        .push(MirInst::new(MirOp::Copy, dst_len, src_len, 0, 0));
                    return Ok(());
                }
                if let Some(&arity) = self.sroa_arity.get(&src_place.local) {
                    if arity >= 1 && !self.local_types.contains_key(&src_place.local) {
                        for f_idx in 0..arity {
                            let s_reg = self.reg_for_field(src_place.local, f_idx)?;
                            let d_reg = self.reg_for_field(dst_local, f_idx)?;
                            if d_reg != s_reg {
                                self.cur_insts
                                    .push(MirInst::new(MirOp::Copy, d_reg, s_reg, 0, 0));
                            }
                            if let Some(&ty) = self.sroa_field_types.get(&(src_place.local, f_idx)) {
                                self.sroa_field_types.insert((dst_local, f_idx), ty);
                            }
                        }
                        self.sroa_arity.insert(dst_local, arity);
                        if self.enum_sroa_locals.contains(&src_place.local) {
                            self.enum_sroa_locals.insert(dst_local);
                        }
                        return Ok(());
                    }
                }
            }
            let src_reg = self.resolve_place_reg(src_place)?;
            self.cur_insts
                .push(MirInst::new(MirOp::Copy, dst_reg, src_reg, 0, 0));
            return Ok(());
        }

        Err(format!("unsupported MIR assignment RHS '{rhs_str}' in '{s}'"))
    }

    /// Perform fallthrough elision + dead-label pruning and emit the final flat instruction stream.
    fn finish(mut self, raw: &ParsedFnRaw) -> Result<LoweredFn, String> {
        if !self.inlined_blocks.is_empty() {
            self.blocks.append(&mut self.inlined_blocks);
        }
        if self.blocks.is_empty() {
            return Err(format!("function '{}' has no basic blocks", raw.name));
        }

        // 1. Fallthrough elision: drop trailing `Jmp(next_bb)` when it targets the immediately following block.
        for i in 0..self.blocks.len().saturating_sub(1) {
            let next_bb = self.blocks[i + 1].bb as i64;
            if let Some(last) = self.blocks[i].insts.last() {
                if last.op == MirOp::Jmp as u16 && last.imm == next_bb {
                    self.blocks[i].insts.pop();
                }
            }
        }

        // 2. Collect all basic blocks that are actually jump targets & count jumps.
        let mut referenced_bbs = HashSet::new();
        let mut jump_count = 0usize;
        for blk in &self.blocks {
            for inst in &blk.insts {
                if inst.op == MirOp::Jmp as u16 || inst.op == MirOp::BrIfZero as u16 {
                    referenced_bbs.insert(inst.imm as u32);
                    jump_count += 1;
                }
            }
        }

        if referenced_bbs.len() > MAX_LABELS {
            return Err(format!(
                "function '{}' needs {} labels (limit {MAX_LABELS})",
                raw.name,
                referenced_bbs.len()
            ));
        }
        if jump_count > MAX_FIXUPS {
            return Err(format!(
                "function '{}' needs {} jumps (limit {MAX_FIXUPS})",
                raw.name, jump_count
            ));
        }

        // 3. Assign dense label IDs 0..N to referenced basic blocks and inline synthetic labels in order.
        let mut bb_to_label: HashMap<u32, u16> = HashMap::new();
        let mut next_lbl = 0u16;
        for blk in &self.blocks {
            if referenced_bbs.contains(&blk.bb) {
                bb_to_label.entry(blk.bb).or_insert_with(|| {
                    let v = next_lbl;
                    next_lbl += 1;
                    v
                });
            }
            for inst in &blk.insts {
                if inst.op == MirOp::Label as u16 && referenced_bbs.contains(&(inst.imm as u32)) {
                    let id = inst.imm as u32;
                    bb_to_label.entry(id).or_insert_with(|| {
                        let v = next_lbl;
                        next_lbl += 1;
                        v
                    });
                }
            }
        }

        // 4. Emit prologue `Param` / `FParam32` instructions and flattened basic blocks.
        let mut final_insts = Vec::new();
        let mut final_calls = Vec::new();
        let mut p_idx = 0usize;
        let mut f32_slot = 0usize;
        let mut hdr_tmp = MirFuncHeader {
            inst_offset: 0,
            inst_count: 0,
            param_count: 0,
            reg_count: 0,
            flags: 0,
        };

        for (loc, pty) in &raw.params {
            match pty {
                ParamTy::Scalar(ScalarTy::Slice(_)) => {
                    let (ptr_reg, len_reg) = self.slice_regs_for_local(*loc);
                    final_insts.push(MirInst::new(MirOp::Param, ptr_reg, 0, 0, p_idx as i64));
                    p_idx += 1;
                    final_insts.push(MirInst::new(MirOp::Param, len_reg, 0, 0, p_idx as i64));
                    p_idx += 1;
                }
                ParamTy::Scalar(sty)
                    if current_mcu_abi() == Some(TargetAbi::Thumbv7em)
                        && *sty == ScalarTy::F32 =>
                {
                    if f32_slot >= 16 {
                        return Err(format!("function '{}' exceeds 16 f32 params", raw.name));
                    }
                    let reg = self.reg_for_local(*loc);
                    final_insts.push(MirInst::new(MirOp::FParam32, reg, 0, 0, f32_slot as i64));
                    f32_slot += 1;
                }
                ParamTy::Scalar(sty) if sty.is_pair64_mcu() => {
                    if is_thumb_mcu_mode() {
                        p_idx = (p_idx + 1) & !1;
                    }
                    if p_idx + 2 > 8 {
                        return Err(format!("function '{}' exceeds 8 MCU integer ABI slots", raw.name));
                    }
                    let reg_lo = self.reg_for_local(*loc);
                    let reg_hi = self.hi_for_local(*loc);
                    final_insts.push(MirInst::new(MirOp::Param, reg_lo, 0, 0, p_idx as i64));
                    final_insts.push(MirInst::new(MirOp::Param, reg_hi, 0, 0, (p_idx + 1) as i64));
                    p_idx += 2;
                }
                ParamTy::Scalar(sty) => {
                    if p_idx >= max_params_for_mode() {
                        return Err(format!("function '{}' exceeds ABI integer slot limit", raw.name));
                    }
                    let reg = self.reg_for_local(*loc);
                    final_insts.push(MirInst::new(MirOp::Param, reg, 0, 0, p_idx as i64));
                    if is_mcu_32bit_mode() {
                        if let Some(m) = sty.narrow_unsigned_mask() {
                            if p_idx < 4 {
                                hdr_tmp.set_param_narrow_mask(p_idx, m);
                            } else {
                                self.cur_insts.clear();
                                self.emit_normalize(reg, reg, *sty);
                                final_insts.append(&mut self.cur_insts);
                            }
                        } else if sty.is_narrow_int() {
                            self.cur_insts.clear();
                            self.emit_normalize(reg, reg, *sty);
                            final_insts.append(&mut self.cur_insts);
                        }
                    } else if sty.is_narrow_int() || *sty == ScalarTy::Bool {
                        // Emit prologue normalization for narrow scalar params so dirty upper ABI bits cannot leak.
                        self.cur_insts.clear();
                        self.emit_normalize(reg, reg, *sty);
                        final_insts.append(&mut self.cur_insts);
                    }
                    p_idx += 1;
                }
                ParamTy::Tuple(fields) => {
                    for (f_idx, f_ty) in fields.iter().enumerate() {
                        let reg = self.reg_for_field(*loc, f_idx as u32)?;
                        final_insts.push(MirInst::new(MirOp::Param, reg, 0, 0, p_idx as i64));
                        p_idx += 1;
                        if f_ty.is_narrow_int() || *f_ty == ScalarTy::Bool {
                            self.cur_insts.clear();
                            self.emit_normalize(reg, reg, *f_ty);
                            final_insts.append(&mut self.cur_insts);
                        }
                    }
                }
                ParamTy::Option(inner) | ParamTy::Poll(inner) => {
                    let tag_reg = self.reg_for_field(*loc, 0)?;
                    let payload_reg = self.reg_for_field(*loc, 1)?;
                    final_insts.push(MirInst::new(MirOp::Param, tag_reg, 0, 0, p_idx as i64));
                    p_idx += 1;
                    final_insts.push(MirInst::new(MirOp::Param, payload_reg, 0, 0, p_idx as i64));
                    p_idx += 1;
                    if inner.is_narrow_int() || *inner == ScalarTy::Bool {
                        self.cur_insts.clear();
                        self.emit_normalize(payload_reg, payload_reg, *inner);
                        final_insts.append(&mut self.cur_insts);
                    }
                }
                ParamTy::Result(_, _) => {
                    let tag_reg = self.reg_for_field(*loc, 0)?;
                    let payload_reg = self.reg_for_field(*loc, 1)?;
                    final_insts.push(MirInst::new(MirOp::Param, tag_reg, 0, 0, p_idx as i64));
                    p_idx += 1;
                    final_insts.push(MirInst::new(MirOp::Param, payload_reg, 0, 0, p_idx as i64));
                    p_idx += 1;
                }
            }
        }
        if raw.ret_ty == ScalarTy::Unit {
            let ret_reg = self.reg_for_local(0);
            final_insts.push(MirInst::new(MirOp::ConstI64, ret_reg, 0, 0, 0));
        }

        for blk in self.blocks {
            if let Some(&lbl) = bb_to_label.get(&blk.bb) {
                final_insts.push(MirInst::new(MirOp::Label, 0, 0, 0, lbl as i64));
            }
            let track_calls = !blk.call_sites.is_empty();
            let mut idx_map = if track_calls {
                vec![usize::MAX; blk.insts.len()]
            } else {
                Vec::new()
            };
            for (orig_i, mut inst) in blk.insts.into_iter().enumerate() {
                if inst.op == MirOp::Label as u16 {
                    let target_lbl = inst.imm as u32;
                    let Some(&lbl) = bb_to_label.get(&target_lbl) else {
                        continue;
                    };
                    inst.imm = lbl as i64;
                } else if inst.op == MirOp::Jmp as u16 || inst.op == MirOp::BrIfZero as u16 {
                    let target_bb = inst.imm as u32;
                    let &lbl = bb_to_label.get(&target_bb).ok_or_else(|| {
                        format!(
                            "jump to undefined/cleanup bb{target_bb} in '{}'",
                            raw.name
                        )
                    })?;
                    inst.imm = lbl as i64;
                }
                if track_calls {
                    idx_map[orig_i] = final_insts.len();
                }
                final_insts.push(inst);
            }
            for (local_idx, callee) in blk.call_sites {
                final_calls.push((idx_map[local_idx], callee));
            }
        }

        Ok(LoweredFn {
            name: raw.name.clone(),
            param_count: p_idx as u16,
            reg_count: self.next_reg.max(1),
            flags: hdr_tmp.flags,
            insts: final_insts,
            call_sites: final_calls,
        })
    }
}

fn lower_closure_blocks(
    closure: &ParsedClosureRaw,
    closures: &HashMap<String, ParsedClosureRaw>,
    inline_depth: usize,
) -> Result<LoweredClosure, String> {
    let mut lowerer = FnLowerer::new(closures, inline_depth);
    lowerer.inferred_enum_tags = infer_enum_variant_tags(&closure.body);

    // Pre-allocate return slot `_0`
    let ret_regs = match closure.ret_ty {
        ClosureRetTy::Scalar(ty) => {
            let r = lowerer.reg_for_local(0);
            lowerer.local_types.insert(0, ty);
            vec![r]
        }
        ClosureRetTy::Option(inner) => {
            let r0 = lowerer.reg_for_field(0, 0)?;
            let r1 = lowerer.reg_for_field(0, 1)?;
            lowerer.sroa_field_types.insert((0, 0), ScalarTy::I64);
            lowerer.sroa_field_types.insert((0, 1), inner);
            lowerer.sroa_arity.insert(0, 2);
            lowerer.enum_sroa_locals.insert(0);
            vec![r0, r1]
        }
        ClosureRetTy::Result(ok_ty, _err_ty) => {
            let r0 = lowerer.reg_for_field(0, 0)?;
            let r1 = lowerer.reg_for_field(0, 1)?;
            lowerer.sroa_field_types.insert((0, 0), ScalarTy::I64);
            lowerer.sroa_field_types.insert((0, 1), ok_ty);
            lowerer.sroa_arity.insert(0, 2);
            lowerer.enum_sroa_locals.insert(0);
            vec![r0, r1]
        }
    };

    // Pre-allocate optional `_2` argument slot
    let mut arg_regs = Vec::new();
    let mut arg_tys = Vec::new();
    if let Some((loc, pty)) = &closure.arg_param {
        match pty {
            ParamTy::Scalar(ty) if !matches!(ty, ScalarTy::Slice(_)) => {
                let r = lowerer.reg_for_local(*loc);
                lowerer.local_types.insert(*loc, *ty);
                arg_regs.push(r);
                arg_tys.push(*ty);
            }
            _ => {
                return Err(format!(
                    "unsupported closure argument type in '{}'",
                    closure.key
                ));
            }
        }
    }

    lowerer.lower_body_text(&closure.body)?;
    if !lowerer.inlined_blocks.is_empty() {
        lowerer.blocks.append(&mut lowerer.inlined_blocks);
    }
    let entry_bb = lowerer
        .blocks
        .first()
        .map(|b| b.bb)
        .ok_or_else(|| format!("closure '{}' has no basic blocks", closure.key))?;

    Ok(LoweredClosure {
        entry_bb,
        arg_regs,
        arg_tys,
        ret_regs,
        ret_ty: closure.ret_ty,
        reg_count: lowerer.next_reg,
        blocks: lowerer.blocks,
    })
}

fn lower_function(
    raw: &ParsedFnRaw,
    closures: &HashMap<String, ParsedClosureRaw>,
) -> Result<LoweredFn, String> {
    let mut lowerer = FnLowerer::new(closures, 0);
    lowerer.inferred_enum_tags = infer_enum_variant_tags(&raw.body);

    // Pre-allocate return slot `_0` and parameter slots, and record their scalar/slice/tuple/Option/Result types.
    let _ = lowerer.reg_for_local(0);
    lowerer.local_types.insert(0, raw.ret_ty);
    for (loc, pty) in &raw.params {
        match pty {
            ParamTy::Scalar(ScalarTy::Slice(pt)) => {
                let _ = lowerer.slice_regs_for_local(*loc);
                lowerer.local_types.insert(*loc, ScalarTy::Slice(*pt));
            }
            ParamTy::Scalar(ty) => {
                let _ = lowerer.reg_for_local(*loc);
                lowerer.local_types.insert(*loc, *ty);
            }
            ParamTy::Tuple(fields) => {
                for (f_idx, f_ty) in fields.iter().enumerate() {
                    let _ = lowerer.reg_for_field(*loc, f_idx as u32)?;
                    lowerer.sroa_field_types.insert((*loc, f_idx as u32), *f_ty);
                }
                lowerer.sroa_arity.insert(*loc, fields.len() as u32);
            }
            ParamTy::Option(inner) | ParamTy::Poll(inner) => {
                let _ = lowerer.reg_for_field(*loc, 0)?;
                let _ = lowerer.reg_for_field(*loc, 1)?;
                lowerer.sroa_field_types.insert((*loc, 0), ScalarTy::I64);
                lowerer.sroa_field_types.insert((*loc, 1), *inner);
                lowerer.sroa_arity.insert(*loc, 2);
                lowerer.enum_sroa_locals.insert(*loc);
            }
            ParamTy::Result(ok_ty, _err_ty) => {
                let _ = lowerer.reg_for_field(*loc, 0)?;
                let _ = lowerer.reg_for_field(*loc, 1)?;
                lowerer.sroa_field_types.insert((*loc, 0), ScalarTy::I64);
                lowerer.sroa_field_types.insert((*loc, 1), *ok_ty);
                lowerer.sroa_arity.insert(*loc, 2);
                lowerer.enum_sroa_locals.insert(*loc);
            }
        }
    }

    lowerer.lower_body_text(&raw.body)?;

    // Ensure every `EnumTag` parameter was genuinely used as a scalar enum discriminant
    // or as a single-field scalar newtype wrapper (`(_loc.0: ScalarTy)`).
    for (loc, pty) in &raw.params {
        if *pty == ParamTy::Scalar(ScalarTy::EnumTag) {
            let is_enum = lowerer.enum_discriminant_locals.contains(loc);
            let is_single_field_newtype = lowerer.newtype_field0_locals.contains(loc)
                && lowerer.sroa_arity.get(loc) == Some(&1);
            if !is_enum && !is_single_field_newtype {
                return Err(format!(
                    "non-scalar param _{loc} in '{}' not verified via discriminant() or single-field newtype",
                    raw.name
                ));
            }
        }
    }

    lowerer.finish(raw)
}

/// Parse real `rustc --emit=mir` text for a specific `TargetAbi`.
///
/// On 32-bit MCUs (`Riscv32Imac`, `Thumbv7em`, `Thumbv6m`), `usize`/`isize` map to
/// 32-bit `U32`/`I32`, `u64`/`i64` lower to two-register `(lo, hi)` pairs (`Ret2` +
/// `MulHiU`), and `f32` uses `VFPv4-SP` hardware instructions on `Thumbv7em`.
/// Unsupported types (`f64`, `u128`, `i128`, and `f32` on `Thumbv6m`/`Riscv32Imac`)
/// are cleanly skipped for `rustc` fallback.
pub fn parse_rustc_mir_for_target(
    text: &str,
    abi: TargetAbi,
) -> Result<(MirModule, MirImportReport), String> {
    let is_mcu_32bit = abi.is_mcu();
    let _mode_guard = McuTargetGuard::enter(is_mcu_32bit.then_some(abi));
    let (raw_fns, closures, total_fns) = extract_functions(text);
    if raw_fns.is_empty() {
        return Err("no supported scalar `fn` definitions found in MIR text".into());
    }

    let mut lowered: Vec<LoweredFn> = Vec::new();
    let mut last_err: Option<String> = None;

    for raw in &raw_fns {
        if is_mcu_32bit && fn_uses_unsupported_mcu_64bit(raw) {
            last_err = Some(format!("fn '{}': uses 64-bit/float type unsupported on 32-bit MCU", raw.name));
            continue;
        }
        match lower_function(raw, &closures) {
            Ok(lf) => lowered.push(lf),
            Err(e) => last_err = Some(format!("fn '{}': {e}", raw.name)),
        }
    }

    // Fixed-point filter: drop any function calling a callee that wasn't imported.
    loop {
        let valid_names: HashSet<String> = lowered.iter().map(|f| f.name.clone()).collect();
        let before = lowered.len();
        let mut next = Vec::with_capacity(before);
        for f in lowered {
            let all_callees_ok = f
                .call_sites
                .iter()
                .all(|(_, callee)| valid_names.contains(callee.as_str()));
            if all_callees_ok {
                next.push(f);
            } else if let Some((_, missing)) = f
                .call_sites
                .iter()
                .find(|(_, callee)| !valid_names.contains(callee.as_str()))
            {
                last_err = Some(format!("fn '{}': unknown MIR callee '{missing}'", f.name));
            }
        }
        lowered = next;
        if lowered.len() == before {
            break;
        }
    }

    if lowered.is_empty() {
        return Err(last_err
            .unwrap_or_else(|| "no supported functions could be imported from MIR text".into()));
    }

    // Assign dense indices and patch intra-module `Call` targets.
    let mut fn_index: HashMap<String, usize> = HashMap::new();
    for (idx, f) in lowered.iter().enumerate() {
        fn_index.entry(f.name.clone()).or_insert(idx);
    }

    let mut module = MirModule::default();
    for mut lf in lowered {
        for (inst_idx, callee) in &lf.call_sites {
            let target_idx = fn_index[callee];
            lf.insts[*inst_idx].imm = target_idx as i64;
        }
        let inst_offset = module.insts.len() as u32;
        let inst_count = lf.insts.len() as u32;
        module.insts.extend(lf.insts);
        module.func_names.push(lf.name);
        module.funcs.push(MirFuncHeader {
            inst_offset,
            inst_count,
            param_count: lf.param_count,
            reg_count: lf.reg_count,
            flags: lf.flags,
        });
    }

    let imported_fns = module.funcs.len();
    let report = MirImportReport {
        total_fns,
        imported_fns,
        skipped_fns: total_fns.saturating_sub(imported_fns),
    };
    Ok((module, report))
}

/// Parse real `rustc --emit=mir` text for 32-bit MCU (`true`) vs 64-bit host (`false`).
pub fn parse_rustc_mir_for_abi(
    text: &str,
    is_mcu_32bit: bool,
) -> Result<(MirModule, MirImportReport), String> {
    let abi = if is_mcu_32bit {
        TargetAbi::Riscv32Imac
    } else {
        TargetAbi::Win64
    };
    parse_rustc_mir_for_target(text, abi)
}

/// Parse real `rustc --emit=mir` text into a `gpurustc_ir::MirModule` along with a
/// `MirImportReport` summarizing total, imported, and skipped functions.
#[allow(dead_code)]
pub fn parse_rustc_mir_with_report(text: &str) -> Result<(MirModule, MirImportReport), String> {
    parse_rustc_mir_for_abi(text, false)
}

/// Parse real `rustc --emit=mir` text into a `gpurustc_ir::MirModule`.
///
/// Unsupported functions (such as `core::panicking::...`, trait/reference methods,
/// closures, or functions exceeding codegen limits) are cleanly skipped rather
/// than failing the entire `.mir` file. Returns `Err` only if zero functions
/// could be imported.
#[allow(dead_code)]
pub fn parse_rustc_mir(text: &str) -> Result<MirModule, String> {
    parse_rustc_mir_for_abi(text, false).map(|(module, _)| module)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpurustc_codegen::codegen_module_cpu;
    use gpurustc_ir::TargetAbi;
    use std::path::PathBuf;

    const RUSTC_FIB_MIR: &str = r#"
// WARNING: This output format is intended for human consumers only
fn fib(_1: i64) -> i64 {
    debug n => _1;
    let mut _0: i64;
    let mut _2: i64;
    let mut _5: bool;
    let mut _6: i64;
    let mut _8: i64;
    let mut _9: i64;
    let mut _10: (i64, bool);
    let mut _11: i64;
    let mut _12: (i64, bool);
    scope 1 {
        debug a => _2;
        let mut _3: i64;
        scope 2 {
            debug b => _3;
            let mut _4: i64;
            scope 3 {
                debug i => _4;
                let _7: i64;
                scope 4 {
                    debug t => _7;
                }
            }
        }
    }

    bb0: {
        _2 = const 0_i64;
        _3 = const 1_i64;
        _4 = const 0_i64;
        goto -> bb1;
    }

    bb1: {
        _6 = copy _4;
        _5 = Lt(move _6, copy _1);
        switchInt(move _5) -> [0: bb5, otherwise: bb2];
    }

    bb2: {
        _8 = copy _2;
        _9 = copy _3;
        _10 = AddWithOverflow(copy _8, copy _9);
        assert(!move (_10.1: bool), "attempt to compute `{} + {}`, which would overflow", move _8, move _9) -> [success: bb3, unwind continue];
    }

    bb3: {
        _7 = move (_10.0: i64);
        _11 = copy _3;
        _2 = move _11;
        _3 = copy _7;
        _12 = AddWithOverflow(copy _4, const 1_i64);
        assert(!move (_12.1: bool), "attempt to compute `{} + {}`, which would overflow", copy _4, const 1_i64) -> [success: bb4, unwind continue];
    }

    bb4: {
        _4 = move (_12.0: i64);
        goto -> bb1;
    }

    bb5: {
        _0 = copy _2;
        return;
    }
}
"#;

    const RUSTC_ARITH_MIR: &str = r#"
fn arith_mix(_1: i64, _2: i64) -> i64 {
    let mut _0: i64;
    let mut _3: i64;
    let mut _4: i64;
    let mut _5: i64;
    let mut _6: i64;
    let mut _7: i64;
    let mut _8: i64;
    let mut _9: bool;

    bb0: {
        _3 = Add(copy _1, copy _2);
        _4 = Sub(copy _1, copy _2);
        _5 = Mul(copy _3, copy _4);
        _6 = BitXor(copy _5, const 7_i64);
        _7 = Shl(copy _6, const 1_i64);
        _8 = Neg(copy _7);
        _9 = Gt(copy _1, copy _2);
        switchInt(move _9) -> [0: bb2, otherwise: bb1];
    }

    bb1: {
        _0 = copy _7;
        return;
    }

    bb2: {
        _0 = copy _8;
        return;
    }
}
"#;

    const RUSTC_MIXED_AND_RIPGREP_MIR: &str = r#"
// Unsupported function with slice/closure/panicking call should be skipped cleanly
fn unsupported_slice_fn(_1: &[u8]) -> usize {
    let mut _0: usize;
    bb0: {
        _0 = core::slice::<impl [u8]>::len(move _1) -> [return: bb1, unwind continue];
    }
    bb1: {
        return;
    }
}

fn trim_ascii_prefix::{closure#0}(_1: &mut {closure@crates\printer\src\util.rs:503:21: 503:34}, _2: &&u8) -> bool {
    let mut _0: bool;
    bb0: {
        _0 = const false;
        return;
    }
}

// Exact MIR emitted by rustc 1.100.1 for ripgrep `grep-printer` `is_space(b: u8) -> bool`
fn is_space(_1: u8) -> bool {
    debug b => _1;
    let mut _0: bool;

    bb0: {
        switchInt(copy _1) -> [9: bb2, 10: bb2, 11: bb2, 12: bb2, 13: bb2, 32: bb2, otherwise: bb1];
    }

    bb1: {
        _0 = const false;
        goto -> bb3;
    }

    bb2: {
        _0 = const true;
        goto -> bb3;
    }

    bb3: {
        return;
    }
}

// Helper + caller exercising intra-module calls, casts, Not (bool & int), negative/hex consts
fn mask_and_invert(_1: i64) -> i64 {
    let mut _0: i64;
    let mut _2: u32;
    let mut _3: i64;
    let mut _4: i64;
    let mut _5: bool;
    let mut _6: bool;
    bb0: {
        _2 = copy _1 as u32 (IntToInt);
        _3 = copy _2 as i64 (IntToInt);
        _4 = Not(copy _3);
        _5 = is_space(const 32_u8) -> [return: bb1, unwind continue];
    }
    bb1: {
        _6 = Not(move _5);
        switchInt(move _6) -> [0: bb2, otherwise: bb3];
    }
    bb2: {
        _0 = BitAnd(move _4, const 0xff_i64);
        return;
    }
    bb3: {
        _0 = const -1_i64;
        return;
    }
}
"#;

    fn repo_root() -> PathBuf {
        // CARGO_MANIFEST_DIR is `<repo>/crates/gpurustc-cli`
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    #[test]
    fn parses_and_compiles_real_rustc_fib_mir() {
        let module = parse_rustc_mir(RUSTC_FIB_MIR).expect("parse rustc fib MIR");
        assert_eq!(module.func_names, vec!["fib"]);
        assert_eq!(module.funcs.len(), 1);
        assert_eq!(module.funcs[0].param_count, 1);

        let res = codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen fib MIR");
        assert_eq!(res.metas[0].status, 0);
        assert!(res.metas[0].code_len > 0);

        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            let v0 = gpurustc_codegen::jit_exec_i64(&res, "fib", &[0]).unwrap();
            let v1 = gpurustc_codegen::jit_exec_i64(&res, "fib", &[1]).unwrap();
            let v10 = gpurustc_codegen::jit_exec_i64(&res, "fib", &[10]).unwrap();
            let v20 = gpurustc_codegen::jit_exec_i64(&res, "fib", &[20]).unwrap();
            assert_eq!(v0, 0);
            assert_eq!(v1, 1);
            assert_eq!(v10, 55);
            assert_eq!(v20, 6765);
        }
    }

    #[test]
    fn parses_and_executes_arith_and_branch_mir() {
        let module = parse_rustc_mir(RUSTC_ARITH_MIR).expect("parse arith MIR");
        assert_eq!(module.func_names, vec!["arith_mix"]);
        assert_eq!(module.funcs[0].param_count, 2);

        let res = codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen arith MIR");
        assert_eq!(res.metas[0].status, 0);

        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            // a = 10, b = 3: (13 * 7) ^ 7 = 91 ^ 7 = 92; 92 << 1 = 184; 10 > 3 => 184
            let r1 = gpurustc_codegen::jit_exec_i64(&res, "arith_mix", &[10, 3]).unwrap();
            assert_eq!(r1, 184);
            // a = 3, b = 10: (13 * -7) ^ 7 = -91 ^ 7 = -94; -94 << 1 = -188; 3 > 10 false => -(-188) = 188
            let r2 = gpurustc_codegen::jit_exec_i64(&res, "arith_mix", &[3, 10]).unwrap();
            assert_eq!(r2, 188);
        }
    }

    #[test]
    fn skips_unsupported_and_executes_ripgrep_switch_cast_call_not() {
        let module =
            parse_rustc_mir(RUSTC_MIXED_AND_RIPGREP_MIR).expect("parse mixed/ripgrep MIR");
        assert_eq!(module.func_names, vec!["is_space", "mask_and_invert"]);

        let res = codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen mixed/ripgrep MIR");
        assert!(res.metas.iter().all(|m| m.status == 0));

        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "is_space", &[b' ' as i64]).unwrap(),
                1
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "is_space", &[b'\t' as i64]).unwrap(),
                1
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "is_space", &[b'\n' as i64]).unwrap(),
                1
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "is_space", &[b'A' as i64]).unwrap(),
                0
            );
            // mask_and_invert(0x1_0000_00F0): u32 cast -> 0xF0, !0xF0 & 0xFF -> 0x0F (15)
            let v = gpurustc_codegen::jit_exec_i64(&res, "mask_and_invert", &[0x1_0000_00F0])
                .unwrap();
            assert_eq!(v, 0x0F);
        }
    }

    #[test]
    fn parses_and_executes_real_rustc_sha256_mix_mir() {
        let mir_path = repo_root().join("target").join("sha256_mix.mir");
        if !mir_path.exists() {
            return;
        }
        let text = std::fs::read_to_string(&mir_path).expect("read target/sha256_mix.mir");
        let module = parse_rustc_mir(&text).expect("parse real rustc sha256_mix.mir");
        assert_eq!(
            module.func_names,
            vec!["sha256_compress_block", "bench_hash"]
        );

        let res = codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen sha256_mix.mir");
        for (i, m) in res.metas.iter().enumerate() {
            assert_eq!(
                m.status, 0,
                "codegen failed for {}",
                module.func_names[i]
            );
        }

        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            let got = gpurustc_codegen::jit_exec_i64(&res, "bench_hash", &[16, 42]).unwrap();
            assert_eq!(got, -5720842180902144626);
            // Also verify sha256_compress_block executes cleanly
            let blk = gpurustc_codegen::jit_exec_i64(
                &res,
                "sha256_compress_block",
                &[42, 1, 2, 3],
            )
            .unwrap();
            assert_ne!(blk, 0);
        }
    }

    #[test]
    fn parses_and_executes_real_rustc_dct_sad_4x4_mir() {
        let mir_path = repo_root().join("target").join("dct_sad_4x4.mir");
        if !mir_path.exists() {
            return;
        }
        let text = std::fs::read_to_string(&mir_path).expect("read target/dct_sad_4x4.mir");
        let module = parse_rustc_mir(&text).expect("parse real rustc dct_sad_4x4.mir");
        assert_eq!(
            module.func_names,
            vec!["sad_4x4", "dct_energy_4x4", "bench_video_kernel"]
        );

        let res = codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen dct_sad_4x4.mir");
        for (i, m) in res.metas.iter().enumerate() {
            assert_eq!(
                m.status, 0,
                "codegen failed for {}",
                module.func_names[i]
            );
        }

        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            let got =
                gpurustc_codegen::jit_exec_i64(&res, "bench_video_kernel", &[64, 1337]).unwrap();
            assert_eq!(got, 98941);
            // Also verify sad_4x4 and dct_energy_4x4 (exercises Div + i64::MIN + Neg)
            let sad = gpurustc_codegen::jit_exec_i64(&res, "sad_4x4", &[10, 20, 4, 3]).unwrap();
            assert!(sad > 0);
            let dct =
                gpurustc_codegen::jit_exec_i64(&res, "dct_energy_4x4", &[100, 7, 13, 4]).unwrap();
            assert!(dct > 0);
        }
    }

    #[test]
    fn parses_and_executes_real_ripgrep_grep_printer_mir() {
        let rg_dir = PathBuf::from(r"G:\gpurustc-test-corpus\ripgrep\target\debug\build\grep-printer");
        if !rg_dir.exists() {
            return;
        }
        let mut mir_path = None;
        if let Ok(entries) = std::fs::read_dir(&rg_dir) {
            for e in entries.flatten() {
                let out_dir = e.path().join("out");
                if let Ok(files) = std::fs::read_dir(&out_dir) {
                    for f in files.flatten() {
                        if f.path().extension().and_then(|s| s.to_str()) == Some("mir") {
                            mir_path = Some(f.path());
                            break;
                        }
                    }
                }
            }
        }
        let Some(mir_path) = mir_path else { return; };
        let text = std::fs::read_to_string(&mir_path).expect("read ripgrep grep-printer MIR");
        let module = parse_rustc_mir(&text).expect("parse real ripgrep grep-printer MIR");
        assert!(
            module.func_names.iter().any(|n| n == "is_space"),
            "expected ripgrep `is_space` to be imported, got: {:?}",
            module.func_names
        );

        let res = codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen ripgrep grep-printer MIR");
        for (i, m) in res.metas.iter().enumerate() {
            assert_eq!(m.status, 0, "codegen failed for {}", module.func_names[i]);
        }

        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "is_space", &[b' ' as i64]).unwrap(),
                1
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "is_space", &[b'\r' as i64]).unwrap(),
                1
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "is_space", &[b'z' as i64]).unwrap(),
                0
            );
        }
    }

    #[test]
    fn lowers_and_executes_wrapping_and_saturating_rustc_mir() {
        let mir = r#"
fn test_wrapping(_1: i64, _2: i64) -> i64 {
    let mut _0: i64;
    let _3: i64;
    let _4: i64;
    let _5: i64;

    bb0: {
        _3 = core::num::<impl i64>::wrapping_add(copy _1, copy _2) -> [return: bb1, unwind continue];
    }
    bb1: {
        _4 = core::num::<impl i64>::wrapping_sub(copy _3, copy _2) -> [return: bb2, unwind continue];
    }
    bb2: {
        _5 = core::num::<impl i64>::wrapping_mul(copy _4, const 3_i64) -> [return: bb3, unwind continue];
    }
    bb3: {
        _0 = core::num::<impl i64>::wrapping_neg(copy _5) -> [return: bb4, unwind continue];
    }
    bb4: {
        return;
    }
}

fn test_saturating(_1: i64, _2: i64, _3: u32, _4: u32) -> i64 {
    let mut _0: i64;
    let _5: i64;
    let _6: i64;
    let _7: u32;
    let _8: u32;
    let mut _9: i64;

    bb0: {
        _5 = core::num::<impl i64>::saturating_add(copy _1, copy _2) -> [return: bb1, unwind continue];
    }
    bb1: {
        _6 = core::num::<impl i64>::saturating_sub(copy _5, copy _2) -> [return: bb2, unwind continue];
    }
    bb2: {
        _7 = core::num::<impl u32>::saturating_add(copy _3, copy _4) -> [return: bb3, unwind continue];
    }
    bb3: {
        _8 = core::num::<impl u32>::saturating_sub(copy _7, const 10_u32) -> [return: bb4, unwind continue];
    }
    bb4: {
        _9 = copy _8 as i64 (IntToInt);
        _0 = core::num::<impl i64>::wrapping_add(copy _6, move _9) -> [return: bb5, unwind continue];
    }
    bb5: {
        return;
    }
}
"#;
        let (module, report) =
            parse_rustc_mir_with_report(mir).expect("parse wrapping/saturating MIR");
        assert_eq!(
            report,
            MirImportReport {
                total_fns: 2,
                imported_fns: 2,
                skipped_fns: 0,
            }
        );
        let res = codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen wrapping/saturating MIR");
        assert!(res.metas.iter().all(|m| m.status == 0));

        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            // (i64::MAX.wrapping_add(5).wrapping_sub(5).wrapping_mul(3)).wrapping_neg()
            let expected = i64::MAX
                .wrapping_add(5)
                .wrapping_sub(5)
                .wrapping_mul(3)
                .wrapping_neg();
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "test_wrapping", &[i64::MAX, 5]).unwrap(),
                expected
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "test_wrapping", &[-17, 42]).unwrap(),
                51
            );

            // saturating: i64::MAX + 100 -> i64::MAX; i64::MAX - 100 -> i64::MAX - 100;
            // u32::MAX + 50 -> u32::MAX; u32::MAX - 10 -> u32::MAX - 10
            let s_expected = (i64::MAX - 100).wrapping_add((u32::MAX - 10) as i64);
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(
                    &res,
                    "test_saturating",
                    &[i64::MAX, 100, u32::MAX as i64, 50]
                )
                .unwrap(),
                s_expected
            );
            // u32 underflow clamps to 0: (3 + 4).saturating_sub(10) == 0
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "test_saturating", &[10, 5, 3, 4]).unwrap(),
                10
            );
        }
    }

    #[test]
    fn lowers_and_executes_rotate_left_and_rotate_right_rustc_mir() {
        let mir = r#"
fn test_rotate_u32(_1: u32, _2: u32) -> u32 {
    let mut _0: u32;
    let mut _3: u32;

    bb0: {
        _3 = core::num::<impl u32>::rotate_left(copy _1, copy _2) -> [return: bb1, unwind continue];
    }
    bb1: {
        _0 = core::num::<impl u32>::rotate_right(move _3, const 5_u32) -> [return: bb2, unwind continue];
    }
    bb2: {
        return;
    }
}

fn test_rotate_u64(_1: u64, _2: u32) -> u64 {
    let mut _0: u64;
    let mut _3: u64;

    bb0: {
        _3 = core::num::<impl u64>::rotate_left(copy _1, copy _2) -> [return: bb1, unwind continue];
    }
    bb1: {
        _0 = core::num::<impl u64>::rotate_right(move _3, const 7_u32) -> [return: bb2, unwind continue];
    }
    bb2: {
        return;
    }
}
"#;
        let module = parse_rustc_mir(mir).expect("parse rotate MIR");
        assert_eq!(module.func_names, vec!["test_rotate_u32", "test_rotate_u64"]);
        let res = codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen rotate MIR");
        assert!(res.metas.iter().all(|m| m.status == 0));

        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            for &(x, n) in &[
                (0x1234_5678u32, 0u32),
                (0x1234_5678u32, 5u32),
                (0xDEAD_BEEFu32, 13u32),
                (0x8000_0001u32, 33u32),
            ] {
                let expected = x.rotate_left(n).rotate_right(5) as i64;
                let got = gpurustc_codegen::jit_exec_i64(
                    &res,
                    "test_rotate_u32",
                    &[x as i64, n as i64],
                )
                .unwrap();
                assert_eq!(got, expected, "u32 rotate failed for x={x:#x}, n={n}");
            }

            for &(x, n) in &[
                (0x0123_4567_89AB_CDEFu64, 0u32),
                (0x0123_4567_89AB_CDEFu64, 7u32),
                (0x8000_0000_0000_0001u64, 1u32),
                (0xFEDC_BA98_7654_3210u64, 41u32),
            ] {
                let expected = x.rotate_left(n).rotate_right(7) as i64;
                let got = gpurustc_codegen::jit_exec_i64(
                    &res,
                    "test_rotate_u64",
                    &[x as i64, n as i64],
                )
                .unwrap();
                assert_eq!(got, expected, "u64 rotate failed for x={x:#x}, n={n}");
            }
        }
    }

    #[test]
    fn lowers_and_executes_min_max_discriminant_lshr_bool_casts() {
        let mir = r#"
fn test_minmax(_1: i64, _2: i64, _3: u32, _4: u32) -> i64 {
    let mut _0: i64;
    let _5: i64;
    let mut _6: i64;
    let mut _7: u32;

    bb0: {
        _5 = <i64 as Ord>::min(copy _1, copy _2) -> [return: bb1, unwind continue];
    }
    bb1: {
        _7 = <u32 as Ord>::max(copy _3, copy _4) -> [return: bb2, unwind continue];
    }
    bb2: {
        _6 = move _7 as i64 (IntToInt);
        _0 = std::cmp::max::<i64>(copy _5, move _6) -> [return: bb3, unwind continue];
    }
    bb3: {
        return;
    }
}

fn test_enum_disc(_1: Color) -> i64 {
    let mut _0: i64;
    let mut _2: u8;

    bb0: {
        _2 = discriminant(_1);
        switchInt(move _2) -> [0: bb4, 1: bb3, 2: bb2, otherwise: bb1];
    }
    bb1: {
        unreachable;
    }
    bb2: {
        _0 = const 30_i64;
        goto -> bb5;
    }
    bb3: {
        _0 = const 20_i64;
        goto -> bb5;
    }
    bb4: {
        _0 = const 10_i64;
        goto -> bb5;
    }
    bb5: {
        return;
    }
}

fn test_lshr_bool_casts(_1: u32, _2: u64, _3: bool, _4: bool) -> i64 {
    let mut _0: i64;
    let _5: u32;
    let _6: u64;
    let _7: bool;
    let _8: bool;
    let _9: bool;
    let _10: bool;
    let _11: i64;
    let _12: i64;
    let _13: i64;
    let _14: i64;

    bb0: {
        _5 = Shr(copy _1, const 4_i32);
        _6 = Shr(copy _2, const 8_i32);
        _7 = BitAnd(copy _3, copy _4);
        _8 = BitXor(copy _3, copy _4);
        _9 = BitOr(move _7, move _8);
        _10 = copy _5 as bool (Transmute);
        _11 = copy _9 as i64 (IntToInt);
        _12 = copy _10 as i64 (IntToInt);
        _13 = Add(copy _5, copy _6);
        _14 = Add(move _13, move _11);
        _0 = Add(move _14, move _12);
        return;
    }
}
"#;
        let (module, report) =
            parse_rustc_mir_with_report(mir).expect("parse min/max/disc/lshr MIR");
        assert_eq!(report.total_fns, 3);
        assert_eq!(report.imported_fns, 3);
        assert_eq!(report.skipped_fns, 0);

        let res = codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen min/max/disc/lshr MIR");
        assert!(res.metas.iter().all(|m| m.status == 0));

        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            // min(-10, 50) = -10; max(100u32, 25u32) = 100; max(-10, 100) = 100
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "test_minmax", &[-10, 50, 100, 25]).unwrap(),
                100
            );
            // min(500, 300) = 300; max(10u32, 20u32) = 20; max(300, 20) = 300
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "test_minmax", &[500, 300, 10, 20]).unwrap(),
                300
            );

            // C-like enum discriminant dispatch
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "test_enum_disc", &[0]).unwrap(),
                10
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "test_enum_disc", &[1]).unwrap(),
                20
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "test_enum_disc", &[2]).unwrap(),
                30
            );

            // Logical Shr on u32 (0x8000_0000 >> 4 == 0x0800_0000, NOT sign-extended!)
            // Logical Shr on u64 (0x8000_0000_0000_0000 >> 8 == 0x0080_0000_0000_0000, NOT negative!)
            // bool: (1 & 0) | (1 ^ 0) = 1; (0x0800_0000 as bool) = 1
            let u32_in = 0x8000_0000u32 as i64;
            let u64_in = 0x8000_0000_0000_0000u64 as i64;
            let expected = (0x0800_0000i64) + (0x0080_0000_0000_0000i64) + 1 + 1;
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(
                    &res,
                    "test_lshr_bool_casts",
                    &[u32_in, u64_in, 1, 0]
                )
                .unwrap(),
                expected
            );
        }
    }

    #[test]
    fn parses_and_executes_real_tokio_bit_util_mir() {
        // Real `rustc --emit=mir` excerpt from `tokio/src/util/bit.rs` (including CTFE duplicate)
        let mir = r#"
fn mask_for(_1: u32) -> usize {
    debug n => _1;
    let mut _0: usize;
    let _2: usize;
    let mut _3: u32;
    let mut _4: (u32, bool);
    let mut _5: usize;
    let mut _6: (usize, bool);

    bb0: {
        _4 = SubWithOverflow(copy _1, const 1_u32);
        assert(!move (_4.1: bool), "attempt to compute `{} - {}`, which would overflow", copy _1, const 1_u32) -> [success: bb1, unwind continue];
    }
    bb1: {
        _3 = move (_4.0: u32);
        _2 = core::num::<impl usize>::wrapping_shl(const 1_usize, move _3) -> [return: bb2, unwind continue];
    }
    bb2: {
        _6 = SubWithOverflow(copy _2, const 1_usize);
        assert(!move (_6.1: bool), "attempt to compute `{} - {}`, which would overflow", copy _2, const 1_usize) -> [success: bb3, unwind continue];
    }
    bb3: {
        _5 = move (_6.0: usize);
        _0 = BitOr(copy _2, move _5);
        return;
    }
}

// MIR FOR CTFE
fn mask_for(_1: u32) -> usize {
    let mut _0: usize;
    bb0: {
        ConstEvalCounter;
        _0 = const 0_usize;
        return;
    }
}

fn unpack(_1: usize, _2: usize, _3: u32) -> usize {
    debug src => _1;
    debug mask => _2;
    debug shift => _3;
    let mut _0: usize;
    let mut _4: usize;
    let mut _5: bool;

    bb0: {
        _4 = BitAnd(copy _1, copy _2);
        _5 = Lt(copy _3, const 64_u32);
        assert(move _5, "attempt to shift right by `{}`, which would overflow", copy _3) -> [success: bb1, unwind continue];
    }
    bb1: {
        _0 = Shr(move _4, copy _3);
        return;
    }
}
"#;
        let (module, report) =
            parse_rustc_mir_with_report(mir).expect("parse real tokio bit.rs MIR");
        assert_eq!(module.func_names, vec!["mask_for", "unpack"]);
        assert_eq!(
            report,
            MirImportReport {
                total_fns: 2,
                imported_fns: 2,
                skipped_fns: 0,
            }
        );

        let res = codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen tokio bit.rs MIR");
        assert!(res.metas.iter().all(|m| m.status == 0));

        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "mask_for", &[8]).unwrap(),
                0xFF
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "mask_for", &[64]).unwrap(),
                -1
            );
            // Unpack top 8 bits of 0xAB00_0000_0000_0000 (tests logical 64-bit Shr!)
            let src = 0xAB00_0000_0000_0000u64 as i64;
            let mask = 0xFF00_0000_0000_0000u64 as i64;
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "unpack", &[src, mask, 56]).unwrap(),
                0xAB
            );
        }
    }

    #[test]
    fn compiles_and_executes_real_rustc_f64_and_byte_pointer_mir() {
        use std::process::Command;

        let src = r#"
pub fn f64_horner_loop(x: i64, n: i64) -> i64 {
    let mut acc: f64 = 0.5;
    let fx: f64 = x as f64;
    let mut i: i64 = 0;
    while i < n {
        acc = (acc * fx + 1.5) / 2.0 - 0.25;
        if acc < 100.0 {
            acc = acc + 1.0;
        }
        i += 1;
    }
    acc as i64
}

pub unsafe fn byte_scan(ptr: *const u8, len: usize, target: u8) -> usize {
    let mut i: usize = 0;
    let mut count: usize = 0;
    while i < len {
        let b = *ptr.add(i);
        if b == target {
            count += 1;
        }
        i += 1;
    }
    count
}

pub unsafe fn write_u8_u32_u64(p8: *mut u8, p32: *mut u32, p64: *mut u64) -> u64 {
    *p8 = 0xAB;
    *p32 = 0x1234_5678;
    let sum = (*p8 as u64) + (*p32 as u64);
    *p64 = sum;
    *p64
}
"#;
        let tmp_dir = std::env::temp_dir();
        let pid = std::process::id();
        let rs_path = tmp_dir.join(format!("gpurustc_w6_probe_{pid}.rs"));
        let mir_path = tmp_dir.join(format!("gpurustc_w6_probe_{pid}.mir"));
        std::fs::write(&rs_path, src).expect("write temp rs");

        let status = Command::new("rustc")
            .args([
                "--crate-name=w6_probe",
                "--crate-type=lib",
                "--emit=mir",
                "-C",
                "opt-level=0",
            ])
            .arg(&rs_path)
            .arg("-o")
            .arg(&mir_path)
            .status()
            .expect("invoke rustc --emit=mir");
        assert!(status.success(), "rustc --emit=mir failed");

        let mir_text = std::fs::read_to_string(&mir_path).expect("read emitted MIR");
        let _ = std::fs::remove_file(&rs_path);
        let _ = std::fs::remove_file(&mir_path);

        let (mut module, report) =
            parse_rustc_mir_with_report(&mir_text).expect("parse real rustc f64/ptr MIR");
        assert_eq!(report.total_fns, 3);
        assert_eq!(report.imported_fns, 3);
        assert_eq!(report.skipped_fns, 0);
        assert_eq!(
            module.func_names,
            vec!["f64_horner_loop", "byte_scan", "write_u8_u32_u64"]
        );

        gpurustc_codegen::optimize_mir_module(&mut module);
        let res = codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen real rustc f64/ptr MIR");
        assert!(res.metas.iter().all(|m| m.status == 0));

        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            // Reference Rust computation for f64_horner_loop
            let ref_f64 = |x: i64, n: i64| -> i64 {
                let mut acc: f64 = 0.5;
                let fx = x as f64;
                for _ in 0..n {
                    acc = (acc * fx + 1.5) / 2.0 - 0.25;
                    if acc < 100.0 {
                        acc += 1.0;
                    }
                }
                acc as i64
            };
            for &(x, n) in &[(2, 5), (3, 10), (4, 8), (-2, 6)] {
                let got = gpurustc_codegen::jit_exec_i64(&res, "f64_horner_loop", &[x, n]).unwrap();
                assert_eq!(got, ref_f64(x, n), "f64_horner_loop({x}, {n}) mismatch");
            }

            // Byte pointer scan (like ripgrep / memchr inner loop)
            let haystack = b"the quick brown fox jumps over the lazy dog; ripgrep!";
            let cnt_e = gpurustc_codegen::jit_exec_i64(
                &res,
                "byte_scan",
                &[haystack.as_ptr() as i64, haystack.len() as i64, b'e' as i64],
            )
            .unwrap();
            let expected_e = haystack.iter().filter(|&&b| b == b'e').count() as i64;
            assert_eq!(cnt_e, expected_e);

            let cnt_z = gpurustc_codegen::jit_exec_i64(
                &res,
                "byte_scan",
                &[haystack.as_ptr() as i64, haystack.len() as i64, b'Z' as i64],
            )
            .unwrap();
            assert_eq!(cnt_z, 0);

            // Sub-word & 64-bit pointer read/write
            let mut v8: u8 = 0;
            let mut v32: u32 = 0;
            let mut v64: u64 = 0;
            let got_sum = gpurustc_codegen::jit_exec_i64(
                &res,
                "write_u8_u32_u64",
                &[
                    &mut v8 as *mut u8 as i64,
                    &mut v32 as *mut u32 as i64,
                    &mut v64 as *mut u64 as i64,
                ],
            )
            .unwrap();
            assert_eq!(v8, 0xAB);
            assert_eq!(v32, 0x1234_5678);
            assert_eq!(v64, 0xABu64 + 0x1234_5678u64);
            assert_eq!(got_sum as u64, v64);
        }
    }

    #[test]
    fn compiles_and_executes_real_rustc_sroa_structs_and_tuples_mir() {
        use std::process::Command;

        let src = r#"
#[repr(C)]
pub struct Acc {
    pub sum: i64,
    pub xor: i64,
}

pub fn acc_state_machine(n: i64, seed: i64) -> i64 {
    let mut st = Acc { sum: seed, xor: 0 };
    let mut i: i64 = 0;
    while i < n {
        st.sum = st.sum.wrapping_add(i);
        st.xor = st.xor ^ (i.wrapping_mul(3));
        i += 1;
    }
    st.sum ^ st.xor
}

pub fn tuple_state_machine(a: i64, b: i64, n: i64) -> i64 {
    let mut p = (a, b);
    let mut i: i64 = 0;
    while i < n {
        // Swap + update exercises alias-safe tuple SROA
        p = (p.1.wrapping_add(p.0), p.0.wrapping_add(1));
        i += 1;
    }
    p.0.wrapping_sub(p.1)
}

pub struct Pair(pub i64, pub u32);

pub fn tuple_struct_and_3tuple(x: i64, y: u32) -> i64 {
    let p1 = Pair(x, y);
    let p2 = p1;
    let t1 = (p2.0, p2.1, x.wrapping_add(7));
    let t2 = t1;
    t2.0.wrapping_add(t2.1 as i64).wrapping_add(t2.2)
}

pub fn tuple_param_dot(a: (i64, i64), b: (i64, i64)) -> i64 {
    a.0.wrapping_mul(b.0).wrapping_add(a.1.wrapping_mul(b.1))
}
"#;
        let tmp_dir = std::env::temp_dir();
        let pid = std::process::id();
        let rs_path = tmp_dir.join(format!("gpurustc_w7_sroa_{pid}.rs"));
        let mir_path = tmp_dir.join(format!("gpurustc_w7_sroa_{pid}.mir"));
        std::fs::write(&rs_path, src).expect("write temp sroa rs");

        let status = Command::new("rustc")
            .args([
                "--crate-name=w7_sroa",
                "--crate-type=lib",
                "--emit=mir",
                "-C",
                "opt-level=0",
            ])
            .arg(&rs_path)
            .arg("-o")
            .arg(&mir_path)
            .status()
            .expect("invoke rustc --emit=mir");
        assert!(status.success(), "rustc --emit=mir failed for sroa");

        let mir_text = std::fs::read_to_string(&mir_path).expect("read emitted sroa MIR");
        let _ = std::fs::remove_file(&rs_path);
        let _ = std::fs::remove_file(&mir_path);

        let (mut module, _report) =
            parse_rustc_mir_with_report(&mir_text).expect("parse real rustc SROA MIR");
        assert_eq!(
            module.func_names,
            vec![
                "acc_state_machine",
                "tuple_state_machine",
                "tuple_struct_and_3tuple",
                "tuple_param_dot",
            ]
        );
        // `tuple_param_dot` flattens `(i64, i64), (i64, i64)` into 4 scalar param regs.
        assert_eq!(module.funcs[3].param_count, 4);

        gpurustc_codegen::optimize_mir_module(&mut module);
        let res = codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen real rustc SROA MIR");
        assert!(res.metas.iter().all(|m| m.status == 0));

        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            let ref_acc = |n: i64, seed: i64| -> i64 {
                let mut sum = seed;
                let mut xor = 0i64;
                for i in 0..n {
                    sum = sum.wrapping_add(i);
                    xor ^= i.wrapping_mul(3);
                }
                sum ^ xor
            };
            for &(n, seed) in &[(0, 42), (10, 7), (25, -100), (100, 12345)] {
                let got =
                    gpurustc_codegen::jit_exec_i64(&res, "acc_state_machine", &[n, seed]).unwrap();
                assert_eq!(got, ref_acc(n, seed), "acc_state_machine({n}, {seed})");
            }

            let ref_tup = |a: i64, b: i64, n: i64| -> i64 {
                let mut p = (a, b);
                for _ in 0..n {
                    p = (p.1.wrapping_add(p.0), p.0.wrapping_add(1));
                }
                p.0.wrapping_sub(p.1)
            };
            for &(a, b, n) in &[(1, 2, 0), (1, 2, 8), (5, -3, 12)] {
                let got =
                    gpurustc_codegen::jit_exec_i64(&res, "tuple_state_machine", &[a, b, n])
                        .unwrap();
                assert_eq!(got, ref_tup(a, b, n), "tuple_state_machine({a}, {b}, {n})");
            }

            let got_pair = gpurustc_codegen::jit_exec_i64(
                &res,
                "tuple_struct_and_3tuple",
                &[100, 0x1_0000_002Au64 as i64],
            )
            .unwrap();
            // Dirty upper bits of u32 arg `y` must be masked to 0x2A (42): 100 + 42 + 107 = 249
            assert_eq!(got_pair, 249);

            let got_dot =
                gpurustc_codegen::jit_exec_i64(&res, "tuple_param_dot", &[3, 4, 10, -2]).unwrap();
            assert_eq!(got_dot, 3 * 10 + 4 * (-2));
        }
    }

    #[test]
    fn compiles_and_executes_real_rustc_slices_and_narrow_casts_mir() {
        use std::process::Command;

        let src = r#"
pub fn count_byte(haystack: &[u8], needle: u8) -> usize {
    let mut i = 0usize;
    let mut c = 0usize;
    while i < haystack.len() {
        if haystack[i] == needle {
            c += 1;
        }
        i += 1;
    }
    c
}

pub fn sum_u16_slice(xs: &[u16]) -> u64 {
    let mut i = 0usize;
    let mut s = 0u64;
    while i < xs.len() {
        s = s.wrapping_add(xs[i] as u64);
        i += 1;
    }
    s
}

pub fn sum_u32_slice(xs: &[u32]) -> u64 {
    let mut i = 0usize;
    let mut s = 0u64;
    while i < xs.len() {
        s = s.wrapping_add(xs[i] as u64);
        i += 1;
    }
    s
}

pub fn sum_i64_slice(xs: &[i64]) -> i64 {
    let mut i = 0usize;
    let mut s = 0i64;
    while i < xs.len() {
        s = s.wrapping_add(xs[i]);
        i += 1;
    }
    s
}

pub fn fill_bytes(buf: &mut [u8], val: u8) -> usize {
    let mut i = 0usize;
    while i < buf.len() {
        buf[i] = val;
        i += 1;
    }
    buf.len()
}

pub fn str_count_byte(s: &str, needle: u8) -> usize {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut c = 0usize;
    while i < bytes.len() {
        if bytes[i] == needle {
            c += 1;
        }
        i += 1;
    }
    c
}

pub fn narrow_cast_mix(x: i64) -> i64 {
    let a = x as u16;
    let b = x as i16;
    let c = x as u32;
    let d = x as i32;
    let e = b as u32;
    (a as i64)
        .wrapping_add(b as i64)
        .wrapping_add(c as i64)
        .wrapping_add(d as i64)
        .wrapping_add(e as i64)
}
"#;
        let tmp_dir = std::env::temp_dir();
        let pid = std::process::id();
        let rs_path = tmp_dir.join(format!("gpurustc_w7_slices_{pid}.rs"));
        let mir_path = tmp_dir.join(format!("gpurustc_w7_slices_{pid}.mir"));
        std::fs::write(&rs_path, src).expect("write temp slices rs");

        let status = Command::new("rustc")
            .args([
                "--crate-name=w7_slices",
                "--crate-type=lib",
                "--emit=mir",
                "-C",
                "opt-level=0",
            ])
            .arg(&rs_path)
            .arg("-o")
            .arg(&mir_path)
            .status()
            .expect("invoke rustc --emit=mir");
        assert!(status.success(), "rustc --emit=mir failed for slices");

        let mir_text = std::fs::read_to_string(&mir_path).expect("read emitted slices MIR");
        let _ = std::fs::remove_file(&rs_path);
        let _ = std::fs::remove_file(&mir_path);

        let (mut module, report) =
            parse_rustc_mir_with_report(&mir_text).expect("parse real rustc slices MIR");
        assert_eq!(report.total_fns, 7);
        assert_eq!(report.imported_fns, 7);
        assert_eq!(report.skipped_fns, 0);
        assert_eq!(
            module.func_names,
            vec![
                "count_byte",
                "sum_u16_slice",
                "sum_u32_slice",
                "sum_i64_slice",
                "fill_bytes",
                "str_count_byte",
                "narrow_cast_mix",
            ]
        );
        // Fat-pointer slices occupy 2 ABI registers: `count_byte(&[u8], u8)` -> 3 params
        assert_eq!(module.funcs[0].param_count, 3);
        assert_eq!(module.funcs[1].param_count, 2);

        gpurustc_codegen::optimize_mir_module(&mut module);
        let res = codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen real rustc slices MIR");
        assert!(res.metas.iter().all(|m| m.status == 0));

        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            // count_byte(&[u8], u8)
            let hay = b"ripgrep searches fast and tokio schedules async tasks!";
            let got_a = gpurustc_codegen::jit_exec_i64(
                &res,
                "count_byte",
                &[hay.as_ptr() as i64, hay.len() as i64, b'a' as i64],
            )
            .unwrap();
            let exp_a = hay.iter().filter(|&&b| b == b'a').count() as i64;
            assert_eq!(got_a, exp_a);

            // Empty slice
            let got_empty = gpurustc_codegen::jit_exec_i64(
                &res,
                "count_byte",
                &[hay.as_ptr() as i64, 0, b'a' as i64],
            )
            .unwrap();
            assert_eq!(got_empty, 0);

            // sum_u16_slice(&[u16])
            let u16s: [u16; 5] = [1, 256, 0x8000, 0xFFFF, 42];
            let got_u16 = gpurustc_codegen::jit_exec_i64(
                &res,
                "sum_u16_slice",
                &[u16s.as_ptr() as i64, u16s.len() as i64],
            )
            .unwrap();
            let exp_u16: u64 = u16s.iter().map(|&v| v as u64).sum();
            assert_eq!(got_u16 as u64, exp_u16);

            // sum_u32_slice(&[u32])
            let u32s: [u32; 4] = [10, 0x8000_0000, 0xFFFF_FFFF, 7];
            let got_u32 = gpurustc_codegen::jit_exec_i64(
                &res,
                "sum_u32_slice",
                &[u32s.as_ptr() as i64, u32s.len() as i64],
            )
            .unwrap();
            let exp_u32: u64 = u32s.iter().map(|&v| v as u64).sum();
            assert_eq!(got_u32 as u64, exp_u32);

            // sum_i64_slice(&[i64])
            let i64s: [i64; 5] = [-100, 50, 1_000_000_000_000, -999_999_999_950, 7];
            let got_i64 = gpurustc_codegen::jit_exec_i64(
                &res,
                "sum_i64_slice",
                &[i64s.as_ptr() as i64, i64s.len() as i64],
            )
            .unwrap();
            let exp_i64: i64 = i64s.iter().copied().sum();
            assert_eq!(got_i64, exp_i64);

            // fill_bytes(&mut [u8], u8)
            let mut buf = [0u8; 11];
            let got_len = gpurustc_codegen::jit_exec_i64(
                &res,
                "fill_bytes",
                &[buf.as_mut_ptr() as i64, buf.len() as i64, 0x5A],
            )
            .unwrap();
            assert_eq!(got_len, 11);
            assert_eq!(buf, [0x5Au8; 11]);

            // str_count_byte(&str, u8)
            let text = "banana bandana";
            let got_n = gpurustc_codegen::jit_exec_i64(
                &res,
                "str_count_byte",
                &[text.as_ptr() as i64, text.len() as i64, b'n' as i64],
            )
            .unwrap();
            assert_eq!(got_n, 4);

            // narrow_cast_mix(x) for positive, negative, and >32-bit values
            let ref_narrow = |x: i64| -> i64 {
                let a = x as u16;
                let b = x as i16;
                let c = x as u32;
                let d = x as i32;
                let e = b as u32;
                (a as i64)
                    .wrapping_add(b as i64)
                    .wrapping_add(c as i64)
                    .wrapping_add(d as i64)
                    .wrapping_add(e as i64)
            };
            for &x in &[
                0i64,
                -1i64,
                0x1234_5678_9ABC_DEF0u64 as i64,
                0x0000_0000_0000_8001,
                -32768,
            ] {
                let got =
                    gpurustc_codegen::jit_exec_i64(&res, "narrow_cast_mix", &[x]).unwrap();
                assert_eq!(got, ref_narrow(x), "narrow_cast_mix({x:#x})");
            }
        }
    }

    #[test]
    fn lowers_and_executes_legacy_len_rvalue_on_slice() {
        let mir = r#"
fn slice_len_legacy(_1: &[i64]) -> usize {
    let mut _0: usize;
    bb0: {
        _0 = Len((*_1));
        return;
    }
}
"#;
        let module = parse_rustc_mir(mir).expect("parse Len((*_1)) MIR");
        assert_eq!(module.func_names, vec!["slice_len_legacy"]);
        assert_eq!(module.funcs[0].param_count, 2);

        let res = codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen Len((*_1)) MIR");
        assert_eq!(res.metas[0].status, 0);

        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            let xs = [1i64, 2, 3, 4, 5, 6];
            let got = gpurustc_codegen::jit_exec_i64(
                &res,
                "slice_len_legacy",
                &[xs.as_ptr() as i64, xs.len() as i64],
            )
            .unwrap();
            assert_eq!(got, 6);
        }
    }

    #[test]
    fn compiles_and_executes_real_rustc_option_result_and_enum_state_machine_mir() {
        use std::process::Command;

        let src = r#"
pub fn option_match_and_checked(x: Option<usize>, y: usize) -> usize {
    let a = match x {
        Some(v) => v.checked_add(y),
        None => Some(y),
    };
    let bonus: usize = if a.is_some() { 10 } else { 0 };
    let b = a.unwrap_or(42);
    if let Some(c) = b.checked_sub(1) {
        c.wrapping_add(bonus)
    } else {
        bonus
    }
}

pub fn result_match_and_methods(x: Result<i64, i64>, y: i64) -> i64 {
    let r: Result<i64, i64> = match x {
        Ok(v) => Ok(v.wrapping_add(y)),
        Err(e) => Err(e.wrapping_mul(2)),
    };
    let flag: i64 = if r.is_ok() { 1000 } else { -1000 };
    let body = match r {
        Ok(v) => v,
        Err(e) => -e,
    };
    body.wrapping_add(flag)
}

pub fn result_unwrap_or_test(x: Result<i64, i64>, fallback: i64) -> i64 {
    x.unwrap_or(fallback)
}

pub enum State {
    Idle,
    Running(i64),
}

pub fn enum_state_machine(n: i64) -> i64 {
    let mut st = State::Idle;
    let mut i: i64 = 0;
    while i < n {
        st = match st {
            State::Idle => State::Running(i),
            State::Running(v) => {
                if v > 10 {
                    State::Idle
                } else {
                    State::Running(v + i)
                }
            }
        };
        i += 1;
    }
    match st {
        State::Idle => -1,
        State::Running(v) => v,
    }
}
"#;
        let tmp_dir = std::env::temp_dir();
        let pid = std::process::id();
        let rs_path = tmp_dir.join(format!("gpurustc_w8_opt_res_enum_{pid}.rs"));
        let mir_path = tmp_dir.join(format!("gpurustc_w8_opt_res_enum_{pid}.mir"));
        std::fs::write(&rs_path, src).expect("write temp w8 enum rs");

        let status = Command::new("rustc")
            .args([
                "--crate-name=w8_opt_res_enum",
                "--crate-type=lib",
                "--emit=mir",
                "-C",
                "opt-level=0",
            ])
            .arg(&rs_path)
            .arg("-o")
            .arg(&mir_path)
            .status()
            .expect("invoke rustc --emit=mir");
        assert!(status.success(), "rustc --emit=mir failed for w8 enum");

        let mir_text = std::fs::read_to_string(&mir_path).expect("read emitted w8 enum MIR");
        let _ = std::fs::remove_file(&rs_path);
        let _ = std::fs::remove_file(&mir_path);

        let (mut module, _report) =
            parse_rustc_mir_with_report(&mir_text).expect("parse real rustc w8 enum MIR");
        assert_eq!(
            module.func_names,
            vec![
                "option_match_and_checked",
                "result_match_and_methods",
                "result_unwrap_or_test",
                "enum_state_machine",
            ]
        );
        // Option<usize> + usize -> 3 scalar ABI regs (tag, payload, y)
        assert_eq!(module.funcs[0].param_count, 3);
        // Result<i64, i64> + i64 -> 3 scalar ABI regs (tag, payload, y)
        assert_eq!(module.funcs[1].param_count, 3);

        gpurustc_codegen::optimize_mir_module(&mut module);
        let res = codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen real rustc w8 enum MIR");
        assert!(res.metas.iter().all(|m| m.status == 0));

        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            // Option<usize>: tag=0 (None), tag=1 (Some)
            // None, y=5 -> Some(5) -> bonus=10, b=5, checked_sub(1)=Some(4) -> 14
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "option_match_and_checked", &[0, 999, 5])
                    .unwrap(),
                14
            );
            // None, y=0 -> Some(0) -> bonus=10, b=0, checked_sub(1)=None -> 10
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "option_match_and_checked", &[0, 0, 0])
                    .unwrap(),
                10
            );
            // Some(10), y=20 -> Some(30) -> bonus=10, b=30, c=29 -> 39
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "option_match_and_checked", &[1, 10, 20])
                    .unwrap(),
                39
            );
            // Some(usize::MAX), y=1 -> checked_add overflows -> None -> bonus=0, b=42, c=41 -> 41
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(
                    &res,
                    "option_match_and_checked",
                    &[1, usize::MAX as i64, 1]
                )
                .unwrap(),
                41
            );

            // Result<i64, i64>: tag=0 (Ok), tag=1 (Err)
            // Ok(15), y=7 -> Ok(22) -> 22 + 1000 = 1022
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "result_match_and_methods", &[0, 15, 7])
                    .unwrap(),
                1022
            );
            // Err(12), y=7 -> Err(24) -> -24 - 1000 = -1024
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "result_match_and_methods", &[1, 12, 7])
                    .unwrap(),
                -1024
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "result_unwrap_or_test", &[0, 77, -1])
                    .unwrap(),
                77
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "result_unwrap_or_test", &[1, 77, -1])
                    .unwrap(),
                -1
            );

            // 2-variant scalar enum state machine
            let ref_sm = |n: i64| -> i64 {
                enum RefState {
                    Idle,
                    Running(i64),
                }
                let mut st = RefState::Idle;
                for i in 0..n {
                    st = match st {
                        RefState::Idle => RefState::Running(i),
                        RefState::Running(v) => {
                            if v > 10 {
                                RefState::Idle
                            } else {
                                RefState::Running(v + i)
                            }
                        }
                    };
                }
                match st {
                    RefState::Idle => -1,
                    RefState::Running(v) => v,
                }
            };
            for n in [0i64, 1, 2, 5, 6, 7, 10, 15] {
                let got =
                    gpurustc_codegen::jit_exec_i64(&res, "enum_state_machine", &[n]).unwrap();
                assert_eq!(got, ref_sm(n), "enum_state_machine({n}) mismatch");
            }
        }
    }

    #[test]
    fn compiles_and_executes_real_rustc_scalar_intrinsics_ascii_and_checked_mul_mir() {
        use std::process::Command;

        let src = r#"
pub fn ascii_classify(b: u8) -> i64 {
    let mut mask: i64 = 0;
    if b.is_ascii() { mask |= 1 << 0; }
    if b.is_ascii_alphabetic() { mask |= 1 << 1; }
    if b.is_ascii_uppercase() { mask |= 1 << 2; }
    if b.is_ascii_lowercase() { mask |= 1 << 3; }
    if b.is_ascii_alphanumeric() { mask |= 1 << 4; }
    if b.is_ascii_digit() { mask |= 1 << 5; }
    if b.is_ascii_hexdigit() { mask |= 1 << 6; }
    if b.is_ascii_whitespace() { mask |= 1 << 7; }
    let lo = b.to_ascii_lowercase() as i64;
    let hi = b.to_ascii_uppercase() as i64;
    mask | (lo << 16) | (hi << 24)
}

pub fn bit_and_math_ops(s: i64, u: u32) -> i64 {
    let a = s.abs();
    let ua = s.unsigned_abs() as i64;
    let cl = s.clamp(-10, 10);
    let bits = (u.count_ones() + u.leading_zeros() * 100 + u.trailing_zeros() * 10000) as i64;
    a.wrapping_add(ua).wrapping_add(cl).wrapping_add(bits)
}

pub fn checked_mul_i64(a: i64, b: i64) -> i64 {
    a.checked_mul(b).unwrap_or(-999)
}

pub fn checked_mul_u64(a: u64, b: u64) -> u64 {
    a.checked_mul(b).unwrap_or(0xDEAD)
}

pub unsafe fn ptr_cast_read_u32(p: *const u8) -> u32 {
    p.cast::<u32>().read_unaligned()
}
"#;
        let tmp_dir = std::env::temp_dir();
        let pid = std::process::id();
        let rs_path = tmp_dir.join(format!("gpurustc_w8_intrinsics_{pid}.rs"));
        let mir_path = tmp_dir.join(format!("gpurustc_w8_intrinsics_{pid}.mir"));
        std::fs::write(&rs_path, src).expect("write temp w8 intrinsics rs");

        let status = Command::new("rustc")
            .args([
                "--crate-name=w8_intrinsics",
                "--crate-type=lib",
                "--emit=mir",
                "-C",
                "opt-level=0",
            ])
            .arg(&rs_path)
            .arg("-o")
            .arg(&mir_path)
            .status()
            .expect("invoke rustc --emit=mir");
        assert!(status.success(), "rustc --emit=mir failed for w8 intrinsics");

        let mir_text =
            std::fs::read_to_string(&mir_path).expect("read emitted w8 intrinsics MIR");
        let _ = std::fs::remove_file(&rs_path);
        let _ = std::fs::remove_file(&mir_path);

        let (mut module, report) =
            parse_rustc_mir_with_report(&mir_text).expect("parse real rustc w8 intrinsics MIR");
        assert_eq!(report.total_fns, 5);
        assert_eq!(report.imported_fns, 5);
        assert_eq!(report.skipped_fns, 0);

        gpurustc_codegen::optimize_mir_module(&mut module);
        let res = codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen real rustc w8 intrinsics MIR");
        assert!(res.metas.iter().all(|m| m.status == 0));

        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            let ref_ascii = |b: u8| -> i64 {
                let mut mask: i64 = 0;
                if b.is_ascii() { mask |= 1 << 0; }
                if b.is_ascii_alphabetic() { mask |= 1 << 1; }
                if b.is_ascii_uppercase() { mask |= 1 << 2; }
                if b.is_ascii_lowercase() { mask |= 1 << 3; }
                if b.is_ascii_alphanumeric() { mask |= 1 << 4; }
                if b.is_ascii_digit() { mask |= 1 << 5; }
                if b.is_ascii_hexdigit() { mask |= 1 << 6; }
                if b.is_ascii_whitespace() { mask |= 1 << 7; }
                let lo = b.to_ascii_lowercase() as i64;
                let hi = b.to_ascii_uppercase() as i64;
                mask | (lo << 16) | (hi << 24)
            };
            for &b in &[b'A', b'z', b'f', b'0', b'9', b' ', b'\t', b'!', 0x00, 0x7F, 0xFF] {
                let got =
                    gpurustc_codegen::jit_exec_i64(&res, "ascii_classify", &[b as i64]).unwrap();
                assert_eq!(got, ref_ascii(b), "ascii_classify({b:#x}) mismatch");
            }

            let ref_bit_math = |s: i64, u: u32| -> i64 {
                let a = s.abs();
                let ua = s.unsigned_abs() as i64;
                let cl = s.clamp(-10, 10);
                let bits =
                    (u.count_ones() + u.leading_zeros() * 100 + u.trailing_zeros() * 10000) as i64;
                a.wrapping_add(ua).wrapping_add(cl).wrapping_add(bits)
            };
            for &(s, u) in &[
                (-25i64, 0u32),
                (5, 1u32),
                (100, 0x8000_0000u32),
                (-3, 0x00F0_0010u32),
                (0, u32::MAX),
            ] {
                let got = gpurustc_codegen::jit_exec_i64(&res, "bit_and_math_ops", &[s, u as i64])
                    .unwrap();
                assert_eq!(got, ref_bit_math(s, u), "bit_and_math_ops({s}, {u:#x})");
            }

            // checked_mul_i64 including -1 * i64::MIN, i64::MIN * -1, overflow, and 0
            for &(a, b) in &[
                (0i64, i64::MAX),
                (-1, i64::MIN),
                (i64::MIN, -1),
                (-1, 42),
                (12345, -678),
                (1i64 << 40, 1i64 << 30),
            ] {
                let exp = a.checked_mul(b).unwrap_or(-999);
                let got =
                    gpurustc_codegen::jit_exec_i64(&res, "checked_mul_i64", &[a, b]).unwrap();
                assert_eq!(got, exp, "checked_mul_i64({a}, {b})");
            }

            // checked_mul_u64
            for &(a, b) in &[
                (0u64, u64::MAX),
                (1, u64::MAX),
                (0x1_0000_0000u64, 0x1_0000_0000u64),
                (0xFFFF_FFFFu64, 0xFFFF_FFFFu64),
                (u64::MAX / 2, 2),
                (u64::MAX / 2 + 1, 2),
            ] {
                let exp = a.checked_mul(b).unwrap_or(0xDEAD);
                let got = gpurustc_codegen::jit_exec_i64(
                    &res,
                    "checked_mul_u64",
                    &[a as i64, b as i64],
                )
                .unwrap() as u64;
                assert_eq!(got, exp, "checked_mul_u64({a:#x}, {b:#x})");
            }

            // ptr_cast_read_u32
            let bytes: [u8; 4] = [0x78, 0x56, 0x34, 0x12];
            let got_u32 = gpurustc_codegen::jit_exec_i64(
                &res,
                "ptr_cast_read_u32",
                &[bytes.as_ptr() as i64],
            )
            .unwrap() as u32;
            assert_eq!(got_u32, 0x1234_5678);
        }
    }

    #[test]
    fn compiles_and_executes_real_rustc_poll_state_machine_mir() {
        use std::process::Command;

        let src = r#"
use core::task::Poll;

pub fn poll_state_machine(p: Poll<usize>, step: usize) -> usize {
    let mut cur: Poll<usize> = if p.is_ready() {
        match p {
            Poll::Ready(v) => Poll::Ready(v.wrapping_add(step)),
            Poll::Pending => Poll::Pending,
        }
    } else {
        if step > 10 {
            Poll::Ready(step)
        } else {
            Poll::Pending
        }
    };
    if cur.is_pending() {
        cur = Poll::Ready(step.wrapping_mul(3));
    }
    match cur {
        Poll::Ready(v) => v,
        Poll::Pending => 0,
    }
}
"#;
        let tmp_dir = std::env::temp_dir();
        let pid = std::process::id();
        let rs_path = tmp_dir.join(format!("gpurustc_w9_poll_{pid}.rs"));
        let mir_path = tmp_dir.join(format!("gpurustc_w9_poll_{pid}.mir"));
        std::fs::write(&rs_path, src).expect("write temp w9 poll rs");

        let status = Command::new("rustc")
            .args([
                "--edition=2021",
                "--crate-name=w9_poll",
                "--crate-type=lib",
                "--emit=mir",
                "-C",
                "opt-level=0",
            ])
            .arg(&rs_path)
            .arg("-o")
            .arg(&mir_path)
            .status()
            .expect("invoke rustc --emit=mir");
        assert!(status.success(), "rustc --emit=mir failed for w9 poll");

        let mir_text = std::fs::read_to_string(&mir_path).expect("read emitted w9 poll MIR");
        let _ = std::fs::remove_file(&rs_path);
        let _ = std::fs::remove_file(&mir_path);

        let (mut module, report) =
            parse_rustc_mir_with_report(&mir_text).expect("parse real rustc w9 poll MIR");
        assert_eq!(report.total_fns, 1);
        assert_eq!(report.imported_fns, 1);
        assert_eq!(module.func_names, vec!["poll_state_machine"]);
        // Poll<usize> + usize -> 3 scalar ABI regs (tag, payload, step)
        assert_eq!(module.funcs[0].param_count, 3);

        gpurustc_codegen::optimize_mir_module(&mut module);
        let res = codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen real rustc w9 poll MIR");
        assert!(res.metas.iter().all(|m| m.status == 0));

        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            // Poll::Ready(v) has tag=0; Poll::Pending has tag=1
            // Ready(100), step=7 -> Ready(107) -> 107
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "poll_state_machine", &[0, 100, 7]).unwrap(),
                107
            );
            // Pending, step=20 (>10) -> Ready(20) -> 20
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "poll_state_machine", &[1, 999, 20]).unwrap(),
                20
            );
            // Pending, step=5 (<=10) -> Pending -> is_pending() -> Ready(15) -> 15
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "poll_state_machine", &[1, 999, 5]).unwrap(),
                15
            );
        }
    }

    #[test]
    fn compiles_and_executes_real_rustc_nonzero_and_range_mir() {
        use std::process::Command;

        let src = r#"
use core::num::NonZeroU64;
use core::ops::Range;

pub fn nonzero_ops(v: u64, fallback: u64) -> u64 {
    let nz_opt = NonZeroU64::new(v);
    let fb = unsafe { NonZeroU64::new_unchecked(fallback | 1) };
    let chosen = nz_opt.unwrap_or(fb);
    chosen.get()
}

pub fn range_check(start: usize, end: usize, probe: usize) -> i64 {
    let r: Range<usize> = start..end;
    if r.is_empty() {
        -1
    } else if r.contains(&probe) {
        1
    } else {
        0
    }
}

pub fn range_param_contains(r: Range<usize>, probe: usize) -> bool {
    !r.is_empty() && r.contains(&probe)
}
"#;
        let tmp_dir = std::env::temp_dir();
        let pid = std::process::id();
        let rs_path = tmp_dir.join(format!("gpurustc_w9_nz_rng_{pid}.rs"));
        let mir_path = tmp_dir.join(format!("gpurustc_w9_nz_rng_{pid}.mir"));
        std::fs::write(&rs_path, src).expect("write temp w9 nz/range rs");

        let status = Command::new("rustc")
            .args([
                "--edition=2021",
                "--crate-name=w9_nz_rng",
                "--crate-type=lib",
                "--emit=mir",
                "-C",
                "opt-level=0",
            ])
            .arg(&rs_path)
            .arg("-o")
            .arg(&mir_path)
            .status()
            .expect("invoke rustc --emit=mir");
        assert!(status.success(), "rustc --emit=mir failed for w9 nz/range");

        let mir_text =
            std::fs::read_to_string(&mir_path).expect("read emitted w9 nz/range MIR");
        let _ = std::fs::remove_file(&rs_path);
        let _ = std::fs::remove_file(&mir_path);

        let (mut module, report) =
            parse_rustc_mir_with_report(&mir_text).expect("parse real rustc w9 nz/range MIR");
        assert_eq!(report.total_fns, 3);
        assert_eq!(report.imported_fns, 3);
        assert_eq!(
            module.func_names,
            vec!["nonzero_ops", "range_check", "range_param_contains"]
        );
        // Range<usize> + usize -> 3 scalar ABI regs (start, end, probe)
        assert_eq!(module.funcs[2].param_count, 3);

        gpurustc_codegen::optimize_mir_module(&mut module);
        let res = codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen real rustc w9 nz/range MIR");
        assert!(res.metas.iter().all(|m| m.status == 0));

        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            // NonZeroU64::new + new_unchecked + unwrap_or + get
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "nonzero_ops", &[42, 10]).unwrap(),
                42
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "nonzero_ops", &[0, 10]).unwrap(),
                11
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "nonzero_ops", &[0, 0]).unwrap(),
                1
            );

            // Range<usize>::is_empty + contains
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "range_check", &[10, 10, 10]).unwrap(),
                -1
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "range_check", &[20, 10, 15]).unwrap(),
                -1
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "range_check", &[10, 20, 10]).unwrap(),
                1
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "range_check", &[10, 20, 19]).unwrap(),
                1
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "range_check", &[10, 20, 20]).unwrap(),
                0
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "range_check", &[10, 20, 9]).unwrap(),
                0
            );

            // Range<usize> parameter
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "range_param_contains", &[5, 15, 10])
                    .unwrap(),
                1
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "range_param_contains", &[5, 15, 15])
                    .unwrap(),
                0
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "range_param_contains", &[15, 5, 10])
                    .unwrap(),
                0
            );
        }
    }

    #[test]
    fn compiles_and_executes_real_rustc_byteswap_pow2_and_ord_cmp_mir() {
        use std::process::Command;

        let src = r#"
use core::cmp::Ordering;

pub fn swap_u16_be(x: u16) -> u16 {
    u16::from_be(x.to_be()).swap_bytes()
}

pub fn swap_u32_be(x: u32) -> u32 {
    x.to_be()
}

pub fn swap_u64_be(x: u64) -> u64 {
    u64::from_le(x.to_le()).swap_bytes()
}

pub fn pow2_u32(x: u32) -> u32 {
    x.next_power_of_two()
}

pub fn ord_cmp_u64(a: u64, b: u64) -> i64 {
    match a.cmp(&b) {
        Ordering::Less => -10,
        Ordering::Equal => 0,
        Ordering::Greater => 10,
    }
}

pub fn ord_cmp_i64(a: i64, b: i64) -> i64 {
    match a.cmp(&b) {
        Ordering::Less => -1,
        Ordering::Equal => 0,
        Ordering::Greater => 1,
    }
}
"#;
        let tmp_dir = std::env::temp_dir();
        let pid = std::process::id();
        let rs_path = tmp_dir.join(format!("gpurustc_w9_bytes_ord_{pid}.rs"));
        let mir_path = tmp_dir.join(format!("gpurustc_w9_bytes_ord_{pid}.mir"));
        std::fs::write(&rs_path, src).expect("write temp w9 bytes/ord rs");

        let status = Command::new("rustc")
            .args([
                "--edition=2021",
                "--crate-name=w9_bytes_ord",
                "--crate-type=lib",
                "--emit=mir",
                "-C",
                "opt-level=0",
            ])
            .arg(&rs_path)
            .arg("-o")
            .arg(&mir_path)
            .status()
            .expect("invoke rustc --emit=mir");
        assert!(status.success(), "rustc --emit=mir failed for w9 bytes/ord");

        let mir_text =
            std::fs::read_to_string(&mir_path).expect("read emitted w9 bytes/ord MIR");
        let _ = std::fs::remove_file(&rs_path);
        let _ = std::fs::remove_file(&mir_path);

        let (mut module, report) =
            parse_rustc_mir_with_report(&mir_text).expect("parse real rustc w9 bytes/ord MIR");
        assert_eq!(report.total_fns, 6);
        assert_eq!(report.imported_fns, 6);
        assert_eq!(report.skipped_fns, 0);

        gpurustc_codegen::optimize_mir_module(&mut module);
        let res = codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen real rustc w9 bytes/ord MIR");
        assert!(res.metas.iter().all(|m| m.status == 0));

        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            for &x in &[0x0000u16, 0x1234, 0xABCD, 0xFF01] {
                let got = gpurustc_codegen::jit_exec_i64(&res, "swap_u16_be", &[x as i64])
                    .unwrap() as u16;
                assert_eq!(got, x.swap_bytes(), "swap_u16_be({x:#06x})");
            }

            for &x in &[0x0000_0000u32, 0x1234_5678, 0xDEAD_BEEF, 0x0102_0304] {
                let got = gpurustc_codegen::jit_exec_i64(&res, "swap_u32_be", &[x as i64])
                    .unwrap() as u32;
                assert_eq!(got, x.to_be(), "swap_u32_be({x:#010x})");
            }

            for &x in &[
                0u64,
                0x0123_4567_89AB_CDEF,
                0xDEAD_BEEF_CAFE_BABE,
                0x8000_0000_0000_0001,
            ] {
                let got = gpurustc_codegen::jit_exec_i64(&res, "swap_u64_be", &[x as i64])
                    .unwrap() as u64;
                assert_eq!(got, x.swap_bytes(), "swap_u64_be({x:#018x})");
            }

            for &x in &[0u32, 1, 2, 3, 4, 5, 16, 17, 1000, 0x4000_0001] {
                let got = gpurustc_codegen::jit_exec_i64(&res, "pow2_u32", &[x as i64])
                    .unwrap() as u32;
                assert_eq!(got, x.next_power_of_two(), "pow2_u32({x})");
            }

            // Unsigned u64 Ord::cmp (including values with high bit set!)
            for &(a, b, exp) in &[
                (0u64, 1u64, -10i64),
                (5, 5, 0),
                (10, 2, 10),
                (1, u64::MAX, -10),
                (u64::MAX, 1, 10),
                (u64::MAX, u64::MAX, 0),
            ] {
                let got = gpurustc_codegen::jit_exec_i64(
                    &res,
                    "ord_cmp_u64",
                    &[a as i64, b as i64],
                )
                .unwrap();
                assert_eq!(got, exp, "ord_cmp_u64({a:#x}, {b:#x})");
            }

            // Signed i64 Ord::cmp
            for &(a, b, exp) in &[
                (-100i64, 100i64, -1i64),
                (42, 42, 0),
                (100, -100, 1),
                (i64::MIN, i64::MAX, -1),
                (i64::MAX, i64::MIN, 1),
            ] {
                let got =
                    gpurustc_codegen::jit_exec_i64(&res, "ord_cmp_i64", &[a, b]).unwrap();
                assert_eq!(got, exp, "ord_cmp_i64({a}, {b})");
            }
        }
    }

    #[test]
    fn compiles_and_executes_real_rustc_2024_closure_combinators_and_nonzero_downcast() {
        use std::process::Command;

        let src = r#"
use core::num::NonZeroU64;

pub fn nz_map_unwrap_or(v: u64) -> u64 {
    NonZeroU64::new(v).map(|n| n.get()).unwrap_or(1)
}

pub fn nz_match_downcast(v: u64) -> u64 {
    match NonZeroU64::new(v) {
        Some(n) => n.get(),
        None => 1,
    }
}

pub fn opt_map_and_then_unwrap_or_else(x: Option<i64>) -> i64 {
    let a = x
        .map(|v| v * 2 + 1)
        .and_then(|v| if v > 10 { Some(v - 3) } else { None })
        .unwrap_or_else(|| 42);
    let b = if x.is_some_and(|v| v > 0) { 100 } else { 0 };
    a + b
}

pub fn res_map_unwrap_or_else(r: Result<i64, i64>) -> i64 {
    r.map(|v| v + 10).unwrap_or_else(|e| e * -3)
}
"#;
        let tmp_dir = std::env::temp_dir();
        let pid = std::process::id();
        let rs_path = tmp_dir.join(format!("gpurustc_w10_closures_{pid}.rs"));
        let mir_path = tmp_dir.join(format!("gpurustc_w10_closures_{pid}.mir"));
        std::fs::write(&rs_path, src).expect("write temp w10 closures rs");

        let status = Command::new("rustc")
            .args([
                "--edition=2024",
                "--crate-name=w10_closures",
                "--crate-type=lib",
                "--emit=mir",
                "-C",
                "opt-level=0",
            ])
            .arg(&rs_path)
            .arg("-o")
            .arg(&mir_path)
            .status()
            .expect("invoke rustc --edition=2024 --emit=mir");
        assert!(status.success(), "rustc --emit=mir failed for w10 closures");

        let mir_text =
            std::fs::read_to_string(&mir_path).expect("read emitted w10 closures MIR");
        let _ = std::fs::remove_file(&rs_path);
        let _ = std::fs::remove_file(&mir_path);

        let (mut module, report) = parse_rustc_mir_with_report(&mir_text)
            .expect("parse real rustc 2024 closure combinators MIR");
        assert_eq!(report.imported_fns, 4);
        assert_eq!(
            module.func_names,
            vec![
                "nz_map_unwrap_or",
                "nz_match_downcast",
                "opt_map_and_then_unwrap_or_else",
                "res_map_unwrap_or_else",
            ]
        );

        gpurustc_codegen::optimize_mir_module(&mut module);
        let res = codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen real rustc 2024 closure combinators MIR");
        assert!(res.metas.iter().all(|m| m.status == 0));

        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            // NonZeroU64::new(v).map(|n| n.get()).unwrap_or(1) and match downcast
            for &(v, exp) in &[(0u64, 1u64), (1, 1), (42, 42), (u64::MAX, u64::MAX)] {
                let got_map =
                    gpurustc_codegen::jit_exec_i64(&res, "nz_map_unwrap_or", &[v as i64]).unwrap()
                        as u64;
                let got_match =
                    gpurustc_codegen::jit_exec_i64(&res, "nz_match_downcast", &[v as i64]).unwrap()
                        as u64;
                assert_eq!(got_map, exp, "nz_map_unwrap_or({v})");
                assert_eq!(got_match, exp, "nz_match_downcast({v})");
            }

            // Option::map + and_then + unwrap_or_else + is_some_and
            // None (tag=0): a=42, b=0 -> 42
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(
                    &res,
                    "opt_map_and_then_unwrap_or_else",
                    &[0, 999]
                )
                .unwrap(),
                42
            );
            // Some(-5) (tag=1): map->-9, and_then->None, unwrap_or_else->42; is_some_and(-5>0)->false(0) => 42
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(
                    &res,
                    "opt_map_and_then_unwrap_or_else",
                    &[1, -5]
                )
                .unwrap(),
                42
            );
            // Some(3): map->7 (<=10), and_then->None->42; is_some_and(3>0)->true(100) => 142
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(
                    &res,
                    "opt_map_and_then_unwrap_or_else",
                    &[1, 3]
                )
                .unwrap(),
                142
            );
            // Some(10): map->21 (>10), and_then->Some(18)->18; is_some_and(10>0)->true(100) => 118
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(
                    &res,
                    "opt_map_and_then_unwrap_or_else",
                    &[1, 10]
                )
                .unwrap(),
                118
            );

            // Result::map + unwrap_or_else (Ok tag=0, Err tag=1)
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "res_map_unwrap_or_else", &[0, 25]).unwrap(),
                35
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "res_map_unwrap_or_else", &[1, 7]).unwrap(),
                -21
            );
        }
    }

    #[test]
    fn compiles_and_executes_real_rustc_2024_f32_div_ceil_and_then_some() {
        use std::process::Command;

        let src = r#"
pub fn f32_compute(a_int: i64, b_int: i64) -> i64 {
    let a: f32 = a_int as f32;
    let b: f32 = b_int as f32;
    let c: f32 = (a + b) * 1.5f32 - (a / 2.0f32);
    let d: f32 = -c;
    let picked: f64 = if c > b && a <= b {
        c as f64
    } else if c < b {
        (d + 4.0f32) as f64
    } else {
        (c * 2.0f32) as f64
    };
    picked as i64
}

pub fn div_ceil_u32_u64(a32: u32, b32: u32, a64: u64, b64: u64) -> u64 {
    let q32 = a32.div_ceil(b32) as u64;
    let q64 = a64.div_ceil(b64);
    q32.wrapping_add(q64)
}

pub fn then_some_and_ord(a: u64, b: u64, flag: bool) -> u64 {
    let lo = core::cmp::Ord::min(a, b);
    let hi = core::cmp::Ord::max(a, b);
    flag.then_some(hi.div_ceil(lo)).unwrap_or(hi - lo)
}
"#;
        let tmp_dir = std::env::temp_dir();
        let pid = std::process::id();
        let rs_path = tmp_dir.join(format!("gpurustc_w10_f32_helpers_{pid}.rs"));
        let mir_path = tmp_dir.join(format!("gpurustc_w10_f32_helpers_{pid}.mir"));
        std::fs::write(&rs_path, src).expect("write temp w10 f32/helpers rs");

        let status = Command::new("rustc")
            .args([
                "--edition=2024",
                "--crate-name=w10_f32_helpers",
                "--crate-type=lib",
                "--emit=mir",
                "-C",
                "opt-level=0",
            ])
            .arg(&rs_path)
            .arg("-o")
            .arg(&mir_path)
            .status()
            .expect("invoke rustc --edition=2024 --emit=mir");
        assert!(status.success(), "rustc --emit=mir failed for w10 f32/helpers");

        let mir_text =
            std::fs::read_to_string(&mir_path).expect("read emitted w10 f32/helpers MIR");
        let _ = std::fs::remove_file(&rs_path);
        let _ = std::fs::remove_file(&mir_path);

        let (mut module, report) = parse_rustc_mir_with_report(&mir_text)
            .expect("parse real rustc 2024 f32/div_ceil/then_some MIR");
        assert_eq!(report.total_fns, 3);
        assert_eq!(report.imported_fns, 3);
        assert_eq!(report.skipped_fns, 0);

        gpurustc_codegen::optimize_mir_module(&mut module);
        let res = codegen_module_cpu(&module, TargetAbi::host_default())
            .expect("codegen real rustc 2024 f32/div_ceil/then_some MIR");
        assert!(res.metas.iter().all(|m| m.status == 0));

        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            let ref_f32 = |a_int: i64, b_int: i64| -> i64 {
                let a: f32 = a_int as f32;
                let b: f32 = b_int as f32;
                let c: f32 = (a + b) * 1.5f32 - (a / 2.0f32);
                let d: f32 = -c;
                let picked: f64 = if c > b && a <= b {
                    c as f64
                } else if c < b {
                    (d + 4.0f32) as f64
                } else {
                    (c * 2.0f32) as f64
                };
                picked as i64
            };
            for &(a, b) in &[(4i64, 10i64), (20, 4), (-10, 2), (8, 8)] {
                let got =
                    gpurustc_codegen::jit_exec_i64(&res, "f32_compute", &[a, b]).unwrap();
                assert_eq!(got, ref_f32(a, b), "f32_compute({a}, {b})");
            }

            // div_ceil for u32 and u64 (including u64 >= 2^63!)
            for &(a32, b32, a64, b64) in &[
                (0u32, 5u32, 0u64, 7u64),
                (10, 3, 100, 7),
                (u32::MAX, 2, u64::MAX, 2),
                (100, 10, u64::MAX, 1),
                (7, 7, u64::MAX, 1u64 << 63),
                (1, 2, (1u64 << 63) + 5, 3),
            ] {
                let exp = (a32.div_ceil(b32) as u64).wrapping_add(a64.div_ceil(b64));
                let got = gpurustc_codegen::jit_exec_i64(
                    &res,
                    "div_ceil_u32_u64",
                    &[a32 as i64, b32 as i64, a64 as i64, b64 as i64],
                )
                .unwrap() as u64;
                assert_eq!(
                    got, exp,
                    "div_ceil_u32_u64({a32}, {b32}, {a64:#x}, {b64:#x})"
                );
            }

            // bool::then_some + Ord::min/max + div_ceil
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "then_some_and_ord", &[3, 10, 1]).unwrap()
                    as u64,
                4
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "then_some_and_ord", &[3, 10, 0]).unwrap()
                    as u64,
                7
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res, "then_some_and_ord", &[25, 4, 1]).unwrap()
                    as u64,
                7
            );
        }
    }

    #[test]
    fn compiles_and_executes_real_rustc_mcu_firmware_rv32_and_thumb2() {
        let src_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("examples")
            .join("mcu_firmware.rs");
        let tmp_dir = std::env::temp_dir();
        let mir_path = tmp_dir.join(format!("gpurustc_mcu_fw_test_{}.mir", std::process::id()));
        let status = std::process::Command::new("rustc")
            .args([
                "--edition",
                "2024",
                "--crate-type",
                "lib",
                "--target",
                "thumbv7em-none-eabihf",
                "--emit=mir",
                "-o",
            ])
            .arg(&mir_path)
            .arg(&src_path)
            .status()
            .expect("invoke rustc --target thumbv7em-none-eabihf");
        assert!(status.success(), "rustc failed on examples/mcu_firmware.rs");
        let mir_text = std::fs::read_to_string(&mir_path).expect("read mcu mir");
        let _ = std::fs::remove_file(&mir_path);

        for abi in [TargetAbi::Riscv32Imac, TargetAbi::Thumbv7em, TargetAbi::Thumbv6m] {
            let mut module = parse_rustc_mir(&mir_text).expect("parse mcu mir");
            gpurustc_codegen::optimize_mir_module_with_level(
                &mut module,
                gpurustc_ir::OptLevel::O2,
            );
            gpurustc_codegen::strip_64bit_norm_for_mcu_abi(&mut module, abi);
            let res = codegen_module_cpu(&module, abi).expect("mcu codegen");
            let mut mmio = gpurustc_codegen::emu_mcu::MmioBank::default();

            // pid_step_q8(err, prev_err, integral, kp)
            assert_eq!(
                gpurustc_codegen::emu_mcu::emu_exec_i32(
                    &res,
                    "pid_step_q8",
                    &[100, 80, 50, 12],
                    &mut mmio
                )
                .unwrap(),
                (100 * 12 + 50 * 2 + (100 - 80) * 5) >> 8
            );

            // crc32_step(0xFFFF_FFFF, 0x31)
            let mut ref_crc = 0xFFFF_FFFFu32 ^ 0x31u32;
            for _ in 0..8 {
                if (ref_crc & 1) != 0 {
                    ref_crc = (ref_crc >> 1) ^ 0xEDB8_8320;
                } else {
                    ref_crc >>= 1;
                }
            }
            assert_eq!(
                gpurustc_codegen::emu_mcu::emu_exec_i32(
                    &res,
                    "crc32_step",
                    &[0xFFFF_FFFFu32 as i32, 0x31],
                    &mut mmio
                )
                .unwrap() as u32,
                ref_crc
            );

            // gpio_set_mask via real core::ptr::read_volatile / write_volatile
            mmio.regs.insert(0x4002_0014, 0x0000_00F0);
            let next = gpurustc_codegen::emu_mcu::emu_exec_i32(
                &res,
                "gpio_set_mask",
                &[0x4002_0014u32 as i32, 0x0000_0005, 0x0000_0020],
                &mut mmio,
            )
            .unwrap() as u32;
            assert_eq!(next, 0x0000_00D5);
            assert_eq!(mmio.regs.get(&0x4002_0014).copied().unwrap(), 0x0000_00D5);

            // adc_clamp_scale & fib_mcu
            assert_eq!(
                gpurustc_codegen::emu_mcu::emu_exec_i32(
                    &res,
                    "adc_clamp_scale",
                    &[10, 50, 100],
                    &mut mmio
                )
                .unwrap(),
                0
            );
            assert_eq!(
                gpurustc_codegen::emu_mcu::emu_exec_i32(
                    &res,
                    "adc_clamp_scale",
                    &[180, 50, 100],
                    &mut mmio
                )
                .unwrap(),
                300
            );
            assert_eq!(
                gpurustc_codegen::emu_mcu::emu_exec_i32(
                    &res,
                    "adc_clamp_scale",
                    &[75, 50, 100],
                    &mut mmio
                )
                .unwrap(),
                75
            );
            assert_eq!(
                gpurustc_codegen::emu_mcu::emu_exec_i32(&res, "fib_mcu", &[20], &mut mmio)
                    .unwrap(),
                6765
            );
        }
    }

    #[test]
    fn wave13_crc_rs_parity_and_64bit_mcu_guard() {
        let src = r#"
#![no_std]
pub fn crc8(poly: u8, reflect: bool, mut value: u8) -> u8 {
    let mut i = 0;
    if reflect {
        while i < 8 {
            value = (value >> 1) ^ ((value & 1) * poly);
            i += 1;
        }
    } else {
        while i < 8 {
            value = (value << 1) ^ (((value >> 7) & 1) * poly);
            i += 1;
        }
    }
    value
}

pub fn crc16(poly: u16, reflect: bool, mut value: u16) -> u16 {
    if reflect {
        let mut i = 0;
        while i < 8 {
            value = (value >> 1) ^ ((value & 1) * poly);
            i += 1;
        }
    } else {
        value <<= 8;
        let mut i = 0;
        while i < 8 {
            value = (value << 1) ^ (((value >> 15) & 1) * poly);
            i += 1;
        }
    }
    value
}

pub fn crc32(poly: u32, reflect: bool, mut value: u32) -> u32 {
    if reflect {
        let mut i = 0;
        while i < 8 {
            value = (value >> 1) ^ ((value & 1) * poly);
            i += 1;
        }
    } else {
        value <<= 24;
        let mut i = 0;
        while i < 8 {
            value = (value << 1) ^ (((value >> 31) & 1) * poly);
            i += 1;
        }
    }
    value
}

pub fn crc64(poly: u64, reflect: bool, mut value: u64) -> u64 {
    if reflect {
        let mut i = 0;
        while i < 8 {
            value = (value >> 1) ^ ((value & 1) * poly);
            i += 1;
        }
    } else {
        value <<= 56;
        let mut i = 0;
        while i < 8 {
            value = (value << 1) ^ (((value >> 63) & 1) * poly);
            i += 1;
        }
    }
    value
}
"#;
        let tmp = std::env::temp_dir().join(format!("gpurustc_w13_crc_{}", std::process::id()));
        let src_path = tmp.with_extension("rs");
        let mir_path = tmp.with_extension("mir");
        std::fs::write(&src_path, src).expect("write crc src");
        let status = std::process::Command::new("rustc")
            .args([
                "--edition",
                "2024",
                "--crate-type",
                "lib",
                "--target",
                "thumbv6m-none-eabi",
                "--emit=mir",
                "-C",
                "opt-level=0",
                "-o",
            ])
            .arg(&mir_path)
            .arg(&src_path)
            .status()
            .expect("invoke rustc on crc test");
        let _ = std::fs::remove_file(&src_path);
        assert!(status.success(), "rustc failed on crc test");
        let mir_text = std::fs::read_to_string(&mir_path).expect("read crc mir");
        let _ = std::fs::remove_file(&mir_path);

        // Golden Rust implementations
        let ref_crc8 = |poly: u8, reflect: bool, mut v: u8| -> u8 {
            if reflect {
                for _ in 0..8 {
                    v = (v >> 1) ^ ((v & 1).wrapping_mul(poly));
                }
            } else {
                for _ in 0..8 {
                    v = (v << 1) ^ (((v >> 7) & 1).wrapping_mul(poly));
                }
            }
            v
        };
        let ref_crc16 = |poly: u16, reflect: bool, mut v: u16| -> u16 {
            if reflect {
                for _ in 0..8 {
                    v = (v >> 1) ^ ((v & 1).wrapping_mul(poly));
                }
            } else {
                v <<= 8;
                for _ in 0..8 {
                    v = (v << 1) ^ (((v >> 15) & 1).wrapping_mul(poly));
                }
            }
            v
        };
        let ref_crc32 = |poly: u32, reflect: bool, mut v: u32| -> u32 {
            if reflect {
                for _ in 0..8 {
                    v = (v >> 1) ^ ((v & 1).wrapping_mul(poly));
                }
            } else {
                v <<= 24;
                for _ in 0..8 {
                    v = (v << 1) ^ (((v >> 31) & 1).wrapping_mul(poly));
                }
            }
            v
        };
        let ref_crc64 = |poly: u64, reflect: bool, mut v: u64| -> u64 {
            if reflect {
                for _ in 0..8 {
                    v = (v >> 1) ^ ((v & 1).wrapping_mul(poly));
                }
            } else {
                v <<= 56;
                for _ in 0..8 {
                    v = (v << 1) ^ (((v >> 63) & 1).wrapping_mul(poly));
                }
            }
            v
        };

        // 1. Wave 15: ALL 4 crc-rs functions (including crc64 via two-register pairs)
        // must import and match golden output on RV32IMAC, Thumb-2, and Thumb-1.
        for abi in [TargetAbi::Riscv32Imac, TargetAbi::Thumbv7em, TargetAbi::Thumbv6m] {
            let (mut module, report) =
                parse_rustc_mir_for_target(&mir_text, abi).expect("parse crc mir for mcu");
            assert_eq!(report.total_fns, 4);
            assert_eq!(module.func_names.len(), 4, "all 4 crc fns must import on {abi:?}");
            assert!(module.func_names.iter().any(|n| n == "crc64"));

            gpurustc_codegen::optimize_mir_module_with_level(
                &mut module,
                gpurustc_ir::OptLevel::Os,
            );
            gpurustc_codegen::strip_64bit_norm_for_mcu_abi(&mut module, abi);
            let res = codegen_module_cpu(&module, abi).expect("crc mcu codegen");
            let mut mmio = gpurustc_codegen::emu_mcu::MmioBank::default();

            for &reflect in &[false, true] {
                for &(poly, val) in &[(0x07u8, 0x31u8), (0x31u8, 0xA5u8), (0x9Bu8, 0xFFu8)] {
                    let got = gpurustc_codegen::emu_mcu::emu_exec_i32(
                        &res,
                        "crc8",
                        &[poly as i32, reflect as i32, val as i32],
                        &mut mmio,
                    )
                    .unwrap() as u32;
                    assert_eq!(
                        got,
                        ref_crc8(poly, reflect, val) as u32,
                        "crc8 mismatch on {abi:?} reflect={reflect} poly=0x{poly:x} val=0x{val:x}"
                    );
                }
                for &(poly, val) in &[(0x1021u16, 0x3132u16), (0x8005u16, 0xABCDu16), (0xA001u16, 0xFFFFu16)] {
                    let got = gpurustc_codegen::emu_mcu::emu_exec_i32(
                        &res,
                        "crc16",
                        &[poly as i32, reflect as i32, val as i32],
                        &mut mmio,
                    )
                    .unwrap() as u32;
                    assert_eq!(
                        got,
                        ref_crc16(poly, reflect, val) as u32,
                        "crc16 mismatch on {abi:?} reflect={reflect} poly=0x{poly:x} val=0x{val:x}"
                    );
                }
                for &(poly, val) in &[
                    (0x04C1_1DB7u32, 0x0000_0031u32),
                    (0xEDB8_8320u32, 0xFFFF_FFFFu32),
                    (0x1EDC_6F41u32, 0x8000_0001u32),
                ] {
                    let got = gpurustc_codegen::emu_mcu::emu_exec_i32(
                        &res,
                        "crc32",
                        &[poly as i32, reflect as i32, val as i32],
                        &mut mmio,
                    )
                    .unwrap() as u32;
                    assert_eq!(
                        got,
                        ref_crc32(poly, reflect, val),
                        "crc32 mismatch on {abi:?} reflect={reflect} poly=0x{poly:x} val=0x{val:x}"
                    );
                }
                for &(poly, val) in &[
                    (0x42F0_E1EB_A9EA_3693u64, 0x0000_0000_0000_0031u64),
                    (0xC96C_5795_D787_0F42u64, 0x0123_4567_89AB_CDEFu64),
                    (0x95AC_9329_AC4B_C9B5u64, 0xFFFF_FFFF_FFFF_FFFFu64),
                ] {
                    let slots: Vec<u32> = if abi.is_thumb() {
                        // AAPCS: (r0, r1)=poly, r2=reflect, pad r3, [sp+0, sp+4]=value
                        vec![
                            poly as u32,
                            (poly >> 32) as u32,
                            reflect as u32,
                            0,
                            val as u32,
                            (val >> 32) as u32,
                        ]
                    } else {
                        // RV32 ilp32: (a0, a1)=poly, a2=reflect, (a3, a4)=value
                        vec![
                            poly as u32,
                            (poly >> 32) as u32,
                            reflect as u32,
                            val as u32,
                            (val >> 32) as u32,
                        ]
                    };
                    let got = gpurustc_codegen::emu_mcu::emu_exec_u64_slots(
                        &res, "crc64", &slots, &mut mmio,
                    )
                    .unwrap();
                    assert_eq!(
                        got,
                        ref_crc64(poly, reflect, val),
                        "crc64 mismatch on {abi:?} reflect={reflect} poly=0x{poly:x} val=0x{val:x}"
                    );
                }
            }
        }

        // 2. Verify unsupported types (u128, i128, f64, and f32 on v6m/rv32) are still skipped.
        let guard_src = r#"
#![no_std]
pub fn ok_u32(x: u32) -> u32 { x ^ 1 }
pub fn skip_u128(x: u128) -> u128 { x + 1 }
pub fn skip_f64(x: f64) -> f64 { x + 1.0 }
pub fn skip_f32_non_v7em(x: f32) -> f32 { x + 1.0 }
"#;
        let gtmp = std::env::temp_dir().join(format!("gpurustc_w15_guard_{}", std::process::id()));
        let gsrc = gtmp.with_extension("rs");
        let gmir = gtmp.with_extension("mir");
        std::fs::write(&gsrc, guard_src).expect("write guard src");
        let gstat = std::process::Command::new("rustc")
            .args(["--edition", "2024", "--crate-type", "lib", "--target", "thumbv6m-none-eabi", "--emit=mir", "-C", "opt-level=0", "-o"])
            .arg(&gmir)
            .arg(&gsrc)
            .status()
            .expect("invoke rustc guard");
        let _ = std::fs::remove_file(&gsrc);
        assert!(gstat.success());
        let gmir_text = std::fs::read_to_string(&gmir).expect("read guard mir");
        let _ = std::fs::remove_file(&gmir);
        for abi in [TargetAbi::Riscv32Imac, TargetAbi::Thumbv6m] {
            let (m, _) = parse_rustc_mir_for_target(&gmir_text, abi).expect("parse guard mir");
            assert_eq!(m.func_names, vec!["ok_u32".to_string()], "unexpected funcs on {abi:?}: {:?}", m.func_names);
        }

        // 3. Even if someone bypasses mir_import and feeds shift >= 32 directly to codegen,
        // `has_unsupported_64bit_on_mcu` must reject it with status 10.
        let bad_shift = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::ConstI64, 1, 0, 0, 56),
            MirInst::new(MirOp::Shl, 2, 0, 1, 0),
            MirInst::new(MirOp::Ret, 0, 2, 0, 0),
        ];
        assert!(gpurustc_codegen::riscv32::has_unsupported_64bit_on_mcu(&bad_shift));
        let hdr = MirFuncHeader {
            inst_offset: 0,
            inst_count: bad_shift.len() as u32,
            param_count: 1,
            reg_count: 3,
            flags: 0,
        };
        assert_eq!(
            gpurustc_codegen::riscv32::emit_function_riscv32_with_relocs(&hdr, &bad_shift)
                .unwrap_err()
                .0,
            gpurustc_ir::CODEGEN_STATUS_UNSUPPORTED_64BIT_ON_MCU
        );
        assert_eq!(
            gpurustc_codegen::thumbv7m::emit_function_thumb_with_relocs(&hdr, &bad_shift, true)
                .unwrap_err()
                .0,
            gpurustc_ir::CODEGEN_STATUS_UNSUPPORTED_64BIT_ON_MCU
        );
    }

    #[test]
    fn wave15_mcu_u64_pairs_and_mulhiu_parity() {
        let src = r#"
#![no_std]
pub fn u64_add(a: u64, b: u64) -> u64 { a.wrapping_add(b) }
pub fn u64_sub(a: u64, b: u64) -> u64 { a.wrapping_sub(b) }
pub fn u64_mul(a: u64, b: u64) -> u64 { a.wrapping_mul(b) }
pub fn i64_neg(a: i64) -> i64 { a.wrapping_neg() }
pub fn i64_shr_dyn(a: i64, s: u32) -> i64 { a.wrapping_shr(s) }
pub fn u64_shl_dyn(a: u64, s: u32) -> u64 { a.wrapping_shl(s) }
pub fn u64_shr_dyn(a: u64, s: u32) -> u64 { a.wrapping_shr(s) }
pub fn u64_rotl(a: u64, s: u32) -> u64 { a.rotate_left(s) }
pub fn u64_rotr(a: u64, s: u32) -> u64 { a.rotate_right(s) }
pub fn i64_cmp(a: i64, b: i64) -> i32 {
    if a < b { -1 } else if a > b { 1 } else { 0 }
}
pub fn u64_load_store(p: *mut u64, x: u64) -> u64 {
    unsafe {
        let old = *p;
        *p = old.wrapping_add(x);
        *p
    }
}
"#;
        let tmp = std::env::temp_dir().join(format!("gpurustc_w15_u64_{}", std::process::id()));
        let src_path = tmp.with_extension("rs");
        let mir_path = tmp.with_extension("mir");
        std::fs::write(&src_path, src).expect("write u64 src");
        let status = std::process::Command::new("rustc")
            .args([
                "--edition",
                "2024",
                "--crate-type",
                "lib",
                "--target",
                "thumbv6m-none-eabi",
                "--emit=mir",
                "-C",
                "opt-level=0",
                "-o",
            ])
            .arg(&mir_path)
            .arg(&src_path)
            .status()
            .expect("invoke rustc u64");
        let _ = std::fs::remove_file(&src_path);
        assert!(status.success());
        let mir_text = std::fs::read_to_string(&mir_path).expect("read u64 mir");
        let _ = std::fs::remove_file(&mir_path);

        let pairs = [
            (0xFFFF_FFFFu64, 0xFFFF_FFFFu64),
            (0x8000_0000u64, 0x8000_0000u64),
            (0x0123_4567_89AB_CDEFu64, 0xFEDC_BA98_7654_3210u64),
            (0u64, 1u64),
            (u64::MAX, 1u64),
            (i64::MIN as u64, 0x7FFF_FFFF_FFFF_FFFFu64),
        ];

        for abi in [TargetAbi::Riscv32Imac, TargetAbi::Thumbv7em, TargetAbi::Thumbv6m] {
            let (mut module, report) =
                parse_rustc_mir_for_target(&mir_text, abi).expect("parse u64 mcu mir");
            assert_eq!(report.imported_fns, 11, "missing u64 fns on {abi:?}: {:?}", module.func_names);
            gpurustc_codegen::optimize_mir_module_with_level(&mut module, gpurustc_ir::OptLevel::Os);
            gpurustc_codegen::strip_64bit_norm_for_mcu_abi(&mut module, abi);
            let res = codegen_module_cpu(&module, abi).expect("u64 mcu codegen");
            let mut mmio = gpurustc_codegen::emu_mcu::MmioBank::default();

            for &(a, b) in &pairs {
                let ab = [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32];
                assert_eq!(
                    gpurustc_codegen::emu_mcu::emu_exec_u64_slots(&res, "u64_add", &ab, &mut mmio).unwrap(),
                    a.wrapping_add(b),
                    "u64_add {abi:?} a={a:#x} b={b:#x}"
                );
                assert_eq!(
                    gpurustc_codegen::emu_mcu::emu_exec_u64_slots(&res, "u64_sub", &ab, &mut mmio).unwrap(),
                    a.wrapping_sub(b),
                    "u64_sub {abi:?} a={a:#x} b={b:#x}"
                );
                assert_eq!(
                    gpurustc_codegen::emu_mcu::emu_exec_u64_slots(&res, "u64_mul", &ab, &mut mmio).unwrap(),
                    a.wrapping_mul(b),
                    "u64_mul {abi:?} a={a:#x} b={b:#x}"
                );
                assert_eq!(
                    gpurustc_codegen::emu_mcu::emu_exec_u64_slots(&res, "i64_neg", &[a as u32, (a >> 32) as u32], &mut mmio).unwrap(),
                    (a as i64).wrapping_neg() as u64,
                    "i64_neg {abi:?} a={a:#x}"
                );
                let exp_cmp = if (a as i64) < (b as i64) { -1 } else if (a as i64) > (b as i64) { 1 } else { 0 };
                let got_cmp = gpurustc_codegen::emu_mcu::emu_exec_u64_slots(&res, "i64_cmp", &ab, &mut mmio).unwrap() as u32 as i32;
                assert_eq!(got_cmp, exp_cmp, "i64_cmp {abi:?} a={a:#x} b={b:#x}");
            }

            let val = 0x8123_4567_89AB_CDEFu64;
            for &s in &[0u32, 1, 31, 32, 33, 63] {
                let args = [val as u32, (val >> 32) as u32, s];
                assert_eq!(
                    gpurustc_codegen::emu_mcu::emu_exec_u64_slots(&res, "u64_shl_dyn", &args, &mut mmio).unwrap(),
                    val.wrapping_shl(s),
                    "u64_shl_dyn {abi:?} s={s}"
                );
                assert_eq!(
                    gpurustc_codegen::emu_mcu::emu_exec_u64_slots(&res, "u64_shr_dyn", &args, &mut mmio).unwrap(),
                    val.wrapping_shr(s),
                    "u64_shr_dyn {abi:?} s={s}"
                );
                assert_eq!(
                    gpurustc_codegen::emu_mcu::emu_exec_u64_slots(&res, "i64_shr_dyn", &args, &mut mmio).unwrap(),
                    (val as i64).wrapping_shr(s) as u64,
                    "i64_shr_dyn {abi:?} s={s}"
                );
                assert_eq!(
                    gpurustc_codegen::emu_mcu::emu_exec_u64_slots(&res, "u64_rotl", &args, &mut mmio).unwrap(),
                    val.rotate_left(s),
                    "u64_rotl {abi:?} s={s}"
                );
                assert_eq!(
                    gpurustc_codegen::emu_mcu::emu_exec_u64_slots(&res, "u64_rotr", &args, &mut mmio).unwrap(),
                    val.rotate_right(s),
                    "u64_rotr {abi:?} s={s}"
                );
            }

            // Dual Load32 / Store32 for *mut u64.
            let addr = 0x4000_0000u32;
            mmio.regs.insert(addr, 0x89AB_CDEF);
            mmio.regs.insert(addr + 4, 0x0123_4567);
            let add_v = 0x0000_0001_FFFF_FFFFu64;
            let ls_slots: Vec<u32> = if abi.is_thumb() {
                vec![addr, 0, add_v as u32, (add_v >> 32) as u32]
            } else {
                vec![addr, add_v as u32, (add_v >> 32) as u32]
            };
            let got = gpurustc_codegen::emu_mcu::emu_exec_u64_slots(&res, "u64_load_store", &ls_slots, &mut mmio).unwrap();
            assert_eq!(got, 0x0123_4567_89AB_CDEFu64.wrapping_add(add_v), "u64_load_store {abi:?}");
        }
    }

    #[test]
    fn wave15_thumbv7em_f32_vfp_parity() {
        let src = r#"
#![no_std]
pub fn f32_mix(a: f32, b: f32, n: i32) -> f32 {
    let nf = n as f32;
    (-(a * b - nf) + a) / (b + 1.0f32)
}
pub fn f32_to_i32(x: f32) -> i32 {
    x as i32
}
pub fn f32_cmp_mask(a: f32, b: f32) -> i32 {
    let mut m = 0i32;
    if a < b { m |= 1; }
    if a <= b { m |= 2; }
    if a > b { m |= 4; }
    if a >= b { m |= 8; }
    if a == b { m |= 16; }
    if a != b { m |= 32; }
    m
}
"#;
        let tmp = std::env::temp_dir().join(format!("gpurustc_w15_f32_{}", std::process::id()));
        let src_path = tmp.with_extension("rs");
        let mir_path = tmp.with_extension("mir");
        std::fs::write(&src_path, src).expect("write f32 src");
        let status = std::process::Command::new("rustc")
            .args([
                "--edition",
                "2024",
                "--crate-type",
                "lib",
                "--target",
                "thumbv7em-none-eabihf",
                "--emit=mir",
                "-C",
                "opt-level=0",
                "-o",
            ])
            .arg(&mir_path)
            .arg(&src_path)
            .status()
            .expect("invoke rustc f32");
        let _ = std::fs::remove_file(&src_path);
        assert!(status.success());
        let mir_text = std::fs::read_to_string(&mir_path).expect("read f32 mir");
        let _ = std::fs::remove_file(&mir_path);

        // Must be skipped on Thumbv6m and Riscv32Imac.
        for abi in [TargetAbi::Thumbv6m, TargetAbi::Riscv32Imac] {
            assert!(
                parse_rustc_mir_for_target(&mir_text, abi).is_err(),
                "f32 must be skipped on {abi:?}"
            );
        }

        let (mut module, report) =
            parse_rustc_mir_for_target(&mir_text, TargetAbi::Thumbv7em).expect("parse v7em f32");
        assert_eq!(report.imported_fns, 3);
        gpurustc_codegen::optimize_mir_module_with_level(&mut module, gpurustc_ir::OptLevel::Os);
        gpurustc_codegen::strip_64bit_norm_for_mcu_abi(&mut module, TargetAbi::Thumbv7em);
        let res = codegen_module_cpu(&module, TargetAbi::Thumbv7em).expect("v7em f32 codegen");
        let mut mmio = gpurustc_codegen::emu_mcu::MmioBank::default();

        for &(a, b, n) in &[(1.5f32, 2.25f32, 3i32), (-4.0f32, 0.5f32, -7i32), (10.0f32, 3.0f32, 0i32)] {
            let exp = (-(a * b - n as f32) + a) / (b + 1.0f32);
            let got = gpurustc_codegen::emu_mcu::emu_exec_thumb_f32(
                &res, "f32_mix", &[n as u32], &[a, b], &mut mmio,
            )
            .unwrap();
            assert_eq!(got.to_bits(), exp.to_bits(), "f32_mix a={a} b={b} n={n}: got={got} exp={exp}");
            let gi = gpurustc_codegen::emu_mcu::emu_exec_thumb_f32_to_i32(
                &res, "f32_to_i32", &[], &[a], &mut mmio,
            )
            .unwrap();
            assert_eq!(gi, a as i32, "f32_to_i32 a={a}: got={gi}");
        }
        // Check f32_cmp_mask including NaN and -0.0 == +0.0.
        for &(a, b) in &[
            (1.0f32, 2.0f32),
            (2.0f32, 1.0f32),
            (1.5f32, 1.5f32),
            (-0.0f32, 0.0f32),
            (f32::NAN, 1.0f32),
            (1.0f32, f32::NAN),
            (f32::NAN, f32::NAN),
        ] {
            let mut exp = 0i32;
            if a < b { exp |= 1; }
            if a <= b { exp |= 2; }
            if a > b { exp |= 4; }
            if a >= b { exp |= 8; }
            if a == b { exp |= 16; }
            if a != b { exp |= 32; }
            let got = gpurustc_codegen::emu_mcu::emu_exec_thumb_f32_to_i32(
                &res, "f32_cmp_mask", &[], &[a, b], &mut mmio,
            )
            .unwrap();
            assert_eq!(got, exp, "f32_cmp_mask a={a} b={b}: got={got:#x} exp={exp:#x}");
        }
    }

    #[test]
    fn wave15_u32_explicit_mask_not_elided() {
        let src = r#"
#![no_std]
pub fn mask_u32(x: u32) -> u32 { x & 0xFF }
pub fn crc8(poly: u8, reflect: bool, mut value: u8) -> u8 {
    let mut i = 0;
    if reflect {
        while i < 8 {
            value = (value >> 1) ^ ((value & 1) * poly);
            i += 1;
        }
    } else {
        while i < 8 {
            value = (value << 1) ^ (((value >> 7) & 1) * poly);
            i += 1;
        }
    }
    value
}
"#;
        let tmp = std::env::temp_dir().join(format!("gpurustc_w15_mask_{}", std::process::id()));
        let src_path = tmp.with_extension("rs");
        let mir_path = tmp.with_extension("mir");
        std::fs::write(&src_path, src).expect("write mask src");
        let status = std::process::Command::new("rustc")
            .args([
                "--edition",
                "2024",
                "--crate-type",
                "lib",
                "--target",
                "thumbv6m-none-eabi",
                "--emit=mir",
                "-C",
                "opt-level=0",
                "-o",
            ])
            .arg(&mir_path)
            .arg(&src_path)
            .status()
            .expect("invoke rustc mask");
        let _ = std::fs::remove_file(&src_path);
        assert!(status.success());
        let mir_text = std::fs::read_to_string(&mir_path).expect("read mask mir");
        let _ = std::fs::remove_file(&mir_path);

        for abi in [TargetAbi::Riscv32Imac, TargetAbi::Thumbv7em, TargetAbi::Thumbv6m] {
            let (mut module, _) =
                parse_rustc_mir_for_target(&mir_text, abi).expect("parse mask mir");
            gpurustc_codegen::optimize_mir_module_with_level(&mut module, gpurustc_ir::OptLevel::Os);
            gpurustc_codegen::strip_64bit_norm_for_mcu_abi(&mut module, abi);
            let res = codegen_module_cpu(&module, abi).expect("mask codegen");
            let mut mmio = gpurustc_codegen::emu_mcu::MmioBank::default();
            let got = gpurustc_codegen::emu_mcu::emu_exec_i32(
                &res,
                "mask_u32",
                &[0x1234_5678u32 as i32],
                &mut mmio,
            )
            .unwrap() as u32;
            assert_eq!(got, 0x78, "explicit u32 mask elided on {abi:?}");
            if abi == TargetAbi::Thumbv6m {
                let ci = res.func_names.iter().position(|n| n == "crc8").unwrap();
                let len = res.metas[ci].code_len;
                assert!(len <= 54, "Thumb-1 crc8 regressed to {len} B (> 54 B; W13 was 58 B, mir_lower is 50 B)");
            }
        }
    }

    #[test]
    fn wave16_x86_64_hot_loop_rotr32_and_regalloc() {
        let abi = if cfg!(target_os = "windows") {
            TargetAbi::Win64
        } else {
            TargetAbi::SysV
        };
        let root = repo_root();
        let src = std::fs::read_to_string(root.join("benchmarks").join("sha256_mix.rs"))
            .expect("read benchmarks/sha256_mix.rs");
        let states = gpurustc_lexer::dfa_monoid_scan_states(src.as_bytes());
        let toks = gpurustc_lexer::tokens_from_states(src.as_bytes(), &states);
        let mut m = gpurustc_frontend::Parser::new(src.as_bytes(), &toks)
            .parse_module()
            .expect("parse sha256_mix");
        gpurustc_codegen::optimize_mir_module_for_abi(&mut m, gpurustc_ir::OptLevel::O2, abi);
        let res = gpurustc_codegen::codegen_module_cpu(&m, abi).expect("codegen sha256_mix");
        assert!(
            res.code.len() <= 1500,
            "sha256_mix .text should compact to <= 1500 B (got {} B)",
            res.code.len()
        );
        let got_blk = gpurustc_codegen::jit_exec_i64(&res, "sha256_compress_block", &[1, 2, 3, 4]).unwrap();
        assert_eq!(got_blk, -8512015362002230641);
        let got_bh = gpurustc_codegen::jit_exec_i64(&res, "bench_hash", &[16, 12345]).unwrap();
        assert_eq!(got_bh, -8230444863341631679);

        let dct_src = std::fs::read_to_string(root.join("benchmarks").join("dct_sad_4x4.rs"))
            .expect("read benchmarks/dct_sad_4x4.rs");
        let states2 = gpurustc_lexer::dfa_monoid_scan_states(dct_src.as_bytes());
        let toks2 = gpurustc_lexer::tokens_from_states(dct_src.as_bytes(), &states2);
        let mut m2 = gpurustc_frontend::Parser::new(dct_src.as_bytes(), &toks2)
            .parse_module()
            .expect("parse dct_sad_4x4");
        gpurustc_codegen::optimize_mir_module_for_abi(&mut m2, gpurustc_ir::OptLevel::O2, abi);
        let res2 = gpurustc_codegen::codegen_module_cpu(&m2, abi).expect("codegen dct_sad_4x4");
        assert!(
            res2.code.len() <= 2400,
            "dct_sad_4x4 .text should compact to <= 2400 B (got {} B)",
            res2.code.len()
        );
        assert_eq!(gpurustc_codegen::jit_exec_i64(&res2, "sad_4x4", &[10, 3, 5, 7]).unwrap(), 1480);
        assert_eq!(
            gpurustc_codegen::jit_exec_i64(&res2, "dct_energy_4x4", &[10, 3, 5, 7]).unwrap(),
            277
        );
    }

    #[test]
    fn wave16_thumb_large_leaf_r23_pool() {
        let src = r#"
            pub fn wide_leaf(a: i64, b: i64, c: i64, d: i64) -> i64 {
                let mut x0: i64 = a + 1;
                let mut x1: i64 = b + 2;
                let mut x2: i64 = c + 3;
                let mut x3: i64 = d + 4;
                let mut x4: i64 = a ^ b;
                let mut x5: i64 = c ^ d;
                let mut i: i64 = 0;
                while i < 8 {
                    let t0: i64 = (x0 + x1) ^ x4;
                    let t1: i64 = (x2 + x3) ^ x5;
                    x0 = x1 + t1;
                    x1 = x2 ^ t0;
                    x2 = x3 + t0;
                    x3 = x4 ^ t1;
                    x4 = x5 + c;
                    x5 = t0 + d;
                    i += 1;
                }
                return x0 + x1 + x2 + x3 + x4 + x5;
            }
        "#;
        let expected = |a: u32, b: u32, c: u32, d: u32| -> u32 {
            let mut x0 = a.wrapping_add(1);
            let mut x1 = b.wrapping_add(2);
            let mut x2 = c.wrapping_add(3);
            let mut x3 = d.wrapping_add(4);
            let mut x4 = a ^ b;
            let mut x5 = c ^ d;
            for _ in 0..8 {
                let t0 = x0.wrapping_add(x1) ^ x4;
                let t1 = x2.wrapping_add(x3) ^ x5;
                x0 = x1.wrapping_add(t1);
                x1 = x2 ^ t0;
                x2 = x3.wrapping_add(t0);
                x3 = x4 ^ t1;
                x4 = x5.wrapping_add(c);
                x5 = t0.wrapping_add(d);
            }
            x0.wrapping_add(x1)
                .wrapping_add(x2)
                .wrapping_add(x3)
                .wrapping_add(x4)
                .wrapping_add(x5)
        };
        let states = gpurustc_lexer::dfa_monoid_scan_states(src.as_bytes());
        let toks = gpurustc_lexer::tokens_from_states(src.as_bytes(), &states);
        let base_m = gpurustc_frontend::Parser::new(src.as_bytes(), &toks)
            .parse_module()
            .expect("parse wide_leaf");
        for abi in [TargetAbi::Thumbv6m, TargetAbi::Thumbv7em] {
            let mut m = base_m.clone();
            gpurustc_codegen::optimize_mir_module_for_abi(&mut m, gpurustc_ir::OptLevel::Os, abi);
            let res = gpurustc_codegen::codegen_module_cpu(&m, abi).expect("codegen wide_leaf");
            let mut mmio = gpurustc_codegen::emu_mcu::MmioBank::default();
            for &(a, b, c, d) in &[(1u32, 2, 3, 4), (0x1234_5678, 0x9ABC_DEF0, 77, 99)] {
                let got = gpurustc_codegen::emu_mcu::emu_exec_i32(
                    &res,
                    "wide_leaf",
                    &[a as i32, b as i32, c as i32, d as i32],
                    &mut mmio,
                )
                .unwrap() as u32;
                assert_eq!(got, expected(a, b, c, d), "{abi:?} wide_leaf({a},{b},{c},{d})");
            }
        }
    }

    #[test]
    fn wave18_branchless_abs_and_compact_x86_64() {
        let abi = if cfg!(target_os = "windows") {
            TargetAbi::Win64
        } else {
            TargetAbi::SysV
        };
        let root = repo_root();
        let src = std::fs::read_to_string(root.join("benchmarks").join("sha256_mix.rs"))
            .expect("read benchmarks/sha256_mix.rs");
        let states = gpurustc_lexer::dfa_monoid_scan_states(src.as_bytes());
        let toks = gpurustc_lexer::tokens_from_states(src.as_bytes(), &states);
        let mut m = gpurustc_frontend::Parser::new(src.as_bytes(), &toks)
            .parse_module()
            .expect("parse sha256_mix");
        gpurustc_codegen::optimize_mir_module_for_abi(&mut m, gpurustc_ir::OptLevel::O2, abi);
        let res = gpurustc_codegen::codegen_module_cpu(&m, abi).expect("codegen sha256_mix");
        assert!(
            res.code.len() <= 1301,
            "wave18 sha256_mix .text should be <= 1301 B (got {} B)",
            res.code.len()
        );
        assert_eq!(
            gpurustc_codegen::jit_exec_i64(&res, "sha256_compress_block", &[1, 2, 3, 4]).unwrap(),
            -8512015362002230641
        );
        assert_eq!(
            gpurustc_codegen::jit_exec_i64(&res, "bench_hash", &[16, 12345]).unwrap(),
            -8230444863341631679
        );

        let dct_src = std::fs::read_to_string(root.join("benchmarks").join("dct_sad_4x4.rs"))
            .expect("read benchmarks/dct_sad_4x4.rs");
        let states2 = gpurustc_lexer::dfa_monoid_scan_states(dct_src.as_bytes());
        let toks2 = gpurustc_lexer::tokens_from_states(dct_src.as_bytes(), &states2);
        let mut m2 = gpurustc_frontend::Parser::new(dct_src.as_bytes(), &toks2)
            .parse_module()
            .expect("parse dct_sad_4x4");
        gpurustc_codegen::optimize_mir_module_for_abi(&mut m2, gpurustc_ir::OptLevel::O2, abi);
        let res2 = gpurustc_codegen::codegen_module_cpu(&m2, abi).expect("codegen dct_sad_4x4");
        assert!(
            res2.code.len() <= 2061,
            "wave18 dct_sad_4x4 .text should be <= 2061 B (got {} B)",
            res2.code.len()
        );
        assert_eq!(
            gpurustc_codegen::jit_exec_i64(&res2, "sad_4x4", &[10, 3, 5, 7]).unwrap(),
            1480
        );
        assert_eq!(
            gpurustc_codegen::jit_exec_i64(&res2, "dct_energy_4x4", &[10, 3, 5, 7]).unwrap(),
            277
        );
    }

    #[test]
    fn wave18_mcu_inplace_coalesce_crc64_thumb1() {
        let src = r#"#![no_std]
pub fn crc64(poly: u64, reflect: bool, mut value: u64) -> u64 {
    if reflect {
        let mut i = 0;
        while i < 8 {
            value = (value >> 1) ^ ((value & 1) * poly);
            i += 1;
        }
    } else {
        value <<= 56;
        let mut i = 0;
        while i < 8 {
            value = (value << 1) ^ (((value >> 63) & 1) * poly);
            i += 1;
        }
    }
    value
}
"#;
        let tmp = std::env::temp_dir().join(format!("gpurustc_w18_crc64_{}", std::process::id()));
        let src_path = tmp.with_extension("rs");
        let mir_path = tmp.with_extension("mir");
        std::fs::write(&src_path, src).expect("write crc64 src");
        let status = std::process::Command::new("rustc")
            .args([
                "--edition",
                "2024",
                "--crate-type",
                "lib",
                "--target",
                "thumbv6m-none-eabi",
                "--emit=mir",
                "-C",
                "opt-level=0",
                "-o",
            ])
            .arg(&mir_path)
            .arg(&src_path)
            .status()
            .expect("invoke rustc on crc64");
        let _ = std::fs::remove_file(&src_path);
        assert!(status.success(), "rustc failed on crc64");
        let mir_text = std::fs::read_to_string(&mir_path).expect("read crc64 mir");
        let _ = std::fs::remove_file(&mir_path);

        let ref_crc64 = |poly: u64, reflect: bool, mut v: u64| -> u64 {
            if reflect {
                for _ in 0..8 {
                    v = (v >> 1) ^ ((v & 1).wrapping_mul(poly));
                }
            } else {
                v <<= 56;
                for _ in 0..8 {
                    v = (v << 1) ^ (((v >> 63) & 1).wrapping_mul(poly));
                }
            }
            v
        };

        let (mut m, _) =
            parse_rustc_mir_for_target(&mir_text, TargetAbi::Thumbv6m).expect("parse crc64");
        gpurustc_codegen::optimize_mir_module_for_abi(
            &mut m,
            gpurustc_ir::OptLevel::Os,
            TargetAbi::Thumbv6m,
        );
        let res = codegen_module_cpu(&m, TargetAbi::Thumbv6m).expect("codegen crc64 thumbv6m");
        let len = res.metas[0].code_len;
        assert!(
            len <= 96,
            "Thumb-1 crc64 should shrink to <= 96 B with zero spills (got {len} B)"
        );
        let mut mmio = gpurustc_codegen::emu_mcu::MmioBank::default();
        for &reflect in &[false, true] {
            for &(poly, val) in &[
                (0x42F0_E1EB_A9EA_3693u64, 0x3132_3334_3536_3738u64),
                (0xC96C_5795_D787_0F42u64, 0x0123_4567_89AB_CDEFu64),
            ] {
                let got = gpurustc_codegen::emu_mcu::emu_exec_u64_slots(
                    &res,
                    "crc64",
                    &[poly as u32, (poly >> 32) as u32, reflect as u32, 0, val as u32, (val >> 32) as u32],
                    &mut mmio,
                )
                .unwrap();
                assert_eq!(got, ref_crc64(poly, reflect, val), "thumbv6m crc64 reflect={reflect}");
            }
        }
    }

    #[test]
    fn wave19_xtensa_crc64_and_mir_parity() {
        let src = r#"#![no_std]
pub fn crc64(poly: u64, reflect: bool, mut value: u64) -> u64 {
    if reflect {
        let mut i = 0;
        while i < 8 {
            value = (value >> 1) ^ ((value & 1) * poly);
            i += 1;
        }
    } else {
        value <<= 56;
        let mut i = 0;
        while i < 8 {
            value = (value << 1) ^ (((value >> 63) & 1) * poly);
            i += 1;
        }
    }
    value
}
"#;
        let tmp = std::env::temp_dir().join(format!("gpurustc_w19_xt_{}", std::process::id()));
        let src_path = tmp.with_extension("rs");
        let mir_path = tmp.with_extension("mir");
        std::fs::write(&src_path, src).expect("write xtensa crc64 src");
        let status = std::process::Command::new("rustc")
            .args([
                "--edition",
                "2024",
                "--crate-type",
                "lib",
                "--target",
                "riscv32imac-unknown-none-elf",
                "--emit=mir",
                "-C",
                "opt-level=0",
                "-o",
            ])
            .arg(&mir_path)
            .arg(&src_path)
            .status()
            .expect("invoke rustc on xtensa crc64");
        let _ = std::fs::remove_file(&src_path);
        assert!(status.success(), "rustc failed on xtensa crc64");
        let mir_text = std::fs::read_to_string(&mir_path).expect("read xtensa crc64 mir");
        let _ = std::fs::remove_file(&mir_path);

        let ref_crc64 = |poly: u64, reflect: bool, mut v: u64| -> u64 {
            if reflect {
                for _ in 0..8 {
                    v = (v >> 1) ^ ((v & 1).wrapping_mul(poly));
                }
            } else {
                v <<= 56;
                for _ in 0..8 {
                    v = (v << 1) ^ (((v >> 63) & 1).wrapping_mul(poly));
                }
            }
            v
        };

        let (mut m, _) = parse_rustc_mir_for_target(&mir_text, TargetAbi::XtensaEsp32s3)
            .expect("parse crc64 for xtensa");
        gpurustc_codegen::optimize_mir_module_for_abi(
            &mut m,
            gpurustc_ir::OptLevel::Os,
            TargetAbi::XtensaEsp32s3,
        );
        let res = codegen_module_cpu(&m, TargetAbi::XtensaEsp32s3).expect("codegen crc64 xtensa");
        let mut mmio = gpurustc_codegen::emu_mcu::MmioBank::default();
        for &reflect in &[false, true] {
            for &(poly, val) in &[
                (0x42F0_E1EB_A9EA_3693u64, 0x3132_3334_3536_3738u64),
                (0xC96C_5795_D787_0F42u64, 0x0123_4567_89AB_CDEFu64),
            ] {
                let got = gpurustc_codegen::emu_mcu::emu_exec_u64_slots(
                    &res,
                    "crc64",
                    // Xtensa ABI aligns 64-bit args to even register pairs: (a2,a3)=poly, a4=reflect, pad a5, (a6,a7)=value
                    &[poly as u32, (poly >> 32) as u32, reflect as u32, 0, val as u32, (val >> 32) as u32],
                    &mut mmio,
                )
                .unwrap();
                assert_eq!(got, ref_crc64(poly, reflect, val), "xtensa crc64 reflect={reflect}");
            }
        }
    }

    #[test]
    fn wave25_real_rustc_arrays_memcpy_memset_parity() {
        let src = r#"
#![no_std]
pub fn arr_lit_weighted(a: u32, b: u32, c: u32, d: u32) -> u32 {
    let arr: [u32; 4] = [a, b, c, d];
    arr[0].wrapping_mul(1)
        .wrapping_add(arr[1].wrapping_mul(2))
        .wrapping_add(arr[2].wrapping_mul(3))
        .wrapping_add(arr[3].wrapping_mul(4))
}

pub fn arr_repeat_dyn_idx(v: u32, idx: usize) -> u32 {
    let mut arr = [v; 4];
    arr[2] = arr[2].wrapping_add(10);
    if idx < 4 { arr[idx] } else { 99 }
}

pub unsafe fn copy_and_fill_sum(src: *const u32, dst: *mut u32, fill: *mut u8, n: usize) -> u64 {
    unsafe {
        core::ptr::copy_nonoverlapping(src, dst, n);
        core::ptr::write_bytes(fill, 0x11, n);
        let mut acc = 0u64;
        let mut i = 0usize;
        while i < n {
            acc = acc.wrapping_add((*dst.add(i)) as u64);
            acc = acc.wrapping_add((*fill.add(i)) as u64);
            i += 1;
        }
        acc
    }
}
"#;
        let tmp = std::env::temp_dir().join(format!("gpurustc_w25_arr_{}", std::process::id()));
        let src_path = tmp.with_extension("rs");
        let mir_path = tmp.with_extension("mir");
        std::fs::write(&src_path, src).expect("write w25 src");
        let status = std::process::Command::new("rustc")
            .args([
                "--edition",
                "2024",
                "--crate-type",
                "lib",
                "--emit=mir",
                "-C",
                "opt-level=0",
                "-o",
            ])
            .arg(&mir_path)
            .arg(&src_path)
            .status()
            .expect("invoke rustc on w25");
        let _ = std::fs::remove_file(&src_path);
        assert!(status.success(), "rustc failed on w25");
        let mir_text = std::fs::read_to_string(&mir_path).expect("read w25 mir");
        let _ = std::fs::remove_file(&mir_path);

        // 1. Verify on AArch64 (built-in 64-bit emulator) for array literal & repeat + dynamic indexing
        let (mut m_arm, report_arm) =
            parse_rustc_mir_for_target(&mir_text, TargetAbi::Aarch64).expect("parse w25 aarch64");
        assert_eq!(report_arm.imported_fns, 3, "all 3 functions should import: {report_arm:?}");
        gpurustc_codegen::optimize_mir_module_for_abi(
            &mut m_arm,
            gpurustc_ir::OptLevel::O2,
            TargetAbi::Aarch64,
        );
        let res_arm = codegen_module_cpu(&m_arm, TargetAbi::Aarch64).expect("codegen w25 aarch64");
        assert_eq!(
            gpurustc_codegen::aarch64::emu_exec_aarch64_i64(
                &res_arm,
                "arr_lit_weighted",
                &[10, 20, 30, 40]
            )
            .unwrap(),
            10 + 40 + 90 + 160
        );
        for (idx, expect) in [(0, 7), (1, 7), (2, 17), (3, 7), (4, 99)] {
            assert_eq!(
                gpurustc_codegen::aarch64::emu_exec_aarch64_i64(
                    &res_arm,
                    "arr_repeat_dyn_idx",
                    &[7, idx]
                )
                .unwrap(),
                expect,
                "aarch64 arr_repeat_dyn_idx(7, {idx})"
            );
        }

        // 2. Verify on native host x86-64 JIT (including real memory copy_nonoverlapping & write_bytes!)
        #[cfg(target_arch = "x86_64")]
        {
            let host_abi = TargetAbi::host_default();
            let (mut m_x86, report_x86) =
                parse_rustc_mir_for_target(&mir_text, host_abi).expect("parse w25 x86");
            assert_eq!(report_x86.imported_fns, 3);
            gpurustc_codegen::optimize_mir_module_for_abi(
                &mut m_x86,
                gpurustc_ir::OptLevel::O2,
                host_abi,
            );
            let res_x86 = codegen_module_cpu(&m_x86, host_abi).expect("codegen w25 x86");
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res_x86, "arr_lit_weighted", &[10, 20, 30, 40])
                    .unwrap(),
                300
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res_x86, "arr_repeat_dyn_idx", &[7, 2]).unwrap(),
                17
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(&res_x86, "arr_repeat_dyn_idx", &[7, 5]).unwrap(),
                99
            );

            let src_buf: [u32; 4] = [100, 200, 300, 400];
            let mut dst_buf: [u32; 4] = [0; 4];
            let mut fill_buf: [u8; 4] = [0; 4];
            let sum = gpurustc_codegen::jit_exec_i64(
                &res_x86,
                "copy_and_fill_sum",
                &[
                    src_buf.as_ptr() as i64,
                    dst_buf.as_mut_ptr() as i64,
                    fill_buf.as_mut_ptr() as i64,
                    4,
                ],
            )
            .unwrap();
            assert_eq!(dst_buf, src_buf);
            assert_eq!(fill_buf, [0x11; 4]);
            assert_eq!(sum, (100 + 200 + 300 + 400) + 4 * 0x11);
        }
    }

    #[test]
    fn wave26_real_rustc_option_result_and_slice_eq_parity() {
        let src = r#"
#![no_std]
pub fn opt_ok_or_chain(a: Option<u32>, fallback: u32) -> u32 {
    let r: Result<u32, u32> = a.ok_or(fallback);
    let o: Option<u32> = r.ok();
    o.or(Some(fallback)).unwrap_or(0)
}

pub fn res_err_extract(r: Result<u32, u32>) -> u32 {
    r.err().unwrap_or(999)
}

pub fn opt_and_select(a: Option<u32>, b: Option<u32>) -> u32 {
    a.and(b).unwrap_or(77)
}

pub fn slice_u8_eq(a: &[u8], b: &[u8]) -> bool {
    a == b
}

pub fn slice_u32_ne(a: &[u32], b: &[u32]) -> bool {
    a != b
}
"#;
        let tmp = std::env::temp_dir().join(format!("gpurustc_w26_opt_{}", std::process::id()));
        let src_path = tmp.with_extension("rs");
        let mir_path = tmp.with_extension("mir");
        std::fs::write(&src_path, src).expect("write w26 src");
        let status = std::process::Command::new("rustc")
            .args([
                "--edition",
                "2024",
                "--crate-type",
                "lib",
                "--emit=mir",
                "-C",
                "opt-level=0",
                "-o",
            ])
            .arg(&mir_path)
            .arg(&src_path)
            .status()
            .expect("invoke rustc on w26");
        let _ = std::fs::remove_file(&src_path);
        assert!(status.success(), "rustc failed on w26");
        let mir_text = std::fs::read_to_string(&mir_path).expect("read w26 mir");
        let _ = std::fs::remove_file(&mir_path);

        // 1. AArch64 built-in 64-bit emulator verification
        let (mut m_arm, rep_arm) =
            parse_rustc_mir_for_target(&mir_text, TargetAbi::Aarch64).expect("parse w26 aarch64");
        assert_eq!(rep_arm.imported_fns, 5, "all 5 functions should import: {rep_arm:?}");
        gpurustc_codegen::optimize_mir_module_for_abi(
            &mut m_arm,
            gpurustc_ir::OptLevel::O2,
            TargetAbi::Aarch64,
        );
        let res_arm = codegen_module_cpu(&m_arm, TargetAbi::Aarch64).expect("codegen w26 aarch64");
        assert_eq!(
            gpurustc_codegen::aarch64::emu_exec_aarch64_i64(&res_arm, "opt_ok_or_chain", &[1, 42, 10])
                .unwrap(),
            42
        );
        assert_eq!(
            gpurustc_codegen::aarch64::emu_exec_aarch64_i64(&res_arm, "opt_ok_or_chain", &[0, 0, 10])
                .unwrap(),
            10
        );
        assert_eq!(
            gpurustc_codegen::aarch64::emu_exec_aarch64_i64(&res_arm, "res_err_extract", &[0, 5])
                .unwrap(),
            999
        );
        assert_eq!(
            gpurustc_codegen::aarch64::emu_exec_aarch64_i64(&res_arm, "res_err_extract", &[1, 88])
                .unwrap(),
            88
        );
        assert_eq!(
            gpurustc_codegen::aarch64::emu_exec_aarch64_i64(&res_arm, "opt_and_select", &[1, 5, 1, 9])
                .unwrap(),
            9
        );
        assert_eq!(
            gpurustc_codegen::aarch64::emu_exec_aarch64_i64(&res_arm, "opt_and_select", &[0, 5, 1, 9])
                .unwrap(),
            77
        );

        // 2. Native host x86-64 JIT verification (including live slice == / != memory loops!)
        #[cfg(target_arch = "x86_64")]
        {
            let host_abi = TargetAbi::host_default();
            let (mut m_x86, rep_x86) =
                parse_rustc_mir_for_target(&mir_text, host_abi).expect("parse w26 x86");
            assert_eq!(rep_x86.imported_fns, 5);
            gpurustc_codegen::optimize_mir_module_for_abi(
                &mut m_x86,
                gpurustc_ir::OptLevel::O2,
                host_abi,
            );
            let res_x86 = codegen_module_cpu(&m_x86, host_abi).expect("codegen w26 x86");

            let b1 = b"gpurustc";
            let b2 = b"gpurustc";
            let b3 = b"gpurust!";
            let b4 = b"gpu";
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(
                    &res_x86,
                    "slice_u8_eq",
                    &[b1.as_ptr() as i64, b1.len() as i64, b2.as_ptr() as i64, b2.len() as i64]
                )
                .unwrap(),
                1
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(
                    &res_x86,
                    "slice_u8_eq",
                    &[b1.as_ptr() as i64, b1.len() as i64, b3.as_ptr() as i64, b3.len() as i64]
                )
                .unwrap(),
                0
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(
                    &res_x86,
                    "slice_u8_eq",
                    &[b1.as_ptr() as i64, b1.len() as i64, b4.as_ptr() as i64, b4.len() as i64]
                )
                .unwrap(),
                0
            );

            let w1: [u32; 3] = [10, 20, 30];
            let w2: [u32; 3] = [10, 20, 30];
            let w3: [u32; 3] = [10, 99, 30];
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(
                    &res_x86,
                    "slice_u32_ne",
                    &[w1.as_ptr() as i64, 3, w2.as_ptr() as i64, 3]
                )
                .unwrap(),
                0
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(
                    &res_x86,
                    "slice_u32_ne",
                    &[w1.as_ptr() as i64, 3, w3.as_ptr() as i64, 3]
                )
                .unwrap(),
                1
            );
        }
    }

    #[test]
    fn wave27_real_rustc_abs_diff_starts_ends_with_and_aarch64_madd_parity() {
        let src = r#"
#![no_std]
pub fn mac_poly(a: i64, b: i64, c: i64, d: i64) -> i64 {
    let t = a.wrapping_mul(b).wrapping_add(c);
    d.wrapping_sub(t.wrapping_mul(3))
}

pub fn zero_branch_pick(x: i64, y: i64) -> i64 {
    if x == 0 { y.wrapping_add(100) } else { x.wrapping_mul(2) }
}

pub fn u32_diff(a: u32, b: u32) -> u32 {
    a.abs_diff(b)
}

pub fn i32_diff(a: i32, b: i32) -> u32 {
    a.abs_diff(b)
}

pub fn hay_starts(hay: &[u8], pat: &[u8]) -> bool {
    hay.starts_with(pat)
}

pub fn hay_ends(hay: &[u8], pat: &[u8]) -> bool {
    hay.ends_with(pat)
}
"#;
        let tmp = std::env::temp_dir().join(format!("gpurustc_w27_mir_{}", std::process::id()));
        let src_path = tmp.with_extension("rs");
        let mir_path = tmp.with_extension("mir");
        std::fs::write(&src_path, src).expect("write w27 src");
        let status = std::process::Command::new("rustc")
            .args([
                "--edition",
                "2024",
                "--crate-type",
                "lib",
                "--emit=mir",
                "-C",
                "opt-level=0",
                "-o",
            ])
            .arg(&mir_path)
            .arg(&src_path)
            .status()
            .expect("invoke rustc on w27");
        let _ = std::fs::remove_file(&src_path);
        assert!(status.success(), "rustc failed on w27");
        let mir_text = std::fs::read_to_string(&mir_path).expect("read w27 mir");
        let _ = std::fs::remove_file(&mir_path);

        // 1. Verify on AArch64 emulator (incl. madd/msub/cbnz fusion!)
        let (mut m_arm, rep_arm) =
            parse_rustc_mir_for_target(&mir_text, TargetAbi::Aarch64).expect("parse w27 aarch64");
        assert_eq!(rep_arm.imported_fns, 6, "all 6 functions should import: {rep_arm:?}");
        gpurustc_codegen::optimize_mir_module_for_abi(
            &mut m_arm,
            gpurustc_ir::OptLevel::O2,
            TargetAbi::Aarch64,
        );
        let res_arm = codegen_module_cpu(&m_arm, TargetAbi::Aarch64).expect("codegen w27 aarch64");

        // Confirm madd/msub & cbnz were actually emitted in AArch64 machine code!
        let mac_idx = res_arm.func_names.iter().position(|n| n == "mac_poly").unwrap();
        let mac_m = res_arm.metas[mac_idx];
        let mac_words: Vec<u32> = res_arm.code
            [mac_m.code_offset as usize..(mac_m.code_offset + mac_m.code_len) as usize]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert!(
            mac_words.iter().any(|&w| (w & 0xFFE0_8000) == 0x9B00_0000 && ((w >> 10) & 31) != 31),
            "expected fused AArch64 madd in mac_poly: {mac_words:#x?}"
        );
        assert!(
            mac_words.iter().any(|&w| (w & 0xFFE0_8000) == 0x9B00_8000),
            "expected fused AArch64 msub in mac_poly: {mac_words:#x?}"
        );

        let zb_idx = res_arm.func_names.iter().position(|n| n == "zero_branch_pick").unwrap();
        let zb_m = res_arm.metas[zb_idx];
        let zb_words: Vec<u32> = res_arm.code
            [zb_m.code_offset as usize..(zb_m.code_offset + zb_m.code_len) as usize]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert!(
            zb_words.iter().any(|&w| (w & 0xFF00_0000) == 0xB500_0000 || (w & 0xFF00_0000) == 0xB400_0000),
            "expected fused AArch64 cbz/cbnz in zero_branch_pick: {zb_words:#x?}"
        );

        assert_eq!(
            gpurustc_codegen::aarch64::emu_exec_aarch64_i64(&res_arm, "mac_poly", &[5, 7, 11, 200]).unwrap(),
            200 - (5 * 7 + 11) * 3
        );
        assert_eq!(
            gpurustc_codegen::aarch64::emu_exec_aarch64_i64(&res_arm, "zero_branch_pick", &[0, 42]).unwrap(),
            142
        );
        assert_eq!(
            gpurustc_codegen::aarch64::emu_exec_aarch64_i64(&res_arm, "zero_branch_pick", &[9, 42]).unwrap(),
            18
        );
        assert_eq!(
            gpurustc_codegen::aarch64::emu_exec_aarch64_i64(&res_arm, "u32_diff", &[10, 40]).unwrap(),
            30
        );
        assert_eq!(
            gpurustc_codegen::aarch64::emu_exec_aarch64_i64(&res_arm, "u32_diff", &[100, 25]).unwrap(),
            75
        );
        assert_eq!(
            gpurustc_codegen::aarch64::emu_exec_aarch64_i64(&res_arm, "i32_diff", &[-10, 25]).unwrap(),
            35
        );
        assert_eq!(
            gpurustc_codegen::aarch64::emu_exec_aarch64_i64(&res_arm, "i32_diff", &[i32::MIN as i64, i32::MAX as i64]).unwrap(),
            u32::MAX as i64
        );

        // 2. Verify starts_with / ends_with on live x86-64 JIT
        #[cfg(target_arch = "x86_64")]
        {
            let host_abi = TargetAbi::host_default();
            let (mut m_x86, rep_x86) =
                parse_rustc_mir_for_target(&mir_text, host_abi).expect("parse w27 x86");
            assert_eq!(rep_x86.imported_fns, 6);
            gpurustc_codegen::optimize_mir_module_for_abi(
                &mut m_x86,
                gpurustc_ir::OptLevel::O2,
                host_abi,
            );
            let res_x86 = codegen_module_cpu(&m_x86, host_abi).expect("codegen w27 x86");
            let hay = b"gpurustc-v1.6";
            let p_ok = b"gpu";
            let p_no = b"cpu";
            let s_ok = b"v1.6";
            let s_no = b"v1.5";
            let too_long = b"gpurustc-v1.6-extra";
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(
                    &res_x86,
                    "hay_starts",
                    &[hay.as_ptr() as i64, hay.len() as i64, p_ok.as_ptr() as i64, p_ok.len() as i64]
                ).unwrap(),
                1
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(
                    &res_x86,
                    "hay_starts",
                    &[hay.as_ptr() as i64, hay.len() as i64, p_no.as_ptr() as i64, p_no.len() as i64]
                ).unwrap(),
                0
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(
                    &res_x86,
                    "hay_starts",
                    &[hay.as_ptr() as i64, hay.len() as i64, too_long.as_ptr() as i64, too_long.len() as i64]
                ).unwrap(),
                0
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(
                    &res_x86,
                    "hay_ends",
                    &[hay.as_ptr() as i64, hay.len() as i64, s_ok.as_ptr() as i64, s_ok.len() as i64]
                ).unwrap(),
                1
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(
                    &res_x86,
                    "hay_ends",
                    &[hay.as_ptr() as i64, hay.len() as i64, s_no.as_ptr() as i64, s_no.len() as i64]
                ).unwrap(),
                0
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(
                    &res_x86,
                    "hay_ends",
                    &[hay.as_ptr() as i64, hay.len() as i64, too_long.as_ptr() as i64, too_long.len() as i64]
                ).unwrap(),
                0
            );
        }
    }

    #[test]
    fn wave28_real_rustc_midpoint_slice_get_and_aarch64_shift_imm_parity() {
        let src = r#"
#![no_std]
pub fn shift_imm_mix(x: u64, y: i64) -> i64 {
    let a = (x << 5).wrapping_add(1);
    let b = a >> 3;
    let c = y >> 4;
    (b as i64).wrapping_add(c)
}

pub fn mid_u32(a: u32, b: u32) -> u32 {
    a.midpoint(b)
}

pub fn mid_i32(a: i32, b: i32) -> i32 {
    a.midpoint(b)
}

pub fn slice_get_or(s: &[u32], idx: usize) -> u32 {
    match s.get(idx) {
        Some(&v) => v,
        None => 999,
    }
}

pub fn slice_first_plus_last(s: &[u32]) -> u32 {
    let a = match s.first() { Some(&v) => v, None => 0 };
    let b = match s.last() { Some(&v) => v, None => 0 };
    a.wrapping_add(b)
}
"#;
        let tmp = std::env::temp_dir().join(format!("gpurustc_w28_mir_{}", std::process::id()));
        let src_path = tmp.with_extension("rs");
        let mir_path = tmp.with_extension("mir");
        std::fs::write(&src_path, src).expect("write w28 src");
        let status = std::process::Command::new("rustc")
            .args([
                "--edition",
                "2024",
                "--crate-type",
                "lib",
                "--emit=mir",
                "-C",
                "opt-level=0",
                "-o",
            ])
            .arg(&mir_path)
            .arg(&src_path)
            .status()
            .expect("invoke rustc on w28");
        let _ = std::fs::remove_file(&src_path);
        assert!(status.success(), "rustc failed on w28");
        let mir_text = std::fs::read_to_string(&mir_path).expect("read w28 mir");
        let _ = std::fs::remove_file(&mir_path);

        // 1. Verify on AArch64 emulator (incl. ubfm/sbfm immediate shifts!)
        let (mut m_arm, rep_arm) =
            parse_rustc_mir_for_target(&mir_text, TargetAbi::Aarch64).expect("parse w28 aarch64");
        assert_eq!(rep_arm.imported_fns, 5, "all 5 functions should import: {rep_arm:?}");
        gpurustc_codegen::optimize_mir_module_for_abi(
            &mut m_arm,
            gpurustc_ir::OptLevel::O2,
            TargetAbi::Aarch64,
        );
        let res_arm = codegen_module_cpu(&m_arm, TargetAbi::Aarch64).expect("codegen w28 aarch64");

        // Confirm ubfm (lsl/lsr #imm) and sbfm (asr #imm) were emitted in shift_imm_mix!
        let sh_idx = res_arm.func_names.iter().position(|n| n == "shift_imm_mix").unwrap();
        let sh_m = res_arm.metas[sh_idx];
        let sh_words: Vec<u32> = res_arm.code
            [sh_m.code_offset as usize..(sh_m.code_offset + sh_m.code_len) as usize]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert!(
            sh_words.iter().any(|&w| (w & 0xFFC0_0000) == 0xD340_0000),
            "expected AArch64 ubfm (lsl/lsr #imm) in shift_imm_mix: {sh_words:#x?}"
        );
        assert!(
            sh_words.iter().any(|&w| (w & 0xFFC0_0000) == 0x9340_0000),
            "expected AArch64 sbfm (asr #imm) in shift_imm_mix: {sh_words:#x?}"
        );

        let x_val = 0x1234_5678_9ABC_DEF0u64;
        let y_val = -1024i64;
        let exp_sh = ((((x_val << 5).wrapping_add(1)) >> 3) as i64).wrapping_add(y_val >> 4);
        assert_eq!(
            gpurustc_codegen::aarch64::emu_exec_aarch64_i64(
                &res_arm,
                "shift_imm_mix",
                &[x_val as i64, y_val]
            )
            .unwrap(),
            exp_sh
        );

        for &(a, b) in &[(0u32, 0), (1, 4), (u32::MAX, u32::MAX), (u32::MAX - 2, u32::MAX)] {
            assert_eq!(
                gpurustc_codegen::aarch64::emu_exec_aarch64_i64(
                    &res_arm,
                    "mid_u32",
                    &[a as i64, b as i64]
                )
                .unwrap() as u32,
                a.midpoint(b),
                "mid_u32({a}, {b})"
            );
        }
        for &(a, b) in &[
            (0i32, 0),
            (-1, 0),
            (-3, -2),
            (-10, 4),
            (i32::MIN, i32::MAX),
            (i32::MIN, i32::MIN + 2),
            (i32::MAX, i32::MAX),
        ] {
            assert_eq!(
                gpurustc_codegen::aarch64::emu_exec_aarch64_i64(
                    &res_arm,
                    "mid_i32",
                    &[a as i64, b as i64]
                )
                .unwrap() as i32,
                a.midpoint(b),
                "mid_i32({a}, {b})"
            );
        }

        // 2. Verify slice::get / first / last on native x86-64 JIT
        #[cfg(target_arch = "x86_64")]
        {
            let host_abi = TargetAbi::host_default();
            let (mut m_x86, rep_x86) =
                parse_rustc_mir_for_target(&mir_text, host_abi).expect("parse w28 x86");
            assert_eq!(rep_x86.imported_fns, 5);
            gpurustc_codegen::optimize_mir_module_for_abi(
                &mut m_x86,
                gpurustc_ir::OptLevel::O2,
                host_abi,
            );
            let res_x86 = codegen_module_cpu(&m_x86, host_abi).expect("codegen w28 x86");
            let data: [u32; 4] = [11, 22, 33, 44];
            let empty: [u32; 0] = [];
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(
                    &res_x86,
                    "slice_get_or",
                    &[data.as_ptr() as i64, 4, 2]
                )
                .unwrap(),
                33
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(
                    &res_x86,
                    "slice_get_or",
                    &[data.as_ptr() as i64, 4, 4]
                )
                .unwrap(),
                999
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(
                    &res_x86,
                    "slice_first_plus_last",
                    &[data.as_ptr() as i64, 4]
                )
                .unwrap(),
                55
            );
            assert_eq!(
                gpurustc_codegen::jit_exec_i64(
                    &res_x86,
                    "slice_first_plus_last",
                    &[empty.as_ptr() as i64, 0]
                )
                .unwrap(),
                0
            );
        }
    }

    #[test]
    fn wave29_real_rustc_checked_div_rem_ilog2_isqrt_and_aarch64_gconst_parity() {
        let src = r#"
#![no_std]
pub fn non_adj_shifts(x: u64) -> u64 {
    (x << 5) ^ (x >> 3)
}

pub fn cdiv_u32(a: u32, b: u32) -> u32 {
    a.checked_div(b).unwrap_or(999)
}

pub fn cdiv_i32(a: i32, b: i32) -> i32 {
    a.checked_div(b).unwrap_or(-999)
}

pub fn crem_i32(a: i32, b: i32) -> i32 {
    a.checked_rem(b).unwrap_or(-888)
}

pub fn u32_ilog2(x: u32) -> u32 {
    x.ilog2()
}

pub fn u32_isqrt(x: u32) -> u32 {
    x.isqrt()
}
"#;
        let tmp = std::env::temp_dir().join(format!("gpurustc_w29_mir_{}", std::process::id()));
        let src_path = tmp.with_extension("rs");
        let mir_path = tmp.with_extension("mir");
        std::fs::write(&src_path, src).expect("write w29 src");
        let status = std::process::Command::new("rustc")
            .args([
                "--edition",
                "2024",
                "--crate-type",
                "lib",
                "--emit=mir",
                "-C",
                "opt-level=0",
                "-o",
            ])
            .arg(&mir_path)
            .arg(&src_path)
            .status()
            .expect("invoke rustc on w29");
        let _ = std::fs::remove_file(&src_path);
        assert!(status.success(), "rustc failed on w29");
        let mir_text = std::fs::read_to_string(&mir_path).expect("read w29 mir");
        let _ = std::fs::remove_file(&mir_path);

        // 1. AArch64 emulator + verify ZERO movz and TWO ubfm in non_adj_shifts!
        let (mut m_arm, rep_arm) =
            parse_rustc_mir_for_target(&mir_text, TargetAbi::Aarch64).expect("parse w29 aarch64");
        assert_eq!(rep_arm.imported_fns, 6, "all 6 functions should import: {rep_arm:?}");
        gpurustc_codegen::optimize_mir_module_for_abi(
            &mut m_arm,
            gpurustc_ir::OptLevel::O2,
            TargetAbi::Aarch64,
        );
        let res_arm = codegen_module_cpu(&m_arm, TargetAbi::Aarch64).expect("codegen w29 aarch64");
        let ns_idx = res_arm.func_names.iter().position(|n| n == "non_adj_shifts").unwrap();
        let ns_m = res_arm.metas[ns_idx];
        let ns_words: Vec<u32> = res_arm.code
            [ns_m.code_offset as usize..(ns_m.code_offset + ns_m.code_len) as usize]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let ubfm_cnt = ns_words.iter().filter(|&&w| (w & 0xFFC0_0000) == 0xD340_0000).count();
        let movz_cnt = ns_words.iter().filter(|&&w| (w & 0xFF80_0000) == 0xD280_0000).count();
        assert_eq!(ubfm_cnt, 2, "expected 2 ubfm shifts in non_adj_shifts: {ns_words:#x?}");
        assert_eq!(movz_cnt, 0, "expected 0 movz in non_adj_shifts: {ns_words:#x?}");

        let x = 0x1234_5678_9ABC_DEF0u64;
        assert_eq!(
            gpurustc_codegen::aarch64::emu_exec_aarch64_i64(&res_arm, "non_adj_shifts", &[x as i64]).unwrap() as u64,
            (x << 5) ^ (x >> 3)
        );
        assert_eq!(gpurustc_codegen::aarch64::emu_exec_aarch64_i64(&res_arm, "cdiv_u32", &[100, 7]).unwrap(), 14);
        assert_eq!(gpurustc_codegen::aarch64::emu_exec_aarch64_i64(&res_arm, "cdiv_u32", &[100, 0]).unwrap(), 999);
        assert_eq!(gpurustc_codegen::aarch64::emu_exec_aarch64_i64(&res_arm, "cdiv_i32", &[-100, 7]).unwrap(), -14);
        assert_eq!(gpurustc_codegen::aarch64::emu_exec_aarch64_i64(&res_arm, "cdiv_i32", &[i32::MIN as i64, -1]).unwrap(), -999);
        assert_eq!(gpurustc_codegen::aarch64::emu_exec_aarch64_i64(&res_arm, "crem_i32", &[-100, 7]).unwrap(), -2);
        assert_eq!(gpurustc_codegen::aarch64::emu_exec_aarch64_i64(&res_arm, "crem_i32", &[i32::MIN as i64, -1]).unwrap(), -888);
        for &v in &[1u32, 2, 3, 7, 8, 1024, u32::MAX] {
            assert_eq!(
                gpurustc_codegen::aarch64::emu_exec_aarch64_i64(&res_arm, "u32_ilog2", &[v as i64]).unwrap() as u32,
                v.ilog2(),
                "u32_ilog2({v})"
            );
        }
        for &v in &[0u32, 1, 2, 3, 4, 15, 16, 1000, 65535, 65536, u32::MAX] {
            assert_eq!(
                gpurustc_codegen::aarch64::emu_exec_aarch64_i64(&res_arm, "u32_isqrt", &[v as i64]).unwrap() as u32,
                v.isqrt(),
                "u32_isqrt({v})"
            );
        }

        // 2. Native x86-64 JIT verification (confirming zero SIGFPE on div by 0 and i32::MIN / -1!)
        #[cfg(target_arch = "x86_64")]
        {
            let host_abi = TargetAbi::host_default();
            let (mut m_x86, rep_x86) =
                parse_rustc_mir_for_target(&mir_text, host_abi).expect("parse w29 x86");
            assert_eq!(rep_x86.imported_fns, 6);
            gpurustc_codegen::optimize_mir_module_for_abi(
                &mut m_x86,
                gpurustc_ir::OptLevel::O2,
                host_abi,
            );
            let res_x86 = codegen_module_cpu(&m_x86, host_abi).expect("codegen w29 x86");
            assert_eq!(gpurustc_codegen::jit_exec_i64(&res_x86, "cdiv_u32", &[100, 0]).unwrap(), 999);
            assert_eq!(gpurustc_codegen::jit_exec_i64(&res_x86, "cdiv_i32", &[i32::MIN as i64, -1]).unwrap(), -999);
            assert_eq!(gpurustc_codegen::jit_exec_i64(&res_x86, "crem_i32", &[i32::MIN as i64, -1]).unwrap(), -888);
            assert_eq!(gpurustc_codegen::jit_exec_i64(&res_x86, "u32_isqrt", &[u32::MAX as i64]).unwrap(), 65535);
            assert_eq!(gpurustc_codegen::jit_exec_i64(&res_x86, "u32_ilog2", &[1024]).unwrap(), 10);
        }
    }

    #[test]
    fn wave30_real_rustc_leading_trailing_ones_and_aarch64_cneg_abs_parity() {
        let src = r#"
#![no_std]
pub fn abs_i64(mut x: i64) -> i64 {
    if x < 0 {
        x = x.wrapping_neg();
    }
    x
}

pub fn ones_u32(x: u32) -> u32 {
    x.leading_ones().wrapping_mul(100).wrapping_add(x.trailing_ones())
}
"#;
        let tmp = std::env::temp_dir().join(format!("gpurustc_w30_mir_{}", std::process::id()));
        let src_path = tmp.with_extension("rs");
        let mir_path = tmp.with_extension("mir");
        std::fs::write(&src_path, src).expect("write w30 src");
        let status = std::process::Command::new("rustc")
            .args([
                "--edition",
                "2024",
                "--crate-type",
                "lib",
                "--emit=mir",
                "-C",
                "opt-level=0",
                "-o",
            ])
            .arg(&mir_path)
            .arg(&src_path)
            .status()
            .expect("invoke rustc on w30");
        let _ = std::fs::remove_file(&src_path);
        assert!(status.success(), "rustc failed on w30");
        let mir_text = std::fs::read_to_string(&mir_path).expect("read w30 mir");
        let _ = std::fs::remove_file(&mir_path);

        let (mut m_arm, rep_arm) =
            parse_rustc_mir_for_target(&mir_text, TargetAbi::Aarch64).expect("parse w30 aarch64");
        assert_eq!(rep_arm.imported_fns, 2);
        gpurustc_codegen::optimize_mir_module_for_abi(
            &mut m_arm,
            gpurustc_ir::OptLevel::O2,
            TargetAbi::Aarch64,
        );
        let res_arm = codegen_module_cpu(&m_arm, TargetAbi::Aarch64).expect("codegen w30 aarch64");
        let abs_idx = res_arm.func_names.iter().position(|n| n == "abs_i64").unwrap();
        let abs_m = res_arm.metas[abs_idx];
        let abs_words: Vec<u32> = res_arm.code
            [abs_m.code_offset as usize..(abs_m.code_offset + abs_m.code_len) as usize]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert!(
            abs_words.iter().any(|&w| (w & 0xFFE0_0C00) == 0xDA80_0400),
            "expected AArch64 csneg/cneg in abs_i64: {abs_words:#x?}"
        );
        for &v in &[0i64, 1, -1, 42, -42, i64::MAX, i64::MIN] {
            assert_eq!(
                gpurustc_codegen::aarch64::emu_exec_aarch64_i64(&res_arm, "abs_i64", &[v]).unwrap(),
                v.wrapping_abs(),
                "abs_i64({v})"
            );
        }
        for &v in &[0u32, 1, 7, 0xF000_000F, 0xFFFF_FFFF] {
            let expect = v.leading_ones() * 100 + v.trailing_ones();
            assert_eq!(
                gpurustc_codegen::aarch64::emu_exec_aarch64_i64(&res_arm, "ones_u32", &[v as i64]).unwrap() as u32,
                expect,
                "ones_u32(0x{v:08x})"
            );
        }
    }
}
