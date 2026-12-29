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

use std::collections::{HashMap, HashSet};
use gpurustc_ir::{MirFuncHeader, MirInst, MirModule, MirOp};

/// Codegen limits (matching `gpurustc_codegen` / CUDA kernels).
const MAX_PARAMS: usize = 4;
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
            "i64" | "isize" => Some(Self::I64),
            "u8" => Some(Self::U8),
            "u16" => Some(Self::U16),
            "u32" | "char" => Some(Self::U32),
            "u64" | "usize" => Some(Self::U64),
            "f64" => Some(Self::F64),
            "()" => Some(Self::Unit),
            _ => None,
        }
    }

    fn byte_size(self) -> Option<u64> {
        match self {
            Self::Bool | Self::I8 | Self::U8 => Some(1),
            Self::I16 | Self::U16 => Some(2),
            Self::I32 | Self::U32 => Some(4),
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

#[derive(Debug, Clone, PartialEq, Eq)]
enum ParamTy {
    Scalar(ScalarTy),
    /// Small flat tuple parameter `(T0, T1, ...)` flattened into `N` scalar ABI registers.
    Tuple(Vec<ScalarTy>),
}

impl ParamTy {
    fn parse(raw: &str) -> Option<Self> {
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
        }
    }
}

impl ScalarTy {
    fn parse(raw: &str) -> Option<Self> {
        let t = raw.trim();
        if let Some(pt) = parse_slice_type(t) {
            return Some(Self::Slice(pt));
        }
        if let Some(rest) = t.strip_prefix("*const ").or_else(|| t.strip_prefix("*mut ")) {
            return PointeeTy::parse(rest).map(Self::Ptr);
        }
        match t {
            "bool" => Some(Self::Bool),
            "i8" => Some(Self::I8),
            "i16" => Some(Self::I16),
            "i32" => Some(Self::I32),
            "i64" | "isize" => Some(Self::I64),
            "u8" => Some(Self::U8),
            "u16" => Some(Self::U16),
            "u32" | "char" => Some(Self::U32),
            "u64" | "usize" => Some(Self::U64),
            "f64" => Some(Self::F64),
            "()" => Some(Self::Unit),
            _ => None,
        }
    }

    fn size_and_align(self) -> Option<(u64, u64)> {
        match self {
            Self::Bool | Self::I8 | Self::U8 => Some((1, 1)),
            Self::I16 | Self::U16 => Some((2, 2)),
            Self::I32 | Self::U32 => Some((4, 4)),
            Self::I64 | Self::U64 | Self::F64 | Self::Ptr(_) => Some((8, 8)),
            Self::Slice(_) => Some((16, 8)),
            Self::Unit => Some((0, 1)),
            Self::EnumTag => None,
        }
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
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BuiltinPtrOp {
    Add,
    Sub,
    ByteAdd,
    ByteSub,
}

/// Recognize raw pointer arithmetic calls emitted by `rustc --emit=mir`:
/// - `std::ptr::const_ptr::<impl *const T>::{add,sub,offset,wrapping_add,wrapping_sub,wrapping_offset,byte_add,byte_sub}`
/// - `core::ptr::mut_ptr::<impl *mut T>::{add,sub,...}`
fn parse_builtin_ptr_callee(callee: &str) -> Option<(BuiltinPtrOp, PointeeTy)> {
    let c = callee.trim();
    if let Some(impl_pos) = c.find("<impl ") {
        let after_impl = &c[impl_pos + 6..];
        if let Some(end_ty) = after_impl.find(">::") {
            let ty_str = after_impl[..end_ty].trim();
            let method = after_impl[end_ty + 3..].trim();
            let ScalarTy::Ptr(pt) = ScalarTy::parse(ty_str)? else {
                return None;
            };
            let op = match method {
                "add" | "wrapping_add" | "offset" | "wrapping_offset" => BuiltinPtrOp::Add,
                "sub" | "wrapping_sub" => BuiltinPtrOp::Sub,
                "byte_add" | "wrapping_byte_add" | "byte_offset" | "wrapping_byte_offset" => {
                    BuiltinPtrOp::ByteAdd
                }
                "byte_sub" | "wrapping_byte_sub" => BuiltinPtrOp::ByteSub,
                _ => return None,
            };
            return Some((op, pt));
        }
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
                _ => return None,
            };
            return Some((op, ty));
        }
    }

    // Form 2: `<T as Ord>::min` / `<T as core::cmp::Ord>::max` / `<T as std::cmp::Ord>::min`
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
                        _ => return None,
                    };
                    return Some((op, ty));
                }
            }
        }
    }

    // Form 3: `std::cmp::min::<T>` / `core::cmp::max::<T>` / `core::cmp::Ord::min::<T>`
    for (prefix, op) in [
        ("std::cmp::min", BuiltinIntOp::Min),
        ("core::cmp::min", BuiltinIntOp::Min),
        ("std::cmp::Ord::min", BuiltinIntOp::Min),
        ("core::cmp::Ord::min", BuiltinIntOp::Min),
        ("std::cmp::max", BuiltinIntOp::Max),
        ("core::cmp::max", BuiltinIntOp::Max),
        ("std::cmp::Ord::max", BuiltinIntOp::Max),
        ("core::cmp::Ord::max", BuiltinIntOp::Max),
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
/// Returns `(compatible_fns, total_top_level_fns)`.
/// Functions with unsupported/non-scalar signatures are skipped cleanly without aborting.
fn extract_functions(text: &str) -> (Vec<ParsedFnRaw>, usize) {
    let mut funcs = Vec::new();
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
                                                let total_param_regs: usize = params
                                                    .iter()
                                                    .map(|(_, ty)| ty.abi_reg_count())
                                                    .sum();
                                                if total_param_regs <= MAX_PARAMS {
                                                    let body = text[brace_start + 1..be].to_string();
                                                    funcs.push(ParsedFnRaw {
                                                        name: raw_name.to_string(),
                                                        params,
                                                        ret_ty,
                                                        body,
                                                    });
                                                }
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

    (funcs, total_fns)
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
        "f64::INFINITY" => return Ok(f64::INFINITY.to_bits() as i64),
        "f64::NEG_INFINITY" => return Ok(f64::NEG_INFINITY.to_bits() as i64),
        "f64::NAN" => return Ok(f64::NAN.to_bits() as i64),
        "f64::MIN" => return Ok(f64::MIN.to_bits() as i64),
        "f64::MAX" => return Ok(f64::MAX.to_bits() as i64),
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

/// Extract a scalar local or SROA field projection (`_7`, `(_3.0: i64)`, `(_3.1: i64)`, `copy _2`).
/// Rejects dereferences (`*_1`), references (`&_1`), array indexing (`[i]`), enum downcasts (`as Variant`),
/// and nested projections (`_1.0.1`).
fn extract_place(s: &str) -> Option<PlaceRef> {
    let mut t = s.trim();
    if let Some(r) = t.strip_prefix("copy ") {
        t = r.trim();
    } else if let Some(r) = t.strip_prefix("move ") {
        t = r.trim();
    }
    // Unwrap outer parens: `(_10.0: i64)` -> `_10.0: i64`
    while t.starts_with('(') && t.ends_with(')') {
        let inner = &t[1..t.len() - 1];
        // Make sure outer parens are a matching pair (not `(a) + (b)` or tuple `(a, b)`)
        if inner.contains(',') {
            return None;
        }
        t = inner.trim();
    }
    // Reject dereferences, references, indexing, enum downcasts
    if t.contains('*') || t.contains('&') || t.contains('[') || t.contains(" as ") {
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
    if c.contains('<') || d.contains('<') {
        return false;
    }
    let c_tail = c.rsplit("::").next().unwrap_or(c);
    let d_tail = d.rsplit("::").next().unwrap_or(d);
    c_tail == d_tail
}

/// Parse an SROA aggregate initialization RHS:
/// - Tuple: `(copy _1, copy _2)` or `(move _5, move _6, move _7)`
/// - Named struct: `Acc { sum: copy _2, xor: const 0_i64 }`
/// - Tuple struct: `Pair(copy _1, copy _2)` (verified against `declared_raw_ty`)
/// Returns the field operand strings in field order `0..N` (`1 <= N <= MAX_SROA_FIELDS`).
fn parse_aggregate_rhs<'a>(rhs: &'a str, declared_raw_ty: Option<&str>) -> Option<Vec<&'a str>> {
    let t = rhs.trim();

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
        if name.is_empty()
            || !name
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
    insts: Vec<MirInst>,
    /// `(inst_index_within_fn, callee_name)`
    call_sites: Vec<(usize, String)>,
}

struct FnLowerer {
    local_to_reg: HashMap<u32, u16>,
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
    enum_discriminant_locals: HashSet<u32>,
    next_reg: u16,
    blocks: Vec<LoweredBlock>,
    cur_insts: Vec<MirInst>,
    cur_calls: Vec<(usize, String)>,
}

impl FnLowerer {
    fn new() -> Self {
        Self {
            local_to_reg: HashMap::new(),
            local_types: HashMap::new(),
            local_raw_types: HashMap::new(),
            slice_len_reg: HashMap::new(),
            sroa_field_regs: HashMap::new(),
            sroa_field_types: HashMap::new(),
            sroa_arity: HashMap::new(),
            enum_discriminant_locals: HashSet::new(),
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
                let mask = self.emit_const(0xFFFF_FFFF);
                self.cur_insts
                    .push(MirInst::new(MirOp::BitAnd, dst, src, mask, 0));
            }
            ScalarTy::I8 => {
                let sh = self.emit_const(56);
                let tmp = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Shl, tmp, src, sh, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Shr, dst, tmp, sh, 0));
            }
            ScalarTy::I16 => {
                let sh = self.emit_const(48);
                let tmp = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Shl, tmp, src, sh, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Shr, dst, tmp, sh, 0));
            }
            ScalarTy::I32 => {
                let sh = self.emit_const(32);
                let tmp = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Shl, tmp, src, sh, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Shr, dst, tmp, sh, 0));
            }
            ScalarTy::I64
            | ScalarTy::U64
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
        const_shift: Option<i64>,
    ) {
        match ty {
            ScalarTy::U8 | ScalarTy::U16 | ScalarTy::U32 => {
                // Zero-extend to guarantee bit 63 is 0, then arithmetic `Shr` shifts in 0s.
                let clean = self.alloc_tmp();
                self.emit_normalize(clean, val, ty);
                self.cur_insts
                    .push(MirInst::new(MirOp::Shr, dst, clean, shift, 0));
            }
            ScalarTy::U64 => {
                if let Some(c) = const_shift {
                    let s = (c as u64) & 63;
                    if s == 0 {
                        self.cur_insts
                            .push(MirInst::new(MirOp::Copy, dst, val, 0, 0));
                    } else {
                        let tmp = self.alloc_tmp();
                        self.cur_insts
                            .push(MirInst::new(MirOp::Shr, tmp, val, shift, 0));
                        let mask = self.emit_const((u64::MAX >> s) as i64);
                        self.cur_insts
                            .push(MirInst::new(MirOp::BitAnd, dst, tmp, mask, 0));
                    }
                } else {
                    self.emit_lshr64(dst, val, shift);
                }
            }
            _ => {
                self.cur_insts
                    .push(MirInst::new(MirOp::Shr, dst, val, shift, 0));
            }
        }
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
            PointeeTy::U16 | PointeeTy::I16 => {
                let lo = self.alloc_tmp();
                let one = self.emit_const(1);
                let addr1 = self.alloc_tmp();
                let hi = self.alloc_tmp();
                let eight = self.emit_const(8);
                let hi_sh = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Load8, lo, addr_reg, 0, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Add, addr1, addr_reg, one, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Load8, hi, addr1, 0, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Shl, hi_sh, hi, eight, 0));
                if pointee == PointeeTy::U16 {
                    self.cur_insts
                        .push(MirInst::new(MirOp::BitOr, dst, lo, hi_sh, 0));
                } else {
                    let tmp = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::BitOr, tmp, lo, hi_sh, 0));
                    self.emit_normalize(dst, tmp, ScalarTy::I16);
                }
            }
            PointeeTy::U32 => {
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
                let one = self.emit_const(1);
                let addr1 = self.alloc_tmp();
                let eight = self.emit_const(8);
                let hi = self.alloc_tmp();
                self.cur_insts
                    .push(MirInst::new(MirOp::Store8, 0, addr_reg, val_reg, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Add, addr1, addr_reg, one, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Shr, hi, val_reg, eight, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Store8, 0, addr1, hi, 0));
            }
            PointeeTy::U32 | PointeeTy::I32 => {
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

    /// Lower raw pointer arithmetic (`ptr.add(n)`, `ptr.sub(n)`, `ptr.byte_add(n)`, `Offset`).
    fn emit_builtin_ptr_op(
        &mut self,
        dst: u16,
        op: BuiltinPtrOp,
        pt: PointeeTy,
        args: &[u16],
    ) -> Result<(), String> {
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
        if let Some(ptr_loc) = extract_deref_local(t) {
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
            self.cur_insts
                .push(MirInst::new(MirOp::Ret, 0, ret_reg, 0, 0));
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
            let discr_reg = self.lower_operand(discr_str)?;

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
                    let val = parse_mir_const(k)?;
                    arms.push((val, bb));
                }
            }

            if arms.len() == 1 && arms[0].0 == 0 {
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
            let val_reg = self.lower_operand(rhs_str)?;
            self.emit_slice_store(slice_local, idx, val_reg)?;
            return Ok(());
        }

        // Pointer deref store: `(*_ptr) = <operand>`
        if let Some(ptr_local) = extract_deref_local(lhs_str) {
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

                    // Expand slice/SROA-tuple arguments into their constituent scalar ABI registers.
                    let mut arg_regs: Vec<u16> = Vec::new();
                    for a in raw_args {
                        if let Some(p) = extract_place(a) {
                            if p.field.is_none() {
                                if matches!(self.local_types.get(&p.local), Some(ScalarTy::Slice(_))) {
                                    let (ptr_r, len_r) = self.slice_regs_for_local(p.local);
                                    arg_regs.push(ptr_r);
                                    arg_regs.push(len_r);
                                    continue;
                                }
                                if let Some(&arity) = self.sroa_arity.get(&p.local) {
                                    if arity >= 1 && !self.local_types.contains_key(&p.local) {
                                        for f_idx in 0..arity {
                                            arg_regs.push(self.reg_for_field(p.local, f_idx)?);
                                        }
                                        continue;
                                    }
                                }
                            }
                        }
                        arg_regs.push(self.lower_operand(a)?);
                    }
                    if arg_regs.len() > MAX_PARAMS {
                        return Err(format!(
                            "call to '{callee}' exceeds {MAX_PARAMS} register args"
                        ));
                    }

                    // Lower recognized Rust integer/Ord/ptr methods inline to flat MirOp sequences.
                    if let Some((builtin_op, builtin_ty)) =
                        parse_builtin_int_callee(callee, self.place_type(dst_place))
                    {
                        self.emit_builtin_int_op(dst_reg, builtin_op, builtin_ty, &arg_regs)?;
                    } else if let Some((ptr_op, pt)) = parse_builtin_ptr_callee(callee) {
                        self.emit_builtin_ptr_op(dst_reg, ptr_op, pt, &arg_regs)?;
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

            if kind_part == Some("IntToFloat") || target_ty == ScalarTy::F64 && kind_part != Some("Transmute") {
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

            // Constant-fold cast when operand is a literal
            if inner_op.starts_with("const ") {
                let val = parse_mir_const(inner_op)?;
                let folded = fold_const_cast(val, target_ty);
                self.cur_insts
                    .push(MirInst::new(MirOp::ConstI64, dst_reg, 0, 0, folded));
                return Ok(());
            }

            let src_reg = self.lower_operand(inner_op)?;
            let src_ty = extract_place(inner_op).and_then(|p| self.place_type(p));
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
                        let src_loc = extract_place_local(args[0]).ok_or_else(|| {
                            format!("unsupported discriminant place '{}'", args[0])
                        })?;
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
                        let a = self.lower_operand(args[0])?;
                        let is_f64 = self.local_types.get(&dst_local).copied()
                            == Some(ScalarTy::F64)
                            || extract_place_local(args[0])
                                .and_then(|l| self.local_types.get(&l).copied())
                                == Some(ScalarTy::F64)
                            || is_f64_const(args[0]);
                        if is_f64 {
                            let sign_bit = self.emit_const(i64::MIN);
                            self.cur_insts
                                .push(MirInst::new(MirOp::BitXor, dst_reg, a, sign_bit, 0));
                        } else {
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
                            let a = self.lower_operand(args[0])?;
                            let b = self.lower_operand(args[1])?;
                            let lhs_ty = extract_place(args[0])
                                .and_then(|p| self.place_type(p))
                                .or_else(|| is_f64_const(args[0]).then_some(ScalarTy::F64));
                            let rhs_ty = extract_place(args[1])
                                .and_then(|p| self.place_type(p))
                                .or_else(|| is_f64_const(args[1]).then_some(ScalarTy::F64));
                            let dst_ty = self.place_type(dst_place);
                            let op_ty = dst_ty.or(lhs_ty).or(rhs_ty);

                            let is_f64_arith = matches!(
                                mir_op,
                                MirOp::Add | MirOp::Sub | MirOp::Mul | MirOp::Div
                            ) && (dst_ty == Some(ScalarTy::F64)
                                || lhs_ty == Some(ScalarTy::F64)
                                || rhs_ty == Some(ScalarTy::F64));
                            let is_f64_cmp = matches!(
                                mir_op,
                                MirOp::CmpEq
                                    | MirOp::CmpNe
                                    | MirOp::CmpLt
                                    | MirOp::CmpLe
                                    | MirOp::CmpGt
                                    | MirOp::CmpGe
                            ) && (lhs_ty == Some(ScalarTy::F64)
                                || rhs_ty == Some(ScalarTy::F64));

                            if is_f64_arith {
                                let fop = match mir_op {
                                    MirOp::Add => MirOp::FAdd64,
                                    MirOp::Sub => MirOp::FSub64,
                                    MirOp::Mul => MirOp::FMul64,
                                    _ => MirOp::FDiv64,
                                };
                                self.cur_insts
                                    .push(MirInst::new(fop, dst_reg, a, b, 0));
                            } else if is_f64_cmp {
                                self.emit_f64_cmp(dst_reg, op_name, a, b);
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
                            } else if matches!(
                                mir_op,
                                MirOp::CmpLt | MirOp::CmpLe | MirOp::CmpGt | MirOp::CmpGe
                            ) && (lhs_ty == Some(ScalarTy::U64) || rhs_ty == Some(ScalarTy::U64))
                            {
                                let sign = self.emit_const(i64::MIN);
                                let ax = self.alloc_tmp();
                                let bx = self.alloc_tmp();
                                self.cur_insts
                                    .push(MirInst::new(MirOp::BitXor, ax, a, sign, 0));
                                self.cur_insts
                                    .push(MirInst::new(MirOp::BitXor, bx, b, sign, 0));
                                self.cur_insts
                                    .push(MirInst::new(mir_op, dst_reg, ax, bx, 0));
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
            self.emit_slice_load(dst_reg, slice_local, idx)?;
            return Ok(());
        }

        // Deref load: `_8 = copy (*_9)`, `_5 = move (*_1)`, `_0 = (*_3)`
        if let Some(ptr_local) = extract_deref_local(rhs_str) {
            let hint_ty = self.place_type(dst_place);
            self.emit_load_from_ptr(dst_reg, ptr_local, hint_ty)?;
            return Ok(());
        }

        // Plain copy / move / SROA field extraction / whole-slice or whole-aggregate copy
        if let Some(src_place) = extract_place(rhs_str) {
            if dst_place.field.is_none() && src_place.field.is_none() {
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

        // 3. Assign dense label IDs 0..N to referenced basic blocks in block order.
        let mut bb_to_label: HashMap<u32, u16> = HashMap::new();
        let mut next_lbl = 0u16;
        for blk in &self.blocks {
            if referenced_bbs.contains(&blk.bb) {
                bb_to_label.insert(blk.bb, next_lbl);
                next_lbl += 1;
            }
        }

        // 4. Emit prologue `Param` instructions and flattened basic blocks.
        let mut final_insts = Vec::new();
        let mut final_calls = Vec::new();
        let mut p_idx = 0usize;

        for (loc, pty) in &raw.params {
            match pty {
                ParamTy::Scalar(ScalarTy::Slice(_)) => {
                    let (ptr_reg, len_reg) = self.slice_regs_for_local(*loc);
                    final_insts.push(MirInst::new(MirOp::Param, ptr_reg, 0, 0, p_idx as i64));
                    p_idx += 1;
                    final_insts.push(MirInst::new(MirOp::Param, len_reg, 0, 0, p_idx as i64));
                    p_idx += 1;
                }
                ParamTy::Scalar(sty) => {
                    let reg = self.reg_for_local(*loc);
                    final_insts.push(MirInst::new(MirOp::Param, reg, 0, 0, p_idx as i64));
                    p_idx += 1;
                    if sty.is_narrow_int() || *sty == ScalarTy::Bool {
                        // Emit prologue normalization for narrow scalar params so dirty upper ABI bits cannot leak.
                        self.cur_insts.clear();
                        self.emit_normalize(reg, reg, *sty);
                        final_insts.append(&mut self.cur_insts);
                    }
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
            let base = final_insts.len();
            for (local_idx, callee) in blk.call_sites {
                final_calls.push((base + local_idx, callee));
            }
            for mut inst in blk.insts {
                if inst.op == MirOp::Jmp as u16 || inst.op == MirOp::BrIfZero as u16 {
                    let target_bb = inst.imm as u32;
                    let &lbl = bb_to_label.get(&target_bb).ok_or_else(|| {
                        format!(
                            "jump to undefined/cleanup bb{target_bb} in '{}'",
                            raw.name
                        )
                    })?;
                    inst.imm = lbl as i64;
                }
                final_insts.push(inst);
            }
        }

        Ok(LoweredFn {
            name: raw.name.clone(),
            param_count: p_idx as u16,
            reg_count: self.next_reg.max(1),
            insts: final_insts,
            call_sites: final_calls,
        })
    }
}

fn lower_function(raw: &ParsedFnRaw) -> Result<LoweredFn, String> {
    let mut lowerer = FnLowerer::new();

    // Pre-allocate return slot `_0` and parameter slots, and record their scalar/slice/tuple types.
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
        }
    }

    // Scan body line-by-line for local type declarations and `bbN: { ... }` blocks.
    let mut in_bb = false;
    let mut cur_bb = 0u32;
    let mut skip_cleanup_bb = false;
    let mut stmt_buf = String::new();

    for raw_line in raw.body.lines() {
        let line = strip_line_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }

        if !in_bb {
            // Record local scalar/slice/tuple/struct types (`let [mut] _N: ty;`), including inside `scope` blocks.
            if let Some(rest) = line
                .strip_prefix("let mut ")
                .or_else(|| line.strip_prefix("let "))
            {
                if let Some(colon) = rest.find(':') {
                    let lhs = rest[..colon].trim();
                    let ty_str = rest[colon + 1..].trim().trim_end_matches(';').trim();
                    if let Some(loc) = parse_local_index(lhs) {
                        lowerer.local_raw_types.insert(loc, ty_str.to_string());
                        if let Some(ty) = ScalarTy::parse(ty_str) {
                            lowerer.local_types.insert(loc, ty);
                        } else if let Some(fields) = parse_tuple_type(ty_str) {
                            lowerer.sroa_arity.insert(loc, fields.len() as u32);
                            for (f_idx, f_ty) in fields.into_iter().enumerate() {
                                lowerer.sroa_field_types.insert((loc, f_idx as u32), f_ty);
                            }
                        }
                    }
                }
                continue;
            }

            // Check for basic block header: `bb0: {` or `bb3 (cleanup): {`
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
                lowerer.cur_insts.clear();
                lowerer.cur_calls.clear();
                stmt_buf.clear();
            }
        } else {
            if line == "}" {
                if !skip_cleanup_bb {
                    if !stmt_buf.trim().is_empty() {
                        lowerer.lower_statement(&stmt_buf)?;
                        stmt_buf.clear();
                    }
                    let insts = std::mem::take(&mut lowerer.cur_insts);
                    let call_sites = std::mem::take(&mut lowerer.cur_calls);
                    lowerer.blocks.push(LoweredBlock {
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
                lowerer.lower_statement(&stmt_buf)?;
                stmt_buf.clear();
            }
        }
    }

    // Ensure every `EnumTag` parameter was genuinely used as a scalar enum discriminant.
    for (loc, pty) in &raw.params {
        if *pty == ParamTy::Scalar(ScalarTy::EnumTag)
            && !lowerer.enum_discriminant_locals.contains(loc)
        {
            return Err(format!(
                "non-scalar param _{loc} in '{}' not verified via discriminant()",
                raw.name
            ));
        }
    }

    lowerer.finish(raw)
}

/// Parse real `rustc --emit=mir` text into a `gpurustc_ir::MirModule` along with a
/// `MirImportReport` summarizing total, imported, and skipped functions.
#[allow(dead_code)]
pub fn parse_rustc_mir_with_report(text: &str) -> Result<(MirModule, MirImportReport), String> {
    let (raw_fns, total_fns) = extract_functions(text);
    if raw_fns.is_empty() {
        return Err("no supported scalar `fn` definitions found in MIR text".into());
    }

    let mut lowered: Vec<LoweredFn> = Vec::new();
    let mut last_err: Option<String> = None;

    for raw in &raw_fns {
        match lower_function(raw) {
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
            flags: 0,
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

/// Parse real `rustc --emit=mir` text into a `gpurustc_ir::MirModule`.
///
/// Unsupported functions (such as `core::panicking::...`, trait/reference methods,
/// closures, or functions exceeding codegen limits) are cleanly skipped rather
/// than failing the entire `.mir` file. Returns `Err` only if zero functions
/// could be imported.
pub fn parse_rustc_mir(text: &str) -> Result<MirModule, String> {
    parse_rustc_mir_with_report(text).map(|(module, _)| module)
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

        #[cfg(windows)]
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

        #[cfg(windows)]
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

        #[cfg(windows)]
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

        #[cfg(windows)]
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

        #[cfg(windows)]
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

        #[cfg(windows)]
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

        #[cfg(windows)]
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

        #[cfg(windows)]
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

        #[cfg(windows)]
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

        #[cfg(windows)]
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

        #[cfg(windows)]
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

        #[cfg(windows)]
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

        #[cfg(windows)]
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

        #[cfg(windows)]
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
}
