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
    Unit,
}

impl ScalarTy {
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
            "()" => Some(Self::Unit),
            _ => None,
        }
    }

    fn is_param_supported(self) -> bool {
        !matches!(self, Self::Unit)
    }
}

#[derive(Debug)]
struct ParsedFnRaw {
    name: String,
    params: Vec<(u32, ScalarTy)>, // (local_index, scalar_type)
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
/// Functions with unsupported/non-scalar signatures are skipped cleanly without aborting.
fn extract_functions(text: &str) -> Vec<ParsedFnRaw> {
    let mut funcs = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut pos = 0usize;

    while pos < len {
        let line_start = pos;
        let mut line_end = pos;
        while line_end < len && bytes[line_end] != b'\n' {
            line_end += 1;
        }
        let line = &text[line_start..line_end];

        // Top-level MIR items in rustc output are never indented.
        let is_top_level = !line.starts_with(' ') && !line.starts_with('\t');
        let trimmed = strip_line_comment(line).trim();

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
                                    let params_str = &text[lp + 1..rp];
                                    let ret_part = &text[rp + 1..brace_start];
                                    if !raw_name.is_empty() {
                                        if let Ok((params, ret_ty)) =
                                            parse_fn_signature(params_str, ret_part)
                                        {
                                            if params.len() <= MAX_PARAMS {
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

    funcs
}

/// Parse parameter locals + scalar types and return type from `(_1: i64, _2: u32)` and `-> i64`.
fn parse_fn_signature(
    params_inner: &str,
    ret_part: &str,
) -> Result<(Vec<(u32, ScalarTy)>, ScalarTy), String> {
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
            let ty = ScalarTy::parse(rhs_ty)
                .filter(|t| t.is_param_supported())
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
        ScalarTy::parse(ty_str)
            .ok_or_else(|| format!("unsupported return type '{ty_str}'"))?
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

/// Parse an integer/bool/char/named MIR constant like:
/// `const 42_i64`, `const -1_i64`, `const 0xff_u32`, `const true`, `const false`,
/// `const 0_usize`, `const i64::MIN`, `const 'a'`, `const ()`, or bare `42`.
fn parse_mir_const(s: &str) -> Result<i64, String> {
    let s = s.trim();
    let s = s.strip_prefix("const ").unwrap_or(s).trim();

    match s {
        "true" => return Ok(1),
        "false" => return Ok(0),
        "()" => return Ok(0),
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

/// Extract the base local `_N` from a simple scalar place expression such as:
/// `_7`, `(_10.0: i64)`, `_10.0`, `copy (_10.0: i64)`, `move _6`.
/// Rejects pointer dereferences (`*_1`), array indexing, downcasts, or `.1` overflow flags.
fn extract_place_local(s: &str) -> Option<u32> {
    let mut t = s.trim();
    if let Some(r) = t.strip_prefix("copy ") {
        t = r.trim();
    } else if let Some(r) = t.strip_prefix("move ") {
        t = r.trim();
    }
    // Unwrap outer parens: `(_10.0: i64)` -> `_10.0: i64`
    while t.starts_with('(') && t.ends_with(')') {
        t = t[1..t.len() - 1].trim();
    }
    // Reject dereferences, references, indexing, enum downcasts
    if t.contains('*') || t.contains('&') || t.contains('[') || t.contains(" as ") {
        return None;
    }
    // Strip type annotation `: i64`
    if let Some(colon) = t.find(':') {
        t = t[..colon].trim();
    }
    // Only allow `.0` (checked-op value field); reject `.1` or deeper projections
    if let Some(dot) = t.find('.') {
        let field = t[dot + 1..].trim();
        if field != "0" {
            return None;
        }
        t = t[..dot].trim();
    }
    parse_local_index(t)
}

/// Fold a constant value through an integer cast `val as target_ty`.
fn fold_const_cast(val: i64, target_ty: ScalarTy) -> i64 {
    match target_ty {
        ScalarTy::U8 => val & 0xFF,
        ScalarTy::U16 => val & 0xFFFF,
        ScalarTy::U32 => val & 0xFFFF_FFFF,
        ScalarTy::I8 => (val as i8) as i64,
        ScalarTy::I16 => (val as i16) as i64,
        ScalarTy::I32 => (val as i32) as i64,
        ScalarTy::I64 | ScalarTy::U64 | ScalarTy::Bool | ScalarTy::Unit => val,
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
            next_reg: 0,
            blocks: Vec::new(),
            cur_insts: Vec::new(),
            cur_calls: Vec::new(),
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

    /// Lower an operand (`const ...`, `copy _N`, `move _N`, `move (_N.0: i64)`, `_N`) into a register.
    fn lower_operand(&mut self, op_str: &str) -> Result<u16, String> {
        let t = op_str.trim();
        if t.starts_with("const ") {
            let val = parse_mir_const(t)?;
            let tmp = self.alloc_tmp();
            self.cur_insts
                .push(MirInst::new(MirOp::ConstI64, tmp, 0, 0, val));
            return Ok(tmp);
        }
        if let Some(loc) = extract_place_local(t) {
            return Ok(self.reg_for_local(loc));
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

        let dst_local = extract_place_local(lhs_str)
            .ok_or_else(|| format!("unsupported MIR assignment LHS '{lhs_str}'"))?;
        let dst_reg = self.reg_for_local(dst_local);

        // Check for call terminator: `_dst = callee(args...) -> [return: bbX, unwind ...]`
        if let Some(arrow) = rhs_str.find("->") {
            let call_part = rhs_str[..arrow].trim();
            let cont_part = rhs_str[arrow + 2..].trim();
            if let Some(lp) = call_part.find('(') {
                if call_part.ends_with(')') {
                    let callee = call_part[..lp].trim();
                    let args_inner = &call_part[lp + 1..call_part.len() - 1];
                    let raw_args = split_top_level_commas(args_inner);
                    if raw_args.len() > MAX_PARAMS {
                        return Err(format!(
                            "call to '{callee}' exceeds {MAX_PARAMS} register args"
                        ));
                    }
                    let arg_regs: Vec<u16> = raw_args
                        .into_iter()
                        .map(|a| self.lower_operand(a))
                        .collect::<Result<Vec<_>, _>>()?;
                    for (idx, reg) in arg_regs.into_iter().enumerate() {
                        self.cur_insts
                            .push(MirInst::new(MirOp::Arg, 0, reg, 0, idx as i64));
                    }
                    let call_inst_idx = self.cur_insts.len();
                    self.cur_insts
                        .push(MirInst::new(MirOp::Call, dst_reg, 0, 0, 0));
                    self.cur_calls.push((call_inst_idx, callee.to_string()));

                    if let Some(bb) = Self::extract_named_bb(cont_part, "return:") {
                        self.cur_insts
                            .push(MirInst::new(MirOp::Jmp, 0, 0, 0, bb as i64));
                    }
                    return Ok(());
                }
            }
        }

        // Cast: `move _1 as u32 (IntToInt)` or `const 6_i32 as u32 (IntToInt)`
        if let Some(as_pos) = rhs_str.find(" as ") {
            let inner_op = rhs_str[..as_pos].trim();
            let after_as = rhs_str[as_pos + 4..].trim();

            // Parse `<target_ty>` and optional `(<cast_kind>)`
            let (ty_part, kind_part) = if let Some(lp) = after_as.find('(') {
                let kind = after_as[lp + 1..]
                    .trim()
                    .strip_suffix(')')
                    .unwrap_or("")
                    .trim();
                (after_as[..lp].trim(), Some(kind))
            } else {
                (after_as, None)
            };

            if let Some(kind) = kind_part {
                if kind != "IntToInt" {
                    return Err(format!("unsupported MIR cast kind '({kind})' in '{s}'"));
                }
            }
            let target_ty = ScalarTy::parse(ty_part)
                .ok_or_else(|| format!("unsupported MIR cast target type '{ty_part}' in '{s}'"))?;

            // Constant-fold cast when operand is a literal
            if inner_op.starts_with("const ") {
                let val = parse_mir_const(inner_op)?;
                let folded = fold_const_cast(val, target_ty);
                self.cur_insts
                    .push(MirInst::new(MirOp::ConstI64, dst_reg, 0, 0, folded));
                return Ok(());
            }

            let src_reg = self.lower_operand(inner_op)?;
            match target_ty {
                ScalarTy::U8 => {
                    let mask = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::ConstI64, mask, 0, 0, 0xFF));
                    self.cur_insts
                        .push(MirInst::new(MirOp::BitAnd, dst_reg, src_reg, mask, 0));
                }
                ScalarTy::U16 => {
                    let mask = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::ConstI64, mask, 0, 0, 0xFFFF));
                    self.cur_insts
                        .push(MirInst::new(MirOp::BitAnd, dst_reg, src_reg, mask, 0));
                }
                ScalarTy::U32 => {
                    let mask = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::ConstI64, mask, 0, 0, 0xFFFF_FFFF));
                    self.cur_insts
                        .push(MirInst::new(MirOp::BitAnd, dst_reg, src_reg, mask, 0));
                }
                ScalarTy::I8 => {
                    let sh = self.alloc_tmp();
                    let tmp = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::ConstI64, sh, 0, 0, 56));
                    self.cur_insts
                        .push(MirInst::new(MirOp::Shl, tmp, src_reg, sh, 0));
                    self.cur_insts
                        .push(MirInst::new(MirOp::Shr, dst_reg, tmp, sh, 0));
                }
                ScalarTy::I16 => {
                    let sh = self.alloc_tmp();
                    let tmp = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::ConstI64, sh, 0, 0, 48));
                    self.cur_insts
                        .push(MirInst::new(MirOp::Shl, tmp, src_reg, sh, 0));
                    self.cur_insts
                        .push(MirInst::new(MirOp::Shr, dst_reg, tmp, sh, 0));
                }
                ScalarTy::I32 => {
                    let sh = self.alloc_tmp();
                    let tmp = self.alloc_tmp();
                    self.cur_insts
                        .push(MirInst::new(MirOp::ConstI64, sh, 0, 0, 32));
                    self.cur_insts
                        .push(MirInst::new(MirOp::Shl, tmp, src_reg, sh, 0));
                    self.cur_insts
                        .push(MirInst::new(MirOp::Shr, dst_reg, tmp, sh, 0));
                }
                ScalarTy::I64 | ScalarTy::U64 | ScalarTy::Bool | ScalarTy::Unit => {
                    self.cur_insts
                        .push(MirInst::new(MirOp::Copy, dst_reg, src_reg, 0, 0));
                }
            }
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
                    "Neg" if args.len() == 1 => {
                        let a = self.lower_operand(args[0])?;
                        self.cur_insts
                            .push(MirInst::new(MirOp::Neg, dst_reg, a, 0, 0));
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
                            self.cur_insts
                                .push(MirInst::new(mir_op, dst_reg, a, b, 0));
                            return Ok(());
                        }
                    }
                }
            }
        }

        // Plain copy / move / tuple-field extraction: `copy _4`, `move (_10.0: i64)`, `_3`
        if let Some(src_local) = extract_place_local(rhs_str) {
            let src_reg = self.reg_for_local(src_local);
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

        for (p_idx, &(loc, _)) in raw.params.iter().enumerate() {
            let reg = self.reg_for_local(loc);
            final_insts.push(MirInst::new(MirOp::Param, reg, 0, 0, p_idx as i64));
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
            param_count: raw.params.len() as u16,
            reg_count: self.next_reg.max(1),
            insts: final_insts,
            call_sites: final_calls,
        })
    }
}

fn lower_function(raw: &ParsedFnRaw) -> Result<LoweredFn, String> {
    let mut lowerer = FnLowerer::new();

    // Pre-allocate return slot `_0` and parameter slots, and record their scalar types.
    let _ = lowerer.reg_for_local(0);
    lowerer.local_types.insert(0, raw.ret_ty);
    for &(loc, ty) in &raw.params {
        let _ = lowerer.reg_for_local(loc);
        lowerer.local_types.insert(loc, ty);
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
            // Record local scalar types (`let [mut] _N: ty;`), including inside `scope` blocks.
            if let Some(rest) = line
                .strip_prefix("let mut ")
                .or_else(|| line.strip_prefix("let "))
            {
                if let Some(colon) = rest.find(':') {
                    let lhs = rest[..colon].trim();
                    let ty_str = rest[colon + 1..].trim().trim_end_matches(';').trim();
                    if let Some(loc) = parse_local_index(lhs) {
                        if let Some(ty) = ScalarTy::parse(ty_str) {
                            lowerer.local_types.insert(loc, ty);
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

    lowerer.finish(raw)
}

/// Parse real `rustc --emit=mir` text into a `gpurustc_ir::MirModule`.
///
/// Unsupported functions (such as `core::panicking::...`, trait/reference methods,
/// closures, or functions exceeding codegen limits) are cleanly skipped rather
/// than failing the entire `.mir` file. Returns `Err` only if zero functions
/// could be imported.
pub fn parse_rustc_mir(text: &str) -> Result<MirModule, String> {
    let raw_fns = extract_functions(text);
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

    Ok(module)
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
}
