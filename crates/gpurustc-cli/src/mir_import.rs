//! Importer for real `rustc --emit=mir` text output into `gpurustc_ir::MirModule`.
//!
//! Supports integer/boolean arithmetic, checked overflow tuples (`AddWithOverflow`,
//! `SubWithOverflow`, `MulWithOverflow` + `_tmp.0` field extraction), comparisons,
//! `switchInt`, `goto`, `assert(... -> [success: bbX, ...])`, intra-module calls,
//! and `return;`.

use std::collections::HashMap;
use gpurustc_ir::{MirFuncHeader, MirInst, MirModule, MirOp};

#[derive(Debug)]
struct ParsedFnRaw {
    name: String,
    params: Vec<u32>, // local indices, e.g. [1, 2] for (_1: i64, _2: i64)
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

/// Extract all top-level `fn <name>(...) ... { ... }` blocks from `rustc --emit=mir` text.
fn extract_functions(text: &str) -> Result<Vec<ParsedFnRaw>, String> {
    let mut funcs = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut pos = 0usize;

    while pos < len {
        // Find next line start
        let line_start = pos;
        let mut line_end = pos;
        while line_end < len && bytes[line_end] != b'\n' {
            line_end += 1;
        }
        let line = &text[line_start..line_end];
        let trimmed = strip_line_comment(line).trim();

        // Check if this line starts a function header: `[pub ]fn <name>(...`
        let after_fn = if let Some(rest) = trimmed.strip_prefix("fn ") {
            Some(rest)
        } else if let Some(rest) = trimmed.strip_prefix("pub fn ") {
            Some(rest)
        } else if let Some(rest) = trimmed.strip_prefix("const fn ") {
            Some(rest)
        } else if let Some(rest) = trimmed.strip_prefix("pub const fn ") {
            Some(rest)
        } else {
            None
        };

        if let Some(rest) = after_fn {
            if let Some(lparen) = rest.find('(') {
                let raw_name = rest[..lparen].trim();
                // Skip generic/trait impl weirdness if name is empty
                if !raw_name.is_empty() {
                    // Find matching ')' and opening '{' starting from line_start
                    let mut cur = line_start;
                    let mut open_brace = None;
                    let mut in_str = false;
                    while cur < len {
                        let b = bytes[cur];
                        if in_str {
                            if b == b'\\' {
                                cur += 2;
                                continue;
                            }
                            if b == b'"' {
                                in_str = false;
                            }
                        } else if b == b'"' {
                            in_str = true;
                        } else if b == b'/' && cur + 1 < len && bytes[cur + 1] == b'/' {
                            while cur < len && bytes[cur] != b'\n' {
                                cur += 1;
                            }
                            continue;
                        } else if b == b'{' {
                            open_brace = Some(cur);
                            break;
                        }
                        cur += 1;
                    }

                    if let Some(brace_start) = open_brace {
                        let header = &text[line_start..brace_start];
                        let params = parse_fn_params(header)?;

                        // Match closing '}'
                        let mut depth = 0i32;
                        let mut j = brace_start;
                        let mut in_s = false;
                        let mut brace_end = None;
                        while j < len {
                            let b = bytes[j];
                            if in_s {
                                if b == b'\\' {
                                    j += 2;
                                    continue;
                                }
                                if b == b'"' {
                                    in_s = false;
                                }
                            } else if b == b'"' {
                                in_s = true;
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

                        let brace_end = brace_end.ok_or_else(|| {
                            format!("unclosed '{{' in MIR function '{raw_name}'")
                        })?;
                        let body = text[brace_start + 1..brace_end].to_string();
                        funcs.push(ParsedFnRaw {
                            name: raw_name.to_string(),
                            params,
                            body,
                        });
                        pos = brace_end + 1;
                        continue;
                    }
                }
            }
        }

        pos = if line_end < len { line_end + 1 } else { len };
    }

    Ok(funcs)
}

/// Parse parameter local numbers from `fn name(_1: i64, _2: i64) -> i64`.
fn parse_fn_params(header: &str) -> Result<Vec<u32>, String> {
    let lparen = header.find('(').ok_or("missing '(' in fn header")?;
    let rparen = header[lparen + 1..]
        .find(')')
        .map(|i| lparen + 1 + i)
        .ok_or("missing ')' in fn header")?;
    let inner = header[lparen + 1..rparen].trim();
    if inner.is_empty() {
        return Ok(Vec::new());
    }
    let mut params = Vec::new();
    for part in inner.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let colon = p.find(':').ok_or_else(|| format!("malformed MIR param '{p}'"))?;
        let lhs = p[..colon].trim();
        let idx = parse_local_index(lhs)
            .ok_or_else(|| format!("expected local `_N` in param '{p}'"))?;
        params.push(idx);
    }
    Ok(params)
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

/// Parse an integer/bool literal like `42_i64`, `-5_i64`, `0xff_u64`, `true`, `false`, `10`.
fn parse_mir_const(s: &str) -> Result<i64, String> {
    let s = s.trim();
    let s = s.strip_prefix("const ").unwrap_or(s).trim();
    if s == "true" {
        return Ok(1);
    }
    if s == "false" {
        return Ok(0);
    }
    // Strip type suffix like `_i64`, `_u64`, `_i32`, `_u32`, `_isize`, `_usize`, `_i8`, `_u8`, `_i16`, `_u16`, `_i128`, `_u128`
    let num_part = if let Some(idx) = s.rfind('_') {
        let suffix = &s[idx + 1..];
        if matches!(
            suffix,
            "i8" | "i16" | "i32" | "i64" | "i128" | "isize"
                | "u8" | "u16" | "u32" | "u64" | "u128" | "usize"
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
    } else if let Some(hex) = clean.strip_prefix("-0x").or_else(|| clean.strip_prefix("-0X")) {
        u64::from_str_radix(hex, 16)
            .map(|v| -(v as i64))
            .map_err(|e| format!("invalid hex MIR const '{s}': {e}"))
    } else if let Ok(v) = clean.parse::<i64>() {
        Ok(v)
    } else if let Ok(v) = clean.parse::<u64>() {
        Ok(v as i64)
    } else {
        Err(format!("unsupported MIR constant '{s}'"))
    }
}

/// Split top-level comma-separated arguments respecting `(...)`, `[...]`, `{...}`, and `"..."`.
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
                b'(' | b'[' | b'{' => depth += 1,
                b')' | b']' | b'}' => depth -= 1,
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

/// Extract the base local `_N` from a place expression such as:
/// `_7`, `(_10.0: i64)`, `_10.0`, `copy (_10.0: i64)`, `move _6`.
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
    // Strip type annotation `: i64`
    if let Some(colon) = t.find(':') {
        t = t[..colon].trim();
    }
    // Strip tuple field `.0` (or `.1`)
    if let Some(dot) = t.find('.') {
        t = t[..dot].trim();
    }
    parse_local_index(t)
}

struct FnLowerer<'a> {
    fn_index: &'a HashMap<String, usize>,
    local_to_reg: HashMap<u32, u16>,
    bool_locals: HashMap<u32, bool>,
    bb_to_label: HashMap<u32, u16>,
    next_reg: u16,
    next_label: u16,
    insts: Vec<MirInst>,
}

impl<'a> FnLowerer<'a> {
    fn new(fn_index: &'a HashMap<String, usize>) -> Self {
        Self {
            fn_index,
            local_to_reg: HashMap::new(),
            bool_locals: HashMap::new(),
            bb_to_label: HashMap::new(),
            next_reg: 0,
            next_label: 0,
            insts: Vec::new(),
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

    fn label_for_bb(&mut self, bb: u32) -> u16 {
        if let Some(&l) = self.bb_to_label.get(&bb) {
            return l;
        }
        let l = self.next_label;
        self.next_label = self.next_label.saturating_add(1);
        self.bb_to_label.insert(bb, l);
        l
    }

    /// Lower an operand (`const ...`, `copy _N`, `move _N`, `move (_N.0: i64)`, `_N`) into a register.
    fn lower_operand(&mut self, op_str: &str) -> Result<u16, String> {
        let t = op_str.trim();
        if t.starts_with("const ") {
            let val = parse_mir_const(t)?;
            let tmp = self.alloc_tmp();
            self.insts.push(MirInst::new(MirOp::ConstI64, tmp, 0, 0, val));
            return Ok(tmp);
        }
        if let Some(loc) = extract_place_local(t) {
            return Ok(self.reg_for_local(loc));
        }
        // Fallback: bare integer literal
        if let Ok(val) = parse_mir_const(t) {
            let tmp = self.alloc_tmp();
            self.insts.push(MirInst::new(MirOp::ConstI64, tmp, 0, 0, val));
            return Ok(tmp);
        }
        Err(format!("unsupported MIR operand '{t}'"))
    }

    fn lower_statement(&mut self, stmt: &str) -> Result<(), String> {
        let s = stmt.trim().trim_end_matches(';').trim();
        if s.is_empty()
            || s.starts_with("StorageLive(")
            || s.starts_with("StorageDead(")
            || s.starts_with("FakeRead(")
            || s.starts_with("AscribeUserType(")
            || s == "nop"
        {
            return Ok(());
        }

        // Terminator: return
        if s == "return" {
            let ret_reg = self.reg_for_local(0);
            self.insts.push(MirInst::new(MirOp::Ret, 0, ret_reg, 0, 0));
            return Ok(());
        }

        // Terminator: unreachable / resume
        if s == "unreachable" || s == "resume" {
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
            let lbl = self.label_for_bb(bb);
            self.insts.push(MirInst::new(MirOp::Jmp, 0, 0, 0, lbl as i64));
            return Ok(());
        }

        // Terminator: assert(...) -> [success: bbX, unwind ...]
        if s.starts_with("assert(") {
            if let Some(arrow) = s.rfind("->") {
                let rhs = s[arrow + 2..].trim();
                if let Some(succ_pos) = rhs.find("success:") {
                    let after = rhs[succ_pos + "success:".len()..].trim();
                    let bb_tok: String = after
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric())
                        .collect();
                    let bb = parse_bb_index(&bb_tok)
                        .ok_or_else(|| format!("invalid assert success bb '{bb_tok}' in '{s}'"))?;
                    let lbl = self.label_for_bb(bb);
                    self.insts.push(MirInst::new(MirOp::Jmp, 0, 0, 0, lbl as i64));
                    return Ok(());
                }
            }
            return Err(format!("could not find success target in assert '{s}'"));
        }

        // Terminator: switchInt(move _5) -> [0: bb5, otherwise: bb2]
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
                let z_lbl = self.label_for_bb(arms[0].1);
                self.insts
                    .push(MirInst::new(MirOp::BrIfZero, 0, discr_reg, 0, z_lbl as i64));
            } else {
                for (val, bb) in arms {
                    let lbl = self.label_for_bb(bb);
                    if val == 0 {
                        self.insts
                            .push(MirInst::new(MirOp::BrIfZero, 0, discr_reg, 0, lbl as i64));
                    } else {
                        let c_reg = self.alloc_tmp();
                        let ne_reg = self.alloc_tmp();
                        self.insts
                            .push(MirInst::new(MirOp::ConstI64, c_reg, 0, 0, val));
                        self.insts
                            .push(MirInst::new(MirOp::CmpNe, ne_reg, discr_reg, c_reg, 0));
                        self.insts
                            .push(MirInst::new(MirOp::BrIfZero, 0, ne_reg, 0, lbl as i64));
                    }
                }
            }

            if let Some(obb) = otherwise_bb {
                let o_lbl = self.label_for_bb(obb);
                self.insts
                    .push(MirInst::new(MirOp::Jmp, 0, 0, 0, o_lbl as i64));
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
                    let target_idx = *self
                        .fn_index
                        .get(callee)
                        .ok_or_else(|| format!("unknown MIR callee '{callee}'"))?;
                    let arg_regs: Vec<u16> = split_top_level_commas(args_inner)
                        .into_iter()
                        .map(|a| self.lower_operand(a))
                        .collect::<Result<Vec<_>, _>>()?;
                    for (idx, reg) in arg_regs.into_iter().enumerate() {
                        self.insts
                            .push(MirInst::new(MirOp::Arg, 0, reg, 0, idx as i64));
                    }
                    self.insts
                        .push(MirInst::new(MirOp::Call, dst_reg, 0, 0, target_idx as i64));

                    if let Some(ret_pos) = cont_part.find("return:") {
                        let after = cont_part[ret_pos + "return:".len()..].trim();
                        let bb_tok: String = after
                            .chars()
                            .take_while(|c| c.is_ascii_alphanumeric())
                            .collect();
                        let bb = parse_bb_index(&bb_tok).ok_or_else(|| {
                            format!("invalid call return bb '{bb_tok}' in '{s}'")
                        })?;
                        let lbl = self.label_for_bb(bb);
                        self.insts
                            .push(MirInst::new(MirOp::Jmp, 0, 0, 0, lbl as i64));
                    }
                    return Ok(());
                }
            }
        }

        // Const assignment: `_2 = const 0_i64`
        if rhs_str.starts_with("const ") {
            let val = parse_mir_const(rhs_str)?;
            self.insts
                .push(MirInst::new(MirOp::ConstI64, dst_reg, 0, 0, val));
            return Ok(());
        }

        // Cast: `move _1 as i64 (IntToInt)`
        if let Some(as_pos) = rhs_str.find(" as ") {
            let inner_op = rhs_str[..as_pos].trim();
            let src_reg = self.lower_operand(inner_op)?;
            self.insts
                .push(MirInst::new(MirOp::Copy, dst_reg, src_reg, 0, 0));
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
                        self.insts.push(MirInst::new(MirOp::Neg, dst_reg, a, 0, 0));
                        return Ok(());
                    }
                    "Not" if args.len() == 1 => {
                        let a = self.lower_operand(args[0])?;
                        if *self.bool_locals.get(&dst_local).unwrap_or(&false) {
                            let zero = self.alloc_tmp();
                            self.insts
                                .push(MirInst::new(MirOp::ConstI64, zero, 0, 0, 0));
                            self.insts
                                .push(MirInst::new(MirOp::CmpEq, dst_reg, a, zero, 0));
                        } else {
                            let neg1 = self.alloc_tmp();
                            self.insts
                                .push(MirInst::new(MirOp::ConstI64, neg1, 0, 0, -1));
                            self.insts
                                .push(MirInst::new(MirOp::BitXor, dst_reg, a, neg1, 0));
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
                            self.insts.push(MirInst::new(mir_op, dst_reg, a, b, 0));
                            return Ok(());
                        }
                    }
                }
            }
        }

        // Plain copy / move / tuple-field extraction: `copy _4`, `move (_10.0: i64)`, `_3`
        if let Some(src_local) = extract_place_local(rhs_str) {
            let src_reg = self.reg_for_local(src_local);
            self.insts
                .push(MirInst::new(MirOp::Copy, dst_reg, src_reg, 0, 0));
            return Ok(());
        }

        Err(format!("unsupported MIR assignment RHS '{rhs_str}' in '{s}'"))
    }
}

/// Parse real `rustc --emit=mir` text into a `gpurustc_ir::MirModule`.
pub fn parse_rustc_mir(text: &str) -> Result<MirModule, String> {
    let raw_fns = extract_functions(text)?;
    if raw_fns.is_empty() {
        return Err("no `fn` definitions found in MIR text".into());
    }

    let mut fn_index = HashMap::new();
    for (idx, f) in raw_fns.iter().enumerate() {
        fn_index.insert(f.name.clone(), idx);
    }

    let mut module = MirModule::default();

    for raw in &raw_fns {
        let mut lowerer = FnLowerer::new(&fn_index);

        // Pre-allocate return slot `_0` and parameter slots
        let _ = lowerer.reg_for_local(0);
        for (p_idx, &loc) in raw.params.iter().enumerate() {
            let reg = lowerer.reg_for_local(loc);
            lowerer
                .insts
                .push(MirInst::new(MirOp::Param, reg, 0, 0, p_idx as i64));
        }

        // Scan body line-by-line for local type declarations (`let [mut] _N: bool;`) and `bbN: { ... }` blocks
        let mut in_bb = false;
        let mut stmt_buf = String::new();

        for raw_line in raw.body.lines() {
            let line = strip_line_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }

            if !in_bb {
                // Record bool locals for `Not(...)` lowering
                if let Some(rest) = line
                    .strip_prefix("let mut ")
                    .or_else(|| line.strip_prefix("let "))
                {
                    if let Some(colon) = rest.find(':') {
                        let lhs = rest[..colon].trim();
                        let ty = rest[colon + 1..].trim().trim_end_matches(';').trim();
                        if let Some(loc) = parse_local_index(lhs) {
                            if ty == "bool" {
                                lowerer.bool_locals.insert(loc, true);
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
                    let lbl = lowerer.label_for_bb(bb);
                    lowerer
                        .insts
                        .push(MirInst::new(MirOp::Label, 0, 0, 0, lbl as i64));
                    in_bb = true;
                    stmt_buf.clear();
                }
            } else {
                if line == "}" {
                    if !stmt_buf.trim().is_empty() {
                        lowerer.lower_statement(&stmt_buf)?;
                        stmt_buf.clear();
                    }
                    in_bb = false;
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

        let inst_offset = module.insts.len() as u32;
        let inst_count = lowerer.insts.len() as u32;
        module.insts.extend(lowerer.insts);
        module.func_names.push(raw.name.clone());
        module.funcs.push(MirFuncHeader {
            inst_offset,
            inst_count,
            param_count: raw.params.len() as u16,
            reg_count: lowerer.next_reg.max(1),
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
}
