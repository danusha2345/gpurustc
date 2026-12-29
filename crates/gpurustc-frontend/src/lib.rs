//! Fast flat-array Rust frontend lowering directly into GPU-ready `MirModule`.
//!
//! Uses a 2-pass parallel architecture (`std::thread::scope`, zero external
//! dependencies):
//! - Pass 1 (linear over `toks`): scans top-level `fn name(...)` boundaries via
//!   brace depth (`{` = +1, `}` = -1) to record `(&str, start_tok, end_tok)`
//!   spans and build `func_indices` for forward calls and recursion.
//! - Pass 2: for modules with `>= 64` functions, partitions spans across
//!   `std::thread::available_parallelism()` worker threads that parse chunks
//!   independently into local `(Vec<String>, Vec<MirFuncHeader>, Vec<MirInst>)`
//!   buffers, then stitches them into the final flat `MirModule` in exact
//!   deterministic order (adjusting `inst_offset`). Modules with `< 64`
//!   functions take the zero-overhead single-threaded fast path.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use gpurustc_ir::{MirFuncHeader, MirInst, MirModule, MirOp, Token, TokenKind};

/// Minimum number of top-level functions required to engage multi-threaded parsing.
const PARALLEL_FN_THRESHOLD: usize = 64;

/// Maximum worker threads for parallel parsing (caps Windows thread-spawn & heap contention).
const MAX_PARSE_THREADS: usize = 12;

/// Fast non-cryptographic FxHash for identifier lookup tables (zero external deps).
#[derive(Default)]
struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517cc1b727220a95);
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        const K: u64 = 0x517cc1b727220a95;
        let mut h = self.0;
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            let v = u64::from_ne_bytes(c.try_into().unwrap());
            h = (h.rotate_left(5) ^ v).wrapping_mul(K);
        }
        for &b in chunks.remainder() {
            h = (h.rotate_left(5) ^ (b as u64)).wrapping_mul(K);
        }
        self.0 = h;
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

pub struct Parser<'a> {
    src: &'a [u8],
    toks: &'a [Token],
    pos: usize,
    func_indices: FastMap<&'a str, usize>,
}

/// Reusable per-thread / per-parser scratch state to avoid allocating a fresh
/// `HashMap` and `Vec` for every single function.
struct FnScratch<'a> {
    vars: Vec<(&'a str, u16)>,
    loop_stack: Vec<(i64, i64)>, // (continue_label, break_label)
    next_reg: u16,
    next_label: i64,
}

impl<'a> FnScratch<'a> {
    fn new() -> Self {
        Self {
            vars: Vec::with_capacity(16),
            loop_stack: Vec::with_capacity(4),
            next_reg: 0,
            next_label: 0,
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.vars.clear();
        self.loop_stack.clear();
        self.next_reg = 0;
        self.next_label = 0;
    }

    #[inline]
    fn get_var(&self, name: &str) -> Option<u16> {
        for &(k, v) in self.vars.iter().rev() {
            if k == name {
                return Some(v);
            }
        }
        None
    }

    #[inline]
    fn set_var(&mut self, name: &'a str, reg: u16) -> Option<u16> {
        for (k, v) in self.vars.iter_mut().rev() {
            if *k == name {
                let old = *v;
                *v = reg;
                return Some(old);
            }
        }
        self.vars.push((name, reg));
        None
    }

    #[inline]
    fn remove_var(&mut self, name: &str) {
        if let Some(pos) = self.vars.iter().rposition(|&(k, _)| k == name) {
            self.vars.swap_remove(pos);
        }
    }

    #[inline]
    fn alloc_reg(&mut self) -> Result<u16, String> {
        let r = self.next_reg;
        if r >= 255 {
            return Err("function exceeded 255 virtual registers".into());
        }
        self.next_reg += 1;
        Ok(r)
    }

    #[inline]
    fn alloc_label(&mut self) -> i64 {
        let l = self.next_label;
        self.next_label += 1;
        l
    }

    #[inline]
    fn emit(insts: &mut Vec<MirInst>, op: MirOp, dst: u16, lhs: u16, rhs: u16, imm: i64) {
        insts.push(MirInst::new(op, dst, lhs, rhs, imm));
    }
}

/// Bounded slice parser that borrows an immutable `func_indices` map, allowing
/// lock-free parallel parsing across worker threads via `std::thread::scope`.
struct SliceParser<'a, 'm> {
    src: &'a [u8],
    toks: &'a [Token],
    pos: usize,
    end: usize,
    func_indices: &'m FastMap<&'a str, usize>,
}

impl<'a, 'm> SliceParser<'a, 'm> {
    #[inline]
    fn new(
        src: &'a [u8],
        toks: &'a [Token],
        pos: usize,
        end: usize,
        func_indices: &'m FastMap<&'a str, usize>,
    ) -> Self {
        Self {
            src,
            toks,
            pos,
            end,
            func_indices,
        }
    }

    #[inline]
    fn peek(&self) -> Token {
        if self.pos < self.end {
            self.toks[self.pos]
        } else {
            Token {
                kind: TokenKind::Eof as u16,
                flags: 0,
                start: self.src.len() as u32,
                len: 0,
            }
        }
    }

    #[inline]
    fn peek_kind(&self) -> u16 {
        if self.pos < self.end {
            self.toks[self.pos].kind
        } else {
            TokenKind::Eof as u16
        }
    }

    #[inline]
    fn peek_kind_at(&self, delta: usize) -> u16 {
        let idx = self.pos + delta;
        if idx < self.end {
            self.toks[idx].kind
        } else {
            TokenKind::Eof as u16
        }
    }

    #[inline]
    fn bump(&mut self) -> Token {
        let t = self.peek();
        if self.pos < self.end {
            self.pos += 1;
        }
        t
    }

    #[inline]
    fn expect(&mut self, k: TokenKind) -> Result<Token, String> {
        let t = self.bump();
        if t.kind == k as u16 {
            Ok(t)
        } else {
            Err(format!(
                "expected {:?}, got kind={} ('{}') at byte {}",
                k,
                t.kind,
                t.slice(self.src),
                t.start
            ))
        }
    }

    #[inline]
    fn eat(&mut self, k: TokenKind) -> bool {
        if self.peek_kind() == k as u16 {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn skip_type(&mut self) {
        // Skip pointer/reference prefixes (*mut, *const, &mut, &)
        loop {
            let k = self.peek_kind();
            if k == TokenKind::Star as u16 || k == TokenKind::Amp as u16 {
                self.bump();
                if self.peek_kind() == TokenKind::KwMut as u16 {
                    self.bump();
                } else if self.peek_kind() == TokenKind::Ident as u16
                    && self.peek().slice(self.src) == "const"
                {
                    self.bump();
                }
            } else {
                break;
            }
        }
        if self.eat(TokenKind::LBracket) {
            // Skip slice/array type [T] or [T; N]
            let mut depth = 1u32;
            while depth > 0 && self.peek_kind() != TokenKind::Eof as u16 {
                let k = self.bump().kind;
                if k == TokenKind::LBracket as u16 {
                    depth += 1;
                } else if k == TokenKind::RBracket as u16 {
                    depth -= 1;
                }
            }
        } else if self.peek_kind() != TokenKind::Eof as u16 {
            // Base type token (i64, u64, i32, bool, Ident)
            self.bump();
        }
    }

    #[inline]
    fn skip_type_ann(&mut self) {
        if self.eat(TokenKind::Colon) {
            self.skip_type();
        }
    }

    fn parse_single_fn(
        &mut self,
        fb: &mut FnScratch<'a>,
        names: &mut Vec<String>,
        funcs: &mut Vec<MirFuncHeader>,
        insts: &mut Vec<MirInst>,
    ) -> Result<(), String> {
        let _ = self.eat(TokenKind::KwPub);
        self.expect(TokenKind::KwFn)?;
        let name_tok = self.expect(TokenKind::Ident)?;
        let name = name_tok.slice(self.src).to_string();
        self.expect(TokenKind::LParen)?;

        fb.reset();
        let inst_offset = insts.len() as u32;
        let mut param_count = 0u16;
        while self.peek_kind() != TokenKind::RParen as u16
            && self.peek_kind() != TokenKind::Eof as u16
        {
            let _ = self.eat(TokenKind::KwMut);
            let pname = self.expect(TokenKind::Ident)?.slice(self.src);
            self.skip_type_ann();
            let reg = fb.alloc_reg()?;
            fb.set_var(pname, reg);
            FnScratch::emit(insts, MirOp::Param, reg, 0, 0, param_count as i64);
            param_count += 1;
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        self.expect(TokenKind::RParen)?;
        if self.eat(TokenKind::Arrow) {
            self.skip_type();
        }
        self.parse_block(fb, insts)?;

        // Ensure function ends with a Ret
        let fn_has_ret = insts.len() > inst_offset as usize
            && insts.last().map(|i| i.op) == Some(MirOp::Ret as u16);
        if !fn_has_ret {
            let z = fb.alloc_reg()?;
            FnScratch::emit(insts, MirOp::ConstI64, z, 0, 0, 0);
            FnScratch::emit(insts, MirOp::Ret, 0, z, 0, 0);
        }

        let inst_count = insts.len() as u32 - inst_offset;
        names.push(name);
        funcs.push(MirFuncHeader {
            inst_offset,
            inst_count,
            param_count,
            reg_count: fb.next_reg,
            flags: 0,
        });
        Ok(())
    }

    fn parse_block(&mut self, fb: &mut FnScratch<'a>, insts: &mut Vec<MirInst>) -> Result<(), String> {
        self.expect(TokenKind::LBrace)?;
        while self.peek_kind() != TokenKind::RBrace as u16
            && self.peek_kind() != TokenKind::Eof as u16
        {
            self.parse_stmt(fb, insts)?;
        }
        self.expect(TokenKind::RBrace)?;
        Ok(())
    }

    fn parse_stmt(&mut self, fb: &mut FnScratch<'a>, insts: &mut Vec<MirInst>) -> Result<(), String> {
        let k = self.peek_kind();
        if k == TokenKind::KwLet as u16 {
            self.bump();
            let _ = self.eat(TokenKind::KwMut);
            let vname = self.expect(TokenKind::Ident)?.slice(self.src);
            self.skip_type_ann();
            self.expect(TokenKind::Eq)?;
            let val = self.parse_expr(fb, insts)?;
            self.expect(TokenKind::Semi)?;
            let dst = fb.alloc_reg()?;
            FnScratch::emit(insts, MirOp::Copy, dst, val, 0, 0);
            fb.set_var(vname, dst);
            return Ok(());
        }
        if k == TokenKind::KwReturn as u16 {
            self.bump();
            let val = self.parse_expr(fb, insts)?;
            let _ = self.eat(TokenKind::Semi);
            FnScratch::emit(insts, MirOp::Ret, 0, val, 0, 0);
            return Ok(());
        }
        if k == TokenKind::KwIf as u16 {
            self.bump();
            let cond = self.parse_expr(fb, insts)?;
            let lbl_else = fb.alloc_label();
            let lbl_end = fb.alloc_label();
            FnScratch::emit(insts, MirOp::BrIfZero, 0, cond, 0, lbl_else);
            self.parse_block(fb, insts)?;
            if self.eat(TokenKind::KwElse) {
                FnScratch::emit(insts, MirOp::Jmp, 0, 0, 0, lbl_end);
                FnScratch::emit(insts, MirOp::Label, 0, 0, 0, lbl_else);
                if self.peek_kind() == TokenKind::KwIf as u16 {
                    self.parse_stmt(fb, insts)?;
                } else {
                    self.parse_block(fb, insts)?;
                }
                FnScratch::emit(insts, MirOp::Label, 0, 0, 0, lbl_end);
            } else {
                FnScratch::emit(insts, MirOp::Label, 0, 0, 0, lbl_else);
            }
            return Ok(());
        }
        if k == TokenKind::KwWhile as u16 {
            self.bump();
            let lbl_head = fb.alloc_label();
            let lbl_exit = fb.alloc_label();
            FnScratch::emit(insts, MirOp::Label, 0, 0, 0, lbl_head);
            let cond = self.parse_expr(fb, insts)?;
            FnScratch::emit(insts, MirOp::BrIfZero, 0, cond, 0, lbl_exit);
            fb.loop_stack.push((lbl_head, lbl_exit));
            self.parse_block(fb, insts)?;
            fb.loop_stack.pop();
            FnScratch::emit(insts, MirOp::Jmp, 0, 0, 0, lbl_head);
            FnScratch::emit(insts, MirOp::Label, 0, 0, 0, lbl_exit);
            return Ok(());
        }
        if k == TokenKind::KwLoop as u16 {
            self.bump();
            let lbl_head = fb.alloc_label();
            let lbl_exit = fb.alloc_label();
            FnScratch::emit(insts, MirOp::Label, 0, 0, 0, lbl_head);
            fb.loop_stack.push((lbl_head, lbl_exit));
            self.parse_block(fb, insts)?;
            fb.loop_stack.pop();
            FnScratch::emit(insts, MirOp::Jmp, 0, 0, 0, lbl_head);
            FnScratch::emit(insts, MirOp::Label, 0, 0, 0, lbl_exit);
            return Ok(());
        }
        if k == TokenKind::KwBreak as u16 {
            self.bump();
            let _ = self.eat(TokenKind::Semi);
            let (_, lbl_exit) = *fb
                .loop_stack
                .last()
                .ok_or_else(|| "'break' outside of loop".to_string())?;
            FnScratch::emit(insts, MirOp::Jmp, 0, 0, 0, lbl_exit);
            return Ok(());
        }
        if k == TokenKind::KwContinue as u16 {
            self.bump();
            let _ = self.eat(TokenKind::Semi);
            let (lbl_cont, _) = *fb
                .loop_stack
                .last()
                .ok_or_else(|| "'continue' outside of loop".to_string())?;
            FnScratch::emit(insts, MirOp::Jmp, 0, 0, 0, lbl_cont);
            return Ok(());
        }
        // `for i in a..b { ... }` (note: `for` and `in` lex as Ident, `..` as two Unknown `.`)
        if k == TokenKind::Ident as u16 && self.peek().slice(self.src) == "for" {
            self.bump();
            let var_name = self.expect(TokenKind::Ident)?.slice(self.src);
            let in_tok = self.expect(TokenKind::Ident)?;
            if in_tok.slice(self.src) != "in" {
                return Err(format!(
                    "expected 'in' after for variable, got '{}' at byte {}",
                    in_tok.slice(self.src),
                    in_tok.start
                ));
            }
            let start_reg = self.parse_expr(fb, insts)?;
            // Expect `..` (two `.` tokens)
            for _ in 0..2 {
                let dot = self.bump();
                if dot.slice(self.src) != "." {
                    return Err(format!(
                        "expected '..' range in for loop, got '{}' at byte {}",
                        dot.slice(self.src),
                        dot.start
                    ));
                }
            }
            let inclusive = self.eat(TokenKind::Eq);
            let end_reg = self.parse_expr(fb, insts)?;

            let iter_reg = fb.alloc_reg()?;
            FnScratch::emit(insts, MirOp::Copy, iter_reg, start_reg, 0, 0);
            let end_copy = fb.alloc_reg()?;
            FnScratch::emit(insts, MirOp::Copy, end_copy, end_reg, 0, 0);
            let one_reg = fb.alloc_reg()?;
            FnScratch::emit(insts, MirOp::ConstI64, one_reg, 0, 0, 1);

            let prev_binding = fb.set_var(var_name, iter_reg);
            let lbl_head = fb.alloc_label();
            let lbl_cont = fb.alloc_label();
            let lbl_exit = fb.alloc_label();

            FnScratch::emit(insts, MirOp::Label, 0, 0, 0, lbl_head);
            let cmp_reg = fb.alloc_reg()?;
            FnScratch::emit(
                insts,
                if inclusive { MirOp::CmpLe } else { MirOp::CmpLt },
                cmp_reg,
                iter_reg,
                end_copy,
                0,
            );
            FnScratch::emit(insts, MirOp::BrIfZero, 0, cmp_reg, 0, lbl_exit);

            fb.loop_stack.push((lbl_cont, lbl_exit));
            self.parse_block(fb, insts)?;
            fb.loop_stack.pop();

            FnScratch::emit(insts, MirOp::Label, 0, 0, 0, lbl_cont);
            FnScratch::emit(insts, MirOp::Add, iter_reg, iter_reg, one_reg, 0);
            FnScratch::emit(insts, MirOp::Jmp, 0, 0, 0, lbl_head);
            FnScratch::emit(insts, MirOp::Label, 0, 0, 0, lbl_exit);

            if let Some(old) = prev_binding {
                fb.set_var(var_name, old);
            } else {
                fb.remove_var(var_name);
            }
            return Ok(());
        }
        // Assignment: ident (= | += | -= | ^= | &= | |= | *= | /= | %= | <<= | >>=) expr ;
        if k == TokenKind::Ident as u16 {
            let next_k = self.peek_kind_at(1);
            if next_k == TokenKind::Eq as u16
                || next_k == TokenKind::PlusEq as u16
                || next_k == TokenKind::MinusEq as u16
            {
                let vname = self.bump().slice(self.src);
                let op_tok = self.bump().kind;
                let rhs = self.parse_expr(fb, insts)?;
                self.expect(TokenKind::Semi)?;
                let dst = fb
                    .get_var(vname)
                    .ok_or_else(|| format!("undefined variable '{vname}'"))?;
                if op_tok == TokenKind::Eq as u16 {
                    FnScratch::emit(insts, MirOp::Copy, dst, rhs, 0, 0);
                } else if op_tok == TokenKind::PlusEq as u16 {
                    FnScratch::emit(insts, MirOp::Add, dst, dst, rhs, 0);
                } else {
                    FnScratch::emit(insts, MirOp::Sub, dst, dst, rhs, 0);
                }
                return Ok(());
            }
            let next2_k = self.peek_kind_at(2);
            if next2_k == TokenKind::Eq as u16 {
                let compound_op = match next_k {
                    x if x == TokenKind::Caret as u16 => Some(MirOp::BitXor),
                    x if x == TokenKind::Amp as u16 => Some(MirOp::BitAnd),
                    x if x == TokenKind::Pipe as u16 => Some(MirOp::BitOr),
                    x if x == TokenKind::Star as u16 => Some(MirOp::Mul),
                    x if x == TokenKind::Slash as u16 => Some(MirOp::Div),
                    x if x == TokenKind::Percent as u16 => Some(MirOp::Rem),
                    x if x == TokenKind::Shl as u16 => Some(MirOp::Shl),
                    x if x == TokenKind::Shr as u16 => Some(MirOp::Shr),
                    _ => None,
                };
                if let Some(mir_op) = compound_op {
                    let vname = self.bump().slice(self.src);
                    self.bump(); // operator
                    self.bump(); // '='
                    let rhs = self.parse_expr(fb, insts)?;
                    self.expect(TokenKind::Semi)?;
                    let dst = fb
                        .get_var(vname)
                        .ok_or_else(|| format!("undefined variable '{vname}'"))?;
                    FnScratch::emit(insts, mir_op, dst, dst, rhs, 0);
                    return Ok(());
                }
            }
        }
        // Expression statement (or implicit return expression before `}`)
        let val = self.parse_expr(fb, insts)?;
        if self.eat(TokenKind::Semi) {
            Ok(())
        } else if self.peek_kind() == TokenKind::RBrace as u16 {
            FnScratch::emit(insts, MirOp::Ret, 0, val, 0, 0);
            Ok(())
        } else {
            Err(format!("expected ';' or '}}' at byte {}", self.peek().start))
        }
    }

    #[inline]
    fn parse_expr(&mut self, fb: &mut FnScratch<'a>, insts: &mut Vec<MirInst>) -> Result<u16, String> {
        self.parse_bitor(fb, insts)
    }

    fn parse_bitor(&mut self, fb: &mut FnScratch<'a>, insts: &mut Vec<MirInst>) -> Result<u16, String> {
        let mut lhs = self.parse_bitxor(fb, insts)?;
        while self.eat(TokenKind::Pipe) {
            let rhs = self.parse_bitxor(fb, insts)?;
            let dst = fb.alloc_reg()?;
            FnScratch::emit(insts, MirOp::BitOr, dst, lhs, rhs, 0);
            lhs = dst;
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self, fb: &mut FnScratch<'a>, insts: &mut Vec<MirInst>) -> Result<u16, String> {
        let mut lhs = self.parse_bitand(fb, insts)?;
        while self.eat(TokenKind::Caret) {
            let rhs = self.parse_bitand(fb, insts)?;
            let dst = fb.alloc_reg()?;
            FnScratch::emit(insts, MirOp::BitXor, dst, lhs, rhs, 0);
            lhs = dst;
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self, fb: &mut FnScratch<'a>, insts: &mut Vec<MirInst>) -> Result<u16, String> {
        let mut lhs = self.parse_cmp(fb, insts)?;
        while self.eat(TokenKind::Amp) {
            let rhs = self.parse_cmp(fb, insts)?;
            let dst = fb.alloc_reg()?;
            FnScratch::emit(insts, MirOp::BitAnd, dst, lhs, rhs, 0);
            lhs = dst;
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self, fb: &mut FnScratch<'a>, insts: &mut Vec<MirInst>) -> Result<u16, String> {
        let mut lhs = self.parse_shift(fb, insts)?;
        loop {
            let op = match self.peek_kind() {
                k if k == TokenKind::EqEq as u16 => MirOp::CmpEq,
                k if k == TokenKind::Ne as u16 => MirOp::CmpNe,
                k if k == TokenKind::Lt as u16 => MirOp::CmpLt,
                k if k == TokenKind::Le as u16 => MirOp::CmpLe,
                k if k == TokenKind::Gt as u16 => MirOp::CmpGt,
                k if k == TokenKind::Ge as u16 => MirOp::CmpGe,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_shift(fb, insts)?;
            let dst = fb.alloc_reg()?;
            FnScratch::emit(insts, op, dst, lhs, rhs, 0);
            lhs = dst;
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self, fb: &mut FnScratch<'a>, insts: &mut Vec<MirInst>) -> Result<u16, String> {
        let mut lhs = self.parse_add(fb, insts)?;
        loop {
            let op = if self.eat(TokenKind::Shl) {
                MirOp::Shl
            } else if self.eat(TokenKind::Shr) {
                MirOp::Shr
            } else {
                break;
            };
            let rhs = self.parse_add(fb, insts)?;
            let dst = fb.alloc_reg()?;
            FnScratch::emit(insts, op, dst, lhs, rhs, 0);
            lhs = dst;
        }
        Ok(lhs)
    }

    fn parse_add(&mut self, fb: &mut FnScratch<'a>, insts: &mut Vec<MirInst>) -> Result<u16, String> {
        let mut lhs = self.parse_mul(fb, insts)?;
        loop {
            let op = if self.eat(TokenKind::Plus) {
                MirOp::Add
            } else if self.eat(TokenKind::Minus) {
                MirOp::Sub
            } else {
                break;
            };
            let rhs = self.parse_mul(fb, insts)?;
            let dst = fb.alloc_reg()?;
            FnScratch::emit(insts, op, dst, lhs, rhs, 0);
            lhs = dst;
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self, fb: &mut FnScratch<'a>, insts: &mut Vec<MirInst>) -> Result<u16, String> {
        let mut lhs = self.parse_unary(fb, insts)?;
        loop {
            let op = if self.eat(TokenKind::Star) {
                MirOp::Mul
            } else if self.eat(TokenKind::Slash) {
                MirOp::Div
            } else if self.eat(TokenKind::Percent) {
                MirOp::Rem
            } else {
                break;
            };
            let rhs = self.parse_unary(fb, insts)?;
            let dst = fb.alloc_reg()?;
            FnScratch::emit(insts, op, dst, lhs, rhs, 0);
            lhs = dst;
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self, fb: &mut FnScratch<'a>, insts: &mut Vec<MirInst>) -> Result<u16, String> {
        if self.eat(TokenKind::Minus) {
            let v = self.parse_unary(fb, insts)?;
            let dst = fb.alloc_reg()?;
            FnScratch::emit(insts, MirOp::Neg, dst, v, 0, 0);
            return Ok(dst);
        }
        self.parse_primary(fb, insts)
    }

    fn parse_call(
        &mut self,
        fb: &mut FnScratch<'a>,
        insts: &mut Vec<MirInst>,
        callee: &'a str,
    ) -> Result<u16, String> {
        self.expect(TokenKind::LParen)?;
        let mut arg_regs = [0u16; 4];
        let mut arg_len = 0usize;
        while self.peek_kind() != TokenKind::RParen as u16
            && self.peek_kind() != TokenKind::Eof as u16
        {
            let r = self.parse_expr(fb, insts)?;
            if arg_len >= 4 {
                return Err(format!(
                    "call to '{callee}' has more than 4 register args"
                ));
            }
            arg_regs[arg_len] = r;
            arg_len += 1;
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        self.expect(TokenKind::RParen)?;

        // Built-in pointer intrinsics
        if callee == "ptr_read" {
            if arg_len != 2 {
                return Err(format!("ptr_read expects 2 args, got {}", arg_len));
            }
            let dst = fb.alloc_reg()?;
            FnScratch::emit(insts, MirOp::Load64, dst, arg_regs[0], arg_regs[1], 0);
            return Ok(dst);
        }
        if callee == "ptr_write" {
            if arg_len != 3 {
                return Err(format!("ptr_write expects 3 args, got {}", arg_len));
            }
            FnScratch::emit(insts, MirOp::Store64, arg_regs[2], arg_regs[0], arg_regs[1], 0);
            return Ok(arg_regs[2]);
        }

        let target_idx = *self
            .func_indices
            .get(callee)
            .ok_or_else(|| format!("undefined function '{callee}'"))?;
        for (i, &r) in arg_regs[..arg_len].iter().enumerate() {
            FnScratch::emit(insts, MirOp::Arg, 0, r, 0, i as i64);
        }
        let dst = fb.alloc_reg()?;
        FnScratch::emit(insts, MirOp::Call, dst, 0, 0, target_idx as i64);
        Ok(dst)
    }

    fn parse_primary(&mut self, fb: &mut FnScratch<'a>, insts: &mut Vec<MirInst>) -> Result<u16, String> {
        let t = self.bump();
        if t.kind == TokenKind::IntLit as u16 {
            let raw = t.slice(self.src);
            let cleaned_owned;
            let s = if raw.contains('_') {
                cleaned_owned = raw.replace('_', "");
                cleaned_owned.as_str()
            } else {
                raw
            };
            let s = s
                .strip_suffix("i64")
                .or_else(|| s.strip_suffix("u64"))
                .or_else(|| s.strip_suffix("i32"))
                .or_else(|| s.strip_suffix("u32"))
                .or_else(|| s.strip_suffix("usize"))
                .or_else(|| s.strip_suffix("isize"))
                .unwrap_or(s);
            let val = if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
                u64::from_str_radix(hex, 16).map(|u| u as i64)
            } else {
                s.parse::<i64>()
                    .or_else(|_| s.parse::<u64>().map(|u| u as i64))
            }
            .map_err(|e| format!("bad int '{}': {e}", raw))?;
            let dst = fb.alloc_reg()?;
            FnScratch::emit(insts, MirOp::ConstI64, dst, 0, 0, val);
            return Ok(dst);
        }
        if t.kind == TokenKind::KwTrue as u16 || t.kind == TokenKind::KwFalse as u16 {
            let dst = fb.alloc_reg()?;
            FnScratch::emit(
                insts,
                MirOp::ConstI64,
                dst,
                0,
                0,
                if t.kind == TokenKind::KwTrue as u16 { 1 } else { 0 },
            );
            return Ok(dst);
        }
        if t.kind == TokenKind::Ident as u16 {
            let name = t.slice(self.src);
            if self.peek_kind() == TokenKind::LParen as u16 {
                return self.parse_call(fb, insts, name);
            }
            return fb
                .get_var(name)
                .ok_or_else(|| format!("undefined variable '{name}'"));
        }
        if t.kind == TokenKind::LParen as u16 {
            let v = self.parse_expr(fb, insts)?;
            self.expect(TokenKind::RParen)?;
            return Ok(v);
        }
        Err(format!(
            "unexpected token '{}' (kind={}) at byte {}",
            t.slice(self.src),
            t.kind,
            t.start
        ))
    }
}

struct ChunkOutput {
    func_names: Vec<String>,
    funcs: Vec<MirFuncHeader>,
    insts: Vec<MirInst>,
}

fn parse_fn_chunk<'a>(
    src: &'a [u8],
    toks: &'a [Token],
    func_indices: &FastMap<&'a str, usize>,
    spans: &[(&'a str, usize, usize)],
) -> Result<ChunkOutput, String> {
    let mut func_names = Vec::with_capacity(spans.len());
    let mut funcs = Vec::with_capacity(spans.len());
    let mut insts = Vec::with_capacity(spans.len() * 24);
    let mut scratch = FnScratch::new();

    for &(_name, start_tok, end_tok) in spans {
        let mut p = SliceParser::new(src, toks, start_tok, end_tok, func_indices);
        p.parse_single_fn(&mut scratch, &mut func_names, &mut funcs, &mut insts)?;
    }

    Ok(ChunkOutput {
        func_names,
        funcs,
        insts,
    })
}

impl<'a> Parser<'a> {
    pub fn new(src: &'a [u8], toks: &'a [Token]) -> Self {
        Self {
            src,
            toks,
            pos: 0,
            func_indices: FastMap::default(),
        }
    }

    /// Pass 1: linear scan over `toks` using brace depth (`{` = +1, `}` = -1)
    /// to record top-level `(fn_name, start_tok, end_tok)` boundaries and build
    /// `func_indices` for forward calls and recursion.
    fn scan_function_spans(&mut self) -> (Vec<(&'a str, usize, usize)>, bool) {
        self.func_indices.clear();
        let n = self.toks.len();
        let est_fns = (n / 24).max(16);
        self.func_indices.reserve(est_fns);
        let mut fn_spans: Vec<(&'a str, usize, usize)> = Vec::with_capacity(est_fns);

        let mut depth = 0i32;
        let mut i = self.pos;
        let mut current_fn: Option<(&'a str, usize)> = None;
        let mut clean = true;
        let mut expected_next_start = self.pos;

        while i < n {
            let k = self.toks[i].kind;
            if k == TokenKind::Eof as u16 {
                break;
            }
            if k == TokenKind::LBrace as u16 {
                depth += 1;
            } else if k == TokenKind::RBrace as u16 {
                depth -= 1;
                if depth == 0 {
                    if let Some((name, start_tok)) = current_fn.take() {
                        let end_tok = i + 1;
                        if start_tok != expected_next_start {
                            clean = false;
                        }
                        expected_next_start = end_tok;
                        fn_spans.push((name, start_tok, end_tok));
                    } else {
                        clean = false;
                    }
                } else if depth < 0 {
                    clean = false;
                }
            } else if depth == 0 && k == TokenKind::KwFn as u16 && current_fn.is_none() {
                let start_tok = if i > self.pos
                    && self.toks[i - 1].kind == TokenKind::KwPub as u16
                {
                    i - 1
                } else {
                    i
                };
                if let Some(name_tok) = self.toks.get(i + 1) {
                    if name_tok.kind == TokenKind::Ident as u16 {
                        let name = name_tok.slice(self.src);
                        self.func_indices.insert(name, fn_spans.len());
                        current_fn = Some((name, start_tok));
                    } else {
                        clean = false;
                    }
                } else {
                    clean = false;
                }
            }
            i += 1;
        }

        if depth != 0 || current_fn.is_some() || expected_next_start != i {
            clean = false;
        }

        (fn_spans, clean)
    }

    pub fn parse_module(&mut self) -> Result<MirModule, String> {
        let (fn_spans, clean) = self.scan_function_spans();

        // Pass 2 (parallel): when >= 64 cleanly delimited functions, split across
        // available CPU cores using `std::thread::scope` and stitch deterministically.
        if clean && fn_spans.len() >= PARALLEL_FN_THRESHOLD {
            let num_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(MAX_PARSE_THREADS)
                .min(fn_spans.len() / 16)
                .max(1);

            if num_threads > 1 {
                let chunk_size = fn_spans.len().div_ceil(num_threads);
                let src = self.src;
                let toks = self.toks;
                let func_indices = &self.func_indices;

                let chunk_outputs: Result<Vec<ChunkOutput>, String> = std::thread::scope(|s| {
                    let mut chunks_iter = fn_spans.chunks(chunk_size);
                    let first_chunk = chunks_iter.next().unwrap_or(&[]);
                    let mut handles = Vec::with_capacity(num_threads.saturating_sub(1));
                    for chunk in chunks_iter {
                        handles.push(s.spawn(move || {
                            parse_fn_chunk(src, toks, func_indices, chunk)
                        }));
                    }
                    // Main thread parses the first chunk instead of sitting idle.
                    let first_out = parse_fn_chunk(src, toks, func_indices, first_chunk)?;
                    let mut out = Vec::with_capacity(handles.len() + 1);
                    out.push(first_out);
                    for h in handles {
                        let res = h
                            .join()
                            .map_err(|_| "parser worker thread panicked".to_string())??;
                        out.push(res);
                    }
                    Ok(out)
                });
                let chunk_outputs = chunk_outputs?;

                let total_fns = fn_spans.len();
                let total_insts: usize = chunk_outputs.iter().map(|c| c.insts.len()).sum();
                let mut module = MirModule {
                    func_names: Vec::with_capacity(total_fns),
                    funcs: Vec::with_capacity(total_fns),
                    insts: Vec::with_capacity(total_insts),
                };

                for chunk in chunk_outputs {
                    let base_offset = module.insts.len() as u32;
                    for mut hdr in chunk.funcs {
                        hdr.inst_offset += base_offset;
                        module.funcs.push(hdr);
                    }
                    module.func_names.extend(chunk.func_names);
                    module.insts.extend(chunk.insts);
                }

                self.pos = self.toks.len();
                return Ok(module);
            }
        }

        // Single-threaded fast path (< 64 functions, 1 core, or malformed input).
        let expected_fns = self.func_indices.len();
        let mut module = MirModule {
            func_names: Vec::with_capacity(expected_fns),
            funcs: Vec::with_capacity(expected_fns),
            insts: Vec::with_capacity(expected_fns * 24),
        };
        let mut scratch = FnScratch::new();
        let mut p = SliceParser::new(
            self.src,
            self.toks,
            self.pos,
            self.toks.len(),
            &self.func_indices,
        );
        while p.peek_kind() != TokenKind::Eof as u16 {
            p.parse_single_fn(
                &mut scratch,
                &mut module.func_names,
                &mut module.funcs,
                &mut module.insts,
            )?;
        }
        self.pos = p.pos;
        Ok(module)
    }
}

/// Convenience: lex and parse a Rust source buffer into a flat GPU-ready `MirModule`.
pub fn parse_rust_to_mir(src: &[u8]) -> Result<MirModule, String> {
    let (_states, toks) = gpurustc_lexer::lex_rust(src);
    Parser::new(src, &toks).parse_module()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_forward_calls_recursion_loops_and_ptr_intrinsics() {
        let src = br#"
            pub fn entry(buf: i64, n: i64) -> i64 {
                let mut acc = 0;
                for i in 0..n {
                    let v = ptr_read(buf, i);
                    ptr_write(buf, i, v + 1);
                    acc += v;
                }
                let mut k = 0;
                loop {
                    k += 1;
                    if k == 2 { continue; }
                    if k >= 5 { break; }
                }
                return acc + fib_rec(k);
            }

            pub fn fib_rec(n: i64) -> i64 {
                if n <= 1 { return n; }
                return fib_rec(n - 1) + fib_rec(n - 2);
            }
        "#;
        let m = parse_rust_to_mir(src).expect("parse failed");
        assert_eq!(m.func_names, vec!["entry", "fib_rec"]);
        assert!(m.insts.iter().any(|i| i.op == MirOp::Load64 as u16));
        assert!(m.insts.iter().any(|i| i.op == MirOp::Store64 as u16));
        assert!(m.insts.iter().any(|i| i.op == MirOp::Arg as u16));
        assert!(m.insts.iter().any(|i| i.op == MirOp::Call as u16 && i.imm == 1));
    }

    #[test]
    fn parallel_parse_matches_sequential_byte_for_byte() {
        // Generate 256 functions with cross-chunk forward calls and recursion.
        let n = 256usize;
        let mut src = String::with_capacity(n * 128);
        for i in 0..n {
            let next = (i + 1) % n;
            src.push_str(&format!(
                "pub fn f_{i}(a: i64, b: i64) -> i64 {{\n\
                 \tlet mut x = a * 3 + b;\n\
                 \tif x > 100 {{ return f_{next}(x - 1, b); }}\n\
                 \treturn x + {i};\n\
                 }}\n"
            ));
        }
        let bytes = src.as_bytes();
        let (_states, toks) = gpurustc_lexer::lex_rust(bytes);

        let par = Parser::new(bytes, &toks).parse_module().expect("parallel parse failed");

        // Compare against explicit single-threaded chunk parse.
        let mut seq_parser = Parser::new(bytes, &toks);
        let (spans, clean) = seq_parser.scan_function_spans();
        assert!(clean);
        assert_eq!(spans.len(), n);
        let seq = parse_fn_chunk(bytes, &toks, &seq_parser.func_indices, &spans)
            .expect("sequential parse failed");

        assert_eq!(par.func_names, seq.func_names);
        assert_eq!(par.funcs, seq.funcs);
        assert_eq!(par.insts, seq.insts);
    }

    #[test]
    #[ignore]
    fn bench_20k_functions_parallel_vs_sequential() {
        let n = 20_000usize;
        let mut src = String::with_capacity(n * 128);
        for i in 0..n {
            src.push_str(&format!(
                "pub fn f_{i}(a: i64, b: i64) -> i64 {{\n\
                 \tlet mut x = a * 3 + b;\n\
                 \tif x > 100 {{ x = x - 1; }}\n\
                 \treturn x + {i};\n\
                 }}\n"
            ));
        }
        let bytes = src.as_bytes();
        let (_states, toks) = gpurustc_lexer::lex_rust(bytes);

        // Warmup
        let _ = Parser::new(bytes, &toks).parse_module().unwrap();

        let t0 = std::time::Instant::now();
        let par = Parser::new(bytes, &toks).parse_module().unwrap();
        let par_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = std::time::Instant::now();
        let mut seq_p = Parser::new(bytes, &toks);
        let (spans, _) = seq_p.scan_function_spans();
        let seq = parse_fn_chunk(bytes, &toks, &seq_p.func_indices, &spans).unwrap();
        let seq_ms = t1.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(par.funcs.len(), n);
        assert_eq!(par.insts, seq.insts);
        println!(
            "20k fns: parallel={:.2} ms, sequential={:.2} ms, speedup={:.2}x (threads={})",
            par_ms,
            seq_ms,
            seq_ms / par_ms,
            std::thread::available_parallelism().map(|x| x.get()).unwrap_or(1)
        );
    }
}
