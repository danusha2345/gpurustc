//! Fast flat-array Rust frontend lowering directly into GPU-ready `MirModule`.

use std::collections::HashMap;
use gpurustc_ir::{MirFuncHeader, MirInst, MirModule, MirOp, Token, TokenKind};

pub struct Parser<'a> {
    src: &'a [u8],
    toks: &'a [Token],
    pos: usize,
    func_indices: HashMap<&'a str, usize>,
}

struct FnBuilder<'a> {
    insts: Vec<MirInst>,
    vars: HashMap<&'a str, u16>,
    loop_stack: Vec<(i64, i64)>, // (continue_label, break_label)
    next_reg: u16,
    next_label: i64,
}

impl<'a> FnBuilder<'a> {
    fn new() -> Self {
        Self {
            insts: Vec::with_capacity(64),
            vars: HashMap::with_capacity(16),
            loop_stack: Vec::new(),
            next_reg: 0,
            next_label: 0,
        }
    }
    fn alloc_reg(&mut self) -> Result<u16, String> {
        let r = self.next_reg;
        if r >= 255 {
            return Err("function exceeded 255 virtual registers".into());
        }
        self.next_reg += 1;
        Ok(r)
    }
    fn alloc_label(&mut self) -> i64 {
        let l = self.next_label;
        self.next_label += 1;
        l
    }
    #[inline]
    fn emit(&mut self, op: MirOp, dst: u16, lhs: u16, rhs: u16, imm: i64) {
        self.insts.push(MirInst::new(op, dst, lhs, rhs, imm));
    }
}

impl<'a> Parser<'a> {
    pub fn new(src: &'a [u8], toks: &'a [Token]) -> Self {
        Self {
            src,
            toks,
            pos: 0,
            func_indices: HashMap::new(),
        }
    }

    #[inline]
    fn peek(&self) -> Token {
        self.toks.get(self.pos).copied().unwrap_or(Token {
            kind: TokenKind::Eof as u16,
            flags: 0,
            start: self.src.len() as u32,
            len: 0,
        })
    }

    #[inline]
    fn peek_kind(&self) -> u16 {
        self.peek().kind
    }

    #[inline]
    fn bump(&mut self) -> Token {
        let t = self.peek();
        if self.pos < self.toks.len() {
            self.pos += 1;
        }
        t
    }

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
            self.bump();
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

    fn skip_type_ann(&mut self) {
        if self.eat(TokenKind::Colon) {
            self.skip_type();
        }
    }

    /// Pass 1: register all top-level `fn name(...)` indices so forward calls
    /// and recursion resolve cleanly during Pass 2.
    fn collect_function_indices(&mut self) {
        self.func_indices.clear();
        let mut depth = 0i32;
        let mut i = self.pos;
        let n = self.toks.len();
        let mut fn_idx = 0usize;
        while i < n {
            let k = self.toks[i].kind;
            if k == TokenKind::LBrace as u16 {
                depth += 1;
            } else if k == TokenKind::RBrace as u16 {
                depth -= 1;
            } else if depth == 0 && k == TokenKind::KwFn as u16 {
                if let Some(name_tok) = self.toks.get(i + 1) {
                    if name_tok.kind == TokenKind::Ident as u16 {
                        self.func_indices.insert(name_tok.slice(self.src), fn_idx);
                        fn_idx += 1;
                    }
                }
            }
            i += 1;
        }
    }

    pub fn parse_module(&mut self) -> Result<MirModule, String> {
        self.collect_function_indices();
        let expected_fns = self.func_indices.len();
        let mut module = MirModule {
            func_names: Vec::with_capacity(expected_fns),
            funcs: Vec::with_capacity(expected_fns),
            insts: Vec::with_capacity(expected_fns * 32),
        };

        while self.peek_kind() != TokenKind::Eof as u16 {
            let _ = self.eat(TokenKind::KwPub);
            self.expect(TokenKind::KwFn)?;
            let name_tok = self.expect(TokenKind::Ident)?;
            let name = name_tok.slice(self.src).to_string();
            self.expect(TokenKind::LParen)?;

            let mut fb = FnBuilder::new();
            let mut param_count = 0u16;
            while self.peek_kind() != TokenKind::RParen as u16
                && self.peek_kind() != TokenKind::Eof as u16
            {
                let _ = self.eat(TokenKind::KwMut);
                let pname = self.expect(TokenKind::Ident)?.slice(self.src);
                self.skip_type_ann();
                let reg = fb.alloc_reg()?;
                fb.vars.insert(pname, reg);
                fb.emit(MirOp::Param, reg, 0, 0, param_count as i64);
                param_count += 1;
                if !self.eat(TokenKind::Comma) {
                    break;
                }
            }
            self.expect(TokenKind::RParen)?;
            if self.eat(TokenKind::Arrow) {
                self.skip_type();
            }
            self.parse_block(&mut fb)?;

            // Ensure function ends with a Ret
            if fb.insts.last().map(|i| i.op) != Some(MirOp::Ret as u16) {
                let z = fb.alloc_reg()?;
                fb.emit(MirOp::ConstI64, z, 0, 0, 0);
                fb.emit(MirOp::Ret, 0, z, 0, 0);
            }

            let offset = module.insts.len() as u32;
            let count = fb.insts.len() as u32;
            module.insts.extend(fb.insts);
            module.func_names.push(name);
            module.funcs.push(MirFuncHeader {
                inst_offset: offset,
                inst_count: count,
                param_count,
                reg_count: fb.next_reg,
                flags: 0,
            });
        }
        Ok(module)
    }

    fn parse_block(&mut self, fb: &mut FnBuilder<'a>) -> Result<(), String> {
        self.expect(TokenKind::LBrace)?;
        while self.peek_kind() != TokenKind::RBrace as u16
            && self.peek_kind() != TokenKind::Eof as u16
        {
            self.parse_stmt(fb)?;
        }
        self.expect(TokenKind::RBrace)?;
        Ok(())
    }

    fn parse_stmt(&mut self, fb: &mut FnBuilder<'a>) -> Result<(), String> {
        let k = self.peek_kind();
        if k == TokenKind::KwLet as u16 {
            self.bump();
            let _ = self.eat(TokenKind::KwMut);
            let vname = self.expect(TokenKind::Ident)?.slice(self.src);
            self.skip_type_ann();
            self.expect(TokenKind::Eq)?;
            let val = self.parse_expr(fb)?;
            self.expect(TokenKind::Semi)?;
            let dst = fb.alloc_reg()?;
            fb.emit(MirOp::Copy, dst, val, 0, 0);
            fb.vars.insert(vname, dst);
            return Ok(());
        }
        if k == TokenKind::KwReturn as u16 {
            self.bump();
            let val = self.parse_expr(fb)?;
            let _ = self.eat(TokenKind::Semi);
            fb.emit(MirOp::Ret, 0, val, 0, 0);
            return Ok(());
        }
        if k == TokenKind::KwIf as u16 {
            self.bump();
            let cond = self.parse_expr(fb)?;
            let lbl_else = fb.alloc_label();
            let lbl_end = fb.alloc_label();
            fb.emit(MirOp::BrIfZero, 0, cond, 0, lbl_else);
            self.parse_block(fb)?;
            if self.eat(TokenKind::KwElse) {
                fb.emit(MirOp::Jmp, 0, 0, 0, lbl_end);
                fb.emit(MirOp::Label, 0, 0, 0, lbl_else);
                if self.peek_kind() == TokenKind::KwIf as u16 {
                    self.parse_stmt(fb)?;
                } else {
                    self.parse_block(fb)?;
                }
                fb.emit(MirOp::Label, 0, 0, 0, lbl_end);
            } else {
                fb.emit(MirOp::Label, 0, 0, 0, lbl_else);
            }
            return Ok(());
        }
        if k == TokenKind::KwWhile as u16 {
            self.bump();
            let lbl_head = fb.alloc_label();
            let lbl_exit = fb.alloc_label();
            fb.emit(MirOp::Label, 0, 0, 0, lbl_head);
            let cond = self.parse_expr(fb)?;
            fb.emit(MirOp::BrIfZero, 0, cond, 0, lbl_exit);
            fb.loop_stack.push((lbl_head, lbl_exit));
            self.parse_block(fb)?;
            fb.loop_stack.pop();
            fb.emit(MirOp::Jmp, 0, 0, 0, lbl_head);
            fb.emit(MirOp::Label, 0, 0, 0, lbl_exit);
            return Ok(());
        }
        if k == TokenKind::KwLoop as u16 {
            self.bump();
            let lbl_head = fb.alloc_label();
            let lbl_exit = fb.alloc_label();
            fb.emit(MirOp::Label, 0, 0, 0, lbl_head);
            fb.loop_stack.push((lbl_head, lbl_exit));
            self.parse_block(fb)?;
            fb.loop_stack.pop();
            fb.emit(MirOp::Jmp, 0, 0, 0, lbl_head);
            fb.emit(MirOp::Label, 0, 0, 0, lbl_exit);
            return Ok(());
        }
        if k == TokenKind::KwBreak as u16 {
            self.bump();
            let _ = self.eat(TokenKind::Semi);
            let (_, lbl_exit) = *fb
                .loop_stack
                .last()
                .ok_or_else(|| "'break' outside of loop".to_string())?;
            fb.emit(MirOp::Jmp, 0, 0, 0, lbl_exit);
            return Ok(());
        }
        if k == TokenKind::KwContinue as u16 {
            self.bump();
            let _ = self.eat(TokenKind::Semi);
            let (lbl_cont, _) = *fb
                .loop_stack
                .last()
                .ok_or_else(|| "'continue' outside of loop".to_string())?;
            fb.emit(MirOp::Jmp, 0, 0, 0, lbl_cont);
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
            let start_reg = self.parse_expr(fb)?;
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
            let end_reg = self.parse_expr(fb)?;

            let iter_reg = fb.alloc_reg()?;
            fb.emit(MirOp::Copy, iter_reg, start_reg, 0, 0);
            let end_copy = fb.alloc_reg()?;
            fb.emit(MirOp::Copy, end_copy, end_reg, 0, 0);
            let one_reg = fb.alloc_reg()?;
            fb.emit(MirOp::ConstI64, one_reg, 0, 0, 1);

            let prev_binding = fb.vars.insert(var_name, iter_reg);
            let lbl_head = fb.alloc_label();
            let lbl_cont = fb.alloc_label();
            let lbl_exit = fb.alloc_label();

            fb.emit(MirOp::Label, 0, 0, 0, lbl_head);
            let cmp_reg = fb.alloc_reg()?;
            fb.emit(
                if inclusive { MirOp::CmpLe } else { MirOp::CmpLt },
                cmp_reg,
                iter_reg,
                end_copy,
                0,
            );
            fb.emit(MirOp::BrIfZero, 0, cmp_reg, 0, lbl_exit);

            fb.loop_stack.push((lbl_cont, lbl_exit));
            self.parse_block(fb)?;
            fb.loop_stack.pop();

            fb.emit(MirOp::Label, 0, 0, 0, lbl_cont);
            fb.emit(MirOp::Add, iter_reg, iter_reg, one_reg, 0);
            fb.emit(MirOp::Jmp, 0, 0, 0, lbl_head);
            fb.emit(MirOp::Label, 0, 0, 0, lbl_exit);

            if let Some(old) = prev_binding {
                fb.vars.insert(var_name, old);
            } else {
                fb.vars.remove(var_name);
            }
            return Ok(());
        }
        // Assignment: ident (= | += | -= | ^= | &= | |= | *= | /= | %= | <<= | >>=) expr ;
        if k == TokenKind::Ident as u16 {
            let next_k = self.toks.get(self.pos + 1).map(|t| t.kind).unwrap_or(0);
            if next_k == TokenKind::Eq as u16
                || next_k == TokenKind::PlusEq as u16
                || next_k == TokenKind::MinusEq as u16
            {
                let vname = self.bump().slice(self.src);
                let op_tok = self.bump().kind;
                let rhs = self.parse_expr(fb)?;
                self.expect(TokenKind::Semi)?;
                let dst = *fb
                    .vars
                    .get(vname)
                    .ok_or_else(|| format!("undefined variable '{vname}'"))?;
                if op_tok == TokenKind::Eq as u16 {
                    fb.emit(MirOp::Copy, dst, rhs, 0, 0);
                } else if op_tok == TokenKind::PlusEq as u16 {
                    fb.emit(MirOp::Add, dst, dst, rhs, 0);
                } else {
                    fb.emit(MirOp::Sub, dst, dst, rhs, 0);
                }
                return Ok(());
            }
            let next2_k = self.toks.get(self.pos + 2).map(|t| t.kind).unwrap_or(0);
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
                    let rhs = self.parse_expr(fb)?;
                    self.expect(TokenKind::Semi)?;
                    let dst = *fb
                        .vars
                        .get(vname)
                        .ok_or_else(|| format!("undefined variable '{vname}'"))?;
                    fb.emit(mir_op, dst, dst, rhs, 0);
                    return Ok(());
                }
            }
        }
        // Expression statement (or implicit return expression before `}`)
        let val = self.parse_expr(fb)?;
        if self.eat(TokenKind::Semi) {
            Ok(())
        } else if self.peek_kind() == TokenKind::RBrace as u16 {
            fb.emit(MirOp::Ret, 0, val, 0, 0);
            Ok(())
        } else {
            Err(format!("expected ';' or '}}' at byte {}", self.peek().start))
        }
    }

    fn parse_expr(&mut self, fb: &mut FnBuilder<'a>) -> Result<u16, String> {
        self.parse_bitor(fb)
    }

    fn parse_bitor(&mut self, fb: &mut FnBuilder<'a>) -> Result<u16, String> {
        let mut lhs = self.parse_bitxor(fb)?;
        while self.eat(TokenKind::Pipe) {
            let rhs = self.parse_bitxor(fb)?;
            let dst = fb.alloc_reg()?;
            fb.emit(MirOp::BitOr, dst, lhs, rhs, 0);
            lhs = dst;
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self, fb: &mut FnBuilder<'a>) -> Result<u16, String> {
        let mut lhs = self.parse_bitand(fb)?;
        while self.eat(TokenKind::Caret) {
            let rhs = self.parse_bitand(fb)?;
            let dst = fb.alloc_reg()?;
            fb.emit(MirOp::BitXor, dst, lhs, rhs, 0);
            lhs = dst;
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self, fb: &mut FnBuilder<'a>) -> Result<u16, String> {
        let mut lhs = self.parse_cmp(fb)?;
        while self.eat(TokenKind::Amp) {
            let rhs = self.parse_cmp(fb)?;
            let dst = fb.alloc_reg()?;
            fb.emit(MirOp::BitAnd, dst, lhs, rhs, 0);
            lhs = dst;
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self, fb: &mut FnBuilder<'a>) -> Result<u16, String> {
        let mut lhs = self.parse_shift(fb)?;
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
            let rhs = self.parse_shift(fb)?;
            let dst = fb.alloc_reg()?;
            fb.emit(op, dst, lhs, rhs, 0);
            lhs = dst;
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self, fb: &mut FnBuilder<'a>) -> Result<u16, String> {
        let mut lhs = self.parse_add(fb)?;
        loop {
            let op = if self.eat(TokenKind::Shl) {
                MirOp::Shl
            } else if self.eat(TokenKind::Shr) {
                MirOp::Shr
            } else {
                break;
            };
            let rhs = self.parse_add(fb)?;
            let dst = fb.alloc_reg()?;
            fb.emit(op, dst, lhs, rhs, 0);
            lhs = dst;
        }
        Ok(lhs)
    }

    fn parse_add(&mut self, fb: &mut FnBuilder<'a>) -> Result<u16, String> {
        let mut lhs = self.parse_mul(fb)?;
        loop {
            let op = if self.eat(TokenKind::Plus) {
                MirOp::Add
            } else if self.eat(TokenKind::Minus) {
                MirOp::Sub
            } else {
                break;
            };
            let rhs = self.parse_mul(fb)?;
            let dst = fb.alloc_reg()?;
            fb.emit(op, dst, lhs, rhs, 0);
            lhs = dst;
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self, fb: &mut FnBuilder<'a>) -> Result<u16, String> {
        let mut lhs = self.parse_unary(fb)?;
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
            let rhs = self.parse_unary(fb)?;
            let dst = fb.alloc_reg()?;
            fb.emit(op, dst, lhs, rhs, 0);
            lhs = dst;
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self, fb: &mut FnBuilder<'a>) -> Result<u16, String> {
        if self.eat(TokenKind::Minus) {
            let v = self.parse_unary(fb)?;
            let dst = fb.alloc_reg()?;
            fb.emit(MirOp::Neg, dst, v, 0, 0);
            return Ok(dst);
        }
        self.parse_primary(fb)
    }

    fn parse_call(&mut self, fb: &mut FnBuilder<'a>, callee: &'a str) -> Result<u16, String> {
        self.expect(TokenKind::LParen)?;
        let mut arg_regs: Vec<u16> = Vec::with_capacity(4);
        while self.peek_kind() != TokenKind::RParen as u16
            && self.peek_kind() != TokenKind::Eof as u16
        {
            let r = self.parse_expr(fb)?;
            arg_regs.push(r);
            if !self.eat(TokenKind::Comma) {
                break;
            }
        }
        self.expect(TokenKind::RParen)?;

        // Built-in pointer intrinsics
        if callee == "ptr_read" {
            if arg_regs.len() != 2 {
                return Err(format!("ptr_read expects 2 args, got {}", arg_regs.len()));
            }
            let dst = fb.alloc_reg()?;
            fb.emit(MirOp::Load64, dst, arg_regs[0], arg_regs[1], 0);
            return Ok(dst);
        }
        if callee == "ptr_write" {
            if arg_regs.len() != 3 {
                return Err(format!("ptr_write expects 3 args, got {}", arg_regs.len()));
            }
            fb.emit(MirOp::Store64, arg_regs[2], arg_regs[0], arg_regs[1], 0);
            return Ok(arg_regs[2]);
        }

        let target_idx = *self
            .func_indices
            .get(callee)
            .ok_or_else(|| format!("undefined function '{callee}'"))?;
        if arg_regs.len() > 4 {
            return Err(format!(
                "call to '{callee}' has {} args (max 4 register args)",
                arg_regs.len()
            ));
        }
        for (i, &r) in arg_regs.iter().enumerate() {
            fb.emit(MirOp::Arg, 0, r, 0, i as i64);
        }
        let dst = fb.alloc_reg()?;
        fb.emit(MirOp::Call, dst, 0, 0, target_idx as i64);
        Ok(dst)
    }

    fn parse_primary(&mut self, fb: &mut FnBuilder<'a>) -> Result<u16, String> {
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
            fb.emit(MirOp::ConstI64, dst, 0, 0, val);
            return Ok(dst);
        }
        if t.kind == TokenKind::KwTrue as u16 || t.kind == TokenKind::KwFalse as u16 {
            let dst = fb.alloc_reg()?;
            fb.emit(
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
                return self.parse_call(fb, name);
            }
            return fb
                .vars
                .get(name)
                .copied()
                .ok_or_else(|| format!("undefined variable '{name}'"));
        }
        if t.kind == TokenKind::LParen as u16 {
            let v = self.parse_expr(fb)?;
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
}
