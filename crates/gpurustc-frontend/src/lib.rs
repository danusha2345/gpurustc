//! Fast flat-array Rust frontend lowering directly into GPU-ready `MirModule`.

use std::collections::HashMap;
use gpurustc_ir::{MirFuncHeader, MirInst, MirModule, MirOp, Token, TokenKind};

pub struct Parser<'a> {
    src: &'a [u8],
    toks: &'a [Token],
    pos: usize,
}

struct FnBuilder {
    insts: Vec<MirInst>,
    vars: HashMap<String, u16>,
    next_reg: u16,
    next_label: i64,
}

impl FnBuilder {
    fn new() -> Self {
        Self { insts: Vec::new(), vars: HashMap::new(), next_reg: 0, next_label: 0 }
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
    fn emit(&mut self, op: MirOp, dst: u16, lhs: u16, rhs: u16, imm: i64) {
        self.insts.push(MirInst::new(op, dst, lhs, rhs, imm));
    }
}

impl<'a> Parser<'a> {
    pub fn new(src: &'a [u8], toks: &'a [Token]) -> Self {
        Self { src, toks, pos: 0 }
    }

    fn peek(&self) -> Token {
        self.toks.get(self.pos).copied().unwrap_or(Token {
            kind: TokenKind::Eof as u16, flags: 0, start: self.src.len() as u32, len: 0
        })
    }

    fn peek_kind(&self) -> u16 { self.peek().kind }

    fn bump(&mut self) -> Token {
        let t = self.peek();
        if self.pos < self.toks.len() { self.pos += 1; }
        t
    }

    fn expect(&mut self, k: TokenKind) -> Result<Token, String> {
        let t = self.bump();
        if t.kind == k as u16 {
            Ok(t)
        } else {
            Err(format!("expected {:?}, got kind={} ('{}') at byte {}", k, t.kind, t.slice(self.src), t.start))
        }
    }

    fn eat(&mut self, k: TokenKind) -> bool {
        if self.peek_kind() == k as u16 { self.bump(); true } else { false }
    }

    fn skip_type_ann(&mut self) {
        if self.eat(TokenKind::Colon) {
            // Skip simple type token (i64, u64, i32, bool, Ident)
            self.bump();
        }
    }

    pub fn parse_module(&mut self) -> Result<MirModule, String> {
        let mut module = MirModule::default();
        while self.peek_kind() != TokenKind::Eof as u16 {
            let _ = self.eat(TokenKind::KwPub);
            self.expect(TokenKind::KwFn)?;
            let name_tok = self.expect(TokenKind::Ident)?;
            let name = name_tok.slice(self.src).to_string();
            self.expect(TokenKind::LParen)?;

            let mut fb = FnBuilder::new();
            let mut param_count = 0u16;
            while self.peek_kind() != TokenKind::RParen as u16 && self.peek_kind() != TokenKind::Eof as u16 {
                let _ = self.eat(TokenKind::KwMut);
                let pname = self.expect(TokenKind::Ident)?.slice(self.src).to_string();
                self.skip_type_ann();
                let reg = fb.alloc_reg()?;
                fb.vars.insert(pname, reg);
                fb.emit(MirOp::Param, reg, 0, 0, param_count as i64);
                param_count += 1;
                if !self.eat(TokenKind::Comma) { break; }
            }
            self.expect(TokenKind::RParen)?;
            if self.eat(TokenKind::Arrow) {
                self.bump(); // return type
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

    fn parse_block(&mut self, fb: &mut FnBuilder) -> Result<(), String> {
        self.expect(TokenKind::LBrace)?;
        while self.peek_kind() != TokenKind::RBrace as u16 && self.peek_kind() != TokenKind::Eof as u16 {
            self.parse_stmt(fb)?;
        }
        self.expect(TokenKind::RBrace)?;
        Ok(())
    }

    fn parse_stmt(&mut self, fb: &mut FnBuilder) -> Result<(), String> {
        let k = self.peek_kind();
        if k == TokenKind::KwLet as u16 {
            self.bump();
            let _ = self.eat(TokenKind::KwMut);
            let vname = self.expect(TokenKind::Ident)?.slice(self.src).to_string();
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
            self.parse_block(fb)?;
            fb.emit(MirOp::Jmp, 0, 0, 0, lbl_head);
            fb.emit(MirOp::Label, 0, 0, 0, lbl_exit);
            return Ok(());
        }
        // Assignment: ident (= | += | -=) expr ;
        if k == TokenKind::Ident as u16 {
            let next_k = self.toks.get(self.pos + 1).map(|t| t.kind).unwrap_or(0);
            if next_k == TokenKind::Eq as u16 || next_k == TokenKind::PlusEq as u16 || next_k == TokenKind::MinusEq as u16 {
                let vname = self.bump().slice(self.src).to_string();
                let op_tok = self.bump().kind;
                let rhs = self.parse_expr(fb)?;
                self.expect(TokenKind::Semi)?;
                let dst = *fb.vars.get(&vname).ok_or_else(|| format!("undefined variable '{vname}'"))?;
                if op_tok == TokenKind::Eq as u16 {
                    fb.emit(MirOp::Copy, dst, rhs, 0, 0);
                } else if op_tok == TokenKind::PlusEq as u16 {
                    fb.emit(MirOp::Add, dst, dst, rhs, 0);
                } else {
                    fb.emit(MirOp::Sub, dst, dst, rhs, 0);
                }
                return Ok(());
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

    fn parse_expr(&mut self, fb: &mut FnBuilder) -> Result<u16, String> { self.parse_bitor(fb) }

    fn parse_bitor(&mut self, fb: &mut FnBuilder) -> Result<u16, String> {
        let mut lhs = self.parse_bitxor(fb)?;
        while self.eat(TokenKind::Pipe) {
            let rhs = self.parse_bitxor(fb)?;
            let dst = fb.alloc_reg()?;
            fb.emit(MirOp::BitOr, dst, lhs, rhs, 0);
            lhs = dst;
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self, fb: &mut FnBuilder) -> Result<u16, String> {
        let mut lhs = self.parse_bitand(fb)?;
        while self.eat(TokenKind::Caret) {
            let rhs = self.parse_bitand(fb)?;
            let dst = fb.alloc_reg()?;
            fb.emit(MirOp::BitXor, dst, lhs, rhs, 0);
            lhs = dst;
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self, fb: &mut FnBuilder) -> Result<u16, String> {
        let mut lhs = self.parse_cmp(fb)?;
        while self.eat(TokenKind::Amp) {
            let rhs = self.parse_cmp(fb)?;
            let dst = fb.alloc_reg()?;
            fb.emit(MirOp::BitAnd, dst, lhs, rhs, 0);
            lhs = dst;
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self, fb: &mut FnBuilder) -> Result<u16, String> {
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

    fn parse_shift(&mut self, fb: &mut FnBuilder) -> Result<u16, String> {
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

    fn parse_add(&mut self, fb: &mut FnBuilder) -> Result<u16, String> {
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

    fn parse_mul(&mut self, fb: &mut FnBuilder) -> Result<u16, String> {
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

    fn parse_unary(&mut self, fb: &mut FnBuilder) -> Result<u16, String> {
        if self.eat(TokenKind::Minus) {
            let v = self.parse_unary(fb)?;
            let dst = fb.alloc_reg()?;
            fb.emit(MirOp::Neg, dst, v, 0, 0);
            return Ok(dst);
        }
        self.parse_primary(fb)
    }

    fn parse_primary(&mut self, fb: &mut FnBuilder) -> Result<u16, String> {
        let t = self.bump();
        if t.kind == TokenKind::IntLit as u16 {
            let s = t.slice(self.src).replace('_', "");
            let val = if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
                i64::from_str_radix(hex, 16)
            } else {
                s.parse::<i64>()
            }.map_err(|e| format!("bad int '{}': {e}", t.slice(self.src)))?;
            let dst = fb.alloc_reg()?;
            fb.emit(MirOp::ConstI64, dst, 0, 0, val);
            return Ok(dst);
        }
        if t.kind == TokenKind::KwTrue as u16 || t.kind == TokenKind::KwFalse as u16 {
            let dst = fb.alloc_reg()?;
            fb.emit(MirOp::ConstI64, dst, 0, 0, if t.kind == TokenKind::KwTrue as u16 { 1 } else { 0 });
            return Ok(dst);
        }
        if t.kind == TokenKind::Ident as u16 {
            let name = t.slice(self.src);
            return fb.vars.get(name).copied().ok_or_else(|| format!("undefined variable '{name}'"));
        }
        if t.kind == TokenKind::LParen as u16 {
            let v = self.parse_expr(fb)?;
            self.expect(TokenKind::RParen)?;
            return Ok(v);
        }
        Err(format!("unexpected token '{}' (kind={}) at byte {}", t.slice(self.src), t.kind, t.start))
    }
}

/// Convenience: lex and parse a Rust source buffer into a flat GPU-ready `MirModule`.
pub fn parse_rust_to_mir(src: &[u8]) -> Result<MirModule, String> {
    let (_states, toks) = gpurustc_lexer::lex_rust(src);
    Parser::new(src, &toks).parse_module()
}
