//! Direct in-memory lowering from `rustc_middle::mir::Body<'tcx>` to
//! `gpurustc_ir::MirModule` with zero `--emit=mir` text serialization.
//!
//! Wave 15 adds:
//! - ABI-guaranteed narrow-unsigned parameter flags (`Bool`/`U8`/`U16` in slots `0..4`)
//! - Two-register `(lo, hi)` `u64`/`i64` pairs on all 32-bit MCUs (`RV32IMAC` `ilp32`
//!   and ARM `AAPCS` even-register aligned) with `MulHiU`
//! - Hardware single-precision `f32` (`VFPv4-SP`) on `TargetAbi::Thumbv7em`

use std::collections::{HashMap, HashSet};

use gpurustc_ir::{MirFuncHeader, MirInst, MirModule, MirOp, TargetAbi};
use rustc_abi::FieldIdx;
use rustc_middle::mir::{
    BasicBlock, BinOp, Body, CastKind, Const, ConstValue, Local, Operand, Place, PlaceElem,
    ProjectionElem, Rvalue, StatementKind, TerminatorKind, UnOp,
};
use rustc_middle::mono::MonoItem;
use rustc_middle::ty::{self, Instance, IntTy, Ty, TyCtxt, TyKind, UintTy};
use rustc_span::Spanned;
use rustc_span::def_id::DefId;

const MAX_PARAMS: usize = 8;
const MAX_LABELS: usize = 64;
const MAX_FIXUPS: usize = 128;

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
    Unit,
}

impl ScalarTy {
    fn from_ty<'tcx>(ty: Ty<'tcx>, is_mcu_32bit: bool, allow_f32_hw: bool) -> Option<Self> {
        match ty.kind() {
            TyKind::Bool => Some(Self::Bool),
            TyKind::Int(IntTy::I8) => Some(Self::I8),
            TyKind::Int(IntTy::I16) => Some(Self::I16),
            TyKind::Int(IntTy::I32) => Some(Self::I32),
            TyKind::Int(IntTy::Isize) => {
                Some(if is_mcu_32bit { Self::I32 } else { Self::I64 })
            }
            TyKind::Int(IntTy::I64) => Some(Self::I64),
            TyKind::Uint(UintTy::U8) => Some(Self::U8),
            TyKind::Uint(UintTy::U16) => Some(Self::U16),
            TyKind::Uint(UintTy::U32) | TyKind::Char => Some(Self::U32),
            TyKind::Uint(UintTy::Usize) => {
                Some(if is_mcu_32bit { Self::U32 } else { Self::U64 })
            }
            TyKind::Uint(UintTy::U64) => Some(Self::U64),
            TyKind::Float(ty::FloatTy::F32) if allow_f32_hw => Some(Self::F32),
            TyKind::Float(ty::FloatTy::F64) if !is_mcu_32bit => Some(Self::F64),
            TyKind::Tuple(fields) if fields.is_empty() => Some(Self::Unit),
            TyKind::RawPtr(inner, _) => {
                let pt = match inner.kind() {
                    TyKind::Bool => PointeeTy::Bool,
                    TyKind::Int(IntTy::I8) => PointeeTy::I8,
                    TyKind::Int(IntTy::I16) => PointeeTy::I16,
                    TyKind::Int(IntTy::I32) => PointeeTy::I32,
                    TyKind::Int(IntTy::Isize) => {
                        if is_mcu_32bit {
                            PointeeTy::I32
                        } else {
                            PointeeTy::I64
                        }
                    }
                    TyKind::Int(IntTy::I64) => PointeeTy::I64,
                    TyKind::Uint(UintTy::U8) => PointeeTy::U8,
                    TyKind::Uint(UintTy::U16) => PointeeTy::U16,
                    TyKind::Uint(UintTy::U32) | TyKind::Char => PointeeTy::U32,
                    TyKind::Uint(UintTy::Usize) => {
                        if is_mcu_32bit {
                            PointeeTy::U32
                        } else {
                            PointeeTy::U64
                        }
                    }
                    TyKind::Uint(UintTy::U64) => PointeeTy::U64,
                    TyKind::Float(ty::FloatTy::F32) if allow_f32_hw => PointeeTy::F32,
                    TyKind::Float(ty::FloatTy::F64) if !is_mcu_32bit => PointeeTy::F64,
                    _ => return None,
                };
                Some(Self::Ptr(pt))
            }
            _ => None,
        }
    }

    fn is_pair64(self, is_mcu_32bit: bool) -> bool {
        is_mcu_32bit && matches!(self, Self::I64 | Self::U64)
    }

    fn is_unsigned_int(self) -> bool {
        matches!(self, Self::U8 | Self::U16 | Self::U32 | Self::U64)
    }

    fn is_signed_int(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    fn is_int(self) -> bool {
        self.is_unsigned_int() || self.is_signed_int()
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

    fn narrow_unsigned_mask(self) -> Option<u32> {
        match self {
            Self::Bool => Some(0x1),
            Self::U8 => Some(0xFF),
            Self::U16 => Some(0xFFFF),
            _ => None,
        }
    }
}

fn is_checked_arith_tuple<'tcx>(
    ty: Ty<'tcx>,
    is_mcu_32bit: bool,
    allow_f32_hw: bool,
) -> Option<ScalarTy> {
    if let TyKind::Tuple(fields) = ty.kind() {
        if fields.len() == 2 && fields[1].is_bool() {
            let inner = ScalarTy::from_ty(fields[0], is_mcu_32bit, allow_f32_hw)?;
            if inner.is_int() && !inner.is_pair64(is_mcu_32bit) {
                return Some(inner);
            }
        }
    }
    None
}

struct LoweredFn {
    symbol: String,
    param_count: u16,
    reg_count: u16,
    flags: u32,
    insts: Vec<MirInst>,
    call_sites: Vec<(usize, String)>,
}

struct FnLowerer<'a, 'tcx> {
    tcx: TyCtxt<'tcx>,
    inst_args: ty::GenericArgs<'tcx>,
    abi: TargetAbi,
    is_mcu_32bit: bool,
    allow_f32_hw: bool,
    valid_symbols: &'a HashSet<String>,
    local_reg: HashMap<u32, u16>,
    local_hi: HashMap<u32, u16>,
    local_ty: HashMap<u32, ScalarTy>,
    tuple_val_reg: HashMap<u32, (u16, u16, ScalarTy)>,
    bb_const: HashMap<u16, i64>,
    next_reg: u16,
    next_dyn_lbl: i64,
    cur_insts: Vec<MirInst>,
    cur_calls: Vec<(usize, String)>,
}

impl<'a, 'tcx> FnLowerer<'a, 'tcx> {
    fn new(
        tcx: TyCtxt<'tcx>,
        inst_args: ty::GenericArgs<'tcx>,
        abi: TargetAbi,
        valid_symbols: &'a HashSet<String>,
    ) -> Self {
        let is_mcu_32bit = abi.is_mcu();
        let allow_f32_hw = abi == TargetAbi::Thumbv7em;
        Self {
            tcx,
            inst_args,
            abi,
            is_mcu_32bit,
            allow_f32_hw,
            valid_symbols,
            local_reg: HashMap::new(),
            local_hi: HashMap::new(),
            local_ty: HashMap::new(),
            tuple_val_reg: HashMap::new(),
            bb_const: HashMap::new(),
            next_reg: 0,
            next_dyn_lbl: 10_000,
            cur_insts: Vec::new(),
            cur_calls: Vec::new(),
        }
    }

    fn alloc_dyn_lbl(&mut self) -> i64 {
        let l = self.next_dyn_lbl;
        self.next_dyn_lbl += 1;
        l
    }

    fn subst_ty(&self, t: Ty<'tcx>) -> Ty<'tcx> {
        if self.inst_args.is_empty() {
            t
        } else {
            self.tcx.instantiate_and_normalize_erasing_regions(
                self.inst_args,
                ty::TypingEnv::fully_monomorphized_no_rigid_aliases(),
                ty::EarlyBinder::bind(self.tcx, t),
            )
        }
    }

    fn alloc_reg(&mut self) -> Result<u16, String> {
        let r = self.next_reg;
        if r == u16::MAX {
            return Err("vreg overflow".into());
        }
        self.next_reg += 1;
        Ok(r)
    }

    fn reg_for_local(&mut self, loc: Local) -> Result<u16, String> {
        let idx = loc.as_u32();
        if let Some(&r) = self.local_reg.get(&idx) {
            return Ok(r);
        }
        let r = self.alloc_reg()?;
        self.local_reg.insert(idx, r);
        Ok(r)
    }

    fn hi_for_local(&mut self, loc: Local) -> Result<u16, String> {
        let idx = loc.as_u32();
        if let Some(&r) = self.local_hi.get(&idx) {
            return Ok(r);
        }
        let r = self.alloc_reg()?;
        self.local_hi.insert(idx, r);
        Ok(r)
    }

    fn emit_const(&mut self, val: i64) -> Result<u16, String> {
        let r = self.alloc_reg()?;
        self.cur_insts
            .push(MirInst::new(MirOp::ConstI64, r, 0, 0, val));
        self.bb_const.insert(r, val);
        Ok(r)
    }

    fn emit_copy(&mut self, dst: u16, src: u16) {
        if dst != src {
            self.cur_insts
                .push(MirInst::new(MirOp::Copy, dst, src, 0, 0));
            if let Some(&v) = self.bb_const.get(&src) {
                self.bb_const.insert(dst, v);
            } else {
                self.bb_const.remove(&dst);
            }
        }
    }

    fn emit_normalize(&mut self, dst: u16, src: u16, ty: ScalarTy) -> Result<(), String> {
        self.bb_const.remove(&dst);
        match ty {
            ScalarTy::Bool => {
                let z = self.emit_const(0)?;
                self.cur_insts
                    .push(MirInst::new(MirOp::CmpNe, dst, src, z, 0));
            }
            ScalarTy::U8 => {
                let m = self.emit_const(0xFF)?;
                self.cur_insts
                    .push(MirInst::new(MirOp::BitAnd, dst, src, m, 0));
            }
            ScalarTy::U16 => {
                let m = self.emit_const(0xFFFF)?;
                self.cur_insts
                    .push(MirInst::new(MirOp::BitAnd, dst, src, m, 0));
            }
            ScalarTy::U32 if !self.is_mcu_32bit => {
                let m = self.emit_const(0xFFFF_FFFF)?;
                self.cur_insts
                    .push(MirInst::new(MirOp::BitAnd, dst, src, m, 0));
            }
            ScalarTy::I8 => {
                let sh_val = if self.is_mcu_32bit { 24 } else { 56 };
                let sh = self.emit_const(sh_val)?;
                let tmp = self.alloc_reg()?;
                self.cur_insts
                    .push(MirInst::new(MirOp::Shl, tmp, src, sh, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Shr, dst, tmp, sh, 0));
            }
            ScalarTy::I16 => {
                let sh_val = if self.is_mcu_32bit { 16 } else { 48 };
                let sh = self.emit_const(sh_val)?;
                let tmp = self.alloc_reg()?;
                self.cur_insts
                    .push(MirInst::new(MirOp::Shl, tmp, src, sh, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Shr, dst, tmp, sh, 0));
            }
            ScalarTy::I32 if !self.is_mcu_32bit => {
                let sh = self.emit_const(32)?;
                let tmp = self.alloc_reg()?;
                self.cur_insts
                    .push(MirInst::new(MirOp::Shl, tmp, src, sh, 0));
                self.cur_insts
                    .push(MirInst::new(MirOp::Shr, dst, tmp, sh, 0));
            }
            _ => {
                self.emit_copy(dst, src);
            }
        }
        Ok(())
    }

    fn load_op(&mut self, pt: PointeeTy) -> MirOp {
        match pt {
            PointeeTy::Bool | PointeeTy::I8 | PointeeTy::U8 => MirOp::Load8,
            PointeeTy::I16 | PointeeTy::U16 => MirOp::Load16,
            PointeeTy::I32 | PointeeTy::U32 | PointeeTy::F32 => MirOp::Load32,
            PointeeTy::I64 | PointeeTy::U64 | PointeeTy::F64 => MirOp::Load64,
        }
    }

    fn store_op(&mut self, pt: PointeeTy) -> MirOp {
        match pt {
            PointeeTy::Bool | PointeeTy::I8 | PointeeTy::U8 => MirOp::Store8,
            PointeeTy::I16 | PointeeTy::U16 => MirOp::Store16,
            PointeeTy::I32 | PointeeTy::U32 | PointeeTy::F32 => MirOp::Store32,
            PointeeTy::I64 | PointeeTy::U64 | PointeeTy::F64 => MirOp::Store64,
        }
    }

    fn lower_const(&mut self, c: &Const<'tcx>) -> Result<(u16, Option<u16>, ScalarTy, Option<u64>), String> {
        let ty = self.subst_ty(c.ty());
        let sty = ScalarTy::from_ty(ty, self.is_mcu_32bit, self.allow_f32_hw)
            .ok_or_else(|| format!("unsupported const ty {ty}"))?;
        if sty == ScalarTy::Unit {
            let r = self.emit_const(0)?;
            return Ok((r, None, ScalarTy::Unit, Some(0)));
        }
        let u = match c {
            Const::Val(ConstValue::Scalar(s), _) => match s {
                rustc_middle::mir::interpret::Scalar::Int(si) => si.to_bits_unchecked() as u64,
                _ => return Err("non-int scalar const unsupported".into()),
            },
            _ => return Err(format!("unsupported const variant {c:?}")),
        };
        if sty.is_pair64(self.is_mcu_32bit) {
            let lo = (u as u32) as i32 as i64;
            let hi = ((u >> 32) as u32) as i32 as i64;
            let lo_r = self.emit_const(lo)?;
            let hi_r = self.emit_const(hi)?;
            return Ok((lo_r, Some(hi_r), sty, Some(u)));
        }
        let val = if self.is_mcu_32bit {
            match sty {
                ScalarTy::I8 => (u as i8) as i64,
                ScalarTy::I16 => (u as i16) as i64,
                ScalarTy::I32 => (u as i32) as i64,
                ScalarTy::U8 => (u & 0xFF) as i64,
                ScalarTy::U16 => (u & 0xFFFF) as i64,
                ScalarTy::U32 | ScalarTy::F32 => (u as u32) as i32 as i64,
                ScalarTy::Bool => if u != 0 { 1 } else { 0 },
                _ => return Err(format!("unsupported mcu const {sty:?}")),
            }
        } else {
            match sty {
                ScalarTy::I8 => (u as i8) as i64,
                ScalarTy::I16 => (u as i16) as i64,
                ScalarTy::I32 => (u as i32) as i64,
                ScalarTy::I64 => u as i64,
                ScalarTy::U8 => (u & 0xFF) as i64,
                ScalarTy::U16 => (u & 0xFFFF) as i64,
                ScalarTy::U32 => (u & 0xFFFF_FFFF) as i64,
                ScalarTy::U64 | ScalarTy::F64 => u as i64,
                ScalarTy::F32 => (u as u32) as i64,
                ScalarTy::Bool => if u != 0 { 1 } else { 0 },
                ScalarTy::Ptr(_) => u as i64,
                ScalarTy::Unit => 0,
            }
        };
        let r = self.emit_const(val)?;
        Ok((r, None, sty, Some(u)))
    }

    fn lower_place_read(&mut self, place: &Place<'tcx>) -> Result<(u16, Option<u16>, ScalarTy), String> {
        let loc_idx = place.local.as_u32();
        if place.projection.is_empty() {
            let ty = *self
                .local_ty
                .get(&loc_idx)
                .ok_or_else(|| format!("untyped local _{loc_idx}"))?;
            let r = self.reg_for_local(place.local)?;
            let hi = if ty.is_pair64(self.is_mcu_32bit) {
                Some(self.hi_for_local(place.local)?)
            } else {
                None
            };
            return Ok((r, hi, ty));
        }
        if place.projection.len() == 1 {
            match place.projection[0] {
                PlaceElem::Deref => {
                    let ptr_ty = *self
                        .local_ty
                        .get(&loc_idx)
                        .ok_or_else(|| format!("untyped deref base _{loc_idx}"))?;
                    let ScalarTy::Ptr(pt) = ptr_ty else {
                        return Err(format!("deref of non-ptr {ptr_ty:?}"));
                    };
                    let ptr_r = self.reg_for_local(place.local)?;
                    let out_ty = match pt {
                        PointeeTy::Bool => ScalarTy::Bool,
                        PointeeTy::I8 => ScalarTy::I8,
                        PointeeTy::I16 => ScalarTy::I16,
                        PointeeTy::I32 => ScalarTy::I32,
                        PointeeTy::I64 => ScalarTy::I64,
                        PointeeTy::U8 => ScalarTy::U8,
                        PointeeTy::U16 => ScalarTy::U16,
                        PointeeTy::U32 => ScalarTy::U32,
                        PointeeTy::U64 => ScalarTy::U64,
                        PointeeTy::F32 => ScalarTy::F32,
                        PointeeTy::F64 => ScalarTy::F64,
                    };
                    if out_ty.is_pair64(self.is_mcu_32bit) {
                        let lo = self.alloc_reg()?;
                        let hi = self.alloc_reg()?;
                        let four = self.emit_const(4)?;
                        let p4 = self.alloc_reg()?;
                        self.cur_insts.push(MirInst::new(MirOp::Load32, lo, ptr_r, 0, 0));
                        self.cur_insts.push(MirInst::new(MirOp::Add, p4, ptr_r, four, 0));
                        self.cur_insts.push(MirInst::new(MirOp::Load32, hi, p4, 0, 0));
                        return Ok((lo, Some(hi), out_ty));
                    }
                    let dst = self.alloc_reg()?;
                    let op = self.load_op(pt);
                    self.cur_insts.push(MirInst::new(op, dst, ptr_r, 0, 0));
                    return Ok((dst, None, out_ty));
                }
                ProjectionElem::Field(fidx, _) => {
                    if let Some(&(val_r, ovf_r, inner_ty)) = self.tuple_val_reg.get(&loc_idx) {
                        return match fidx {
                            f if f == FieldIdx::from_u32(0) => Ok((val_r, None, inner_ty)),
                            f if f == FieldIdx::from_u32(1) => Ok((ovf_r, None, ScalarTy::Bool)),
                            _ => Err("unsupported tuple field idx".into()),
                        };
                    }
                    return Err(format!("unsupported field projection on _{loc_idx}"));
                }
                _ => {}
            }
        }
        Err(format!("unsupported place read {place:?}"))
    }

    fn lower_operand(&mut self, op: &Operand<'tcx>) -> Result<(u16, Option<u16>, ScalarTy, Option<u64>), String> {
        match op {
            Operand::Copy(p) | Operand::Move(p) => {
                let (lo, hi, ty) = self.lower_place_read(p)?;
                let cv = if hi.is_none() {
                    self.bb_const.get(&lo).copied().map(|v| v as u64)
                } else {
                    None
                };
                Ok((lo, hi, ty, cv))
            }
            Operand::Constant(c) => self.lower_const(&c.const_),
            Operand::RuntimeChecks(_) => Err("RuntimeChecks operand unsupported".into()),
        }
    }

    fn emit_f32_not_nan_pair(&mut self, a: u16, b: u16) -> Result<u16, String> {
        let abs_m = self.emit_const(0x7FFF_FFFF)?;
        let inf = self.emit_const(0x7F80_0000)?;
        let aa = self.alloc_reg()?;
        let ba = self.alloc_reg()?;
        let ok_a = self.alloc_reg()?;
        let ok_b = self.alloc_reg()?;
        let both = self.alloc_reg()?;
        self.cur_insts.push(MirInst::new(MirOp::BitAnd, aa, a, abs_m, 0));
        self.cur_insts.push(MirInst::new(MirOp::BitAnd, ba, b, abs_m, 0));
        self.cur_insts.push(MirInst::new(MirOp::CmpLeU, ok_a, aa, inf, 0));
        self.cur_insts.push(MirInst::new(MirOp::CmpLeU, ok_b, ba, inf, 0));
        self.cur_insts.push(MirInst::new(MirOp::BitAnd, both, ok_a, ok_b, 0));
        Ok(both)
    }

    fn emit_pair64_binop(
        &mut self,
        op: BinOp,
        l_lo: u16,
        l_hi: u16,
        r_lo: u16,
        r_hi: u16,
        r_const: Option<u64>,
        ty: ScalarTy,
        dst_lo: u16,
        dst_hi: Option<u16>,
    ) -> Result<ScalarTy, String> {
        let is_u = ty.is_unsigned_int();
        self.bb_const.remove(&dst_lo);
        if let Some(dh) = dst_hi {
            self.bb_const.remove(&dh);
        }
        match op {
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor => {
                let d_hi = dst_hi.ok_or("missing dst_hi for 64-bit bitop")?;
                let mop = match op {
                    BinOp::BitAnd => MirOp::BitAnd,
                    BinOp::BitOr => MirOp::BitOr,
                    _ => MirOp::BitXor,
                };
                self.cur_insts.push(MirInst::new(mop, dst_lo, l_lo, r_lo, 0));
                self.cur_insts.push(MirInst::new(mop, d_hi, l_hi, r_hi, 0));
                Ok(ty)
            }
            BinOp::Add | BinOp::AddUnchecked => {
                let d_hi = dst_hi.ok_or("missing dst_hi for 64-bit add")?;
                let sum_lo = self.alloc_reg()?;
                let carry = self.alloc_reg()?;
                let sum_hi0 = self.alloc_reg()?;
                self.cur_insts.push(MirInst::new(MirOp::Add, sum_lo, l_lo, r_lo, 0));
                self.cur_insts.push(MirInst::new(MirOp::CmpLtU, carry, sum_lo, l_lo, 0));
                self.cur_insts.push(MirInst::new(MirOp::Add, sum_hi0, l_hi, r_hi, 0));
                self.cur_insts.push(MirInst::new(MirOp::Add, d_hi, sum_hi0, carry, 0));
                self.emit_copy(dst_lo, sum_lo);
                Ok(ty)
            }
            BinOp::Sub | BinOp::SubUnchecked => {
                let d_hi = dst_hi.ok_or("missing dst_hi for 64-bit sub")?;
                let borrow = self.alloc_reg()?;
                let diff_lo = self.alloc_reg()?;
                let diff_hi0 = self.alloc_reg()?;
                self.cur_insts.push(MirInst::new(MirOp::CmpLtU, borrow, l_lo, r_lo, 0));
                self.cur_insts.push(MirInst::new(MirOp::Sub, diff_lo, l_lo, r_lo, 0));
                self.cur_insts.push(MirInst::new(MirOp::Sub, diff_hi0, l_hi, r_hi, 0));
                self.cur_insts.push(MirInst::new(MirOp::Sub, d_hi, diff_hi0, borrow, 0));
                self.emit_copy(dst_lo, diff_lo);
                Ok(ty)
            }
            BinOp::Mul | BinOp::MulUnchecked => {
                let d_hi = dst_hi.ok_or("missing dst_hi for 64-bit mul")?;
                let lo_prod = self.alloc_reg()?;
                let hi_u = self.alloc_reg()?;
                let t1 = self.alloc_reg()?;
                let t2 = self.alloc_reg()?;
                let s1 = self.alloc_reg()?;
                self.cur_insts.push(MirInst::new(MirOp::Mul, lo_prod, l_lo, r_lo, 0));
                self.cur_insts.push(MirInst::new(MirOp::MulHiU, hi_u, l_lo, r_lo, 0));
                self.cur_insts.push(MirInst::new(MirOp::Mul, t1, l_lo, r_hi, 0));
                self.cur_insts.push(MirInst::new(MirOp::Mul, t2, l_hi, r_lo, 0));
                self.cur_insts.push(MirInst::new(MirOp::Add, s1, hi_u, t1, 0));
                self.cur_insts.push(MirInst::new(MirOp::Add, d_hi, s1, t2, 0));
                self.emit_copy(dst_lo, lo_prod);
                Ok(ty)
            }
            BinOp::Shl | BinOp::ShlUnchecked => {
                let d_hi = dst_hi.ok_or("missing dst_hi for 64-bit shl")?;
                if let Some(cv) = r_const {
                    let s = (cv & 63) as i64;
                    if s == 0 {
                        self.emit_copy(dst_lo, l_lo);
                        self.emit_copy(d_hi, l_hi);
                    } else if s < 32 {
                        let sh = self.emit_const(s)?;
                        let rsh = self.emit_const(32 - s)?;
                        let p1 = self.alloc_reg()?;
                        let p2 = self.alloc_reg()?;
                        let nlo = self.alloc_reg()?;
                        self.cur_insts.push(MirInst::new(MirOp::Shl, p1, l_hi, sh, 0));
                        self.cur_insts.push(MirInst::new(MirOp::ShrU, p2, l_lo, rsh, 0));
                        self.cur_insts.push(MirInst::new(MirOp::BitOr, d_hi, p1, p2, 0));
                        self.cur_insts.push(MirInst::new(MirOp::Shl, nlo, l_lo, sh, 0));
                        self.emit_copy(dst_lo, nlo);
                    } else if s == 32 {
                        let z = self.emit_const(0)?;
                        self.emit_copy(d_hi, l_lo);
                        self.emit_copy(dst_lo, z);
                    } else {
                        let sh = self.emit_const(s - 32)?;
                        let z = self.emit_const(0)?;
                        self.cur_insts.push(MirInst::new(MirOp::Shl, d_hi, l_lo, sh, 0));
                        self.emit_copy(dst_lo, z);
                    }
                    return Ok(ty);
                }
                self.emit_dyn_shift64(true, false, l_lo, l_hi, r_lo, dst_lo, d_hi)?;
                Ok(ty)
            }
            BinOp::Shr | BinOp::ShrUnchecked => {
                let d_hi = dst_hi.ok_or("missing dst_hi for 64-bit shr")?;
                if let Some(cv) = r_const {
                    let s = (cv & 63) as i64;
                    if s == 0 {
                        self.emit_copy(dst_lo, l_lo);
                        self.emit_copy(d_hi, l_hi);
                    } else if s < 32 {
                        let sh = self.emit_const(s)?;
                        let rsh = self.emit_const(32 - s)?;
                        let p1 = self.alloc_reg()?;
                        let p2 = self.alloc_reg()?;
                        let hi_op = if is_u { MirOp::ShrU } else { MirOp::Shr };
                        let nhi = self.alloc_reg()?;
                        self.cur_insts.push(MirInst::new(MirOp::ShrU, p1, l_lo, sh, 0));
                        self.cur_insts.push(MirInst::new(MirOp::Shl, p2, l_hi, rsh, 0));
                        self.cur_insts.push(MirInst::new(MirOp::BitOr, dst_lo, p1, p2, 0));
                        self.cur_insts.push(MirInst::new(hi_op, nhi, l_hi, sh, 0));
                        self.emit_copy(d_hi, nhi);
                    } else if s == 32 {
                        if is_u {
                            let z = self.emit_const(0)?;
                            self.emit_copy(dst_lo, l_hi);
                            self.emit_copy(d_hi, z);
                        } else {
                            let s31 = self.emit_const(31)?;
                            self.emit_copy(dst_lo, l_hi);
                            self.cur_insts.push(MirInst::new(MirOp::Shr, d_hi, l_hi, s31, 0));
                        }
                    } else {
                        let sh = self.emit_const(s - 32)?;
                        if is_u {
                            let z = self.emit_const(0)?;
                            self.cur_insts.push(MirInst::new(MirOp::ShrU, dst_lo, l_hi, sh, 0));
                            self.emit_copy(d_hi, z);
                        } else {
                            let s31 = self.emit_const(31)?;
                            self.cur_insts.push(MirInst::new(MirOp::Shr, dst_lo, l_hi, sh, 0));
                            self.cur_insts.push(MirInst::new(MirOp::Shr, d_hi, l_hi, s31, 0));
                        }
                    }
                    return Ok(ty);
                }
                self.emit_dyn_shift64(false, !is_u, l_lo, l_hi, r_lo, dst_lo, d_hi)?;
                Ok(ty)
            }
            BinOp::Eq => {
                let c0 = self.alloc_reg()?;
                let c1 = self.alloc_reg()?;
                self.cur_insts.push(MirInst::new(MirOp::CmpEq, c0, l_lo, r_lo, 0));
                self.cur_insts.push(MirInst::new(MirOp::CmpEq, c1, l_hi, r_hi, 0));
                self.cur_insts.push(MirInst::new(MirOp::BitAnd, dst_lo, c0, c1, 0));
                Ok(ScalarTy::Bool)
            }
            BinOp::Ne => {
                let c0 = self.alloc_reg()?;
                let c1 = self.alloc_reg()?;
                self.cur_insts.push(MirInst::new(MirOp::CmpNe, c0, l_lo, r_lo, 0));
                self.cur_insts.push(MirInst::new(MirOp::CmpNe, c1, l_hi, r_hi, 0));
                self.cur_insts.push(MirInst::new(MirOp::BitOr, dst_lo, c0, c1, 0));
                Ok(ScalarTy::Bool)
            }
            BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge => {
                let (al, ah, bl, bh, neg) = match op {
                    BinOp::Lt => (l_lo, l_hi, r_lo, r_hi, false),
                    BinOp::Gt => (r_lo, r_hi, l_lo, l_hi, false),
                    BinOp::Le => (r_lo, r_hi, l_lo, l_hi, true),
                    _ => (l_lo, l_hi, r_lo, r_hi, true),
                };
                let hi_lt = self.alloc_reg()?;
                let hi_eq = self.alloc_reg()?;
                let lo_lt = self.alloc_reg()?;
                let tied = self.alloc_reg()?;
                let lt_op = if is_u { MirOp::CmpLtU } else { MirOp::CmpLt };
                self.cur_insts.push(MirInst::new(lt_op, hi_lt, ah, bh, 0));
                self.cur_insts.push(MirInst::new(MirOp::CmpEq, hi_eq, ah, bh, 0));
                self.cur_insts.push(MirInst::new(MirOp::CmpLtU, lo_lt, al, bl, 0));
                self.cur_insts.push(MirInst::new(MirOp::BitAnd, tied, hi_eq, lo_lt, 0));
                if neg {
                    let lt_res = self.alloc_reg()?;
                    let z = self.emit_const(0)?;
                    self.cur_insts.push(MirInst::new(MirOp::BitOr, lt_res, hi_lt, tied, 0));
                    self.cur_insts.push(MirInst::new(MirOp::CmpEq, dst_lo, lt_res, z, 0));
                } else {
                    self.cur_insts.push(MirInst::new(MirOp::BitOr, dst_lo, hi_lt, tied, 0));
                }
                Ok(ScalarTy::Bool)
            }
            _ => Err(format!("unsupported 64-bit MCU binop {op:?}")),
        }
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
    ) -> Result<(), String> {
        let m63 = self.emit_const(63)?;
        let sh = self.alloc_reg()?;
        self.cur_insts.push(MirInst::new(MirOp::BitAnd, sh, r_lo, m63, 0));
        let lbl_nz = self.alloc_dyn_lbl();
        let lbl_ge32 = self.alloc_dyn_lbl();
        let lbl_done = self.alloc_dyn_lbl();
        let t_lo = self.alloc_reg()?;
        let t_hi = self.alloc_reg()?;
        let c32 = self.emit_const(32)?;
        self.cur_insts.push(MirInst::new(MirOp::BrIfZero, 0, sh, 0, lbl_nz));
        // sh != 0 -> check sh < 32
        let lt32 = self.alloc_reg()?;
        self.cur_insts.push(MirInst::new(MirOp::CmpLtU, lt32, sh, c32, 0));
        self.cur_insts.push(MirInst::new(MirOp::BrIfZero, 0, lt32, 0, lbl_ge32));
        // 1..=31
        let rsh = self.alloc_reg()?;
        let p1 = self.alloc_reg()?;
        let p2 = self.alloc_reg()?;
        self.cur_insts.push(MirInst::new(MirOp::Sub, rsh, c32, sh, 0));
        if is_shl {
            self.cur_insts.push(MirInst::new(MirOp::Shl, p1, l_hi, sh, 0));
            self.cur_insts.push(MirInst::new(MirOp::ShrU, p2, l_lo, rsh, 0));
            self.cur_insts.push(MirInst::new(MirOp::BitOr, t_hi, p1, p2, 0));
            self.cur_insts.push(MirInst::new(MirOp::Shl, t_lo, l_lo, sh, 0));
        } else {
            let hi_op = if is_signed { MirOp::Shr } else { MirOp::ShrU };
            self.cur_insts.push(MirInst::new(MirOp::ShrU, p1, l_lo, sh, 0));
            self.cur_insts.push(MirInst::new(MirOp::Shl, p2, l_hi, rsh, 0));
            self.cur_insts.push(MirInst::new(MirOp::BitOr, t_lo, p1, p2, 0));
            self.cur_insts.push(MirInst::new(hi_op, t_hi, l_hi, sh, 0));
        }
        self.cur_insts.push(MirInst::new(MirOp::Jmp, 0, 0, 0, lbl_done));
        // sh == 0
        self.cur_insts.push(MirInst::new(MirOp::Label, 0, 0, 0, lbl_nz));
        self.cur_insts.push(MirInst::new(MirOp::Copy, t_lo, l_lo, 0, 0));
        self.cur_insts.push(MirInst::new(MirOp::Copy, t_hi, l_hi, 0, 0));
        self.cur_insts.push(MirInst::new(MirOp::Jmp, 0, 0, 0, lbl_done));
        // 32..=63
        self.cur_insts.push(MirInst::new(MirOp::Label, 0, 0, 0, lbl_ge32));
        let sm = self.alloc_reg()?;
        self.cur_insts.push(MirInst::new(MirOp::Sub, sm, sh, c32, 0));
        if is_shl {
            let z = self.emit_const(0)?;
            self.cur_insts.push(MirInst::new(MirOp::Shl, t_hi, l_lo, sm, 0));
            self.cur_insts.push(MirInst::new(MirOp::Copy, t_lo, z, 0, 0));
        } else if is_signed {
            let s31 = self.emit_const(31)?;
            self.cur_insts.push(MirInst::new(MirOp::Shr, t_lo, l_hi, sm, 0));
            self.cur_insts.push(MirInst::new(MirOp::Shr, t_hi, l_hi, s31, 0));
        } else {
            let z = self.emit_const(0)?;
            self.cur_insts.push(MirInst::new(MirOp::ShrU, t_lo, l_hi, sm, 0));
            self.cur_insts.push(MirInst::new(MirOp::Copy, t_hi, z, 0, 0));
        }
        self.cur_insts.push(MirInst::new(MirOp::Label, 0, 0, 0, lbl_done));
        self.emit_copy(dst_lo, t_lo);
        self.emit_copy(dst_hi, t_hi);
        Ok(())
    }

    fn emit_binop(
        &mut self,
        op: BinOp,
        lhs: u16,
        rhs: u16,
        ty: ScalarTy,
        dst: u16,
    ) -> Result<ScalarTy, String> {
        let is_u = ty.is_unsigned_int();
        self.bb_const.remove(&dst);
        if ty == ScalarTy::F32 {
            return match op {
                BinOp::Add => {
                    self.cur_insts.push(MirInst::new(MirOp::FAdd32, dst, lhs, rhs, 0));
                    Ok(ScalarTy::F32)
                }
                BinOp::Sub => {
                    self.cur_insts.push(MirInst::new(MirOp::FSub32, dst, lhs, rhs, 0));
                    Ok(ScalarTy::F32)
                }
                BinOp::Mul => {
                    self.cur_insts.push(MirInst::new(MirOp::FMul32, dst, lhs, rhs, 0));
                    Ok(ScalarTy::F32)
                }
                BinOp::Div => {
                    self.cur_insts.push(MirInst::new(MirOp::FDiv32, dst, lhs, rhs, 0));
                    Ok(ScalarTy::F32)
                }
                BinOp::Lt => {
                    self.cur_insts.push(MirInst::new(MirOp::FCmpLt32, dst, lhs, rhs, 0));
                    Ok(ScalarTy::Bool)
                }
                BinOp::Gt => {
                    self.cur_insts.push(MirInst::new(MirOp::FCmpLt32, dst, rhs, lhs, 0));
                    Ok(ScalarTy::Bool)
                }
                BinOp::Le => {
                    let nn = self.emit_f32_not_nan_pair(lhs, rhs)?;
                    let gt = self.alloc_reg()?;
                    let z = self.emit_const(0)?;
                    let not_gt = self.alloc_reg()?;
                    self.cur_insts.push(MirInst::new(MirOp::FCmpLt32, gt, rhs, lhs, 0));
                    self.cur_insts.push(MirInst::new(MirOp::CmpEq, not_gt, gt, z, 0));
                    self.cur_insts.push(MirInst::new(MirOp::BitAnd, dst, nn, not_gt, 0));
                    Ok(ScalarTy::Bool)
                }
                BinOp::Ge => {
                    let nn = self.emit_f32_not_nan_pair(lhs, rhs)?;
                    let lt = self.alloc_reg()?;
                    let z = self.emit_const(0)?;
                    let not_lt = self.alloc_reg()?;
                    self.cur_insts.push(MirInst::new(MirOp::FCmpLt32, lt, lhs, rhs, 0));
                    self.cur_insts.push(MirInst::new(MirOp::CmpEq, not_lt, lt, z, 0));
                    self.cur_insts.push(MirInst::new(MirOp::BitAnd, dst, nn, not_lt, 0));
                    Ok(ScalarTy::Bool)
                }
                BinOp::Eq | BinOp::Ne => {
                    let nn = self.emit_f32_not_nan_pair(lhs, rhs)?;
                    let lt = self.alloc_reg()?;
                    let gt = self.alloc_reg()?;
                    let ord = self.alloc_reg()?;
                    let z = self.emit_const(0)?;
                    let eq0 = self.alloc_reg()?;
                    self.cur_insts.push(MirInst::new(MirOp::FCmpLt32, lt, lhs, rhs, 0));
                    self.cur_insts.push(MirInst::new(MirOp::FCmpLt32, gt, rhs, lhs, 0));
                    self.cur_insts.push(MirInst::new(MirOp::BitOr, ord, lt, gt, 0));
                    self.cur_insts.push(MirInst::new(MirOp::CmpEq, eq0, ord, z, 0));
                    if op == BinOp::Eq {
                        self.cur_insts.push(MirInst::new(MirOp::BitAnd, dst, nn, eq0, 0));
                    } else {
                        let eq = self.alloc_reg()?;
                        self.cur_insts.push(MirInst::new(MirOp::BitAnd, eq, nn, eq0, 0));
                        self.cur_insts.push(MirInst::new(MirOp::CmpEq, dst, eq, z, 0));
                    }
                    Ok(ScalarTy::Bool)
                }
                _ => Err(format!("unsupported f32 binop {op:?}")),
            };
        }
        if ty == ScalarTy::F64 {
            let (mir_op, out_ty) = match op {
                BinOp::Add => (MirOp::FAdd64, ScalarTy::F64),
                BinOp::Sub => (MirOp::FSub64, ScalarTy::F64),
                BinOp::Mul => (MirOp::FMul64, ScalarTy::F64),
                BinOp::Div => (MirOp::FDiv64, ScalarTy::F64),
                BinOp::Lt => (MirOp::FCmpLt64, ScalarTy::Bool),
                _ => return Err(format!("unsupported f64 binop {op:?}")),
            };
            self.cur_insts.push(MirInst::new(mir_op, dst, lhs, rhs, 0));
            return Ok(out_ty);
        }
        match op {
            BinOp::Add | BinOp::AddUnchecked => {
                let tmp = self.alloc_reg()?;
                self.cur_insts.push(MirInst::new(MirOp::Add, tmp, lhs, rhs, 0));
                self.emit_normalize(dst, tmp, ty)?;
                Ok(ty)
            }
            BinOp::Sub | BinOp::SubUnchecked => {
                let tmp = self.alloc_reg()?;
                self.cur_insts.push(MirInst::new(MirOp::Sub, tmp, lhs, rhs, 0));
                self.emit_normalize(dst, tmp, ty)?;
                Ok(ty)
            }
            BinOp::Mul | BinOp::MulUnchecked => {
                let tmp = self.alloc_reg()?;
                self.cur_insts.push(MirInst::new(MirOp::Mul, tmp, lhs, rhs, 0));
                self.emit_normalize(dst, tmp, ty)?;
                Ok(ty)
            }
            BinOp::Div => {
                let tmp = self.alloc_reg()?;
                let mop = if is_u { MirOp::DivU } else { MirOp::Div };
                self.cur_insts.push(MirInst::new(mop, tmp, lhs, rhs, 0));
                self.emit_normalize(dst, tmp, ty)?;
                Ok(ty)
            }
            BinOp::Rem => {
                let tmp = self.alloc_reg()?;
                let mop = if is_u { MirOp::RemU } else { MirOp::Rem };
                self.cur_insts.push(MirInst::new(mop, tmp, lhs, rhs, 0));
                self.emit_normalize(dst, tmp, ty)?;
                Ok(ty)
            }
            BinOp::BitAnd => {
                self.cur_insts.push(MirInst::new(MirOp::BitAnd, dst, lhs, rhs, 0));
                Ok(ty)
            }
            BinOp::BitOr => {
                self.cur_insts.push(MirInst::new(MirOp::BitOr, dst, lhs, rhs, 0));
                Ok(ty)
            }
            BinOp::BitXor => {
                self.cur_insts.push(MirInst::new(MirOp::BitXor, dst, lhs, rhs, 0));
                Ok(ty)
            }
            BinOp::Shl | BinOp::ShlUnchecked => {
                let mask_val = match ty.bit_width() {
                    Some(w) => (w - 1) as i64,
                    None => 63,
                };
                let mr = self.emit_const(mask_val)?;
                let sh = self.alloc_reg()?;
                self.cur_insts.push(MirInst::new(MirOp::BitAnd, sh, rhs, mr, 0));
                let tmp = self.alloc_reg()?;
                self.cur_insts.push(MirInst::new(MirOp::Shl, tmp, lhs, sh, 0));
                self.emit_normalize(dst, tmp, ty)?;
                Ok(ty)
            }
            BinOp::Shr | BinOp::ShrUnchecked => {
                let mask_val = match ty.bit_width() {
                    Some(w) => (w - 1) as i64,
                    None => 63,
                };
                let mr = self.emit_const(mask_val)?;
                let sh = self.alloc_reg()?;
                self.cur_insts.push(MirInst::new(MirOp::BitAnd, sh, rhs, mr, 0));
                let tmp = self.alloc_reg()?;
                let mop = if is_u { MirOp::ShrU } else { MirOp::Shr };
                self.cur_insts.push(MirInst::new(mop, tmp, lhs, sh, 0));
                self.emit_normalize(dst, tmp, ty)?;
                Ok(ty)
            }
            BinOp::Eq => {
                self.cur_insts.push(MirInst::new(MirOp::CmpEq, dst, lhs, rhs, 0));
                Ok(ScalarTy::Bool)
            }
            BinOp::Ne => {
                self.cur_insts.push(MirInst::new(MirOp::CmpNe, dst, lhs, rhs, 0));
                Ok(ScalarTy::Bool)
            }
            BinOp::Lt => {
                let mop = if is_u { MirOp::CmpLtU } else { MirOp::CmpLt };
                self.cur_insts.push(MirInst::new(mop, dst, lhs, rhs, 0));
                Ok(ScalarTy::Bool)
            }
            BinOp::Le => {
                let mop = if is_u { MirOp::CmpLeU } else { MirOp::CmpLe };
                self.cur_insts.push(MirInst::new(mop, dst, lhs, rhs, 0));
                Ok(ScalarTy::Bool)
            }
            BinOp::Gt => {
                let mop = if is_u { MirOp::CmpGtU } else { MirOp::CmpGt };
                self.cur_insts.push(MirInst::new(mop, dst, lhs, rhs, 0));
                Ok(ScalarTy::Bool)
            }
            BinOp::Ge => {
                let mop = if is_u { MirOp::CmpGeU } else { MirOp::CmpGe };
                self.cur_insts.push(MirInst::new(mop, dst, lhs, rhs, 0));
                Ok(ScalarTy::Bool)
            }
            _ => Err(format!("unsupported binop {op:?}")),
        }
    }

    fn lower_assign(&mut self, place: &Place<'tcx>, rvalue: &Rvalue<'tcx>) -> Result<(), String> {
        if place.projection.len() == 1 && place.projection[0] == PlaceElem::Deref {
            let ptr_ty = *self
                .local_ty
                .get(&place.local.as_u32())
                .ok_or_else(|| "untyped store ptr".to_string())?;
            let ScalarTy::Ptr(pt) = ptr_ty else {
                return Err("store through non-ptr".into());
            };
            let ptr_r = self.reg_for_local(place.local)?;
            let (val_lo, val_hi, _, _) = match rvalue {
                Rvalue::Use(op, _) => self.lower_operand(op)?,
                _ => return Err(format!("unsupported deref store rvalue {rvalue:?}")),
            };
            if self.is_mcu_32bit && matches!(pt, PointeeTy::I64 | PointeeTy::U64) {
                let vh = val_hi.ok_or("missing hi reg for 64-bit store")?;
                let four = self.emit_const(4)?;
                let p4 = self.alloc_reg()?;
                self.cur_insts.push(MirInst::new(MirOp::Store32, 0, ptr_r, val_lo, 0));
                self.cur_insts.push(MirInst::new(MirOp::Add, p4, ptr_r, four, 0));
                self.cur_insts.push(MirInst::new(MirOp::Store32, 0, p4, vh, 0));
                return Ok(());
            }
            let sop = self.store_op(pt);
            self.cur_insts.push(MirInst::new(sop, 0, ptr_r, val_lo, 0));
            return Ok(());
        }
        if !place.projection.is_empty() {
            return Err(format!("unsupported assign place {place:?}"));
        }

        let loc_idx = place.local.as_u32();
        if let Rvalue::BinaryOp(
            op @ (BinOp::AddWithOverflow | BinOp::SubWithOverflow | BinOp::MulWithOverflow),
            pair,
        ) = rvalue
        {
            let (lhs_op, rhs_op) = &**pair;
            let &(val_r, ovf_r, inner_ty) = self
                .tuple_val_reg
                .get(&loc_idx)
                .ok_or_else(|| format!("missing checked tuple _{loc_idx}"))?;
            let (l, _, _, _) = self.lower_operand(lhs_op)?;
            let (r, _, _, _) = self.lower_operand(rhs_op)?;
            let base = match op {
                BinOp::AddWithOverflow => BinOp::Add,
                BinOp::SubWithOverflow => BinOp::Sub,
                BinOp::MulWithOverflow => BinOp::Mul,
                _ => unreachable!(),
            };
            self.emit_binop(base, l, r, inner_ty, val_r)?;
            self.cur_insts.push(MirInst::new(MirOp::ConstI64, ovf_r, 0, 0, 0));
            self.bb_const.insert(ovf_r, 0);
            return Ok(());
        }

        let dst_ty = *self
            .local_ty
            .get(&loc_idx)
            .ok_or_else(|| format!("untyped assign dst _{loc_idx}"))?;
        let dst = self.reg_for_local(place.local)?;
        let dst_hi = if dst_ty.is_pair64(self.is_mcu_32bit) {
            Some(self.hi_for_local(place.local)?)
        } else {
            None
        };

        match rvalue {
            Rvalue::Use(op, _) | Rvalue::Repeat(op, _) => {
                let (src_lo, src_hi, _, _) = self.lower_operand(op)?;
                self.emit_copy(dst, src_lo);
                if let Some(dh) = dst_hi {
                    let sh = src_hi.ok_or("missing src_hi for 64-bit copy")?;
                    self.emit_copy(dh, sh);
                }
            }
            Rvalue::CopyForDeref(p) => {
                let (src_lo, src_hi, _) = self.lower_place_read(p)?;
                self.emit_copy(dst, src_lo);
                if let Some(dh) = dst_hi {
                    let sh = src_hi.ok_or("missing src_hi for 64-bit copy_for_deref")?;
                    self.emit_copy(dh, sh);
                }
            }
            Rvalue::BinaryOp(op, pair) => {
                let (lhs_op, rhs_op) = &**pair;
                let (l_lo, l_hi, lty, _) = self.lower_operand(lhs_op)?;
                let (r_lo, r_hi, _, r_cv) = self.lower_operand(rhs_op)?;
                if lty.is_pair64(self.is_mcu_32bit) {
                    let lh = l_hi.ok_or("missing l_hi for 64-bit binop")?;
                    let rh = r_hi.unwrap_or_else(|| r_lo); // unused for shifts
                    self.emit_pair64_binop(*op, l_lo, lh, r_lo, rh, r_cv, lty, dst, dst_hi)?;
                } else {
                    self.emit_binop(*op, l_lo, r_lo, lty, dst)?;
                }
            }
            Rvalue::UnaryOp(UnOp::Not, op) => {
                let (src_lo, src_hi, sty, _) = self.lower_operand(op)?;
                self.bb_const.remove(&dst);
                if sty == ScalarTy::Bool {
                    let z = self.emit_const(0)?;
                    self.cur_insts.push(MirInst::new(MirOp::CmpEq, dst, src_lo, z, 0));
                } else if sty.is_pair64(self.is_mcu_32bit) {
                    let dh = dst_hi.ok_or("missing dst_hi for 64-bit not")?;
                    let sh = src_hi.ok_or("missing src_hi for 64-bit not")?;
                    let ones = self.emit_const(-1)?;
                    self.cur_insts.push(MirInst::new(MirOp::BitXor, dst, src_lo, ones, 0));
                    self.cur_insts.push(MirInst::new(MirOp::BitXor, dh, sh, ones, 0));
                    self.bb_const.remove(&dh);
                } else {
                    let ones = self.emit_const(-1)?;
                    let tmp = self.alloc_reg()?;
                    self.cur_insts.push(MirInst::new(MirOp::BitXor, tmp, src_lo, ones, 0));
                    self.emit_normalize(dst, tmp, dst_ty)?;
                }
            }
            Rvalue::UnaryOp(UnOp::Neg, op) => {
                let (src_lo, src_hi, sty, _) = self.lower_operand(op)?;
                self.bb_const.remove(&dst);
                if sty == ScalarTy::F32 {
                    let sign_bit = self.emit_const(0x8000_0000u32 as i32 as i64)?;
                    self.cur_insts.push(MirInst::new(MirOp::BitXor, dst, src_lo, sign_bit, 0));
                } else if sty.is_pair64(self.is_mcu_32bit) {
                    let dh = dst_hi.ok_or("missing dst_hi for 64-bit neg")?;
                    let sh = src_hi.ok_or("missing src_hi for 64-bit neg")?;
                    let z = self.emit_const(0)?;
                    let borrow = self.alloc_reg()?;
                    let nlo = self.alloc_reg()?;
                    let nhi0 = self.alloc_reg()?;
                    self.cur_insts.push(MirInst::new(MirOp::CmpNe, borrow, src_lo, z, 0));
                    self.cur_insts.push(MirInst::new(MirOp::Neg, nlo, src_lo, 0, 0));
                    self.cur_insts.push(MirInst::new(MirOp::Neg, nhi0, sh, 0, 0));
                    self.cur_insts.push(MirInst::new(MirOp::Sub, dh, nhi0, borrow, 0));
                    self.emit_copy(dst, nlo);
                    self.bb_const.remove(&dh);
                } else {
                    let tmp = self.alloc_reg()?;
                    self.cur_insts.push(MirInst::new(MirOp::Neg, tmp, src_lo, 0, 0));
                    self.emit_normalize(dst, tmp, dst_ty)?;
                }
            }
            Rvalue::Cast(
                CastKind::IntToInt
                | CastKind::PtrToPtr
                | CastKind::PointerExposeProvenance
                | CastKind::PointerWithExposedProvenance
                | CastKind::Transmute,
                op,
                _,
            ) => {
                let (src_lo, src_hi, src_ty, _) = self.lower_operand(op)?;
                if dst_ty.is_pair64(self.is_mcu_32bit) {
                    let dh = dst_hi.ok_or("missing dst_hi for cast to 64-bit")?;
                    if src_ty.is_pair64(self.is_mcu_32bit) {
                        let sh = src_hi.ok_or("missing src_hi for 64-bit cast")?;
                        self.emit_copy(dst, src_lo);
                        self.emit_copy(dh, sh);
                    } else if src_ty.is_signed_int() {
                        let s31 = self.emit_const(31)?;
                        let norm = self.alloc_reg()?;
                        self.emit_normalize(norm, src_lo, src_ty)?;
                        self.emit_copy(dst, norm);
                        self.cur_insts.push(MirInst::new(MirOp::Shr, dh, norm, s31, 0));
                        self.bb_const.remove(&dh);
                    } else {
                        let z = self.emit_const(0)?;
                        self.emit_normalize(dst, src_lo, src_ty)?;
                        self.emit_copy(dh, z);
                    }
                } else {
                    self.emit_normalize(dst, src_lo, dst_ty)?;
                }
            }
            Rvalue::Cast(CastKind::IntToFloat, op, _) if self.allow_f32_hw && dst_ty == ScalarTy::F32 => {
                let (src_lo, _, src_ty, _) = self.lower_operand(op)?;
                if src_ty.is_pair64(self.is_mcu_32bit) {
                    return Err("64-bit int to f32 unsupported on MCU".into());
                }
                self.cur_insts.push(MirInst::new(MirOp::I32ToF32, dst, src_lo, 0, 0));
                self.bb_const.remove(&dst);
            }
            Rvalue::Cast(CastKind::FloatToInt, op, _) if self.allow_f32_hw => {
                let (src_lo, _, src_ty, _) = self.lower_operand(op)?;
                if src_ty != ScalarTy::F32 || dst_ty.is_pair64(self.is_mcu_32bit) {
                    return Err("unsupported MCU float->int cast".into());
                }
                let tmp = self.alloc_reg()?;
                self.cur_insts.push(MirInst::new(MirOp::F32ToI32, tmp, src_lo, 0, 0));
                self.emit_normalize(dst, tmp, dst_ty)?;
            }
            Rvalue::Cast(CastKind::IntToFloat, op, _) if !self.is_mcu_32bit && dst_ty == ScalarTy::F64 => {
                let (src_lo, _, _, _) = self.lower_operand(op)?;
                self.cur_insts.push(MirInst::new(MirOp::I64ToF64, dst, src_lo, 0, 0));
                self.bb_const.remove(&dst);
            }
            Rvalue::Cast(CastKind::FloatToInt, op, _) if !self.is_mcu_32bit => {
                let (src_lo, _, _, _) = self.lower_operand(op)?;
                let tmp = self.alloc_reg()?;
                self.cur_insts.push(MirInst::new(MirOp::F64ToI64, tmp, src_lo, 0, 0));
                self.emit_normalize(dst, tmp, dst_ty)?;
            }
            _ => return Err(format!("unsupported rvalue {rvalue:?}")),
        }
        Ok(())
    }

    fn lower_call(
        &mut self,
        func: &Operand<'tcx>,
        args: &[Spanned<Operand<'tcx>>],
        destination: &Place<'tcx>,
        target: Option<BasicBlock>,
        bb_to_lbl: &HashMap<BasicBlock, i64>,
    ) -> Result<(), String> {
        let (def_id, substs) = match func {
            Operand::Constant(c) => match c.const_.ty().kind() {
                TyKind::FnDef(did, s) => {
                    let args = if self.inst_args.is_empty() {
                        s.skip_binder()
                    } else {
                        self.tcx.instantiate_and_normalize_erasing_regions(
                            self.inst_args,
                            ty::TypingEnv::fully_monomorphized_no_rigid_aliases(),
                            ty::EarlyBinder::bind(self.tcx, s.skip_binder()),
                        )
                    };
                    (did, args)
                }
                _ => return Err("indirect call unsupported".into()),
            },
            _ => return Err("non-const call callee unsupported".into()),
        };
        let path = self.tcx.def_path(def_id).to_string_no_crate_verbose();
        let dst_loc = destination.local.as_u32();

        if path.ends_with("::black_box") && args.len() == 1 {
            let (a0, a0_hi, _, _) = self.lower_operand(&args[0].node)?;
            if self.local_ty.get(&dst_loc) != Some(&ScalarTy::Unit) {
                let dst = self.reg_for_local(destination.local)?;
                self.emit_copy(dst, a0);
                if let Some(ah) = a0_hi {
                    let dh = self.hi_for_local(destination.local)?;
                    self.emit_copy(dh, ah);
                }
            }
        } else if path.ends_with("::read_volatile") && args.len() == 1 {
            let (ptr_r, _, ptr_ty, _) = self.lower_operand(&args[0].node)?;
            let ScalarTy::Ptr(pt) = ptr_ty else {
                return Err("read_volatile non-ptr".into());
            };
            let dst = self.reg_for_local(destination.local)?;
            let lop = self.load_op(pt);
            if self.is_mcu_32bit && matches!(pt, PointeeTy::I64 | PointeeTy::U64) {
                let dh = self.hi_for_local(destination.local)?;
                let four = self.emit_const(4)?;
                let p4 = self.alloc_reg()?;
                self.cur_insts.push(MirInst::new(MirOp::Load32, dst, ptr_r, 0, 0));
                self.cur_insts.push(MirInst::new(MirOp::Add, p4, ptr_r, four, 0));
                self.cur_insts.push(MirInst::new(MirOp::Load32, dh, p4, 0, 0));
                self.bb_const.remove(&dh);
            } else {
                self.cur_insts.push(MirInst::new(lop, dst, ptr_r, 0, 0));
            }
            self.bb_const.remove(&dst);
        } else if path.ends_with("::write_volatile") && args.len() == 2 {
            let (ptr_r, _, ptr_ty, _) = self.lower_operand(&args[0].node)?;
            let (val_lo, val_hi, _, _) = self.lower_operand(&args[1].node)?;
            let ScalarTy::Ptr(pt) = ptr_ty else {
                return Err("write_volatile non-ptr".into());
            };
            let sop = self.store_op(pt);
            if self.is_mcu_32bit && matches!(pt, PointeeTy::I64 | PointeeTy::U64) {
                let vh = val_hi.ok_or("missing hi reg for volatile u64 store")?;
                let four = self.emit_const(4)?;
                let p4 = self.alloc_reg()?;
                self.cur_insts.push(MirInst::new(MirOp::Store32, 0, ptr_r, val_lo, 0));
                self.cur_insts.push(MirInst::new(MirOp::Add, p4, ptr_r, four, 0));
                self.cur_insts.push(MirInst::new(MirOp::Store32, 0, p4, vh, 0));
            } else {
                self.cur_insts.push(MirInst::new(sop, 0, ptr_r, val_lo, 0));
            }
        } else if args.len() == 2
            && (path.ends_with("::wrapping_add")
                || path.ends_with("::wrapping_sub")
                || path.ends_with("::wrapping_mul"))
        {
            let (a0, a0_hi, t0, _) = self.lower_operand(&args[0].node)?;
            let (a1, a1_hi, _, a1_cv) = self.lower_operand(&args[1].node)?;
            let dst = self.reg_for_local(destination.local)?;
            let bop = if path.ends_with("::wrapping_add") {
                BinOp::Add
            } else if path.ends_with("::wrapping_sub") {
                BinOp::Sub
            } else {
                BinOp::Mul
            };
            if t0.is_pair64(self.is_mcu_32bit) {
                let dh = self.hi_for_local(destination.local)?;
                self.emit_pair64_binop(
                    bop,
                    a0,
                    a0_hi.ok_or("missing a0_hi")?,
                    a1,
                    a1_hi.ok_or("missing a1_hi")?,
                    a1_cv,
                    t0,
                    dst,
                    Some(dh),
                )?;
            } else {
                self.emit_binop(bop, a0, a1, t0, dst)?;
            }
        } else if args.len() == 2
            && (path.ends_with("::wrapping_shl") || path.ends_with("::wrapping_shr"))
        {
            let (a0, a0_hi, t0, _) = self.lower_operand(&args[0].node)?;
            let (a1, _, _, a1_cv) = self.lower_operand(&args[1].node)?;
            let dst = self.reg_for_local(destination.local)?;
            let bop = if path.ends_with("::wrapping_shl") {
                BinOp::Shl
            } else {
                BinOp::Shr
            };
            if t0.is_pair64(self.is_mcu_32bit) {
                let dh = self.hi_for_local(destination.local)?;
                self.emit_pair64_binop(
                    bop,
                    a0,
                    a0_hi.ok_or("missing a0_hi")?,
                    a1,
                    a1,
                    a1_cv,
                    t0,
                    dst,
                    Some(dh),
                )?;
            } else {
                self.emit_binop(bop, a0, a1, t0, dst)?;
            }
        } else if args.len() == 1 && path.ends_with("::wrapping_neg") {
            let (a0, a0_hi, t0, _) = self.lower_operand(&args[0].node)?;
            let dst = self.reg_for_local(destination.local)?;
            if t0.is_pair64(self.is_mcu_32bit) {
                let dh = self.hi_for_local(destination.local)?;
                let sh = a0_hi.ok_or("missing a0_hi")?;
                let z = self.emit_const(0)?;
                let borrow = self.alloc_reg()?;
                let nlo = self.alloc_reg()?;
                let nhi0 = self.alloc_reg()?;
                self.cur_insts.push(MirInst::new(MirOp::CmpNe, borrow, a0, z, 0));
                self.cur_insts.push(MirInst::new(MirOp::Neg, nlo, a0, 0, 0));
                self.cur_insts.push(MirInst::new(MirOp::Neg, nhi0, sh, 0, 0));
                self.cur_insts.push(MirInst::new(MirOp::Sub, dh, nhi0, borrow, 0));
                self.emit_copy(dst, nlo);
                self.bb_const.remove(&dst);
                self.bb_const.remove(&dh);
            } else {
                let tmp = self.alloc_reg()?;
                self.cur_insts.push(MirInst::new(MirOp::Neg, tmp, a0, 0, 0));
                self.emit_normalize(dst, tmp, t0)?;
            }
        } else if args.len() == 2
            && (path.ends_with("::rotate_left") || path.ends_with("::rotate_right"))
        {
            let (a0, a0_hi, t0, _) = self.lower_operand(&args[0].node)?;
            let (a1, _, _, _) = self.lower_operand(&args[1].node)?;
            let dst = self.reg_for_local(destination.local)?;
            if t0.is_pair64(self.is_mcu_32bit) {
                let dh = self.hi_for_local(destination.local)?;
                let lh = a0_hi.ok_or("missing a0_hi for rotate64")?;
                let m63 = self.emit_const(63)?;
                let c64 = self.emit_const(64)?;
                let sh = self.alloc_reg()?;
                let rev = self.alloc_reg()?;
                let revm = self.alloc_reg()?;
                self.cur_insts.push(MirInst::new(MirOp::BitAnd, sh, a1, m63, 0));
                self.cur_insts.push(MirInst::new(MirOp::Sub, rev, c64, sh, 0));
                self.cur_insts.push(MirInst::new(MirOp::BitAnd, revm, rev, m63, 0));
                let p1l = self.alloc_reg()?;
                let p1h = self.alloc_reg()?;
                let p2l = self.alloc_reg()?;
                let p2h = self.alloc_reg()?;
                if path.ends_with("::rotate_right") {
                    self.emit_dyn_shift64(false, false, a0, lh, sh, p1l, p1h)?;
                    self.emit_dyn_shift64(true, false, a0, lh, revm, p2l, p2h)?;
                } else {
                    self.emit_dyn_shift64(true, false, a0, lh, sh, p1l, p1h)?;
                    self.emit_dyn_shift64(false, false, a0, lh, revm, p2l, p2h)?;
                }
                self.cur_insts.push(MirInst::new(MirOp::BitOr, dst, p1l, p2l, 0));
                self.cur_insts.push(MirInst::new(MirOp::BitOr, dh, p1h, p2h, 0));
                self.bb_const.remove(&dst);
                self.bb_const.remove(&dh);
            } else {
                let w = t0.bit_width().unwrap_or(32) as i64;
                let mr = self.emit_const(w - 1)?;
                let sh = self.alloc_reg()?;
                self.cur_insts.push(MirInst::new(MirOp::BitAnd, sh, a1, mr, 0));
                let wr = self.emit_const(w)?;
                let rev = self.alloc_reg()?;
                self.cur_insts.push(MirInst::new(MirOp::Sub, rev, wr, sh, 0));
                let revm = self.alloc_reg()?;
                self.cur_insts.push(MirInst::new(MirOp::BitAnd, revm, rev, mr, 0));
                let p1 = self.alloc_reg()?;
                let p2 = self.alloc_reg()?;
                let comb = self.alloc_reg()?;
                if path.ends_with("::rotate_right") {
                    self.cur_insts.push(MirInst::new(MirOp::ShrU, p1, a0, sh, 0));
                    self.cur_insts.push(MirInst::new(MirOp::Shl, p2, a0, revm, 0));
                } else {
                    self.cur_insts.push(MirInst::new(MirOp::Shl, p1, a0, sh, 0));
                    self.cur_insts.push(MirInst::new(MirOp::ShrU, p2, a0, revm, 0));
                }
                self.cur_insts.push(MirInst::new(MirOp::BitOr, comb, p1, p2, 0));
                self.emit_normalize(dst, comb, t0)?;
            }
        } else {
            let instance = Instance::try_resolve(
                self.tcx,
                ty::TypingEnv::fully_monomorphized_no_rigid_aliases(),
                def_id,
                substs,
            )
            .map_err(|_| format!("unresolvable call {path}"))?
            .ok_or_else(|| format!("abstract call {path}"))?;
            let sym = self.tcx.symbol_name(instance).name.to_string();
            if !self.valid_symbols.contains(&sym) {
                return Err(format!("external/unsupported callee {sym} ({path})"));
            }
            let mut slot = 0usize;
            for sp in args {
                let (ar, a_hi, aty, _) = self.lower_operand(&sp.node)?;
                if aty.is_pair64(self.is_mcu_32bit) {
                    if self.abi.is_thumb() || self.abi.is_xtensa() {
                        slot = (slot + 1) & !1;
                    }
                    if slot + 2 > MAX_PARAMS {
                        return Err(format!("callee {sym} exceeds {MAX_PARAMS} arg slots"));
                    }
                    let ah = a_hi.ok_or("missing a_hi for 64-bit call arg")?;
                    self.cur_insts.push(MirInst::new(MirOp::Arg, 0, ar, 0, slot as i64));
                    self.cur_insts.push(MirInst::new(MirOp::Arg, 0, ah, 0, (slot + 1) as i64));
                    slot += 2;
                } else if aty == ScalarTy::F32 {
                    return Err(format!("f32 call arg to {sym} unsupported yet"));
                } else {
                    if slot >= MAX_PARAMS {
                        return Err(format!("callee {sym} has > {MAX_PARAMS} args"));
                    }
                    self.cur_insts.push(MirInst::new(MirOp::Arg, 0, ar, 0, slot as i64));
                    slot += 1;
                }
            }
            let dst = if self.local_ty.get(&dst_loc) == Some(&ScalarTy::Unit) {
                self.alloc_reg()?
            } else {
                let dty = *self.local_ty.get(&dst_loc).unwrap_or(&ScalarTy::U32);
                if dty.is_pair64(self.is_mcu_32bit) || dty == ScalarTy::F32 {
                    return Err(format!("call returning {dty:?} unsupported yet"));
                }
                self.reg_for_local(destination.local)?
            };
            let call_idx = self.cur_insts.len();
            self.cur_insts.push(MirInst::new(MirOp::Call, dst, 0, 0, 0));
            self.cur_calls.push((call_idx, sym));
            self.bb_const.clear();
        }

        if let Some(tbb) = target {
            let lbl = *bb_to_lbl
                .get(&tbb)
                .ok_or_else(|| format!("missing target bb {tbb:?}"))?;
            self.cur_insts.push(MirInst::new(MirOp::Jmp, 0, 0, 0, lbl));
        }
        Ok(())
    }
}

fn lower_instance<'tcx>(
    tcx: TyCtxt<'tcx>,
    instance: Instance<'tcx>,
    symbol: String,
    abi: TargetAbi,
    valid_symbols: &HashSet<String>,
) -> Result<LoweredFn, String> {
    let is_mcu_32bit = abi.is_mcu();
    let allow_f32_hw = abi == TargetAbi::Thumbv7em;
    let body: &Body<'tcx> = tcx.instance_mir(instance.def);
    let arg_count = body.arg_count;
    if arg_count > MAX_PARAMS {
        return Err(format!("{symbol}: {arg_count} params > {MAX_PARAMS}"));
    }

    let mut lowerer = FnLowerer::new(tcx, instance.args, abi, valid_symbols);

    for (loc, decl) in body.local_decls.iter_enumerated() {
        let idx = loc.as_u32();
        let l_ty = lowerer.subst_ty(decl.ty);
        if let Some(sty) = ScalarTy::from_ty(l_ty, is_mcu_32bit, allow_f32_hw) {
            lowerer.local_ty.insert(idx, sty);
            let _ = lowerer.reg_for_local(loc)?;
            if sty.is_pair64(is_mcu_32bit) {
                let _ = lowerer.hi_for_local(loc)?;
            }
        } else if let Some(inner) = is_checked_arith_tuple(l_ty, is_mcu_32bit, allow_f32_hw) {
            let vr = lowerer.alloc_reg()?;
            let or = lowerer.alloc_reg()?;
            lowerer.tuple_val_reg.insert(idx, (vr, or, inner));
        } else {
            return Err(format!("{symbol}: unsupported local _{idx}: {l_ty}"));
        }
    }

    let mut bbs: Vec<BasicBlock> = Vec::new();
    let mut visited: HashSet<BasicBlock> = HashSet::new();
    let mut stack: Vec<BasicBlock> = vec![BasicBlock::from_u32(0)];
    while let Some(bb) = stack.pop() {
        if !visited.insert(bb) {
            continue;
        }
        let data = &body.basic_blocks[bb];
        if data.is_cleanup {
            continue;
        }
        bbs.push(bb);
        match &data.terminator.kind {
            TerminatorKind::Goto { target, .. }
            | TerminatorKind::Assert { target, .. }
            | TerminatorKind::Drop { target, .. } => stack.push(*target),
            TerminatorKind::Call { target: Some(t), .. } => stack.push(*t),
            TerminatorKind::SwitchInt { targets, .. } => {
                stack.push(targets.otherwise());
                for (_, t) in targets.iter() {
                    stack.push(t);
                }
            }
            TerminatorKind::FalseEdge { real_target, .. } => stack.push(*real_target),
            TerminatorKind::FalseUnwind { real_target, .. } => stack.push(*real_target),
            _ => {}
        }
    }
    bbs.sort_by_key(|b| b.as_u32());
    if bbs.len() > MAX_LABELS {
        return Err(format!("{symbol}: {} basic blocks > {MAX_LABELS}", bbs.len()));
    }
    let mut bb_to_lbl: HashMap<BasicBlock, i64> = HashMap::new();
    for (i, &bb) in bbs.iter().enumerate() {
        bb_to_lbl.insert(bb, i as i64);
    }

    // Emit incoming ABI parameters (tracking 64-bit pair slots and VFP s0..s15 separately).
    let mut int_slot = 0usize;
    let mut f32_slot = 0usize;
    let mut hdr_tmp = MirFuncHeader {
        inst_offset: 0,
        inst_count: 0,
        param_count: 0,
        reg_count: 0,
        flags: 0,
    };
    for arg_i in 0..arg_count {
        let loc = Local::from_usize(arg_i + 1);
        let pty = *lowerer
            .local_ty
            .get(&loc.as_u32())
            .ok_or_else(|| format!("{symbol}: missing param _{} type", arg_i + 1))?;
        let r = lowerer.reg_for_local(loc)?;
        if allow_f32_hw && pty == ScalarTy::F32 {
            if f32_slot >= 16 {
                return Err(format!("{symbol}: > 16 f32 params"));
            }
            lowerer
                .cur_insts
                .push(MirInst::new(MirOp::FParam32, r, 0, 0, f32_slot as i64));
            f32_slot += 1;
        } else if pty.is_pair64(is_mcu_32bit) {
            if abi.is_thumb() || abi.is_xtensa() {
                int_slot = (int_slot + 1) & !1;
            }
            if int_slot + 2 > MAX_PARAMS {
                return Err(format!("{symbol}: > {MAX_PARAMS} integer ABI slots"));
            }
            let r_hi = lowerer.hi_for_local(loc)?;
            lowerer
                .cur_insts
                .push(MirInst::new(MirOp::Param, r, 0, 0, int_slot as i64));
            lowerer
                .cur_insts
                .push(MirInst::new(MirOp::Param, r_hi, 0, 0, (int_slot + 1) as i64));
            int_slot += 2;
        } else {
            if int_slot >= MAX_PARAMS {
                return Err(format!("{symbol}: > {MAX_PARAMS} integer ABI slots"));
            }
            lowerer
                .cur_insts
                .push(MirInst::new(MirOp::Param, r, 0, 0, int_slot as i64));
            if is_mcu_32bit {
                if let Some(m) = pty.narrow_unsigned_mask() {
                    if int_slot < 4 {
                        hdr_tmp.set_param_narrow_mask(int_slot, m);
                    } else {
                        lowerer.emit_normalize(r, r, pty)?;
                    }
                } else {
                    lowerer.emit_normalize(r, r, pty)?;
                }
            } else {
                lowerer.emit_normalize(r, r, pty)?;
            }
            int_slot += 1;
        }
    }

    let ret_ty = *lowerer.local_ty.get(&0).unwrap_or(&ScalarTy::Unit);

    for &bb in &bbs {
        let lbl = bb_to_lbl[&bb];
        lowerer.bb_const.clear();
        lowerer
            .cur_insts
            .push(MirInst::new(MirOp::Label, 0, 0, 0, lbl));
        let data = &body.basic_blocks[bb];
        for stmt in &data.statements {
            match &stmt.kind {
                StatementKind::Assign(assign) => {
                    let (place, rvalue) = &**assign;
                    lowerer.lower_assign(place, rvalue)?;
                }
                StatementKind::StorageLive(_)
                | StatementKind::StorageDead(_)
                | StatementKind::StorageAlloc(_)
                | StatementKind::FakeRead(_)
                | StatementKind::Nop
                | StatementKind::PlaceMention(_)
                | StatementKind::ConstEvalCounter
                | StatementKind::AscribeUserType(..) => {}
                other => return Err(format!("{symbol}: unsupported statement {other:?}")),
            }
        }
        match &data.terminator.kind {
            TerminatorKind::Goto { target, .. }
            | TerminatorKind::Assert { target, .. }
            | TerminatorKind::Drop { target, .. } => {
                if let Some(&tl) = bb_to_lbl.get(target) {
                    lowerer.cur_insts.push(MirInst::new(MirOp::Jmp, 0, 0, 0, tl));
                }
            }
            TerminatorKind::FalseEdge { real_target, .. }
            | TerminatorKind::FalseUnwind { real_target, .. } => {
                if let Some(&tl) = bb_to_lbl.get(real_target) {
                    lowerer.cur_insts.push(MirInst::new(MirOp::Jmp, 0, 0, 0, tl));
                }
            }
            TerminatorKind::Return => {
                let r0 = lowerer.reg_for_local(Local::from_u32(0))?;
                if allow_f32_hw && ret_ty == ScalarTy::F32 {
                    lowerer.cur_insts.push(MirInst::new(MirOp::FRet32, 0, r0, 0, 0));
                } else if ret_ty.is_pair64(is_mcu_32bit) {
                    let r0_hi = lowerer.hi_for_local(Local::from_u32(0))?;
                    lowerer.cur_insts.push(MirInst::new(MirOp::Ret2, 0, r0, r0_hi, 0));
                } else {
                    lowerer.cur_insts.push(MirInst::new(MirOp::Ret, 0, r0, 0, 0));
                }
            }
            TerminatorKind::SwitchInt { discr, targets } => {
                let (dr, dr_hi, dty, _) = lowerer.lower_operand(discr)?;
                let mut pairs: Vec<(u128, BasicBlock)> = targets.iter().collect();
                let otherwise = targets.otherwise();
                if dty == ScalarTy::Bool && pairs.len() == 1 && pairs[0].0 == 0 {
                    let false_lbl = bb_to_lbl[&pairs[0].1];
                    let true_lbl = bb_to_lbl[&otherwise];
                    lowerer.cur_insts.push(MirInst::new(MirOp::BrIfZero, 0, dr, 0, false_lbl));
                    lowerer.cur_insts.push(MirInst::new(MirOp::Jmp, 0, 0, 0, true_lbl));
                } else if dty.is_pair64(is_mcu_32bit) {
                    let dh = dr_hi.ok_or("missing dr_hi in 64-bit SwitchInt")?;
                    for (val, tbb) in pairs.drain(..) {
                        let tl = bb_to_lbl[&tbb];
                        let clo = lowerer.emit_const((val as u32) as i32 as i64)?;
                        let chi = lowerer.emit_const(((val as u64 >> 32) as u32) as i32 as i64)?;
                        let e0 = lowerer.alloc_reg()?;
                        let e1 = lowerer.alloc_reg()?;
                        let eq = lowerer.alloc_reg()?;
                        let z = lowerer.emit_const(0)?;
                        let ne = lowerer.alloc_reg()?;
                        lowerer.cur_insts.push(MirInst::new(MirOp::CmpEq, e0, dr, clo, 0));
                        lowerer.cur_insts.push(MirInst::new(MirOp::CmpEq, e1, dh, chi, 0));
                        lowerer.cur_insts.push(MirInst::new(MirOp::BitAnd, eq, e0, e1, 0));
                        lowerer.cur_insts.push(MirInst::new(MirOp::CmpEq, ne, eq, z, 0));
                        lowerer.cur_insts.push(MirInst::new(MirOp::BrIfZero, 0, ne, 0, tl));
                    }
                    let ol = bb_to_lbl[&otherwise];
                    lowerer.cur_insts.push(MirInst::new(MirOp::Jmp, 0, 0, 0, ol));
                } else {
                    for (val, tbb) in pairs.drain(..) {
                        let tl = bb_to_lbl[&tbb];
                        let iv = if is_mcu_32bit {
                            (val as u32) as i32 as i64
                        } else {
                            val as i64
                        };
                        let cv = lowerer.emit_const(iv)?;
                        let ne = lowerer.alloc_reg()?;
                        lowerer.cur_insts.push(MirInst::new(MirOp::CmpNe, ne, dr, cv, 0));
                        lowerer.cur_insts.push(MirInst::new(MirOp::BrIfZero, 0, ne, 0, tl));
                    }
                    let ol = bb_to_lbl[&otherwise];
                    lowerer.cur_insts.push(MirInst::new(MirOp::Jmp, 0, 0, 0, ol));
                }
            }
            TerminatorKind::Call {
                func,
                args,
                destination,
                target,
                ..
            } => {
                lowerer.lower_call(func, args, destination, *target, &bb_to_lbl)?;
            }
            TerminatorKind::Unreachable => {
                let z = lowerer.emit_const(0)?;
                if allow_f32_hw && ret_ty == ScalarTy::F32 {
                    lowerer.cur_insts.push(MirInst::new(MirOp::FRet32, 0, z, 0, 0));
                } else if ret_ty.is_pair64(is_mcu_32bit) {
                    lowerer.cur_insts.push(MirInst::new(MirOp::Ret2, 0, z, z, 0));
                } else {
                    lowerer.cur_insts.push(MirInst::new(MirOp::Ret, 0, z, 0, 0));
                }
            }
            other => return Err(format!("{symbol}: unsupported terminator {other:?}")),
        }
    }

    compact_labels(&mut lowerer.cur_insts, &mut lowerer.cur_calls)?;

    Ok(LoweredFn {
        symbol,
        param_count: int_slot as u16,
        reg_count: lowerer.next_reg,
        flags: hdr_tmp.flags,
        insts: lowerer.cur_insts,
        call_sites: lowerer.cur_calls,
    })
}

fn compact_labels(
    insts: &mut Vec<MirInst>,
    call_sites: &mut [(usize, String)],
) -> Result<(), String> {
    let n = insts.len();
    let mut keep = vec![true; n];
    for i in 0..n {
        if insts[i].op == MirOp::Jmp as u16 {
            let mut j = i + 1;
            while j < n && !keep[j] {
                j += 1;
            }
            if j < n && insts[j].op == MirOp::Label as u16 && insts[j].imm == insts[i].imm {
                keep[i] = false;
            }
        }
    }
    let mut used = HashSet::<i64>::new();
    for (i, inst) in insts.iter().enumerate() {
        if keep[i] && (inst.op == MirOp::Jmp as u16 || inst.op == MirOp::BrIfZero as u16) {
            used.insert(inst.imm);
        }
    }
    for (i, inst) in insts.iter().enumerate() {
        if inst.op == MirOp::Label as u16 && !used.contains(&inst.imm) {
            keep[i] = false;
        }
    }
    let mut remap_idx = vec![usize::MAX; n];
    let mut lbl_map: HashMap<i64, i64> = HashMap::new();
    let mut next_lbl = 0i64;
    let mut out = Vec::with_capacity(n);
    let mut fixups = 0usize;
    for (i, &inst) in insts.iter().enumerate() {
        if !keep[i] {
            continue;
        }
        let mut ni = inst;
        if ni.op == MirOp::Label as u16 {
            let id = *lbl_map.entry(ni.imm).or_insert_with(|| {
                let v = next_lbl;
                next_lbl += 1;
                v
            });
            ni.imm = id;
        } else if ni.op == MirOp::Jmp as u16 || ni.op == MirOp::BrIfZero as u16 {
            fixups += 1;
        }
        remap_idx[i] = out.len();
        out.push(ni);
    }
    if next_lbl as usize > MAX_LABELS {
        return Err(format!("label count {next_lbl} > {MAX_LABELS}"));
    }
    if fixups > MAX_FIXUPS {
        return Err(format!("fixup count {fixups} > {MAX_FIXUPS}"));
    }
    for inst in &mut out {
        if inst.op == MirOp::Jmp as u16 || inst.op == MirOp::BrIfZero as u16 {
            if let Some(&nl) = lbl_map.get(&inst.imm) {
                inst.imm = nl;
            }
        }
    }
    for (ci, _) in call_sites.iter_mut() {
        *ci = remap_idx[*ci];
    }
    *insts = out;
    Ok(())
}

/// Lower every monomorphized `MonoItem` of the current crate straight from
/// `tcx` in memory into a `gpurustc_ir::MirModule`.
pub fn lower_crate_mono_items<'tcx>(
    tcx: TyCtxt<'tcx>,
    abi: TargetAbi,
) -> Result<(MirModule, usize), String> {
    let partitions = tcx.collect_and_partition_mono_items(());
    let cgus = partitions.codegen_units;
    let mut fn_items: Vec<(Instance<'tcx>, String)> = Vec::new();
    let mut valid_symbols: HashSet<String> = HashSet::new();

    for cgu in cgus {
        for (mono_item, _) in cgu.items() {
            match mono_item {
                MonoItem::Fn(inst) => {
                    if !inst.def_id().is_local() {
                        let p = tcx.def_path(inst.def_id()).to_string_no_crate_verbose();
                        if p.ends_with("::read_volatile")
                            || p.ends_with("::write_volatile")
                            || p.ends_with("::black_box")
                            || p.ends_with("::wrapping_add")
                            || p.ends_with("::wrapping_sub")
                            || p.ends_with("::wrapping_mul")
                            || p.ends_with("::wrapping_neg")
                            || p.ends_with("::wrapping_shl")
                            || p.ends_with("::wrapping_shr")
                            || p.ends_with("::rotate_left")
                            || p.ends_with("::rotate_right")
                        {
                            continue;
                        }
                    }
                    let sym = tcx.symbol_name(*inst).name.to_string();
                    valid_symbols.insert(sym.clone());
                    fn_items.push((*inst, sym));
                }
                MonoItem::Static(did) => {
                    return Err(format!("static item {:?} requires LLVM fallback", did));
                }
                MonoItem::GlobalAsm(_) => {
                    return Err("global_asm! requires LLVM fallback".into());
                }
            }
        }
    }
    fn_items.sort_by(|a, b| a.1.cmp(&b.1));

    let mut lowered = Vec::with_capacity(fn_items.len());
    for (inst, sym) in fn_items {
        lowered.push(lower_instance(tcx, inst, sym, abi, &valid_symbols)?);
    }

    let mut fn_index: HashMap<String, usize> = HashMap::new();
    for (idx, lf) in lowered.iter().enumerate() {
        fn_index.insert(lf.symbol.clone(), idx);
    }

    let mut module = MirModule::default();
    for mut lf in lowered {
        for (ci, callee) in &lf.call_sites {
            let tid = *fn_index
                .get(callee)
                .ok_or_else(|| format!("missing callee {callee}"))?;
            lf.insts[*ci].imm = tid as i64;
        }
        let inst_offset = module.insts.len() as u32;
        let inst_count = lf.insts.len() as u32;
        module.insts.extend(lf.insts);
        module.func_names.push(lf.symbol);
        module.funcs.push(MirFuncHeader {
            inst_offset,
            inst_count,
            param_count: lf.param_count,
            reg_count: lf.reg_count,
            flags: lf.flags,
        });
    }
    let count = module.funcs.len();
    Ok((module, count))
}

#[allow(dead_code)]
fn _keep_def_id_used(_: DefId) {}
