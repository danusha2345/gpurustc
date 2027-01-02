//! Native AArch64 (ARM64 / ARMv8-A, AAPCS64) 64-bit machine-code generator &
//! built-in execution verifier.
//!
//! Byte-for-byte matched by the 23rd GPU kernel `k_mir_to_aarch64` in
//! `cuda/gpurustc_kernels.cu` (NVIDIA CUDA fatbin + 8-arch AMD HIP `.hsaco`).
//!
//! Calling convention (AAPCS64):
//! - Integer/pointer arguments: `x0..x7` (`Param(0..=7)`).
//! - Return value: `x0` (`Ret`), `(x0, x1)` (`Ret2`).
//! - Scratch registers: `x16` (`IP0`), `x17` (`IP1`) — always reserved, never allocated.
//! - Leaf functions (`!has_call`): allocate caller-saved `x0..x15` (16 GPRs, 0 prologue/epilogue when 0 spills).
//! - Non-leaf functions (`has_call`): save `x29, x30` + `x19..x28` on 16-byte aligned stack, allocate `x19..x28` (10 GPRs).

use gpurustc_ir::{CallReloc, MirFuncHeader, MirInst, MirOp};

use crate::CodegenResult;

const AA_MAX_REGS: usize = 64;
const MAX_LABELS: usize = 64;
const SP: u8 = 31;
const XZR: u8 = 31;
const IP0: u8 = 16;
const IP1: u8 = 17;

#[inline]
fn emit_u32(buf: &mut Vec<u8>, w: u32) {
    buf.extend_from_slice(&w.to_le_bytes());
}

#[inline]
fn patch_u32(buf: &mut [u8], pos: usize, w: u32) {
    let b = w.to_le_bytes();
    buf[pos] = b[0];
    buf[pos + 1] = b[1];
    buf[pos + 2] = b[2];
    buf[pos + 3] = b[3];
}

#[inline]
fn emit_mov_rr(buf: &mut Vec<u8>, rd: u8, rm: u8) {
    if rd != rm {
        // orr xd, xzr, xm
        emit_u32(buf, 0xAA00_03E0 | ((rm as u32) << 16) | (rd as u32));
    }
}

#[inline]
fn emit_add_imm(buf: &mut Vec<u8>, rd: u8, rn: u8, imm12: u32) {
    emit_u32(buf, 0x9100_0000 | ((imm12 & 0xFFF) << 10) | ((rn as u32) << 5) | (rd as u32));
}

#[inline]
fn emit_sub_imm(buf: &mut Vec<u8>, rd: u8, rn: u8, imm12: u32) {
    emit_u32(buf, 0xD100_0000 | ((imm12 & 0xFFF) << 10) | ((rn as u32) << 5) | (rd as u32));
}

#[inline]
fn emit_ldr_sp(buf: &mut Vec<u8>, rt: u8, off: i32) {
    debug_assert!((0..=32760).contains(&off) && (off & 7) == 0);
    let imm12 = ((off as u32) >> 3) & 0xFFF;
    emit_u32(buf, 0xF940_0000 | (imm12 << 10) | ((SP as u32) << 5) | (rt as u32));
}

#[inline]
fn emit_str_sp(buf: &mut Vec<u8>, rt: u8, off: i32) {
    debug_assert!((0..=32760).contains(&off) && (off & 7) == 0);
    let imm12 = ((off as u32) >> 3) & 0xFFF;
    emit_u32(buf, 0xF900_0000 | (imm12 << 10) | ((SP as u32) << 5) | (rt as u32));
}

#[inline]
fn emit_stp_sp(buf: &mut Vec<u8>, rt1: u8, rt2: u8, off: i32) {
    let imm7 = ((off >> 3) as u32) & 0x7F;
    emit_u32(buf, 0xA900_0000 | (imm7 << 15) | ((rt2 as u32) << 10) | ((SP as u32) << 5) | (rt1 as u32));
}

#[inline]
fn emit_ldp_sp(buf: &mut Vec<u8>, rt1: u8, rt2: u8, off: i32) {
    let imm7 = ((off >> 3) as u32) & 0x7F;
    emit_u32(buf, 0xA940_0000 | (imm7 << 15) | ((rt2 as u32) << 10) | ((SP as u32) << 5) | (rt1 as u32));
}

/// Materialize any 64-bit integer into `rd` in 1..4 instructions (`movz`/`movn` + `movk`).
fn emit_li64(buf: &mut Vec<u8>, rd: u8, val: u64) {
    let h0 = (val & 0xFFFF) as u32;
    let h1 = ((val >> 16) & 0xFFFF) as u32;
    let h2 = ((val >> 32) & 0xFFFF) as u32;
    let h3 = ((val >> 48) & 0xFFFF) as u32;
    let zero_chunks = (h0 == 0) as u32 + (h1 == 0) as u32 + (h2 == 0) as u32 + (h3 == 0) as u32;
    let ones_chunks =
        (h0 == 0xFFFF) as u32 + (h1 == 0xFFFF) as u32 + (h2 == 0xFFFF) as u32 + (h3 == 0xFFFF) as u32;

    if ones_chunks > zero_chunks {
        let inv = !val;
        let mut first = true;
        for hw in 0u32..4 {
            let chunk = ((val >> (hw * 16)) & 0xFFFF) as u32;
            if chunk != 0xFFFF {
                if first {
                    let nchunk = ((inv >> (hw * 16)) & 0xFFFF) as u32;
                    emit_u32(buf, 0x9280_0000 | (hw << 21) | (nchunk << 5) | (rd as u32));
                    first = false;
                } else {
                    emit_u32(buf, 0xF280_0000 | (hw << 21) | (chunk << 5) | (rd as u32));
                }
            }
        }
        if first {
            // val == u64::MAX -> movn xd, #0
            emit_u32(buf, 0x9280_0000 | (rd as u32));
        }
    } else {
        let mut first = true;
        for hw in 0u32..4 {
            let chunk = ((val >> (hw * 16)) & 0xFFFF) as u32;
            if chunk != 0 {
                if first {
                    emit_u32(buf, 0xD280_0000 | (hw << 21) | (chunk << 5) | (rd as u32));
                    first = false;
                } else {
                    emit_u32(buf, 0xF280_0000 | (hw << 21) | (chunk << 5) | (rd as u32));
                }
            }
        }
        if first {
            // val == 0 -> movz xd, #0
            emit_u32(buf, 0xD280_0000 | (rd as u32));
        }
    }
}

#[inline]
fn cmp_cond(op: u16) -> Option<u32> {
    match op {
        x if x == MirOp::CmpEq as u16 => Some(0),  // EQ
        x if x == MirOp::CmpNe as u16 => Some(1),  // NE
        x if x == MirOp::CmpGeU as u16 => Some(2), // CS/HS
        x if x == MirOp::CmpLtU as u16 => Some(3), // CC/LO
        x if x == MirOp::CmpGtU as u16 => Some(8), // HI
        x if x == MirOp::CmpLeU as u16 => Some(9), // LS
        x if x == MirOp::CmpGe as u16 => Some(10), // GE
        x if x == MirOp::CmpLt as u16 => Some(11), // LT
        x if x == MirOp::CmpGt as u16 => Some(12), // GT
        x if x == MirOp::CmpLe as u16 => Some(13), // LE
        _ => None,
    }
}

#[inline]
fn is_fused_cmp_br_aa(insts: &[MirInst], k: usize, uses: &[u16; AA_MAX_REGS]) -> bool {
    if k + 1 >= insts.len() {
        return false;
    }
    let c = insts[k];
    let n = insts[k + 1];
    cmp_cond(c.op).is_some()
        && n.op == MirOp::BrIfZero as u16
        && n.lhs == c.dst
        && (c.dst as usize) < AA_MAX_REGS
        && uses[c.dst as usize] == 2
}

struct AaRegAlloc {
    uses: [u16; AA_MAX_REGS],
    vreg_phys: [i8; AA_MAX_REGS],
    vreg_spill: [i16; AA_MAX_REGS],
    gconst_mask: u64,
    gconst_val: [i64; AA_MAX_REGS],
    has_call: bool,
    n_spills: i32,
    save_bytes: i32,
    frame_sz: i32,
}

impl AaRegAlloc {
    fn build(func: &MirFuncHeader, insts: &[MirInst]) -> Self {
        let mut uses = [0u16; AA_MAX_REGS];
        let mut score = [0u32; AA_MAX_REGS];
        let mut skip = [false; AA_MAX_REGS];
        let mut has_call = false;
        let mut label_idx = [usize::MAX; MAX_LABELS];
        let mut loop_end = vec![usize::MAX; insts.len()];

        for (k, inst) in insts.iter().enumerate() {
            if inst.op == MirOp::Call as u16 {
                has_call = true;
            }
            if inst.op == MirOp::Label as u16 && (0..MAX_LABELS as i64).contains(&inst.imm) {
                label_idx[inst.imm as usize] = k;
            } else if (inst.op == MirOp::Jmp as u16 || inst.op == MirOp::BrIfZero as u16)
                && (0..MAX_LABELS as i64).contains(&inst.imm)
            {
                let st = label_idx[inst.imm as usize];
                if st != usize::MAX && st < k {
                    loop_end[st] = k;
                }
            }
        }

        let mut add_use = |r: u16, depth: u32| {
            let idx = r as usize;
            if idx < AA_MAX_REGS {
                uses[idx] = uses[idx].saturating_add(1);
                let w = if depth == 0 { 1 } else if depth == 1 { 8 } else { 32 };
                score[idx] = score[idx].saturating_add(w);
            }
        };

        let mut depth = 0u32;
        for (k, inst) in insts.iter().enumerate() {
            if loop_end[k] != usize::MAX {
                depth += 1;
            }
            let op = inst.op;
            if op == MirOp::Nop as u16 || op == MirOp::Label as u16 || op == MirOp::Jmp as u16 || op == MirOp::Fence as u16 {
            } else if op == MirOp::ConstI64 as u16
                || op == MirOp::Param as u16
                || op == MirOp::FParam32 as u16
            {
                add_use(inst.dst, depth);
            } else if op == MirOp::BrIfZero as u16
                || op == MirOp::Ret as u16
                || op == MirOp::FRet32 as u16
                || op == MirOp::Arg as u16
            {
                add_use(inst.lhs, depth);
            } else if op == MirOp::Copy as u16
                || op == MirOp::Neg as u16
                || op == MirOp::Load64 as u16
                || op == MirOp::Load32 as u16
                || op == MirOp::Load16 as u16
                || op == MirOp::Load8 as u16
                || op == MirOp::Rotr32 as u16
                || op == MirOp::I64ToF64 as u16
                || op == MirOp::F64ToI64 as u16
                || op == MirOp::I32ToF32 as u16
                || op == MirOp::F32ToI32 as u16
                || op == MirOp::Call as u16
            {
                add_use(inst.dst, depth);
                if op != MirOp::Call as u16 {
                    add_use(inst.lhs, depth);
                }
            } else if op == MirOp::Store64 as u16
                || op == MirOp::Store32 as u16
                || op == MirOp::Store16 as u16
                || op == MirOp::Store8 as u16
                || op == MirOp::Ret2 as u16
            {
                add_use(inst.lhs, depth);
                add_use(inst.rhs, depth);
            } else {
                add_use(inst.dst, depth);
                add_use(inst.lhs, depth);
                add_use(inst.rhs, depth);
            }
            if depth > 0 && loop_end.iter().any(|&e| e == k) {
                depth = depth.saturating_sub(1);
            }
        }

        // Wave 29: Global single-def constant folding for Add/Sub/Cmp* (0..=4095) and Shl/Shr/ShrU (1..=63)
        let mut def_cnt = [0u16; AA_MAX_REGS];
        let mut gconst_val = [0i64; AA_MAX_REGS];
        let mut is_const_def = [false; AA_MAX_REGS];
        for inst in insts {
            let op = inst.op;
            let has_dst = !(op == MirOp::Nop as u16
                || op == MirOp::Label as u16
                || op == MirOp::Jmp as u16
                || op == MirOp::Fence as u16
                || op == MirOp::BrIfZero as u16
                || op == MirOp::Ret as u16
                || op == MirOp::FRet32 as u16
                || op == MirOp::Ret2 as u16
                || op == MirOp::Arg as u16
                || op == MirOp::Store64 as u16
                || op == MirOp::Store32 as u16
                || op == MirOp::Store16 as u16
                || op == MirOp::Store8 as u16);
            if has_dst && (inst.dst as usize) < AA_MAX_REGS {
                let d = inst.dst as usize;
                def_cnt[d] = def_cnt[d].saturating_add(1);
                if op == MirOp::ConstI64 as u16 {
                    is_const_def[d] = true;
                    gconst_val[d] = inst.imm;
                }
            }
        }
        let mut gconst_mask = 0u64;
        for r in 0..AA_MAX_REGS {
            if def_cnt[r] == 1 && is_const_def[r] && uses[r] >= 2 {
                gconst_mask |= 1u64 << r;
            }
        }
        let clear_bit = |mask: &mut u64, r: u16| {
            if (r as usize) < AA_MAX_REGS {
                *mask &= !(1u64 << (r as usize));
            }
        };
        for inst in insts {
            let op = inst.op;
            if op == MirOp::Nop as u16
                || op == MirOp::Label as u16
                || op == MirOp::Jmp as u16
                || op == MirOp::Fence as u16
                || op == MirOp::ConstI64 as u16
                || op == MirOp::Param as u16
                || op == MirOp::FParam32 as u16
                || op == MirOp::Call as u16
            {
                continue;
            }
            clear_bit(&mut gconst_mask, inst.lhs);
            let has_rhs = !(op == MirOp::BrIfZero as u16
                || op == MirOp::Ret as u16
                || op == MirOp::FRet32 as u16
                || op == MirOp::Arg as u16
                || op == MirOp::Copy as u16
                || op == MirOp::Neg as u16
                || op == MirOp::Load64 as u16
                || op == MirOp::Load32 as u16
                || op == MirOp::Load16 as u16
                || op == MirOp::Load8 as u16
                || op == MirOp::Rotr32 as u16
                || op == MirOp::I64ToF64 as u16
                || op == MirOp::F64ToI64 as u16
                || op == MirOp::I32ToF32 as u16
                || op == MirOp::F32ToI32 as u16);
            if has_rhs && (inst.rhs as usize) < AA_MAX_REGS && ((gconst_mask >> (inst.rhs as usize)) & 1) != 0 {
                let v = gconst_val[inst.rhs as usize];
                let ok = if op == MirOp::Shl as u16 || op == MirOp::Shr as u16 || op == MirOp::ShrU as u16 {
                    (1..=63).contains(&v)
                } else if op == MirOp::Add as u16 || op == MirOp::Sub as u16 || cmp_cond(op).is_some() {
                    (0..=4095).contains(&v)
                } else {
                    false
                };
                if !ok {
                    clear_bit(&mut gconst_mask, inst.rhs);
                }
            }
        }
        for r in 0..AA_MAX_REGS {
            if ((gconst_mask >> r) & 1) != 0 {
                skip[r] = true;
            }
        }
        for k in 0..insts.len() {
            if is_fused_cmp_br_aa(insts, k, &uses) {
                let d = insts[k].dst as usize;
                if d < AA_MAX_REGS {
                    skip[d] = true;
                }
            }
        }

        let mut vreg_phys = [-1i8; AA_MAX_REGS];
        let mut vreg_spill = [-1i16; AA_MAX_REGS];

        // Leaf pool: x0..x15 (16 regs); Non-leaf pool: x19..x28 (10 callee-saved regs).
        let (pool_start, pool_count): (i8, usize) = if !has_call { (0, 16) } else { (19, 10) };
        let mut used_phys = [false; 32];

        // First: in leaf mode, pin Param(0..=7) to their exact ABI register x0..x7!
        if !has_call {
            for inst in insts {
                if (inst.op == MirOp::Param as u16 || inst.op == MirOp::FParam32 as u16)
                    && (0..=7).contains(&inst.imm)
                    && (inst.dst as usize) < AA_MAX_REGS
                {
                    let r = inst.dst as usize;
                    let p = inst.imm as usize;
                    if vreg_phys[r] < 0 && !used_phys[p] && !skip[r] {
                        vreg_phys[r] = p as i8;
                        used_phys[p] = true;
                    }
                }
            }
        }

        // Greedy loop-weighted assignment of remaining vregs
        let mut next_p = pool_start;
        loop {
            while (next_p as usize) < (pool_start as usize + pool_count) && used_phys[next_p as usize] {
                next_p += 1;
            }
            if (next_p as usize) >= (pool_start as usize + pool_count) {
                break;
            }
            let mut best_r = usize::MAX;
            let mut best_s = 0u32;
            for r in 0..AA_MAX_REGS {
                if uses[r] > 0 && !skip[r] && vreg_phys[r] < 0 && score[r] > best_s {
                    best_s = score[r];
                    best_r = r;
                }
            }
            if best_r == usize::MAX {
                break;
            }
            vreg_phys[best_r] = next_p;
            used_phys[next_p as usize] = true;
            next_p += 1;
        }

        let mut n_spills = 0i32;
        for r in 0..AA_MAX_REGS {
            if uses[r] > 0 && !skip[r] && vreg_phys[r] < 0 {
                vreg_spill[r] = n_spills as i16;
                n_spills += 1;
            }
        }
        let extra = if (func.reg_count as usize) > AA_MAX_REGS {
            (func.reg_count as usize - AA_MAX_REGS) as i32
        } else {
            0
        };
        let total_spills = n_spills + extra;
        // Non-leaf saves x29,x30 + x19..x28 = 12 regs = 96 bytes (6 stp pairs).
        let save_bytes = if has_call { 96 } else { 0 };
        let frame_sz = (save_bytes + total_spills * 8 + 15) & !15;

        Self {
            uses,
            vreg_phys,
            vreg_spill,
            gconst_mask,
            gconst_val,
            has_call,
            n_spills: total_spills,
            save_bytes,
            frame_sz,
        }
    }

    #[inline]
    fn phys(&self, r: u16) -> i8 {
        if (r as usize) < AA_MAX_REGS {
            self.vreg_phys[r as usize]
        } else {
            -1
        }
    }

    #[inline]
    fn spill_off(&self, r: u16) -> i32 {
        let slot = if (r as usize) < AA_MAX_REGS {
            self.vreg_spill[r as usize] as i32
        } else {
            self.n_spills - ((r as i32) - AA_MAX_REGS as i32) - 1
        };
        let slot = slot.max(0);
        self.save_bytes + slot * 8
    }

    #[inline]
    fn dst_reg(&self, r: u16) -> u8 {
        let p = self.phys(r);
        if p >= 0 { p as u8 } else { IP0 }
    }

    #[inline]
    fn resolve_read(&self, buf: &mut Vec<u8>, scratch: u8, r: u16) -> u8 {
        let p = self.phys(r);
        if p >= 0 {
            p as u8
        } else {
            emit_ldr_sp(buf, scratch, self.spill_off(r));
            scratch
        }
    }

    #[inline]
    fn load_into(&self, buf: &mut Vec<u8>, dst: u8, r: u16) {
        let p = self.phys(r);
        if p >= 0 {
            emit_mov_rr(buf, dst, p as u8);
        } else {
            emit_ldr_sp(buf, dst, self.spill_off(r));
        }
    }
}

fn emit_epilogue(buf: &mut Vec<u8>, ra: &AaRegAlloc) {
    if ra.has_call {
        emit_ldp_sp(buf, 29, 30, 0);
        emit_ldp_sp(buf, 19, 20, 16);
        emit_ldp_sp(buf, 21, 22, 32);
        emit_ldp_sp(buf, 23, 24, 48);
        emit_ldp_sp(buf, 25, 26, 64);
        emit_ldp_sp(buf, 27, 28, 80);
    }
    if ra.frame_sz > 0 {
        emit_add_imm(buf, SP, SP, ra.frame_sz as u32);
    }
    emit_u32(buf, 0xD65F_03C0); // ret
}

/// Patch an AArch64 `bl rel26` instruction at `patch_pos` to target `target_off`.
pub fn patch_aarch64_bl(code: &mut [u8], patch_pos: usize, target_off: usize) -> Result<(), String> {
    if patch_pos + 4 > code.len() {
        return Err("AArch64 bl patch_pos out of bounds".into());
    }
    let diff = (target_off as i64) - (patch_pos as i64);
    if (diff & 3) != 0 {
        return Err(format!("AArch64 bl target not 4-byte aligned: diff={diff}"));
    }
    let imm26 = diff >> 2;
    if !(-(1 << 25)..(1 << 25)).contains(&imm26) {
        return Err(format!("AArch64 bl offset out of range: {imm26}"));
    }
    patch_u32(code, patch_pos, 0x9400_0000 | ((imm26 as u32) & 0x03FF_FFFF));
    Ok(())
}

/// Emit a single AArch64 function (matching `k_mir_to_aarch64` byte-for-byte).
pub fn emit_function_aarch64_with_relocs(
    func: &MirFuncHeader,
    insts: &[MirInst],
) -> Result<(Vec<u8>, Vec<CallReloc>), (u32, String)> {
    let ra = AaRegAlloc::build(func, insts);
    if ra.frame_sz > 4095 || (ra.n_spills > 0 && ra.save_bytes + (ra.n_spills - 1) * 8 > 32760) {
        return Err((5, format!("AArch64 frame size {} exceeds imm12 limit", ra.frame_sz)));
    }

    let mut out = Vec::with_capacity(insts.len() * 8 + 64);

    // Prologue
    if ra.frame_sz > 0 {
        emit_sub_imm(&mut out, SP, SP, ra.frame_sz as u32);
    }
    if ra.has_call {
        emit_stp_sp(&mut out, 29, 30, 0);
        emit_stp_sp(&mut out, 19, 20, 16);
        emit_stp_sp(&mut out, 21, 22, 32);
        emit_stp_sp(&mut out, 23, 24, 48);
        emit_stp_sp(&mut out, 25, 26, 64);
        emit_stp_sp(&mut out, 27, 28, 80);
    }

    // Move incoming AAPCS64 arguments x0..x7 into allocated homes (if not already pinned).
    for inst in insts {
        if inst.op == MirOp::Param as u16 || inst.op == MirOp::FParam32 as u16 {
            if !(0..=7).contains(&inst.imm) {
                return Err((3, format!("AArch64 param {} exceeds x0..x7", inst.imm)));
            }
            let src_reg = inst.imm as u8;
            let pd = ra.phys(inst.dst);
            if pd >= 0 {
                emit_mov_rr(&mut out, pd as u8, src_reg);
            } else if ra.uses.get(inst.dst as usize).copied().unwrap_or(1) > 0 {
                emit_str_sp(&mut out, src_reg, ra.spill_off(inst.dst));
            }
        }
    }

    let mut label_pos = [0usize; MAX_LABELS];
    // fixups: (patch_pos, lbl, kind, reg_or_cond)
    // kind: 0 = b imm26, 1 = cbz imm19, 2 = b.cond imm19
    let mut fixups: Vec<(usize, usize, u8, u32)> = Vec::new();
    let mut call_relocs: Vec<CallReloc> = Vec::new();
    let mut adj_imm_valid = false;
    let mut adj_imm_val = 0i64;
    let mut k = 0usize;

    while k < insts.len() {
        let inst = insts[k];
        if inst.op == MirOp::ConstI64 as u16
            && (inst.dst as usize) < AA_MAX_REGS
            && ((ra.gconst_mask >> (inst.dst as usize)) & 1) != 0
        {
            k += 1;
            continue;
        }
        if !adj_imm_valid && inst.op == MirOp::ConstI64 as u16 {
            let mut nk = k + 1;
            while nk < insts.len()
                && insts[nk].op == MirOp::ConstI64 as u16
                && (insts[nk].dst as usize) < AA_MAX_REGS
                && ((ra.gconst_mask >> (insts[nk].dst as usize)) & 1) != 0
            {
                nk += 1;
            }
            if nk < insts.len() {
                let nxt = insts[nk];
                if nxt.rhs == inst.dst && nxt.lhs != inst.dst && nxt.dst == inst.dst {
                    let ok = if nxt.op == MirOp::Shl as u16 || nxt.op == MirOp::Shr as u16 || nxt.op == MirOp::ShrU as u16 {
                        (1..=63).contains(&inst.imm)
                    } else if nxt.op == MirOp::Add as u16 || nxt.op == MirOp::Sub as u16 || cmp_cond(nxt.op).is_some() {
                        (0..=4095).contains(&inst.imm)
                    } else {
                        false
                    };
                    if ok {
                        adj_imm_valid = true;
                        adj_imm_val = inst.imm;
                        k += 1;
                        continue;
                    }
                }
            }
        }
        let g_imm = (inst.rhs as usize) < AA_MAX_REGS
            && ((ra.gconst_mask >> (inst.rhs as usize)) & 1) != 0;
        let use_imm = adj_imm_valid || g_imm;
        let imm_val = if adj_imm_valid {
            adj_imm_val
        } else if g_imm {
            ra.gconst_val[inst.rhs as usize]
        } else {
            0
        };
        adj_imm_valid = false;

        // Fused `Cmp* + BrIfZero` -> `cbz/cbnz` (for ==0 / !=0) or `cmp xn, xm/#imm12; b.<inv_cond> lbl`
        if is_fused_cmp_br_aa(insts, k, &ra.uses) {
            let cond = cmp_cond(inst.op).unwrap();
            let br = insts[k + 1];
            let lbl = br.imm as usize;
            let l = ra.resolve_read(&mut out, IP0, inst.lhs);
            if use_imm && imm_val == 0 && (inst.op == MirOp::CmpEq as u16 || inst.op == MirOp::CmpNe as u16) {
                if lbl < MAX_LABELS {
                    let p = out.len();
                    if inst.op == MirOp::CmpEq as u16 {
                        // CmpEq(l, 0) + BrIfZero -> branch if l != 0 (cbnz)
                        emit_u32(&mut out, 0xB500_0000 | (l as u32));
                        fixups.push((p, lbl, 3, l as u32));
                    } else {
                        // CmpNe(l, 0) + BrIfZero -> branch if l == 0 (cbz)
                        emit_u32(&mut out, 0xB400_0000 | (l as u32));
                        fixups.push((p, lbl, 1, l as u32));
                    }
                }
            } else {
                if use_imm {
                    emit_u32(&mut out, 0xF100_001F | (((imm_val as u32) & 0xFFF) << 10) | ((l as u32) << 5));
                } else {
                    let r = ra.resolve_read(&mut out, IP1, inst.rhs);
                    emit_u32(&mut out, 0xEB00_001F | ((r as u32) << 16) | ((l as u32) << 5));
                }
                if lbl < MAX_LABELS {
                    let p = out.len();
                    emit_u32(&mut out, 0x5400_0000 | (cond ^ 1));
                    fixups.push((p, lbl, 2, cond ^ 1));
                }
            }
            k += 2;
            continue;
        }

        // Fused branchless 64-bit `abs`:
        // `Shr(m, x, 63); BitXor(t, x, m); Sub(dst, t, m)` -> `cmp x, #0; cneg dst, x, lt`
        if use_imm
            && imm_val == 63
            && inst.op == MirOp::Shr as u16
            && k + 2 < insts.len()
            && inst.dst != inst.lhs
        {
            let m = inst.dst;
            let x = inst.lhs;
            let i1 = insts[k + 1];
            let i2 = insts[k + 2];
            let is_xor = i1.op == MirOp::BitXor as u16
                && ((i1.lhs == x && i1.rhs == m) || (i1.lhs == m && i1.rhs == x))
                && i1.dst != m;
            let is_sub = i2.op == MirOp::Sub as u16 && i2.lhs == i1.dst && i2.rhs == m;
            let m_dead = m == i2.dst || ((m as usize) < AA_MAX_REGS && ra.uses[m as usize] == 3);
            let t_dead = i1.dst == i2.dst || ((i1.dst as usize) < AA_MAX_REGS && ra.uses[i1.dst as usize] == 2);
            if is_xor && is_sub && m_dead && t_dead {
                let d = ra.dst_reg(i2.dst);
                let xl = ra.resolve_read(&mut out, IP0, x);
                emit_u32(&mut out, 0xF100_001F | ((xl as u32) << 5)); // cmp xl, #0
                emit_u32(
                    &mut out,
                    0xDA80_0400 | ((xl as u32) << 16) | (10u32 << 12) | ((xl as u32) << 5) | (d as u32),
                ); // csneg xd, xl, xl, ge (cneg xd, xl, lt)
                if ra.phys(i2.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_off(i2.dst));
                }
                k += 3;
                continue;
            }
        }

        // Fused `Mul(t, a, b) + Add(dst, acc, t)` -> `madd xd, xa, xb, xacc`
        // Fused `Mul(t, a, b) + Sub(dst, acc, t)` -> `msub xd, xa, xb, xacc`
        if !use_imm && inst.op == MirOp::Mul as u16 && k + 1 < insts.len() {
            let nxt = insts[k + 1];
            let dead_after = nxt.dst == inst.dst
                || ((inst.dst as usize) < AA_MAX_REGS && ra.uses[inst.dst as usize] == 2);
            let fused = if !dead_after {
                None
            } else if nxt.op == MirOp::Add as u16
                && (nxt.lhs == inst.dst || nxt.rhs == inst.dst)
                && nxt.lhs != nxt.rhs
            {
                let acc = if nxt.lhs == inst.dst { nxt.rhs } else { nxt.lhs };
                Some((false, acc))
            } else if nxt.op == MirOp::Sub as u16
                && nxt.rhs == inst.dst
                && nxt.lhs != inst.dst
            {
                Some((true, nxt.lhs))
            } else {
                None
            };
            if let Some((is_sub, acc)) = fused {
                let pa = ra.phys(acc);
                if pa >= 0 {
                    let d = ra.dst_reg(nxt.dst);
                    let l = ra.resolve_read(&mut out, IP0, inst.lhs);
                    let r = ra.resolve_read(&mut out, IP1, inst.rhs);
                    let base = if is_sub { 0x9B00_8000u32 } else { 0x9B00_0000u32 };
                    emit_u32(
                        &mut out,
                        base | ((r as u32) << 16) | ((pa as u32) << 10) | ((l as u32) << 5) | (d as u32),
                    );
                    if ra.phys(nxt.dst) < 0 {
                        emit_str_sp(&mut out, d, ra.spill_off(nxt.dst));
                    }
                    k += 2;
                    continue;
                }
            }
        }

        match inst.op {
            x if x == MirOp::Nop as u16 || x == MirOp::Param as u16 || x == MirOp::FParam32 as u16 => {}
            x if x == MirOp::Fence as u16 => emit_u32(&mut out, 0xD503_3BBF), // dmb ish
            x if x == MirOp::Label as u16 => {
                if (0..MAX_LABELS as i64).contains(&inst.imm) {
                    label_pos[inst.imm as usize] = out.len();
                }
            }
            x if x == MirOp::ConstI64 as u16 => {
                let d = ra.dst_reg(inst.dst);
                emit_li64(&mut out, d, inst.imm as u64);
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_off(inst.dst));
                }
            }
            x if x == MirOp::Copy as u16 => {
                if inst.dst != inst.lhs {
                    let pd = ra.phys(inst.dst);
                    if pd >= 0 {
                        ra.load_into(&mut out, pd as u8, inst.lhs);
                    } else {
                        let s = ra.resolve_read(&mut out, IP0, inst.lhs);
                        emit_str_sp(&mut out, s, ra.spill_off(inst.dst));
                    }
                }
            }
            x if x == MirOp::Add as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, IP0, inst.lhs);
                if use_imm {
                    emit_add_imm(&mut out, d, l, imm_val as u32);
                } else {
                    let r = ra.resolve_read(&mut out, IP1, inst.rhs);
                    emit_u32(&mut out, 0x8B00_0000 | ((r as u32) << 16) | ((l as u32) << 5) | (d as u32));
                }
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_off(inst.dst));
                }
            }
            x if x == MirOp::Sub as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, IP0, inst.lhs);
                if use_imm {
                    emit_sub_imm(&mut out, d, l, imm_val as u32);
                } else {
                    let r = ra.resolve_read(&mut out, IP1, inst.rhs);
                    emit_u32(&mut out, 0xCB00_0000 | ((r as u32) << 16) | ((l as u32) << 5) | (d as u32));
                }
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_off(inst.dst));
                }
            }
            x if x == MirOp::Mul as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, IP0, inst.lhs);
                let r = ra.resolve_read(&mut out, IP1, inst.rhs);
                emit_u32(
                    &mut out,
                    0x9B00_7C00 | ((r as u32) << 16) | ((l as u32) << 5) | (d as u32),
                ); // mul xd, xn, xm
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_off(inst.dst));
                }
            }
            x if x == MirOp::MulHiU as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, IP0, inst.lhs);
                let r = ra.resolve_read(&mut out, IP1, inst.rhs);
                emit_u32(
                    &mut out,
                    0x9BC0_7C00 | ((r as u32) << 16) | ((l as u32) << 5) | (d as u32),
                ); // umulh xd, xn, xm
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_off(inst.dst));
                }
            }
            x if x == MirOp::Div as u16 || x == MirOp::DivU as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, IP0, inst.lhs);
                let r = ra.resolve_read(&mut out, IP1, inst.rhs);
                let base = if x == MirOp::Div as u16 { 0x9AC0_0C00 } else { 0x9AC0_0800 };
                emit_u32(&mut out, base | ((r as u32) << 16) | ((l as u32) << 5) | (d as u32));
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_off(inst.dst));
                }
            }
            x if x == MirOp::Rem as u16 || x == MirOp::RemU as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, IP0, inst.lhs);
                let r = ra.resolve_read(&mut out, IP1, inst.rhs);
                // Careful if l == IP0: copy l to d or compute q into IP0 only after preserving l
                let q = if l != IP0 && r != IP0 { IP0 } else if d != l && d != r { d } else { IP0 };
                let base = if x == MirOp::Rem as u16 { 0x9AC0_0C00 } else { 0x9AC0_0800 };
                if q == l {
                    // Both l=IP0 and d==l (both spilled): use x15 temporarily? No, save l in d? Wait:
                    // If d==IP0, l==IP0 (spilled), r==IP1 (spilled or phys):
                    // Compute q into d? No, msub needs l untouched! Use sub-path: emit sdiv IP0? No:
                    // Reload l after? Even simpler: l is spilled so we can reload l into IP0? No, keep q in d if d!=l && d!=r.
                    // Worst case: both l and r spilled (l=IP0, r=IP1) and dst spilled (d=IP0):
                    // sdiv IP0, IP0, IP1 -> now IP0=q, reload l into? We can just spill-free if we do:
                    // Actually in AArch64 we have 16/10 regs; for spilled Rem, push q on IP0? No, reload l into scratch?
                    // Simpler: emit_u32 sdiv IP0, l, r; if l == IP0 we would overwrite l!
                    // Fix: if l == IP0 (spilled), load l into a fresh reg? No, load l AFTER sdiv!
                    emit_u32(&mut out, base | ((r as u32) << 16) | ((l as u32) << 5) | (IP0 as u32));
                    // IP0 = q, r = divisor (still intact since r != IP0).
                    // Now compute IP0 = q * r, then load l into IP1, then d = IP1 - IP0!
                    emit_u32(&mut out, 0x9B00_7C00 | ((r as u32) << 16) | ((IP0 as u32) << 5) | (IP0 as u32));
                    emit_ldr_sp(&mut out, IP1, ra.spill_off(inst.lhs));
                    emit_u32(&mut out, 0xCB00_0000 | ((IP0 as u32) << 16) | ((IP1 as u32) << 5) | (d as u32));
                } else {
                    emit_u32(&mut out, base | ((r as u32) << 16) | ((l as u32) << 5) | (q as u32));
                    emit_u32(
                        &mut out,
                        0x9B00_8000 | ((r as u32) << 16) | ((l as u32) << 10) | ((q as u32) << 5) | (d as u32),
                    ); // msub xd, xq, xr, xl
                }
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_off(inst.dst));
                }
            }
            x if x == MirOp::BitAnd as u16
                || x == MirOp::BitOr as u16
                || x == MirOp::BitXor as u16
                || x == MirOp::BitClear as u16 =>
            {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, IP0, inst.lhs);
                let r = ra.resolve_read(&mut out, IP1, inst.rhs);
                let base = match x {
                    o if o == MirOp::BitAnd as u16 => 0x8A00_0000,
                    o if o == MirOp::BitOr as u16 => 0xAA00_0000,
                    o if o == MirOp::BitXor as u16 => 0xCA00_0000,
                    _ => 0x8A20_0000, // bic
                };
                emit_u32(&mut out, base | ((r as u32) << 16) | ((l as u32) << 5) | (d as u32));
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_off(inst.dst));
                }
            }
            x if x == MirOp::Shl as u16 || x == MirOp::Shr as u16 || x == MirOp::ShrU as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, IP0, inst.lhs);
                if use_imm {
                    let s = (imm_val as u32) & 63;
                    let w = if x == MirOp::Shl as u16 {
                        // lsl xd, xl, #s  == ubfm xd, xl, #(64 - s), #(63 - s)
                        0xD340_0000
                            | (((64 - s) & 63) << 16)
                            | (((63 - s) & 63) << 10)
                            | ((l as u32) << 5)
                            | (d as u32)
                    } else if x == MirOp::Shr as u16 {
                        // asr xd, xl, #s  == sbfm xd, xl, #s, #63
                        0x9340_FC00 | (s << 16) | ((l as u32) << 5) | (d as u32)
                    } else {
                        // lsr xd, xl, #s  == ubfm xd, xl, #s, #63
                        0xD340_FC00 | (s << 16) | ((l as u32) << 5) | (d as u32)
                    };
                    emit_u32(&mut out, w);
                } else {
                    let r = ra.resolve_read(&mut out, IP1, inst.rhs);
                    let base = if x == MirOp::Shl as u16 {
                        0x9AC0_2000 // lslv
                    } else if x == MirOp::Shr as u16 {
                        0x9AC0_2800 // asrv
                    } else {
                        0x9AC0_2400 // lsrv
                    };
                    emit_u32(&mut out, base | ((r as u32) << 16) | ((l as u32) << 5) | (d as u32));
                }
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_off(inst.dst));
                }
            }
            x if x == MirOp::Neg as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, IP0, inst.lhs);
                emit_u32(&mut out, 0xCB00_03E0 | ((l as u32) << 16) | (d as u32)); // sub xd, xzr, xl
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_off(inst.dst));
                }
            }
            x if x == MirOp::Rotr32 as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, IP0, inst.lhs);
                let sa = (inst.imm as u32) & 31;
                // extr wd, wl, wl, #sa (ror w, zero-extends to 64-bit!)
                emit_u32(
                    &mut out,
                    0x1380_0000 | ((l as u32) << 16) | (sa << 10) | ((l as u32) << 5) | (d as u32),
                );
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_off(inst.dst));
                }
            }
            x if cmp_cond(x).is_some() => {
                let cond = cmp_cond(x).unwrap();
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, IP0, inst.lhs);
                if use_imm {
                    emit_u32(&mut out, 0xF100_001F | (((imm_val as u32) & 0xFFF) << 10) | ((l as u32) << 5));
                } else {
                    let r = ra.resolve_read(&mut out, IP1, inst.rhs);
                    emit_u32(&mut out, 0xEB00_001F | ((r as u32) << 16) | ((l as u32) << 5));
                }
                emit_u32(&mut out, 0x9A9F_07E0 | ((cond ^ 1) << 12) | (d as u32)); // cset xd, cond
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_off(inst.dst));
                }
            }
            x if x == MirOp::Load64 as u16
                || x == MirOp::Load32 as u16
                || x == MirOp::Load16 as u16
                || x == MirOp::Load8 as u16 =>
            {
                let d = ra.dst_reg(inst.dst);
                let ptr = ra.resolve_read(&mut out, IP0, inst.lhs);
                let base = match x {
                    o if o == MirOp::Load64 as u16 => 0xF940_0000,
                    o if o == MirOp::Load32 as u16 => 0xB940_0000,
                    o if o == MirOp::Load16 as u16 => 0x7940_0000,
                    _ => 0x3940_0000,
                };
                emit_u32(&mut out, base | ((ptr as u32) << 5) | (d as u32));
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_off(inst.dst));
                }
            }
            x if x == MirOp::Store64 as u16
                || x == MirOp::Store32 as u16
                || x == MirOp::Store16 as u16
                || x == MirOp::Store8 as u16 =>
            {
                let ptr = ra.resolve_read(&mut out, IP0, inst.lhs);
                let val = ra.resolve_read(&mut out, IP1, inst.rhs);
                let base = match x {
                    o if o == MirOp::Store64 as u16 => 0xF900_0000,
                    o if o == MirOp::Store32 as u16 => 0xB900_0000,
                    o if o == MirOp::Store16 as u16 => 0x7900_0000,
                    _ => 0x3900_0000,
                };
                emit_u32(&mut out, base | ((ptr as u32) << 5) | (val as u32));
            }
            x if x == MirOp::Jmp as u16 => {
                if (0..MAX_LABELS as i64).contains(&inst.imm) {
                    let p = out.len();
                    emit_u32(&mut out, 0x1400_0000);
                    fixups.push((p, inst.imm as usize, 0, 0));
                }
            }
            x if x == MirOp::BrIfZero as u16 => {
                if (0..MAX_LABELS as i64).contains(&inst.imm) {
                    let l = ra.resolve_read(&mut out, IP0, inst.lhs);
                    let p = out.len();
                    emit_u32(&mut out, 0xB400_0000 | (l as u32));
                    fixups.push((p, inst.imm as usize, 1, l as u32));
                }
            }
            x if x == MirOp::Arg as u16 => {
                if !(0..=7).contains(&inst.imm) {
                    return Err((3, format!("AArch64 call arg {} exceeds x0..x7", inst.imm)));
                }
                ra.load_into(&mut out, inst.imm as u8, inst.lhs);
            }
            x if x == MirOp::Call as u16 => {
                call_relocs.push(CallReloc {
                    patch_offset: out.len() as u32,
                    target_func: inst.imm as u32,
                });
                emit_u32(&mut out, 0x9400_0000); // bl 0 (patched later)
                let pd = ra.phys(inst.dst);
                if pd >= 0 {
                    emit_mov_rr(&mut out, pd as u8, 0);
                } else if ra.uses.get(inst.dst as usize).copied().unwrap_or(1) > 0 {
                    emit_str_sp(&mut out, 0, ra.spill_off(inst.dst));
                }
            }
            x if x == MirOp::FAdd64 as u16
                || x == MirOp::FSub64 as u16
                || x == MirOp::FMul64 as u16
                || x == MirOp::FDiv64 as u16 =>
            {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, IP0, inst.lhs);
                let r = ra.resolve_read(&mut out, IP1, inst.rhs);
                emit_u32(&mut out, 0x9E67_0000 | ((l as u32) << 5));     // fmov d0, xl
                emit_u32(&mut out, 0x9E67_0001 | ((r as u32) << 5));     // fmov d1, xr
                let fp_op = match x {
                    o if o == MirOp::FAdd64 as u16 => 0x1E61_2800,
                    o if o == MirOp::FSub64 as u16 => 0x1E61_3800,
                    o if o == MirOp::FMul64 as u16 => 0x1E61_0800,
                    _ => 0x1E61_1800,
                };
                emit_u32(&mut out, fp_op);
                emit_u32(&mut out, 0x9E66_0000 | (d as u32));            // fmov xd, d0
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_off(inst.dst));
                }
            }
            x if x == MirOp::I64ToF64 as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, IP0, inst.lhs);
                emit_u32(&mut out, 0x9E62_0000 | ((l as u32) << 5));     // scvtf d0, xl
                emit_u32(&mut out, 0x9E66_0000 | (d as u32));            // fmov xd, d0
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_off(inst.dst));
                }
            }
            x if x == MirOp::F64ToI64 as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, IP0, inst.lhs);
                emit_u32(&mut out, 0x9E67_0000 | ((l as u32) << 5));     // fmov d0, xl
                emit_u32(&mut out, 0x9E78_0000 | (d as u32));            // fcvtzs xd, d0
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_off(inst.dst));
                }
            }
            x if x == MirOp::FCmpLt64 as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, IP0, inst.lhs);
                let r = ra.resolve_read(&mut out, IP1, inst.rhs);
                emit_u32(&mut out, 0x9E67_0000 | ((l as u32) << 5));     // fmov d0, xl
                emit_u32(&mut out, 0x9E67_0001 | ((r as u32) << 5));     // fmov d1, xr
                emit_u32(&mut out, 0x1E61_2000);                         // fcmp d0, d1
                emit_u32(&mut out, 0x9A9F_57E0 | (d as u32));            // cset xd, MI (N=1, NaN-safe!)
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_off(inst.dst));
                }
            }
            x if x == MirOp::FAdd32 as u16
                || x == MirOp::FSub32 as u16
                || x == MirOp::FMul32 as u16
                || x == MirOp::FDiv32 as u16 =>
            {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, IP0, inst.lhs);
                let r = ra.resolve_read(&mut out, IP1, inst.rhs);
                emit_u32(&mut out, 0x1E27_0000 | ((l as u32) << 5));     // fmov s0, wl
                emit_u32(&mut out, 0x1E27_0001 | ((r as u32) << 5));     // fmov s1, wr
                let fp_op = match x {
                    o if o == MirOp::FAdd32 as u16 => 0x1E21_2800,
                    o if o == MirOp::FSub32 as u16 => 0x1E21_3800,
                    o if o == MirOp::FMul32 as u16 => 0x1E21_0800,
                    _ => 0x1E21_1800,
                };
                emit_u32(&mut out, fp_op);
                emit_u32(&mut out, 0x1E26_0000 | (d as u32));            // fmov wd, s0
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_off(inst.dst));
                }
            }
            x if x == MirOp::I32ToF32 as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, IP0, inst.lhs);
                emit_u32(&mut out, 0x1E22_0000 | ((l as u32) << 5));     // scvtf s0, wl
                emit_u32(&mut out, 0x1E26_0000 | (d as u32));            // fmov wd, s0
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_off(inst.dst));
                }
            }
            x if x == MirOp::F32ToI32 as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, IP0, inst.lhs);
                emit_u32(&mut out, 0x1E27_0000 | ((l as u32) << 5));     // fmov s0, wl
                emit_u32(&mut out, 0x1E38_0000 | (d as u32));            // fcvtzs wd, s0
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_off(inst.dst));
                }
            }
            x if x == MirOp::FCmpLt32 as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, IP0, inst.lhs);
                let r = ra.resolve_read(&mut out, IP1, inst.rhs);
                emit_u32(&mut out, 0x1E27_0000 | ((l as u32) << 5));     // fmov s0, wl
                emit_u32(&mut out, 0x1E27_0001 | ((r as u32) << 5));     // fmov s1, wr
                emit_u32(&mut out, 0x1E21_2000);                         // fcmp s0, s1
                emit_u32(&mut out, 0x9A9F_57E0 | (d as u32));            // cset xd, MI (NaN-safe!)
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_off(inst.dst));
                }
            }
            x if x == MirOp::Ret as u16 || x == MirOp::FRet32 as u16 => {
                ra.load_into(&mut out, 0, inst.lhs);
                emit_epilogue(&mut out, &ra);
            }
            x if x == MirOp::Ret2 as u16 => {
                let pl = ra.phys(inst.lhs);
                let pr = ra.phys(inst.rhs);
                if pr == 0 && pl == 1 {
                    emit_mov_rr(&mut out, IP0, 0);
                    emit_mov_rr(&mut out, 0, 1);
                    emit_mov_rr(&mut out, 1, IP0);
                } else if pr == 0 {
                    ra.load_into(&mut out, 1, inst.rhs);
                    ra.load_into(&mut out, 0, inst.lhs);
                } else {
                    ra.load_into(&mut out, 0, inst.lhs);
                    ra.load_into(&mut out, 1, inst.rhs);
                }
                emit_epilogue(&mut out, &ra);
            }
            other => return Err((6, format!("unsupported MIR op {other} on AArch64"))),
        }
        k += 1;
    }

    for (p, lbl, kind, aux) in fixups {
        let diff = (label_pos[lbl] as i64) - (p as i64);
        let imm = diff >> 2;
        match kind {
            0 => {
                if !(-(1 << 25)..(1 << 25)).contains(&imm) {
                    return Err((5, format!("AArch64 b imm26 out of range: {imm}")));
                }
                patch_u32(&mut out, p, 0x1400_0000 | ((imm as u32) & 0x03FF_FFFF));
            }
            1 => {
                if !(-(1 << 18)..(1 << 18)).contains(&imm) {
                    return Err((5, format!("AArch64 cbz imm19 out of range: {imm}")));
                }
                patch_u32(&mut out, p, 0xB400_0000 | (((imm as u32) & 0x7_FFFF) << 5) | aux);
            }
            2 => {
                if !(-(1 << 18)..(1 << 18)).contains(&imm) {
                    return Err((5, format!("AArch64 b.cond imm19 out of range: {imm}")));
                }
                patch_u32(&mut out, p, 0x5400_0000 | (((imm as u32) & 0x7_FFFF) << 5) | aux);
            }
            3 => {
                if !(-(1 << 18)..(1 << 18)).contains(&imm) {
                    return Err((5, format!("AArch64 cbnz imm19 out of range: {imm}")));
                }
                patch_u32(&mut out, p, 0xB500_0000 | (((imm as u32) & 0x7_FFFF) << 5) | aux);
            }
            _ => return Err((5, "unknown AArch64 fixup kind".into())),
        }
    }

    let _ = XZR;
    Ok((out, call_relocs))
}

/// Built-in 64-bit AArch64 instruction emulator for end-to-end verification on any host.
pub fn emu_exec_aarch64_i64(res: &CodegenResult, func_name: &str, args: &[i64]) -> Result<i64, String> {
    let idx = res
        .func_names
        .iter()
        .position(|n| n == func_name)
        .ok_or_else(|| format!("AArch64 function '{func_name}' not found"))?;
    let meta = res.metas[idx];
    if meta.status != 0 {
        return Err(format!("AArch64 function '{func_name}' failed codegen with status {}", meta.status));
    }

    const CODE_BASE: u64 = 0x1000_0000;
    const STACK_SIZE: usize = 65536;
    const STACK_TOP: u64 = 0x2001_0000;
    const STACK_BASE: u64 = STACK_TOP - STACK_SIZE as u64;
    const RET_SENTINEL: u64 = 0xFFFF_FFFF_FFFF_FFF0;

    let mut x = [0u64; 32]; // x[31] = SP
    let mut d_reg = [0u64; 32]; // FP d0..d31 / s0..s31 raw bits
    x[31] = STACK_TOP - 64;
    x[30] = RET_SENTINEL;
    for (i, &a) in args.iter().take(8).enumerate() {
        x[i] = a as u64;
    }

    let mut mem = vec![0xA5u8; STACK_SIZE];
    let read_reg = |r: usize, regs: &[u64; 32]| -> u64 {
        if r == 31 { 0 } else { regs[r] }
    };
    let write_reg = |r: usize, v: u64, regs: &mut [u64; 32]| {
        if r != 31 {
            regs[r] = v;
        }
    };
    let mut nzcv: (bool, bool, bool, bool) = (false, false, false, false); // (N, Z, C, V)
    let eval_cond = |cond: u32, (n, z, c, v): (bool, bool, bool, bool)| -> bool {
        match cond & 0xF {
            0 => z,               // EQ
            1 => !z,              // NE
            2 => c,               // CS/HS
            3 => !c,              // CC/LO
            4 => n,               // MI (N == 1, IEEE-754 ordered <)
            5 => !n,              // PL (N == 0)
            8 => c && !z,         // HI
            9 => !c || z,         // LS
            10 => n == v,         // GE
            11 => n != v,         // LT
            12 => !z && (n == v), // GT
            13 => z || (n != v),  // LE
            14 => true,           // AL
            _ => false,
        }
    };

    let mut pc = CODE_BASE + meta.code_offset as u64;
    for _ in 0..1_000_000usize {
        if pc == RET_SENTINEL {
            return Ok(x[0] as i64);
        }
        let off = pc
            .checked_sub(CODE_BASE)
            .ok_or_else(|| format!("AArch64 fetch OOB at 0x{pc:016x}"))? as usize;
        if off + 4 > res.code.len() {
            return Err(format!("AArch64 fetch OOB at 0x{pc:016x}"));
        }
        let w = u32::from_le_bytes([res.code[off], res.code[off + 1], res.code[off + 2], res.code[off + 3]]);
        let mut next_pc = pc + 4;

        let rd = (w & 31) as usize;
        let rn = ((w >> 5) & 31) as usize;
        let rm = ((w >> 16) & 31) as usize;
        let ra = ((w >> 10) & 31) as usize;

        if w == 0xD65F_03C0 {
            next_pc = x[30];
        } else if w == 0xD503_3BBF {
            // dmb ish
        } else if (w & 0xFC00_0000) == 0x1400_0000 {
            // b imm26
            let imm = (((w & 0x03FF_FFFF) as i32) << 6) >> 6;
            next_pc = pc.wrapping_add(((imm as i64) * 4) as u64);
        } else if (w & 0xFC00_0000) == 0x9400_0000 {
            // bl imm26
            x[30] = pc + 4;
            let imm = (((w & 0x03FF_FFFF) as i32) << 6) >> 6;
            next_pc = pc.wrapping_add(((imm as i64) * 4) as u64);
        } else if (w & 0xFF00_0000) == 0xB400_0000 {
            // cbz
            if read_reg(rd, &x) == 0 {
                let imm = ((((w >> 5) & 0x7_FFFF) as i32) << 13) >> 13;
                next_pc = pc.wrapping_add(((imm as i64) * 4) as u64);
            }
        } else if (w & 0xFF00_0000) == 0xB500_0000 {
            // cbnz
            if read_reg(rd, &x) != 0 {
                let imm = ((((w >> 5) & 0x7_FFFF) as i32) << 13) >> 13;
                next_pc = pc.wrapping_add(((imm as i64) * 4) as u64);
            }
        } else if (w & 0xFF00_0010) == 0x5400_0000 {
            // b.cond
            if eval_cond(w & 0xF, nzcv) {
                let imm = ((((w >> 5) & 0x7_FFFF) as i32) << 13) >> 13;
                next_pc = pc.wrapping_add(((imm as i64) * 4) as u64);
            }
        } else if (w & 0xFF80_0000) == 0xD280_0000 {
            // movz
            let hw = ((w >> 21) & 3) * 16;
            let imm = ((w >> 5) & 0xFFFF) as u64;
            write_reg(rd, imm << hw, &mut x);
        } else if (w & 0xFF80_0000) == 0x9280_0000 {
            // movn
            let hw = ((w >> 21) & 3) * 16;
            let imm = ((w >> 5) & 0xFFFF) as u64;
            write_reg(rd, !(imm << hw), &mut x);
        } else if (w & 0xFF80_0000) == 0xF280_0000 {
            // movk
            let hw = ((w >> 21) & 3) * 16;
            let imm = ((w >> 5) & 0xFFFF) as u64;
            let cur = read_reg(rd, &x) & !(0xFFFFu64 << hw);
            write_reg(rd, cur | (imm << hw), &mut x);
        } else if (w & 0xFFC0_0000) == 0x9100_0000 {
            // add imm12 (supports SP!)
            let imm = ((w >> 10) & 0xFFF) as u64;
            let res = x[rn].wrapping_add(imm);
            x[rd] = res;
        } else if (w & 0xFFC0_0000) == 0xD100_0000 {
            // sub imm12 (supports SP!)
            let imm = ((w >> 10) & 0xFFF) as u64;
            let res = x[rn].wrapping_sub(imm);
            x[rd] = res;
        } else if (w & 0xFFC0_0000) == 0xF100_0000 {
            // subs imm12 (cmp)
            let a = if rn == 31 { x[31] } else { x[rn] };
            let b = ((w >> 10) & 0xFFF) as u64;
            let (res, borrow) = a.overflowing_sub(b);
            let (_, ovf) = (a as i64).overflowing_sub(b as i64);
            nzcv = ((res as i64) < 0, res == 0, !borrow, ovf);
            write_reg(rd, res, &mut x);
        } else if (w & 0xFFE0_FC00) == 0x8B00_0000 {
            write_reg(rd, read_reg(rn, &x).wrapping_add(read_reg(rm, &x)), &mut x);
        } else if (w & 0xFFE0_FC00) == 0xCB00_0000 {
            write_reg(rd, read_reg(rn, &x).wrapping_sub(read_reg(rm, &x)), &mut x);
        } else if (w & 0xFFE0_FC00) == 0xEB00_0000 {
            let a = read_reg(rn, &x);
            let b = read_reg(rm, &x);
            let (res, borrow) = a.overflowing_sub(b);
            let (_, ovf) = (a as i64).overflowing_sub(b as i64);
            nzcv = ((res as i64) < 0, res == 0, !borrow, ovf);
            write_reg(rd, res, &mut x);
        } else if (w & 0xFFE0_FC00) == 0x8A00_0000 {
            write_reg(rd, read_reg(rn, &x) & read_reg(rm, &x), &mut x);
        } else if (w & 0xFFE0_FC00) == 0x8A20_0000 {
            write_reg(rd, read_reg(rn, &x) & !read_reg(rm, &x), &mut x);
        } else if (w & 0xFFE0_FC00) == 0xAA00_0000 {
            write_reg(rd, read_reg(rn, &x) | read_reg(rm, &x), &mut x);
        } else if (w & 0xFFE0_FC00) == 0xCA00_0000 {
            write_reg(rd, read_reg(rn, &x) ^ read_reg(rm, &x), &mut x);
        } else if (w & 0xFFE0_8000) == 0x9B00_0000 {
            // madd
            write_reg(
                rd,
                read_reg(ra, &x).wrapping_add(read_reg(rn, &x).wrapping_mul(read_reg(rm, &x))),
                &mut x,
            );
        } else if (w & 0xFFE0_8000) == 0x9B00_8000 {
            // msub
            write_reg(
                rd,
                read_reg(ra, &x).wrapping_sub(read_reg(rn, &x).wrapping_mul(read_reg(rm, &x))),
                &mut x,
            );
        } else if (w & 0xFFE0_FC00) == 0x9BC0_7C00 {
            // umulh
            let p = (read_reg(rn, &x) as u128) * (read_reg(rm, &x) as u128);
            write_reg(rd, (p >> 64) as u64, &mut x);
        } else if (w & 0xFFE0_FC00) == 0x9AC0_0C00 {
            // sdiv
            let a = read_reg(rn, &x) as i64;
            let b = read_reg(rm, &x) as i64;
            let q = if b == 0 { 0 } else { a.wrapping_div(b) };
            write_reg(rd, q as u64, &mut x);
        } else if (w & 0xFFE0_FC00) == 0x9AC0_0800 {
            // udiv
            let a = read_reg(rn, &x);
            let b = read_reg(rm, &x);
            write_reg(rd, if b == 0 { 0 } else { a / b }, &mut x);
        } else if (w & 0xFFE0_FC00) == 0x9AC0_2000 {
            // lslv
            write_reg(rd, read_reg(rn, &x).wrapping_shl((read_reg(rm, &x) & 63) as u32), &mut x);
        } else if (w & 0xFFE0_FC00) == 0x9AC0_2400 {
            // lsrv
            write_reg(rd, read_reg(rn, &x).wrapping_shr((read_reg(rm, &x) & 63) as u32), &mut x);
        } else if (w & 0xFFE0_FC00) == 0x9AC0_2800 {
            // asrv
            write_reg(
                rd,
                ((read_reg(rn, &x) as i64).wrapping_shr((read_reg(rm, &x) & 63) as u32)) as u64,
                &mut x,
            );
        } else if (w & 0xFFC0_0000) == 0xD340_0000 {
            // ubfm 64-bit: lsr #immr (imms == 63) or lsl #(64 - immr) (imms + 1 == immr)
            let immr = (w >> 16) & 63;
            let imms = (w >> 10) & 63;
            if imms == 63 {
                write_reg(rd, read_reg(rn, &x).wrapping_shr(immr), &mut x);
            } else if imms + 1 == immr {
                write_reg(rd, read_reg(rn, &x).wrapping_shl(64 - immr), &mut x);
            } else {
                return Err(format!("AArch64 unsupported ubfm 0x{w:08x}"));
            }
        } else if (w & 0xFFC0_0000) == 0x9340_0000 {
            // sbfm 64-bit: asr #immr (imms == 63)
            let immr = (w >> 16) & 63;
            let imms = (w >> 10) & 63;
            if imms == 63 {
                write_reg(rd, ((read_reg(rn, &x) as i64).wrapping_shr(immr)) as u64, &mut x);
            } else {
                return Err(format!("AArch64 unsupported sbfm 0x{w:08x}"));
            }
        } else if (w & 0xFFE0_0000) == 0x1380_0000 {
            // extr w (ror w when rn == rm)
            let sa = (w >> 10) & 31;
            let v = read_reg(rn, &x) as u32;
            write_reg(rd, v.rotate_right(sa) as u64, &mut x);
        } else if (w & 0xFFE0_0C00) == 0x9A80_0400 {
            // csinc
            let cond = (w >> 12) & 0xF;
            let v = if eval_cond(cond, nzcv) {
                read_reg(rn, &x)
            } else {
                read_reg(rm, &x).wrapping_add(1)
            };
            write_reg(rd, v, &mut x);
        } else if (w & 0xFFE0_0C00) == 0xDA80_0400 {
            // csneg (cneg when rn == rm)
            let cond = (w >> 12) & 0xF;
            let v = if eval_cond(cond, nzcv) {
                read_reg(rn, &x)
            } else {
                read_reg(rm, &x).wrapping_neg()
            };
            write_reg(rd, v, &mut x);
        } else if (w & 0xFFC0_0000) == 0xA900_0000 {
            // stp offset
            let imm7 = ((((w >> 15) & 0x7F) as i32) << 25) >> 25;
            let addr = x[rn].wrapping_add(((imm7 as i64) * 8) as u64);
            let o = (addr - STACK_BASE) as usize;
            mem[o..o + 8].copy_from_slice(&read_reg(rd, &x).to_le_bytes());
            mem[o + 8..o + 16].copy_from_slice(&read_reg(ra, &x).to_le_bytes());
        } else if (w & 0xFFC0_0000) == 0xA940_0000 {
            // ldp offset
            let imm7 = ((((w >> 15) & 0x7F) as i32) << 25) >> 25;
            let addr = x[rn].wrapping_add(((imm7 as i64) * 8) as u64);
            let o = (addr - STACK_BASE) as usize;
            let v1 = u64::from_le_bytes(mem[o..o + 8].try_into().unwrap());
            let v2 = u64::from_le_bytes(mem[o + 8..o + 16].try_into().unwrap());
            write_reg(rd, v1, &mut x);
            write_reg(ra, v2, &mut x);
        } else if (w & 0xFFC0_0000) == 0xF940_0000 {
            // ldr x [xn, #imm12*8]
            let off = (((w >> 10) & 0xFFF) as u64) * 8;
            let addr = x[rn].wrapping_add(off);
            let o = (addr - STACK_BASE) as usize;
            write_reg(rd, u64::from_le_bytes(mem[o..o + 8].try_into().unwrap()), &mut x);
        } else if (w & 0xFFC0_0000) == 0xF900_0000 {
            // str x [xn, #imm12*8]
            let off = (((w >> 10) & 0xFFF) as u64) * 8;
            let addr = x[rn].wrapping_add(off);
            let o = (addr - STACK_BASE) as usize;
            mem[o..o + 8].copy_from_slice(&read_reg(rd, &x).to_le_bytes());
        } else if (w & 0xFFC0_0000) == 0xB940_0000 {
            let off = (((w >> 10) & 0xFFF) as u64) * 4;
            let o = (x[rn].wrapping_add(off) - STACK_BASE) as usize;
            write_reg(rd, u32::from_le_bytes(mem[o..o + 4].try_into().unwrap()) as u64, &mut x);
        } else if (w & 0xFFC0_0000) == 0xB900_0000 {
            let off = (((w >> 10) & 0xFFF) as u64) * 4;
            let o = (x[rn].wrapping_add(off) - STACK_BASE) as usize;
            mem[o..o + 4].copy_from_slice(&(read_reg(rd, &x) as u32).to_le_bytes());
        } else if (w & 0xFFC0_0000) == 0x7940_0000 {
            let off = (((w >> 10) & 0xFFF) as u64) * 2;
            let o = (x[rn].wrapping_add(off) - STACK_BASE) as usize;
            write_reg(rd, u16::from_le_bytes(mem[o..o + 2].try_into().unwrap()) as u64, &mut x);
        } else if (w & 0xFFC0_0000) == 0x7900_0000 {
            let off = (((w >> 10) & 0xFFF) as u64) * 2;
            let o = (x[rn].wrapping_add(off) - STACK_BASE) as usize;
            mem[o..o + 2].copy_from_slice(&(read_reg(rd, &x) as u16).to_le_bytes());
        } else if (w & 0xFFC0_0000) == 0x3940_0000 {
            let off = ((w >> 10) & 0xFFF) as u64;
            let o = (x[rn].wrapping_add(off) - STACK_BASE) as usize;
            write_reg(rd, mem[o] as u64, &mut x);
        } else if (w & 0xFFC0_0000) == 0x3900_0000 {
            let off = ((w >> 10) & 0xFFF) as u64;
            let o = (x[rn].wrapping_add(off) - STACK_BASE) as usize;
            mem[o] = read_reg(rd, &x) as u8;
        } else if (w & 0xFFFF_FC00) == 0x9E67_0000 {
            d_reg[rd] = read_reg(rn, &x); // fmov dd, xn
        } else if (w & 0xFFFF_FC00) == 0x9E66_0000 {
            write_reg(rd, d_reg[rn], &mut x); // fmov xd, dn
        } else if (w & 0xFFFF_FC00) == 0x1E27_0000 {
            d_reg[rd] = (read_reg(rn, &x) as u32) as u64; // fmov sd, wn
        } else if (w & 0xFFFF_FC00) == 0x1E26_0000 {
            write_reg(rd, (d_reg[rn] as u32) as u64, &mut x); // fmov wd, sn
        } else if (w & 0xFFFF_FC00) == 0x9E62_0000 {
            d_reg[rd] = ((read_reg(rn, &x) as i64) as f64).to_bits(); // scvtf dd, xn
        } else if (w & 0xFFFF_FC00) == 0x9E78_0000 {
            write_reg(rd, (f64::from_bits(d_reg[rn]) as i64) as u64, &mut x); // fcvtzs xd, dn
        } else if (w & 0xFFFF_FC00) == 0x1E22_0000 {
            d_reg[rd] = ((read_reg(rn, &x) as i32) as f32).to_bits() as u64; // scvtf sd, wn
        } else if (w & 0xFFFF_FC00) == 0x1E38_0000 {
            write_reg(rd, ((f32::from_bits(d_reg[rn] as u32) as i32) as u32) as u64, &mut x); // fcvtzs wd, sn
        } else if (w & 0xFFE0_FC00) == 0x1E60_2800 {
            d_reg[rd] = (f64::from_bits(d_reg[rn]) + f64::from_bits(d_reg[rm])).to_bits();
        } else if (w & 0xFFE0_FC00) == 0x1E60_3800 {
            d_reg[rd] = (f64::from_bits(d_reg[rn]) - f64::from_bits(d_reg[rm])).to_bits();
        } else if (w & 0xFFE0_FC00) == 0x1E60_0800 {
            d_reg[rd] = (f64::from_bits(d_reg[rn]) * f64::from_bits(d_reg[rm])).to_bits();
        } else if (w & 0xFFE0_FC00) == 0x1E60_1800 {
            d_reg[rd] = (f64::from_bits(d_reg[rn]) / f64::from_bits(d_reg[rm])).to_bits();
        } else if (w & 0xFFE0_FC00) == 0x1E20_2800 {
            d_reg[rd] = (f32::from_bits(d_reg[rn] as u32) + f32::from_bits(d_reg[rm] as u32)).to_bits() as u64;
        } else if (w & 0xFFE0_FC00) == 0x1E20_3800 {
            d_reg[rd] = (f32::from_bits(d_reg[rn] as u32) - f32::from_bits(d_reg[rm] as u32)).to_bits() as u64;
        } else if (w & 0xFFE0_FC00) == 0x1E20_0800 {
            d_reg[rd] = (f32::from_bits(d_reg[rn] as u32) * f32::from_bits(d_reg[rm] as u32)).to_bits() as u64;
        } else if (w & 0xFFE0_FC00) == 0x1E20_1800 {
            d_reg[rd] = (f32::from_bits(d_reg[rn] as u32) / f32::from_bits(d_reg[rm] as u32)).to_bits() as u64;
        } else if (w & 0xFFE0_FC1F) == 0x1E60_2000 {
            let a = f64::from_bits(d_reg[rn]);
            let b = f64::from_bits(d_reg[rm]);
            nzcv = if a.is_nan() || b.is_nan() {
                (false, false, true, true)
            } else if a < b {
                (true, false, false, false)
            } else if a == b {
                (false, true, true, false)
            } else {
                (false, false, true, false)
            };
        } else if (w & 0xFFE0_FC1F) == 0x1E20_2000 {
            let a = f32::from_bits(d_reg[rn] as u32);
            let b = f32::from_bits(d_reg[rm] as u32);
            nzcv = if a.is_nan() || b.is_nan() {
                (false, false, true, true)
            } else if a < b {
                (true, false, false, false)
            } else if a == b {
                (false, true, true, false)
            } else {
                (false, false, true, false)
            };
        } else {
            return Err(format!("unsupported AArch64 instruction 0x{w:08x} at pc=0x{pc:016x}"));
        }

        pc = next_pc;
    }
    Err("AArch64 emulator step limit exceeded".into())
}
