//! RISC-V `RV32IMAC` machine-code emitter (ILP32 calling convention) with
//! expanded 16-bit RVC (`c.mv`, `c.li`, `c.addi`, `c.addi16sp`, `c.add`, `c.sub`,
//! `c.xor`, `c.or`, `c.and`, `c.andi`, `c.slli`, `c.srli`, `c.srai`, `c.lw`, `c.sw`,
//! `c.lwsp`, `c.swsp`, `c.j`, `c.beqz`, `c.bnez`, `c.ret`, `c.nop`) support,
//! unsigned 32-bit `divu`/`remu`/`bltu`/`bgeu`/`sltu`, and `fence rw,rw`.
//! Byte-for-byte matched by `k_mir_to_riscv32` in `cuda/gpurustc_kernels.cu`.

use gpurustc_ir::{
    CODEGEN_STATUS_UNSUPPORTED_64BIT_ON_MCU, CallReloc, MirFuncHeader, MirInst, MirOp,
};

use crate::MAX_LABELS;

// Matches the 64-vreg tracking tables in `k_mir_to_riscv32` (`cuda/gpurustc_kernels.cu`).
const MCU_MAX_REGS: usize = 64;

// RISC-V architectural register numbers
const X_ZERO: u8 = 0;
const X_RA: u8 = 1;
const X_SP: u8 = 2;
const X_T0: u8 = 5;
const X_T1: u8 = 6;
const X_T2: u8 = 7;

#[inline]
fn is_rvc_reg(r: u8) -> bool {
    (8..=15).contains(&r)
}

#[inline]
fn emit_u16(buf: &mut Vec<u8>, v: u16) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn emit_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn emit_r(buf: &mut Vec<u8>, f7: u32, rs2: u8, rs1: u8, f3: u32, rd: u8) {
    emit_u32(
        buf,
        (f7 << 25)
            | ((rs2 as u32 & 31) << 20)
            | ((rs1 as u32 & 31) << 15)
            | (f3 << 12)
            | ((rd as u32 & 31) << 7)
            | 0x33,
    );
}

#[inline]
fn emit_i(buf: &mut Vec<u8>, op: u32, f3: u32, rd: u8, rs1: u8, imm: i32) {
    emit_u32(
        buf,
        (((imm as u32) & 0xFFF) << 20)
            | ((rs1 as u32 & 31) << 15)
            | (f3 << 12)
            | ((rd as u32 & 31) << 7)
            | op,
    );
}

#[inline]
fn emit_s(buf: &mut Vec<u8>, f3: u32, rs1: u8, rs2: u8, imm: i32) {
    let u = imm as u32;
    emit_u32(
        buf,
        (((u >> 5) & 0x7F) << 25)
            | ((rs2 as u32 & 31) << 20)
            | ((rs1 as u32 & 31) << 15)
            | (f3 << 12)
            | ((u & 0x1F) << 7)
            | 0x23,
    );
}

#[inline]
fn emit_lui(buf: &mut Vec<u8>, rd: u8, imm20: u32) {
    if rd != 0 && rd != 2 && ((1..=31).contains(&imm20) || (0xFFFE0..=0xFFFFF).contains(&imm20)) {
        let nz = imm20 & 0x3F;
        emit_u16(
            buf,
            0x6001
                | ((((nz >> 5) & 1) as u16) << 12)
                | ((rd as u16) << 7)
                | (((nz & 0x1F) as u16) << 2),
        );
        return;
    }
    emit_u32(buf, (imm20 << 12) | ((rd as u32 & 31) << 7) | 0x37);
}

#[inline]
fn encode_b(f3: u32, rs1: u8, rs2: u8, imm: i32) -> u32 {
    let u = imm as u32;
    (((u >> 12) & 1) << 31)
        | (((u >> 5) & 0x3F) << 25)
        | ((rs2 as u32 & 31) << 20)
        | ((rs1 as u32 & 31) << 15)
        | (f3 << 12)
        | (((u >> 1) & 0xF) << 8)
        | (((u >> 11) & 1) << 7)
        | 0x63
}

#[inline]
pub fn encode_j(rd: u8, imm: i32) -> u32 {
    let u = imm as u32;
    (((u >> 20) & 1) << 31)
        | (((u >> 1) & 0x3FF) << 21)
        | (((u >> 11) & 1) << 20)
        | (((u >> 12) & 0xFF) << 12)
        | ((rd as u32 & 31) << 7)
        | 0x6F
}

#[inline]
fn encode_c_j(imm: i32) -> u16 {
    let u = imm as u32;
    (0xA001u16)
        | ((((u >> 11) & 1) as u16) << 12)
        | ((((u >> 4) & 1) as u16) << 11)
        | ((((u >> 8) & 3) as u16) << 9)
        | ((((u >> 10) & 1) as u16) << 8)
        | ((((u >> 6) & 1) as u16) << 7)
        | ((((u >> 7) & 1) as u16) << 6)
        | ((((u >> 1) & 7) as u16) << 3)
        | ((((u >> 5) & 1) as u16) << 2)
}

#[inline]
fn encode_c_b(is_bnez: bool, rs1: u8, imm: i32) -> u16 {
    let u = imm as u32;
    let base = if is_bnez { 0xE001u16 } else { 0xC001u16 };
    base | ((((u >> 8) & 1) as u16) << 12)
        | ((((u >> 3) & 3) as u16) << 10)
        | (((rs1 - 8) as u16) << 7)
        | ((((u >> 6) & 3) as u16) << 5)
        | ((((u >> 1) & 3) as u16) << 3)
        | ((((u >> 5) & 1) as u16) << 2)
}

#[inline]
fn emit_mv(buf: &mut Vec<u8>, rd: u8, rs: u8) {
    if rd == rs {
        return;
    }
    if rd != 0 && rs != 0 {
        // c.mv rd, rs
        emit_u16(buf, 0x8002 | ((rd as u16) << 7) | ((rs as u16) << 2));
    } else {
        emit_i(buf, 0x13, 0, rd, rs, 0);
    }
}

#[inline]
fn emit_addi(buf: &mut Vec<u8>, rd: u8, rs1: u8, imm: i32) {
    if imm == 0 && rd == rs1 {
        return;
    }
    if rd == X_SP && rs1 == X_SP && imm != 0 && (imm & 15) == 0 && (-512..=496).contains(&imm) {
        // c.addi16sp
        let u = imm as u32;
        emit_u16(
            buf,
            0x6101
                | ((((u >> 9) & 1) as u16) << 12)
                | ((((u >> 4) & 1) as u16) << 6)
                | ((((u >> 6) & 1) as u16) << 5)
                | ((((u >> 7) & 3) as u16) << 3)
                | ((((u >> 5) & 1) as u16) << 2),
        );
    } else if rd == rs1 && rd != 0 && (-32..=31).contains(&imm) && imm != 0 {
        let u = (imm as i8) as u8;
        emit_u16(
            buf,
            0x0001
                | ((((u >> 5) & 1) as u16) << 12)
                | ((rd as u16) << 7)
                | (((u & 0x1F) as u16) << 2),
        );
    } else if (-2048..=2047).contains(&imm) {
        emit_i(buf, 0x13, 0, rd, rs1, imm);
    } else {
        emit_li32(buf, X_T2, imm as u32);
        emit_r(buf, 0, X_T2, rs1, 0, rd);
    }
}

#[inline]
fn emit_li32(buf: &mut Vec<u8>, rd: u8, val: u32) {
    let s = val as i32;
    if (-32..=31).contains(&s) && rd != 0 {
        // c.li rd, imm
        let u = (s as i8) as u8;
        emit_u16(
            buf,
            0x4001
                | ((((u >> 5) & 1) as u16) << 12)
                | ((rd as u16) << 7)
                | (((u & 0x1F) as u16) << 2),
        );
        return;
    }
    if (-2048..=2047).contains(&s) {
        emit_i(buf, 0x13, 0, rd, X_ZERO, s);
        return;
    }
    let hi = val.wrapping_add(0x800) >> 12;
    let lo = s.wrapping_sub((hi << 12) as i32);
    emit_lui(buf, rd, hi);
    if lo != 0 {
        emit_i(buf, 0x13, 0, rd, rd, lo);
    }
}

#[inline]
fn emit_add_rr(buf: &mut Vec<u8>, rd: u8, rs1: u8, rs2: u8) {
    if rd == rs1 && rd != 0 && rs2 != 0 {
        // c.add rd, rs2
        emit_u16(buf, 0x9002 | ((rd as u16) << 7) | ((rs2 as u16) << 2));
    } else if rd == rs2 && rd != 0 && rs1 != 0 {
        // c.add rd, rs1 (commutative)
        emit_u16(buf, 0x9002 | ((rd as u16) << 7) | ((rs1 as u16) << 2));
    } else {
        emit_r(buf, 0, rs2, rs1, 0, rd);
    }
}

#[inline]
fn emit_rvc_alu_or_r(buf: &mut Vec<u8>, f7: u32, f3: u32, subop: u16, comm: bool, rd: u8, rs1: u8, rs2: u8) {
    if is_rvc_reg(rd) && rd == rs1 && is_rvc_reg(rs2) {
        emit_u16(buf, 0x8C01 | (subop << 5) | (((rd - 8) as u16) << 7) | (((rs2 - 8) as u16) << 2));
    } else if comm && is_rvc_reg(rd) && rd == rs2 && is_rvc_reg(rs1) {
        emit_u16(buf, 0x8C01 | (subop << 5) | (((rd - 8) as u16) << 7) | (((rs1 - 8) as u16) << 2));
    } else {
        emit_r(buf, f7, rs2, rs1, f3, rd);
    }
}

#[inline]
fn emit_lw_sp(buf: &mut Vec<u8>, rd: u8, disp: i32) {
    if rd != 0 && (0..=252).contains(&disp) && (disp & 3) == 0 {
        // c.lwsp rd, disp(sp)
        let u = disp as u32;
        emit_u16(
            buf,
            0x4002
                | ((((u >> 5) & 1) as u16) << 12)
                | ((rd as u16) << 7)
                | ((((u >> 2) & 7) as u16) << 4)
                | ((((u >> 6) & 3) as u16) << 2),
        );
    } else if (0..=2047).contains(&disp) {
        emit_i(buf, 0x03, 2, rd, X_SP, disp);
    } else {
        emit_li32(buf, X_T2, disp as u32);
        emit_r(buf, 0, X_T2, X_SP, 0, X_T2);
        emit_i(buf, 0x03, 2, rd, X_T2, 0);
    }
}

#[inline]
fn emit_sw_sp(buf: &mut Vec<u8>, rs2: u8, disp: i32) {
    if (0..=252).contains(&disp) && (disp & 3) == 0 {
        // c.swsp rs2, disp(sp)
        let u = disp as u32;
        emit_u16(
            buf,
            0xC002
                | ((((u >> 2) & 15) as u16) << 9)
                | ((((u >> 6) & 3) as u16) << 7)
                | ((rs2 as u16) << 2),
        );
    } else if (0..=2047).contains(&disp) {
        emit_s(buf, 2, X_SP, rs2, disp);
    } else {
        emit_li32(buf, X_T2, disp as u32);
        emit_r(buf, 0, X_T2, X_SP, 0, X_T2);
        emit_s(buf, 2, X_T2, rs2, 0);
    }
}

/// Patch a previously emitted RV32 `jal rd, rel21` instruction in-place.
pub fn patch_riscv32_jal(code: &mut [u8], patch_offset: usize, target_offset: usize) -> Result<(), String> {
    let rel = (target_offset as i64) - (patch_offset as i64);
    if !(-1_048_576..=1_048_574).contains(&rel) || (rel & 1) != 0 {
        return Err(format!("RV32 jal target offset out of range: {rel}"));
    }
    let old = u32::from_le_bytes(code[patch_offset..patch_offset + 4].try_into().unwrap());
    let rd = ((old >> 7) & 31) as u8;
    let insn = encode_j(rd, rel as i32);
    code[patch_offset..patch_offset + 4].copy_from_slice(&insn.to_le_bytes());
    Ok(())
}

/// Check whether a MIR instruction requires native 64-bit integer or f64 ops
/// unsupported on RV32IMAC.
pub fn is_unsupported_64bit_on_mcu(inst: &MirInst) -> bool {
    let op = inst.op;
    if op == MirOp::Load64 as u16
        || op == MirOp::Store64 as u16
        || (op >= MirOp::FAdd64 as u16 && op <= MirOp::FCmpLt64 as u16)
    {
        return true;
    }
    if op == MirOp::ConstI64 as u16 {
        let min_i32 = i32::MIN as i64;
        let max_u32 = u32::MAX as i64;
        if inst.imm < min_i32 || inst.imm > max_u32 {
            return true;
        }
    }
    false
}

/// Returns `true` if any instruction in `insts` requires 64-bit integer or `f64`
/// semantics on a 32-bit MCU, including `Shl`/`Shr`/`ShrU` by a known constant
/// outside `0..32` (loaded via `ConstI64` in the same block or single-def).
pub fn has_unsupported_64bit_on_mcu(insts: &[MirInst]) -> bool {
    let mut max_r = 0usize;
    for inst in insts {
        if is_unsupported_64bit_on_mcu(inst) {
            return true;
        }
        max_r = max_r.max(inst.dst as usize + 1).max(inst.lhs as usize + 1).max(inst.rhs as usize + 1);
    }
    let mut def_cnt = vec![0u32; max_r];
    let mut single_c = vec![None::<i64>; max_r];
    for inst in insts {
        let writes = !matches!(
            inst.op,
            0 | 20 | 21 | 22 | 23 | 25 | 28 | 30 | 32 | 43 | 50 | 52 | 61
        );
        if writes && (inst.dst as usize) < max_r {
            let d = inst.dst as usize;
            def_cnt[d] = def_cnt[d].saturating_add(1);
            if def_cnt[d] == 1 && inst.op == MirOp::ConstI64 as u16 {
                single_c[d] = Some(inst.imm);
            } else {
                single_c[d] = None;
            }
        }
    }
    let mut cval = vec![None::<i64>; max_r];
    for inst in insts {
        match inst.op {
            x if x == MirOp::Nop as u16 => continue,
            x if x == MirOp::Label as u16
                || x == MirOp::Jmp as u16
                || x == MirOp::BrIfZero as u16
                || x == MirOp::Call as u16
                || x == MirOp::Ret as u16
                || x == MirOp::Ret2 as u16
                || x == MirOp::FRet32 as u16 =>
            {
                cval.fill(None);
            }
            x if x == MirOp::ConstI64 as u16 => {
                if (inst.dst as usize) < max_r {
                    cval[inst.dst as usize] = Some(inst.imm);
                }
            }
            x if x == MirOp::Shl as u16
                || x == MirOp::Shr as u16
                || x == MirOp::ShrU as u16 =>
            {
                let sh_opt = if (inst.rhs as usize) < max_r {
                    cval[inst.rhs as usize].or(single_c[inst.rhs as usize])
                } else {
                    None
                };
                if let Some(sh) = sh_opt {
                    if !(0..32).contains(&sh) {
                        return true;
                    }
                }
                if (inst.dst as usize) < max_r {
                    cval[inst.dst as usize] = None;
                }
            }
            _ => {
                let writes = !matches!(
                    inst.op,
                    0 | 20 | 21 | 22 | 23 | 25 | 28 | 30 | 32 | 43 | 50 | 52 | 61
                );
                if writes && (inst.dst as usize) < max_r {
                    cval[inst.dst as usize] = None;
                }
            }
        }
    }
    false
}

#[inline]
fn is_foldable_const_rv(insts: &[MirInst], k: usize, reg_uses: &[u16; MCU_MAX_REGS]) -> bool {
    if k + 1 >= insts.len() {
        return false;
    }
    let cur = insts[k];
    if cur.op != MirOp::ConstI64 as u16 {
        return false;
    }
    let c = cur.dst;
    if (c as usize) >= MCU_MAX_REGS || reg_uses[c as usize] != 2 {
        return false;
    }
    let nxt = insts[k + 1];
    if nxt.rhs != c || nxt.lhs == c {
        return false;
    }
    match nxt.op {
        3 | 9 | 10 => (-2048..=2047).contains(&cur.imm),
        8 => (-2048..=2047).contains(&cur.imm) || cur.imm == 0xFFFF,
        4 => (-2047..=2048).contains(&cur.imm),
        11 | 12 | 40 => (0..=31).contains(&cur.imm),
        14..=19 | 46..=49 => cur.imm == 0,
        _ => false,
    }
}

#[inline]
fn is_fused_cmp_br_rv(insts: &[MirInst], k: usize, reg_uses: &[u16; MCU_MAX_REGS]) -> bool {
    if k + 1 >= insts.len() {
        return false;
    }
    let cur = insts[k];
    let is_cmp = (cur.op >= MirOp::CmpEq as u16 && cur.op <= MirOp::CmpGe as u16)
        || (cur.op >= MirOp::CmpLtU as u16 && cur.op <= MirOp::CmpGeU as u16);
    is_cmp
        && (cur.dst as usize) < MCU_MAX_REGS
        && reg_uses[cur.dst as usize] == 2
        && insts[k + 1].op == MirOp::BrIfZero as u16
        && insts[k + 1].lhs == cur.dst
}

struct RvRegAlloc {
    reg_uses: [u16; MCU_MAX_REGS],
    vreg_phys: [i8; MCU_MAX_REGS],
    vreg_spill: [i16; MCU_MAX_REGS],
    saved_regs: [u8; 13],
    n_saved: usize,
    has_call: bool,
    n_spills_tracked: i32,
    frame_size: i32,
}

impl RvRegAlloc {
    fn build(func: &MirFuncHeader, insts: &[MirInst]) -> Self {
        let mut reg_uses = [0u16; MCU_MAX_REGS];
        let mut reg_score = [0u32; MCU_MAX_REGS];
        let mut has_call = false;

        let mut label_idx = [u32::MAX; MAX_LABELS];
        let mut loops = [(0usize, 0usize); 16];
        let mut n_loops = 0usize;
        for (k, inst) in insts.iter().enumerate() {
            if inst.op == MirOp::Label as u16 && (0..MAX_LABELS as i64).contains(&inst.imm) {
                label_idx[inst.imm as usize] = k as u32;
            } else if inst.op == MirOp::Jmp as u16 && (0..MAX_LABELS as i64).contains(&inst.imm) {
                let li = label_idx[inst.imm as usize];
                if li != u32::MAX && (li as usize) < k && n_loops < 16 {
                    loops[n_loops] = (li as usize, k);
                    n_loops += 1;
                }
            }
        }

        let bump = |uses: &mut [u16; MCU_MAX_REGS], scores: &mut [u32; MCU_MAX_REGS], r: u16, w: u32| {
            let idx = r as usize;
            if idx < MCU_MAX_REGS {
                uses[idx] = uses[idx].saturating_add(1);
                scores[idx] = scores[idx].saturating_add(w);
            }
        };

        for (k, inst) in insts.iter().enumerate() {
            let mut w = 1u32;
            for l in 0..n_loops {
                if k >= loops[l].0 && k <= loops[l].1 && w < 64 {
                    w *= 8;
                }
            }
            match inst.op {
                0 | 20 | 21 | 50 => {}
                1 => bump(&mut reg_uses, &mut reg_score, inst.dst, w),
                2 | 13 | 29 | 31 | 41 | 42 => {
                    bump(&mut reg_uses, &mut reg_score, inst.dst, w);
                    bump(&mut reg_uses, &mut reg_score, inst.lhs, w);
                }
                30 | 32 | 43 => {
                    bump(&mut reg_uses, &mut reg_score, inst.lhs, w);
                    bump(&mut reg_uses, &mut reg_score, inst.rhs, w);
                }
                3..=12 | 14..=19 | 40 | 44..=49 | 62 => {
                    bump(&mut reg_uses, &mut reg_score, inst.dst, w);
                    bump(&mut reg_uses, &mut reg_score, inst.lhs, w);
                    bump(&mut reg_uses, &mut reg_score, inst.rhs, w);
                }
                22 | 23 => bump(&mut reg_uses, &mut reg_score, inst.lhs, w),
                52 => {
                    bump(&mut reg_uses, &mut reg_score, inst.lhs, w);
                    bump(&mut reg_uses, &mut reg_score, inst.rhs, w);
                }
                24 => bump(&mut reg_uses, &mut reg_score, inst.dst, w),
                25 => {
                    has_call = true;
                    bump(&mut reg_uses, &mut reg_score, inst.lhs, w);
                }
                26 => {
                    has_call = true;
                    bump(&mut reg_uses, &mut reg_score, inst.dst, w);
                }
                _ => {}
            }
        }

        // Exclude single-use foldable constants and fused Cmp*+BrIfZero temps from wasting physical registers!
        let mut skip_reg = [false; MCU_MAX_REGS];
        let mut used_vregs = 0usize;
        for k in 0..insts.len() {
            if is_foldable_const_rv(insts, k, &reg_uses)
                || is_fused_cmp_br_rv(insts, k, &reg_uses)
            {
                skip_reg[insts[k].dst as usize] = true;
            }
        }
        for r in 0..MCU_MAX_REGS {
            if reg_uses[r] > 0 && !skip_reg[r] {
                used_vregs += 1;
            }
        }

        let mut vreg_phys = [-1i8; MCU_MAX_REGS];
        let mut vreg_spill = [-1i16; MCU_MAX_REGS];
        let mut phys_taken = [false; 32];
        let mut saved_regs = [0u8; 13];
        let mut n_saved = 0usize;
        if has_call {
            saved_regs[n_saved] = X_RA;
            n_saved += 1;
        }

        let leaf_rvc_mode = !has_call && used_vregs <= 12 && (func.reg_count as usize) <= MCU_MAX_REGS;
        let has_param_4_7 = insts.iter().any(|ins| ins.op == MirOp::Param as u16 && ins.imm >= 4);
        if leaf_rvc_mode {
            // Keep entry-block Params in-place in a0..a7 (x10..x17, a0..a5 are RVC-prime -> 0 moves!)
            for inst in insts {
                if inst.op == MirOp::Label as u16
                    || inst.op == MirOp::Jmp as u16
                    || inst.op == MirOp::BrIfZero as u16
                    || inst.op == MirOp::Call as u16
                {
                    break;
                }
                if inst.op == MirOp::Param as u16 && (0..=7).contains(&inst.imm) {
                    let d = inst.dst as usize;
                    let p = 10 + inst.imm as usize;
                    if d < MCU_MAX_REGS && vreg_phys[d] == -1 && !phys_taken[p] {
                        vreg_phys[d] = p as i8;
                        phys_taken[p] = true;
                    }
                }
            }
        }

        // Leaf: caller-saved RVC-prime a0..a5 first (0 prologue!), then a6..a7, t3..t6, then s0..s11.
        // Non-leaf: callee-saved s0..s11 only (keep s0/s1 first since they are RVC-prime x8..x9).
        let mut pool = [0u8; 24];
        let mut pool_len = 0usize;
        if leaf_rvc_mode {
            for r in [10u8, 11, 12, 13, 14, 15, 16, 17, 28, 29, 30, 31] {
                pool[pool_len] = r;
                pool_len += 1;
            }
        } else if !has_call {
            let early: &[u8] = if has_param_4_7 {
                &[28u8, 29, 30, 31]
            } else {
                &[28u8, 29, 30, 31, 14, 15, 16, 17]
            };
            for &r in early {
                pool[pool_len] = r;
                pool_len += 1;
            }
        }
        for r in [8u8, 9, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27] {
            pool[pool_len] = r;
            pool_len += 1;
        }

        for &phys in &pool[..pool_len] {
            if phys_taken[phys as usize] {
                continue;
            }
            let mut best_r = MCU_MAX_REGS;
            let mut best_s = 0u32;
            for r in 0..MCU_MAX_REGS {
                if vreg_phys[r] == -1 && !skip_reg[r] && reg_score[r] > best_s {
                    best_s = reg_score[r];
                    best_r = r;
                }
            }
            if best_r == MCU_MAX_REGS {
                break;
            }
            vreg_phys[best_r] = phys as i8;
            phys_taken[phys as usize] = true;
            if phys == 8 || phys == 9 || (18..=27).contains(&phys) {
                saved_regs[n_saved] = phys;
                n_saved += 1;
            }
        }

        let mut n_spills_tracked = 0i32;
        for r in 0..MCU_MAX_REGS {
            if vreg_phys[r] == -1 && reg_uses[r] > 0 && !skip_reg[r] {
                vreg_spill[r] = n_spills_tracked as i16;
                n_spills_tracked += 1;
            }
        }
        let extra_spills = if (func.reg_count as usize) > MCU_MAX_REGS {
            func.reg_count as i32 - MCU_MAX_REGS as i32
        } else {
            0
        };
        let n_spills = n_spills_tracked + extra_spills;
        let raw_bytes = (n_saved as i32 + n_spills) * 4;
        // 16-byte stack alignment per RISC-V ILP32 psABI (0 bytes for pure leaf!)
        let frame_size = if raw_bytes == 0 {
            0
        } else {
            (raw_bytes + 15) & !15
        };

        Self {
            reg_uses,
            vreg_phys,
            vreg_spill,
            saved_regs,
            n_saved,
            has_call,
            n_spills_tracked,
            frame_size,
        }
    }

    #[inline]
    fn phys(&self, reg: u16) -> i8 {
        if (reg as usize) < MCU_MAX_REGS {
            self.vreg_phys[reg as usize]
        } else {
            -1
        }
    }

    #[inline]
    fn spill_disp(&self, reg: u16) -> i32 {
        let slot = if (reg as usize) < MCU_MAX_REGS {
            self.vreg_spill[reg as usize] as i32
        } else {
            self.n_spills_tracked + (reg as i32 - MCU_MAX_REGS as i32)
        };
        slot * 4
    }

    #[inline]
    fn load_into(&self, buf: &mut Vec<u8>, dst: u8, vreg: u16) {
        let p = self.phys(vreg);
        if p >= 0 {
            emit_mv(buf, dst, p as u8);
        } else {
            emit_lw_sp(buf, dst, self.spill_disp(vreg));
        }
    }

    #[inline]
    fn resolve_read(&self, buf: &mut Vec<u8>, scratch: u8, vreg: u16) -> u8 {
        let p = self.phys(vreg);
        if p >= 0 {
            p as u8
        } else {
            emit_lw_sp(buf, scratch, self.spill_disp(vreg));
            scratch
        }
    }

    #[inline]
    fn store_from(&self, buf: &mut Vec<u8>, vreg: u16, src: u8) {
        let p = self.phys(vreg);
        if p >= 0 {
            emit_mv(buf, p as u8, src);
        } else {
            emit_sw_sp(buf, src, self.spill_disp(vreg));
        }
    }

    #[inline]
    fn dst_reg(&self, vreg: u16) -> u8 {
        let p = self.phys(vreg);
        if p >= 0 { p as u8 } else { X_T0 }
    }
}

/// Emit RV32IMAC machine code for a single MIR function.
/// Returns `Err((status, msg))` where `status == CODEGEN_STATUS_UNSUPPORTED_64BIT_ON_MCU`
/// if any instruction requires native 64-bit integer or `f64` hardware support.
pub fn emit_function_riscv32_with_relocs(
    func: &MirFuncHeader,
    insts: &[MirInst],
) -> Result<(Vec<u8>, Vec<CallReloc>), (u32, String)> {
    if has_unsupported_64bit_on_mcu(insts)
        || insts
            .iter()
            .any(|i| i.op >= MirOp::FAdd32 as u16 && i.op <= MirOp::FRet32 as u16)
    {
        return Err((
            CODEGEN_STATUS_UNSUPPORTED_64BIT_ON_MCU,
            "function requires 64-bit integer/float, VFP f32, or shift >= 32 on RV32IMAC".into(),
        ));
    }

    let ra = RvRegAlloc::build(func, insts);
    let mut out = Vec::with_capacity(insts.len() * 4 + 16);

    // Prologue
    if ra.frame_size > 0 {
        emit_addi(&mut out, X_SP, X_SP, -ra.frame_size);
        for i in 0..ra.n_saved {
            let off = ra.frame_size - ((i as i32 + 1) * 4);
            emit_sw_sp(&mut out, ra.saved_regs[i], off);
        }
    }

    let mut label_inst = [u32::MAX; MAX_LABELS];
    for (idx, ii) in insts.iter().enumerate() {
        if ii.op == MirOp::Label as u16 && (0..MAX_LABELS as i64).contains(&ii.imm) {
            label_inst[ii.imm as usize] = idx as u32;
        }
    }

    let mut label_pos = [0usize; MAX_LABELS];
    let mut label_seen = [false; MAX_LABELS];
    let mut b_fixups: Vec<(usize, usize, u32, u8, u8)> = Vec::new();
    let mut j_fixups: Vec<(usize, usize)> = Vec::new();
    let mut cj_fixups: Vec<(usize, usize)> = Vec::new();
    let mut cb_fixups: Vec<(usize, usize, bool, u8)> = Vec::new();
    let mut call_relocs: Vec<CallReloc> = Vec::new();
    let mut has_folded_imm = false;
    let mut folded_imm = 0i64;
    let _ = ra.has_call;

    let mut k = 0usize;
    while k < insts.len() {
        let inst = insts[k];
        if !has_folded_imm && is_foldable_const_rv(insts, k, &ra.reg_uses) {
            has_folded_imm = true;
            folded_imm = inst.imm;
            k += 1;
            continue;
        }
        let use_imm = has_folded_imm;
        let imm_val = folded_imm;
        has_folded_imm = false;

        match inst.op {
            x if x == MirOp::Nop as u16 => {}
            x if x == MirOp::Fence as u16 => {
                // fence rw, rw
                emit_u32(&mut out, 0x0330_000F);
            }
            x if x == MirOp::Param as u16 => {
                if !(0..=7).contains(&inst.imm) {
                    return Err((3, format!("param index {} exceeds 8 register args", inst.imm)));
                }
                let src_reg = 10u8 + inst.imm as u8; // a0..a7
                ra.store_from(&mut out, inst.dst, src_reg);
            }
            x if x == MirOp::Arg as u16 => {
                if !(0..=7).contains(&inst.imm) {
                    return Err((3, format!("arg index {} exceeds 8 register args", inst.imm)));
                }
                let dst_reg = 10u8 + inst.imm as u8; // a0..a7
                ra.load_into(&mut out, dst_reg, inst.lhs);
            }
            x if x == MirOp::Call as u16 => {
                let patch_pos = out.len() as u32;
                emit_u32(&mut out, encode_j(X_RA, 0));
                call_relocs.push(CallReloc {
                    patch_offset: patch_pos,
                    target_func: inst.imm as u32,
                });
                ra.store_from(&mut out, inst.dst, 10); // a0
            }
            x if x == MirOp::ConstI64 as u16 => {
                if ra.frame_size == 0
                    && k + 1 < insts.len()
                    && insts[k + 1].op == MirOp::Ret as u16
                    && insts[k + 1].lhs == inst.dst
                {
                    emit_li32(&mut out, 10, inst.imm as u32);
                    emit_u16(&mut out, 0x8082);
                    k += 2;
                    continue;
                }
                let d = ra.dst_reg(inst.dst);
                emit_li32(&mut out, d, inst.imm as u32);
                if ra.phys(inst.dst) < 0 {
                    emit_sw_sp(&mut out, d, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::Copy as u16 => {
                if ra.frame_size == 0
                    && k + 1 < insts.len()
                    && insts[k + 1].op == MirOp::Ret as u16
                    && insts[k + 1].lhs == inst.dst
                {
                    ra.load_into(&mut out, 10, inst.lhs);
                    emit_u16(&mut out, 0x8082);
                    k += 2;
                    continue;
                }
                if inst.dst != inst.lhs {
                    let pd = ra.phys(inst.dst);
                    if pd >= 0 {
                        ra.load_into(&mut out, pd as u8, inst.lhs);
                    } else {
                        let s = ra.resolve_read(&mut out, X_T0, inst.lhs);
                        emit_sw_sp(&mut out, s, ra.spill_disp(inst.dst));
                    }
                }
            }
            x if x == MirOp::Add as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, X_T0, inst.lhs);
                if use_imm {
                    emit_addi(&mut out, d, l, imm_val as i32);
                } else {
                    let r = ra.resolve_read(&mut out, X_T1, inst.rhs);
                    emit_add_rr(&mut out, d, l, r);
                }
                if ra.phys(inst.dst) < 0 {
                    emit_sw_sp(&mut out, d, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::Sub as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, X_T0, inst.lhs);
                if use_imm {
                    emit_addi(&mut out, d, l, -(imm_val as i32));
                } else {
                    let r = ra.resolve_read(&mut out, X_T1, inst.rhs);
                    emit_rvc_alu_or_r(&mut out, 0x20, 0, 0, false, d, l, r);
                }
                if ra.phys(inst.dst) < 0 {
                    emit_sw_sp(&mut out, d, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::Mul as u16
                || x == MirOp::Div as u16
                || x == MirOp::Rem as u16
                || x == MirOp::DivU as u16
                || x == MirOp::RemU as u16 =>
            {
                let f3 = if x == MirOp::Mul as u16 {
                    0
                } else if x == MirOp::Div as u16 {
                    4
                } else if x == MirOp::DivU as u16 {
                    5
                } else if x == MirOp::Rem as u16 {
                    6
                } else {
                    7
                };
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, X_T0, inst.lhs);
                let r = ra.resolve_read(&mut out, X_T1, inst.rhs);
                emit_r(&mut out, 1, r, l, f3, d);
                if ra.phys(inst.dst) < 0 {
                    emit_sw_sp(&mut out, d, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::BitAnd as u16
                || x == MirOp::BitOr as u16
                || x == MirOp::BitXor as u16 =>
            {
                let (f3, subop) = if x == MirOp::BitAnd as u16 {
                    (7u32, 3u16)
                } else if x == MirOp::BitOr as u16 {
                    (6u32, 2u16)
                } else {
                    (4u32, 1u16)
                };
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, X_T0, inst.lhs);
                if use_imm {
                    let iv = imm_val as i32;
                    if x == MirOp::BitAnd as u16 && imm_val == 0xFFFF {
                        if d == l && d != 0 {
                            emit_u16(&mut out, 0x0002 | ((d as u16) << 7) | (16u16 << 2));
                        } else {
                            emit_u32(
                                &mut out,
                                (16u32 << 20)
                                    | ((l as u32 & 31) << 15)
                                    | (1u32 << 12)
                                    | ((d as u32 & 31) << 7)
                                    | 0x13,
                            );
                        }
                        if is_rvc_reg(d) {
                            emit_u16(&mut out, 0x8001 | (((d - 8) as u16) << 7) | (16u16 << 2));
                        } else {
                            emit_u32(
                                &mut out,
                                (16u32 << 20)
                                    | ((d as u32 & 31) << 15)
                                    | (5u32 << 12)
                                    | ((d as u32 & 31) << 7)
                                    | 0x13,
                            );
                        }
                    } else if x == MirOp::BitAnd as u16 && is_rvc_reg(d) && d == l && (-32..=31).contains(&iv) {
                        let u = (iv as i8) as u8;
                        emit_u16(
                            &mut out,
                            0x8801
                                | ((((u >> 5) & 1) as u16) << 12)
                                | (((d - 8) as u16) << 7)
                                | (((u & 0x1F) as u16) << 2),
                        );
                    } else {
                        emit_i(&mut out, 0x13, f3, d, l, iv);
                    }
                } else {
                    let r = ra.resolve_read(&mut out, X_T1, inst.rhs);
                    emit_rvc_alu_or_r(&mut out, 0, f3, subop, true, d, l, r);
                }
                if ra.phys(inst.dst) < 0 {
                    emit_sw_sp(&mut out, d, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::Shl as u16
                || x == MirOp::Shr as u16
                || x == MirOp::ShrU as u16 =>
            {
                let (f7, f3) = if x == MirOp::Shl as u16 {
                    (0u32, 1u32)
                } else if x == MirOp::ShrU as u16 {
                    (0u32, 5u32)
                } else {
                    (0x20u32, 5u32)
                };
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, X_T0, inst.lhs);
                if use_imm {
                    let sh = (imm_val as u32) & 31;
                    if sh == 0 {
                        emit_mv(&mut out, d, l);
                    } else if x == MirOp::Shl as u16 && d == l && d != 0 {
                        // c.slli rd, sh
                        emit_u16(&mut out, 0x0002 | ((d as u16) << 7) | ((sh as u16) << 2));
                    } else if x == MirOp::ShrU as u16 && d == l && is_rvc_reg(d) {
                        // c.srli rd', sh
                        emit_u16(&mut out, 0x8001 | (((d - 8) as u16) << 7) | ((sh as u16) << 2));
                    } else if x == MirOp::Shr as u16 && d == l && is_rvc_reg(d) {
                        // c.srai rd', sh
                        emit_u16(&mut out, 0x8401 | (((d - 8) as u16) << 7) | ((sh as u16) << 2));
                    } else {
                        emit_u32(
                            &mut out,
                            (f7 << 25)
                                | (sh << 20)
                                | ((l as u32 & 31) << 15)
                                | (f3 << 12)
                                | ((d as u32 & 31) << 7)
                                | 0x13,
                        );
                    }
                } else {
                    let r = ra.resolve_read(&mut out, X_T1, inst.rhs);
                    emit_r(&mut out, f7, r, l, f3, d);
                }
                if ra.phys(inst.dst) < 0 {
                    emit_sw_sp(&mut out, d, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::Rotr32 as u16 => {
                let sh = (inst.imm as u32) & 31;
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, X_T0, inst.lhs);
                if sh == 0 {
                    emit_mv(&mut out, d, l);
                } else if d == l && is_rvc_reg(d) {
                    // srli t1, d, sh (4B) + c.slli d, 32-sh (2B) + or d, d, t1 (4B) = 10B
                    emit_u32(
                        &mut out,
                        (sh << 20) | ((d as u32) << 15) | (5 << 12) | ((X_T1 as u32) << 7) | 0x13,
                    );
                    emit_u16(&mut out, 0x0002 | ((d as u16) << 7) | (((32 - sh) as u16) << 2));
                    emit_r(&mut out, 0, X_T1, d, 6, d);
                } else {
                    // t1 = l >>u sh; t2 = l << (32 - sh); d = t1 | t2
                    emit_u32(
                        &mut out,
                        (sh << 20) | ((l as u32) << 15) | (5 << 12) | ((X_T1 as u32) << 7) | 0x13,
                    );
                    emit_u32(
                        &mut out,
                        ((32 - sh) << 20)
                            | ((l as u32) << 15)
                            | (1 << 12)
                            | ((X_T2 as u32) << 7)
                            | 0x13,
                    );
                    emit_r(&mut out, 0, X_T2, X_T1, 6, d);
                }
                if ra.phys(inst.dst) < 0 {
                    emit_sw_sp(&mut out, d, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::Neg as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, X_T0, inst.lhs);
                emit_r(&mut out, 0x20, l, X_ZERO, 0, d);
                if ra.phys(inst.dst) < 0 {
                    emit_sw_sp(&mut out, d, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::Load8 as u16
                || x == MirOp::Load16 as u16
                || x == MirOp::Load32 as u16 =>
            {
                let d = ra.dst_reg(inst.dst);
                let p = ra.resolve_read(&mut out, X_T0, inst.lhs);
                if x == MirOp::Load32 as u16 && is_rvc_reg(d) && is_rvc_reg(p) {
                    // c.lw rd', 0(rs1')
                    emit_u16(&mut out, 0x4000 | (((p - 8) as u16) << 7) | (((d - 8) as u16) << 2));
                } else {
                    let f3 = if x == MirOp::Load8 as u16 {
                        4 // lbu
                    } else if x == MirOp::Load16 as u16 {
                        5 // lhu
                    } else {
                        2 // lw
                    };
                    emit_i(&mut out, 0x03, f3, d, p, 0);
                }
                if ra.phys(inst.dst) < 0 {
                    emit_sw_sp(&mut out, d, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::Store8 as u16
                || x == MirOp::Store16 as u16
                || x == MirOp::Store32 as u16 =>
            {
                let p = ra.resolve_read(&mut out, X_T0, inst.lhs);
                let v = ra.resolve_read(&mut out, X_T1, inst.rhs);
                if x == MirOp::Store32 as u16 && is_rvc_reg(p) && is_rvc_reg(v) {
                    // c.sw rs2', 0(rs1')
                    emit_u16(&mut out, 0xC000 | (((p - 8) as u16) << 7) | (((v - 8) as u16) << 2));
                } else {
                    let f3 = if x == MirOp::Store8 as u16 {
                        0 // sb
                    } else if x == MirOp::Store16 as u16 {
                        1 // sh
                    } else {
                        2 // sw
                    };
                    emit_s(&mut out, f3, p, v, 0);
                }
            }
            x if (x >= MirOp::CmpEq as u16 && x <= MirOp::CmpGe as u16)
                || (x >= MirOp::CmpLtU as u16 && x <= MirOp::CmpGeU as u16) =>
            {
                let l = ra.resolve_read(&mut out, X_T0, inst.lhs);
                let r = if use_imm {
                    X_ZERO
                } else {
                    ra.resolve_read(&mut out, X_T1, inst.rhs)
                };
                // Fuse Cmp* + BrIfZero -> single inverted RV32 branch (or short c.beqz/c.bnez)!
                if k + 1 < insts.len()
                    && insts[k + 1].op == MirOp::BrIfZero as u16
                    && insts[k + 1].lhs == inst.dst
                    && (inst.dst as usize) < MCU_MAX_REGS
                    && ra.reg_uses[inst.dst as usize] == 2
                {
                    let lbl = insts[k + 1].imm as usize;
                    let (f3, rs1, rs2) = match x {
                        o if o == MirOp::CmpEq as u16 => (1u32, l, r), // bne
                        o if o == MirOp::CmpNe as u16 => (0u32, l, r), // beq
                        o if o == MirOp::CmpLt as u16 => (5u32, l, r), // bge
                        o if o == MirOp::CmpLe as u16 => (4u32, r, l), // blt r, l
                        o if o == MirOp::CmpGt as u16 => (5u32, r, l), // bge r, l
                        o if o == MirOp::CmpGe as u16 => (4u32, l, r), // blt
                        o if o == MirOp::CmpLtU as u16 => (7u32, l, r), // bgeu
                        o if o == MirOp::CmpLeU as u16 => (6u32, r, l), // bltu r, l
                        o if o == MirOp::CmpGtU as u16 => (7u32, r, l), // bgeu r, l
                        _ => (6u32, l, r),                              // bltu (CmpGeU)
                    };
                    if (f3 == 0 || f3 == 1) && rs2 == X_ZERO && is_rvc_reg(rs1) && lbl < MAX_LABELS {
                        if label_seen[lbl] {
                            let rel = (label_pos[lbl] as i64) - (out.len() as i64);
                            if (-256..=254).contains(&rel) && (rel & 1) == 0 {
                                emit_u16(&mut out, encode_c_b(f3 == 1, rs1, rel as i32));
                                k += 2;
                                continue;
                            }
                        } else if label_inst[lbl] != u32::MAX
                            && ra.frame_size <= 252
                            && (label_inst[lbl] as usize) > k
                            && (label_inst[lbl] as usize) - k <= 18
                        {
                            cb_fixups.push((out.len(), lbl, f3 == 1, rs1));
                            emit_u16(&mut out, encode_c_b(f3 == 1, rs1, 0));
                            k += 2;
                            continue;
                        }
                    }
                    let patch = out.len();
                    emit_u32(&mut out, encode_b(f3, rs1, rs2, 0));
                    b_fixups.push((patch, lbl, f3, rs1, rs2));
                    k += 2;
                    continue;
                }
                let d = ra.dst_reg(inst.dst);
                match x {
                    o if o == MirOp::CmpEq as u16 => {
                        if r == X_ZERO {
                            emit_i(&mut out, 0x13, 3, d, l, 1); // sltiu d, l, 1
                        } else {
                            emit_r(&mut out, 0, r, l, 4, d);
                            emit_i(&mut out, 0x13, 3, d, d, 1);
                        }
                    }
                    o if o == MirOp::CmpNe as u16 => {
                        if r == X_ZERO {
                            emit_r(&mut out, 0, l, X_ZERO, 3, d); // sltu d, x0, l
                        } else {
                            emit_r(&mut out, 0, r, l, 4, d);
                            emit_r(&mut out, 0, d, X_ZERO, 3, d);
                        }
                    }
                    o if o == MirOp::CmpLt as u16 => emit_r(&mut out, 0, r, l, 2, d),
                    o if o == MirOp::CmpLe as u16 => {
                        emit_r(&mut out, 0, l, r, 2, d);
                        emit_i(&mut out, 0x13, 4, d, d, 1);
                    }
                    o if o == MirOp::CmpGt as u16 => emit_r(&mut out, 0, l, r, 2, d),
                    o if o == MirOp::CmpGe as u16 => {
                        emit_r(&mut out, 0, r, l, 2, d);
                        emit_i(&mut out, 0x13, 4, d, d, 1);
                    }
                    o if o == MirOp::CmpLtU as u16 => emit_r(&mut out, 0, r, l, 3, d), // sltu
                    o if o == MirOp::CmpLeU as u16 => {
                        emit_r(&mut out, 0, l, r, 3, d);
                        emit_i(&mut out, 0x13, 4, d, d, 1);
                    }
                    o if o == MirOp::CmpGtU as u16 => emit_r(&mut out, 0, l, r, 3, d),
                    _ => {
                        // CmpGeU
                        emit_r(&mut out, 0, r, l, 3, d);
                        emit_i(&mut out, 0x13, 4, d, d, 1);
                    }
                }
                if ra.phys(inst.dst) < 0 {
                    emit_sw_sp(&mut out, d, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::Label as u16 => {
                let id = inst.imm as usize;
                if id >= MAX_LABELS {
                    return Err((4, "too many labels".into()));
                }
                label_pos[id] = out.len();
                label_seen[id] = true;
            }
            x if x == MirOp::Jmp as u16 => {
                let lbl = inst.imm as usize;
                // Leaf early c.ret when jumping to a label immediately followed by Ret.
                if ra.frame_size == 0 && lbl < MAX_LABELS && label_inst[lbl] != u32::MAX {
                    let nk = label_inst[lbl] as usize + 1;
                    if nk < insts.len() && insts[nk].op == MirOp::Ret as u16 {
                        ra.load_into(&mut out, 10, insts[nk].lhs);
                        emit_u16(&mut out, 0x8082);
                        k += 1;
                        continue;
                    }
                }
                if lbl < MAX_LABELS {
                    if label_seen[lbl] {
                        let rel = (label_pos[lbl] as i64) - (out.len() as i64);
                        if (-2048..=2046).contains(&rel) && (rel & 1) == 0 {
                            emit_u16(&mut out, encode_c_j(rel as i32));
                            k += 1;
                            continue;
                        }
                    } else if label_inst[lbl] != u32::MAX
                        && ra.frame_size <= 252
                        && (label_inst[lbl] as usize) > k
                        && (label_inst[lbl] as usize) - k <= 100
                    {
                        cj_fixups.push((out.len(), lbl));
                        emit_u16(&mut out, 0xA001);
                        k += 1;
                        continue;
                    }
                }
                let patch = out.len();
                emit_u32(&mut out, encode_j(X_ZERO, 0));
                j_fixups.push((patch, lbl));
            }
            x if x == MirOp::BrIfZero as u16 => {
                let lbl = inst.imm as usize;
                let l = ra.resolve_read(&mut out, X_T0, inst.lhs);
                if is_rvc_reg(l) && lbl < MAX_LABELS {
                    if label_seen[lbl] {
                        let rel = (label_pos[lbl] as i64) - (out.len() as i64);
                        if (-256..=254).contains(&rel) && (rel & 1) == 0 {
                            emit_u16(&mut out, encode_c_b(false, l, rel as i32));
                            k += 1;
                            continue;
                        }
                    } else if label_inst[lbl] != u32::MAX
                        && ra.frame_size <= 252
                        && (label_inst[lbl] as usize) > k
                        && (label_inst[lbl] as usize) - k <= 18
                    {
                        cb_fixups.push((out.len(), lbl, false, l));
                        emit_u16(&mut out, encode_c_b(false, l, 0));
                        k += 1;
                        continue;
                    }
                }
                let patch = out.len();
                emit_u32(&mut out, encode_b(0, l, X_ZERO, 0));
                b_fixups.push((patch, lbl, 0, l, X_ZERO));
            }
            x if x == MirOp::MulHiU as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, X_T0, inst.lhs);
                let r = ra.resolve_read(&mut out, X_T1, inst.rhs);
                emit_r(&mut out, 0x01, r, l, 3, d); // mulhu rd, rl, rr
                if ra.phys(inst.dst) < 0 {
                    emit_sw_sp(&mut out, d, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::Ret as u16 => {
                ra.load_into(&mut out, 10, inst.lhs); // a0
                if ra.frame_size > 0 {
                    for i in 0..ra.n_saved {
                        let off = ra.frame_size - ((i as i32 + 1) * 4);
                        emit_lw_sp(&mut out, ra.saved_regs[i], off);
                    }
                    emit_addi(&mut out, X_SP, X_SP, ra.frame_size);
                }
                // c.ret (c.jr ra)
                emit_u16(&mut out, 0x8082);
            }
            x if x == MirOp::Ret2 as u16 => {
                let pl = ra.phys(inst.lhs);
                let pr = ra.phys(inst.rhs);
                if pr == 10 && pl == 11 {
                    emit_mv(&mut out, X_T0, 10);
                    emit_mv(&mut out, 10, 11);
                    emit_mv(&mut out, 11, X_T0);
                } else if pr == 10 {
                    ra.load_into(&mut out, 11, inst.rhs);
                    ra.load_into(&mut out, 10, inst.lhs);
                } else {
                    ra.load_into(&mut out, 10, inst.lhs);
                    ra.load_into(&mut out, 11, inst.rhs);
                }
                if ra.frame_size > 0 {
                    for i in 0..ra.n_saved {
                        let off = ra.frame_size - ((i as i32 + 1) * 4);
                        emit_lw_sp(&mut out, ra.saved_regs[i], off);
                    }
                    emit_addi(&mut out, X_SP, X_SP, ra.frame_size);
                }
                emit_u16(&mut out, 0x8082);
            }
            other => return Err((6, format!("unsupported MirOp {other} on RV32IMAC"))),
        }
        k += 1;
    }

    for (patch, lbl) in cj_fixups {
        let rel = (label_pos[lbl] as i64) - (patch as i64);
        if !(-2048..=2046).contains(&rel) || (rel & 1) != 0 {
            return Err((5, format!("RV32 c.j offset out of range: {rel}")));
        }
        let insn = encode_c_j(rel as i32);
        out[patch..patch + 2].copy_from_slice(&insn.to_le_bytes());
    }
    for (patch, lbl, is_bnez, rs1) in cb_fixups {
        let rel = (label_pos[lbl] as i64) - (patch as i64);
        if !(-256..=254).contains(&rel) || (rel & 1) != 0 {
            return Err((5, format!("RV32 c.b offset out of range: {rel}")));
        }
        let insn = encode_c_b(is_bnez, rs1, rel as i32);
        out[patch..patch + 2].copy_from_slice(&insn.to_le_bytes());
    }
    for (patch, lbl, f3, rs1, rs2) in b_fixups {
        let rel = (label_pos[lbl] as i64) - (patch as i64);
        if !(-4096..=4094).contains(&rel) || (rel & 1) != 0 {
            return Err((5, format!("RV32 branch offset out of range: {rel}")));
        }
        let insn = encode_b(f3, rs1, rs2, rel as i32);
        out[patch..patch + 4].copy_from_slice(&insn.to_le_bytes());
    }
    for (patch, lbl) in j_fixups {
        let rel = (label_pos[lbl] as i64) - (patch as i64);
        if !(-1_048_576..=1_048_574).contains(&rel) || (rel & 1) != 0 {
            return Err((5, format!("RV32 jump offset out of range: {rel}")));
        }
        let insn = encode_j(X_ZERO, rel as i32);
        out[patch..patch + 4].copy_from_slice(&insn.to_le_bytes());
    }

    Ok((out, call_relocs))
}
