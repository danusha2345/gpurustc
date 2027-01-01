//! ARM Cortex-M `Thumb-2` (`thumbv7m` / `thumbv7em`) machine-code emitter
//! (AAPCS32 calling convention) with compact 16-bit Thumb-1 encodings, zero-spill
//! low-register (`r0..r7`) leaf allocation (keeping `a0..a3` in place for 0-byte
//! prologue/epilogue!), immediate folding, backward short `b.n`/`b<cc>.n`,
//! unsigned `udiv`/condition codes, and `dmb sy`.
//! Byte-for-byte matched by `k_mir_to_thumbv7m` in `cuda/gpurustc_kernels.cu`.

use gpurustc_ir::{
    CODEGEN_STATUS_UNSUPPORTED_64BIT_ON_MCU, CallReloc, MirFuncHeader, MirInst, MirOp,
};

use crate::riscv32::{has_unsupported_64bit_on_mcu, is_unsupported_64bit_on_mcu};
use crate::MAX_LABELS;

// Matches the 64-vreg tracking tables in `k_mir_to_thumbv7m` (`cuda/gpurustc_kernels.cu`).
const MCU_MAX_REGS: usize = 64;

// Scratch registers (used cleanly in non-leaf mode; leaf_low_mode only uses R12!)
const R0: u8 = 0;
const R1: u8 = 1;
const R12: u8 = 12;
const SP: u8 = 13;
const LR: u8 = 14;

// ARM condition codes
const CC_EQ: u8 = 0x0;
const CC_NE: u8 = 0x1;
const CC_HS: u8 = 0x2; // unsigned >= (CS)
const CC_LO: u8 = 0x3; // unsigned <  (CC)
const CC_HI: u8 = 0x8; // unsigned >
const CC_LS: u8 = 0x9; // unsigned <=
const CC_GE: u8 = 0xA;
const CC_LT: u8 = 0xB;
const CC_GT: u8 = 0xC;
const CC_LE: u8 = 0xD;

#[inline]
fn can_short_fwd_thumb_bcn(
    insts: &[MirInst],
    k: usize,
    target_k: usize,
    spill_bytes: i32,
    is_v6m: bool,
) -> bool {
    if target_k <= k || target_k - k > 32 || spill_bytes > 508 {
        return false;
    }
    let mut est: u32 = 0;
    for ii in &insts[(k + 1)..target_k] {
        est += match ii.op {
            x if x == MirOp::Nop as u16
                || x == MirOp::Label as u16
                || x == MirOp::Param as u16
                || x == MirOp::FParam32 as u16 =>
            {
                0
            }
            x if x == MirOp::ConstI64 as u16 => {
                if (0..=255).contains(&ii.imm) {
                    if spill_bytes == 0 { 4 } else { 8 }
                } else if is_v6m {
                    16
                } else {
                    10
                }
            }
            x if x == MirOp::MulHiU as u16 => {
                if is_v6m { 64 } else { 10 }
            }
            x if x == MirOp::Call as u16
                || x == MirOp::Div as u16
                || x == MirOp::Rem as u16
                || x == MirOp::DivU as u16
                || x == MirOp::RemU as u16 =>
            {
                32
            }
            x if x == MirOp::Jmp as u16 || x == MirOp::BrIfZero as u16 => 8,
            _ => {
                if spill_bytes == 0 { 8 } else { 14 }
            }
        };
        if est > 240 {
            return false;
        }
    }
    est <= 240
}

#[inline]
fn emit_u16(buf: &mut Vec<u8>, hw: u16) {
    buf.extend_from_slice(&hw.to_le_bytes());
}

#[inline]
fn emit_t32(buf: &mut Vec<u8>, hw1: u16, hw2: u16) {
    emit_u16(buf, hw1);
    emit_u16(buf, hw2);
}

#[inline]
fn emit_mov_rr(buf: &mut Vec<u8>, rd: u8, rm: u8) {
    if rd == rm {
        return;
    }
    emit_u16(
        buf,
        0x4600 | (((rd as u16 >> 3) & 1) << 7) | ((rm as u16) << 3) | (rd as u16 & 7),
    );
}

#[inline]
fn emit_movw(buf: &mut Vec<u8>, rd: u8, imm16: u16) {
    let i = ((imm16 >> 11) & 1) as u16;
    let imm4 = ((imm16 >> 12) & 0xF) as u16;
    let imm3 = ((imm16 >> 8) & 7) as u16;
    let imm8 = (imm16 & 0xFF) as u16;
    emit_t32(
        buf,
        0xF240 | (i << 10) | imm4,
        (imm3 << 12) | ((rd as u16) << 8) | imm8,
    );
}

#[inline]
fn emit_movt(buf: &mut Vec<u8>, rd: u8, imm16: u16) {
    let i = ((imm16 >> 11) & 1) as u16;
    let imm4 = ((imm16 >> 12) & 0xF) as u16;
    let imm3 = ((imm16 >> 8) & 7) as u16;
    let imm8 = (imm16 & 0xFF) as u16;
    emit_t32(
        buf,
        0xF2C0 | (i << 10) | imm4,
        (imm3 << 12) | ((rd as u16) << 8) | imm8,
    );
}

#[inline]
fn emit_li32_v6m(
    buf: &mut Vec<u8>,
    rd: u8,
    val: u32,
    lit_vals: &mut Vec<u32>,
    lit_fixups: &mut Vec<(usize, usize, u8)>,
    allow_lit_pool: bool,
) {
    if val <= 255 {
        emit_u16(buf, 0x2000 | ((rd as u16) << 8) | (val as u16));
        return;
    }
    let neg = val.wrapping_neg();
    if neg <= 255 {
        emit_u16(buf, 0x2000 | ((rd as u16) << 8) | (neg as u16));
        emit_u16(buf, 0x4240 | ((rd as u16) << 3) | (rd as u16));
        return;
    }
    let inv = !val;
    if inv <= 255 {
        emit_u16(buf, 0x2000 | ((rd as u16) << 8) | (inv as u16));
        emit_u16(buf, 0x43C0 | ((rd as u16) << 3) | (rd as u16)); // mvns rd, rd
        return;
    }
    let tz = val.trailing_zeros();
    if tz > 0 && tz < 32 && (val >> tz) <= 255 {
        emit_u16(buf, 0x2000 | ((rd as u16) << 8) | ((val >> tz) as u16));
        emit_u16(buf, ((tz as u16) << 6) | ((rd as u16) << 3) | (rd as u16));
        return;
    }
    if allow_lit_pool && lit_fixups.len() < 64 {
        let existing = lit_vals.iter().position(|&v| v == val);
        let idx_opt = if let Some(i) = existing {
            Some(i)
        } else if lit_vals.len() < 32 {
            let i = lit_vals.len();
            lit_vals.push(val);
            Some(i)
        } else {
            None
        };
        if let Some(lit_idx) = idx_opt {
            lit_fixups.push((buf.len(), lit_idx, rd));
            emit_u16(buf, 0x4800 | ((rd as u16) << 8)); // ldr rd, [pc, #imm8*4]
            return;
        }
    }
    let top: i32 = if (val >> 24) != 0 {
        3
    } else if (val >> 16) != 0 {
        2
    } else {
        1
    };
    let btop = ((val >> (top * 8)) & 0xFF) as u16;
    emit_u16(buf, 0x2000 | ((rd as u16) << 8) | btop);
    let mut b = top - 1;
    while b >= 0 {
        emit_u16(buf, 0x0200 | ((rd as u16) << 3) | (rd as u16)); // lsls rd, rd, #8
        let byte = ((val >> (b * 8)) & 0xFF) as u16;
        if byte != 0 {
            emit_u16(buf, 0x3000 | ((rd as u16) << 8) | byte); // adds rd, #byte
        }
        b -= 1;
    }
}

#[inline]
fn emit_li32(buf: &mut Vec<u8>, rd: u8, val: u32) {
    if val <= 255 && rd < 8 {
        // movs rd, #imm8 (16-bit)
        emit_u16(buf, 0x2000 | ((rd as u16) << 8) | (val as u16));
        return;
    }
    emit_movw(buf, rd, (val & 0xFFFF) as u16);
    let hi = (val >> 16) as u16;
    if hi != 0 {
        emit_movt(buf, rd, hi);
    }
}

#[inline]
fn emit_add_rr(buf: &mut Vec<u8>, rd: u8, rn: u8, rm: u8) {
    if rd == rn {
        // add rd, rm (16-bit T2, works on all regs, keeps flags)
        emit_u16(
            buf,
            0x4400 | (((rd as u16 >> 3) & 1) << 7) | ((rm as u16) << 3) | (rd as u16 & 7),
        );
    } else if rd == rm {
        // commutative
        emit_u16(
            buf,
            0x4400 | (((rd as u16 >> 3) & 1) << 7) | ((rn as u16) << 3) | (rd as u16 & 7),
        );
    } else if rd < 8 && rn < 8 && rm < 8 {
        // adds rd, rn, rm (16-bit T1)
        emit_u16(buf, 0x1800 | ((rm as u16) << 6) | ((rn as u16) << 3) | (rd as u16));
    } else {
        emit_t32(buf, 0xEB00 | rn as u16, ((rd as u16) << 8) | rm as u16);
    }
}

#[inline]
fn emit_sub_rr(buf: &mut Vec<u8>, rd: u8, rn: u8, rm: u8) {
    if rd < 8 && rn < 8 && rm < 8 {
        // subs rd, rn, rm (16-bit T1)
        emit_u16(buf, 0x1A00 | ((rm as u16) << 6) | ((rn as u16) << 3) | (rd as u16));
    } else {
        emit_t32(buf, 0xEBA0 | rn as u16, ((rd as u16) << 8) | rm as u16);
    }
}

#[inline]
fn emit_add_ri(buf: &mut Vec<u8>, rd: u8, rn: u8, imm: i32) {
    if imm == 0 {
        emit_mov_rr(buf, rd, rn);
        return;
    }
    if rd < 8 && rn < 8 {
        if rd == rn && (0..=255).contains(&imm) {
            emit_u16(buf, 0x3000 | ((rd as u16) << 8) | (imm as u16));
            return;
        }
        if rd == rn && (-255..=-1).contains(&imm) {
            emit_u16(buf, 0x3800 | ((rd as u16) << 8) | ((-imm) as u16));
            return;
        }
        if (1..=7).contains(&imm) {
            emit_u16(buf, 0x1C00 | ((imm as u16) << 6) | ((rn as u16) << 3) | (rd as u16));
            return;
        }
        if (-7..=-1).contains(&imm) {
            emit_u16(buf, 0x1E00 | (((-imm) as u16) << 6) | ((rn as u16) << 3) | (rd as u16));
            return;
        }
        if (0..=255).contains(&imm) {
            emit_mov_rr(buf, rd, rn);
            emit_u16(buf, 0x3000 | ((rd as u16) << 8) | (imm as u16));
            return;
        }
        if (-255..=-1).contains(&imm) {
            emit_mov_rr(buf, rd, rn);
            emit_u16(buf, 0x3800 | ((rd as u16) << 8) | ((-imm) as u16));
            return;
        }
    }
    emit_li32(buf, R12, imm as u32);
    emit_add_rr(buf, rd, rn, R12);
}

#[inline]
fn emit_comm_logic_t1(buf: &mut Vec<u8>, t1_op: u16, t2_hi: u16, rd: u8, rn: u8, rm: u8) {
    if rd < 8 && rn < 8 && rm < 8 {
        if rd == rn {
            emit_u16(buf, t1_op | ((rm as u16) << 3) | (rd as u16));
            return;
        }
        if rd == rm {
            emit_u16(buf, t1_op | ((rn as u16) << 3) | (rd as u16));
            return;
        }
        emit_mov_rr(buf, rd, rn);
        emit_u16(buf, t1_op | ((rm as u16) << 3) | (rd as u16));
        return;
    }
    emit_t32(buf, t2_hi | rn as u16, ((rd as u16) << 8) | rm as u16);
}

#[inline]
fn emit_mul_rr(buf: &mut Vec<u8>, rd: u8, rn: u8, rm: u8, is_v6m: bool) {
    if rd < 8 && rn < 8 && rm < 8 {
        if rd == rn {
            emit_u16(buf, 0x4340 | ((rm as u16) << 3) | (rd as u16));
            return;
        }
        if rd == rm {
            emit_u16(buf, 0x4340 | ((rn as u16) << 3) | (rd as u16));
            return;
        }
        if is_v6m {
            emit_mov_rr(buf, rd, rn);
            emit_u16(buf, 0x4340 | ((rm as u16) << 3) | (rd as u16));
            return;
        }
    }
    emit_t32(buf, 0xFB00 | rn as u16, 0xF000 | ((rd as u16) << 8) | rm as u16);
}

#[inline]
fn emit_sdiv(buf: &mut Vec<u8>, rd: u8, rn: u8, rm: u8) {
    emit_t32(buf, 0xFB90 | rn as u16, 0xF0F0 | ((rd as u16) << 8) | rm as u16);
}

#[inline]
fn emit_udiv(buf: &mut Vec<u8>, rd: u8, rn: u8, rm: u8) {
    emit_t32(buf, 0xFBB0 | rn as u16, 0xF0F0 | ((rd as u16) << 8) | rm as u16);
}

#[inline]
fn emit_mls(buf: &mut Vec<u8>, rd: u8, rn: u8, rm: u8, ra: u8) {
    emit_t32(
        buf,
        0xFB00 | rn as u16,
        ((ra as u16) << 12) | ((rd as u16) << 8) | 0x0010 | rm as u16,
    );
}

#[inline]
fn emit_shift_rr(buf: &mut Vec<u8>, t1_op: u16, op_hi: u16, rd: u8, rn: u8, rm: u8, is_v6m: bool) {
    if is_v6m {
        if rd == rn {
            emit_u16(buf, t1_op | ((rm as u16) << 3) | (rd as u16));
        } else if rd != rm {
            emit_mov_rr(buf, rd, rn);
            emit_u16(buf, t1_op | ((rm as u16) << 3) | (rd as u16));
        } else {
            // rd == rm && rd != rn: preserve rn in R12 while shifting in-place.
            emit_mov_rr(buf, R12, rn);
            emit_u16(buf, t1_op | ((rd as u16) << 3) | (rn as u16));
            emit_mov_rr(buf, rd, rn);
            emit_mov_rr(buf, rn, R12);
        }
        return;
    }
    // LSL: 0xFA00, LSR: 0xFA20, ASR: 0xFA40
    emit_t32(buf, op_hi | rn as u16, 0xF000 | ((rd as u16) << 8) | rm as u16);
}

#[inline]
fn emit_shift_imm(buf: &mut Vec<u8>, t1_op: u16, t2_op_hi: u16, rd: u8, rn: u8, imm5: u8) {
    let sh = imm5 & 31;
    if sh == 0 {
        emit_mov_rr(buf, rd, rn);
        return;
    }
    if rd < 8 && rn < 8 {
        // lsls/lsrs/asrs rd, rn, #imm5 (16-bit T1)
        emit_u16(buf, t1_op | ((sh as u16) << 6) | ((rn as u16) << 3) | (rd as u16));
    } else {
        emit_li32(buf, R12, sh as u32);
        emit_shift_rr(buf, 0, t2_op_hi, rd, rn, R12, false);
    }
}

#[inline]
fn emit_ror_imm(buf: &mut Vec<u8>, rd: u8, rm: u8, imm5: u8, is_v6m: bool, v6m_scratch: i8) {
    let sh = imm5 & 31;
    if sh == 0 {
        emit_mov_rr(buf, rd, rm);
        return;
    }
    if is_v6m {
        if v6m_scratch >= 0 && v6m_scratch as u8 != rd && v6m_scratch as u8 != rm {
            let sc = v6m_scratch as u8;
            if rd != rm {
                emit_mov_rr(buf, rd, rm);
            }
            emit_u16(buf, 0x2000 | ((sc as u16) << 8) | (sh as u16));
            emit_u16(buf, 0x41C0 | ((sc as u16) << 3) | (rd as u16)); // rors rd, sc
            return;
        }
        let tmp = if rd == 0 { 1u8 } else { 0u8 };
        if rd != rm {
            emit_mov_rr(buf, rd, rm);
        }
        emit_mov_rr(buf, R12, tmp);
        emit_u16(buf, 0x2000 | ((tmp as u16) << 8) | (sh as u16));
        emit_u16(buf, 0x41C0 | ((tmp as u16) << 3) | (rd as u16)); // rors rd, tmp
        emit_mov_rr(buf, tmp, R12);
        return;
    }
    let imm3 = ((sh >> 2) & 7) as u16;
    let imm2 = (sh & 3) as u16;
    emit_t32(
        buf,
        0xEA4F,
        (imm3 << 12) | ((rd as u16) << 8) | (imm2 << 6) | 0x0030 | rm as u16,
    );
}

#[inline]
fn emit_rsb_zero(buf: &mut Vec<u8>, rd: u8, rn: u8) {
    if rd < 8 && rn < 8 {
        // rsbs rd, rn, #0 (16-bit T1)
        emit_u16(buf, 0x4240 | ((rn as u16) << 3) | (rd as u16));
    } else {
        emit_t32(buf, 0xF1C0 | rn as u16, (rd as u16) << 8);
    }
}

#[inline]
fn emit_ldr_sp(buf: &mut Vec<u8>, rt: u8, off: i32, is_v6m: bool) {
    if is_v6m {
        debug_assert!(
            (0..=1020).contains(&off) && (off & 3) == 0,
            "Thumb-1 ldr [sp, #{off}] out of range 0..=1020"
        );
        emit_u16(buf, 0x9800 | ((rt as u16) << 8) | ((off >> 2) as u16 & 0xFF));
        return;
    }
    if (0..=4095).contains(&off) {
        emit_t32(buf, 0xF8D0 | SP as u16, ((rt as u16) << 12) | (off as u16));
    } else {
        emit_li32(buf, R12, off as u32);
        emit_add_rr(buf, R12, SP, R12);
        emit_t32(buf, 0xF8D0 | R12 as u16, (rt as u16) << 12);
    }
}

#[inline]
fn emit_str_sp(buf: &mut Vec<u8>, rt: u8, off: i32, is_v6m: bool) {
    if is_v6m {
        debug_assert!(
            (0..=1020).contains(&off) && (off & 3) == 0,
            "Thumb-1 str [sp, #{off}] out of range 0..=1020"
        );
        emit_u16(buf, 0x9000 | ((rt as u16) << 8) | ((off >> 2) as u16 & 0xFF));
        return;
    }
    if (0..=4095).contains(&off) {
        emit_t32(buf, 0xF8C0 | SP as u16, ((rt as u16) << 12) | (off as u16));
    } else {
        emit_li32(buf, R12, off as u32);
        emit_add_rr(buf, R12, SP, R12);
        emit_t32(buf, 0xF8C0 | R12 as u16, (rt as u16) << 12);
    }
}

#[inline]
fn emit_cmp_rr(buf: &mut Vec<u8>, rn: u8, rm: u8) {
    if rn < 8 && rm < 8 {
        // cmp rn, rm (16-bit T1)
        emit_u16(buf, 0x4280 | ((rm as u16) << 3) | (rn as u16));
    } else {
        emit_u16(
            buf,
            0x4500 | (((rn as u16 >> 3) & 1) << 7) | ((rm as u16) << 3) | (rn as u16 & 7),
        );
    }
}

#[inline]
fn emit_cmp_imm8(buf: &mut Vec<u8>, rn: u8, imm8: u8) {
    if rn < 8 {
        emit_u16(buf, 0x2800 | ((rn as u16) << 8) | imm8 as u16);
    } else {
        emit_t32(buf, 0xF1B0 | rn as u16, 0x0F00 | imm8 as u16);
    }
}

#[inline]
fn emit_sub_sp(buf: &mut Vec<u8>, bytes: i32, is_v6m: bool) {
    if bytes <= 0 {
        return;
    }
    if bytes <= 508 && (bytes & 3) == 0 {
        emit_u16(buf, 0xB080 | ((bytes >> 2) as u16));
    } else if is_v6m {
        let mut rem = bytes;
        while rem > 0 {
            let chunk = rem.min(508);
            emit_u16(buf, 0xB080 | ((chunk >> 2) as u16));
            rem -= chunk;
        }
    } else {
        emit_li32(buf, R12, bytes as u32);
        emit_sub_rr(buf, SP, SP, R12);
    }
}

#[inline]
fn emit_add_sp(buf: &mut Vec<u8>, bytes: i32, is_v6m: bool) {
    if bytes <= 0 {
        return;
    }
    if bytes <= 508 && (bytes & 3) == 0 {
        emit_u16(buf, 0xB000 | ((bytes >> 2) as u16));
    } else if is_v6m {
        let mut rem = bytes;
        while rem > 0 {
            let chunk = rem.min(508);
            emit_u16(buf, 0xB000 | ((chunk >> 2) as u16));
            rem -= chunk;
        }
    } else {
        emit_li32(buf, R12, bytes as u32);
        emit_add_rr(buf, SP, SP, R12);
    }
}

#[inline]
fn encode_b_cond_w(cond: u8, rel: i32) -> (u16, u16) {
    // ARMv7-M T3 B<c>.W: SignExtend(S:J2:J1:imm6:imm11:'0', 32) (NO XOR on J1/J2)
    let u = rel as u32;
    let s = ((u >> 20) & 1) as u16;
    let j2 = ((u >> 19) & 1) as u16;
    let j1 = ((u >> 18) & 1) as u16;
    let imm6 = ((u >> 12) & 0x3F) as u16;
    let imm11 = ((u >> 1) & 0x7FF) as u16;
    let hw1 = 0xF000 | (s << 10) | ((cond as u16) << 6) | imm6;
    let hw2 = 0x8000 | (j1 << 13) | (j2 << 11) | imm11;
    (hw1, hw2)
}

#[inline]
fn encode_b_w_or_bl(rel: i32, is_link: bool) -> (u16, u16) {
    // ARMv7-M T4 B.W / T1 BL: I1 = !(J1 ^ S), I2 = !(J2 ^ S)
    let u = rel as u32;
    let s = ((u >> 24) & 1) as u16;
    let i1 = ((u >> 23) & 1) as u16;
    let i2 = ((u >> 22) & 1) as u16;
    let j1 = (i1 ^ 1) ^ s;
    let j2 = (i2 ^ 1) ^ s;
    let imm10 = ((u >> 12) & 0x3FF) as u16;
    let imm11 = ((u >> 1) & 0x7FF) as u16;
    let hw1 = 0xF000 | (s << 10) | imm10;
    let base = if is_link { 0xD000 } else { 0x9000 };
    let hw2 = base | (j1 << 13) | (j2 << 11) | imm11;
    (hw1, hw2)
}

/// Patch a previously emitted Thumb-32 `BL rel25` instruction in-place.
pub fn patch_thumbv7m_bl(code: &mut [u8], patch_offset: usize, target_offset: usize) -> Result<(), String> {
    let pc = (patch_offset as i64) + 4;
    let rel = (target_offset as i64) - pc;
    if !(-16_777_216..=16_777_214).contains(&rel) || (rel & 1) != 0 {
        return Err(format!("Thumb-2 BL offset out of range: {rel}"));
    }
    let (hw1, hw2) = encode_b_w_or_bl(rel as i32, true);
    code[patch_offset..patch_offset + 2].copy_from_slice(&hw1.to_le_bytes());
    code[patch_offset + 2..patch_offset + 4].copy_from_slice(&hw2.to_le_bytes());
    Ok(())
}

#[inline]
fn is_foldable_const_thumb(
    insts: &[MirInst],
    k: usize,
    reg_uses: &[u16; MCU_MAX_REGS],
    is_v6m: bool,
) -> bool {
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
        3 | 4 => (-255..=255).contains(&cur.imm),
        8 => {
            if is_v6m {
                cur.imm == 0xFF || cur.imm == 0xFFFF
            } else {
                (0..=255).contains(&cur.imm) || cur.imm == 0xFFFF
            }
        }
        9 | 10 => !is_v6m && (0..=255).contains(&cur.imm),
        11 | 12 | 40 => (0..=31).contains(&cur.imm),
        14..=19 | 46..=49 => (0..=255).contains(&cur.imm),
        _ => false,
    }
}

#[inline]
fn is_fused_cmp_br_thumb(insts: &[MirInst], k: usize, reg_uses: &[u16; MCU_MAX_REGS]) -> bool {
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

struct ThumbRegAlloc {
    reg_uses: [u16; MCU_MAX_REGS],
    vreg_phys: [i8; MCU_MAX_REGS],
    vreg_spill: [i16; MCU_MAX_REGS],
    saved_mask: u16,
    n_saved: usize,
    has_call: bool,
    is_v6m: bool,
    v6m_rotr_scratch: i8,
    n_spills_tracked: i32,
    spill_bytes: i32,
}

impl ThumbRegAlloc {
    fn build(func: &MirFuncHeader, insts: &[MirInst], is_v6m: bool) -> Self {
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
                3..=12 | 14..=19 | 40 | 44..=49 | 51 | 53..=56 | 59 | 62 => {
                    bump(&mut reg_uses, &mut reg_score, inst.dst, w);
                    bump(&mut reg_uses, &mut reg_score, inst.lhs, w);
                    bump(&mut reg_uses, &mut reg_score, inst.rhs, w);
                }
                57 | 58 => {
                    bump(&mut reg_uses, &mut reg_score, inst.dst, w);
                    bump(&mut reg_uses, &mut reg_score, inst.lhs, w);
                }
                22 | 23 | 61 => bump(&mut reg_uses, &mut reg_score, inst.lhs, w),
                52 => {
                    bump(&mut reg_uses, &mut reg_score, inst.lhs, w);
                    bump(&mut reg_uses, &mut reg_score, inst.rhs, w);
                }
                24 | 60 => bump(&mut reg_uses, &mut reg_score, inst.dst, w),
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

        // Skip single-use foldable constants and fused Cmp*+BrIfZero temps so they don't trigger push/pop!
        let mut skip_reg = [false; MCU_MAX_REGS];
        let mut used_vregs = 0usize;
        for k in 0..insts.len() {
            if is_foldable_const_thumb(insts, k, &reg_uses, is_v6m)
                || is_fused_cmp_br_thumb(insts, k, &reg_uses)
            {
                skip_reg[insts[k].dst as usize] = true;
            }
        }
        for r in 0..MCU_MAX_REGS {
            if reg_uses[r] > 0 && !skip_reg[r] {
                used_vregs += 1;
            }
        }

        let leaf_low_mode = !has_call && used_vregs <= 8 && (func.reg_count as usize) <= MCU_MAX_REGS;
        let mut vreg_phys = [-1i8; MCU_MAX_REGS];
        let mut vreg_spill = [-1i16; MCU_MAX_REGS];
        let mut phys_taken = [false; 16];
        let mut saved_mask = if has_call { 1u16 << LR } else { 0u16 };
        let mut n_saved = if has_call { 1usize } else { 0usize };

        if leaf_low_mode {
            // Keep entry-block Params in r0..r3 in-place (zero moves, zero push/pop for <= 4 vregs!)
            for inst in insts {
                if inst.op == MirOp::Label as u16
                    || inst.op == MirOp::Jmp as u16
                    || inst.op == MirOp::BrIfZero as u16
                    || inst.op == MirOp::Call as u16
                {
                    break;
                }
                if inst.op == MirOp::Param as u16 && (0..=3).contains(&inst.imm) {
                    let d = inst.dst as usize;
                    let p = inst.imm as usize;
                    if d < MCU_MAX_REGS && vreg_phys[d] == -1 && !phys_taken[p] {
                        vreg_phys[d] = p as i8;
                        phys_taken[p] = true;
                    }
                }
            }
            // Assign remaining vregs to r0..r3 first (caller-saved!), then r4..r7 (low Thumb-1!)
            let low_pool: [u8; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
            for &phys in &low_pool {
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
                if phys >= 4 {
                    saved_mask |= 1u16 << phys;
                    n_saved += 1;
                }
            }
        } else {
            // Non-leaf / large leaf:
            // Large leaf functions (!has_call) can also use caller-saved r2, r3 safely
            // (only r0, r1 are spill scratch!), pinning entry-block Param 2/3 in place
            // so ARMv6-M gets 6 low regs (r2..r7) instead of 4 and Thumb-2 gets 10 (r2..r11).
            let mut param_r23_blocked = [false; 4];
            if !has_call {
                for inst in insts {
                    if inst.op == MirOp::Label as u16
                        || inst.op == MirOp::Jmp as u16
                        || inst.op == MirOp::BrIfZero as u16
                        || inst.op == MirOp::Call as u16
                    {
                        break;
                    }
                    if inst.op == MirOp::Param as u16 && (inst.imm == 2 || inst.imm == 3) {
                        let d = inst.dst as usize;
                        let p = inst.imm as usize;
                        if d < MCU_MAX_REGS && !skip_reg[d] && vreg_phys[d] == -1 && !phys_taken[p] {
                            vreg_phys[d] = p as i8;
                            phys_taken[p] = true;
                        } else {
                            param_r23_blocked[p] = true;
                        }
                    }
                }
            }
            let pool: &[u8] = if !has_call {
                if is_v6m {
                    &[2, 3, 4, 5, 6, 7]
                } else {
                    &[2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
                }
            } else if is_v6m {
                &[4, 5, 6, 7]
            } else {
                &[4, 5, 6, 7, 8, 9, 10, 11]
            };
            for &phys in pool {
                if phys_taken[phys as usize] || (phys < 4 && param_r23_blocked[phys as usize]) {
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
                if phys >= 4 {
                    saved_mask |= 1u16 << phys;
                    n_saved += 1;
                }
            }
        }

        let mut v6m_rotr_scratch: i8 = -1;
        if is_v6m {
            let n_rotr = insts.iter().filter(|i| i.op == MirOp::Rotr32 as u16).count();
            if n_rotr > 0 {
                if !leaf_low_mode {
                    v6m_rotr_scratch = 1;
                } else {
                    for p in 0..4usize {
                        if !phys_taken[p] {
                            v6m_rotr_scratch = p as i8;
                            break;
                        }
                    }
                    if v6m_rotr_scratch < 0 && n_rotr >= 2 {
                        for p in 4..8usize {
                            if !phys_taken[p] {
                                saved_mask |= 1u16 << p;
                                n_saved += 1;
                                v6m_rotr_scratch = p as i8;
                                break;
                            }
                        }
                    }
                }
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
        // Maintain 8-byte SP alignment across calls (and zero overhead for pure leaf!)
        let spill_bytes = if !has_call && n_spills == 0 {
            0
        } else {
            let total = (n_saved as i32 + n_spills) * 4;
            let aligned = (total + 7) & !7;
            aligned - (n_saved as i32) * 4
        };

        Self {
            reg_uses,
            vreg_phys,
            vreg_spill,
            saved_mask,
            n_saved,
            has_call,
            is_v6m,
            v6m_rotr_scratch,
            n_spills_tracked,
            spill_bytes,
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
            emit_mov_rr(buf, dst, p as u8);
        } else {
            emit_ldr_sp(buf, dst, self.spill_disp(vreg), self.is_v6m);
        }
    }

    #[inline]
    fn resolve_read(&self, buf: &mut Vec<u8>, scratch: u8, vreg: u16) -> u8 {
        let p = self.phys(vreg);
        if p >= 0 {
            p as u8
        } else {
            emit_ldr_sp(buf, scratch, self.spill_disp(vreg), self.is_v6m);
            scratch
        }
    }

    #[inline]
    fn store_from(&self, buf: &mut Vec<u8>, vreg: u16, src: u8) {
        let p = self.phys(vreg);
        if p >= 0 {
            emit_mov_rr(buf, p as u8, src);
        } else {
            emit_str_sp(buf, src, self.spill_disp(vreg), self.is_v6m);
        }
    }

    #[inline]
    fn dst_reg(&self, vreg: u16) -> u8 {
        let p = self.phys(vreg);
        if p >= 0 { p as u8 } else { R0 }
    }
}

/// Emit Thumb-2 (`ARMv7-M` / `ARMv7E-M`) machine code for a single MIR function.
pub fn emit_function_thumbv7m_with_relocs(
    func: &MirFuncHeader,
    insts: &[MirInst],
) -> Result<(Vec<u8>, Vec<CallReloc>), (u32, String)> {
    emit_function_thumb_with_relocs(func, insts, false)
}

/// Emit ARM Cortex-M machine code (`is_v6m = true` for pure 16-bit ARMv6-M Thumb-1,
/// `is_v6m = false` for ARMv7-M / ARMv7E-M Thumb-2).
pub fn emit_function_thumb_with_relocs(
    func: &MirFuncHeader,
    insts: &[MirInst],
    is_v6m: bool,
) -> Result<(Vec<u8>, Vec<CallReloc>), (u32, String)> {
    if has_unsupported_64bit_on_mcu(insts) {
        return Err((
            CODEGEN_STATUS_UNSUPPORTED_64BIT_ON_MCU,
            "function requires 64-bit integer/float or shift >= 32 on Cortex-M".into(),
        ));
    }
    for inst in insts {
        if is_unsupported_64bit_on_mcu(inst)
            || (is_v6m && matches!(inst.op, 6 | 7 | 44 | 45 | 53..=61))
        {
            return Err((
                CODEGEN_STATUS_UNSUPPORTED_64BIT_ON_MCU,
                format!("MirOp {} / imm {} unsupported on Cortex-M", inst.op, inst.imm),
            ));
        }
    }

    let ra = ThumbRegAlloc::build(func, insts, is_v6m);
    let v6m_call_shift = if is_v6m && ra.has_call { 28 } else { 0 };
    if is_v6m && ra.spill_bytes + v6m_call_shift > 1020 {
        return Err((
            5,
            format!(
                "Thumb-1 spill frame {} (+{} call shift) exceeds 1020 B",
                ra.spill_bytes, v6m_call_shift
            ),
        ));
    }
    let mut out = Vec::with_capacity(insts.len() * 4 + 16);

    // Prologue: push saved regs (handle 1-reg ARMv7-M constraint safely!)
    if ra.n_saved == 1 {
        let reg = ra.saved_mask.trailing_zeros() as u8;
        if reg < 8 || reg == LR {
            let bit = if reg == LR { 1u16 << 8 } else { 1u16 << reg };
            emit_u16(&mut out, 0xB400 | bit);
        } else {
            // str rd, [sp, #-4]!
            emit_t32(&mut out, 0xF84D, ((reg as u16) << 12) | 0x0D04);
        }
    } else if ra.n_saved >= 2 {
        if (ra.saved_mask & 0x0F00) == 0 {
            let m8 = (ra.saved_mask & 0xFF) | (((ra.saved_mask >> LR) & 1) << 8);
            emit_u16(&mut out, 0xB400 | m8);
        } else {
            emit_t32(&mut out, 0xE92D, ra.saved_mask);
        }
    }
    emit_sub_sp(&mut out, ra.spill_bytes, is_v6m);

    // Capture entry-block incoming AAPCS32 params (r0..r3 first, then stack slots 4..7, and VFP s0..s15).
    let caller_arg_base = (ra.n_saved as i32) * 4 + ra.spill_bytes;
    for pass in 0..2 {
        for inst in insts {
            if inst.op == MirOp::Label as u16
                || inst.op == MirOp::Jmp as u16
                || inst.op == MirOp::BrIfZero as u16
                || inst.op == MirOp::Call as u16
            {
                break;
            }
            if pass == 0 && inst.op == MirOp::Param as u16 && (0..=3).contains(&inst.imm) {
                if ra.phys(inst.dst) != inst.imm as i8 {
                    ra.store_from(&mut out, inst.dst, inst.imm as u8);
                }
            } else if pass == 1 && inst.op == MirOp::Param as u16 {
                if !(0..=7).contains(&inst.imm) {
                    return Err((3, format!("param index {} exceeds 8 AAPCS args", inst.imm)));
                }
                if inst.imm >= 4 {
                    let off = caller_arg_base + (inst.imm as i32 - 4) * 4;
                    if is_v6m && (!(0..=1020).contains(&off) || (off & 3) != 0) {
                        return Err((5, format!("Thumb-1 stack param offset {off} exceeds 1020 B")));
                    }
                    let pd = ra.phys(inst.dst);
                    if pd >= 0 && pd < 8 {
                        emit_ldr_sp(&mut out, pd as u8, off, is_v6m);
                    } else if pd >= 8 {
                        emit_u16(&mut out, 0xB401); // push {r0}
                        emit_ldr_sp(&mut out, R0, off + 4, is_v6m);
                        emit_mov_rr(&mut out, pd as u8, R0);
                        emit_u16(&mut out, 0xBC01); // pop {r0}
                    } else {
                        emit_u16(&mut out, 0xB401); // push {r0}
                        emit_ldr_sp(&mut out, R0, off + 4, is_v6m);
                        emit_str_sp(&mut out, R0, ra.spill_disp(inst.dst) + 4, is_v6m);
                        emit_u16(&mut out, 0xBC01); // pop {r0}
                    }
                }
            } else if pass == 1 && inst.op == MirOp::FParam32 as u16 {
                if !(0..=15).contains(&inst.imm) {
                    return Err((3, format!("f32 param index {} exceeds s0..s15", inst.imm)));
                }
                let sn = inst.imm as u16;
                let pd = ra.phys(inst.dst);
                if pd >= 0 {
                    emit_t32(
                        &mut out,
                        0xEE10 | ((sn >> 1) & 0xF),
                        ((pd as u16) << 12) | 0x0A10 | ((sn & 1) << 7),
                    );
                } else {
                    emit_u16(&mut out, 0xB401);
                    emit_t32(
                        &mut out,
                        0xEE10 | ((sn >> 1) & 0xF),
                        0x0A10 | ((sn & 1) << 7),
                    );
                    emit_str_sp(&mut out, R0, ra.spill_disp(inst.dst) + 4, is_v6m);
                    emit_u16(&mut out, 0xBC01);
                }
            }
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
    let mut cond_fixups: Vec<(usize, usize, u8)> = Vec::new();
    let mut b_fixups: Vec<(usize, usize)> = Vec::new();
    let mut bcn_fixups: Vec<(usize, usize, u8)> = Vec::new();
    let mut bn_fixups: Vec<(usize, usize)> = Vec::new();
    let mut lit_vals: Vec<u32> = Vec::new();
    let mut lit_fixups: Vec<(usize, usize, u8)> = Vec::new();
    let allow_lit_pool = is_v6m && insts.len() <= 140;
    let mut call_relocs: Vec<CallReloc> = Vec::new();
    let mut has_folded_imm = false;
    let mut folded_imm = 0i64;
    let mut nz_reg: i8 = -1;

    let mut seen_non_entry = false;
    let mut k = 0usize;
    while k < insts.len() {
        let inst = insts[k];
        if !has_folded_imm && is_foldable_const_thumb(insts, k, &ra.reg_uses, is_v6m) {
            has_folded_imm = true;
            folded_imm = inst.imm;
            k += 1;
            continue;
        }
        let use_imm = has_folded_imm;
        let imm_val = folded_imm;
        has_folded_imm = false;
        let prev_nz = nz_reg;
        nz_reg = -1;

        if inst.op == MirOp::Label as u16
            || inst.op == MirOp::Jmp as u16
            || inst.op == MirOp::BrIfZero as u16
            || inst.op == MirOp::Call as u16
        {
            seen_non_entry = true;
        }
        match inst.op {
            x if x == MirOp::Nop as u16 => {}
            x if x == MirOp::Fence as u16 => {
                // dmb sy
                emit_t32(&mut out, 0xF3BF, 0x8F5F);
            }
            x if x == MirOp::Param as u16 || x == MirOp::FParam32 as u16 => {
                if !seen_non_entry {
                    k += 1;
                    continue;
                }
                return Err((3, "Param/FParam32 outside entry block unsupported on Thumb".into()));
            }
            x if x == MirOp::Arg as u16 => {
                if !(0..=3).contains(&inst.imm) {
                    return Err((3, format!("arg index {} exceeds 4 register args", inst.imm)));
                }
                ra.load_into(&mut out, inst.imm as u8, inst.lhs);
            }
            x if x == MirOp::Call as u16 => {
                let patch_pos = out.len() as u32;
                let (hw1, hw2) = encode_b_w_or_bl(0, true);
                emit_t32(&mut out, hw1, hw2);
                call_relocs.push(CallReloc {
                    patch_offset: patch_pos,
                    target_func: inst.imm as u32,
                });
                ra.store_from(&mut out, inst.dst, R0);
            }
            x if x == MirOp::ConstI64 as u16 => {
                if ra.n_saved == 0
                    && ra.spill_bytes == 0
                    && k + 1 < insts.len()
                    && insts[k + 1].op == MirOp::Ret as u16
                    && insts[k + 1].lhs == inst.dst
                {
                    if is_v6m {
                        emit_li32_v6m(&mut out, R0, inst.imm as u32, &mut lit_vals, &mut lit_fixups, allow_lit_pool);
                    } else {
                        emit_li32(&mut out, R0, inst.imm as u32);
                    }
                    emit_u16(&mut out, 0x4770);
                    k += 2;
                    continue;
                }
                let d = ra.dst_reg(inst.dst);
                if is_v6m {
                    emit_li32_v6m(&mut out, d, inst.imm as u32, &mut lit_vals, &mut lit_fixups, allow_lit_pool);
                } else {
                    emit_li32(&mut out, d, inst.imm as u32);
                }
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_disp(inst.dst), is_v6m);
                }
            }
            x if x == MirOp::Copy as u16 => {
                if ra.n_saved == 0
                    && ra.spill_bytes == 0
                    && k + 1 < insts.len()
                    && insts[k + 1].op == MirOp::Ret as u16
                    && insts[k + 1].lhs == inst.dst
                {
                    ra.load_into(&mut out, R0, inst.lhs);
                    emit_u16(&mut out, 0x4770);
                    k += 2;
                    continue;
                }
                if inst.dst != inst.lhs {
                    let pd = ra.phys(inst.dst);
                    if pd >= 0 {
                        ra.load_into(&mut out, pd as u8, inst.lhs);
                    } else {
                        let s = ra.resolve_read(&mut out, R0, inst.lhs);
                        emit_str_sp(&mut out, s, ra.spill_disp(inst.dst), is_v6m);
                    }
                }
            }
            x if x == MirOp::Add as u16 || x == MirOp::Sub as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, R0, inst.lhs);
                if use_imm {
                    let iv = if x == MirOp::Add as u16 {
                        imm_val as i32
                    } else {
                        -(imm_val as i32)
                    };
                    emit_add_ri(&mut out, d, l, iv);
                    if ra.phys(inst.dst) >= 0 && d < 8 && l < 8 && iv != 0 {
                        nz_reg = d as i8;
                    }
                } else {
                    let r = ra.resolve_read(&mut out, R1, inst.rhs);
                    if x == MirOp::Add as u16 {
                        emit_add_rr(&mut out, d, l, r);
                        if ra.phys(inst.dst) >= 0 && d < 8 && l < 8 && r < 8 && d != l && d != r {
                            nz_reg = d as i8;
                        }
                    } else {
                        emit_sub_rr(&mut out, d, l, r);
                        if ra.phys(inst.dst) >= 0 && d < 8 && l < 8 && r < 8 {
                            nz_reg = d as i8;
                        }
                    }
                }
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_disp(inst.dst), is_v6m);
                }
            }
            x if x == MirOp::Shl as u16
                || x == MirOp::Shr as u16
                || x == MirOp::ShrU as u16 =>
            {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, R0, inst.lhs);
                if use_imm {
                    let (t1_op, t2_hi) = if x == MirOp::Shl as u16 {
                        (0x0000u16, 0xFA00u16)
                    } else if x == MirOp::ShrU as u16 {
                        (0x0800u16, 0xFA20u16)
                    } else {
                        (0x1000u16, 0xFA40u16)
                    };
                    let sh = (imm_val as u8) & 31;
                    emit_shift_imm(&mut out, t1_op, t2_hi, d, l, sh);
                    if ra.phys(inst.dst) >= 0 && d < 8 && l < 8 && sh != 0 {
                        nz_reg = d as i8;
                    }
                } else {
                    let r = ra.resolve_read(&mut out, R1, inst.rhs);
                    let (t1_rr, hi) = if x == MirOp::Shl as u16 {
                        (0x4080u16, 0xFA00u16)
                    } else if x == MirOp::ShrU as u16 {
                        (0x40C0u16, 0xFA20u16)
                    } else {
                        (0x4100u16, 0xFA40u16)
                    };
                    emit_shift_rr(&mut out, t1_rr, hi, d, l, r, is_v6m);
                }
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_disp(inst.dst), is_v6m);
                }
            }
            x if x == MirOp::Mul as u16
                || x == MirOp::Div as u16
                || x == MirOp::Rem as u16
                || x == MirOp::DivU as u16
                || x == MirOp::RemU as u16
                || x == MirOp::BitAnd as u16
                || x == MirOp::BitOr as u16
                || x == MirOp::BitXor as u16
                || x == MirOp::BitClear as u16 =>
            {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, R0, inst.lhs);
                if use_imm && (x == MirOp::BitAnd as u16 || x == MirOp::BitOr as u16 || x == MirOp::BitXor as u16) {
                    if x == MirOp::BitAnd as u16 && imm_val == 0xFF {
                        if d < 8 && l < 8 {
                            emit_u16(&mut out, 0xB2C0 | ((l as u16) << 3) | (d as u16)); // uxtb
                        } else {
                            emit_t32(&mut out, 0xFA5F, 0xF080 | ((d as u16) << 8) | (l as u16)); // uxtb.w
                        }
                    } else if x == MirOp::BitAnd as u16 && imm_val == 0xFFFF {
                        if d < 8 && l < 8 {
                            emit_u16(&mut out, 0xB280 | ((l as u16) << 3) | (d as u16)); // uxth
                        } else {
                            emit_t32(&mut out, 0xFA1F, 0xF080 | ((d as u16) << 8) | (l as u16)); // uxth.w
                        }
                    } else {
                        let hi = if x == MirOp::BitAnd as u16 {
                            0xF000u16 // and.w rd, rn, #imm8
                        } else if x == MirOp::BitOr as u16 {
                            0xF040u16 // orr.w rd, rn, #imm8
                        } else {
                            0xF080u16 // eor.w rd, rn, #imm8
                        };
                        emit_t32(&mut out, hi | l as u16, ((d as u16) << 8) | ((imm_val as u16) & 0xFF));
                    }
                } else {
                    let r = ra.resolve_read(&mut out, R1, inst.rhs);
                    match x {
                        o if o == MirOp::Mul as u16 => emit_mul_rr(&mut out, d, l, r, is_v6m),
                        o if o == MirOp::Div as u16 => emit_sdiv(&mut out, d, l, r),
                        o if o == MirOp::DivU as u16 => emit_udiv(&mut out, d, l, r),
                        o if o == MirOp::Rem as u16 => {
                            emit_sdiv(&mut out, R12, l, r);
                            emit_mls(&mut out, d, R12, r, l);
                        }
                        o if o == MirOp::RemU as u16 => {
                            emit_udiv(&mut out, R12, l, r);
                            emit_mls(&mut out, d, R12, r, l);
                        }
                        o if o == MirOp::BitAnd as u16 => {
                            emit_comm_logic_t1(&mut out, 0x4000, 0xEA00, d, l, r);
                            if ra.phys(inst.dst) >= 0 && d < 8 && l < 8 && r < 8 {
                                nz_reg = d as i8;
                            }
                        }
                        o if o == MirOp::BitOr as u16 => {
                            emit_comm_logic_t1(&mut out, 0x4300, 0xEA40, d, l, r);
                            if ra.phys(inst.dst) >= 0 && d < 8 && l < 8 && r < 8 {
                                nz_reg = d as i8;
                            }
                        }
                        o if o == MirOp::BitClear as u16 => {
                            if d < 8 && l < 8 && r < 8 {
                                if d == l {
                                    emit_u16(&mut out, 0x4380 | ((r as u16) << 3) | (d as u16)); // bics
                                    if ra.phys(inst.dst) >= 0 {
                                        nz_reg = d as i8;
                                    }
                                } else if d != r {
                                    emit_mov_rr(&mut out, d, l);
                                    emit_u16(&mut out, 0x4380 | ((r as u16) << 3) | (d as u16)); // bics
                                    if ra.phys(inst.dst) >= 0 {
                                        nz_reg = d as i8;
                                    }
                                } else if is_v6m {
                                    emit_mov_rr(&mut out, R12, l);
                                    emit_u16(&mut out, 0x4380 | ((d as u16) << 3) | (l as u16));
                                    emit_mov_rr(&mut out, d, l);
                                    emit_mov_rr(&mut out, l, R12);
                                } else {
                                    emit_t32(&mut out, 0xEA20 | l as u16, ((d as u16) << 8) | r as u16); // bic.w
                                }
                            } else {
                                emit_t32(&mut out, 0xEA20 | l as u16, ((d as u16) << 8) | r as u16); // bic.w
                            }
                        }
                        _ => {
                            emit_comm_logic_t1(&mut out, 0x4040, 0xEA80, d, l, r);
                            if ra.phys(inst.dst) >= 0 && d < 8 && l < 8 && r < 8 {
                                nz_reg = d as i8;
                            }
                        }
                    }
                }
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_disp(inst.dst), is_v6m);
                }
            }
            x if x == MirOp::Rotr32 as u16 => {
                let sh = (inst.imm as u8) & 31;
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, R0, inst.lhs);
                emit_ror_imm(&mut out, d, l, sh, is_v6m, ra.v6m_rotr_scratch);
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_disp(inst.dst), is_v6m);
                }
            }
            x if x == MirOp::Neg as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, R0, inst.lhs);
                emit_rsb_zero(&mut out, d, l);
                if ra.phys(inst.dst) >= 0 && d < 8 && l < 8 {
                    nz_reg = d as i8;
                }
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_disp(inst.dst), is_v6m);
                }
            }
            x if x == MirOp::Load8 as u16
                || x == MirOp::Load16 as u16
                || x == MirOp::Load32 as u16 =>
            {
                let d = ra.dst_reg(inst.dst);
                let p = ra.resolve_read(&mut out, R0, inst.lhs);
                if d < 8 && p < 8 {
                    let base = if x == MirOp::Load8 as u16 {
                        0x7800u16 // ldrb
                    } else if x == MirOp::Load16 as u16 {
                        0x8800u16 // ldrh
                    } else {
                        0x6800u16 // ldr
                    };
                    emit_u16(&mut out, base | ((p as u16) << 3) | (d as u16));
                } else {
                    let hi = if x == MirOp::Load8 as u16 {
                        0xF890u16
                    } else if x == MirOp::Load16 as u16 {
                        0xF8B0u16
                    } else {
                        0xF8D0u16
                    };
                    emit_t32(&mut out, hi | p as u16, (d as u16) << 12);
                }
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_disp(inst.dst), is_v6m);
                }
            }
            x if x == MirOp::Store8 as u16
                || x == MirOp::Store16 as u16
                || x == MirOp::Store32 as u16 =>
            {
                let p = ra.resolve_read(&mut out, R0, inst.lhs);
                let v = ra.resolve_read(&mut out, R1, inst.rhs);
                if p < 8 && v < 8 {
                    let base = if x == MirOp::Store8 as u16 {
                        0x7000u16 // strb
                    } else if x == MirOp::Store16 as u16 {
                        0x8000u16 // strh
                    } else {
                        0x6000u16 // str
                    };
                    emit_u16(&mut out, base | ((p as u16) << 3) | (v as u16));
                } else {
                    let hi = if x == MirOp::Store8 as u16 {
                        0xF880u16
                    } else if x == MirOp::Store16 as u16 {
                        0xF8A0u16
                    } else {
                        0xF8C0u16
                    };
                    emit_t32(&mut out, hi | p as u16, (v as u16) << 12);
                }
            }
            x if (x >= MirOp::CmpEq as u16 && x <= MirOp::CmpGe as u16)
                || (x >= MirOp::CmpLtU as u16 && x <= MirOp::CmpGeU as u16) =>
            {
                let l = ra.resolve_read(&mut out, R0, inst.lhs);
                if use_imm {
                    let skip_cmp = (x == MirOp::CmpEq as u16 || x == MirOp::CmpNe as u16)
                        && imm_val == 0
                        && ra.phys(inst.lhs) >= 0
                        && l as i8 == prev_nz;
                    if !skip_cmp {
                        emit_cmp_imm8(&mut out, l, imm_val as u8);
                    }
                } else {
                    let r = ra.resolve_read(&mut out, R1, inst.rhs);
                    emit_cmp_rr(&mut out, l, r);
                }
                let cc = match x {
                    o if o == MirOp::CmpEq as u16 => CC_EQ,
                    o if o == MirOp::CmpNe as u16 => CC_NE,
                    o if o == MirOp::CmpLt as u16 => CC_LT,
                    o if o == MirOp::CmpLe as u16 => CC_LE,
                    o if o == MirOp::CmpGt as u16 => CC_GT,
                    o if o == MirOp::CmpGe as u16 => CC_GE,
                    o if o == MirOp::CmpLtU as u16 => CC_LO,
                    o if o == MirOp::CmpLeU as u16 => CC_LS,
                    o if o == MirOp::CmpGtU as u16 => CC_HI,
                    _ => CC_HS, // CmpGeU
                };
                // Fuse Cmp* + BrIfZero -> cmp + b<inv>.n (short) or b<inv>.w
                if k + 1 < insts.len()
                    && insts[k + 1].op == MirOp::BrIfZero as u16
                    && insts[k + 1].lhs == inst.dst
                    && (inst.dst as usize) < MCU_MAX_REGS
                    && ra.reg_uses[inst.dst as usize] == 2
                {
                    let inv_cc = cc ^ 1;
                    let lbl = insts[k + 1].imm as usize;
                    if lbl < MAX_LABELS {
                        if label_seen[lbl] {
                            let rel = (label_pos[lbl] as i64) - (out.len() as i64 + 4);
                            if (-256..=254).contains(&rel) && (rel & 1) == 0 {
                                emit_u16(&mut out, 0xD000 | ((inv_cc as u16) << 8) | (((rel >> 1) as u16) & 0xFF));
                                k += 2;
                                continue;
                            }
                            if is_v6m {
                                emit_u16(&mut out, 0xD000 | ((cc as u16) << 8)); // b<cc>.n +0 (skip b.n)
                                let rel2 = (label_pos[lbl] as i64) - (out.len() as i64 + 4);
                                if !(-2048..=2046).contains(&rel2) || (rel2 & 1) != 0 {
                                    return Err((5, format!("Thumb-1 B.N offset out of range: {rel2}")));
                                }
                                emit_u16(&mut out, 0xE000 | (((rel2 >> 1) as u16) & 0x7FF));
                                k += 2;
                                continue;
                            }
                        } else if label_inst[lbl] != u32::MAX
                            && can_short_fwd_thumb_bcn(
                                insts,
                                k,
                                label_inst[lbl] as usize,
                                ra.spill_bytes,
                                is_v6m,
                            )
                        {
                            bcn_fixups.push((out.len(), lbl, inv_cc));
                            emit_u16(&mut out, 0xD000 | ((inv_cc as u16) << 8));
                            k += 2;
                            continue;
                        } else if is_v6m {
                            emit_u16(&mut out, 0xD000 | ((cc as u16) << 8)); // b<cc>.n +0 (skip b.n)
                            bn_fixups.push((out.len(), lbl));
                            emit_u16(&mut out, 0xE000);
                            k += 2;
                            continue;
                        }
                    }
                    let patch = out.len();
                    let (hw1, hw2) = encode_b_cond_w(inv_cc, 0);
                    emit_t32(&mut out, hw1, hw2);
                    cond_fixups.push((patch, lbl, inv_cc));
                    k += 2;
                    continue;
                }
                let pd = ra.phys(inst.dst);
                let td = if pd >= 0 && pd < 8 { pd as u8 } else { R0 };
                if is_v6m {
                    emit_u16(&mut out, 0xD000 | (((cc ^ 1) as u16) << 8) | 0x0001); // b<inv>.n +2
                    emit_u16(&mut out, 0x2001 | ((td as u16) << 8)); // movs td, #1
                    emit_u16(&mut out, 0xE000); // b.n +0
                    emit_u16(&mut out, 0x2000 | ((td as u16) << 8)); // movs td, #0
                } else {
                    let mask = ((((cc ^ 1) & 1) as u16) << 3) | 0x4;
                    emit_u16(&mut out, 0xBF00 | ((cc as u16) << 4) | mask);
                    emit_u16(&mut out, 0x2001 | ((td as u16) << 8)); // movs td, #1
                    emit_u16(&mut out, 0x2000 | ((td as u16) << 8)); // movs td, #0
                }
                if pd < 0 || pd >= 8 {
                    ra.store_from(&mut out, inst.dst, td);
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
                // Leaf early bx lr when jumping to a label immediately followed by Ret.
                if ra.n_saved == 0
                    && ra.spill_bytes == 0
                    && lbl < MAX_LABELS
                    && label_inst[lbl] != u32::MAX
                {
                    let nk = label_inst[lbl] as usize + 1;
                    if nk < insts.len() && insts[nk].op == MirOp::Ret as u16 {
                        ra.load_into(&mut out, R0, insts[nk].lhs);
                        emit_u16(&mut out, 0x4770);
                        k += 1;
                        continue;
                    }
                }
                if lbl < MAX_LABELS {
                    if label_seen[lbl] {
                        let rel = (label_pos[lbl] as i64) - (out.len() as i64 + 4);
                        if (-2048..=2046).contains(&rel) && (rel & 1) == 0 {
                            emit_u16(&mut out, 0xE000 | (((rel >> 1) as u16) & 0x7FF));
                            k += 1;
                            continue;
                        }
                    } else if is_v6m
                        || (label_inst[lbl] != u32::MAX
                            && ra.spill_bytes <= 508
                            && (label_inst[lbl] as usize) > k
                            && (label_inst[lbl] as usize) - k <= 100)
                    {
                        bn_fixups.push((out.len(), lbl));
                        emit_u16(&mut out, 0xE000);
                        k += 1;
                        continue;
                    }
                }
                if is_v6m {
                    return Err((5, "Thumb-1 B.N offset out of range".into()));
                }
                let patch = out.len();
                let (hw1, hw2) = encode_b_w_or_bl(0, false);
                emit_t32(&mut out, hw1, hw2);
                b_fixups.push((patch, lbl));
            }
            x if x == MirOp::BrIfZero as u16 => {
                let lbl = inst.imm as usize;
                let l = ra.resolve_read(&mut out, R0, inst.lhs);
                if !(ra.phys(inst.lhs) >= 0 && l as i8 == prev_nz) {
                    emit_cmp_imm8(&mut out, l, 0);
                }
                if lbl < MAX_LABELS {
                    if label_seen[lbl] {
                        let rel = (label_pos[lbl] as i64) - (out.len() as i64 + 4);
                        if (-256..=254).contains(&rel) && (rel & 1) == 0 {
                            emit_u16(&mut out, 0xD000 | ((CC_EQ as u16) << 8) | (((rel >> 1) as u16) & 0xFF));
                            k += 1;
                            continue;
                        }
                        if is_v6m {
                            emit_u16(&mut out, 0xD000 | ((CC_NE as u16) << 8)); // bne.n +0 (skip b.n)
                            let rel2 = (label_pos[lbl] as i64) - (out.len() as i64 + 4);
                            if !(-2048..=2046).contains(&rel2) || (rel2 & 1) != 0 {
                                return Err((5, format!("Thumb-1 B.N offset out of range: {rel2}")));
                            }
                            emit_u16(&mut out, 0xE000 | (((rel2 >> 1) as u16) & 0x7FF));
                            k += 1;
                            continue;
                        }
                    } else if label_inst[lbl] != u32::MAX
                        && can_short_fwd_thumb_bcn(
                            insts,
                            k,
                            label_inst[lbl] as usize,
                            ra.spill_bytes,
                            is_v6m,
                        )
                    {
                        bcn_fixups.push((out.len(), lbl, CC_EQ));
                        emit_u16(&mut out, 0xD000 | ((CC_EQ as u16) << 8));
                        k += 1;
                        continue;
                    } else if is_v6m {
                        emit_u16(&mut out, 0xD000 | ((CC_NE as u16) << 8)); // bne.n +0 (skip b.n)
                        bn_fixups.push((out.len(), lbl));
                        emit_u16(&mut out, 0xE000);
                        k += 1;
                        continue;
                    }
                }
                let patch = out.len();
                let (hw1, hw2) = encode_b_cond_w(CC_EQ, 0);
                emit_t32(&mut out, hw1, hw2);
                cond_fixups.push((patch, lbl, CC_EQ));
            }
            x if x == MirOp::MulHiU as u16 => {
                if !is_v6m {
                    let d = ra.dst_reg(inst.dst);
                    let l = ra.resolve_read(&mut out, R0, inst.lhs);
                    let r = ra.resolve_read(&mut out, R1, inst.rhs);
                    // umull r12, rd, rl, rr (RdLo=r12, RdHi=d)
                    emit_t32(
                        &mut out,
                        0xFBA0 | (l as u16),
                        (12u16 << 12) | ((d as u16) << 8) | (r as u16),
                    );
                    if ra.phys(inst.dst) < 0 {
                        emit_str_sp(&mut out, d, ra.spill_disp(inst.dst), false);
                    }
                } else {
                    // Exact unsigned 32x32 -> hi32 on ARMv6-M (Thumb-1 only, preserves r0..r6).
                    emit_u16(&mut out, 0xB47F); // push {r0..r6}
                    let load_arg = |out: &mut Vec<u8>, dst_r: u8, vreg: u16| {
                        let p = ra.phys(vreg);
                        if p >= 0 && p <= 6 {
                            emit_ldr_sp(out, dst_r, (p as i32) * 4, true);
                        } else if p >= 7 {
                            emit_mov_rr(out, dst_r, p as u8);
                        } else {
                            emit_ldr_sp(out, dst_r, ra.spill_disp(vreg) + 28, true);
                        }
                    };
                    load_arg(&mut out, 0, inst.lhs);
                    load_arg(&mut out, 1, inst.rhs);
                    emit_u16(&mut out, 0xB282); // uxth r2, r0 (al)
                    emit_u16(&mut out, 0x0C03); // lsrs r3, r0, #16 (ah)
                    emit_u16(&mut out, 0xB28C); // uxth r4, r1 (bl)
                    emit_u16(&mut out, 0x0C0D); // lsrs r5, r1, #16 (bh)
                    emit_mov_rr(&mut out, 6, 2); // mov r6, al
                    emit_u16(&mut out, 0x4366); // muls r6, r4 (p0 = al * bl)
                    emit_u16(&mut out, 0x0C36); // lsrs r6, r6, #16 (t = p0 >> 16)
                    emit_u16(&mut out, 0x436A); // muls r2, r5 (p1 = al * bh)
                    emit_u16(&mut out, 0x435C); // muls r4, r3 (p2 = ah * bl)
                    emit_u16(&mut out, 0x436B); // muls r3, r5 (p3 = ah * bh)
                    emit_u16(&mut out, 0xB290); // uxth r0, r2 (p1 & 0xFFFF)
                    emit_u16(&mut out, 0x1836); // adds r6, r6, r0
                    emit_u16(&mut out, 0xB2A0); // uxth r0, r4 (p2 & 0xFFFF)
                    emit_u16(&mut out, 0x1836); // adds r6, r6, r0
                    emit_u16(&mut out, 0x0C36); // lsrs r6, r6, #16 (carry)
                    emit_u16(&mut out, 0x0C12); // lsrs r2, r2, #16 (p1 >> 16)
                    emit_u16(&mut out, 0x189B); // adds r3, r3, r2
                    emit_u16(&mut out, 0x0C24); // lsrs r4, r4, #16 (p2 >> 16)
                    emit_u16(&mut out, 0x191B); // adds r3, r3, r4
                    emit_u16(&mut out, 0x199B); // adds r3, r3, r6 (hi32)
                    emit_mov_rr(&mut out, R12, 3); // mov r12, r3
                    emit_u16(&mut out, 0xBC7F); // pop {r0..r6}
                    let pd = ra.phys(inst.dst);
                    if pd >= 0 {
                        emit_mov_rr(&mut out, pd as u8, R12);
                    } else {
                        emit_u16(&mut out, 0xB401); // push {r0}
                        emit_mov_rr(&mut out, 0, R12);
                        emit_str_sp(&mut out, 0, ra.spill_disp(inst.dst) + 4, true);
                        emit_u16(&mut out, 0xBC01); // pop {r0}
                    }
                }
            }
            x if x == MirOp::FAdd32 as u16
                || x == MirOp::FSub32 as u16
                || x == MirOp::FMul32 as u16
                || x == MirOp::FDiv32 as u16 =>
            {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, R0, inst.lhs);
                let r = ra.resolve_read(&mut out, R1, inst.rhs);
                emit_t32(&mut out, 0xEE00, ((l as u16) << 12) | 0x0A10); // vmov s0, rl
                emit_t32(&mut out, 0xEE00, ((r as u16) << 12) | 0x0A90); // vmov s1, rr
                let (h1, h2) = match x {
                    o if o == MirOp::FAdd32 as u16 => (0xEE30u16, 0x0A20u16), // vadd.f32 s0,s0,s1
                    o if o == MirOp::FSub32 as u16 => (0xEE30u16, 0x0A60u16), // vsub.f32 s0,s0,s1
                    o if o == MirOp::FMul32 as u16 => (0xEE20u16, 0x0A20u16), // vmul.f32 s0,s0,s1
                    _ => (0xEE80u16, 0x0A20u16),                              // vdiv.f32 s0,s0,s1
                };
                emit_t32(&mut out, h1, h2);
                emit_t32(&mut out, 0xEE10, ((d as u16) << 12) | 0x0A10); // vmov rd, s0
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_disp(inst.dst), false);
                }
            }
            x if x == MirOp::I32ToF32 as u16 || x == MirOp::F32ToI32 as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, R0, inst.lhs);
                emit_t32(&mut out, 0xEE00, ((l as u16) << 12) | 0x0A10);
                if x == MirOp::I32ToF32 as u16 {
                    emit_t32(&mut out, 0xEEB8, 0x0AC0); // vcvt.f32.s32 s0, s0
                } else {
                    emit_t32(&mut out, 0xEEBD, 0x0AC0); // vcvt.s32.f32 s0, s0
                }
                emit_t32(&mut out, 0xEE10, ((d as u16) << 12) | 0x0A10);
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_disp(inst.dst), false);
                }
            }
            x if x == MirOp::FCmpLt32 as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, R0, inst.lhs);
                let r = ra.resolve_read(&mut out, R1, inst.rhs);
                emit_t32(&mut out, 0xEE00, ((l as u16) << 12) | 0x0A10); // vmov s0, rl
                emit_t32(&mut out, 0xEE00, ((r as u16) << 12) | 0x0A90); // vmov s1, rr
                emit_t32(&mut out, 0xEEB4, 0x0A60); // vcmp.f32 s0, s1
                emit_t32(&mut out, 0xEEF1, 0xFA10); // vmrs APSR_nzcv, FPSCR
                emit_movw(&mut out, d, 0); // 4B, preserves APSR.N
                emit_u16(&mut out, 0xD501); // bpl +6 (skip 4B movw rd, #1)
                emit_movw(&mut out, d, 1); // 4B
                if ra.phys(inst.dst) < 0 {
                    emit_str_sp(&mut out, d, ra.spill_disp(inst.dst), false);
                }
            }
            x if x == MirOp::Ret as u16
                || x == MirOp::Ret2 as u16
                || x == MirOp::FRet32 as u16 =>
            {
                if x == MirOp::Ret as u16 {
                    ra.load_into(&mut out, R0, inst.lhs);
                } else if x == MirOp::Ret2 as u16 {
                    let pl = ra.phys(inst.lhs);
                    let pr = ra.phys(inst.rhs);
                    if pr == 0 && pl == 1 {
                        emit_mov_rr(&mut out, R12, R0);
                        emit_mov_rr(&mut out, R0, R1);
                        emit_mov_rr(&mut out, R1, R12);
                    } else if pr == 0 {
                        ra.load_into(&mut out, R1, inst.rhs);
                        ra.load_into(&mut out, R0, inst.lhs);
                    } else {
                        ra.load_into(&mut out, R0, inst.lhs);
                        ra.load_into(&mut out, R1, inst.rhs);
                    }
                } else {
                    let rl = ra.resolve_read(&mut out, R0, inst.lhs);
                    emit_t32(&mut out, 0xEE00, ((rl as u16) << 12) | 0x0A10); // vmov s0, rl
                }
                emit_add_sp(&mut out, ra.spill_bytes, is_v6m);
                if ra.n_saved == 0 {
                    emit_u16(&mut out, 0x4770); // bx lr
                } else if ra.n_saved == 1 {
                    let reg = ra.saved_mask.trailing_zeros() as u8;
                    if reg == LR {
                        emit_u16(&mut out, 0xBD00); // pop {pc}
                    } else if reg < 8 {
                        emit_u16(&mut out, 0xBC00 | (1u16 << reg)); // pop {rN}
                        emit_u16(&mut out, 0x4770); // bx lr
                    } else {
                        emit_t32(&mut out, 0xF85D, ((reg as u16) << 12) | 0x0B04);
                        emit_u16(&mut out, 0x4770);
                    }
                } else if ra.has_call {
                    let pop_mask = (ra.saved_mask & 0x0FFF) | (1u16 << 15);
                    if (pop_mask & 0x0F00) == 0 {
                        let m8 = (pop_mask & 0xFF) | (1u16 << 8);
                        emit_u16(&mut out, 0xBC00 | m8);
                    } else {
                        emit_t32(&mut out, 0xE8BD, pop_mask);
                    }
                } else {
                    if (ra.saved_mask & 0x0F00) == 0 {
                        emit_u16(&mut out, 0xBC00 | (ra.saved_mask & 0xFF));
                    } else {
                        emit_t32(&mut out, 0xE8BD, ra.saved_mask);
                    }
                    emit_u16(&mut out, 0x4770);
                }
            }
            other => return Err((6, format!("unsupported MirOp {other} on Thumb-2"))),
        }
        k += 1;
    }

    for (patch, lbl, cc) in bcn_fixups {
        let rel = (label_pos[lbl] as i64) - (patch as i64 + 4);
        if !(-256..=254).contains(&rel) || (rel & 1) != 0 {
            return Err((5, format!("Thumb-2 B<c>.N offset out of range: {rel}")));
        }
        let hw = 0xD000 | ((cc as u16) << 8) | (((rel >> 1) as u16) & 0xFF);
        out[patch..patch + 2].copy_from_slice(&hw.to_le_bytes());
    }
    for (patch, lbl) in bn_fixups {
        let rel = (label_pos[lbl] as i64) - (patch as i64 + 4);
        if !(-2048..=2046).contains(&rel) || (rel & 1) != 0 {
            return Err((5, format!("Thumb-2 B.N offset out of range: {rel}")));
        }
        let hw = 0xE000 | (((rel >> 1) as u16) & 0x7FF);
        out[patch..patch + 2].copy_from_slice(&hw.to_le_bytes());
    }
    for (patch, lbl, cond) in cond_fixups {
        let rel = (label_pos[lbl] as i64) - (patch as i64 + 4);
        if !(-1_048_576..=1_048_574).contains(&rel) || (rel & 1) != 0 {
            return Err((5, format!("Thumb-2 B<c>.W offset out of range: {rel}")));
        }
        let (hw1, hw2) = encode_b_cond_w(cond, rel as i32);
        out[patch..patch + 2].copy_from_slice(&hw1.to_le_bytes());
        out[patch + 2..patch + 4].copy_from_slice(&hw2.to_le_bytes());
    }
    for (patch, lbl) in b_fixups {
        let rel = (label_pos[lbl] as i64) - (patch as i64 + 4);
        if !(-16_777_216..=16_777_214).contains(&rel) || (rel & 1) != 0 {
            return Err((5, format!("Thumb-2 B.W offset out of range: {rel}")));
        }
        let (hw1, hw2) = encode_b_w_or_bl(rel as i32, false);
        out[patch..patch + 2].copy_from_slice(&hw1.to_le_bytes());
        out[patch + 2..patch + 4].copy_from_slice(&hw2.to_le_bytes());
    }
    if is_v6m && !lit_vals.is_empty() {
        if (out.len() & 3) != 0 {
            emit_u16(&mut out, 0x46C0); // mov r8, r8 (2-byte literal pool alignment)
        }
        let pool_base = out.len();
        for &v in &lit_vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for (patch, lit_idx, rd) in lit_fixups {
            let pc_aligned = (patch + 4) & !3;
            let disp = (pool_base + lit_idx * 4) as i64 - pc_aligned as i64;
            if disp < 0 || (disp & 3) != 0 || (disp >> 2) > 255 {
                return Err((5, format!("Thumb-1 literal pool offset out of range: {disp}")));
            }
            let hw = 0x4800 | ((rd as u16) << 8) | ((disp >> 2) as u16);
            out[patch..patch + 2].copy_from_slice(&hw.to_le_bytes());
        }
    }

    Ok((out, call_relocs))
}
