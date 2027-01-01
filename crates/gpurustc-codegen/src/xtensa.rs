//! Tensilica Xtensa LX7 (`xtensa-esp32s3-none-elf`) machine-code emitter
//! (Windowed ABI: `entry sp, frame_sz`, `call8`, `retw.n`) with 16-bit Code
//! Density (`.n`), self-contained deduplicated 32-bit `l32r` literal pools
//! (zero linker relocations!), hardware `mull`/`muluh`/`quos`/`quou`/`rems`/
//! `remu`, single-instruction `extui`, `ssai`+`src` (`Rotr32`), and `memw`.
//!
//! Byte-for-byte matched by `k_mir_to_xtensa` in `cuda/gpurustc_kernels.cu`.
//! Every instruction encoding is verified against `xtensa-esp32s3-elf-objdump`
//! (GNU binutils 2.46).

use gpurustc_ir::{
    CODEGEN_STATUS_UNSUPPORTED_64BIT_ON_MCU, CallReloc, MirFuncHeader, MirInst, MirOp,
};

use crate::riscv32::{has_unsupported_64bit_on_mcu, is_unsupported_64bit_on_mcu};
use crate::MAX_LABELS;

// Matches the 64-vreg tracking tables in `k_mir_to_xtensa` (`cuda/gpurustc_kernels.cu`).
const MCU_MAX_REGS: usize = 64;
const MAX_LITS: usize = 32;

// Architectural register numbers (Windowed ABI view)
const SP: u8 = 1;
const S0: u8 = 14; // leaf scratch 0 (unused when all 14 GPRs fit!)
const S1: u8 = 15; // leaf scratch 1
const C_S0: u8 = 8; // non-leaf scratch 0 (clobbered by call8)
const C_S1: u8 = 9; // non-leaf scratch 1 (clobbered by call8)

#[inline]
fn emit_u16(buf: &mut Vec<u8>, v: u16) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn emit_u24(buf: &mut Vec<u8>, v: u32) {
    buf.push((v & 0xFF) as u8);
    buf.push(((v >> 8) & 0xFF) as u8);
    buf.push(((v >> 16) & 0xFF) as u8);
}

#[inline]
fn patch_u24(buf: &mut [u8], pos: usize, v: u32) {
    buf[pos] = (v & 0xFF) as u8;
    buf[pos + 1] = ((v >> 8) & 0xFF) as u8;
    buf[pos + 2] = ((v >> 16) & 0xFF) as u8;
}

#[inline]
fn emit_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

#[inline]
fn emit_nop_n(buf: &mut Vec<u8>) {
    emit_u16(buf, 0xF03D);
}

#[inline]
fn emit_retw_n(buf: &mut Vec<u8>) {
    emit_u16(buf, 0xF01D);
}

#[inline]
fn emit_entry(buf: &mut Vec<u8>, frame_sz: i32) {
    let imm12 = ((frame_sz / 8) as u32) & 0xFFF;
    emit_u24(buf, 0x000036 | ((SP as u32) << 8) | (imm12 << 12));
}

#[inline]
fn emit_mov_rr(buf: &mut Vec<u8>, rd: u8, rs: u8) {
    if rd == rs {
        return;
    }
    // mov.n t=rd, s=rs
    emit_u16(buf, 0x000D | ((rs as u16) << 8) | ((rd as u16) << 4));
}

#[inline]
fn emit_rrr(buf: &mut Vec<u8>, op: u32, r: u8, s: u8, t: u8) {
    emit_u24(
        buf,
        op | ((r as u32) << 12) | ((s as u32) << 8) | ((t as u32) << 4),
    );
}

#[inline]
fn emit_add_n(buf: &mut Vec<u8>, r: u8, s: u8, t: u8) {
    emit_u16(
        buf,
        0x000A | ((r as u16) << 12) | ((s as u16) << 8) | ((t as u16) << 4),
    );
}

#[inline]
fn emit_addi(buf: &mut Vec<u8>, t: u8, s: u8, imm: i32) {
    if imm == 0 {
        emit_mov_rr(buf, t, s);
        return;
    }
    if imm == -1 || (1..=15).contains(&imm) {
        let i4 = if imm == -1 { 0u16 } else { imm as u16 };
        emit_u16(buf, 0x000B | ((t as u16) << 12) | ((s as u16) << 8) | (i4 << 4));
        return;
    }
    let u = (imm as i8) as u8 as u32;
    emit_u24(buf, 0x00C002 | ((t as u32) << 4) | ((s as u32) << 8) | (u << 16));
}

#[inline]
fn emit_addmi(buf: &mut Vec<u8>, t: u8, s: u8, imm8_hi: i32) {
    let u = (imm8_hi as i8) as u8 as u32;
    emit_u24(buf, 0x00D002 | ((t as u32) << 4) | ((s as u32) << 8) | (u << 16));
}

#[inline]
fn emit_movi(buf: &mut Vec<u8>, t: u8, imm: i32) {
    if (-32..=95).contains(&imm) {
        let u7 = (imm as u32) & 0x7F;
        emit_u16(
            buf,
            0x000C
                | (((u7 & 0xF) as u16) << 12)
                | ((t as u16) << 8)
                | ((((u7 >> 4) & 7) as u16) << 4),
        );
        return;
    }
    let u12 = (imm as u32) & 0xFFF;
    emit_u24(
        buf,
        0x00A002 | ((t as u32) << 4) | (((u12 >> 8) & 0xF) << 8) | ((u12 & 0xFF) << 16),
    );
}

#[inline]
fn can_inline_imm(v: i32) -> bool {
    if (-2048..=2047).contains(&v) {
        return true;
    }
    let u = v as u32;
    if u != 0 && (u & (u - 1)) == 0 {
        return true;
    }
    // movi lo (-2048..=2047) + addmi hi (-128..=127) << 8 covers -34816..=34559.
    // Compute in i64 to avoid signed i32 overflow for v in [0x7FFF_FF80, 0x7FFF_FFFF].
    let v64 = v as i64;
    let hi = ((v64 + 128) >> 8).clamp(-128, 127);
    let lo = v64 - (hi << 8);
    (-2048..=2047).contains(&lo)
}

#[inline]
fn emit_l32r(buf: &mut Vec<u8>, t: u8, lit_addr: usize) {
    let pc = buf.len();
    let base = (pc + 3) & !3;
    let diff = lit_addr as i64 - base as i64;
    let off16 = ((diff >> 2) as i32) as u32 & 0xFFFF;
    emit_u24(buf, 0x000001 | ((t as u32) << 4) | (off16 << 8));
}

#[inline]
fn emit_li32(buf: &mut Vec<u8>, t: u8, val: u32, lits: &[u32], lit_base: usize) -> Result<(), (u32, String)> {
    let s = val as i32;
    if (-2048..=2047).contains(&s) {
        emit_movi(buf, t, s);
        return Ok(());
    }
    if val != 0 && (val & (val - 1)) == 0 {
        emit_movi(buf, t, 1);
        emit_slli(buf, t, t, val.trailing_zeros());
        return Ok(());
    }
    if can_inline_imm(s) {
        let s64 = s as i64;
        let hi = ((s64 + 128) >> 8).clamp(-128, 127);
        let lo = (s64 - (hi << 8)) as i32;
        emit_movi(buf, t, lo);
        if hi != 0 {
            emit_addmi(buf, t, t, hi as i32);
        }
        return Ok(());
    }
    if let Some(idx) = lits.iter().position(|&w| w == val) {
        emit_l32r(buf, t, lit_base + idx * 4);
        return Ok(());
    }
    Err((5, format!("Xtensa literal pool missing constant 0x{val:08x}")))
}

#[inline]
fn emit_extui(buf: &mut Vec<u8>, r: u8, t: u8, shift: u32, mask_bits: u32) {
    // mask_bits in 1..=16, shift in 0..=31
    emit_u24(
        buf,
        0x040000
            | (((mask_bits - 1) & 0xF) << 20)
            | (((shift >> 4) & 1) << 16)
            | ((r as u32) << 12)
            | ((shift & 0xF) << 8)
            | ((t as u32) << 4),
    );
}

#[inline]
fn emit_slli(buf: &mut Vec<u8>, r: u8, s: u8, sa: u32) {
    if sa == 0 {
        emit_mov_rr(buf, r, s);
        return;
    }
    let sh = 32 - (sa & 31);
    emit_u24(
        buf,
        0x010000
            | (((sh >> 4) & 1) << 20)
            | ((r as u32) << 12)
            | ((s as u32) << 8)
            | ((sh & 0xF) << 4),
    );
}

#[inline]
fn emit_srli(buf: &mut Vec<u8>, r: u8, t: u8, sa: u32) {
    let sa = sa & 31;
    if sa == 0 {
        emit_mov_rr(buf, r, t);
        return;
    }
    if sa <= 15 {
        emit_u24(buf, 0x410000 | ((r as u32) << 12) | (sa << 8) | ((t as u32) << 4));
    } else {
        emit_extui(buf, r, t, sa, 32 - sa);
    }
}

#[inline]
fn emit_srai(buf: &mut Vec<u8>, r: u8, t: u8, sa: u32) {
    let sa = sa & 31;
    if sa == 0 {
        emit_mov_rr(buf, r, t);
        return;
    }
    emit_u24(
        buf,
        0x210000
            | (((sa >> 4) & 1) << 20)
            | ((r as u32) << 12)
            | ((sa & 0xF) << 8)
            | ((t as u32) << 4),
    );
}

#[inline]
fn emit_ssl(buf: &mut Vec<u8>, s: u8) {
    emit_u24(buf, 0x401000 | ((s as u32) << 8));
}

#[inline]
fn emit_ssr(buf: &mut Vec<u8>, s: u8) {
    emit_u24(buf, 0x400000 | ((s as u32) << 8));
}

#[inline]
fn emit_sll(buf: &mut Vec<u8>, r: u8, s: u8) {
    emit_u24(buf, 0xA10000 | ((r as u32) << 12) | ((s as u32) << 8));
}

#[inline]
fn emit_srl(buf: &mut Vec<u8>, r: u8, t: u8) {
    emit_u24(buf, 0x910000 | ((r as u32) << 12) | ((t as u32) << 4));
}

#[inline]
fn emit_sra(buf: &mut Vec<u8>, r: u8, t: u8) {
    emit_u24(buf, 0xB10000 | ((r as u32) << 12) | ((t as u32) << 4));
}

#[inline]
fn emit_rotr32(buf: &mut Vec<u8>, r: u8, s: u8, sa: u32) {
    let sa = sa & 31;
    if sa == 0 {
        emit_mov_rr(buf, r, s);
        return;
    }
    emit_u24(buf, 0x404000 | (((sa >> 4) & 1) << 4) | ((sa & 0xF) << 8)); // ssai sa
    emit_rrr(buf, 0x810000, r, s, s); // src r, s, s
}

#[inline]
fn emit_memw(buf: &mut Vec<u8>) {
    emit_u24(buf, 0x0020C0);
}

#[inline]
fn emit_l32i(buf: &mut Vec<u8>, t: u8, s: u8, off: i32) {
    debug_assert!(
        (0..=1020).contains(&off) && (off & 3) == 0,
        "Xtensa l32i offset {off} out of range 0..=1020"
    );
    if (0..=60).contains(&off) && (off & 3) == 0 {
        emit_u16(buf, 0x0008 | (((off >> 2) as u16) << 12) | ((s as u16) << 8) | ((t as u16) << 4));
    } else {
        emit_u24(
            buf,
            0x002002 | ((t as u32) << 4) | ((s as u32) << 8) | (((off >> 2) as u32 & 0xFF) << 16),
        );
    }
}

#[inline]
fn emit_s32i(buf: &mut Vec<u8>, t: u8, s: u8, off: i32) {
    debug_assert!(
        (0..=1020).contains(&off) && (off & 3) == 0,
        "Xtensa s32i offset {off} out of range 0..=1020"
    );
    if (0..=60).contains(&off) && (off & 3) == 0 {
        emit_u16(buf, 0x0009 | (((off >> 2) as u16) << 12) | ((s as u16) << 8) | ((t as u16) << 4));
    } else {
        emit_u24(
            buf,
            0x006002 | ((t as u32) << 4) | ((s as u32) << 8) | (((off >> 2) as u32 & 0xFF) << 16),
        );
    }
}

#[inline]
fn emit_l8ui(buf: &mut Vec<u8>, t: u8, s: u8, off: u32) {
    emit_u24(buf, 0x000002 | ((t as u32) << 4) | ((s as u32) << 8) | ((off & 0xFF) << 16));
}

#[inline]
fn emit_l16ui(buf: &mut Vec<u8>, t: u8, s: u8, off: u32) {
    emit_u24(buf, 0x001002 | ((t as u32) << 4) | ((s as u32) << 8) | (((off >> 1) & 0xFF) << 16));
}

#[inline]
fn emit_s8i(buf: &mut Vec<u8>, t: u8, s: u8, off: u32) {
    emit_u24(buf, 0x004002 | ((t as u32) << 4) | ((s as u32) << 8) | ((off & 0xFF) << 16));
}

#[inline]
fn emit_s16i(buf: &mut Vec<u8>, t: u8, s: u8, off: u32) {
    emit_u24(buf, 0x005002 | ((t as u32) << 4) | ((s as u32) << 8) | (((off >> 1) & 0xFF) << 16));
}

#[inline]
fn encode_j(rel: i32) -> u32 {
    0x000006 | (((rel as u32) & 0x3FFFF) << 6)
}

#[inline]
fn encode_bz(is_nz: bool, s: u8, rel: i32) -> u32 {
    let base = if is_nz { 0x000056u32 } else { 0x000016u32 };
    base | ((s as u32) << 8) | (((rel as u32) & 0xFFF) << 12)
}

#[inline]
fn encode_bz_n(is_nz: bool, s: u8, rel: i32) -> u16 {
    let base = if is_nz { 0x00CCu16 } else { 0x008Cu16 };
    let u = (rel as u32) & 0x3F;
    base | ((((u >> 4) & 3) as u16) << 4) | ((s as u16) << 8) | (((u & 0xF) as u16) << 12)
}

#[inline]
fn encode_bcc(subop: u32, s: u8, t: u8, rel: i32) -> u32 {
    0x000007 | (subop << 12) | ((s as u32) << 8) | ((t as u32) << 4) | (((rel as u8) as u32) << 16)
}

#[inline]
fn encode_b4(subop: u32, s: u8, r_idx: u32, rel: i32) -> u32 {
    subop | ((r_idx & 0xF) << 12) | ((s as u32) << 8) | (((rel as u8) as u32) << 16)
}

#[inline]
fn b4const_idx(v: i64) -> Option<u32> {
    match v {
        -1 => Some(0),
        1 => Some(1),
        2 => Some(2),
        3 => Some(3),
        4 => Some(4),
        5 => Some(5),
        6 => Some(6),
        7 => Some(7),
        8 => Some(8),
        10 => Some(9),
        12 => Some(10),
        16 => Some(11),
        32 => Some(12),
        64 => Some(13),
        128 => Some(14),
        256 => Some(15),
        _ => None,
    }
}

#[inline]
fn b4constu_idx(v: i64) -> Option<u32> {
    match v {
        32768 => Some(0),
        65536 => Some(1),
        2 => Some(2),
        3 => Some(3),
        4 => Some(4),
        5 => Some(5),
        6 => Some(6),
        7 => Some(7),
        8 => Some(8),
        10 => Some(9),
        12 => Some(10),
        16 => Some(11),
        32 => Some(12),
        64 => Some(13),
        128 => Some(14),
        256 => Some(15),
        _ => None,
    }
}

#[inline]
fn xt_b4_for_fused_cmp(op: u16, imm: i64) -> Option<(u32, u32, u32)> {
    // Returns (inv_b4_op, true_b4_op, r_idx) for `Cmp*(s, imm) + BrIfZero`.
    match op {
        x if x == MirOp::CmpEq as u16 => b4const_idx(imm).map(|r| (0x66, 0x26, r)),
        x if x == MirOp::CmpNe as u16 => b4const_idx(imm).map(|r| (0x26, 0x66, r)),
        x if x == MirOp::CmpLt as u16 => b4const_idx(imm).map(|r| (0xE6, 0xA6, r)),
        x if x == MirOp::CmpGe as u16 => b4const_idx(imm).map(|r| (0xA6, 0xE6, r)),
        x if x == MirOp::CmpGt as u16 && imm < i32::MAX as i64 => {
            b4const_idx(imm + 1).map(|r| (0xA6, 0xE6, r))
        }
        x if x == MirOp::CmpLe as u16 && imm < i32::MAX as i64 => {
            b4const_idx(imm + 1).map(|r| (0xE6, 0xA6, r))
        }
        x if x == MirOp::CmpLtU as u16 => b4constu_idx(imm).map(|r| (0xF6, 0xB6, r)),
        x if x == MirOp::CmpGeU as u16 => b4constu_idx(imm).map(|r| (0xB6, 0xF6, r)),
        x if x == MirOp::CmpGtU as u16 && imm >= 0 && imm < u32::MAX as i64 => {
            b4constu_idx(imm + 1).map(|r| (0xB6, 0xF6, r))
        }
        x if x == MirOp::CmpLeU as u16 && imm >= 0 && imm < u32::MAX as i64 => {
            b4constu_idx(imm + 1).map(|r| (0xF6, 0xB6, r))
        }
        _ => None,
    }
}

#[inline]
fn xt_reg_dead_after(insts: &[MirInst], after_k: usize, reg: u16) -> bool {
    for ii in &insts[(after_k + 1)..] {
        let op = ii.op;
        if op == MirOp::Nop as u16 {
            continue;
        }
        if op == MirOp::Label as u16 || op == MirOp::Jmp as u16 {
            return false;
        }
        let reads = if op == MirOp::BrIfZero as u16 || op == MirOp::Ret as u16 || op == MirOp::Arg as u16 {
            ii.lhs == reg
        } else if op == MirOp::ConstI64 as u16 || op == MirOp::Param as u16 || op == MirOp::Call as u16 || op == MirOp::Fence as u16 {
            false
        } else if op == MirOp::Copy as u16
            || op == MirOp::Neg as u16
            || op == MirOp::Load8 as u16
            || op == MirOp::Load16 as u16
            || op == MirOp::Load32 as u16
            || op == MirOp::Rotr32 as u16
        {
            ii.lhs == reg
        } else if op == MirOp::Store64 as u16 {
            ii.lhs == reg || ii.rhs == reg || ii.dst == reg
        } else {
            ii.lhs == reg || ii.rhs == reg
        };
        if reads {
            return false;
        }
        if op == MirOp::Ret as u16 || op == MirOp::Ret2 as u16 {
            return true;
        }
        if op == MirOp::BrIfZero as u16 {
            return false;
        }
        let writes = op != MirOp::Store8 as u16
            && op != MirOp::Store16 as u16
            && op != MirOp::Store32 as u16
            && op != MirOp::Store64 as u16
            && op != MirOp::Arg as u16
            && op != MirOp::Fence as u16;
        if writes && ii.dst == reg {
            return true;
        }
    }
    true
}

#[inline]
pub fn encode_call8(off18: i32) -> u32 {
    0x000025 | (((off18 as u32) & 0x3FFFF) << 6)
}

pub fn patch_xtensa_call8(code: &mut [u8], patch_pos: usize, target_off: usize) -> Result<(), String> {
    if patch_pos + 3 > code.len() {
        return Err("Xtensa call8 patch_pos out of bounds".into());
    }
    let call_base = (patch_pos + 3) & !3;
    let diff = target_off as i64 - call_base as i64;
    if (diff & 3) != 0 {
        return Err(format!("Xtensa call8 target not 4-byte aligned: diff={diff}"));
    }
    let off18 = diff >> 2;
    if !(-131_072..=131_071).contains(&off18) {
        return Err(format!("Xtensa call8 offset out of range: {off18}"));
    }
    patch_u24(code, patch_pos, encode_call8(off18 as i32));
    Ok(())
}

#[inline]
fn cmp_subop_and_swap(op: u16) -> Option<(u32, bool, u32)> {
    // Returns (branch-if-TRUE subop, swap lhs/rhs, inverted branch-if-FALSE subop)
    match op {
        x if x == MirOp::CmpEq as u16 => Some((1, false, 9)),   // beq / bne
        x if x == MirOp::CmpNe as u16 => Some((9, false, 1)),   // bne / beq
        x if x == MirOp::CmpLt as u16 => Some((2, false, 10)),  // blt / bge
        x if x == MirOp::CmpGe as u16 => Some((10, false, 2)),  // bge / blt
        x if x == MirOp::CmpGt as u16 => Some((2, true, 10)),   // blt(r,l) / bge(r,l)
        x if x == MirOp::CmpLe as u16 => Some((10, true, 2)),   // bge(r,l) / blt(r,l)
        x if x == MirOp::CmpLtU as u16 => Some((3, false, 11)), // bltu / bgeu
        x if x == MirOp::CmpGeU as u16 => Some((11, false, 3)), // bgeu / bltu
        x if x == MirOp::CmpGtU as u16 => Some((3, true, 11)),  // bltu(r,l) / bgeu(r,l)
        x if x == MirOp::CmpLeU as u16 => Some((11, true, 3)),  // bgeu(r,l) / bltu(r,l)
        _ => None,
    }
}

#[inline]
fn is_foldable_const_xtensa(insts: &[MirInst], k: usize, uses: &[u16; MCU_MAX_REGS]) -> bool {
    if k + 1 >= insts.len() {
        return false;
    }
    let cur = insts[k];
    if cur.op != MirOp::ConstI64 as u16 || (cur.dst as usize) >= MCU_MAX_REGS {
        return false;
    }
    if uses[cur.dst as usize] != 2 {
        return false;
    }
    let nxt = insts[k + 1];
    if nxt.rhs != cur.dst || nxt.lhs == cur.dst {
        return false;
    }
    match nxt.op {
        x if x == MirOp::Add as u16 => (-128..=127).contains(&cur.imm),
        x if x == MirOp::Sub as u16 => (-127..=128).contains(&cur.imm),
        x if x == MirOp::BitAnd as u16 => {
            (1..=0xFFFF).contains(&cur.imm) && ((cur.imm + 1) & cur.imm) == 0
        }
        x if x == MirOp::Shl as u16 || x == MirOp::Shr as u16 || x == MirOp::ShrU as u16 => {
            (0..=31).contains(&cur.imm)
        }
        x if x == MirOp::CmpEq as u16 || x == MirOp::CmpNe as u16 => {
            cur.imm == 0
                || (k + 2 < insts.len()
                    && is_fused_cmp_br_xtensa(insts, k + 1, uses)
                    && xt_b4_for_fused_cmp(nxt.op, cur.imm).is_some())
        }
        x if cmp_subop_and_swap(x).is_some() => {
            k + 2 < insts.len()
                && is_fused_cmp_br_xtensa(insts, k + 1, uses)
                && xt_b4_for_fused_cmp(nxt.op, cur.imm).is_some()
        }
        _ => false,
    }
}

#[inline]
fn is_fused_cmp_br_xtensa(insts: &[MirInst], k: usize, uses: &[u16; MCU_MAX_REGS]) -> bool {
    if k + 1 >= insts.len() {
        return false;
    }
    let c = insts[k];
    let n = insts[k + 1];
    n.op == MirOp::BrIfZero as u16
        && cmp_subop_and_swap(c.op).is_some()
        && n.lhs == c.dst
        && (c.dst as usize) < MCU_MAX_REGS
        && uses[c.dst as usize] == 2
}

struct XtRegAlloc {
    reg_uses: [u16; MCU_MAX_REGS],
    vreg_phys: [i8; MCU_MAX_REGS],
    vreg_spill: [i16; MCU_MAX_REGS],
    has_call: bool,
    n_spills_tracked: i32,
    frame_sz: i32,
    spill_base: i32,
    s0: u8,
    s1: u8,
}

impl XtRegAlloc {
    fn build(func: &MirFuncHeader, insts: &[MirInst]) -> Self {
        let mut reg_uses = [0u16; MCU_MAX_REGS];
        let mut reg_score = [0u32; MCU_MAX_REGS];
        let mut skip_reg = [false; MCU_MAX_REGS];
        let mut has_call = false;
        let mut loop_depth = 0u32;
        let mut loop_end = vec![usize::MAX; insts.len()];
        let mut label_idx = [usize::MAX; MAX_LABELS];

        for (k, inst) in insts.iter().enumerate() {
            if inst.op == MirOp::Call as u16 {
                has_call = true;
            }
            if inst.op == MirOp::Label as u16 && (0..MAX_LABELS as i64).contains(&inst.imm) {
                label_idx[inst.imm as usize] = k;
            } else if (inst.op == MirOp::Jmp as u16 || inst.op == MirOp::BrIfZero as u16)
                && (0..MAX_LABELS as i64).contains(&inst.imm)
            {
                let start = label_idx[inst.imm as usize];
                if start != usize::MAX && start < k {
                    loop_end[start] = k;
                }
            }
        }

        let mut add_use = |r: u16, depth: u32| {
            let idx = r as usize;
            if idx < MCU_MAX_REGS {
                reg_uses[idx] = reg_uses[idx].saturating_add(1);
                let w = if depth == 0 { 1 } else if depth == 1 { 8 } else { 32 };
                reg_score[idx] = reg_score[idx].saturating_add(w);
            }
        };

        for (k, inst) in insts.iter().enumerate() {
            if loop_end[k] != usize::MAX {
                loop_depth += 1;
            }
            let op = inst.op;
            if op == MirOp::Nop as u16 || op == MirOp::Label as u16 || op == MirOp::Jmp as u16 {
            } else if op == MirOp::ConstI64 as u16 || is_param_op(op) {
                add_use(inst.dst, loop_depth);
            } else if op == MirOp::BrIfZero as u16
                || op == MirOp::Ret as u16
                || op == MirOp::FRet32 as u16
                || op == MirOp::Arg as u16
            {
                add_use(inst.lhs, loop_depth);
            } else if op == MirOp::Copy as u16
                || op == MirOp::Neg as u16
                || op == MirOp::Load8 as u16
                || op == MirOp::Load16 as u16
                || op == MirOp::Load32 as u16
                || op == MirOp::Rotr32 as u16
                || op == MirOp::I32ToF32 as u16
                || op == MirOp::F32ToI32 as u16
                || op == MirOp::Call as u16
            {
                add_use(inst.dst, loop_depth);
                if op != MirOp::Call as u16 {
                    add_use(inst.lhs, loop_depth);
                }
            } else if op == MirOp::Store64 as u16 {
                add_use(inst.lhs, loop_depth);
                add_use(inst.rhs, loop_depth);
                add_use(inst.dst, loop_depth);
            } else if op == MirOp::Store8 as u16
                || op == MirOp::Store16 as u16
                || op == MirOp::Store32 as u16
                || op == MirOp::Ret2 as u16
            {
                add_use(inst.lhs, loop_depth);
                add_use(inst.rhs, loop_depth);
            } else if op != MirOp::Fence as u16 {
                add_use(inst.dst, loop_depth);
                add_use(inst.lhs, loop_depth);
                add_use(inst.rhs, loop_depth);
            }
            if loop_depth > 0 && loop_end.iter().any(|&e| e == k) {
                loop_depth = loop_depth.saturating_sub(1);
            }
        }

        // Skip single-use foldable constants and fused Cmp*+BrIfZero results.
        for k in 0..insts.len() {
            if is_foldable_const_xtensa(insts, k, &reg_uses)
                || is_fused_cmp_br_xtensa(insts, k, &reg_uses)
            {
                let d = insts[k].dst as usize;
                if d < MCU_MAX_REGS {
                    skip_reg[d] = true;
                }
            }
        }

        let mut vreg_phys = [-1i8; MCU_MAX_REGS];
        let mut vreg_spill = [-1i16; MCU_MAX_REGS];
        let mut used_vregs = 0usize;
        for r in 0..MCU_MAX_REGS {
            if reg_uses[r] > 0 && !skip_reg[r] {
                used_vregs += 1;
            }
        }

        let mut needs_scratch = false;
        for (k, inst) in insts.iter().enumerate() {
            let op = inst.op;
            if op == MirOp::BitClear as u16
                || op == MirOp::Load64 as u16
                || op == MirOp::Store64 as u16
                || op == MirOp::Ret2 as u16
                || (cmp_subop_and_swap(op).is_some() && !is_fused_cmp_br_xtensa(insts, k, &reg_uses))
            {
                needs_scratch = true;
                break;
            }
        }

        let mut phys_taken = [false; 16];
        // Windowed ABI: a2..a7 are incoming args (preserved across call8!).
        // Reserve a14/a15 as scratch whenever any emitted op needs a temporary register
        // so user vregs (and a0 return address) are never clobbered.
        let (s0, s1) = if has_call { (C_S0, C_S1) } else { (S0, S1) };
        let pool_max: u8 = if !has_call
            && !needs_scratch
            && used_vregs <= 14
            && (func.reg_count as usize) <= MCU_MAX_REGS
        {
            15
        } else if !has_call {
            13
        } else {
            7
        };

        // Pin entry Param 0..5 directly into a2..a7!
        for inst in insts {
            if inst.op == MirOp::Label as u16
                || inst.op == MirOp::Jmp as u16
                || inst.op == MirOp::BrIfZero as u16
                || inst.op == MirOp::Call as u16
            {
                break;
            }
            if inst.op == MirOp::Param as u16 && (0..=5).contains(&inst.imm) {
                let d = inst.dst as usize;
                let p = (2 + inst.imm) as usize;
                if d < MCU_MAX_REGS && !skip_reg[d] && vreg_phys[d] == -1 && !phys_taken[p] && p as u8 <= pool_max {
                    vreg_phys[d] = p as i8;
                    phys_taken[p] = true;
                }
            }
        }

        // Fill remaining pool registers by loop-weighted score.
        for ph in 2..=pool_max {
            if phys_taken[ph as usize] {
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
            vreg_phys[best_r] = ph as i8;
            phys_taken[ph as usize] = true;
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
        // Windowed ABI reserves [sp+0..sp+16) for caller register-spill area.
        let min_frame = if has_call { 32 } else { 16 };
        let spill_base = 16;
        let raw_frame = spill_base + n_spills * 4;
        let frame_sz = ((raw_frame.max(min_frame)) + 15) & !15;

        Self {
            reg_uses,
            vreg_phys,
            vreg_spill,
            has_call,
            n_spills_tracked,
            frame_sz,
            spill_base,
            s0,
            s1,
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
        debug_assert!(
            slot >= 0,
            "Xtensa spill_disp called on unallocated/skipped vreg {reg}"
        );
        self.spill_base + slot * 4
    }

    #[inline]
    fn resolve_read(&self, buf: &mut Vec<u8>, scratch: u8, reg: u16) -> u8 {
        let p = self.phys(reg);
        if p >= 0 {
            p as u8
        } else {
            emit_l32i(buf, scratch, SP, self.spill_disp(reg));
            scratch
        }
    }

    #[inline]
    fn load_into(&self, buf: &mut Vec<u8>, dst: u8, reg: u16) {
        let p = self.phys(reg);
        if p >= 0 {
            emit_mov_rr(buf, dst, p as u8);
        } else {
            emit_l32i(buf, dst, SP, self.spill_disp(reg));
        }
    }

    #[inline]
    fn store_from(&self, buf: &mut Vec<u8>, reg: u16, src: u8) {
        let p = self.phys(reg);
        if p >= 0 {
            emit_mov_rr(buf, p as u8, src);
        } else {
            emit_s32i(buf, src, SP, self.spill_disp(reg));
        }
    }

    #[inline]
    fn dst_reg(&self, reg: u16) -> u8 {
        let p = self.phys(reg);
        if p >= 0 { p as u8 } else { self.s0 }
    }
}

#[inline]
fn is_param_op(op: u16) -> bool {
    op == MirOp::Param as u16 || op == MirOp::FParam32 as u16
}

fn collect_literals(insts: &[MirInst], uses: &[u16; MCU_MAX_REGS]) -> Vec<u32> {
    let mut lits = Vec::new();
    for (k, inst) in insts.iter().enumerate() {
        if inst.op == MirOp::ConstI64 as u16 && !is_foldable_const_xtensa(insts, k, uses) {
            let v = inst.imm as u32;
            if !can_inline_imm(v as i32) && !lits.contains(&v) && lits.len() < MAX_LITS {
                lits.push(v);
            }
        }
    }
    lits
}

/// Check if an instruction can reach target_k with a forward 6-bit `beqz.n`/`bnez.n` (`<= 63 B`).
#[inline]
fn can_short_fwd_bz_n(insts: &[MirInst], k: usize, target_k: usize, has_spills: bool) -> bool {
    if target_k <= k || target_k - k > 20 {
        return false;
    }
    let mut est = 0u32;
    for ii in &insts[(k + 1)..target_k] {
        est += match ii.op {
            x if x == MirOp::Nop as u16 || x == MirOp::Label as u16 || is_param_op(x) => 0,
            x if x == MirOp::ConstI64 as u16 => {
                if (-32..=95).contains(&ii.imm) {
                    if has_spills { 5 } else { 2 }
                } else {
                    6
                }
            }
            x if x == MirOp::Call as u16 => 12,
            x if x >= MirOp::FAdd32 as u16 && x <= MirOp::FCmpLt32 as u16 => {
                if has_spills { 22 } else { 16 }
            }
            _ => if has_spills { 9 } else { 6 },
        };
        if est > 58 {
            return false;
        }
    }
    est <= 58
}

/// Emit a single Xtensa LX7 function (matching `k_mir_to_xtensa` byte-for-byte).
pub fn emit_function_xtensa_with_relocs(
    func: &MirFuncHeader,
    insts: &[MirInst],
) -> Result<(Vec<u8>, Vec<CallReloc>), (u32, String)> {
    if has_unsupported_64bit_on_mcu(insts) {
        return Err((
            CODEGEN_STATUS_UNSUPPORTED_64BIT_ON_MCU,
            "64-bit/float op unsupported on Xtensa LX7".into(),
        ));
    }
    for inst in insts {
        if is_unsupported_64bit_on_mcu(inst) || inst.op == MirOp::FDiv32 as u16 {
            return Err((
                CODEGEN_STATUS_UNSUPPORTED_64BIT_ON_MCU,
                "64-bit/fdiv32 op unsupported on Xtensa LX7".into(),
            ));
        }
    }

    let ra = XtRegAlloc::build(func, insts);
    let extra_spills = if (func.reg_count as usize) > MCU_MAX_REGS {
        func.reg_count as i32 - MCU_MAX_REGS as i32
    } else {
        0
    };
    let total_spills = ra.n_spills_tracked + extra_spills;
    if total_spills > 0 && ra.spill_base + (total_spills - 1) * 4 > 1020 {
        return Err((
            5,
            format!(
                "Xtensa spill offset {} exceeds l32i/s32i max 1020 B",
                ra.spill_base + (total_spills - 1) * 4
            ),
        ));
    }
    let has_spills = ra.frame_sz > if ra.has_call { 32 } else { 16 };
    let lits = collect_literals(insts, &ra.reg_uses);

    let mut out = Vec::with_capacity(insts.len() * 6 + lits.len() * 4 + 16);
    // Offset 0: `entry sp, frame_sz` (3 bytes, mandatory for Xtensa Windowed ABI)
    emit_entry(&mut out, ra.frame_sz);
    let lit_base = 8usize;
    if !lits.is_empty() {
        let after_pool = lit_base + lits.len() * 4;
        let rel = (after_pool as i32) - (out.len() as i32 + 4);
        emit_u24(&mut out, encode_j(rel)); // offset 3..6
        emit_nop_n(&mut out); // offset 6..8 -> aligns literal pool to 4-byte offset 8!
        for &w in &lits {
            emit_u32(&mut out, w);
        }
    }

    // Move entry Param 0..5 if not already pinned directly in a2..a7.
    for pass in 0..2u8 {
        for inst in insts {
            if inst.op == MirOp::Label as u16
                || inst.op == MirOp::Jmp as u16
                || inst.op == MirOp::BrIfZero as u16
                || inst.op == MirOp::Call as u16
            {
                break;
            }
            if inst.op != MirOp::Param as u16 {
                continue;
            }
            if pass == 0 && (0..=5).contains(&inst.imm) {
                let expected = (2 + inst.imm) as i8;
                if ra.phys(inst.dst) != expected {
                    ra.store_from(&mut out, inst.dst, expected as u8);
                }
            } else if pass == 1 && inst.imm >= 6 {
                let off = ra.frame_sz + (inst.imm as i32 - 6) * 4;
                if !(0..=1020).contains(&off) || (off & 3) != 0 {
                    return Err((5, format!("Xtensa stack param offset {off} exceeds 1020 B")));
                }
                let d = ra.dst_reg(inst.dst);
                emit_l32i(&mut out, d, SP, off);
                if ra.phys(inst.dst) < 0 {
                    emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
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
    // fixups: (patch_pos, label_idx, kind, reg_s, reg_t, subop)
    // kind: 0 = j, 1 = beqz, 2 = bnez, 3 = beqz.n, 4 = bnez.n, 5 = bcc
    let mut fixups: Vec<(usize, usize, u8, u8, u8, u32)> = Vec::new();
    let mut call_relocs: Vec<CallReloc> = Vec::new();
    let mut has_fimm = false;
    let mut fimm = 0i64;
    let mut k = 0usize;

    while k < insts.len() {
        let inst = insts[k];
        if !has_fimm && is_foldable_const_xtensa(insts, k, &ra.reg_uses) {
            has_fimm = true;
            fimm = inst.imm;
            k += 1;
            continue;
        }
        let use_imm = has_fimm;
        let imm_val = fimm;
        has_fimm = false;

        // Fused `Cmp* + BrIfZero` -> direct branch (`beqz`/`bnez`/`beq`/`bne`/`blt`/`bge`/`bltu`/`bgeu`)!
        if is_fused_cmp_br_xtensa(insts, k, &ra.reg_uses) {
            let br = insts[k + 1];
            let lbl = br.imm as usize;
            if use_imm
                && imm_val == 0
                && (inst.op == MirOp::CmpEq as u16 || inst.op == MirOp::CmpNe as u16)
            {
                let is_nz = inst.op == MirOp::CmpEq as u16;
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                if lbl < MAX_LABELS {
                    if label_seen[lbl] {
                        let rel = (label_pos[lbl] as i32) - (out.len() as i32 + 4);
                        if (-2048..=2047).contains(&rel) {
                            emit_u24(&mut out, encode_bz(is_nz, l, rel));
                        } else {
                            emit_u16(&mut out, encode_bz_n(!is_nz, l, 1)); // skip 3-byte j
                            let jrel = (label_pos[lbl] as i32) - (out.len() as i32 + 4);
                            emit_u24(&mut out, encode_j(jrel));
                        }
                    } else if label_inst[lbl] != u32::MAX
                        && can_short_fwd_bz_n(insts, k + 1, label_inst[lbl] as usize, has_spills)
                    {
                        let p = out.len();
                        emit_u16(&mut out, encode_bz_n(is_nz, l, 0));
                        fixups.push((p, lbl, if is_nz { 4 } else { 3 }, l, 0, 0));
                    } else {
                        let p = out.len();
                        emit_u24(&mut out, encode_bz(is_nz, l, 0));
                        fixups.push((p, lbl, if is_nz { 2 } else { 1 }, l, 0, 0));
                    }
                }
                k += 2;
                continue;
            }
            if use_imm {
                if let Some((inv_b4, true_b4, r_idx)) = xt_b4_for_fused_cmp(inst.op, imm_val) {
                    let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                    if lbl < MAX_LABELS {
                        if label_seen[lbl] {
                            let rel = (label_pos[lbl] as i32) - (out.len() as i32 + 4);
                            if (-128..=127).contains(&rel) {
                                emit_u24(&mut out, encode_b4(inv_b4, l, r_idx, rel));
                            } else {
                                emit_u24(&mut out, encode_b4(true_b4, l, r_idx, 2));
                                let jrel = (label_pos[lbl] as i32) - (out.len() as i32 + 4);
                                emit_u24(&mut out, encode_j(jrel));
                            }
                        } else if label_inst[lbl] != u32::MAX
                            && (label_inst[lbl] as usize) > k + 1
                            && (label_inst[lbl] as usize) - (k + 1) <= 10
                            && !has_spills
                        {
                            let p = out.len();
                            emit_u24(&mut out, encode_b4(inv_b4, l, r_idx, 0));
                            fixups.push((p, lbl, 6, l, r_idx as u8, inv_b4));
                        } else {
                            emit_u24(&mut out, encode_b4(true_b4, l, r_idx, 2));
                            let p = out.len();
                            emit_u24(&mut out, encode_j(0));
                            fixups.push((p, lbl, 0, 0, 0, 0));
                        }
                    }
                    k += 2;
                    continue;
                }
            }
            if let Some((_true_op, swap, inv_op)) = cmp_subop_and_swap(inst.op) {
                let mut l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                let mut r = ra.resolve_read(&mut out, ra.s1, inst.rhs);
                if swap {
                    core::mem::swap(&mut l, &mut r);
                }
                if lbl < MAX_LABELS {
                    if label_seen[lbl] {
                        let rel = (label_pos[lbl] as i32) - (out.len() as i32 + 4);
                        if (-128..=127).contains(&rel) {
                            emit_u24(&mut out, encode_bcc(inv_op, l, r, rel));
                        } else {
                        // Invert to skip over `j`: true_op rel = (pc + 3 + 3) - (pc + 4) = 2
                        emit_u24(&mut out, encode_bcc(_true_op, l, r, 2));
                        let jrel = (label_pos[lbl] as i32) - (out.len() as i32 + 4);
                        emit_u24(&mut out, encode_j(jrel));
                    }
                    } else {
                        // Conservative 6-byte slot (bcc skip + j) unless short forward guaranteed
                        if label_inst[lbl] != u32::MAX
                            && (label_inst[lbl] as usize) > k + 1
                            && (label_inst[lbl] as usize) - (k + 1) <= 10
                            && !has_spills
                        {
                            let p = out.len();
                            emit_u24(&mut out, encode_bcc(inv_op, l, r, 0));
                            fixups.push((p, lbl, 5, l, r, inv_op));
                        } else {
                            emit_u24(&mut out, encode_bcc(_true_op, l, r, 2));
                            let p = out.len();
                            emit_u24(&mut out, encode_j(0));
                            fixups.push((p, lbl, 0, 0, 0, 0));
                        }
                    }
                }
                k += 2;
                continue;
            }
        }

        match inst.op {
            x if x == MirOp::Nop as u16 => {}
            x if x == MirOp::Fence as u16 => emit_memw(&mut out),
            x if is_param_op(x) => {}
            x if x == MirOp::Arg as u16 => {
                if !(0..=5).contains(&inst.imm) {
                    return Err((3, format!("Xtensa call arg {} exceeds a10..a15", inst.imm)));
                }
                ra.load_into(&mut out, 10 + inst.imm as u8, inst.lhs);
            }
            x if x == MirOp::Call as u16 => {
                call_relocs.push(CallReloc {
                    patch_offset: out.len() as u32,
                    target_func: inst.imm as u32,
                });
                emit_u24(&mut out, encode_call8(0));
                ra.store_from(&mut out, inst.dst, 10);
            }
            x if x == MirOp::ConstI64 as u16 => {
                if k + 1 < insts.len()
                    && insts[k + 1].op == MirOp::Ret as u16
                    && insts[k + 1].lhs == inst.dst
                {
                    emit_li32(&mut out, 2, inst.imm as u32, &lits, lit_base)?;
                    emit_retw_n(&mut out);
                    k += 1;
                } else {
                    let d = ra.dst_reg(inst.dst);
                    emit_li32(&mut out, d, inst.imm as u32, &lits, lit_base)?;
                    if ra.phys(inst.dst) < 0 {
                        emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                    }
                }
            }
            x if x == MirOp::Copy as u16 => {
                if k + 1 < insts.len()
                    && insts[k + 1].op == MirOp::Ret as u16
                    && insts[k + 1].lhs == inst.dst
                {
                    ra.load_into(&mut out, 2, inst.lhs);
                    emit_retw_n(&mut out);
                    k += 1;
                } else if inst.dst != inst.lhs {
                    let pd = ra.phys(inst.dst);
                    if pd >= 0 {
                        ra.load_into(&mut out, pd as u8, inst.lhs);
                    } else {
                        let s = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                        emit_s32i(&mut out, s, SP, ra.spill_disp(inst.dst));
                    }
                }
            }
            x if x == MirOp::Add as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                if use_imm {
                    emit_addi(&mut out, d, l, imm_val as i32);
                } else {
                    let r = ra.resolve_read(&mut out, ra.s1, inst.rhs);
                    emit_add_n(&mut out, d, l, r);
                }
                if ra.phys(inst.dst) < 0 {
                    emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::Sub as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                if use_imm {
                    emit_addi(&mut out, d, l, -(imm_val as i32));
                } else {
                    let r = ra.resolve_read(&mut out, ra.s1, inst.rhs);
                    emit_rrr(&mut out, 0xC00000, d, l, r);
                }
                if ra.phys(inst.dst) < 0 {
                    emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::Mul as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                let r = ra.resolve_read(&mut out, ra.s1, inst.rhs);
                emit_rrr(&mut out, 0x820000, d, l, r);
                if ra.phys(inst.dst) < 0 {
                    emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::MulHiU as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                let r = ra.resolve_read(&mut out, ra.s1, inst.rhs);
                emit_rrr(&mut out, 0xA20000, d, l, r);
                if ra.phys(inst.dst) < 0 {
                    emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::Div as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                let r = ra.resolve_read(&mut out, ra.s1, inst.rhs);
                emit_rrr(&mut out, 0xD20000, d, l, r);
                if ra.phys(inst.dst) < 0 {
                    emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::DivU as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                let r = ra.resolve_read(&mut out, ra.s1, inst.rhs);
                emit_rrr(&mut out, 0xC20000, d, l, r);
                if ra.phys(inst.dst) < 0 {
                    emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::Rem as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                let r = ra.resolve_read(&mut out, ra.s1, inst.rhs);
                emit_rrr(&mut out, 0xF20000, d, l, r);
                if ra.phys(inst.dst) < 0 {
                    emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::RemU as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                let r = ra.resolve_read(&mut out, ra.s1, inst.rhs);
                emit_rrr(&mut out, 0xE20000, d, l, r);
                if ra.phys(inst.dst) < 0 {
                    emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::BitAnd as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                if use_imm
                    && (1..=0xFFFF).contains(&imm_val)
                    && ((imm_val + 1) & imm_val) == 0
                {
                    let mask_bits = (imm_val as u32 + 1).trailing_zeros();
                    emit_extui(&mut out, d, l, 0, mask_bits);
                } else {
                    let r = ra.resolve_read(&mut out, ra.s1, inst.rhs);
                    emit_rrr(&mut out, 0x100000, d, l, r);
                }
                if ra.phys(inst.dst) < 0 {
                    emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::BitOr as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                let r = ra.resolve_read(&mut out, ra.s1, inst.rhs);
                emit_rrr(&mut out, 0x200000, d, l, r);
                if ra.phys(inst.dst) < 0 {
                    emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::BitXor as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                let r = ra.resolve_read(&mut out, ra.s1, inst.rhs);
                emit_rrr(&mut out, 0x300000, d, l, r);
                if ra.phys(inst.dst) < 0 {
                    emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::BitClear as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                let r = ra.resolve_read(&mut out, ra.s1, inst.rhs);
                // Safe even when d == l or d == r: copy into s1 only if needed.
                if d == l {
                    emit_movi(&mut out, ra.s0, -1);
                    emit_rrr(&mut out, 0x300000, ra.s0, r, ra.s0);
                    emit_rrr(&mut out, 0x100000, d, l, ra.s0);
                } else {
                    emit_movi(&mut out, d, -1);
                    emit_rrr(&mut out, 0x300000, d, r, d);
                    emit_rrr(&mut out, 0x100000, d, l, d);
                }
                if ra.phys(inst.dst) < 0 {
                    emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::Neg as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                emit_rrr(&mut out, 0x600000, d, 0, l);
                if ra.phys(inst.dst) < 0 {
                    emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::Shl as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                if use_imm {
                    emit_slli(&mut out, d, l, imm_val as u32);
                } else {
                    let r = ra.resolve_read(&mut out, ra.s1, inst.rhs);
                    emit_ssl(&mut out, r);
                    emit_sll(&mut out, d, l);
                }
                if ra.phys(inst.dst) < 0 {
                    emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::ShrU as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                if use_imm {
                    emit_srli(&mut out, d, l, imm_val as u32);
                } else {
                    let r = ra.resolve_read(&mut out, ra.s1, inst.rhs);
                    emit_ssr(&mut out, r);
                    emit_srl(&mut out, d, l);
                }
                if ra.phys(inst.dst) < 0 {
                    emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::Shr as u16 => {
                // Recognize branchless abs `m = x >>s 31; t = x ^ m; dst = t - m` -> native `abs dst, x` (3 B vs 9 B)
                let mut emitted_abs = false;
                if use_imm && imm_val == 31 && k + 2 < insts.len() {
                    let m = inst.dst;
                    let x_reg = inst.lhs;
                    let i1 = insts[k + 1];
                    let i2 = insts[k + 2];
                    if m != x_reg
                        && i1.op == MirOp::BitXor as u16
                        && ((i1.lhs == x_reg && i1.rhs == m) || (i1.lhs == m && i1.rhs == x_reg))
                        && i1.dst != m
                        && i2.op == MirOp::Sub as u16
                        && i2.lhs == i1.dst
                        && i2.rhs == m
                        && i2.dst != m
                        && xt_reg_dead_after(insts, k + 2, m)
                        && (i2.dst == i1.dst || xt_reg_dead_after(insts, k + 2, i1.dst))
                    {
                        let d = ra.dst_reg(i2.dst);
                        let l = ra.resolve_read(&mut out, ra.s0, x_reg);
                        emit_rrr(&mut out, 0x600000, d, 1, l); // abs d, l
                        if ra.phys(i2.dst) < 0 {
                            emit_s32i(&mut out, d, SP, ra.spill_disp(i2.dst));
                        }
                        k += 2;
                        emitted_abs = true;
                    }
                }
                if !emitted_abs {
                    let d = ra.dst_reg(inst.dst);
                    let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                    if use_imm {
                        emit_srai(&mut out, d, l, imm_val as u32);
                    } else {
                        let r = ra.resolve_read(&mut out, ra.s1, inst.rhs);
                        emit_ssr(&mut out, r);
                        emit_sra(&mut out, d, l);
                    }
                    if ra.phys(inst.dst) < 0 {
                        emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                    }
                }
            }
            x if x == MirOp::Rotr32 as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                emit_rotr32(&mut out, d, l, inst.imm as u32);
                if ra.phys(inst.dst) < 0 {
                    emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                }
            }
            x if cmp_subop_and_swap(x).is_some() => {
                let (true_op, swap, _inv_op) = cmp_subop_and_swap(x).unwrap();
                let d = ra.dst_reg(inst.dst);
                let mut l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                let mut r = if use_imm && imm_val == 0 && (x == MirOp::CmpEq as u16 || x == MirOp::CmpNe as u16) {
                    255u8 // sentinel: use beqz.n/bnez.n
                } else {
                    ra.resolve_read(&mut out, ra.s1, inst.rhs)
                };
                if r == 255 {
                    let is_eq = x == MirOp::CmpEq as u16;
                    if d == l {
                        emit_movi(&mut out, ra.s1, 0);
                        emit_u16(&mut out, encode_bz_n(!is_eq, l, 0));
                        emit_movi(&mut out, ra.s1, 1);
                        emit_mov_rr(&mut out, d, ra.s1);
                    } else {
                        emit_movi(&mut out, d, 0);
                        emit_u16(&mut out, encode_bz_n(!is_eq, l, 0));
                        emit_movi(&mut out, d, 1);
                    }
                } else {
                    if swap {
                        core::mem::swap(&mut l, &mut r);
                    }
                    if d == l || d == r {
                        let tmp = if ra.s0 != l && ra.s0 != r { ra.s0 } else { ra.s1 };
                        emit_u24(&mut out, encode_bcc(true_op, l, r, 4)); // skip movi.n(2) + j(3)
                        emit_movi(&mut out, tmp, 0);
                        emit_u24(&mut out, encode_j(1)); // skip movi.n(2)
                        emit_movi(&mut out, tmp, 1);
                        emit_mov_rr(&mut out, d, tmp);
                    } else {
                        emit_movi(&mut out, d, 1);
                        emit_u24(&mut out, encode_bcc(true_op, l, r, 1)); // skip movi.n(2)
                        emit_movi(&mut out, d, 0);
                    }
                }
                if ra.phys(inst.dst) < 0 {
                    emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::Load8 as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                emit_l8ui(&mut out, d, l, 0);
                if ra.phys(inst.dst) < 0 {
                    emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::Load16 as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                emit_l16ui(&mut out, d, l, 0);
                if ra.phys(inst.dst) < 0 {
                    emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::Load32 as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                emit_l32i(&mut out, d, l, 0);
                if ra.phys(inst.dst) < 0 {
                    emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::Load64 as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                let r = ra.resolve_read(&mut out, ra.s1, inst.rhs);
                emit_rrr(&mut out, 0xB00000, ra.s0, r, l); // addx8 s0, r, l
                emit_l32i(&mut out, d, ra.s0, 0);
                if ra.phys(inst.dst) < 0 {
                    emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::Store8 as u16 => {
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                let r = ra.resolve_read(&mut out, ra.s1, inst.rhs);
                emit_s8i(&mut out, r, l, 0);
            }
            x if x == MirOp::Store16 as u16 => {
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                let r = ra.resolve_read(&mut out, ra.s1, inst.rhs);
                emit_s16i(&mut out, r, l, 0);
            }
            x if x == MirOp::Store32 as u16 => {
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                let r = ra.resolve_read(&mut out, ra.s1, inst.rhs);
                emit_s32i(&mut out, r, l, 0);
            }
            x if x == MirOp::Store64 as u16 => {
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                let r = ra.resolve_read(&mut out, ra.s1, inst.rhs);
                emit_rrr(&mut out, 0xB00000, ra.s0, r, l);
                let val_r = ra.resolve_read(&mut out, ra.s1, inst.dst);
                emit_s32i(&mut out, val_r, ra.s0, 0);
            }
            x if x == MirOp::Label as u16 => {
                let lbl = inst.imm as usize;
                if lbl < MAX_LABELS {
                    label_pos[lbl] = out.len();
                    label_seen[lbl] = true;
                }
            }
            x if x == MirOp::Jmp as u16 => {
                let lbl = inst.imm as usize;
                if lbl < MAX_LABELS {
                    if label_seen[lbl] {
                        let rel = (label_pos[lbl] as i32) - (out.len() as i32 + 4);
                        emit_u24(&mut out, encode_j(rel));
                    } else {
                        let p = out.len();
                        emit_u24(&mut out, encode_j(0));
                        fixups.push((p, lbl, 0, 0, 0, 0));
                    }
                }
            }
            x if x == MirOp::BrIfZero as u16 => {
                let lbl = inst.imm as usize;
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                if lbl < MAX_LABELS {
                    if label_seen[lbl] {
                        let rel = (label_pos[lbl] as i32) - (out.len() as i32 + 4);
                        if (-2048..=2047).contains(&rel) {
                            emit_u24(&mut out, encode_bz(false, l, rel));
                        } else {
                            emit_u16(&mut out, encode_bz_n(true, l, 1)); // skip 3-byte j
                            let jrel = (label_pos[lbl] as i32) - (out.len() as i32 + 4);
                            emit_u24(&mut out, encode_j(jrel));
                        }
                    } else if label_inst[lbl] != u32::MAX
                        && can_short_fwd_bz_n(insts, k, label_inst[lbl] as usize, has_spills)
                    {
                        let p = out.len();
                        emit_u16(&mut out, encode_bz_n(false, l, 0));
                        fixups.push((p, lbl, 3, l, 0, 0));
                    } else {
                        let p = out.len();
                        emit_u24(&mut out, encode_bz(false, l, 0));
                        fixups.push((p, lbl, 1, l, 0, 0));
                    }
                }
            }
            x if x == MirOp::FAdd32 as u16
                || x == MirOp::FSub32 as u16
                || x == MirOp::FMul32 as u16 =>
            {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                let r = ra.resolve_read(&mut out, ra.s1, inst.rhs);
                emit_u24(&mut out, 0xFA0050 | ((l as u32) << 8)); // wfr f0, l
                emit_u24(&mut out, 0xFA1050 | ((r as u32) << 8)); // wfr f1, r
                let fp_op = if x == MirOp::FAdd32 as u16 {
                    0x0A0010 // add.s f0, f0, f1
                } else if x == MirOp::FSub32 as u16 {
                    0x1A0010 // sub.s f0, f0, f1
                } else {
                    0x2A0010 // mul.s f0, f0, f1
                };
                emit_u24(&mut out, fp_op);
                emit_u24(&mut out, 0xFA0040 | ((d as u32) << 12)); // rfr d, f0
                if ra.phys(inst.dst) < 0 {
                    emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::I32ToF32 as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                emit_u24(&mut out, 0xCA0000 | ((l as u32) << 8));  // float.s f0, l, 0
                emit_u24(&mut out, 0xFA0040 | ((d as u32) << 12)); // rfr d, f0
                if ra.phys(inst.dst) < 0 {
                    emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::F32ToI32 as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                emit_u24(&mut out, 0xFA0050 | ((l as u32) << 8));  // wfr f0, l
                emit_u24(&mut out, 0x9A0000 | ((d as u32) << 12)); // trunc.s d, f0, 0
                if ra.phys(inst.dst) < 0 {
                    emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::FCmpLt32 as u16 => {
                let d = ra.dst_reg(inst.dst);
                let l = ra.resolve_read(&mut out, ra.s0, inst.lhs);
                let r = ra.resolve_read(&mut out, ra.s1, inst.rhs);
                emit_u24(&mut out, 0xFA0050 | ((l as u32) << 8)); // wfr f0, l
                emit_u24(&mut out, 0xFA1050 | ((r as u32) << 8)); // wfr f1, r
                emit_u24(&mut out, 0x4B0010);                     // olt.s b0, f0, f1
                emit_movi(&mut out, d, 0);                        // 2 B (movi.n)
                emit_u24(&mut out, 0x010076);                     // bf b0, +1 (skip 2-byte movi.n)
                emit_movi(&mut out, d, 1);                        // 2 B (movi.n)
                if ra.phys(inst.dst) < 0 {
                    emit_s32i(&mut out, d, SP, ra.spill_disp(inst.dst));
                }
            }
            x if x == MirOp::Ret as u16 || x == MirOp::FRet32 as u16 => {
                ra.load_into(&mut out, 2, inst.lhs);
                emit_retw_n(&mut out);
            }
            x if x == MirOp::Ret2 as u16 => {
                let pl = ra.phys(inst.lhs);
                let pr = ra.phys(inst.rhs);
                if pr == 2 && pl == 3 {
                    emit_mov_rr(&mut out, ra.s0, 2);
                    emit_mov_rr(&mut out, 2, 3);
                    emit_mov_rr(&mut out, 3, ra.s0);
                } else if pr == 2 {
                    ra.load_into(&mut out, 3, inst.rhs);
                    ra.load_into(&mut out, 2, inst.lhs);
                } else {
                    ra.load_into(&mut out, 2, inst.lhs);
                    ra.load_into(&mut out, 3, inst.rhs);
                }
                emit_retw_n(&mut out);
            }
            other => return Err((6, format!("unsupported MIR op {other} on Xtensa LX7"))),
        }
        k += 1;
    }

    for (p, lbl, kind, s, t, subop) in fixups {
        let target = label_pos[lbl] as i32;
        let rel = target - (p as i32 + 4);
        match kind {
            0 => patch_u24(&mut out, p, encode_j(rel)),
            1 => {
                if !(-2048..=2047).contains(&rel) {
                    return Err((5, format!("Xtensa beqz offset out of range: {rel}")));
                }
                patch_u24(&mut out, p, encode_bz(false, s, rel));
            }
            2 => {
                if !(-2048..=2047).contains(&rel) {
                    return Err((5, format!("Xtensa bnez offset out of range: {rel}")));
                }
                patch_u24(&mut out, p, encode_bz(true, s, rel));
            }
            3 => {
                if !(0..=63).contains(&rel) {
                    return Err((5, format!("Xtensa beqz.n offset out of range: {rel}")));
                }
                let hw = encode_bz_n(false, s, rel).to_le_bytes();
                out[p] = hw[0];
                out[p + 1] = hw[1];
            }
            4 => {
                if !(0..=63).contains(&rel) {
                    return Err((5, format!("Xtensa bnez.n offset out of range: {rel}")));
                }
                let hw = encode_bz_n(true, s, rel).to_le_bytes();
                out[p] = hw[0];
                out[p + 1] = hw[1];
            }
            5 => {
                if !(-128..=127).contains(&rel) {
                    return Err((5, format!("Xtensa bcc offset out of range: {rel}")));
                }
                patch_u24(&mut out, p, encode_bcc(subop, s, t, rel));
            }
            6 => {
                if !(-128..=127).contains(&rel) {
                    return Err((5, format!("Xtensa b4const offset out of range: {rel}")));
                }
                patch_u24(&mut out, p, encode_b4(subop, s, t as u32, rel));
            }
            _ => return Err((5, "invalid Xtensa fixup kind".into())),
        }
    }

    Ok((out, call_relocs))
}
