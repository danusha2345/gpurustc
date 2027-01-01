//! x86-64 machine-code emitter (Win64 & System V ABI), COFF/ELF64 object
//! writers, and in-memory JIT executor.
//!
//! The `emit_function_x86_64` instruction stream matches `k_mir_to_x86_64` in
//! `cuda/gpurustc_kernels.cu` byte-for-byte so GPU-compiled functions can be
//! cross-checked directly against this CPU oracle.

pub mod aarch64;
pub mod elf32;
pub mod emu_mcu;
pub mod opt;
pub mod riscv32;
pub mod thumbv7m;
pub mod xtensa;

pub use elf32::{write_elf32_object, write_object_file};
pub use opt::{
    finalize_x86_64_vreg_opt, optimize_mir_module, optimize_mir_module_for_abi,
    optimize_mir_module_with_level, strip_64bit_norm_for_mcu, strip_64bit_norm_for_mcu_abi,
    strip_64bit_norm_for_mcu_target,
};

use gpurustc_ir::{
    CallReloc, CodegenFuncMeta, CodegenResult, MirFuncHeader, MirInst, MirModule, MirOp, TargetAbi,
};

/// Maximum label count per function (matches CUDA kernel).
pub const MAX_LABELS: usize = 64;
/// Maximum jump fixups per function (matches CUDA kernel).
pub const MAX_FIXUPS: usize = 128;
/// Maximum virtual registers tracked for physical register allocation (matches CUDA kernel).
const MAX_TRACKED_REGS: usize = 256;

#[inline]
fn emit_push(buf: &mut Vec<u8>, reg: u8) {
    if reg < 8 {
        buf.push(0x50 + reg);
    } else {
        buf.extend_from_slice(&[0x41, 0x50 + (reg & 7)]);
    }
}

#[inline]
fn emit_pop(buf: &mut Vec<u8>, reg: u8) {
    if reg < 8 {
        buf.push(0x58 + reg);
    } else {
        buf.extend_from_slice(&[0x41, 0x58 + (reg & 7)]);
    }
}

#[inline]
fn emit_alu_rr(buf: &mut Vec<u8>, op_mr: u8, dst: u8, src: u8) {
    let rex = 0x48 | (((src >> 3) & 1) << 2) | ((dst >> 3) & 1);
    let modrm = 0xC0 | ((src & 7) << 3) | (dst & 7);
    buf.extend_from_slice(&[rex, op_mr, modrm]);
}

#[inline]
fn emit_alu_imm(buf: &mut Vec<u8>, reg: u8, mut ext: u8, mut imm: i32) {
    // `sub reg, 128` (7 B) == `add reg, -128` (4 B) in two's complement!
    if ext == 5 && imm == 128 {
        ext = 0;
        imm = -128;
    }
    let rex = 0x48 | ((reg >> 3) & 1);
    let modrm = 0xC0 | (ext << 3) | (reg & 7);
    if (-128..=127).contains(&imm) {
        buf.extend_from_slice(&[rex, 0x83, modrm, (imm as i8) as u8]);
    } else {
        buf.extend_from_slice(&[rex, 0x81, modrm]);
        buf.extend_from_slice(&imm.to_le_bytes());
    }
}

#[inline]
fn emit_shift_imm(buf: &mut Vec<u8>, reg: u8, ext_base: u8, imm: u8) {
    let rex = 0x48 | ((reg >> 3) & 1);
    let modrm = ext_base | (reg & 7);
    if imm == 1 {
        buf.extend_from_slice(&[rex, 0xD1, modrm]);
    } else {
        buf.extend_from_slice(&[rex, 0xC1, modrm, imm]);
    }
}

#[inline]
fn emit_imul_imm(buf: &mut Vec<u8>, dst: u8, src: u8, imm: i32) {
    let rex = 0x48 | (((dst >> 3) & 1) << 2) | ((src >> 3) & 1);
    let modrm = 0xC0 | ((dst & 7) << 3) | (src & 7);
    if (-128..=127).contains(&imm) {
        buf.extend_from_slice(&[rex, 0x6B, modrm, (imm as i8) as u8]);
    } else {
        buf.extend_from_slice(&[rex, 0x69, modrm]);
        buf.extend_from_slice(&imm.to_le_bytes());
    }
}

#[inline]
fn emit_mov_rr(buf: &mut Vec<u8>, dst: u8, src: u8) {
    emit_alu_rr(buf, 0x89, dst, src);
}

#[inline]
fn emit_mov32_rr(buf: &mut Vec<u8>, dst: u8, src: u8) {
    if dst == src {
        return;
    }
    let rex = (((src >> 3) & 1) << 2) | ((dst >> 3) & 1);
    if rex != 0 {
        buf.push(0x40 | rex);
    }
    buf.extend_from_slice(&[0x89, 0xC0 | ((src & 7) << 3) | (dst & 7)]);
}

/// Emit `movzx dst32, src8` (zero-extends low 8 bits to 64-bit `dst`).
#[inline]
fn emit_zext8_rr(buf: &mut Vec<u8>, dst: u8, src: u8) {
    let rex = (((dst >> 3) & 1) << 2) | ((src >> 3) & 1);
    if rex != 0 || (4..=7).contains(&src) {
        buf.push(0x40 | rex);
    }
    buf.extend_from_slice(&[0x0F, 0xB6, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
}

/// Emit `movzx dst32, src16` (zero-extends low 16 bits to 64-bit `dst`).
#[inline]
fn emit_zext16_rr(buf: &mut Vec<u8>, dst: u8, src: u8) {
    let rex = (((dst >> 3) & 1) << 2) | ((src >> 3) & 1);
    if rex != 0 {
        buf.push(0x40 | rex);
    }
    buf.extend_from_slice(&[0x0F, 0xB7, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
}

/// Emit `mov dst32, src32` unconditionally (even when `dst == src`), clearing
/// bits `32..63` of `dst` in hardware (implements `x & 0xFFFF_FFFF`).
#[inline]
fn emit_zext32_rr(buf: &mut Vec<u8>, dst: u8, src: u8) {
    let rex = (((src >> 3) & 1) << 2) | ((dst >> 3) & 1);
    if rex != 0 {
        buf.push(0x40 | rex);
    }
    buf.extend_from_slice(&[0x89, 0xC0 | ((src & 7) << 3) | (dst & 7)]);
}

/// Emit `mov dst, [base + index*8]` (op=0x8B) or `mov [base + index*8], dst` (op=0x89).
/// Caller ensures `index != 4` (never `rsp`). Handles `base & 7 == 5` (`rbp`/`r13`).
#[inline]
fn emit_mem64_sib8(buf: &mut Vec<u8>, op: u8, reg: u8, base: u8, index: u8) {
    let rex = 0x48 | (((reg >> 3) & 1) << 2) | (((index >> 3) & 1) << 1) | ((base >> 3) & 1);
    let sib = 0xC0 | ((index & 7) << 3) | (base & 7);
    if (base & 7) == 5 {
        let modrm = 0x44 | ((reg & 7) << 3);
        buf.extend_from_slice(&[rex, op, modrm, sib, 0x00]);
    } else {
        let modrm = 0x04 | ((reg & 7) << 3);
        buf.extend_from_slice(&[rex, op, modrm, sib]);
    }
}

#[inline]
fn emit_ror32_imm(buf: &mut Vec<u8>, reg: u8, imm: u8) {
    let sh = imm & 31;
    if sh == 0 {
        // Zero-extend upper 32 bits even for a 0-bit rotate.
        if reg >= 8 {
            buf.push(0x45);
        }
        let r = reg & 7;
        buf.extend_from_slice(&[0x89, 0xC0 | (r << 3) | r]);
        return;
    }
    if reg >= 8 {
        buf.push(0x41);
    }
    let modrm = 0xC8 | (reg & 7);
    if sh == 1 {
        buf.extend_from_slice(&[0xD1, modrm]);
    } else {
        buf.extend_from_slice(&[0xC1, modrm, sh]);
    }
}

/// Emit `lea dst, [base + index]` (64-bit), handling `r13` (`base&7==5`) and `rsp` (`index==4`).
#[inline]
fn emit_lea_rr(buf: &mut Vec<u8>, dst: u8, mut base: u8, mut index: u8) {
    if index == 4 || ((base & 7) == 5 && (index & 7) != 5) {
        core::mem::swap(&mut base, &mut index);
    }
    let rex = 0x48 | (((dst >> 3) & 1) << 2) | (((index >> 3) & 1) << 1) | ((base >> 3) & 1);
    let sib = ((index & 7) << 3) | (base & 7);
    if (base & 7) == 5 {
        let modrm = 0x44 | ((dst & 7) << 3);
        buf.extend_from_slice(&[rex, 0x8D, modrm, sib, 0x00]);
    } else {
        let modrm = 0x04 | ((dst & 7) << 3);
        buf.extend_from_slice(&[rex, 0x8D, modrm, sib]);
    }
}

/// Emit `lea dst, [base + disp]` (64-bit), handling `r12` (`base&7==4`) SIB `0x24`.
#[inline]
fn emit_lea_ri(buf: &mut Vec<u8>, dst: u8, base: u8, disp: i32) {
    let rex = 0x48 | (((dst >> 3) & 1) << 2) | ((base >> 3) & 1);
    let need_sib = (base & 7) == 4;
    if (-128..=127).contains(&disp) {
        let modrm = 0x40 | ((dst & 7) << 3) | (base & 7);
        if need_sib {
            buf.extend_from_slice(&[rex, 0x8D, modrm, 0x24, (disp as i8) as u8]);
        } else {
            buf.extend_from_slice(&[rex, 0x8D, modrm, (disp as i8) as u8]);
        }
    } else {
        let modrm = 0x80 | ((dst & 7) << 3) | (base & 7);
        if need_sib {
            buf.extend_from_slice(&[rex, 0x8D, modrm, 0x24]);
        } else {
            buf.extend_from_slice(&[rex, 0x8D, modrm]);
        }
        buf.extend_from_slice(&disp.to_le_bytes());
    }
}

/// Emit `lea dst, [src + src * (1 << scale_bits)]` for `*3` (1), `*5` (2), `*9` (3).
#[inline]
fn emit_lea_scale_self(buf: &mut Vec<u8>, dst: u8, src: u8, scale_bits: u8) {
    let rex = 0x48 | (((dst >> 3) & 1) << 2) | (((src >> 3) & 1) << 1) | ((src >> 3) & 1);
    let sib = (scale_bits << 6) | ((src & 7) << 3) | (src & 7);
    if (src & 7) == 5 {
        let modrm = 0x44 | ((dst & 7) << 3);
        buf.extend_from_slice(&[rex, 0x8D, modrm, sib, 0x00]);
    } else {
        let modrm = 0x04 | ((dst & 7) << 3);
        buf.extend_from_slice(&[rex, 0x8D, modrm, sib]);
    }
}

#[inline]
fn emit_rbp_mem(buf: &mut Vec<u8>, op: u8, reg: u8, disp: i32) {
    let rex = 0x48 | (((reg >> 3) & 1) << 2);
    if (-128..=127).contains(&disp) {
        let modrm = 0x45 | ((reg & 7) << 3);
        buf.extend_from_slice(&[rex, op, modrm, (disp as i8) as u8]);
    } else {
        let modrm = 0x85 | ((reg & 7) << 3);
        buf.extend_from_slice(&[rex, op, modrm]);
        buf.extend_from_slice(&disp.to_le_bytes());
    }
}

#[inline]
fn emit_imul_rr(buf: &mut Vec<u8>, dst: u8, src: u8) {
    let rex = 0x48 | (((dst >> 3) & 1) << 2) | ((src >> 3) & 1);
    let modrm = 0xC0 | ((dst & 7) << 3) | (src & 7);
    buf.extend_from_slice(&[rex, 0x0F, 0xAF, modrm]);
}

#[inline]
fn emit_imul_rm_rbp(buf: &mut Vec<u8>, dst: u8, disp: i32) {
    let rex = 0x48 | (((dst >> 3) & 1) << 2);
    if (-128..=127).contains(&disp) {
        let modrm = 0x45 | ((dst & 7) << 3);
        buf.extend_from_slice(&[rex, 0x0F, 0xAF, modrm, (disp as i8) as u8]);
    } else {
        let modrm = 0x85 | ((dst & 7) << 3);
        buf.extend_from_slice(&[rex, 0x0F, 0xAF, modrm]);
        buf.extend_from_slice(&disp.to_le_bytes());
    }
}

#[inline]
fn emit_mov_imm64_reg(buf: &mut Vec<u8>, dst: u8, imm: i64) {
    if imm == 0 {
        if dst < 8 {
            buf.extend_from_slice(&[0x31, 0xC0 | (dst << 3) | dst]);
        } else {
            let d = dst & 7;
            buf.extend_from_slice(&[0x45, 0x31, 0xC0 | (d << 3) | d]);
        }
    } else if imm > 0 && imm <= 0xFFFF_FFFF {
        if dst < 8 {
            buf.push(0xB8 + dst);
        } else {
            buf.extend_from_slice(&[0x41, 0xB8 + (dst & 7)]);
        }
        buf.extend_from_slice(&(imm as u32).to_le_bytes());
    } else if (-0x8000_0000..0).contains(&imm) {
        let rex = 0x48 | ((dst >> 3) & 1);
        buf.extend_from_slice(&[rex, 0xC7, 0xC0 | (dst & 7)]);
        buf.extend_from_slice(&(imm as i32).to_le_bytes());
    } else {
        let rex = 0x48 | ((dst >> 3) & 1);
        buf.extend_from_slice(&[rex, 0xB8 + (dst & 7)]);
        buf.extend_from_slice(&imm.to_le_bytes());
    }
}

#[inline]
fn is_foldable_const(insts: &[MirInst], k: usize, reg_uses: &[u16; MAX_TRACKED_REGS]) -> bool {
    if k + 1 >= insts.len() {
        return false;
    }
    let cur = insts[k];
    if cur.op != MirOp::ConstI64 as u16 {
        return false;
    }
    let c = cur.dst;
    if (c as usize) >= MAX_TRACKED_REGS || reg_uses[c as usize] != 2 {
        return false;
    }
    let nxt = insts[k + 1];
    if nxt.rhs != c || nxt.lhs == c {
        return false;
    }
    match nxt.op {
        3 | 4 | 5 | 9 | 10 | 14..=19 | 46..=49 => (-0x8000_0000..=0x7FFF_FFFF).contains(&cur.imm),
        8 => (-0x8000_0000..=0x7FFF_FFFF).contains(&cur.imm) || cur.imm == 0xFFFF_FFFF,
        11 | 12 | 40 => (0..=63).contains(&cur.imm),
        _ => false,
    }
}

#[inline]
fn is_fused_cmp_br_x86(insts: &[MirInst], k: usize, reg_uses: &[u16; MAX_TRACKED_REGS]) -> bool {
    if k + 1 >= insts.len() {
        return false;
    }
    let cur = insts[k];
    let is_cmp = (cur.op >= MirOp::CmpEq as u16 && cur.op <= MirOp::CmpGe as u16)
        || (cur.op >= MirOp::CmpLtU as u16 && cur.op <= MirOp::CmpGeU as u16);
    if !is_cmp {
        return false;
    }
    let d = cur.dst;
    if (d as usize) >= MAX_TRACKED_REGS || reg_uses[d as usize] != 2 {
        return false;
    }
    let nxt = insts[k + 1];
    nxt.op == MirOp::BrIfZero as u16 && nxt.lhs == d
}

#[inline]
fn can_short_fwd_x86(insts: &[MirInst], from_k: usize, lbl: usize) -> bool {
    if lbl >= MAX_LABELS {
        return false;
    }
    let lim = insts.len().min(from_k + 7);
    for j in (from_k + 1)..lim {
        let op = insts[j].op;
        if op == MirOp::Label as u16 && insts[j].imm == lbl as i64 {
            return true;
        }
        if matches!(op, 6 | 7 | 26 | 27 | 28 | 33..=39 | 44 | 45 | 50) {
            return false;
        }
    }
    false
}

#[inline]
fn can_elide_spill_store(
    insts: &[MirInst],
    k: usize,
    dst: u16,
    reg_uses: &[u16; MAX_TRACKED_REGS],
) -> bool {
    if (dst as usize) >= MAX_TRACKED_REGS || reg_uses[dst as usize] != 2 {
        return false;
    }
    let mut nk = k + 1;
    if nk < insts.len() && is_foldable_const(insts, nk, reg_uses) {
        nk += 1;
    }
    if nk >= insts.len() {
        return false;
    }
    let nxt = insts[nk];
    if nxt.lhs == dst {
        matches!(nxt.op, 2..=19 | 22 | 23 | 27..=43)
    } else if nxt.rhs == dst && nk == k + 1 {
        matches!(nxt.op, 3 | 5 | 8 | 9 | 10)
    } else {
        false
    }
}

struct RegAlloc {
    reg_uses: [u16; MAX_TRACKED_REGS],
    vreg_phys: [i8; MAX_TRACKED_REGS],
    vreg_spill: [i16; MAX_TRACKED_REGS],
    saved_regs: [u8; 8],
    n_saved: usize,
    n_spills_tracked: i32,
    sub_rsp: i32,
    omit_fp: bool,
}

impl RegAlloc {
    fn build(func: &MirFuncHeader, insts: &[MirInst], abi: TargetAbi) -> Self {
        let mut reg_uses = [0u16; MAX_TRACKED_REGS];
        let mut reg_score = [0u32; MAX_TRACKED_REGS];
        let mut has_call = false;
        let mut has_div = false;
        let mut uses_rcx = false;
        let mut entry_params_prefix = true;
        let mut seen_non_param = false;
        let mut max_param: i64 = -1;

        // Detect loop back-edges (Jmp or BrIfZero to an already-seen Label) to weight inner-loop regs higher.
        let mut label_idx = [u32::MAX; MAX_LABELS];
        let mut loops = [(0usize, 0usize); 16];
        let mut n_loops = 0usize;
        for (k, inst) in insts.iter().enumerate() {
            if inst.op == MirOp::Label as u16 {
                let id = inst.imm as usize;
                if id < MAX_LABELS {
                    label_idx[id] = k as u32;
                }
            } else if inst.op == MirOp::Jmp as u16 || inst.op == MirOp::BrIfZero as u16 {
                let id = inst.imm as usize;
                if id < MAX_LABELS && label_idx[id] != u32::MAX && (label_idx[id] as usize) < k && n_loops < 16 {
                    loops[n_loops] = (label_idx[id] as usize, k);
                    n_loops += 1;
                }
            }
        }

        let bump = |uses: &mut [u16; MAX_TRACKED_REGS], scores: &mut [u32; MAX_TRACKED_REGS], r: u16, w: u32| {
            let idx = r as usize;
            if idx < MAX_TRACKED_REGS {
                uses[idx] = uses[idx].saturating_add(1);
                scores[idx] = scores[idx].saturating_add(w);
            }
        };

        for (k, inst) in insts.iter().enumerate() {
            if inst.op == MirOp::Param as u16 {
                if seen_non_param {
                    entry_params_prefix = false;
                }
            } else if inst.op != MirOp::Nop as u16 {
                seen_non_param = true;
            }
            match inst.op {
                6 | 7 | 44 | 45 => {
                    has_div = true;
                    uses_rcx = true;
                }
                27 | 28 | 30 | 32 | 33..=36 | 39 | 43 => {
                    uses_rcx = true;
                }
                _ => {}
            }
            let mut w: u32 = 1;
            for l in 0..n_loops {
                if k >= loops[l].0 && k <= loops[l].1 && w < 64 {
                    w *= 8;
                }
            }
            match inst.op {
                0 | 20 | 21 => {}
                1 => bump(&mut reg_uses, &mut reg_score, inst.dst, w),
                2 | 13 | 29 | 31 | 37 | 38 | 41 | 42 => {
                    bump(&mut reg_uses, &mut reg_score, inst.dst, w);
                    bump(&mut reg_uses, &mut reg_score, inst.lhs, w);
                }
                30 | 32 | 43 => {
                    bump(&mut reg_uses, &mut reg_score, inst.lhs, w);
                    bump(&mut reg_uses, &mut reg_score, inst.rhs, w);
                }
                3..=12 | 14..=19 | 27 | 28 | 33..=36 | 39 | 40 | 44..=49 => {
                    bump(&mut reg_uses, &mut reg_score, inst.dst, w);
                    bump(&mut reg_uses, &mut reg_score, inst.lhs, w);
                    bump(&mut reg_uses, &mut reg_score, inst.rhs, w);
                }
                22 | 23 => bump(&mut reg_uses, &mut reg_score, inst.lhs, w),
                24 => {
                    if inst.imm > max_param {
                        max_param = inst.imm;
                    }
                    bump(&mut reg_uses, &mut reg_score, inst.dst, w);
                }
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

        // Skip single-use foldable constants and fused Cmp*+BrIfZero temps so they
        // never steal physical registers or trigger spill frames!
        let mut skip_reg = [false; MAX_TRACKED_REGS];
        for k in 0..insts.len() {
            if is_foldable_const(insts, k, &reg_uses) || is_fused_cmp_br_x86(insts, k, &reg_uses) {
                skip_reg[insts[k].dst as usize] = true;
            }
            // Variable shifts (not fed by a folded immediate) use CL (`rcx`).
            if matches!(insts[k].op, 11 | 12 | 40)
                && !(k > 0 && is_foldable_const(insts, k - 1, &reg_uses))
            {
                uses_rcx = true;
            }
        }

        let mut vreg_phys = [-1i8; MAX_TRACKED_REGS];
        let mut vreg_spill = [-1i16; MAX_TRACKED_REGS];
        let mut phys_taken = [false; 16];
        let mut param_abi_blocked = [false; 16];
        let mut saved_regs = [0u8; 8];
        let mut n_saved = 0usize;

        let abi_param_reg = |abi: TargetAbi, idx: i64| -> Option<u8> {
            match (abi, idx) {
                (TargetAbi::Win64, 0) => Some(1), // rcx
                (TargetAbi::Win64, 1) => Some(2), // rdx
                (TargetAbi::Win64, 2) => Some(8), // r8
                (TargetAbi::Win64, 3) => Some(9), // r9
                (TargetAbi::SysV, 0) => Some(7),  // rdi
                (TargetAbi::SysV, 1) => Some(6),  // rsi
                (TargetAbi::SysV, 2) => Some(2),  // rdx
                (TargetAbi::SysV, 3) => Some(1),  // rcx
                _ => None,
            }
        };

        // In leaf functions whose Params are all at entry, keep incoming Params in their
        // native ABI registers in-place (zero entry moves!) whenever the reg isn't clobbered.
        if !has_call && entry_params_prefix {
            for inst in insts {
                if inst.op == MirOp::Nop as u16 {
                    continue;
                }
                if inst.op != MirOp::Param as u16 {
                    break;
                }
                if let Some(p) = abi_param_reg(abi, inst.imm) {
                    let can_use = (p != 1 || !uses_rcx) && (p != 2 || !has_div);
                    let d = inst.dst as usize;
                    if can_use
                        && d < MAX_TRACKED_REGS
                        && !skip_reg[d]
                        && vreg_phys[d] == -1
                        && !phys_taken[p as usize]
                    {
                        vreg_phys[d] = p as i8;
                        phys_taken[p as usize] = true;
                    } else {
                        param_abi_blocked[p as usize] = true;
                    }
                }
            }
        } else if !has_call {
            for i in 0..=max_param.min(3) {
                if let Some(p) = abi_param_reg(abi, i) {
                    param_abi_blocked[p as usize] = true;
                }
            }
        }

        // Physical register pool (up to 14 allocatable GPRs in leaf functions!):
        // - Leaf functions (!has_call) allocate caller-saved regs first (0 prologue/epilogue cost),
        //   then callee-saved regs (rbx, r12..r15, and rsi/rdi on Win64), plus rbp (reg 5) when
        //   doing so eliminates the final spill so omit_fp stays true.
        // - Non-leaf functions use only callee-saved regs so values survive MirOp::Call untouched.
        let mut used_vregs = 0usize;
        let mut already_assigned = 0usize;
        for r in 0..MAX_TRACKED_REGS {
            if reg_uses[r] > 0 && !skip_reg[r] {
                used_vregs += 1;
            }
            if vreg_phys[r] >= 0 {
                already_assigned += 1;
            }
        }
        let mut pool = [0u8; 15];
        let mut pool_len = 0usize;
        let mut push_pool = |r: u8| {
            if !phys_taken[r as usize] && !param_abi_blocked[r as usize] {
                pool[pool_len] = r;
                pool_len += 1;
            }
        };
        if !has_call {
            push_pool(10); // r10
            push_pool(11); // r11
            push_pool(8);  // r8
            push_pool(9);  // r9
            if !has_div {
                push_pool(2); // rdx
            }
            if !uses_rcx {
                push_pool(1); // rcx
            }
            if abi == TargetAbi::SysV {
                push_pool(7); // rdi
                push_pool(6); // rsi
            }
        }
        push_pool(3);  // rbx
        push_pool(12); // r12
        push_pool(13); // r13
        push_pool(14); // r14
        push_pool(15); // r15
        if abi == TargetAbi::Win64 {
            push_pool(6); // rsi
            push_pool(7); // rdi
        }
        drop(push_pool);
        if !has_call
            && (func.reg_count as usize) <= MAX_TRACKED_REGS
            && used_vregs == already_assigned + pool_len + 1
            && !phys_taken[5]
            && !param_abi_blocked[5]
        {
            pool[pool_len] = 5; // rbp (safe because omit_fp becomes true with 0 spills!)
            pool_len += 1;
        }

        for &phys in &pool[..pool_len] {
            let mut best_r: usize = MAX_TRACKED_REGS;
            let mut best_s: u32 = 0;
            for r in 0..MAX_TRACKED_REGS {
                if vreg_phys[r] == -1 && !skip_reg[r] && reg_score[r] > best_s {
                    best_s = reg_score[r];
                    best_r = r;
                }
            }
            if best_r == MAX_TRACKED_REGS {
                break;
            }
            vreg_phys[best_r] = phys as i8;
            phys_taken[phys as usize] = true;
            if phys == 3
                || phys == 5
                || phys >= 12
                || (abi == TargetAbi::Win64 && (phys == 6 || phys == 7))
            {
                saved_regs[n_saved] = phys;
                n_saved += 1;
            }
        }

        let mut n_spills_tracked: i32 = 0;
        for r in 0..MAX_TRACKED_REGS {
            if vreg_phys[r] == -1 && reg_uses[r] > 0 && !skip_reg[r] {
                vreg_spill[r] = n_spills_tracked as i16;
                n_spills_tracked += 1;
            }
        }

        let extra_spills = if (func.reg_count as usize) > MAX_TRACKED_REGS {
            (func.reg_count as i32) - (MAX_TRACKED_REGS as i32)
        } else {
            0
        };
        let n_spills = n_spills_tracked + extra_spills;
        let omit_fp = !has_call && n_spills == 0;
        let sub_rsp = if omit_fp {
            0
        } else {
            let total_needed = ((n_saved as i32) + n_spills) * 8;
            let total_aligned = (total_needed + 15) & !15;
            total_aligned - (n_saved as i32) * 8
        };

        Self {
            reg_uses,
            vreg_phys,
            vreg_spill,
            saved_regs,
            n_saved,
            n_spills_tracked,
            sub_rsp,
            omit_fp,
        }
    }

    #[inline]
    fn phys(&self, reg: u16) -> i8 {
        let idx = reg as usize;
        if idx < MAX_TRACKED_REGS {
            self.vreg_phys[idx]
        } else {
            -1
        }
    }

    #[inline]
    fn spill_disp(&self, reg: u16) -> i32 {
        let idx = reg as usize;
        let slot = if idx < MAX_TRACKED_REGS {
            self.vreg_spill[idx] as i32
        } else {
            self.n_spills_tracked + (reg as i32 - MAX_TRACKED_REGS as i32)
        };
        -((self.n_saved as i32 + slot + 1) * 8)
    }

    #[inline]
    fn emit_load(&self, buf: &mut Vec<u8>, dst_phys: u8, vreg: u16, rax_vreg: &mut i32) {
        if dst_phys == 0 && *rax_vreg == vreg as i32 {
            return;
        }
        let p = self.phys(vreg);
        if p >= 0 {
            if (p as u8) != dst_phys {
                emit_mov_rr(buf, dst_phys, p as u8);
            }
        } else {
            emit_rbp_mem(buf, 0x8B, dst_phys, self.spill_disp(vreg));
        }
        if dst_phys == 0 {
            *rax_vreg = vreg as i32;
        }
    }

    #[inline]
    fn emit_store(&self, buf: &mut Vec<u8>, vreg: u16, src_phys: u8) {
        let p = self.phys(vreg);
        if p >= 0 {
            if (p as u8) != src_phys {
                emit_mov_rr(buf, p as u8, src_phys);
            }
        } else {
            emit_rbp_mem(buf, 0x89, src_phys, self.spill_disp(vreg));
        }
    }

    #[inline]
    fn emit_store_rax_or_elide(
        &self,
        buf: &mut Vec<u8>,
        insts: &[MirInst],
        k: usize,
        dst: u16,
        rax_vreg: &mut i32,
    ) {
        let pd = self.phys(dst);
        if pd >= 0 {
            emit_mov_rr(buf, pd as u8, 0);
        } else if !can_elide_spill_store(insts, k, dst, &self.reg_uses) {
            emit_rbp_mem(buf, 0x89, 0, self.spill_disp(dst));
        }
        *rax_vreg = dst as i32;
    }
}

/// Emit real x86-64 machine code for a single flat MIR function, returning both
/// the emitted bytes and any intra-module `CallReloc` sites (relative to offset 0).
pub fn emit_function_x86_64_with_relocs(
    func: &MirFuncHeader,
    insts: &[MirInst],
    abi: TargetAbi,
) -> Result<(Vec<u8>, Vec<CallReloc>), String> {
    let ra = RegAlloc::build(func, insts, abi);
    let mut out = Vec::with_capacity(insts.len() * 14 + 64);

    // Prologue: optional frame pointer; push saved_regs...; sub rsp, sub_rsp
    if !ra.omit_fp {
        out.extend_from_slice(&[0x55, 0x48, 0x89, 0xE5]);
    }
    for i in 0..ra.n_saved {
        emit_push(&mut out, ra.saved_regs[i]);
    }
    if ra.sub_rsp > 0 {
        if ra.sub_rsp <= 127 {
            out.extend_from_slice(&[0x48, 0x83, 0xEC, ra.sub_rsp as u8]);
        } else {
            out.extend_from_slice(&[0x48, 0x81, 0xEC]);
            out.extend_from_slice(&ra.sub_rsp.to_le_bytes());
        }
    }

    let mut label_pos = [0usize; MAX_LABELS];
    let mut label_seen = [false; MAX_LABELS];
    let mut fixups: Vec<(usize, usize, bool)> = Vec::new(); // (patch_offset, label_id, is_rel8)
    let mut call_relocs: Vec<CallReloc> = Vec::new();
    let mut rax_vreg: i32 = -1;
    let mut flags_nz_vreg: i32 = -1;
    let mut has_folded_imm = false;
    let mut folded_imm: i64 = 0;

    let mut k = 0usize;
    while k < insts.len() {
        let inst = insts[k];
        if !has_folded_imm && is_foldable_const(insts, k, &ra.reg_uses) {
            has_folded_imm = true;
            folded_imm = inst.imm;
            k += 1;
            continue;
        }
        let use_imm = has_folded_imm;
        let imm_val = folded_imm;
        has_folded_imm = false;
        let prev_flags_nz = flags_nz_vreg;
        flags_nz_vreg = -1;

        match inst.op {
            x if x == MirOp::Nop as u16 => {}
            x if x == MirOp::Param as u16 => {
                let src_reg: u8 = match (abi, inst.imm) {
                    (TargetAbi::Win64, 0) => 1, // rcx
                    (TargetAbi::Win64, 1) => 2, // rdx
                    (TargetAbi::Win64, 2) => 8, // r8
                    (TargetAbi::Win64, 3) => 9, // r9
                    (TargetAbi::SysV, 0)  => 7, // rdi
                    (TargetAbi::SysV, 1)  => 6, // rsi
                    (TargetAbi::SysV, 2)  => 2, // rdx
                    (TargetAbi::SysV, 3)  => 1, // rcx
                    _ => return Err(format!("param index {} exceeds 4 register args in MVP", inst.imm)),
                };
                ra.emit_store(&mut out, inst.dst, src_reg);
                if rax_vreg == inst.dst as i32 {
                    rax_vreg = -1;
                }
            }
            x if x == MirOp::Arg as u16 => {
                let dst_reg: u8 = match (abi, inst.imm) {
                    (TargetAbi::Win64, 0) => 1, // rcx
                    (TargetAbi::Win64, 1) => 2, // rdx
                    (TargetAbi::Win64, 2) => 8, // r8
                    (TargetAbi::Win64, 3) => 9, // r9
                    (TargetAbi::SysV, 0)  => 7, // rdi
                    (TargetAbi::SysV, 1)  => 6, // rsi
                    (TargetAbi::SysV, 2)  => 2, // rdx
                    (TargetAbi::SysV, 3)  => 1, // rcx
                    _ => return Err(format!("arg index {} exceeds 4 register args", inst.imm)),
                };
                ra.emit_load(&mut out, dst_reg, inst.lhs, &mut rax_vreg);
            }
            x if x == MirOp::Call as u16 => {
                if abi == TargetAbi::Win64 {
                    out.extend_from_slice(&[0x48, 0x83, 0xEC, 0x20]); // sub rsp, 32
                }
                out.push(0xE8); // call rel32
                let patch_pos = out.len() as u32;
                out.extend_from_slice(&[0, 0, 0, 0]);
                call_relocs.push(CallReloc {
                    patch_offset: patch_pos,
                    target_func: inst.imm as u32,
                });
                if abi == TargetAbi::Win64 {
                    out.extend_from_slice(&[0x48, 0x83, 0xC4, 0x20]); // add rsp, 32
                }
                ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
            }
            x if x == MirOp::Load64 as u16 => {
                let pd = ra.phys(inst.dst);
                let pb = ra.phys(inst.lhs);
                let pi = ra.phys(inst.rhs);
                if pd >= 0 && pb >= 0 && pi >= 0 {
                    emit_mem64_sib8(&mut out, 0x8B, pd as u8, pb as u8, pi as u8);
                    if rax_vreg == inst.dst as i32 {
                        rax_vreg = -1;
                    }
                } else {
                    ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                    ra.emit_load(&mut out, 1, inst.rhs, &mut rax_vreg);
                    out.extend_from_slice(&[0x48, 0x8B, 0x04, 0xC8]); // mov rax, [rax + rcx*8]
                    ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
                }
            }
            x if x == MirOp::Store64 as u16 => {
                let pv = ra.phys(inst.dst);
                let pb = ra.phys(inst.lhs);
                let pi = ra.phys(inst.rhs);
                if pv >= 0 && pb >= 0 && pi >= 0 {
                    emit_mem64_sib8(&mut out, 0x89, pv as u8, pb as u8, pi as u8);
                } else {
                    ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                    ra.emit_load(&mut out, 1, inst.rhs, &mut rax_vreg);
                    out.extend_from_slice(&[0x48, 0x8D, 0x04, 0xC8]); // lea rax, [rax + rcx*8]
                    rax_vreg = -1;
                    ra.emit_load(&mut out, 1, inst.dst, &mut rax_vreg);
                    out.extend_from_slice(&[0x48, 0x89, 0x08]); // mov [rax], rcx
                }
            }
            x if x == MirOp::Load8 as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                out.extend_from_slice(&[0x0F, 0xB6, 0x00]); // movzx eax, byte ptr [rax]
                ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
            }
            x if x == MirOp::Store8 as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                ra.emit_load(&mut out, 1, inst.rhs, &mut rax_vreg);
                out.extend_from_slice(&[0x88, 0x08]); // mov byte ptr [rax], cl
            }
            x if x == MirOp::Load32 as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                out.extend_from_slice(&[0x8B, 0x00]); // mov eax, dword ptr [rax]
                ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
            }
            x if x == MirOp::Store32 as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                ra.emit_load(&mut out, 1, inst.rhs, &mut rax_vreg);
                out.extend_from_slice(&[0x89, 0x08]); // mov dword ptr [rax], ecx
            }
            x if x == MirOp::Load16 as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                out.extend_from_slice(&[0x0F, 0xB7, 0x00]); // movzx eax, word ptr [rax]
                ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
            }
            x if x == MirOp::Store16 as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                ra.emit_load(&mut out, 1, inst.rhs, &mut rax_vreg);
                out.extend_from_slice(&[0x66, 0x89, 0x08]); // mov word ptr [rax], cx
            }
            x if x == MirOp::Rotr32 as u16 => {
                let sh = (inst.imm as u8) & 31;
                let pd = ra.phys(inst.dst);
                let pl = ra.phys(inst.lhs);
                if pd >= 0 && pl >= 0 {
                    emit_mov32_rr(&mut out, pd as u8, pl as u8);
                    emit_ror32_imm(&mut out, pd as u8, sh);
                    if rax_vreg == inst.dst as i32 {
                        rax_vreg = -1;
                    }
                } else {
                    ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                    emit_ror32_imm(&mut out, 0, sh);
                    ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
                }
            }
            x if x == MirOp::FAdd64 as u16
                || x == MirOp::FSub64 as u16
                || x == MirOp::FMul64 as u16
                || x == MirOp::FDiv64 as u16 =>
            {
                let sse_op: u8 = match x {
                    o if o == MirOp::FAdd64 as u16 => 0x58, // addsd
                    o if o == MirOp::FSub64 as u16 => 0x5C, // subsd
                    o if o == MirOp::FMul64 as u16 => 0x59, // mulsd
                    _ => 0x5E,                              // divsd
                };
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                ra.emit_load(&mut out, 1, inst.rhs, &mut rax_vreg);
                out.extend_from_slice(&[
                    0x66, 0x48, 0x0F, 0x6E, 0xC0, // movq xmm0, rax
                    0x66, 0x48, 0x0F, 0x6E, 0xC9, // movq xmm1, rcx
                    0xF2, 0x0F, sse_op, 0xC1,     // {add,sub,mul,div}sd xmm0, xmm1
                    0x66, 0x48, 0x0F, 0x7E, 0xC0, // movq rax, xmm0
                ]);
                ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
            }
            x if x == MirOp::I64ToF64 as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                out.extend_from_slice(&[
                    0xF2, 0x48, 0x0F, 0x2A, 0xC0, // cvtsi2sd xmm0, rax
                    0x66, 0x48, 0x0F, 0x7E, 0xC0, // movq rax, xmm0
                ]);
                ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
            }
            x if x == MirOp::F64ToI64 as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                out.extend_from_slice(&[
                    0x66, 0x48, 0x0F, 0x6E, 0xC0, // movq xmm0, rax
                    0xF2, 0x48, 0x0F, 0x2C, 0xC0, // cvttsd2si rax, xmm0
                ]);
                ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
            }
            x if x == MirOp::FCmpLt64 as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                ra.emit_load(&mut out, 1, inst.rhs, &mut rax_vreg);
                out.extend_from_slice(&[
                    0x66, 0x48, 0x0F, 0x6E, 0xC0, // movq xmm0, rax
                    0x66, 0x48, 0x0F, 0x6E, 0xC9, // movq xmm1, rcx
                    0x31, 0xC0,                   // xor eax, eax
                    0x66, 0x0F, 0x2E, 0xC8,       // ucomisd xmm1, xmm0
                    0x0F, 0x97, 0xC0,             // seta al (true iff xmm1 > xmm0 && !NaN)
                ]);
                ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
            }
            x if x == MirOp::ConstI64 as u16 => {
                let pd = ra.phys(inst.dst);
                if pd >= 0 {
                    emit_mov_imm64_reg(&mut out, pd as u8, inst.imm);
                    if rax_vreg == inst.dst as i32 {
                        rax_vreg = -1;
                    }
                } else if (-0x8000_0000..=0x7FFF_FFFF).contains(&inst.imm) {
                    emit_rbp_mem(&mut out, 0xC7, 0, ra.spill_disp(inst.dst));
                    out.extend_from_slice(&(inst.imm as i32).to_le_bytes());
                    if rax_vreg == inst.dst as i32 {
                        rax_vreg = -1;
                    }
                } else {
                    emit_mov_imm64_reg(&mut out, 0, inst.imm);
                    ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
                }
            }
            x if x == MirOp::Copy as u16 => {
                if inst.dst != inst.lhs {
                    let pd = ra.phys(inst.dst);
                    let pl = ra.phys(inst.lhs);
                    if rax_vreg == inst.lhs as i32 {
                        ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
                    } else if pd >= 0 && pl >= 0 {
                        emit_mov_rr(&mut out, pd as u8, pl as u8);
                        if rax_vreg == inst.dst as i32 {
                            rax_vreg = -1;
                        }
                    } else if pd >= 0 {
                        emit_rbp_mem(&mut out, 0x8B, pd as u8, ra.spill_disp(inst.lhs));
                        if rax_vreg == inst.dst as i32 {
                            rax_vreg = -1;
                        }
                    } else if pl >= 0 {
                        emit_rbp_mem(&mut out, 0x89, pl as u8, ra.spill_disp(inst.dst));
                        if rax_vreg == inst.dst as i32 {
                            rax_vreg = -1;
                        }
                    } else {
                        ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                        ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
                    }
                }
            }
            x if x == MirOp::Add as u16
                || x == MirOp::Sub as u16
                || x == MirOp::BitAnd as u16
                || x == MirOp::BitOr as u16
                || x == MirOp::BitXor as u16 =>
            {
                let (op_mr, op_rm, imm_ext, is_comm): (u8, u8, u8, bool) = match x {
                    o if o == MirOp::Add as u16 => (0x01, 0x03, 0, true),
                    o if o == MirOp::Sub as u16 => (0x29, 0x2B, 5, false),
                    o if o == MirOp::BitAnd as u16 => (0x21, 0x23, 4, true),
                    o if o == MirOp::BitOr as u16 => (0x09, 0x0B, 1, true),
                    _ => (0x31, 0x33, 6, true), // BitXor
                };
                let pd = ra.phys(inst.dst);
                if use_imm {
                    let pl = ra.phys(inst.lhs);
                    if x == MirOp::BitAnd as u16
                        && (imm_val == 0xFF || imm_val == 0xFFFF || imm_val == 0xFFFF_FFFF)
                    {
                        if pd >= 0 && pl >= 0 {
                            if imm_val == 0xFF {
                                emit_zext8_rr(&mut out, pd as u8, pl as u8);
                            } else if imm_val == 0xFFFF {
                                emit_zext16_rr(&mut out, pd as u8, pl as u8);
                            } else {
                                emit_zext32_rr(&mut out, pd as u8, pl as u8);
                            }
                            if rax_vreg == inst.dst as i32 {
                                rax_vreg = -1;
                            }
                        } else {
                            ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                            if imm_val == 0xFF {
                                emit_zext8_rr(&mut out, 0, 0);
                            } else if imm_val == 0xFFFF {
                                emit_zext16_rr(&mut out, 0, 0);
                            } else {
                                emit_zext32_rr(&mut out, 0, 0);
                            }
                            ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
                        }
                    } else if inst.dst == inst.lhs && pd >= 0 {
                        emit_alu_imm(&mut out, pd as u8, imm_ext, imm_val as i32);
                        flags_nz_vreg = inst.dst as i32;
                        if rax_vreg == inst.dst as i32 {
                            rax_vreg = -1;
                        }
                    } else if x == MirOp::Add as u16 && pd >= 0 && pl >= 0 && imm_val != 0 {
                        emit_lea_ri(&mut out, pd as u8, pl as u8, imm_val as i32);
                        if rax_vreg == inst.dst as i32 {
                            rax_vreg = -1;
                        }
                    } else if x == MirOp::Sub as u16
                        && pd >= 0
                        && pl >= 0
                        && imm_val > i32::MIN as i64
                        && imm_val != 0
                    {
                        emit_lea_ri(&mut out, pd as u8, pl as u8, -(imm_val as i32));
                        if rax_vreg == inst.dst as i32 {
                            rax_vreg = -1;
                        }
                    } else if pd >= 0 && pl >= 0 {
                        emit_mov_rr(&mut out, pd as u8, pl as u8);
                        emit_alu_imm(&mut out, pd as u8, imm_ext, imm_val as i32);
                        flags_nz_vreg = inst.dst as i32;
                        if rax_vreg == inst.dst as i32 {
                            rax_vreg = -1;
                        }
                    } else {
                        ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                        emit_alu_imm(&mut out, 0, imm_ext, imm_val as i32);
                        ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
                        flags_nz_vreg = inst.dst as i32;
                    }
                } else {
                    let mut lhs = inst.lhs;
                    let mut rhs = inst.rhs;
                    if is_comm && inst.dst == rhs && inst.dst != lhs {
                        core::mem::swap(&mut lhs, &mut rhs);
                    }
                    let pl = ra.phys(lhs);
                    let pr = ra.phys(rhs);
                    if inst.dst == lhs && pd >= 0 {
                        if pr >= 0 {
                            emit_alu_rr(&mut out, op_mr, pd as u8, pr as u8);
                        } else if rax_vreg == rhs as i32 {
                            emit_alu_rr(&mut out, op_mr, pd as u8, 0);
                        } else {
                            emit_rbp_mem(&mut out, op_rm, pd as u8, ra.spill_disp(rhs));
                        }
                        flags_nz_vreg = inst.dst as i32;
                        if rax_vreg == inst.dst as i32 {
                            rax_vreg = -1;
                        }
                    } else if x == MirOp::Add as u16 && pd >= 0 && pl >= 0 && pr >= 0 {
                        emit_lea_rr(&mut out, pd as u8, pl as u8, pr as u8);
                        if rax_vreg == inst.dst as i32 {
                            rax_vreg = -1;
                        }
                    } else if pd >= 0 && pl >= 0 && (pr >= 0 && pd != pr || pr < 0) {
                        emit_mov_rr(&mut out, pd as u8, pl as u8);
                        if pr >= 0 {
                            emit_alu_rr(&mut out, op_mr, pd as u8, pr as u8);
                        } else if rax_vreg == rhs as i32 {
                            emit_alu_rr(&mut out, op_mr, pd as u8, 0);
                        } else {
                            emit_rbp_mem(&mut out, op_rm, pd as u8, ra.spill_disp(rhs));
                        }
                        flags_nz_vreg = inst.dst as i32;
                        if rax_vreg == inst.dst as i32 {
                            rax_vreg = -1;
                        }
                    } else {
                        if is_comm && rax_vreg == rhs as i32 && rax_vreg != lhs as i32 {
                            core::mem::swap(&mut lhs, &mut rhs);
                        }
                        ra.emit_load(&mut out, 0, lhs, &mut rax_vreg);
                        let pr2 = ra.phys(rhs);
                        if pr2 >= 0 {
                            emit_alu_rr(&mut out, op_mr, 0, pr2 as u8);
                        } else {
                            emit_rbp_mem(&mut out, op_rm, 0, ra.spill_disp(rhs));
                        }
                        ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
                        flags_nz_vreg = inst.dst as i32;
                    }
                }
            }
            x if x == MirOp::Mul as u16 => {
                let pd = ra.phys(inst.dst);
                if use_imm {
                    let pl = ra.phys(inst.lhs);
                    if pd >= 0 && pl >= 0 && (imm_val == 3 || imm_val == 5 || imm_val == 9) {
                        let scale = if imm_val == 3 { 1 } else if imm_val == 5 { 2 } else { 3 };
                        emit_lea_scale_self(&mut out, pd as u8, pl as u8, scale);
                        if rax_vreg == inst.dst as i32 {
                            rax_vreg = -1;
                        }
                    } else if inst.dst == inst.lhs && pd >= 0 {
                        emit_imul_imm(&mut out, pd as u8, pd as u8, imm_val as i32);
                        if rax_vreg == inst.dst as i32 {
                            rax_vreg = -1;
                        }
                    } else if pd >= 0 && pl >= 0 {
                        emit_imul_imm(&mut out, pd as u8, pl as u8, imm_val as i32);
                        if rax_vreg == inst.dst as i32 {
                            rax_vreg = -1;
                        }
                    } else {
                        ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                        emit_imul_imm(&mut out, 0, 0, imm_val as i32);
                        ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
                    }
                } else {
                    let mut lhs = inst.lhs;
                    let mut rhs = inst.rhs;
                    if inst.dst == rhs && inst.dst != lhs {
                        core::mem::swap(&mut lhs, &mut rhs);
                    }
                    let pl = ra.phys(lhs);
                    let pr = ra.phys(rhs);
                    if inst.dst == lhs && pd >= 0 {
                        if pr >= 0 {
                            emit_imul_rr(&mut out, pd as u8, pr as u8);
                        } else if rax_vreg == rhs as i32 {
                            emit_imul_rr(&mut out, pd as u8, 0);
                        } else {
                            emit_imul_rm_rbp(&mut out, pd as u8, ra.spill_disp(rhs));
                        }
                        if rax_vreg == inst.dst as i32 {
                            rax_vreg = -1;
                        }
                    } else if pd >= 0 && pl >= 0 && (pr >= 0 && pd != pr || pr < 0) {
                        emit_mov_rr(&mut out, pd as u8, pl as u8);
                        if pr >= 0 {
                            emit_imul_rr(&mut out, pd as u8, pr as u8);
                        } else if rax_vreg == rhs as i32 {
                            emit_imul_rr(&mut out, pd as u8, 0);
                        } else {
                            emit_imul_rm_rbp(&mut out, pd as u8, ra.spill_disp(rhs));
                        }
                        if rax_vreg == inst.dst as i32 {
                            rax_vreg = -1;
                        }
                    } else {
                        if rax_vreg == rhs as i32 && rax_vreg != lhs as i32 {
                            core::mem::swap(&mut lhs, &mut rhs);
                        }
                        ra.emit_load(&mut out, 0, lhs, &mut rax_vreg);
                        let pr2 = ra.phys(rhs);
                        if pr2 >= 0 {
                            emit_imul_rr(&mut out, 0, pr2 as u8);
                        } else {
                            emit_imul_rm_rbp(&mut out, 0, ra.spill_disp(rhs));
                        }
                        ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
                    }
                }
            }
            x if x == MirOp::Div as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                ra.emit_load(&mut out, 1, inst.rhs, &mut rax_vreg);
                out.extend_from_slice(&[0x48, 0x99, 0x48, 0xF7, 0xF9]); // cqo; idiv rcx
                ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
            }
            x if x == MirOp::Rem as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                ra.emit_load(&mut out, 1, inst.rhs, &mut rax_vreg);
                out.extend_from_slice(&[0x48, 0x99, 0x48, 0xF7, 0xF9]); // cqo; idiv rcx
                rax_vreg = -1;
                ra.emit_store(&mut out, inst.dst, 2); // rdx
            }
            x if x == MirOp::DivU as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                ra.emit_load(&mut out, 1, inst.rhs, &mut rax_vreg);
                out.extend_from_slice(&[0x31, 0xD2, 0x48, 0xF7, 0xF1]); // xor edx, edx; div rcx
                ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
            }
            x if x == MirOp::RemU as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                ra.emit_load(&mut out, 1, inst.rhs, &mut rax_vreg);
                out.extend_from_slice(&[0x31, 0xD2, 0x48, 0xF7, 0xF1]); // xor edx, edx; div rcx
                rax_vreg = -1;
                ra.emit_store(&mut out, inst.dst, 2); // rdx
            }
            x if x == MirOp::Fence as u16 => {
                out.extend_from_slice(&[0x0F, 0xAE, 0xF0]); // mfence
                rax_vreg = -1;
            }
            x if x == MirOp::Shl as u16
                || x == MirOp::Shr as u16
                || x == MirOp::ShrU as u16 =>
            {
                let ext: u8 = if x == MirOp::Shl as u16 {
                    0xE0
                } else if x == MirOp::ShrU as u16 {
                    0xE8
                } else {
                    0xF8
                };
                let pd = ra.phys(inst.dst);
                let pl = ra.phys(inst.lhs);
                if use_imm {
                    if inst.dst == inst.lhs && pd >= 0 {
                        emit_shift_imm(&mut out, pd as u8, ext, imm_val as u8);
                        if rax_vreg == inst.dst as i32 {
                            rax_vreg = -1;
                        }
                    } else if pd >= 0 && pl >= 0 {
                        emit_mov_rr(&mut out, pd as u8, pl as u8);
                        emit_shift_imm(&mut out, pd as u8, ext, imm_val as u8);
                        if rax_vreg == inst.dst as i32 {
                            rax_vreg = -1;
                        }
                    } else {
                        ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                        emit_shift_imm(&mut out, 0, ext, imm_val as u8);
                        ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
                    }
                } else if inst.dst == inst.lhs && pd >= 0 {
                    ra.emit_load(&mut out, 1, inst.rhs, &mut rax_vreg);
                    let p = pd as u8;
                    let rex = 0x48 | ((p >> 3) & 1);
                    out.extend_from_slice(&[rex, 0xD3, ext | (p & 7)]);
                    if rax_vreg == inst.dst as i32 {
                        rax_vreg = -1;
                    }
                } else {
                    ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                    ra.emit_load(&mut out, 1, inst.rhs, &mut rax_vreg);
                    out.extend_from_slice(&[0x48, 0xD3, ext]);
                    ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
                }
            }
            x if x == MirOp::Neg as u16 => {
                let pd = ra.phys(inst.dst);
                if inst.dst == inst.lhs && pd >= 0 {
                    let p = pd as u8;
                    let rex = 0x48 | ((p >> 3) & 1);
                    out.extend_from_slice(&[rex, 0xF7, 0xD8 | (p & 7)]);
                    if rax_vreg == inst.dst as i32 {
                        rax_vreg = -1;
                    }
                } else {
                    ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                    out.extend_from_slice(&[0x48, 0xF7, 0xD8]); // neg rax
                    ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
                }
            }
            x if (x >= MirOp::CmpEq as u16 && x <= MirOp::CmpGe as u16)
                || (x >= MirOp::CmpLtU as u16 && x <= MirOp::CmpGeU as u16) =>
            {
                let setcc: u8 = match x {
                    o if o == MirOp::CmpEq as u16 => 0x94,
                    o if o == MirOp::CmpNe as u16 => 0x95,
                    o if o == MirOp::CmpLt as u16 => 0x9C,
                    o if o == MirOp::CmpLe as u16 => 0x9E,
                    o if o == MirOp::CmpGt as u16 => 0x9F,
                    o if o == MirOp::CmpGe as u16 => 0x9D,
                    o if o == MirOp::CmpLtU as u16 => 0x92, // setb
                    o if o == MirOp::CmpLeU as u16 => 0x96, // setbe
                    o if o == MirOp::CmpGtU as u16 => 0x97, // seta
                    _ => 0x93,                              // setae (CmpGeU)
                };
                let pl = ra.phys(inst.lhs);
                let is_eq_ne_zero = use_imm
                    && imm_val == 0
                    && (x == MirOp::CmpEq as u16 || x == MirOp::CmpNe as u16);
                let is_signed_zero = use_imm
                    && imm_val == 0
                    && x >= MirOp::CmpEq as u16
                    && x <= MirOp::CmpGe as u16;
                if is_eq_ne_zero && prev_flags_nz == inst.lhs as i32 {
                    // ZF already reflects `inst.lhs == 0` from the immediately preceding ALU op!
                } else if is_signed_zero && pl >= 0 {
                    emit_alu_rr(&mut out, 0x85, pl as u8, pl as u8); // test pl, pl
                } else if use_imm {
                    if pl >= 0 {
                        emit_alu_imm(&mut out, pl as u8, 7, imm_val as i32);
                    } else {
                        ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                        if is_signed_zero {
                            out.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax, rax
                        } else {
                            emit_alu_imm(&mut out, 0, 7, imm_val as i32);
                        }
                    }
                } else {
                    let pr = ra.phys(inst.rhs);
                    if pl >= 0 {
                        if pr >= 0 {
                            emit_alu_rr(&mut out, 0x39, pl as u8, pr as u8);
                        } else if rax_vreg == inst.rhs as i32 {
                            emit_alu_rr(&mut out, 0x39, pl as u8, 0);
                        } else {
                            emit_rbp_mem(&mut out, 0x3B, pl as u8, ra.spill_disp(inst.rhs));
                        }
                    } else {
                        ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                        if pr >= 0 {
                            emit_alu_rr(&mut out, 0x39, 0, pr as u8);
                        } else {
                            emit_rbp_mem(&mut out, 0x3B, 0, ra.spill_disp(inst.rhs));
                        }
                    }
                }
                // Fuse Cmp* + BrIfZero when cmp result is single-use
                if k + 1 < insts.len()
                    && insts[k + 1].op == MirOp::BrIfZero as u16
                    && insts[k + 1].lhs == inst.dst
                    && (inst.dst as usize) < MAX_TRACKED_REGS
                    && ra.reg_uses[inst.dst as usize] == 2
                {
                    let inv_jcc = (setcc - 0x10) ^ 1;
                    let lbl = insts[k + 1].imm as usize;
                    if lbl < MAX_LABELS && label_seen[lbl] {
                        let rel = (label_pos[lbl] as i64) - ((out.len() + 2) as i64);
                        if (-128..=127).contains(&rel) {
                            out.extend_from_slice(&[inv_jcc - 0x10, (rel as i8) as u8]);
                            k += 2;
                            continue;
                        }
                    }
                    if can_short_fwd_x86(insts, k + 1, lbl) {
                        out.push(inv_jcc - 0x10);
                        let patch = out.len();
                        out.push(0);
                        fixups.push((patch, lbl, true));
                        k += 2;
                        continue;
                    }
                    out.extend_from_slice(&[0x0F, inv_jcc]);
                    let patch = out.len();
                    out.extend_from_slice(&[0, 0, 0, 0]);
                    fixups.push((patch, lbl, false));
                    k += 2;
                    continue;
                }
                // setcc al; movzx eax, al (zero-extends to rax)
                out.extend_from_slice(&[0x0F, setcc, 0xC0, 0x0F, 0xB6, 0xC0]);
                ra.emit_store_rax_or_elide(&mut out, insts, k, inst.dst, &mut rax_vreg);
            }
            x if x == MirOp::Label as u16 => {
                let id = inst.imm as usize;
                if id >= MAX_LABELS {
                    return Err("too many labels".into());
                }
                label_pos[id] = out.len();
                label_seen[id] = true;
                rax_vreg = -1;
            }
            x if x == MirOp::Jmp as u16 => {
                let id = inst.imm as usize;
                if id < MAX_LABELS && label_seen[id] {
                    let rel = (label_pos[id] as i64) - ((out.len() + 2) as i64);
                    if (-128..=127).contains(&rel) {
                        out.extend_from_slice(&[0xEB, (rel as i8) as u8]);
                        rax_vreg = -1;
                        k += 1;
                        continue;
                    }
                }
                if can_short_fwd_x86(insts, k, id) {
                    out.push(0xEB);
                    let patch = out.len();
                    out.push(0);
                    fixups.push((patch, id, true));
                    rax_vreg = -1;
                    k += 1;
                    continue;
                }
                out.push(0xE9); // jmp rel32
                let patch = out.len();
                out.extend_from_slice(&[0, 0, 0, 0]);
                fixups.push((patch, id, false));
                rax_vreg = -1;
            }
            x if x == MirOp::BrIfZero as u16 => {
                let id = inst.imm as usize;
                let pl = ra.phys(inst.lhs);
                if prev_flags_nz == inst.lhs as i32 {
                    // ZF already reflects `inst.lhs == 0`!
                } else if pl >= 0 {
                    emit_alu_rr(&mut out, 0x85, pl as u8, pl as u8); // test pl, pl
                } else {
                    ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                    out.extend_from_slice(&[0x48, 0x85, 0xC0]); // test rax, rax
                }
                if id < MAX_LABELS && label_seen[id] {
                    let rel = (label_pos[id] as i64) - ((out.len() + 2) as i64);
                    if (-128..=127).contains(&rel) {
                        out.extend_from_slice(&[0x74, (rel as i8) as u8]); // je rel8
                        k += 1;
                        continue;
                    }
                }
                if can_short_fwd_x86(insts, k, id) {
                    out.push(0x74);
                    let patch = out.len();
                    out.push(0);
                    fixups.push((patch, id, true));
                    k += 1;
                    continue;
                }
                out.extend_from_slice(&[0x0F, 0x84]); // je rel32
                let patch = out.len();
                out.extend_from_slice(&[0, 0, 0, 0]);
                fixups.push((patch, id, false));
            }
            x if x == MirOp::Ret as u16 => {
                ra.emit_load(&mut out, 0, inst.lhs, &mut rax_vreg);
                if ra.sub_rsp > 0 {
                    if ra.n_saved == 0 {
                        out.extend_from_slice(&[0x48, 0x89, 0xEC]); // mov rsp, rbp
                    } else {
                        let disp = -((ra.n_saved as i8) * 8);
                        out.extend_from_slice(&[0x48, 0x8D, 0x65, disp as u8]); // lea rsp, [rbp - n_saved*8]
                    }
                }
                for i in (0..ra.n_saved).rev() {
                    emit_pop(&mut out, ra.saved_regs[i]);
                }
                if !ra.omit_fp {
                    out.push(0x5D); // pop rbp
                }
                out.push(0xC3); // ret
                rax_vreg = -1;
            }
            other => return Err(format!("unsupported MirOp {other}")),
        }
        k += 1;
    }

    for (patch, lbl, is_rel8) in fixups {
        let target = label_pos[lbl] as i64;
        if is_rel8 {
            let rel = target - ((patch + 1) as i64);
            if !(-128..=127).contains(&rel) {
                return Err(format!("rel8 out of range: {rel}"));
            }
            out[patch] = (rel as i8) as u8;
        } else {
            let next_ip = (patch + 4) as i64;
            let rel = (target - next_ip) as i32;
            out[patch..patch + 4].copy_from_slice(&rel.to_le_bytes());
        }
    }

    Ok((out, call_relocs))
}

/// Emit real x86-64 machine code for a single flat MIR function.
pub fn emit_function_x86_64(
    func: &MirFuncHeader,
    insts: &[MirInst],
    abi: TargetAbi,
) -> Result<Vec<u8>, String> {
    emit_function_x86_64_with_relocs(func, insts, abi).map(|(bytes, _)| bytes)
}

/// Compile every function in a `MirModule` on the CPU oracle and resolve all
/// intra-module call fixups (`call rel32` on x86-64, `jal` on RV32, `bl` on Thumb-2).
pub fn codegen_module_cpu(module: &MirModule, abi: TargetAbi) -> Result<CodegenResult, String> {
    if abi.is_mcu() {
        return codegen_module_mcu_cpu(module, abi);
    }
    if abi.is_aarch64() {
        return codegen_module_aarch64_cpu(module, abi);
    }
    let mut code = Vec::with_capacity(module.insts.len() * 24 + module.funcs.len() * 64);
    let mut metas = Vec::with_capacity(module.funcs.len());
    let mut all_relocs: Vec<CallReloc> = Vec::new();

    for f in &module.funcs {
        // Align each function to 16 bytes
        while (code.len() & 15) != 0 {
            code.push(0xCC);
        }
        let start = code.len() as u32;
        let slice = &module.insts[f.inst_offset as usize..(f.inst_offset + f.inst_count) as usize];
        let (bytes, relocs) = emit_function_x86_64_with_relocs(f, slice, abi)?;
        let len = bytes.len() as u32;
        code.extend_from_slice(&bytes);
        metas.push(CodegenFuncMeta {
            code_offset: start,
            code_len: len,
            status: 0,
            reserved: 0,
        });
        for r in relocs {
            all_relocs.push(CallReloc {
                patch_offset: start + r.patch_offset,
                target_func: r.target_func,
            });
        }
    }

    for r in all_relocs {
        let target_idx = r.target_func as usize;
        if target_idx >= metas.len() {
            return Err(format!("call target func index {target_idx} out of bounds"));
        }
        let target_off = metas[target_idx].code_offset as i64;
        let patch_pos = r.patch_offset as usize;
        let rel = (target_off - (patch_pos as i64 + 4)) as i32;
        code[patch_pos..patch_pos + 4].copy_from_slice(&rel.to_le_bytes());
    }

    Ok(CodegenResult {
        abi,
        func_names: module.func_names.clone(),
        metas,
        code,
    })
}

fn codegen_module_aarch64_cpu(module: &MirModule, abi: TargetAbi) -> Result<CodegenResult, String> {
    let mut code = Vec::with_capacity(module.insts.len() * 8 + module.funcs.len() * 32);
    let mut metas = Vec::with_capacity(module.funcs.len());
    let mut all_relocs: Vec<CallReloc> = Vec::new();

    for f in &module.funcs {
        while (code.len() & 3) != 0 {
            code.push(0);
        }
        let start = code.len() as u32;
        let slice = &module.insts[f.inst_offset as usize..(f.inst_offset + f.inst_count) as usize];
        match aarch64::emit_function_aarch64_with_relocs(f, slice) {
            Ok((bytes, relocs)) => {
                let len = bytes.len() as u32;
                code.extend_from_slice(&bytes);
                metas.push(CodegenFuncMeta {
                    code_offset: start,
                    code_len: len,
                    status: 0,
                    reserved: 0,
                });
                for r in relocs {
                    all_relocs.push(CallReloc {
                        patch_offset: start + r.patch_offset,
                        target_func: r.target_func,
                    });
                }
            }
            Err((status, _msg)) if status == gpurustc_ir::CODEGEN_STATUS_UNSUPPORTED_64BIT_ON_MCU => {
                metas.push(CodegenFuncMeta {
                    code_offset: start,
                    code_len: 0,
                    status,
                    reserved: 0,
                });
            }
            Err((_, msg)) => return Err(msg),
        }
    }

    for r in all_relocs {
        let target_idx = r.target_func as usize;
        if target_idx >= metas.len() {
            return Err(format!("call target func index {target_idx} out of bounds"));
        }
        let target_off = metas[target_idx].code_offset as usize;
        aarch64::patch_aarch64_bl(&mut code, r.patch_offset as usize, target_off)?;
    }

    Ok(CodegenResult {
        abi,
        func_names: module.func_names.clone(),
        metas,
        code,
    })
}

fn codegen_module_mcu_cpu(module: &MirModule, abi: TargetAbi) -> Result<CodegenResult, String> {
    let mut code = Vec::with_capacity(module.insts.len() * 8 + module.funcs.len() * 32);
    let mut metas = Vec::with_capacity(module.funcs.len());
    let mut all_relocs: Vec<CallReloc> = Vec::new();

    for f in &module.funcs {
        // Align each function to 4 bytes with architectural 16-bit NOP.
        while (code.len() & 3) != 0 {
            if abi.is_riscv32() {
                code.extend_from_slice(&0x0001u16.to_le_bytes()); // c.nop
            } else if abi.is_xtensa() {
                code.push(0x00); // 1-byte zero pad (handles odd lengths from 3-byte Xtensa insns)
            } else {
                code.extend_from_slice(&0xBF00u16.to_le_bytes()); // thumb nop
            }
        }
        let start = code.len() as u32;
        let slice = &module.insts[f.inst_offset as usize..(f.inst_offset + f.inst_count) as usize];
        let emitted = if abi.is_riscv32() {
            riscv32::emit_function_riscv32_with_relocs(f, slice)
        } else if abi.is_xtensa() {
            xtensa::emit_function_xtensa_with_relocs(f, slice)
        } else {
            thumbv7m::emit_function_thumb_with_relocs(f, slice, abi.is_thumbv6m())
        };
        match emitted {
            Ok((bytes, relocs)) => {
                let len = bytes.len() as u32;
                code.extend_from_slice(&bytes);
                metas.push(CodegenFuncMeta {
                    code_offset: start,
                    code_len: len,
                    status: 0,
                    reserved: 0,
                });
                for r in relocs {
                    all_relocs.push(CallReloc {
                        patch_offset: start + r.patch_offset,
                        target_func: r.target_func,
                    });
                }
            }
            Err((status, msg)) => {
                if status == gpurustc_ir::CODEGEN_STATUS_UNSUPPORTED_64BIT_ON_MCU {
                    metas.push(CodegenFuncMeta {
                        code_offset: start,
                        code_len: 0,
                        status,
                        reserved: 0,
                    });
                } else {
                    return Err(msg);
                }
            }
        }
    }

    for r in all_relocs {
        let target_idx = r.target_func as usize;
        if target_idx >= metas.len() {
            return Err(format!("MCU call target func index {target_idx} out of bounds"));
        }
        if metas[target_idx].status != 0 {
            return Err(format!(
                "MCU call target '{}' was skipped (status {})",
                module.func_names[target_idx], metas[target_idx].status
            ));
        }
        let target_off = metas[target_idx].code_offset as usize;
        let patch_pos = r.patch_offset as usize;
        if abi.is_riscv32() {
            riscv32::patch_riscv32_jal(&mut code, patch_pos, target_off)?;
        } else if abi.is_xtensa() {
            xtensa::patch_xtensa_call8(&mut code, patch_pos, target_off)?;
        } else {
            thumbv7m::patch_thumbv7m_bl(&mut code, patch_pos, target_off)?;
        }
    }

    Ok(CodegenResult {
        abi,
        func_names: module.func_names.clone(),
        metas,
        code,
    })
}

/// Write a minimal valid Windows x64 COFF `.obj` file with `.text` + global symbols.
pub fn write_coff_x64(res: &CodegenResult) -> Vec<u8> {
    let text_len = res.code.len() as u32;
    let sym_count = res.func_names.len() as u32;
    let header_size = 20u32;
    let sec_hdr_size = 40u32;
    let raw_data_ptr = header_size + sec_hdr_size;
    let sym_table_ptr = raw_data_ptr + text_len;

    let mut str_table = vec![0u8; 4]; // length placeholder
    let mut syms = Vec::with_capacity(sym_count as usize * 18);

    for (i, name) in res.func_names.iter().enumerate() {
        let mut sym = [0u8; 18];
        let nb = name.as_bytes();
        if nb.len() <= 8 {
            sym[..nb.len()].copy_from_slice(nb);
        } else {
            let off = str_table.len() as u32;
            str_table.extend_from_slice(nb);
            str_table.push(0);
            sym[4..8].copy_from_slice(&off.to_le_bytes());
        }
        sym[8..12].copy_from_slice(&res.metas[i].code_offset.to_le_bytes()); // Value
        sym[12..14].copy_from_slice(&1i16.to_le_bytes()); // SectionNumber = 1 (.text)
        sym[14..16].copy_from_slice(&0x20u16.to_le_bytes()); // Type = function
        sym[16] = 2; // StorageClass = EXTERNAL
        syms.extend_from_slice(&sym);
    }
    let st_len = str_table.len() as u32;
    str_table[0..4].copy_from_slice(&st_len.to_le_bytes());

    let mut out = Vec::with_capacity((sym_table_ptr as usize) + syms.len() + str_table.len());
    // COFF File Header (20 bytes)
    out.extend_from_slice(&0x8664u16.to_le_bytes()); // Machine = AMD64
    out.extend_from_slice(&1u16.to_le_bytes());      // NumberOfSections = 1
    out.extend_from_slice(&0u32.to_le_bytes());      // TimeDateStamp
    out.extend_from_slice(&sym_table_ptr.to_le_bytes());
    out.extend_from_slice(&sym_count.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());      // SizeOfOptionalHeader
    out.extend_from_slice(&0u16.to_le_bytes());      // Characteristics
    // Section Header ".text" (40 bytes)
    out.extend_from_slice(b".text\0\0\0");
    out.extend_from_slice(&0u32.to_le_bytes());      // VirtualSize
    out.extend_from_slice(&0u32.to_le_bytes());      // VirtualAddress
    out.extend_from_slice(&text_len.to_le_bytes());  // SizeOfRawData
    out.extend_from_slice(&raw_data_ptr.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());      // PointerToRelocations
    out.extend_from_slice(&0u32.to_le_bytes());      // PointerToLinenumbers
    out.extend_from_slice(&0u16.to_le_bytes());      // NumberOfRelocations
    out.extend_from_slice(&0u16.to_le_bytes());      // NumberOfLinenumbers
    out.extend_from_slice(&0x6050_0020u32.to_le_bytes()); // CNT_CODE | ALIGN_16 | MEM_EXEC | MEM_READ
    // Raw .text + symbols + string table
    out.extend_from_slice(&res.code);
    out.extend_from_slice(&syms);
    out.extend_from_slice(&str_table);
    out
}

/// Write a valid Linux x86-64 ELF64 `.o` relocatable object file containing
/// `.text`, `.symtab`, `.strtab`, and `.shstrtab`.
pub fn write_elf64_x86_64(res: &CodegenResult) -> Vec<u8> {
    // Section header string table (.shstrtab)
    let mut shstrtab = vec![0u8];
    let sh_text_name = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".text\0");
    let sh_symtab_name = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".symtab\0");
    let sh_strtab_name = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".strtab\0");
    let sh_shstrtab_name = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".shstrtab\0");

    // Symbol string table (.strtab) + Symbol table (.symtab)
    let mut strtab = vec![0u8];
    let mut symtab = Vec::with_capacity((res.func_names.len() + 1) * 24);
    // Symbol 0: STN_UNDEF (24 zero bytes)
    symtab.extend_from_slice(&[0u8; 24]);

    for (i, name) in res.func_names.iter().enumerate() {
        let name_off = strtab.len() as u32;
        strtab.extend_from_slice(name.as_bytes());
        strtab.push(0);

        let meta = res.metas[i];
        symtab.extend_from_slice(&name_off.to_le_bytes());              // st_name
        symtab.push((1u8 << 4) | 2u8);                                  // st_info: STB_GLOBAL | STT_FUNC
        symtab.push(0u8);                                               // st_other: STV_DEFAULT
        symtab.extend_from_slice(&1u16.to_le_bytes());                  // st_shndx: 1 (.text)
        symtab.extend_from_slice(&(meta.code_offset as u64).to_le_bytes()); // st_value
        symtab.extend_from_slice(&(meta.code_len as u64).to_le_bytes());    // st_size
    }

    // Compute section file offsets
    let ehdr_size = 64u64;
    let text_off = ehdr_size; // 64 (16-byte aligned)
    let text_len = res.code.len() as u64;

    let symtab_off = (text_off + text_len + 7) & !7;
    let symtab_len = symtab.len() as u64;

    let strtab_off = symtab_off + symtab_len;
    let strtab_len = strtab.len() as u64;

    let shstrtab_off = strtab_off + strtab_len;
    let shstrtab_len = shstrtab.len() as u64;

    let shoff = (shstrtab_off + shstrtab_len + 7) & !7;

    let mut out = Vec::with_capacity((shoff as usize) + 5 * 64);

    // ELF64 Header (64 bytes)
    out.extend_from_slice(&[
        0x7F, b'E', b'L', b'F', // EI_MAG
        2,                      // ELFCLASS64
        1,                      // ELFDATA2LSB
        1,                      // EV_CURRENT
        0,                      // ELFOSABI_NONE
        0, 0, 0, 0, 0, 0, 0, 0, // EI_PAD
    ]);
    out.extend_from_slice(&1u16.to_le_bytes());       // e_type = ET_REL
    let e_machine: u16 = if res.abi == TargetAbi::Aarch64 { 183 } else { 62 };
    out.extend_from_slice(&e_machine.to_le_bytes()); // e_machine = EM_X86_64 (62) or EM_AARCH64 (183)
    out.extend_from_slice(&1u32.to_le_bytes());       // e_version = EV_CURRENT
    out.extend_from_slice(&0u64.to_le_bytes());       // e_entry
    out.extend_from_slice(&0u64.to_le_bytes());       // e_phoff
    out.extend_from_slice(&shoff.to_le_bytes());      // e_shoff
    out.extend_from_slice(&0u32.to_le_bytes());       // e_flags
    out.extend_from_slice(&64u16.to_le_bytes());      // e_ehsize
    out.extend_from_slice(&0u16.to_le_bytes());       // e_phentsize
    out.extend_from_slice(&0u16.to_le_bytes());       // e_phnum
    out.extend_from_slice(&64u16.to_le_bytes());      // e_shentsize
    out.extend_from_slice(&5u16.to_le_bytes());       // e_shnum
    out.extend_from_slice(&4u16.to_le_bytes());       // e_shstrndx = 4 (.shstrtab)

    // Section payloads
    out.extend_from_slice(&res.code);
    while (out.len() as u64) < symtab_off {
        out.push(0);
    }
    out.extend_from_slice(&symtab);
    out.extend_from_slice(&strtab);
    out.extend_from_slice(&shstrtab);
    while (out.len() as u64) < shoff {
        out.push(0);
    }

    // Helper to append a 64-byte Elf64_Shdr
    let push_shdr = |buf: &mut Vec<u8>,
                     name: u32,
                     sh_type: u32,
                     flags: u64,
                     offset: u64,
                     size: u64,
                     link: u32,
                     info: u32,
                     addralign: u64,
                     entsize: u64| {
        buf.extend_from_slice(&name.to_le_bytes());
        buf.extend_from_slice(&sh_type.to_le_bytes());
        buf.extend_from_slice(&flags.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes()); // sh_addr
        buf.extend_from_slice(&offset.to_le_bytes());
        buf.extend_from_slice(&size.to_le_bytes());
        buf.extend_from_slice(&link.to_le_bytes());
        buf.extend_from_slice(&info.to_le_bytes());
        buf.extend_from_slice(&addralign.to_le_bytes());
        buf.extend_from_slice(&entsize.to_le_bytes());
    };

    // [0] SHT_NULL
    push_shdr(&mut out, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    // [1] .text (SHT_PROGBITS = 1, SHF_ALLOC | SHF_EXECINSTR = 6)
    push_shdr(&mut out, sh_text_name, 1, 0x6, text_off, text_len, 0, 0, 16, 0);
    // [2] .symtab (SHT_SYMTAB = 2, link = 3 (.strtab), info = 1 (first global))
    push_shdr(&mut out, sh_symtab_name, 2, 0, symtab_off, symtab_len, 3, 1, 8, 24);
    // [3] .strtab (SHT_STRTAB = 3)
    push_shdr(&mut out, sh_strtab_name, 3, 0, strtab_off, strtab_len, 0, 0, 1, 0);
    // [4] .shstrtab (SHT_STRTAB = 3)
    push_shdr(&mut out, sh_shstrtab_name, 3, 0, shstrtab_off, shstrtab_len, 0, 0, 1, 0);

    out
}

/// Execute a compiled x86-64 function directly in memory (Windows x64 JIT).
/// Copies the entire module buffer so intra-module calls & recursion work seamlessly.
#[cfg(windows)]
pub fn jit_exec_i64(res: &CodegenResult, fn_name: &str, args: &[i64]) -> Result<i64, String> {
    if res.abi != TargetAbi::host_default() {
        return Err(format!(
            "JIT ABI mismatch: code compiled for {:?}, host expects {:?}",
            res.abi,
            TargetAbi::host_default()
        ));
    }
    unsafe extern "system" {
        fn VirtualAlloc(addr: *mut u8, size: usize, fl_alloc: u32, fl_prot: u32) -> *mut u8;
        fn VirtualFree(addr: *mut u8, size: usize, fl_free: u32) -> i32;
    }
    const MEM_COMMIT_RESERVE: u32 = 0x3000;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;
    const MEM_RELEASE: u32 = 0x8000;

    let idx = res
        .func_names
        .iter()
        .position(|n| n == fn_name)
        .ok_or_else(|| format!("function '{fn_name}' not found"))?;
    let meta = res.metas[idx];
    if meta.status != 0 {
        return Err(format!(
            "function '{fn_name}' failed codegen with status {}",
            meta.status
        ));
    }
    let end = (meta.code_offset as usize).saturating_add(meta.code_len as usize);
    if end > res.code.len() || res.code.is_empty() {
        return Err(format!("function '{fn_name}' code range out of bounds"));
    }
    let alloc_sz = res.code.len().max(4096);
    unsafe {
        let mem = VirtualAlloc(
            core::ptr::null_mut(),
            alloc_sz,
            MEM_COMMIT_RESERVE,
            PAGE_EXECUTE_READWRITE,
        );
        if mem.is_null() {
            return Err("VirtualAlloc failed".into());
        }
        core::ptr::copy_nonoverlapping(res.code.as_ptr(), mem, res.code.len());
        let entry = mem.add(meta.code_offset as usize);
        let f: extern "C" fn(i64, i64, i64, i64) -> i64 = core::mem::transmute(entry);
        let a0 = *args.first().unwrap_or(&0);
        let a1 = *args.get(1).unwrap_or(&0);
        let a2 = *args.get(2).unwrap_or(&0);
        let a3 = *args.get(3).unwrap_or(&0);
        let ret = f(a0, a1, a2, a3);
        VirtualFree(mem, 0, MEM_RELEASE);
        Ok(ret)
    }
}

/// Execute a compiled x86-64 function directly in memory (POSIX SysV AMD64 JIT, W^X).
/// Copies the entire module buffer into an anonymous `mmap` region, transitions it
/// from `PROT_READ|PROT_WRITE` to `PROT_READ|PROT_EXEC`, invokes it, and unmaps it.
#[cfg(all(unix, target_arch = "x86_64"))]
pub fn jit_exec_i64(res: &CodegenResult, fn_name: &str, args: &[i64]) -> Result<i64, String> {
    use core::ffi::{c_int, c_void};

    if res.abi != TargetAbi::host_default() {
        return Err(format!(
            "JIT ABI mismatch: code compiled for {:?}, host expects {:?}",
            res.abi,
            TargetAbi::host_default()
        ));
    }
    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
        fn munmap(addr: *mut c_void, length: usize) -> c_int;
    }
    const PROT_READ: c_int = 1;
    const PROT_WRITE: c_int = 2;
    const PROT_EXEC: c_int = 4;
    const MAP_PRIVATE: c_int = 0x02;
    #[cfg(target_os = "macos")]
    const MAP_ANONYMOUS: c_int = 0x1000;
    #[cfg(not(target_os = "macos"))]
    const MAP_ANONYMOUS: c_int = 0x20;
    const MAP_FAILED: *mut c_void = (!0usize) as *mut c_void;

    let idx = res
        .func_names
        .iter()
        .position(|n| n == fn_name)
        .ok_or_else(|| format!("function '{fn_name}' not found"))?;
    let meta = res.metas[idx];
    if meta.status != 0 {
        return Err(format!(
            "function '{fn_name}' failed codegen with status {}",
            meta.status
        ));
    }
    let end = (meta.code_offset as usize).saturating_add(meta.code_len as usize);
    if end > res.code.len() || res.code.is_empty() {
        return Err(format!("function '{fn_name}' code range out of bounds"));
    }
    let alloc_sz = res.code.len().max(4096);
    unsafe {
        let mem = mmap(
            core::ptr::null_mut(),
            alloc_sz,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        );
        if mem.is_null() || mem == MAP_FAILED {
            return Err("mmap(RW) failed for JIT buffer".into());
        }
        core::ptr::copy_nonoverlapping(res.code.as_ptr(), mem as *mut u8, res.code.len());
        if mprotect(mem, alloc_sz, PROT_READ | PROT_EXEC) != 0 {
            let _ = munmap(mem, alloc_sz);
            return Err("mprotect(RX) failed for JIT buffer".into());
        }
        let entry = (mem as *const u8).add(meta.code_offset as usize);
        let f: extern "C" fn(i64, i64, i64, i64) -> i64 = core::mem::transmute(entry);
        let a0 = *args.first().unwrap_or(&0);
        let a1 = *args.get(1).unwrap_or(&0);
        let a2 = *args.get(2).unwrap_or(&0);
        let a3 = *args.get(3).unwrap_or(&0);
        let ret = f(a0, a1, a2, a3);
        let _ = munmap(mem, alloc_sz);
        Ok(ret)
    }
}

#[cfg(test)]
#[allow(unused_variables)]
mod tests {
    use super::*;

    #[test]
    fn jit_executes_iterative_fibonacci_and_arithmetic() {
        let mut m = MirModule::default();
        // fn fib(n) { a=0; b=1; i=0; while i < n { t=a+b; a=b; b=t; i=i+1; } return a; }
        let insts = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),       // r0 = n
            MirInst::new(MirOp::ConstI64, 1, 0, 0, 0),    // r1 = a = 0
            MirInst::new(MirOp::ConstI64, 2, 0, 0, 1),    // r2 = b = 1
            MirInst::new(MirOp::ConstI64, 3, 0, 0, 0),    // r3 = i = 0
            MirInst::new(MirOp::ConstI64, 4, 0, 0, 1),    // r4 = 1
            MirInst::new(MirOp::Label, 0, 0, 0, 0),       // L0:
            MirInst::new(MirOp::CmpLt, 5, 3, 0, 0),       // r5 = i < n
            MirInst::new(MirOp::BrIfZero, 0, 5, 0, 1),    // if !r5 goto L1
            MirInst::new(MirOp::Add, 6, 1, 2, 0),         // r6 = a + b
            MirInst::new(MirOp::Copy, 1, 2, 0, 0),        // a = b
            MirInst::new(MirOp::Copy, 2, 6, 0, 0),        // b = t
            MirInst::new(MirOp::Add, 3, 3, 4, 0),         // i = i + 1
            MirInst::new(MirOp::Jmp, 0, 0, 0, 0),         // goto L0
            MirInst::new(MirOp::Label, 0, 0, 0, 1),       // L1:
            MirInst::new(MirOp::Ret, 0, 1, 0, 0),         // return a
        ];
        m.func_names.push("fib".into());
        m.funcs.push(MirFuncHeader {
            inst_offset: 0,
            inst_count: insts.len() as u32,
            param_count: 1,
            reg_count: 7,
            flags: 0,
        });
        m.insts = insts;

        let res = codegen_module_cpu(&m, TargetAbi::host_default()).unwrap();
        let coff = write_coff_x64(&res);
        assert_eq!(&coff[0..2], &0x8664u16.to_le_bytes());

        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            assert_eq!(jit_exec_i64(&res, "fib", &[0]).unwrap(), 0);
            assert_eq!(jit_exec_i64(&res, "fib", &[10]).unwrap(), 55);
            assert_eq!(jit_exec_i64(&res, "fib", &[20]).unwrap(), 6765);
        }
    }

    #[test]
    fn jit_executes_recursive_fib_rec_15() {
        // fn fib_rec(n: i64) -> i64 { if n <= 1 { return n; } return fib_rec(n-1) + fib_rec(n-2); }
        let mut m = MirModule::default();
        let insts = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),       // r0 = n
            MirInst::new(MirOp::ConstI64, 1, 0, 0, 1),    // r1 = 1
            MirInst::new(MirOp::CmpLe, 2, 0, 1, 0),       // r2 = n <= 1
            MirInst::new(MirOp::BrIfZero, 0, 2, 0, 0),    // if !r2 goto L0
            MirInst::new(MirOp::Ret, 0, 0, 0, 0),         // return n
            MirInst::new(MirOp::Label, 0, 0, 0, 0),       // L0:
            MirInst::new(MirOp::Sub, 3, 0, 1, 0),         // r3 = n - 1
            MirInst::new(MirOp::Arg, 0, 3, 0, 0),         // arg0 = r3
            MirInst::new(MirOp::Call, 4, 0, 0, 0),        // r4 = fib_rec(n - 1)
            MirInst::new(MirOp::ConstI64, 5, 0, 0, 2),    // r5 = 2
            MirInst::new(MirOp::Sub, 6, 0, 5, 0),         // r6 = n - 2
            MirInst::new(MirOp::Arg, 0, 6, 0, 0),         // arg0 = r6
            MirInst::new(MirOp::Call, 7, 0, 0, 0),        // r7 = fib_rec(n - 2)
            MirInst::new(MirOp::Add, 8, 4, 7, 0),         // r8 = r4 + r7
            MirInst::new(MirOp::Ret, 0, 8, 0, 0),         // return r8
        ];
        m.func_names.push("fib_rec".into());
        m.funcs.push(MirFuncHeader {
            inst_offset: 0,
            inst_count: insts.len() as u32,
            param_count: 1,
            reg_count: 9,
            flags: 0,
        });
        m.insts = insts;

        let res = codegen_module_cpu(&m, TargetAbi::host_default()).unwrap();
        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            assert_eq!(jit_exec_i64(&res, "fib_rec", &[0]).unwrap(), 0);
            assert_eq!(jit_exec_i64(&res, "fib_rec", &[1]).unwrap(), 1);
            assert_eq!(jit_exec_i64(&res, "fib_rec", &[10]).unwrap(), 55);
            assert_eq!(jit_exec_i64(&res, "fib_rec", &[15]).unwrap(), 610);
        }
    }

    #[test]
    fn jit_executes_multi_function_call_chain() {
        // fn main(a, b) { return helper(a, b, 10, 20) + 1; }
        // fn helper(w, x, y, z) { return w * x + y - z; }
        let mut m = MirModule::default();
        let main_insts = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),       // r0 = a
            MirInst::new(MirOp::Param, 1, 0, 0, 1),       // r1 = b
            MirInst::new(MirOp::ConstI64, 2, 0, 0, 10),   // r2 = 10
            MirInst::new(MirOp::ConstI64, 3, 0, 0, 20),   // r3 = 20
            MirInst::new(MirOp::Arg, 0, 0, 0, 0),
            MirInst::new(MirOp::Arg, 0, 1, 0, 1),
            MirInst::new(MirOp::Arg, 0, 2, 0, 2),
            MirInst::new(MirOp::Arg, 0, 3, 0, 3),
            MirInst::new(MirOp::Call, 4, 0, 0, 1),        // r4 = helper(...)
            MirInst::new(MirOp::ConstI64, 5, 0, 0, 1),
            MirInst::new(MirOp::Add, 6, 4, 5, 0),
            MirInst::new(MirOp::Ret, 0, 6, 0, 0),
        ];
        let helper_insts = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),       // w
            MirInst::new(MirOp::Param, 1, 0, 0, 1),       // x
            MirInst::new(MirOp::Param, 2, 0, 0, 2),       // y
            MirInst::new(MirOp::Param, 3, 0, 0, 3),       // z
            MirInst::new(MirOp::Mul, 4, 0, 1, 0),         // w * x
            MirInst::new(MirOp::Add, 5, 4, 2, 0),         // + y
            MirInst::new(MirOp::Sub, 6, 5, 3, 0),         // - z
            MirInst::new(MirOp::Ret, 0, 6, 0, 0),
        ];
        m.func_names.push("main".into());
        m.funcs.push(MirFuncHeader {
            inst_offset: 0,
            inst_count: main_insts.len() as u32,
            param_count: 2,
            reg_count: 7,
            flags: 0,
        });
        let h_off = main_insts.len() as u32;
        m.func_names.push("helper".into());
        m.funcs.push(MirFuncHeader {
            inst_offset: h_off,
            inst_count: helper_insts.len() as u32,
            param_count: 4,
            reg_count: 7,
            flags: 0,
        });
        m.insts.extend(main_insts);
        m.insts.extend(helper_insts);

        let res = codegen_module_cpu(&m, TargetAbi::host_default()).unwrap();
        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            // helper(6, 7, 10, 20) + 1 = (42 + 10 - 20) + 1 = 33
            assert_eq!(jit_exec_i64(&res, "main", &[6, 7]).unwrap(), 33);
        }
    }

    #[test]
    fn jit_executes_ptr_read_write_array_sum() {
        // fn sum_and_double(base: i64, n: i64) -> i64 {
        //   let mut acc = 0; let mut i = 0;
        //   while i < n {
        //     let v = ptr_read(base, i);
        //     acc += v;
        //     ptr_write(base, i, v * 2);
        //     i += 1;
        //   }
        //   return acc;
        // }
        let mut m = MirModule::default();
        let insts = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),       // r0 = base
            MirInst::new(MirOp::Param, 1, 0, 0, 1),       // r1 = n
            MirInst::new(MirOp::ConstI64, 2, 0, 0, 0),    // r2 = acc = 0
            MirInst::new(MirOp::ConstI64, 3, 0, 0, 0),    // r3 = i = 0
            MirInst::new(MirOp::ConstI64, 4, 0, 0, 1),    // r4 = 1
            MirInst::new(MirOp::ConstI64, 5, 0, 0, 2),    // r5 = 2
            MirInst::new(MirOp::Label, 0, 0, 0, 0),       // L0:
            MirInst::new(MirOp::CmpLt, 6, 3, 1, 0),       // r6 = i < n
            MirInst::new(MirOp::BrIfZero, 0, 6, 0, 1),    // if !r6 goto L1
            MirInst::new(MirOp::Load64, 7, 0, 3, 0),      // r7 = base[i]
            MirInst::new(MirOp::Add, 2, 2, 7, 0),         // acc += r7
            MirInst::new(MirOp::Mul, 8, 7, 5, 0),         // r8 = r7 * 2
            MirInst::new(MirOp::Store64, 8, 0, 3, 0),     // base[i] = r8
            MirInst::new(MirOp::Add, 3, 3, 4, 0),         // i += 1
            MirInst::new(MirOp::Jmp, 0, 0, 0, 0),         // goto L0
            MirInst::new(MirOp::Label, 0, 0, 0, 1),       // L1:
            MirInst::new(MirOp::Ret, 0, 2, 0, 0),         // return acc
        ];
        m.func_names.push("sum_and_double".into());
        m.funcs.push(MirFuncHeader {
            inst_offset: 0,
            inst_count: insts.len() as u32,
            param_count: 2,
            reg_count: 9,
            flags: 0,
        });
        m.insts = insts;

        let res = codegen_module_cpu(&m, TargetAbi::host_default()).unwrap();
        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            let mut data: [i64; 5] = [10, 20, 30, 40, 50];
            let ptr = data.as_mut_ptr() as i64;
            let sum = jit_exec_i64(&res, "sum_and_double", &[ptr, data.len() as i64]).unwrap();
            assert_eq!(sum, 150);
            assert_eq!(data, [20, 40, 60, 80, 100]);
        }
    }

    #[test]
    fn elf64_and_coff_headers_are_valid() {
        let mut m = MirModule::default();
        let insts = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::Ret, 0, 0, 0, 0),
        ];
        m.func_names.push("identity_fn".into());
        m.funcs.push(MirFuncHeader {
            inst_offset: 0,
            inst_count: insts.len() as u32,
            param_count: 1,
            reg_count: 1,
            flags: 0,
        });
        m.insts = insts;

        // Validate ELF64 (SysV)
        let res_sysv = codegen_module_cpu(&m, TargetAbi::SysV).unwrap();
        let elf = write_elf64_x86_64(&res_sysv);
        assert_eq!(&elf[0..4], b"\x7FELF");
        assert_eq!(elf[4], 2); // ELFCLASS64
        assert_eq!(elf[5], 1); // ELFDATA2LSB
        assert_eq!(u16::from_le_bytes([elf[16], elf[17]]), 1);  // ET_REL
        assert_eq!(u16::from_le_bytes([elf[18], elf[19]]), 62); // EM_X86_64
        assert_eq!(u16::from_le_bytes([elf[60], elf[61]]), 5);  // e_shnum
        assert_eq!(u16::from_le_bytes([elf[62], elf[63]]), 4);  // e_shstrndx
        let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
        assert_eq!(elf.len(), shoff + 5 * 64);

        // Validate COFF (Win64)
        let res_win = codegen_module_cpu(&m, TargetAbi::Win64).unwrap();
        let coff = write_coff_x64(&res_win);
        assert_eq!(u16::from_le_bytes([coff[0], coff[1]]), 0x8664); // AMD64
        assert_eq!(u16::from_le_bytes([coff[2], coff[3]]), 1);      // 1 section
        assert_eq!(&coff[20..25], b".text");
    }

    #[test]
    fn optimize_mir_preserves_fib_and_fib_rec_jit_results() {
        // Iterative fib
        let mut m_fib = MirModule::default();
        let fib_insts = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::ConstI64, 1, 0, 0, 0),
            MirInst::new(MirOp::ConstI64, 2, 0, 0, 1),
            MirInst::new(MirOp::ConstI64, 3, 0, 0, 0),
            MirInst::new(MirOp::ConstI64, 4, 0, 0, 1),
            MirInst::new(MirOp::Label, 0, 0, 0, 0),
            MirInst::new(MirOp::CmpLt, 5, 3, 0, 0),
            MirInst::new(MirOp::BrIfZero, 0, 5, 0, 1),
            MirInst::new(MirOp::Add, 6, 1, 2, 0),
            MirInst::new(MirOp::Copy, 1, 2, 0, 0),
            MirInst::new(MirOp::Copy, 2, 6, 0, 0),
            MirInst::new(MirOp::Add, 3, 3, 4, 0),
            MirInst::new(MirOp::Jmp, 0, 0, 0, 0),
            MirInst::new(MirOp::Label, 0, 0, 0, 1),
            MirInst::new(MirOp::Ret, 0, 1, 0, 0),
        ];
        m_fib.func_names.push("fib".into());
        m_fib.funcs.push(MirFuncHeader {
            inst_offset: 0,
            inst_count: fib_insts.len() as u32,
            param_count: 1,
            reg_count: 7,
            flags: 0,
        });
        m_fib.insts = fib_insts;
        optimize_mir_module(&mut m_fib);
        let res_fib = codegen_module_cpu(&m_fib, TargetAbi::host_default()).unwrap();

        // Recursive fib_rec
        let mut m_rec = MirModule::default();
        let rec_insts = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::ConstI64, 1, 0, 0, 1),
            MirInst::new(MirOp::CmpLe, 2, 0, 1, 0),
            MirInst::new(MirOp::BrIfZero, 0, 2, 0, 0),
            MirInst::new(MirOp::Ret, 0, 0, 0, 0),
            MirInst::new(MirOp::Label, 0, 0, 0, 0),
            MirInst::new(MirOp::Sub, 3, 0, 1, 0),
            MirInst::new(MirOp::Arg, 0, 3, 0, 0),
            MirInst::new(MirOp::Call, 4, 0, 0, 0),
            MirInst::new(MirOp::ConstI64, 5, 0, 0, 2),
            MirInst::new(MirOp::Sub, 6, 0, 5, 0),
            MirInst::new(MirOp::Arg, 0, 6, 0, 0),
            MirInst::new(MirOp::Call, 7, 0, 0, 0),
            MirInst::new(MirOp::Add, 8, 4, 7, 0),
            MirInst::new(MirOp::Ret, 0, 8, 0, 0),
        ];
        m_rec.func_names.push("fib_rec".into());
        m_rec.funcs.push(MirFuncHeader {
            inst_offset: 0,
            inst_count: rec_insts.len() as u32,
            param_count: 1,
            reg_count: 9,
            flags: 0,
        });
        m_rec.insts = rec_insts;
        optimize_mir_module(&mut m_rec);
        let res_rec = codegen_module_cpu(&m_rec, TargetAbi::host_default()).unwrap();

        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            assert_eq!(jit_exec_i64(&res_fib, "fib", &[0]).unwrap(), 0);
            assert_eq!(jit_exec_i64(&res_fib, "fib", &[10]).unwrap(), 55);
            assert_eq!(jit_exec_i64(&res_fib, "fib", &[20]).unwrap(), 6765);

            assert_eq!(jit_exec_i64(&res_rec, "fib_rec", &[0]).unwrap(), 0);
            assert_eq!(jit_exec_i64(&res_rec, "fib_rec", &[1]).unwrap(), 1);
            assert_eq!(jit_exec_i64(&res_rec, "fib_rec", &[10]).unwrap(), 55);
            assert_eq!(jit_exec_i64(&res_rec, "fib_rec", &[15]).unwrap(), 610);
        }
    }

    #[test]
    fn optimize_mir_shrinks_redundant_and_constant_expressions() {
        // fn fold_test(x: i64) -> i64 {
        //   let dead = (10 + 20) * 3;
        //   let c = ((6 << 2) ^ 7) + (-4); // (24 ^ 7) - 4 = 31 - 4 = 27
        //   let y = ((x + 0) * 1) | 0;
        //   let z = y * 8;                 // strength-reduced to shl by 3
        //   let w = z + c;
        //   let copy_w = w;
        //   return copy_w;
        // }
        let mut m = MirModule::default();
        let insts = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),       // r0 = x
            MirInst::new(MirOp::ConstI64, 1, 0, 0, 10),   // r1 = 10
            MirInst::new(MirOp::ConstI64, 2, 0, 0, 20),   // r2 = 20
            MirInst::new(MirOp::Add, 3, 1, 2, 0),         // r3 = 30 (dead)
            MirInst::new(MirOp::ConstI64, 4, 0, 0, 3),    // r4 = 3
            MirInst::new(MirOp::Mul, 5, 3, 4, 0),         // r5 = 90 (dead)
            MirInst::new(MirOp::ConstI64, 6, 0, 0, 6),    // r6 = 6
            MirInst::new(MirOp::ConstI64, 7, 0, 0, 2),    // r7 = 2
            MirInst::new(MirOp::Shl, 8, 6, 7, 0),         // r8 = 24
            MirInst::new(MirOp::ConstI64, 9, 0, 0, 7),    // r9 = 7
            MirInst::new(MirOp::BitXor, 10, 8, 9, 0),     // r10 = 31
            MirInst::new(MirOp::ConstI64, 11, 0, 0, 4),   // r11 = 4
            MirInst::new(MirOp::Neg, 12, 11, 0, 0),       // r12 = -4
            MirInst::new(MirOp::Add, 13, 10, 12, 0),      // r13 = 27
            MirInst::new(MirOp::ConstI64, 14, 0, 0, 0),   // r14 = 0
            MirInst::new(MirOp::Add, 15, 0, 14, 0),       // r15 = x + 0
            MirInst::new(MirOp::ConstI64, 16, 0, 0, 1),   // r16 = 1
            MirInst::new(MirOp::Mul, 17, 15, 16, 0),      // r17 = r15 * 1
            MirInst::new(MirOp::BitOr, 18, 17, 14, 0),    // r18 = r17 | 0
            MirInst::new(MirOp::ConstI64, 19, 0, 0, 8),   // r19 = 8
            MirInst::new(MirOp::Mul, 20, 18, 19, 0),      // r20 = x * 8 -> shl x, 3
            MirInst::new(MirOp::Add, 21, 20, 13, 0),      // r21 = r20 + 27
            MirInst::new(MirOp::Copy, 22, 21, 0, 0),      // r22 = r21
            MirInst::new(MirOp::Ret, 0, 22, 0, 0),        // return r22
        ];
        let orig_len = insts.len();
        m.func_names.push("fold_test".into());
        m.funcs.push(MirFuncHeader {
            inst_offset: 0,
            inst_count: orig_len as u32,
            param_count: 1,
            reg_count: 23,
            flags: 0,
        });
        m.insts = insts;

        let unopt_res = codegen_module_cpu(&m, TargetAbi::host_default()).unwrap();
        optimize_mir_module(&mut m);
        assert!(
            m.insts.len() <= 7,
            "expected <= 7 MIR insts after opt (was {orig_len}), got {}: {:?}",
            m.insts.len(),
            m.insts
        );
        assert_eq!(m.funcs[0].inst_offset, 0);
        assert_eq!(m.funcs[0].inst_count as usize, m.insts.len());
        assert!(
            m.insts.iter().any(|i| i.op == MirOp::Shl as u16),
            "expected Mul(x, 8) to strength-reduce to Shl"
        );
        assert!(
            !m.insts.iter().any(|i| i.op == MirOp::Mul as u16),
            "expected all Mul instructions to be eliminated"
        );

        let opt_res = codegen_module_cpu(&m, TargetAbi::host_default()).unwrap();
        assert!(
            opt_res.code.len() < unopt_res.code.len(),
            "expected smaller x86-64 code: opt={} vs unopt={}",
            opt_res.code.len(),
            unopt_res.code.len()
        );
        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            for x in [-100i64, -1, 0, 5, 42] {
                let expected = x * 8 + 27;
                assert_eq!(jit_exec_i64(&unopt_res, "fold_test", &[x]).unwrap(), expected);
                assert_eq!(jit_exec_i64(&opt_res, "fold_test", &[x]).unwrap(), expected);
            }
        }
    }

    #[test]
    fn jit_executes_load8_store8_and_load32_store32() {
        // fn rw_subword(p8: *mut u8, p32: *mut u32) -> i64 {
        //   let b = *p8;        // zero-extended u8 (0xFF -> 255)
        //   let w = *p32;       // zero-extended u32 (0xDEAD_BEEF -> 0x0000_0000_DEAD_BEEF)
        //   *p8 = (b ^ 0xAA);
        //   *p32 = (w + 1);
        //   return b + w;
        // }
        let mut m = MirModule::default();
        let insts = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),       // r0 = p8
            MirInst::new(MirOp::Param, 1, 0, 0, 1),       // r1 = p32
            MirInst::new(MirOp::Load8, 2, 0, 0, 0),       // r2 = *(u8*)r0
            MirInst::new(MirOp::Load32, 3, 1, 0, 0),      // r3 = *(u32*)r1
            MirInst::new(MirOp::ConstI64, 4, 0, 0, 0xAA), // r4 = 0xAA
            MirInst::new(MirOp::BitXor, 5, 2, 4, 0),      // r5 = r2 ^ 0xAA
            MirInst::new(MirOp::Store8, 0, 0, 5, 0),      // *(u8*)r0 = r5 as u8
            MirInst::new(MirOp::ConstI64, 6, 0, 0, 1),    // r6 = 1
            MirInst::new(MirOp::Add, 7, 3, 6, 0),         // r7 = r3 + 1
            MirInst::new(MirOp::Store32, 0, 1, 7, 0),     // *(u32*)r1 = r7 as u32
            MirInst::new(MirOp::Add, 8, 2, 3, 0),         // r8 = r2 + r3
            MirInst::new(MirOp::Ret, 0, 8, 0, 0),
        ];
        m.func_names.push("rw_subword".into());
        m.funcs.push(MirFuncHeader {
            inst_offset: 0,
            inst_count: insts.len() as u32,
            param_count: 2,
            reg_count: 9,
            flags: 0,
        });
        m.insts = insts;

        // Ensure optimize_mir_module preserves Store8/Store32 side effects.
        optimize_mir_module(&mut m);
        assert!(m.insts.iter().any(|i| i.op == MirOp::Store8 as u16));
        assert!(m.insts.iter().any(|i| i.op == MirOp::Store32 as u16));

        let res = codegen_module_cpu(&m, TargetAbi::host_default()).unwrap();
        let _sysv = codegen_module_cpu(&m, TargetAbi::SysV).unwrap();

        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            let mut bytes: [u8; 4] = [0xFF, 0x11, 0x22, 0x33];
            let mut words: [u32; 2] = [0xDEAD_BEEF, 0xCAFE_BABE];
            let ret = jit_exec_i64(
                &res,
                "rw_subword",
                &[bytes.as_mut_ptr() as i64, words.as_mut_ptr() as i64],
            )
            .unwrap();
            assert_eq!(ret, 0xFFi64 + 0xDEAD_BEEFi64);
            // Adjacent bytes/words must be untouched!
            assert_eq!(bytes, [0x55, 0x11, 0x22, 0x33]);
            assert_eq!(words, [0xDEAD_BEF0, 0xCAFE_BABE]);
        }
    }

    #[test]
    fn jit_executes_f64_sse2_arithmetic_and_nan_safe_cmp() {
        let mut m = MirModule::default();

        // fn f64_formula(a: i64, b: i64) -> i64 {
        //   // (((a as f64) + (b as f64)) * 3.5 - 1.25) / 2.0 -> as i64
        // }
        let f1 = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::Param, 1, 0, 0, 1),
            MirInst::new(MirOp::I64ToF64, 2, 0, 0, 0),
            MirInst::new(MirOp::I64ToF64, 3, 1, 0, 0),
            MirInst::new(MirOp::FAdd64, 4, 2, 3, 0),
            MirInst::new(MirOp::ConstI64, 5, 0, 0, 3.5f64.to_bits() as i64),
            MirInst::new(MirOp::FMul64, 6, 4, 5, 0),
            MirInst::new(MirOp::ConstI64, 7, 0, 0, 1.25f64.to_bits() as i64),
            MirInst::new(MirOp::FSub64, 8, 6, 7, 0),
            MirInst::new(MirOp::ConstI64, 9, 0, 0, 2.0f64.to_bits() as i64),
            MirInst::new(MirOp::FDiv64, 10, 8, 9, 0),
            MirInst::new(MirOp::F64ToI64, 11, 10, 0, 0),
            MirInst::new(MirOp::Ret, 0, 11, 0, 0),
        ];

        // fn f64_lt_bits(a_bits: i64, b_bits: i64) -> i64 { (a < b) as i64 }
        let f2 = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::Param, 1, 0, 0, 1),
            MirInst::new(MirOp::FCmpLt64, 2, 0, 1, 0),
            MirInst::new(MirOp::Ret, 0, 2, 0, 0),
        ];

        m.func_names.push("f64_formula".into());
        m.funcs.push(MirFuncHeader {
            inst_offset: 0,
            inst_count: f1.len() as u32,
            param_count: 2,
            reg_count: 12,
            flags: 0,
        });
        let f2_off = f1.len() as u32;
        m.func_names.push("f64_lt_bits".into());
        m.funcs.push(MirFuncHeader {
            inst_offset: f2_off,
            inst_count: f2.len() as u32,
            param_count: 2,
            reg_count: 3,
            flags: 0,
        });
        m.insts.extend(f1);
        m.insts.extend(f2);

        optimize_mir_module(&mut m);
        let res = codegen_module_cpu(&m, TargetAbi::host_default()).unwrap();
        let _sysv = codegen_module_cpu(&m, TargetAbi::SysV).unwrap();

        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            // (((10 + 5) * 3.5) - 1.25) / 2.0 = (52.5 - 1.25) / 2.0 = 25.625 -> 25
            assert_eq!(jit_exec_i64(&res, "f64_formula", &[10, 5]).unwrap(), 25);
            // (((-10 + -4) * 3.5) - 1.25) / 2.0 = (-49.0 - 1.25) / 2.0 = -25.125 -> -25
            assert_eq!(jit_exec_i64(&res, "f64_formula", &[-10, -4]).unwrap(), -25);

            let lt = |a: f64, b: f64| -> i64 {
                jit_exec_i64(&res, "f64_lt_bits", &[a.to_bits() as i64, b.to_bits() as i64])
                    .unwrap()
            };
            assert_eq!(lt(1.5, 2.5), 1);
            assert_eq!(lt(2.5, 1.5), 0);
            assert_eq!(lt(2.5, 2.5), 0);
            assert_eq!(lt(-0.0, 0.0), 0);
            assert_eq!(lt(-1.0, 0.0), 1);
            // IEEE-754 NaN comparisons must ALL return 0 (false)
            assert_eq!(lt(f64::NAN, 1.0), 0);
            assert_eq!(lt(1.0, f64::NAN), 0);
            assert_eq!(lt(f64::NAN, f64::NAN), 0);
        }
    }

    #[test]
    fn wave6_o2_cse_cfg_inlining_rotr32_and_licm_mmio_safety() {
        use gpurustc_ir::OptLevel;

        // 1. Leaf-function inlining
        let mut m_inl = MirModule::default();
        let caller = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::Param, 1, 0, 0, 1),
            MirInst::new(MirOp::Arg, 0, 0, 0, 0),
            MirInst::new(MirOp::Arg, 0, 1, 0, 1),
            MirInst::new(MirOp::Call, 2, 0, 0, 1),
            MirInst::new(MirOp::ConstI64, 3, 0, 0, 3),
            MirInst::new(MirOp::Mul, 4, 2, 3, 0),
            MirInst::new(MirOp::Ret, 0, 4, 0, 0),
        ];
        let leaf = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::Param, 1, 0, 0, 1),
            MirInst::new(MirOp::Add, 2, 0, 1, 0),
            MirInst::new(MirOp::Ret, 0, 2, 0, 0),
        ];
        m_inl.func_names = vec!["caller".into(), "leaf_add".into()];
        m_inl.funcs = vec![
            MirFuncHeader { inst_offset: 0, inst_count: caller.len() as u32, param_count: 2, reg_count: 5, flags: 0 },
            MirFuncHeader { inst_offset: caller.len() as u32, inst_count: leaf.len() as u32, param_count: 2, reg_count: 3, flags: 0 },
        ];
        m_inl.insts = [caller, leaf].concat();
        optimize_mir_module_with_level(&mut m_inl, OptLevel::O2);
        let cslice = &m_inl.insts[m_inl.funcs[0].inst_offset as usize..(m_inl.funcs[0].inst_offset + m_inl.funcs[0].inst_count) as usize];
        assert!(!cslice.iter().any(|i| i.op == MirOp::Call as u16), "leaf_add must be inlined");
        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            let r = codegen_module_cpu(&m_inl, TargetAbi::host_default()).unwrap();
            assert_eq!(jit_exec_i64(&r, "caller", &[7, 13]).unwrap(), 60);
        }

        // 2. LICM hoists pure invariant math, NEVER Load32 (MMIO safety!)
        let mut m_licm = MirModule::default();
        let insts = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),    // addr (MMIO)
            MirInst::new(MirOp::Param, 1, 0, 0, 1),    // n
            MirInst::new(MirOp::Param, 2, 0, 0, 2),    // x
            MirInst::new(MirOp::ConstI64, 3, 0, 0, 0), // i = 0
            MirInst::new(MirOp::ConstI64, 4, 0, 0, 0), // acc = 0
            MirInst::new(MirOp::Label, 0, 0, 0, 0),
            MirInst::new(MirOp::CmpLt, 5, 3, 1, 0),
            MirInst::new(MirOp::BrIfZero, 0, 5, 0, 1),
            MirInst::new(MirOp::Mul, 6, 2, 2, 0),      // pure loop-invariant -> HOIST!
            MirInst::new(MirOp::Load32, 7, 0, 0, 0),   // MMIO load -> MUST STAY IN LOOP!
            MirInst::new(MirOp::Add, 8, 6, 7, 0),
            MirInst::new(MirOp::Add, 4, 4, 8, 0),
            MirInst::new(MirOp::ConstI64, 9, 0, 0, 1),
            MirInst::new(MirOp::Add, 3, 3, 9, 0),
            MirInst::new(MirOp::Jmp, 0, 0, 0, 0),
            MirInst::new(MirOp::Label, 0, 0, 0, 1),
            MirInst::new(MirOp::Ret, 0, 4, 0, 0),
        ];
        m_licm.func_names.push("licm_mmio".into());
        m_licm.funcs.push(MirFuncHeader { inst_offset: 0, inst_count: insts.len() as u32, param_count: 3, reg_count: 10, flags: 0 });
        m_licm.insts = insts;
        optimize_mir_module_with_level(&mut m_licm, OptLevel::O2);
        let lbl0 = m_licm.insts.iter().position(|i| i.op == MirOp::Label as u16 && i.imm == 0).unwrap();
        let mul_pos = m_licm.insts.iter().position(|i| i.op == MirOp::Mul as u16).unwrap();
        let ld_pos = m_licm.insts.iter().position(|i| i.op == MirOp::Load32 as u16).unwrap();
        assert!(mul_pos < lbl0, "pure invariant Mul must hoist before Label(0)");
        assert!(ld_pos > lbl0, "Load32 must NEVER hoist out of loop (MMIO safety)");

        // 3. CSE eliminates duplicate commutative Add
        let mut m_cse = MirModule::default();
        let cse_insts = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::Param, 1, 0, 0, 1),
            MirInst::new(MirOp::Add, 2, 0, 1, 0),
            MirInst::new(MirOp::Add, 3, 1, 0, 0), // duplicate commutative
            MirInst::new(MirOp::Mul, 4, 2, 3, 0),
            MirInst::new(MirOp::Ret, 0, 4, 0, 0),
        ];
        m_cse.func_names.push("cse_fn".into());
        m_cse.funcs.push(MirFuncHeader { inst_offset: 0, inst_count: cse_insts.len() as u32, param_count: 2, reg_count: 5, flags: 0 });
        m_cse.insts = cse_insts;
        optimize_mir_module_with_level(&mut m_cse, OptLevel::O2);
        assert_eq!(m_cse.insts.iter().filter(|i| i.op == MirOp::Add as u16).count(), 1);
        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            let r = codegen_module_cpu(&m_cse, TargetAbi::host_default()).unwrap();
            assert_eq!(jit_exec_i64(&r, "cse_fn", &[6, 4]).unwrap(), 100);
            // Leaf frame-pointer omission check: must NOT start with `push rbp; mov rbp, rsp` (55 48 89 E5)
            assert_ne!(&r.code[0..4], &[0x55, 0x48, 0x89, 0xE5], "leaf with 0 spills must omit frame pointer");
        }

        // 4. Rotr32 recognition + execution parity (including sh=0 zero-extension)
        let mut m_rot = MirModule::default();
        let rot_insts = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::ConstI64, 1, 0, 0, 0xFFFF_FFFF),
            MirInst::new(MirOp::BitAnd, 2, 0, 1, 0),
            MirInst::new(MirOp::ConstI64, 3, 0, 0, 6),
            MirInst::new(MirOp::Shr, 4, 2, 3, 0),
            MirInst::new(MirOp::ConstI64, 5, 0, 0, 26),
            MirInst::new(MirOp::Shl, 6, 2, 5, 0),
            MirInst::new(MirOp::BitAnd, 7, 6, 1, 0),
            MirInst::new(MirOp::BitOr, 8, 4, 7, 0),
            MirInst::new(MirOp::Ret, 0, 8, 0, 0),
        ];
        m_rot.func_names.push("rotr6".into());
        m_rot.funcs.push(MirFuncHeader { inst_offset: 0, inst_count: rot_insts.len() as u32, param_count: 1, reg_count: 9, flags: 0 });
        m_rot.insts = rot_insts;
        optimize_mir_module_with_level(&mut m_rot, OptLevel::O2);
        assert!(m_rot.insts.iter().any(|i| i.op == MirOp::Rotr32 as u16 && i.imm == 6));
        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            let r = codegen_module_cpu(&m_rot, TargetAbi::host_default()).unwrap();
            let inp = 0x1234_5678u32;
            assert_eq!(jit_exec_i64(&r, "rotr6", &[inp as i64]).unwrap(), inp.rotate_right(6) as i64);
        }

        // 5. Stress LEA SIB/disp8 encoding specifically covering r12 & r13 (lots of hot vregs!)
        let mut m_lea = MirModule::default();
        let mut li = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::Param, 1, 0, 0, 1),
        ];
        for v in 2u16..10u16 {
            li.push(MirInst::new(MirOp::ConstI64, 20 + v, 0, 0, v as i64 + 1));
            li.push(MirInst::new(MirOp::Add, v, 0, 20 + v, 0));
        }
        li.push(MirInst::new(MirOp::ConstI64, 30, 0, 0, 3));
        li.push(MirInst::new(MirOp::ConstI64, 31, 0, 0, 5));
        li.push(MirInst::new(MirOp::ConstI64, 32, 0, 0, 9));
        li.push(MirInst::new(MirOp::Mul, 10, 4, 30, 0)); // likely hits r12/r13!
        li.push(MirInst::new(MirOp::Mul, 11, 5, 31, 0));
        li.push(MirInst::new(MirOp::Mul, 12, 6, 32, 0));
        li.push(MirInst::new(MirOp::Add, 13, 10, 11, 0));
        li.push(MirInst::new(MirOp::Add, 14, 13, 12, 0));
        // Add extra uses of 2..9 to force all 10 into r10,r11,r8,r9,rbx,r12,r13,r14,r15,rsi/rdi
        let mut acc = 14u16;
        for v in 2u16..10u16 {
            let nxt = 40 + v;
            li.push(MirInst::new(MirOp::Add, nxt, acc, v, 0));
            acc = nxt;
        }
        li.push(MirInst::new(MirOp::Ret, 0, acc, 0, 0));
        m_lea.func_names.push("lea_sib_stress".into());
        m_lea.funcs.push(MirFuncHeader { inst_offset: 0, inst_count: li.len() as u32, param_count: 2, reg_count: 60, flags: 0 });
        m_lea.insts = li;
        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        {
            let r = codegen_module_cpu(&m_lea, TargetAbi::host_default()).unwrap();
            let a = 10i64;
            let vs: Vec<i64> = (2..10).map(|v| a + v + 1).collect();
            let exp = vs[2] * 3 + vs[3] * 5 + vs[4] * 9 + vs.iter().sum::<i64>();
            assert_eq!(jit_exec_i64(&r, "lea_sib_stress", &[a, 0]).unwrap(), exp);
        }

        // 6. Test direct emit_lea_ri/rr/scale_self encoding on r12 & r13 directly
        let mut direct_buf = Vec::new();
        emit_lea_ri(&mut direct_buf, 0, 12, 7);
        assert_eq!(&direct_buf, &[0x49, 0x8D, 0x44, 0x24, 0x07]); // lea rax, [r12 + 7]
        direct_buf.clear();
        emit_lea_rr(&mut direct_buf, 0, 13, 13);
        assert_eq!(&direct_buf, &[0x4B, 0x8D, 0x44, 0x2D, 0x00]); // lea rax, [r13 + r13 + 0]
        direct_buf.clear();
        emit_lea_scale_self(&mut direct_buf, 0, 13, 2);
        assert_eq!(&direct_buf, &[0x4B, 0x8D, 0x44, 0xAD, 0x00]); // lea rax, [r13 + r13*4 + 0]
    }

    #[test]
    fn wave7_mcu_rv32_and_thumb2_emu_parity_mmio_and_elf32() {
        use gpurustc_ir::CODEGEN_STATUS_UNSUPPORTED_64BIT_ON_MCU;

        // Build module with: fib(n), helper/caller (multi-fn call), gpio_rw (MMIO 8/16/32),
        // bitops (ShrU, Rotr32, Rem), and unsupported_f64 (must get status 10 on MCU).
        let fib = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::ConstI64, 1, 0, 0, 0),
            MirInst::new(MirOp::ConstI64, 2, 0, 0, 1),
            MirInst::new(MirOp::ConstI64, 3, 0, 0, 0),
            MirInst::new(MirOp::ConstI64, 4, 0, 0, 1),
            MirInst::new(MirOp::Label, 0, 0, 0, 0),
            MirInst::new(MirOp::CmpLt, 5, 3, 0, 0),
            MirInst::new(MirOp::BrIfZero, 0, 5, 0, 1),
            MirInst::new(MirOp::Add, 6, 1, 2, 0),
            MirInst::new(MirOp::Copy, 1, 2, 0, 0),
            MirInst::new(MirOp::Copy, 2, 6, 0, 0),
            MirInst::new(MirOp::Add, 3, 3, 4, 0),
            MirInst::new(MirOp::Jmp, 0, 0, 0, 0),
            MirInst::new(MirOp::Label, 0, 0, 0, 1),
            MirInst::new(MirOp::Ret, 0, 1, 0, 0),
        ];
        let fib_rec = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::ConstI64, 1, 0, 0, 1),
            MirInst::new(MirOp::CmpLe, 2, 0, 1, 0),
            MirInst::new(MirOp::BrIfZero, 0, 2, 0, 0),
            MirInst::new(MirOp::Ret, 0, 0, 0, 0),
            MirInst::new(MirOp::Label, 0, 0, 0, 0),
            MirInst::new(MirOp::Sub, 3, 0, 1, 0),
            MirInst::new(MirOp::Arg, 0, 3, 0, 0),
            MirInst::new(MirOp::Call, 4, 0, 0, 1),
            MirInst::new(MirOp::ConstI64, 5, 0, 0, 2),
            MirInst::new(MirOp::Sub, 6, 0, 5, 0),
            MirInst::new(MirOp::Arg, 0, 6, 0, 0),
            MirInst::new(MirOp::Call, 7, 0, 0, 1),
            MirInst::new(MirOp::Add, 8, 4, 7, 0),
            MirInst::new(MirOp::Ret, 0, 8, 0, 0),
        ];
        let mmio_rw = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0), // base addr (0x4002_0000)
            MirInst::new(MirOp::Param, 1, 0, 0, 1), // set mask
            MirInst::new(MirOp::Load32, 2, 0, 0, 0),
            MirInst::new(MirOp::BitOr, 3, 2, 1, 0),
            MirInst::new(MirOp::Store32, 0, 0, 3, 0),
            MirInst::new(MirOp::ConstI64, 4, 0, 0, 4),
            MirInst::new(MirOp::Add, 5, 0, 4, 0),
            MirInst::new(MirOp::Store16, 0, 5, 3, 0),
            MirInst::new(MirOp::Load16, 6, 5, 0, 0),
            MirInst::new(MirOp::Ret, 0, 6, 0, 0),
        ];
        let bitops = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::Param, 1, 0, 0, 1),
            MirInst::new(MirOp::ConstI64, 2, 0, 0, 5),
            MirInst::new(MirOp::ShrU, 3, 0, 2, 0),
            MirInst::new(MirOp::Rotr32, 4, 0, 0, 7),
            MirInst::new(MirOp::BitXor, 5, 3, 4, 0),
            MirInst::new(MirOp::Rem, 6, 5, 1, 0),
            MirInst::new(MirOp::Ret, 0, 6, 0, 0),
        ];
        let bad_f64 = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::FAdd64, 1, 0, 0, 0),
            MirInst::new(MirOp::Ret, 0, 1, 0, 0),
        ];

        let mut m = MirModule::default();
        let mut off = 0u32;
        for (name, insts, params, regs) in [
            ("fib", fib, 1u16, 7u16),
            ("fib_rec", fib_rec, 1u16, 9u16),
            ("mmio_rw", mmio_rw, 2u16, 7u16),
            ("bitops", bitops, 2u16, 7u16),
            ("bad_f64", bad_f64, 1u16, 2u16),
        ] {
            m.func_names.push(name.into());
            m.funcs.push(MirFuncHeader { inst_offset: off, inst_count: insts.len() as u32, param_count: params, reg_count: regs, flags: 0 });
            off += insts.len() as u32;
            m.insts.extend(insts);
        }

        for abi in [TargetAbi::Riscv32Imac, TargetAbi::Thumbv7em] {
            let res = codegen_module_cpu(&m, abi).expect("MCU codegen");
            assert_eq!(res.metas[4].status, CODEGEN_STATUS_UNSUPPORTED_64BIT_ON_MCU);
            assert_eq!(res.metas[4].code_len, 0);

            // ELF32 validation
            let elf = write_elf32_object(&res).expect("ELF32 emit");
            assert_eq!(&elf[0..4], b"\x7fELF");
            assert_eq!(elf[4], 1, "must be ELFCLASS32");
            let e_machine = u16::from_le_bytes([elf[18], elf[19]]);
            let e_flags = u32::from_le_bytes(elf[36..40].try_into().unwrap());
            if abi.is_riscv32() {
                assert_eq!(e_machine, 243, "EM_RISCV");
                assert_eq!(e_flags & 1, 1, "EF_RISCV_RVC");
            } else {
                assert_eq!(e_machine, 40, "EM_ARM");
                assert_eq!(e_flags, 0x0500_0000, "EF_ARM_EABI_VER5");
                // Verify Thumb interworking LSB on first global symbol in SHT_SYMTAB
                let shoff = u32::from_le_bytes(elf[32..36].try_into().unwrap()) as usize;
                let shnum = u16::from_le_bytes([elf[48], elf[49]]) as usize;
                let mut symtab_off = None;
                for s_idx in 0..shnum {
                    let base = shoff + s_idx * 40;
                    let sh_type = u32::from_le_bytes(elf[base + 4..base + 8].try_into().unwrap());
                    if sh_type == 2 {
                        symtab_off = Some(u32::from_le_bytes(elf[base + 16..base + 20].try_into().unwrap()) as usize);
                        break;
                    }
                }
                let symtab_off = symtab_off.expect("SHT_SYMTAB present");
                let sym0_val = u32::from_le_bytes(elf[symtab_off + 16 + 4..symtab_off + 16 + 8].try_into().unwrap());
                assert_eq!(sym0_val & 1, 1, "ARM STT_FUNC st_value must have Thumb LSB set");
            }

            // Instruction-level execution checks via built-in MCU emulator
            let mut mmio = emu_mcu::MmioBank::default();
            assert_eq!(emu_mcu::emu_exec_i32(&res, "fib", &[20], &mut mmio).unwrap(), 6765);
            assert_eq!(emu_mcu::emu_exec_i32(&res, "fib_rec", &[10], &mut mmio).unwrap(), 55);

            // Virtual STM32 GPIOA_ODR MMIO read/write verification (32-bit & 16-bit!)
            mmio.regs.insert(0x4002_0000, 0x0000_00A0);
            let out = emu_mcu::emu_exec_i32(&res, "mmio_rw", &[0x4002_0000u32 as i32, 0x0000_1205], &mut mmio).unwrap();
            assert_eq!(out, 0x12A5);
            assert_eq!(mmio.regs.get(&0x4002_0000).copied().unwrap(), 0x12A5);
            assert!(mmio.writes.iter().any(|&(a, v, w)| a == 0x4002_0004 && v == 0x12A5 && w == 2));

            let x = 0xDEAD_BEEFu32;
            let expected = (((x >> 5) ^ x.rotate_right(7)) as i32) % 97;
            assert_eq!(emu_mcu::emu_exec_i32(&res, "bitops", &[x as i32, 97], &mut mmio).unwrap(), expected);
        }
    }

    #[test]
    fn wave8_unsigned_fence_compact_and_per_fn_elf32() {
        let unsigned_ops = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::Param, 1, 0, 0, 1),
            MirInst::new(MirOp::DivU, 2, 0, 1, 0),
            MirInst::new(MirOp::RemU, 3, 0, 1, 0),
            MirInst::new(MirOp::CmpGtU, 4, 0, 1, 0),
            MirInst::new(MirOp::CmpLtU, 5, 1, 0, 0),
            MirInst::new(MirOp::Fence, 0, 0, 0, 0),
            MirInst::new(MirOp::Add, 6, 2, 3, 0),
            MirInst::new(MirOp::Add, 7, 4, 5, 0),
            MirInst::new(MirOp::Add, 0, 6, 7, 0),
            MirInst::new(MirOp::Ret, 0, 0, 0, 0),
        ];
        let pow2_u = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::ConstI64, 1, 0, 0, 16),
            MirInst::new(MirOp::DivU, 2, 0, 1, 0),
            MirInst::new(MirOp::ConstI64, 3, 0, 0, 7),
            MirInst::new(MirOp::Add, 4, 2, 3, 0),
            MirInst::new(MirOp::ConstI64, 5, 0, 0, 8),
            MirInst::new(MirOp::RemU, 6, 4, 5, 0),
            MirInst::new(MirOp::Ret, 0, 6, 0, 0),
        ];
        let caller = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::Arg, 0, 0, 0, 0),
            MirInst::new(MirOp::Call, 1, 0, 0, 1), // calls pow2_u
            MirInst::new(MirOp::Ret, 0, 1, 0, 0),
        ];
        let mut m = MirModule::default();
        let mut off = 0u32;
        for (name, insts, params, regs) in [
            ("unsigned_ops", unsigned_ops, 2u16, 8u16),
            ("pow2_u", pow2_u, 1u16, 7u16),
            ("caller", caller, 1u16, 2u16),
        ] {
            m.func_names.push(name.into());
            m.funcs.push(MirFuncHeader { inst_offset: off, inst_count: insts.len() as u32, param_count: params, reg_count: regs, flags: 0 });
            off += insts.len() as u32;
            m.insts.extend(insts);
        }
        optimize_mir_module_with_level(&mut m, gpurustc_ir::OptLevel::Os);

        // Verify x86-64 JIT unsigned + fence parity
        let x64_res = codegen_module_cpu(&m, TargetAbi::host_default()).expect("x64 codegen");
        let a_u = 0xFFFF_FFFEu32;
        let b_u = 3u32;
        let exp_u = (a_u / b_u) + (a_u % b_u) + (a_u > b_u) as u32 + (b_u < a_u) as u32;
        let got_x64 = jit_exec_i64(&x64_res, "unsigned_ops", &[a_u as i64, b_u as i64]).unwrap();
        assert_eq!(got_x64 as u32, exp_u);
        assert_eq!(jit_exec_i64(&x64_res, "caller", &[0x123]).unwrap(), (((0x123u32 / 16) + 7) % 8) as i64);

        // Verify MCU emitters (RVC + Thumb-1 + unsigned + fence + per-fn ELF32 sections & relocs)
        for abi in [TargetAbi::Riscv32Imac, TargetAbi::Thumbv7em] {
            let res = codegen_module_cpu(&m, abi).expect("MCU codegen");
            let mut mmio = emu_mcu::MmioBank::default();
            let got = emu_mcu::emu_exec_i32(&res, "unsigned_ops", &[a_u as i32, b_u as i32], &mut mmio).unwrap();
            assert_eq!(got as u32, exp_u);
            assert_eq!(emu_mcu::emu_exec_i32(&res, "pow2_u", &[0x123], &mut mmio).unwrap(), (((0x123u32 / 16) + 7) % 8) as i32);
            assert_eq!(emu_mcu::emu_exec_i32(&res, "caller", &[0x123], &mut mmio).unwrap(), (((0x123u32 / 16) + 7) % 8) as i32);
            // Compact leaf pow2_u should be tiny (<= 16 bytes with zero prologue/epilogue!)
            assert!(res.metas[1].code_len <= 16, "{abi:?} pow2_u size={} B too large", res.metas[1].code_len);

            let elf = write_elf32_object(&res).expect("ELF32 per-fn emit");
            let shoff = u32::from_le_bytes(elf[32..36].try_into().unwrap()) as usize;
            let shnum = u16::from_le_bytes([elf[48], elf[49]]) as usize;
            let shstrndx = u16::from_le_bytes([elf[50], elf[51]]) as usize;
            let shstr_base = shoff + shstrndx * 40;
            let shstr_off = u32::from_le_bytes(elf[shstr_base + 16..shstr_base + 20].try_into().unwrap()) as usize;
            let mut names = Vec::new();
            let mut has_rel = false;
            for si in 0..shnum {
                let sb = shoff + si * 40;
                let noff = u32::from_le_bytes(elf[sb..sb + 4].try_into().unwrap()) as usize;
                let stype = u32::from_le_bytes(elf[sb + 4..sb + 8].try_into().unwrap());
                if stype == 4 || stype == 9 { has_rel = true; }
                let end = elf[shstr_off + noff..].iter().position(|&b| b == 0).unwrap();
                names.push(String::from_utf8_lossy(&elf[shstr_off + noff..shstr_off + noff + end]).to_string());
            }
            assert!(names.contains(&".text.unsigned_ops".to_string()));
            assert!(names.contains(&".text.pow2_u".to_string()));
            assert!(names.contains(&".text.caller".to_string()));
            assert!(has_rel, "{abi:?} missing call relocation section: {names:?}");
        }
    }

    #[test]
    fn wave10b_os_compact_rvc_thumb_and_emu_parity() {
        // 1. c.lui constants (0x8000, -0x8000, 0xFFFF) + 0 - x -> Neg + leaf early c.ret / bx lr
        let clui_and_neg = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::ConstI64, 1, 0, 0, 0),
            MirInst::new(MirOp::Sub, 2, 1, 0, 0), // 0 - x -> Neg
            MirInst::new(MirOp::ConstI64, 3, 0, 0, 0x8000),
            MirInst::new(MirOp::CmpGt, 4, 2, 3, 0),
            MirInst::new(MirOp::BrIfZero, 0, 4, 0, 0),
            MirInst::new(MirOp::ConstI64, 5, 0, 0, 0x8000),
            MirInst::new(MirOp::Jmp, 0, 0, 0, 2),
            MirInst::new(MirOp::Label, 0, 0, 0, 0),
            MirInst::new(MirOp::ConstI64, 6, 0, 0, -0x8000),
            MirInst::new(MirOp::CmpLt, 7, 2, 6, 0),
            MirInst::new(MirOp::BrIfZero, 0, 7, 0, 1),
            MirInst::new(MirOp::ConstI64, 5, 0, 0, -0x8000),
            MirInst::new(MirOp::Jmp, 0, 0, 0, 2),
            MirInst::new(MirOp::Label, 0, 0, 0, 1),
            MirInst::new(MirOp::Copy, 5, 2, 0, 0),
            MirInst::new(MirOp::Label, 0, 0, 0, 2),
            MirInst::new(MirOp::ConstI64, 8, 0, 0, 0xFFFF),
            MirInst::new(MirOp::BitAnd, 9, 5, 8, 0),
            MirInst::new(MirOp::Ret, 0, 9, 0, 0),
        ];

        // 2. Counted 0..8 loop + CRC32-style diamond common prefix + large constant hoist
        let crc_style = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::Param, 1, 0, 0, 1),
            MirInst::new(MirOp::ConstI64, 2, 0, 0, 0xFF),
            MirInst::new(MirOp::BitAnd, 3, 1, 2, 0),
            MirInst::new(MirOp::BitXor, 4, 0, 3, 0),
            MirInst::new(MirOp::ConstI64, 5, 0, 0, 0), // i = 0
            MirInst::new(MirOp::Label, 0, 0, 0, 0),    // L_head
            MirInst::new(MirOp::ConstI64, 6, 0, 0, 8),
            MirInst::new(MirOp::CmpLtU, 7, 5, 6, 0),
            MirInst::new(MirOp::BrIfZero, 0, 7, 0, 3), // L_exit
            MirInst::new(MirOp::ConstI64, 8, 0, 0, 1),
            MirInst::new(MirOp::BitAnd, 9, 4, 8, 0),
            MirInst::new(MirOp::BrIfZero, 0, 9, 0, 1), // L_else
            MirInst::new(MirOp::ConstI64, 10, 0, 0, 1),
            MirInst::new(MirOp::ShrU, 11, 4, 10, 0),
            MirInst::new(MirOp::ConstI64, 12, 0, 0, 0xEDB8_8320u32 as i64),
            MirInst::new(MirOp::BitXor, 13, 11, 12, 0),
            MirInst::new(MirOp::Copy, 4, 13, 0, 0),
            MirInst::new(MirOp::Jmp, 0, 0, 0, 2), // L_join
            MirInst::new(MirOp::Label, 0, 0, 0, 1), // L_else
            MirInst::new(MirOp::ConstI64, 14, 0, 0, 1),
            MirInst::new(MirOp::ShrU, 15, 4, 14, 0),
            MirInst::new(MirOp::Copy, 4, 15, 0, 0),
            MirInst::new(MirOp::Label, 0, 0, 0, 2), // L_join
            MirInst::new(MirOp::ConstI64, 16, 0, 0, 1),
            MirInst::new(MirOp::Add, 17, 5, 16, 0),
            MirInst::new(MirOp::Copy, 5, 17, 0, 0),
            MirInst::new(MirOp::Jmp, 0, 0, 0, 0),
            MirInst::new(MirOp::Label, 0, 0, 0, 3), // L_exit
            MirInst::new(MirOp::Ret, 0, 4, 0, 0),
        ];

        // 3. Leaf early return + forward c.j / b.n / c.beqz / b<cc>.n
        let early_ret = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::ConstI64, 1, 0, 0, 0),
            MirInst::new(MirOp::CmpEq, 2, 0, 1, 0),
            MirInst::new(MirOp::BrIfZero, 0, 2, 0, 0),
            MirInst::new(MirOp::ConstI64, 3, 0, 0, 42),
            MirInst::new(MirOp::Jmp, 0, 0, 0, 1),
            MirInst::new(MirOp::Label, 0, 0, 0, 0),
            MirInst::new(MirOp::ConstI64, 4, 0, 0, 7),
            MirInst::new(MirOp::Add, 3, 0, 4, 0),
            MirInst::new(MirOp::Label, 0, 0, 0, 1),
            MirInst::new(MirOp::Ret, 0, 3, 0, 0),
        ];

        let mut expected_crc = 0xFFFF_FFFFu32 ^ 0x31u32;
        for _ in 0..8 {
            expected_crc = if (expected_crc & 1) != 0 {
                (expected_crc >> 1) ^ 0xEDB8_8320
            } else {
                expected_crc >> 1
            };
        }

        for abi in [TargetAbi::Riscv32Imac, TargetAbi::Thumbv7em, TargetAbi::Thumbv6m] {
            let mut m = MirModule::default();
            let mut off = 0u32;
            for (name, insts, params, regs) in [
                ("clui_and_neg", clui_and_neg.clone(), 1u16, 10u16),
                ("crc_style", crc_style.clone(), 2u16, 18u16),
                ("early_ret", early_ret.clone(), 1u16, 5u16),
            ] {
                m.func_names.push(name.into());
                m.funcs.push(MirFuncHeader {
                    inst_offset: off,
                    inst_count: insts.len() as u32,
                    param_count: params,
                    reg_count: regs,
                    flags: 0,
                });
                off += insts.len() as u32;
                m.insts.extend(insts);
            }
            optimize_mir_module_with_level(&mut m, gpurustc_ir::OptLevel::Os);
            strip_64bit_norm_for_mcu_abi(&mut m, abi);

            let res = codegen_module_cpu(&m, abi).expect("wave10b MCU codegen");
            let mut mmio = emu_mcu::MmioBank::default();

            for inp in [-50_000i32, -100, 0, 1234, 50_000] {
                let neg = inp.wrapping_neg().clamp(-0x8000, 0x8000) & 0xFFFF;
                assert_eq!(
                    emu_mcu::emu_exec_i32(&res, "clui_and_neg", &[inp], &mut mmio).unwrap(),
                    neg,
                    "{abi:?} clui_and_neg({inp})"
                );
            }
            assert_eq!(
                emu_mcu::emu_exec_i32(&res, "crc_style", &[0xFFFF_FFFFu32 as i32, 0x31], &mut mmio)
                    .unwrap() as u32,
                expected_crc,
                "{abi:?} crc_style"
            );
            assert_eq!(
                emu_mcu::emu_exec_i32(&res, "early_ret", &[0], &mut mmio).unwrap(),
                42
            );
            assert_eq!(
                emu_mcu::emu_exec_i32(&res, "early_ret", &[10], &mut mmio).unwrap(),
                17
            );

            // Confirm RV32 emits c.lui and compact CRC loop
            let crc_len = res.metas[1].code_len;
            if abi == TargetAbi::Riscv32Imac {
                assert!(crc_len <= 44, "RV32 crc_style len={crc_len} B");
            } else if abi == TargetAbi::Thumbv7em {
                assert!(crc_len <= 52, "Thumb-2 crc_style len={crc_len} B");
            } else {
                assert!(crc_len <= 64, "Thumb-1 (v6-M) crc_style len={crc_len} B");
            }
            // Verify early_ret is compact (zero prologue/epilogue)
            assert!(
                res.metas[2].code_len <= 18,
                "{abi:?} early_ret len={} B",
                res.metas[2].code_len
            );
        }
    }

    #[test]
    fn wave11_thumbv6m_cortex_m0_pure_thumb1_and_emu_parity() {
        // Test pure ARMv6-M Thumb-1: dynamic shifts (incl. dst==rhs), 32-bit constants
        // (0x4800_0800 GPIOC base, 0xEDB8_8320 CRC poly), Rotr32, non-fused Cmp, MMIO store,
        // and clean rejection of hardware Div (status 10).
        let dyn_shift_and_rotr = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::Param, 1, 0, 0, 1),
            MirInst::new(MirOp::Shl, 1, 0, 1, 0),   // dst == rhs (tricky 2-addr Thumb-1 case!)
            MirInst::new(MirOp::Rotr32, 2, 1, 0, 7),
            MirInst::new(MirOp::ConstI64, 3, 0, 0, 0x4800_0800),
            MirInst::new(MirOp::BitXor, 4, 2, 3, 0),
            MirInst::new(MirOp::CmpGt, 5, 4, 0, 0), // non-fused Cmp -> pure Thumb-1 branch (no IT!)
            MirInst::new(MirOp::Add, 6, 4, 5, 0),
            MirInst::new(MirOp::Ret, 0, 6, 0, 0),
        ];
        let div_fn = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::Param, 1, 0, 0, 1),
            MirInst::new(MirOp::Div, 2, 0, 1, 0),
            MirInst::new(MirOp::Ret, 0, 2, 0, 0),
        ];
        let mut m = MirModule::default();
        m.func_names.push("dyn_shift_and_rotr".into());
        m.funcs.push(MirFuncHeader {
            inst_offset: 0,
            inst_count: dyn_shift_and_rotr.len() as u32,
            param_count: 2,
            reg_count: 7,
            flags: 0,
        });
        let off1 = dyn_shift_and_rotr.len() as u32;
        m.insts.extend(dyn_shift_and_rotr);
        m.func_names.push("div_fn".into());
        m.funcs.push(MirFuncHeader {
            inst_offset: off1,
            inst_count: div_fn.len() as u32,
            param_count: 2,
            reg_count: 3,
            flags: 0,
        });
        m.insts.extend(div_fn);

        let res = codegen_module_cpu(&m, TargetAbi::Thumbv6m).expect("Thumbv6m codegen");
        assert_eq!(res.metas[0].status, 0);
        assert_eq!(res.metas[1].status, gpurustc_ir::CODEGEN_STATUS_UNSUPPORTED_64BIT_ON_MCU);

        let mut mmio = emu_mcu::MmioBank::default();
        for (a, b) in [(0x1234_5678u32 as i32, 3i32), (42, 0), (-7, 5)] {
            let s = (a as u32).wrapping_shl((b as u32) & 31);
            let r = s.rotate_right(7) ^ 0x4800_0800;
            let cmp = if (r as i32) > a { 1u32 } else { 0u32 };
            let exp = r.wrapping_add(cmp) as i32;
            let got = emu_mcu::emu_exec_i32(&res, "dyn_shift_and_rotr", &[a, b], &mut mmio)
                .expect("strict ARMv6-M emulator must accept all emitted instructions");
            assert_eq!(got, exp, "Thumbv6m dyn_shift_and_rotr({a}, {b})");
        }
        // Verify ELF32 .ARM.attributes emits Tag_CPU_arch=12 (v6S-M) and Tag_THUMB_ISA_use=1 (Thumb-1)
        let elf = write_object_file(&res).expect("ELF32 Thumbv6m .o");
        assert!(elf.windows(4).any(|w| w == [6, 12, 7, b'M']));
        assert!(elf.windows(2).any(|w| w == [9, 1]));
    }

    #[test]
    fn wave12a_thumb_bics_uxtb_litpool_rotr_and_nz_elision() {
        // 1. gpio_bic: (cur & (clear ^ 0xFFFF_FFFF)) | set  -> bics (no push/pop on v6-M!)
        let gpio_bic = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::Param, 1, 0, 0, 1),
            MirInst::new(MirOp::Param, 2, 0, 0, 2),
            MirInst::new(MirOp::Load32, 3, 0, 0, 0),
            MirInst::new(MirOp::ConstI64, 4, 0, 0, 0xFFFF_FFFF),
            MirInst::new(MirOp::BitXor, 5, 2, 4, 0),
            MirInst::new(MirOp::BitAnd, 6, 3, 5, 0),
            MirInst::new(MirOp::BitOr, 7, 6, 1, 0),
            MirInst::new(MirOp::Store32, 0, 0, 7, 0),
            MirInst::new(MirOp::Ret, 0, 7, 0, 0),
        ];
        // 2. crc_litpool: uxtb + literal pool hoisted out of loop + nz_reg cmp #0 elision
        let crc_litpool = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::Param, 1, 0, 0, 1),
            MirInst::new(MirOp::ConstI64, 2, 0, 0, 0xFF),
            MirInst::new(MirOp::BitAnd, 3, 1, 2, 0),
            MirInst::new(MirOp::BitXor, 4, 0, 3, 0),
            MirInst::new(MirOp::ConstI64, 5, 0, 0, 0),
            MirInst::new(MirOp::Label, 0, 0, 0, 0),
            MirInst::new(MirOp::ConstI64, 6, 0, 0, 8),
            MirInst::new(MirOp::CmpLtU, 7, 5, 6, 0),
            MirInst::new(MirOp::BrIfZero, 0, 7, 0, 2),
            MirInst::new(MirOp::ConstI64, 8, 0, 0, 1),
            MirInst::new(MirOp::BitAnd, 9, 4, 8, 0),
            MirInst::new(MirOp::BrIfZero, 0, 9, 0, 1),
            MirInst::new(MirOp::ConstI64, 10, 0, 0, 1),
            MirInst::new(MirOp::ShrU, 11, 4, 10, 0),
            MirInst::new(MirOp::ConstI64, 12, 0, 0, 0xEDB8_8320),
            MirInst::new(MirOp::BitXor, 4, 11, 12, 0),
            MirInst::new(MirOp::Jmp, 0, 0, 0, 3),
            MirInst::new(MirOp::Label, 0, 0, 0, 1),
            MirInst::new(MirOp::ConstI64, 13, 0, 0, 1),
            MirInst::new(MirOp::ShrU, 4, 4, 13, 0),
            MirInst::new(MirOp::Label, 0, 0, 0, 3),
            MirInst::new(MirOp::ConstI64, 14, 0, 0, 1),
            MirInst::new(MirOp::Add, 5, 5, 14, 0),
            MirInst::new(MirOp::Jmp, 0, 0, 0, 0),
            MirInst::new(MirOp::Label, 0, 0, 0, 2),
            MirInst::new(MirOp::Ret, 0, 4, 0, 0),
        ];
        // 3. uxth_and_mvns: ((x & 0xFFFF) ^ 0xFFFF_FF00) rotated right by 13 and 7
        let uxth_and_mvns = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::ConstI64, 1, 0, 0, 0xFFFF),
            MirInst::new(MirOp::BitAnd, 2, 0, 1, 0),
            MirInst::new(MirOp::ConstI64, 3, 0, 0, 0xFFFF_FF00u32 as i64),
            MirInst::new(MirOp::BitXor, 4, 2, 3, 0),
            MirInst::new(MirOp::Rotr32, 5, 4, 0, 13),
            MirInst::new(MirOp::Rotr32, 6, 5, 0, 7),
            MirInst::new(MirOp::Ret, 0, 6, 0, 0),
        ];

        let mut expected_crc = 0xFFFF_FFFFu32 ^ 0x31;
        for _ in 0..8 {
            expected_crc = if (expected_crc & 1) != 0 {
                (expected_crc >> 1) ^ 0xEDB8_8320
            } else {
                expected_crc >> 1
            };
        }

        for abi in [TargetAbi::Thumbv6m, TargetAbi::Thumbv7em] {
            let mut m = MirModule::default();
            let mut off = 0u32;
            for (name, insts, params, regs) in [
                ("gpio_bic", gpio_bic.clone(), 3u16, 8u16),
                ("crc_litpool", crc_litpool.clone(), 2u16, 15u16),
                ("uxth_and_mvns", uxth_and_mvns.clone(), 1u16, 7u16),
            ] {
                m.func_names.push(name.into());
                m.funcs.push(MirFuncHeader {
                    inst_offset: off,
                    inst_count: insts.len() as u32,
                    param_count: params,
                    reg_count: regs,
                    flags: 0,
                });
                off += insts.len() as u32;
                m.insts.extend(insts);
            }
            optimize_mir_module_with_level(&mut m, gpurustc_ir::OptLevel::Os);
            strip_64bit_norm_for_mcu_abi(&mut m, abi);
            let res = codegen_module_cpu(&m, abi).expect("wave12a codegen");

            let mut mmio = emu_mcu::MmioBank::default();
            mmio.regs.insert(0x4800_0814, 0x0000_00F0);
            let gpio_out = emu_mcu::emu_exec_i32(
                &res,
                "gpio_bic",
                &[0x4800_0814u32 as i32, 0x05, 0x20],
                &mut mmio,
            )
            .unwrap() as u32;
            assert_eq!(gpio_out, 0x0000_00D5, "{abi:?} gpio_bic");
            assert_eq!(mmio.regs.get(&0x4800_0814).copied().unwrap(), 0x0000_00D5);

            let crc_out = emu_mcu::emu_exec_i32(
                &res,
                "crc_litpool",
                &[0xFFFF_FFFFu32 as i32, 0x131],
                &mut mmio,
            )
            .unwrap() as u32;
            assert_eq!(crc_out, expected_crc, "{abi:?} crc_litpool");

            let exp_ux = (((0x1234_5678u32 & 0xFFFF) ^ 0xFFFF_FF00).rotate_right(13)).rotate_right(7);
            let got_ux = emu_mcu::emu_exec_i32(
                &res,
                "uxth_and_mvns",
                &[0x1234_5678u32 as i32],
                &mut mmio,
            )
            .unwrap() as u32;
            assert_eq!(got_ux, exp_ux, "{abi:?} uxth_and_mvns");

            if abi == TargetAbi::Thumbv6m {
                assert!(res.metas[0].code_len <= 14, "v6m gpio_bic len={} B", res.metas[0].code_len);
                assert!(res.metas[1].code_len <= 34, "v6m crc_litpool len={} B", res.metas[1].code_len);
            } else {
                assert!(res.metas[0].code_len <= 14, "v7em gpio_bic len={} B", res.metas[0].code_len);
            }
        }
    }

    #[test]
    fn wave19_xtensa_lx7_cpu_elf32_and_emu_parity() {
        let mut m = MirModule::default();

        // Func 0: xt_leaf(a, b, c, d) -> a + b - c, rotr32(7), extui, muluh, l32r 0xEDB88320
        let f0_off = m.insts.len() as u32;
        m.insts.extend_from_slice(&[
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::Param, 1, 0, 0, 1),
            MirInst::new(MirOp::Param, 2, 0, 0, 2),
            MirInst::new(MirOp::Param, 3, 0, 0, 3),
            MirInst::new(MirOp::Add, 4, 0, 1, 0),
            MirInst::new(MirOp::Sub, 5, 4, 2, 0),
            MirInst::new(MirOp::Rotr32, 6, 5, 0, 7),
            MirInst::new(MirOp::ConstI64, 7, 0, 0, 0xFFFF),
            MirInst::new(MirOp::BitAnd, 8, 6, 7, 0),
            MirInst::new(MirOp::MulHiU, 9, 2, 3, 0),
            MirInst::new(MirOp::BitXor, 10, 8, 9, 0),
            MirInst::new(MirOp::ConstI64, 11, 0, 0, 0xEDB8_8320u32 as i64),
            MirInst::new(MirOp::BitXor, 12, 10, 11, 0),
            MirInst::new(MirOp::Ret, 0, 12, 0, 0),
        ]);
        m.func_names.push("xt_leaf".into());
        m.funcs.push(MirFuncHeader {
            inst_offset: f0_off,
            inst_count: (m.insts.len() as u32) - f0_off,
            param_count: 4,
            reg_count: 13,
            flags: 0,
        });

        // Func 1: xt_div_shift_cmp(a, b, s) -> div/rem/divu/remu + dyn shifts + cmp
        let f1_off = m.insts.len() as u32;
        m.insts.extend_from_slice(&[
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::Param, 1, 0, 0, 1),
            MirInst::new(MirOp::Param, 2, 0, 0, 2),
            MirInst::new(MirOp::Div, 3, 0, 1, 0),
            MirInst::new(MirOp::Rem, 4, 0, 1, 0),
            MirInst::new(MirOp::DivU, 5, 0, 1, 0),
            MirInst::new(MirOp::RemU, 6, 0, 1, 0),
            MirInst::new(MirOp::Shl, 7, 3, 2, 0),
            MirInst::new(MirOp::ShrU, 8, 5, 2, 0),
            MirInst::new(MirOp::Shr, 9, 4, 2, 0),
            MirInst::new(MirOp::BitXor, 10, 7, 8, 0),
            MirInst::new(MirOp::BitXor, 11, 10, 9, 0),
            MirInst::new(MirOp::Add, 12, 11, 6, 0),
            MirInst::new(MirOp::CmpLt, 13, 0, 1, 0),
            MirInst::new(MirOp::Add, 14, 12, 13, 0),
            MirInst::new(MirOp::CmpLtU, 15, 0, 1, 0),
            MirInst::new(MirOp::Add, 16, 14, 15, 0),
            MirInst::new(MirOp::Ret, 0, 16, 0, 0),
        ]);
        m.func_names.push("xt_div_shift_cmp".into());
        m.funcs.push(MirFuncHeader {
            inst_offset: f1_off,
            inst_count: (m.insts.len() as u32) - f1_off,
            param_count: 3,
            reg_count: 17,
            flags: 0,
        });

        // Func 2: xt_mem_call(addr, val) -> MMIO read/write + Fence + call8 xt_leaf
        let f2_off = m.insts.len() as u32;
        m.insts.extend_from_slice(&[
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::Param, 1, 0, 0, 1),
            MirInst::new(MirOp::Fence, 0, 0, 0, 0),
            MirInst::new(MirOp::Store32, 0, 0, 1, 0),
            MirInst::new(MirOp::Load32, 2, 0, 0, 0),
            MirInst::new(MirOp::Arg, 0, 2, 0, 0),
            MirInst::new(MirOp::Arg, 0, 1, 0, 1),
            MirInst::new(MirOp::Arg, 0, 2, 0, 2),
            MirInst::new(MirOp::Arg, 0, 1, 0, 3),
            MirInst::new(MirOp::Call, 3, 0, 0, 0), // call8 xt_leaf
            MirInst::new(MirOp::Ret, 0, 3, 0, 0),
        ]);
        m.func_names.push("xt_mem_call".into());
        m.funcs.push(MirFuncHeader {
            inst_offset: f2_off,
            inst_count: (m.insts.len() as u32) - f2_off,
            param_count: 2,
            reg_count: 4,
            flags: 0,
        });

        // Func 3: xt_crc32_loop(crc, byte) -> 8-iter CRC32 loop with literal pool 0xEDB88320
        let f3_off = m.insts.len() as u32;
        m.insts.extend_from_slice(&[
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::Param, 1, 0, 0, 1),
            MirInst::new(MirOp::BitXor, 0, 0, 1, 0),
            MirInst::new(MirOp::ConstI64, 2, 0, 0, 8),
            MirInst::new(MirOp::ConstI64, 3, 0, 0, 0xEDB8_8320u32 as i64),
            MirInst::new(MirOp::Label, 0, 0, 0, 0),
            MirInst::new(MirOp::ConstI64, 4, 0, 0, 1),
            MirInst::new(MirOp::BitAnd, 5, 0, 4, 0),
            MirInst::new(MirOp::ConstI64, 6, 0, 0, 1),
            MirInst::new(MirOp::ShrU, 0, 0, 6, 0),
            MirInst::new(MirOp::BrIfZero, 0, 5, 0, 1),
            MirInst::new(MirOp::BitXor, 0, 0, 3, 0),
            MirInst::new(MirOp::Label, 0, 0, 0, 1),
            MirInst::new(MirOp::ConstI64, 7, 0, 0, 1),
            MirInst::new(MirOp::Sub, 2, 2, 7, 0),
            MirInst::new(MirOp::BrIfZero, 0, 2, 0, 2),
            MirInst::new(MirOp::Jmp, 0, 0, 0, 0),
            MirInst::new(MirOp::Label, 0, 0, 0, 2),
            MirInst::new(MirOp::Ret, 0, 0, 0, 0),
        ]);
        m.func_names.push("xt_crc32_loop".into());
        m.funcs.push(MirFuncHeader {
            inst_offset: f3_off,
            inst_count: (m.insts.len() as u32) - f3_off,
            param_count: 2,
            reg_count: 8,
            flags: 0,
        });

        // Func 4: xt_ret2(lo, hi) -> Ret2(hi, lo) (exercises register swap!)
        let f4_off = m.insts.len() as u32;
        m.insts.extend_from_slice(&[
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::Param, 1, 0, 0, 1),
            MirInst::new(MirOp::Ret2, 0, 1, 0, 0),
        ]);
        m.func_names.push("xt_ret2".into());
        m.funcs.push(MirFuncHeader {
            inst_offset: f4_off,
            inst_count: (m.insts.len() as u32) - f4_off,
            param_count: 2,
            reg_count: 2,
            flags: 0,
        });

        let abi = TargetAbi::XtensaEsp32s3;
        optimize_mir_module_for_abi(&mut m, gpurustc_ir::OptLevel::Os, abi);
        let res = codegen_module_cpu(&m, abi).expect("Xtensa codegen");
        let elf = write_object_file(&res).expect("Xtensa ELF32 .o");
        assert_eq!(&elf[0..4], b"\x7fELF");
        assert_eq!(u16::from_le_bytes([elf[18], elf[19]]), 94, "EM_XTENSA == 94");
        assert_eq!(u32::from_le_bytes([elf[36], elf[37], elf[38], elf[39]]), 0x300);

        let mut mmio = emu_mcu::MmioBank::default();
        let ref_leaf = |a: u32, b: u32, c: u32, d: u32| -> u32 {
            let v = a.wrapping_add(b).wrapping_sub(c).rotate_right(7) & 0xFFFF;
            let mh = (((c as u64) * (d as u64)) >> 32) as u32;
            (v ^ mh) ^ 0xEDB8_8320
        };
        assert_eq!(
            emu_mcu::emu_exec_i32(&res, "xt_leaf", &[100, 200, 50, 0x1234_5678], &mut mmio).unwrap() as u32,
            ref_leaf(100, 200, 50, 0x1234_5678)
        );
        let (a, b, s) = (-17i32, 5i32, 3u32);
        let ref_ds = ((a / b).wrapping_shl(s) as u32)
            ^ ((a as u32) / (b as u32)).wrapping_shr(s)
            ^ ((a % b) >> s) as u32;
        let ref_ds = ref_ds
            .wrapping_add((a as u32) % (b as u32))
            .wrapping_add((a < b) as u32)
            .wrapping_add(((a as u32) < (b as u32)) as u32);
        assert_eq!(
            emu_mcu::emu_exec_i32(&res, "xt_div_shift_cmp", &[a, b, s as i32], &mut mmio).unwrap() as u32,
            ref_ds
        );
        let got_mc = emu_mcu::emu_exec_i32(&res, "xt_mem_call", &[0x6000_0000, 0x0001_0003], &mut mmio).unwrap() as u32;
        assert_eq!(got_mc, ref_leaf(0x0001_0003, 0x0001_0003, 0x0001_0003, 0x0001_0003));
        assert_eq!(mmio.regs.get(&0x6000_0000).copied(), Some(0x0001_0003));

        let mut ref_crc = 0xFFFF_FFFFu32 ^ 0xA5;
        for _ in 0..8 {
            ref_crc = (ref_crc >> 1) ^ ((ref_crc & 1).wrapping_mul(0xEDB8_8320));
        }
        assert_eq!(
            emu_mcu::emu_exec_i32(&res, "xt_crc32_loop", &[0xFFFF_FFFFu32 as i32, 0xA5], &mut mmio).unwrap() as u32,
            ref_crc
        );
        assert_eq!(
            emu_mcu::emu_exec_u64_slots(&res, "xt_ret2", &[0x1122_3344, 0x5566_7788], &mut mmio).unwrap(),
            0x1122_3344_5566_7788u64
        );
        // Optional local dump when inspecting with xtensa-esp32s3-elf-objdump
        if let Ok(path) = std::env::var("GPURUSTC_DUMP_XTENSA_OBJ") {
            let _ = std::fs::write(path, &elf);
        }
    }

    #[test]
    fn lean_report_01_all_10_regression_tests() {
        let mut mmio = emu_mcu::MmioBank::default();

        let make_single = |name: &str, insts: Vec<MirInst>, params: u16, regs: u16| -> MirModule {
            let mut m = MirModule::default();
            m.func_names.push(name.into());
            m.funcs.push(MirFuncHeader {
                inst_offset: 0,
                inst_count: insts.len() as u32,
                param_count: params,
                reg_count: regs,
                flags: 0,
            });
            m.insts = insts;
            m
        };

        // Bug 1: fold_mcu_signbit_mul — two distinct ShrU(_, 31) operands into Mul(d1, d2)
        // Counterexample: x = 0x8000_0000, z = 0x8000_0000 => 1 * 1 == 1 (NOT -1).
        {
            let insts = vec![
                MirInst::new(MirOp::Param, 0, 0, 0, 0),
                MirInst::new(MirOp::Param, 1, 0, 0, 1),
                MirInst::new(MirOp::ConstI64, 2, 0, 0, 31),
                MirInst::new(MirOp::ShrU, 3, 0, 2, 0),
                MirInst::new(MirOp::ShrU, 4, 1, 2, 0),
                MirInst::new(MirOp::Mul, 5, 3, 4, 0),
                MirInst::new(MirOp::Ret, 0, 5, 0, 0),
            ];
            for abi in [TargetAbi::Riscv32Imac, TargetAbi::Thumbv6m, TargetAbi::XtensaEsp32s3] {
                let mut m = make_single("bug1_signbit_mul", insts.clone(), 2, 6);
                optimize_mir_module_for_abi(&mut m, gpurustc_ir::OptLevel::Os, abi);
                let res = codegen_module_cpu(&m, abi).expect("bug1 codegen");
                assert_eq!(
                    emu_mcu::emu_exec_i32(
                        &res,
                        "bug1_signbit_mul",
                        &[0x8000_0000u32 as i32, 0x8000_0000u32 as i32],
                        &mut mmio,
                    )
                    .unwrap(),
                    1,
                    "Bug 1 failed on {abi:?}"
                );
                assert_eq!(
                    emu_mcu::emu_exec_i32(&res, "bug1_signbit_mul", &[0x8000_0000u32 as i32, 0], &mut mmio)
                        .unwrap(),
                    0
                );
            }
        }

        // Bug 2: fold_mcu_lsb_mul — two distinct (x & 1) operands into Mul(d1, d2)
        // Counterexample: x = 1, z = 1 => 1 * 1 == 1 (NOT -1).
        {
            let insts = vec![
                MirInst::new(MirOp::Param, 0, 0, 0, 0),
                MirInst::new(MirOp::Param, 1, 0, 0, 1),
                MirInst::new(MirOp::ConstI64, 2, 0, 0, 1),
                MirInst::new(MirOp::BitAnd, 3, 0, 2, 0),
                MirInst::new(MirOp::BitAnd, 4, 1, 2, 0),
                MirInst::new(MirOp::Mul, 5, 3, 4, 0),
                MirInst::new(MirOp::Ret, 0, 5, 0, 0),
            ];
            for abi in [TargetAbi::Riscv32Imac, TargetAbi::Thumbv6m, TargetAbi::XtensaEsp32s3] {
                let mut m = make_single("bug2_lsb_mul", insts.clone(), 2, 6);
                optimize_mir_module_for_abi(&mut m, gpurustc_ir::OptLevel::Os, abi);
                let res = codegen_module_cpu(&m, abi).expect("bug2 codegen");
                assert_eq!(
                    emu_mcu::emu_exec_i32(&res, "bug2_lsb_mul", &[1, 1], &mut mmio).unwrap(),
                    1,
                    "Bug 2 failed on {abi:?}"
                );
                assert_eq!(
                    emu_mcu::emu_exec_i32(&res, "bug2_lsb_mul", &[2, 5], &mut mmio).unwrap(),
                    0
                );
            }
        }

        // Bug 3: opt_local_pass non_neg on 32-bit MCU (Load32, Rotr32, BitAnd 0x8000_0000)
        {
            let load_div4 = vec![
                MirInst::new(MirOp::Param, 0, 0, 0, 0),
                MirInst::new(MirOp::Load32, 1, 0, 0, 0),
                MirInst::new(MirOp::ConstI64, 2, 0, 0, 4),
                MirInst::new(MirOp::Div, 3, 1, 2, 0),
                MirInst::new(MirOp::Ret, 0, 3, 0, 0),
            ];
            let load_rem4 = vec![
                MirInst::new(MirOp::Param, 0, 0, 0, 0),
                MirInst::new(MirOp::Load32, 1, 0, 0, 0),
                MirInst::new(MirOp::ConstI64, 2, 0, 0, 4),
                MirInst::new(MirOp::Rem, 3, 1, 2, 0),
                MirInst::new(MirOp::Ret, 0, 3, 0, 0),
            ];
            let rotr_div2 = vec![
                MirInst::new(MirOp::Param, 0, 0, 0, 0),
                MirInst::new(MirOp::Rotr32, 1, 0, 0, 1),
                MirInst::new(MirOp::ConstI64, 2, 0, 0, 2),
                MirInst::new(MirOp::Div, 3, 1, 2, 0),
                MirInst::new(MirOp::Ret, 0, 3, 0, 0),
            ];
            let and_sign_div2 = vec![
                MirInst::new(MirOp::Param, 0, 0, 0, 0),
                MirInst::new(MirOp::ConstI64, 1, 0, 0, 0x8000_0000u32 as i64),
                MirInst::new(MirOp::BitAnd, 2, 0, 1, 0),
                MirInst::new(MirOp::ConstI64, 3, 0, 0, 2),
                MirInst::new(MirOp::Div, 4, 2, 3, 0),
                MirInst::new(MirOp::Ret, 0, 4, 0, 0),
            ];
            mmio.regs.insert(0x6000_0010, (-4i32) as u32);
            mmio.regs.insert(0x6000_0014, (-1i32) as u32);
            for abi in [TargetAbi::Riscv32Imac, TargetAbi::XtensaEsp32s3] {
                let mut m = MirModule::default();
                let mut off = 0u32;
                for (name, insts, regs) in [
                    ("load_div4", load_div4.clone(), 4u16),
                    ("load_rem4", load_rem4.clone(), 4u16),
                    ("rotr_div2", rotr_div2.clone(), 4u16),
                    ("and_sign_div2", and_sign_div2.clone(), 5u16),
                ] {
                    m.func_names.push(name.into());
                    m.funcs.push(MirFuncHeader {
                        inst_offset: off,
                        inst_count: insts.len() as u32,
                        param_count: 1,
                        reg_count: regs,
                        flags: 0,
                    });
                    off += insts.len() as u32;
                    m.insts.extend(insts);
                }
                optimize_mir_module_for_abi(&mut m, gpurustc_ir::OptLevel::O2, abi);
                let res = codegen_module_cpu(&m, abi).expect("bug3 codegen");
                assert_eq!(
                    emu_mcu::emu_exec_i32(&res, "load_div4", &[0x6000_0010], &mut mmio).unwrap(),
                    -1,
                    "Bug 3 load_div4 on {abi:?}"
                );
                assert_eq!(
                    emu_mcu::emu_exec_i32(&res, "load_rem4", &[0x6000_0014], &mut mmio).unwrap(),
                    -1,
                    "Bug 3 load_rem4 on {abi:?}"
                );
                assert_eq!(
                    emu_mcu::emu_exec_i32(&res, "rotr_div2", &[1], &mut mmio).unwrap(),
                    0xC000_0000u32 as i32,
                    "Bug 3 rotr_div2 on {abi:?}"
                );
                assert_eq!(
                    emu_mcu::emu_exec_i32(&res, "and_sign_div2", &[0x8000_0000u32 as i32], &mut mmio)
                        .unwrap(),
                    0xC000_0000u32 as i32,
                    "Bug 3 and_sign_div2 on {abi:?}"
                );
            }
        }

        // Bug 4: hoist_diamond_common_prefix when t != d and then-branch does not write d
        // Counterexample: cond = 1, a = 8, d_init = 99 => must return 99 (NOT 4).
        {
            let insts = vec![
                MirInst::new(MirOp::Param, 0, 0, 0, 0),
                MirInst::new(MirOp::Param, 1, 0, 0, 1),
                MirInst::new(MirOp::ConstI64, 2, 0, 0, 99),
                MirInst::new(MirOp::BrIfZero, 0, 0, 0, 0), // L_else
                MirInst::new(MirOp::ConstI64, 3, 0, 0, 1),
                MirInst::new(MirOp::ShrU, 4, 1, 3, 0),     // t = r4 != d (r2), r2 untouched!
                MirInst::new(MirOp::Jmp, 0, 0, 0, 1),      // L_join
                MirInst::new(MirOp::Label, 0, 0, 0, 0),    // L_else
                MirInst::new(MirOp::ConstI64, 5, 0, 0, 1),
                MirInst::new(MirOp::ShrU, 2, 1, 5, 0),     // d = r2
                MirInst::new(MirOp::Label, 0, 0, 0, 1),    // L_join
                MirInst::new(MirOp::Ret, 0, 2, 0, 0),
            ];
            for abi in [TargetAbi::Riscv32Imac, TargetAbi::XtensaEsp32s3] {
                let mut m = make_single("bug4_diamond_hoist", insts.clone(), 2, 6);
                optimize_mir_module_for_abi(&mut m, gpurustc_ir::OptLevel::Os, abi);
                let res = codegen_module_cpu(&m, abi).expect("bug4 codegen");
                assert_eq!(
                    emu_mcu::emu_exec_i32(&res, "bug4_diamond_hoist", &[1, 8], &mut mmio).unwrap(),
                    99,
                    "Bug 4 then-branch clobbered live d on {abi:?}"
                );
                assert_eq!(
                    emu_mcu::emu_exec_i32(&res, "bug4_diamond_hoist", &[0, 8], &mut mmio).unwrap(),
                    4,
                    "Bug 4 else-branch on {abi:?}"
                );
            }
        }

        // Bug 5: Xtensa leaf function with 14 live vregs + unfused CmpLt & BitClear
        // Must reserve a14/a15 scratch (pool_max <= 13) and never clobber a0.
        {
            let mut insts = vec![
                MirInst::new(MirOp::Param, 0, 0, 0, 0),
                MirInst::new(MirOp::Param, 1, 0, 0, 1),
                MirInst::new(MirOp::Param, 2, 0, 0, 2),
                MirInst::new(MirOp::Param, 3, 0, 0, 3),
            ];
            for r in 4u16..14u16 {
                insts.push(MirInst::new(MirOp::Add, r, r - 1, r % 4, 0));
            }
            // Unfused CmpLt + BitClear while all 14 vregs r0..r13 are still live
            insts.push(MirInst::new(MirOp::CmpLt, 14, 0, 1, 0));
            insts.push(MirInst::new(MirOp::BitClear, 15, 2, 3, 0));
            insts.push(MirInst::new(MirOp::Add, 16, 14, 15, 0));
            for r in 0u16..14u16 {
                insts.push(MirInst::new(MirOp::Add, 16, 16, r, 0));
            }
            insts.push(MirInst::new(MirOp::Ret, 0, 16, 0, 0));

            let m = make_single("bug5_xtensa_14live_cmp", insts, 4, 17);
            let res = codegen_module_cpu(&m, TargetAbi::XtensaEsp32s3).expect("bug5 codegen");
            assert_eq!(res.metas[0].status, 0);
            let mut v = [0i32; 14];
            v[0] = 3;
            v[1] = 10;
            v[2] = 0x55;
            v[3] = 0x0F;
            for r in 4..14 {
                v[r] = v[r - 1].wrapping_add(v[r % 4]);
            }
            let exp: i32 = (if v[0] < v[1] { 1 } else { 0 })
                + (v[2] & !v[3])
                + v.iter().fold(0i32, |a, &b| a.wrapping_add(b));
            assert_eq!(
                emu_mcu::emu_exec_i32(&res, "bug5_xtensa_14live_cmp", &[3, 10, 0x55, 0x0F], &mut mmio)
                    .unwrap(),
                exp,
                "Bug 5 Xtensa scratch/a0 clobber"
            );
        }

        // Bug 6 & Bug 7: Xtensa & Thumb-1 stack spill offset >= 1024 must return Err(status=5)
        {
            let mut insts = vec![MirInst::new(MirOp::Param, 0, 0, 0, 0)];
            for r in 1u16..270u16 {
                insts.push(MirInst::new(MirOp::Add, r, r - 1, 0, 0));
            }
            insts.push(MirInst::new(MirOp::Copy, 270, 0, 0, 0));
            for r in 1u16..270u16 {
                insts.push(MirInst::new(MirOp::Add, 270, 270, r, 0));
            }
            insts.push(MirInst::new(MirOp::Ret, 0, 270, 0, 0));

            let m_xt = make_single("bug6_xtensa_spill_ovf", insts.clone(), 1, 271);
            let res_xt = codegen_module_cpu(&m_xt, TargetAbi::XtensaEsp32s3);
            assert!(
                res_xt.is_err(),
                "Bug 6: Xtensa spill offset >= 1024 must fail cleanly (got Ok)"
            );

            let m_th = make_single("bug7_thumb1_spill_ovf", insts, 1, 271);
            let res_th = codegen_module_cpu(&m_th, TargetAbi::Thumbv6m);
            assert!(
                res_th.is_err(),
                "Bug 7: Thumb-1 spill offset >= 1024 must fail cleanly (got Ok)"
            );
        }

        // Bug 8: simplify_mcu_known_bits fixed-point cap on 10-reg & 36-reg reverse copy chain
        for chain_len in [10u16, 36u16] {
            let mut insts = Vec::new();
            let c_zero = chain_len + 1;
            let c_lim = chain_len + 2;
            let c_one = chain_len + 3;
            let c_256 = chain_len + 4;
            let c_ff = chain_len + 5;
            let cnt = chain_len + 6;
            let cmp = chain_len + 7;
            let out = chain_len + 8;

            insts.push(MirInst::new(MirOp::ConstI64, c_zero, 0, 0, 0));
            insts.push(MirInst::new(MirOp::ConstI64, c_lim, 0, 0, (chain_len + 2) as i64));
            insts.push(MirInst::new(MirOp::ConstI64, c_one, 0, 0, 1));
            insts.push(MirInst::new(MirOp::ConstI64, c_256, 0, 0, 0x100));
            insts.push(MirInst::new(MirOp::ConstI64, c_ff, 0, 0, 0xFF));
            for r in 0u16..chain_len {
                insts.push(MirInst::new(MirOp::Copy, r, c_zero, 0, 0));
            }
            insts.push(MirInst::new(MirOp::Copy, cnt, c_zero, 0, 0));
            insts.push(MirInst::new(MirOp::Label, 0, 0, 0, 0));
            insts.push(MirInst::new(MirOp::CmpLtU, cmp, cnt, c_lim, 0));
            insts.push(MirInst::new(MirOp::BrIfZero, 0, cmp, 0, 1));
            for r in 0u16..(chain_len - 1) {
                insts.push(MirInst::new(MirOp::Copy, r, r + 1, 0, 0));
            }
            insts.push(MirInst::new(MirOp::Copy, chain_len - 1, c_256, 0, 0));
            insts.push(MirInst::new(MirOp::Add, cnt, cnt, c_one, 0));
            insts.push(MirInst::new(MirOp::Jmp, 0, 0, 0, 0));
            insts.push(MirInst::new(MirOp::Label, 0, 0, 0, 1));
            insts.push(MirInst::new(MirOp::BitAnd, out, 0, c_ff, 0));
            insts.push(MirInst::new(MirOp::Ret, 0, out, 0, 0));

            let mut m = make_single("bug8_known_bits_chain", insts, 0, out + 1);
            optimize_mir_module_for_abi(&mut m, gpurustc_ir::OptLevel::Os, TargetAbi::Riscv32Imac);
            let res = codegen_module_cpu(&m, TargetAbi::Riscv32Imac).expect("bug8 codegen");
            assert_eq!(
                emu_mcu::emu_exec_i32(&res, "bug8_known_bits_chain", &[], &mut mmio).unwrap(),
                0,
                "Bug 8: chain_len={chain_len} must keep & 0xFF (0x100 & 0xFF == 0)"
            );
        }

        // Bug 9: compute_u32_clean_regs fixed-point cap on 10-reg & 36-reg reverse copy chain (x86-64)
        #[cfg(any(windows, all(unix, target_arch = "x86_64")))]
        for chain_len in [10u16, 36u16] {
            let mut insts = Vec::new();
            let p0 = 0u16;
            let base = 1u16; // chain regs: 1..=chain_len
            let c_zero = chain_len + 1;
            let c_lim = chain_len + 2;
            let c_one = chain_len + 3;
            let c_mask = chain_len + 4;
            let cnt = chain_len + 5;
            let cmp = chain_len + 6;
            let out = chain_len + 7;

            insts.push(MirInst::new(MirOp::Param, p0, 0, 0, 0));
            insts.push(MirInst::new(MirOp::ConstI64, c_zero, 0, 0, 0));
            insts.push(MirInst::new(MirOp::ConstI64, c_lim, 0, 0, (chain_len + 2) as i64));
            insts.push(MirInst::new(MirOp::ConstI64, c_one, 0, 0, 1));
            insts.push(MirInst::new(MirOp::ConstI64, c_mask, 0, 0, 0xFFFF_FFFFu32 as i64));
            for r in base..(base + chain_len) {
                insts.push(MirInst::new(MirOp::Copy, r, c_zero, 0, 0));
            }
            insts.push(MirInst::new(MirOp::Copy, cnt, c_zero, 0, 0));
            insts.push(MirInst::new(MirOp::Label, 0, 0, 0, 0));
            insts.push(MirInst::new(MirOp::CmpLtU, cmp, cnt, c_lim, 0));
            insts.push(MirInst::new(MirOp::BrIfZero, 0, cmp, 0, 1));
            for r in base..(base + chain_len - 1) {
                insts.push(MirInst::new(MirOp::Copy, r, r + 1, 0, 0));
            }
            insts.push(MirInst::new(MirOp::Copy, base + chain_len - 1, p0, 0, 0));
            insts.push(MirInst::new(MirOp::Add, cnt, cnt, c_one, 0));
            insts.push(MirInst::new(MirOp::Jmp, 0, 0, 0, 0));
            insts.push(MirInst::new(MirOp::Label, 0, 0, 0, 1));
            insts.push(MirInst::new(MirOp::BitAnd, out, base, c_mask, 0));
            insts.push(MirInst::new(MirOp::Ret, 0, out, 0, 0));

            let mut m = make_single("bug9_u32_clean_chain", insts, 1, out + 1);
            optimize_mir_module_with_level(&mut m, gpurustc_ir::OptLevel::O2);
            let res = codegen_module_cpu(&m, TargetAbi::host_default()).expect("bug9 codegen");
            assert_eq!(
                jit_exec_i64(&res, "bug9_u32_clean_chain", &[0x1_0000_0005i64]).unwrap(),
                5,
                "Bug 9: chain_len={chain_len} must keep & 0xFFFF_FFFF on dirty 64-bit Param"
            );
        }

        // Bug 10: Xtensa can_inline_imm / emit_li32 signed i32 overflow (0x7FFF_FF80..=0x7FFF_FFFF)
        // and covered inline gap (32640..=34559).
        {
            let insts = vec![
                MirInst::new(MirOp::ConstI64, 0, 0, 0, 0x7FFF_FF80),
                MirInst::new(MirOp::ConstI64, 1, 0, 0, 0x7FFF_FFFF),
                MirInst::new(MirOp::BitXor, 2, 0, 1, 0), // 0x7F
                MirInst::new(MirOp::ConstI64, 3, 0, 0, 32640),
                MirInst::new(MirOp::ConstI64, 4, 0, 0, 34559),
                MirInst::new(MirOp::Add, 5, 3, 4, 0),
                MirInst::new(MirOp::BitXor, 6, 2, 5, 0),
                MirInst::new(MirOp::Ret, 0, 6, 0, 0),
            ];
            let m = make_single("bug10_xtensa_imm_edge", insts, 0, 7);
            let res = codegen_module_cpu(&m, TargetAbi::XtensaEsp32s3).expect("bug10 codegen");
            let exp = (0x7FFF_FF80i32 ^ 0x7FFF_FFFFi32) ^ (32640 + 34559);
            assert_eq!(
                emu_mcu::emu_exec_i32(&res, "bug10_xtensa_imm_edge", &[], &mut mmio).unwrap(),
                exp,
                "Bug 10: Xtensa edge immediates"
            );
            // Verify 34559 inlines without a literal pool (entry + movi + addmi + retw.n <= 12 B)
            let m_gap = make_single(
                "bug10_gap_inline",
                vec![
                    MirInst::new(MirOp::ConstI64, 0, 0, 0, 34559),
                    MirInst::new(MirOp::Ret, 0, 0, 0, 0),
                ],
                0,
                1,
            );
            let res_gap = codegen_module_cpu(&m_gap, TargetAbi::XtensaEsp32s3).expect("bug10 gap");
            assert_eq!(
                emu_mcu::emu_exec_i32(&res_gap, "bug10_gap_inline", &[], &mut mmio).unwrap(),
                34559
            );
            assert!(
                res_gap.metas[0].code_len <= 12,
                "Bug 10: 34559 should inline via movi+addmi (<=12B), got {}B",
                res_gap.metas[0].code_len
            );
        }

        // Bug 11 (WaveAudit): Xtensa abs peephole must require m != x_reg.
        // Counterexample: r0 = r0 >>s 31; r1 = r0 ^ r0; r2 = r1 - r0 => on x=-5 must return 1 (NOT 5).
        {
            let insts = vec![
                MirInst::new(MirOp::Param, 0, 0, 0, 0),
                MirInst::new(MirOp::ConstI64, 3, 0, 0, 31),
                MirInst::new(MirOp::Shr, 0, 0, 3, 0),    // m == x_reg == 0!
                MirInst::new(MirOp::BitXor, 1, 0, 0, 0), // 0
                MirInst::new(MirOp::Sub, 2, 1, 0, 0),    // -m = 1 for x < 0
                MirInst::new(MirOp::Ret, 0, 2, 0, 0),
            ];
            let m = make_single("bug11_xtensa_abs_alias", insts, 1, 4);
            let res = codegen_module_cpu(&m, TargetAbi::XtensaEsp32s3).expect("bug11 codegen");
            assert_eq!(
                emu_mcu::emu_exec_i32(&res, "bug11_xtensa_abs_alias", &[-5], &mut mmio).unwrap(),
                1,
                "Bug 11: m == x_reg must NOT fold into hardware abs"
            );
            assert_eq!(
                emu_mcu::emu_exec_i32(&res, "bug11_xtensa_abs_alias", &[5], &mut mmio).unwrap(),
                0
            );
        }
    }

    #[test]
    fn wave21_xtensa_lx7_fpu_f32_parity() {
        let mut mmio = emu_mcu::MmioBank::default();
        let make_single = |name: &str, insts: Vec<MirInst>, params: u16, regs: u16| -> MirModule {
            let mut m = MirModule::default();
            m.func_names.push(name.into());
            m.funcs.push(MirFuncHeader {
                inst_offset: 0,
                inst_count: insts.len() as u32,
                param_count: params,
                reg_count: regs,
                flags: 0,
            });
            m.insts = insts;
            m
        };

        // 1. Complementary IMU filter step: alpha * (a + b) - (1.0 - alpha) * c + cvt
        let fpu_insts = vec![
            MirInst::new(MirOp::FParam32, 0, 0, 0, 0), // a: f32 in a2
            MirInst::new(MirOp::FParam32, 1, 0, 0, 1), // b: f32 in a3
            MirInst::new(MirOp::FParam32, 2, 0, 0, 2), // c: f32 in a4
            MirInst::new(MirOp::Param, 3, 0, 0, 3),    // k: i32 in a5
            MirInst::new(MirOp::FAdd32, 4, 0, 1, 0),   // a + b
            MirInst::new(MirOp::FMul32, 5, 4, 2, 0),   // (a + b) * c
            MirInst::new(MirOp::I32ToF32, 6, 3, 0, 0), // k as f32
            MirInst::new(MirOp::FSub32, 7, 5, 6, 0),   // (a + b) * c - k as f32
            MirInst::new(MirOp::FRet32, 0, 7, 0, 0),
        ];
        let m1 = make_single("xt_fpu_filter", fpu_insts, 4, 8);
        let res1 = codegen_module_cpu(&m1, TargetAbi::XtensaEsp32s3).expect("xtensa fpu codegen");
        let a = 1.5_f32;
        let b = -0.25_f32;
        let c = 3.0_f32;
        let k = 2_i32;
        let exp = (a + b) * c - (k as f32);
        let got_bits = emu_mcu::emu_exec_i32(
            &res1,
            "xt_fpu_filter",
            &[a.to_bits() as i32, b.to_bits() as i32, c.to_bits() as i32, k],
            &mut mmio,
        )
        .unwrap() as u32;
        assert_eq!(got_bits, exp.to_bits(), "Xtensa FPU filter bit-exact");

        // 2. FCmpLt32 (incl. NaN -> false) + F32ToI32
        let cmp_insts = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::Param, 1, 0, 0, 1),
            MirInst::new(MirOp::FCmpLt32, 2, 0, 1, 0),
            MirInst::new(MirOp::F32ToI32, 3, 0, 0, 0),
            MirInst::new(MirOp::Add, 4, 2, 3, 0),
            MirInst::new(MirOp::Ret, 0, 4, 0, 0),
        ];
        let m2 = make_single("xt_fpu_cmp_cvt", cmp_insts, 2, 5);
        let res2 = codegen_module_cpu(&m2, TargetAbi::XtensaEsp32s3).expect("xtensa fpu cmp");
        assert_eq!(
            emu_mcu::emu_exec_i32(&res2, "xt_fpu_cmp_cvt", &[(-3.75_f32).to_bits() as i32, 1.0_f32.to_bits() as i32], &mut mmio).unwrap(),
            1 + (-3)
        );
        assert_eq!(
            emu_mcu::emu_exec_i32(&res2, "xt_fpu_cmp_cvt", &[5.9_f32.to_bits() as i32, 1.0_f32.to_bits() as i32], &mut mmio).unwrap(),
            0 + 5
        );
        assert_eq!(
            emu_mcu::emu_exec_i32(&res2, "xt_fpu_cmp_cvt", &[2.0_f32.to_bits() as i32, f32::NAN.to_bits() as i32], &mut mmio).unwrap(),
            0 + 2
        );

        // 3. FDiv32 cleanly returns status 10 (no silent miscompile)
        let div_insts = vec![
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::Param, 1, 0, 0, 1),
            MirInst::new(MirOp::FDiv32, 2, 0, 1, 0),
            MirInst::new(MirOp::FRet32, 0, 2, 0, 0),
        ];
        let m3 = make_single("xt_fpu_div_guard", div_insts, 2, 3);
        let res3 = codegen_module_cpu(&m3, TargetAbi::XtensaEsp32s3).expect("xtensa fdiv guard");
        assert_eq!(res3.metas[0].status, gpurustc_ir::CODEGEN_STATUS_UNSUPPORTED_64BIT_ON_MCU);
    }

    #[test]
    fn wave23_aarch64_cpu_elf64_and_emu_parity() {
        let mut m = MirModule::default();

        // Func 0: aa_arith(a, b, c) -> ((a + b) * c) ^ rotr32(a, 7) ^ umulh(a, b) + sdiv/srem/udiv/urem
        let f0_off = m.insts.len() as u32;
        m.insts.extend_from_slice(&[
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::Param, 1, 0, 0, 1),
            MirInst::new(MirOp::Param, 2, 0, 0, 2),
            MirInst::new(MirOp::Add, 3, 0, 1, 0),
            MirInst::new(MirOp::Mul, 4, 3, 2, 0),
            MirInst::new(MirOp::Rotr32, 5, 0, 0, 7),
            MirInst::new(MirOp::MulHiU, 6, 0, 1, 0),
            MirInst::new(MirOp::Div, 7, 0, 2, 0),
            MirInst::new(MirOp::Rem, 8, 0, 2, 0),
            MirInst::new(MirOp::BitXor, 9, 4, 5, 0),
            MirInst::new(MirOp::BitXor, 10, 9, 6, 0),
            MirInst::new(MirOp::Add, 11, 10, 7, 0),
            MirInst::new(MirOp::Add, 12, 11, 8, 0),
            MirInst::new(MirOp::Ret, 0, 12, 0, 0),
        ]);
        m.func_names.push("aa_arith".into());
        m.funcs.push(MirFuncHeader {
            inst_offset: f0_off,
            inst_count: (m.insts.len() as u32) - f0_off,
            param_count: 3,
            reg_count: 13,
            flags: 0,
        });

        // Func 1: aa_fib_rec(n) -> recursive bl call test
        let f1_off = m.insts.len() as u32;
        m.insts.extend_from_slice(&[
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::ConstI64, 1, 0, 0, 1),
            MirInst::new(MirOp::CmpLe, 2, 0, 1, 0),
            MirInst::new(MirOp::BrIfZero, 0, 2, 0, 0),
            MirInst::new(MirOp::Ret, 0, 0, 0, 0),
            MirInst::new(MirOp::Label, 0, 0, 0, 0),
            MirInst::new(MirOp::Sub, 3, 0, 1, 0),
            MirInst::new(MirOp::Arg, 0, 3, 0, 0),
            MirInst::new(MirOp::Call, 4, 0, 0, 1),
            MirInst::new(MirOp::ConstI64, 5, 0, 0, 2),
            MirInst::new(MirOp::Sub, 6, 0, 5, 0),
            MirInst::new(MirOp::Arg, 0, 6, 0, 0),
            MirInst::new(MirOp::Call, 7, 0, 0, 1),
            MirInst::new(MirOp::Add, 8, 4, 7, 0),
            MirInst::new(MirOp::Ret, 0, 8, 0, 0),
        ]);
        m.func_names.push("aa_fib_rec".into());
        m.funcs.push(MirFuncHeader {
            inst_offset: f1_off,
            inst_count: (m.insts.len() as u32) - f1_off,
            param_count: 1,
            reg_count: 9,
            flags: 0,
        });

        let res = codegen_module_cpu(&m, TargetAbi::Aarch64).expect("AArch64 codegen");
        let elf = write_object_file(&res).expect("AArch64 ELF64 .o");
        assert_eq!(&elf[0..4], b"\x7fELF");
        assert_eq!(elf[4], 2, "ELFCLASS64");
        assert_eq!(u16::from_le_bytes([elf[18], elf[19]]), 183, "EM_AARCH64 == 183");

        let (a, b, c) = (0x1234_5678_9ABC_DEF0u64 as i64, -77i64, 13i64);
        let exp = ((a.wrapping_add(b)).wrapping_mul(c) as u64
            ^ ((a as u32).rotate_right(7) as u64)
            ^ ((((a as u64 as u128) * (b as u64 as u128)) >> 64) as u64))
            .wrapping_add(a.wrapping_div(c) as u64)
            .wrapping_add(a.wrapping_rem(c) as u64) as i64;
        assert_eq!(
            aarch64::emu_exec_aarch64_i64(&res, "aa_arith", &[a, b, c]).unwrap(),
            exp
        );
        assert_eq!(aarch64::emu_exec_aarch64_i64(&res, "aa_fib_rec", &[0]).unwrap(), 0);
        assert_eq!(aarch64::emu_exec_aarch64_i64(&res, "aa_fib_rec", &[10]).unwrap(), 55);
        assert_eq!(aarch64::emu_exec_aarch64_i64(&res, "aa_fib_rec", &[15]).unwrap(), 610);
    }

    #[test]
    fn wave24_aarch64_fp_f64_f32_and_unsigned_parity() {
        let mut m = MirModule::default();

        // Func 0: f64 arithmetic + fdiv + i64<->f64 + NaN-safe FCmpLt64
        let f0_off = m.insts.len() as u32;
        m.insts.extend_from_slice(&[
            MirInst::new(MirOp::Param, 0, 0, 0, 0),     // a: f64 bits
            MirInst::new(MirOp::Param, 1, 0, 0, 1),     // b: f64 bits
            MirInst::new(MirOp::Param, 2, 0, 0, 2),     // k: i64
            MirInst::new(MirOp::FAdd64, 3, 0, 1, 0),    // a + b
            MirInst::new(MirOp::FSub64, 4, 3, 1, 0),    // (a + b) - b
            MirInst::new(MirOp::FMul64, 5, 4, 1, 0),    // * b
            MirInst::new(MirOp::FDiv64, 6, 5, 1, 0),    // / b
            MirInst::new(MirOp::I64ToF64, 7, 2, 0, 0),  // k as f64
            MirInst::new(MirOp::FAdd64, 8, 6, 7, 0),    // + k
            MirInst::new(MirOp::F64ToI64, 9, 8, 0, 0),  // as i64
            MirInst::new(MirOp::FCmpLt64, 10, 0, 1, 0), // a < b (0 on NaN)
            MirInst::new(MirOp::Add, 11, 9, 10, 0),
            MirInst::new(MirOp::Ret, 0, 11, 0, 0),
        ]);
        m.func_names.push("aa_f64".into());
        m.funcs.push(MirFuncHeader {
            inst_offset: f0_off,
            inst_count: (m.insts.len() as u32) - f0_off,
            param_count: 3,
            reg_count: 12,
            flags: 0,
        });

        // Func 1: f32 arithmetic + fdiv + i32<->f32 + NaN-safe FCmpLt32
        let f1_off = m.insts.len() as u32;
        m.insts.extend_from_slice(&[
            MirInst::new(MirOp::FParam32, 0, 0, 0, 0),
            MirInst::new(MirOp::FParam32, 1, 0, 0, 1),
            MirInst::new(MirOp::Param, 2, 0, 0, 2),
            MirInst::new(MirOp::FMul32, 3, 0, 1, 0),
            MirInst::new(MirOp::FDiv32, 4, 3, 1, 0),
            MirInst::new(MirOp::I32ToF32, 5, 2, 0, 0),
            MirInst::new(MirOp::FAdd32, 6, 4, 5, 0),
            MirInst::new(MirOp::F32ToI32, 7, 6, 0, 0),
            MirInst::new(MirOp::FCmpLt32, 8, 0, 1, 0),
            MirInst::new(MirOp::Add, 9, 7, 8, 0),
            MirInst::new(MirOp::FRet32, 0, 9, 0, 0),
        ]);
        m.func_names.push("aa_f32".into());
        m.funcs.push(MirFuncHeader {
            inst_offset: f1_off,
            inst_count: (m.insts.len() as u32) - f1_off,
            param_count: 3,
            reg_count: 10,
            flags: 0,
        });

        // Func 2: unsigned DivU, RemU, ShrU, CmpLtU
        let f2_off = m.insts.len() as u32;
        m.insts.extend_from_slice(&[
            MirInst::new(MirOp::Param, 0, 0, 0, 0),
            MirInst::new(MirOp::Param, 1, 0, 0, 1),
            MirInst::new(MirOp::DivU, 2, 0, 1, 0),
            MirInst::new(MirOp::RemU, 3, 0, 1, 0),
            MirInst::new(MirOp::CmpLtU, 4, 0, 1, 0),
            MirInst::new(MirOp::Add, 5, 2, 3, 0),
            MirInst::new(MirOp::Add, 6, 5, 4, 0),
            MirInst::new(MirOp::Ret, 0, 6, 0, 0),
        ]);
        m.func_names.push("aa_unsigned".into());
        m.funcs.push(MirFuncHeader {
            inst_offset: f2_off,
            inst_count: (m.insts.len() as u32) - f2_off,
            param_count: 2,
            reg_count: 7,
            flags: 0,
        });

        let res = codegen_module_cpu(&m, TargetAbi::Aarch64).expect("AArch64 FP codegen");
        assert_eq!(
            aarch64::emu_exec_aarch64_i64(
                &res,
                "aa_f64",
                &[(3.5_f64).to_bits() as i64, (7.0_f64).to_bits() as i64, 10]
            )
            .unwrap(),
            13 + 1
        );
        assert_eq!(
            aarch64::emu_exec_aarch64_i64(
                &res,
                "aa_f64",
                &[(3.5_f64).to_bits() as i64, f64::NAN.to_bits() as i64, 10]
            )
            .unwrap(),
            0 // NaN arithmetic -> 0, FCmpLt64(3.5, NaN) -> 0
        );
        assert_eq!(
            aarch64::emu_exec_aarch64_i64(
                &res,
                "aa_f32",
                &[(4.25_f32).to_bits() as i64, (2.0_f32).to_bits() as i64, 5]
            )
            .unwrap(),
            9 + 0
        );
        assert_eq!(
            aarch64::emu_exec_aarch64_i64(&res, "aa_unsigned", &[100, 7]).unwrap(),
            (100 / 7) + (100 % 7) + 0
        );
    }
}
