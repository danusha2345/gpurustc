//! Multi-level MIR optimizer (`-O0`, `-O1`, `-O2`) for `gpurustc`.
//!
//! Architecture-independent passes that improve both x86-64 and MCU
//! (`RISC-V RV32IMAC`, `ARM Cortex-M Thumb-2`) output while preserving
//! exact MMIO/division safety (never hoisting `Load*`, `Store*`, `Call`,
//! `Div`, or `Rem` out of loops).

use gpurustc_ir::{MirFuncHeader, MirInst, MirModule, MirOp, OptLevel, TargetAbi};

use crate::{MAX_LABELS, MAX_TRACKED_REGS};

const DEFAULT_INLINE_MAX_INSTS: usize = 24;
const DEFAULT_OS_INLINE_MAX_INSTS: usize = 4;
const CSE_TABLE_CAP: usize = 64;

#[inline]
fn is_ret_op(op: u16) -> bool {
    op == MirOp::Ret as u16 || op == MirOp::Ret2 as u16 || op == MirOp::FRet32 as u16
}

#[inline]
fn is_param_op(op: u16) -> bool {
    op == MirOp::Param as u16 || op == MirOp::FParam32 as u16
}

fn inline_max_insts() -> usize {
    match std::env::var("GPURUSTC_INLINE_MAX_INSTS") {
        Ok(raw) => raw.trim().parse::<usize>().unwrap_or(DEFAULT_INLINE_MAX_INSTS),
        Err(_) => DEFAULT_INLINE_MAX_INSTS,
    }
}

#[inline]
fn is_pure_op(op: u16) -> bool {
    op == MirOp::ConstI64 as u16
        || op == MirOp::Copy as u16
        || op == MirOp::Add as u16
        || op == MirOp::Sub as u16
        || op == MirOp::Mul as u16
        || (op >= MirOp::BitAnd as u16 && op <= MirOp::CmpGe as u16)
        || (op >= MirOp::FAdd64 as u16 && op <= MirOp::FCmpLt64 as u16)
        || op == MirOp::ShrU as u16
        || op == MirOp::Rotr32 as u16
        || (op >= MirOp::CmpLtU as u16 && op <= MirOp::CmpGeU as u16)
        || op == MirOp::BitClear as u16
        || (op >= MirOp::FAdd32 as u16 && op <= MirOp::FCmpLt32 as u16)
        || op == MirOp::MulHiU as u16
}

#[inline]
fn is_commutative(op: u16) -> bool {
    op == MirOp::Add as u16
        || op == MirOp::Mul as u16
        || op == MirOp::BitAnd as u16
        || op == MirOp::BitOr as u16
        || op == MirOp::BitXor as u16
        || op == MirOp::CmpEq as u16
        || op == MirOp::CmpNe as u16
        || op == MirOp::MulHiU as u16
}

#[inline]
fn is_cse_eligible(op: u16) -> bool {
    op == MirOp::Add as u16
        || op == MirOp::Sub as u16
        || op == MirOp::Mul as u16
        || (op >= MirOp::BitAnd as u16 && op <= MirOp::CmpGe as u16)
        || op == MirOp::ShrU as u16
        || op == MirOp::Rotr32 as u16
        || (op >= MirOp::CmpLtU as u16 && op <= MirOp::CmpGeU as u16)
        || op == MirOp::BitClear as u16
        || op == MirOp::MulHiU as u16
}

#[inline]
fn writes_dst(op: u16) -> bool {
    !matches!(
        op,
        x if x == MirOp::Nop as u16
            || x == MirOp::Label as u16
            || x == MirOp::Jmp as u16
            || x == MirOp::BrIfZero as u16
            || is_ret_op(x)
            || x == MirOp::Arg as u16
            || x == MirOp::Store64 as u16
            || x == MirOp::Store8 as u16
            || x == MirOp::Store32 as u16
            || x == MirOp::Store16 as u16
            || x == MirOp::Fence as u16
    )
}

fn for_each_read_reg(inst: &MirInst, mut f: impl FnMut(u16)) {
    let op = inst.op;
    if op == MirOp::Copy as u16
        || op == MirOp::Neg as u16
        || op == MirOp::BrIfZero as u16
        || op == MirOp::Ret as u16
        || op == MirOp::FRet32 as u16
        || op == MirOp::Arg as u16
        || op == MirOp::Load8 as u16
        || op == MirOp::Load16 as u16
        || op == MirOp::Load32 as u16
        || op == MirOp::I64ToF64 as u16
        || op == MirOp::F64ToI64 as u16
        || op == MirOp::I32ToF32 as u16
        || op == MirOp::F32ToI32 as u16
        || op == MirOp::Rotr32 as u16
    {
        f(inst.lhs);
    } else if (op >= MirOp::Add as u16 && op <= MirOp::Shr as u16)
        || (op >= MirOp::CmpEq as u16 && op <= MirOp::CmpGe as u16)
        || op == MirOp::Ret2 as u16
        || op == MirOp::Load64 as u16
        || op == MirOp::Store8 as u16
        || op == MirOp::Store16 as u16
        || op == MirOp::Store32 as u16
        || (op >= MirOp::FAdd64 as u16 && op <= MirOp::FDiv64 as u16)
        || op == MirOp::FCmpLt64 as u16
        || (op >= MirOp::FAdd32 as u16 && op <= MirOp::FDiv32 as u16)
        || op == MirOp::FCmpLt32 as u16
        || op == MirOp::ShrU as u16
        || (op >= MirOp::DivU as u16 && op <= MirOp::CmpGeU as u16)
        || op == MirOp::BitClear as u16
        || op == MirOp::MulHiU as u16
    {
        f(inst.lhs);
        f(inst.rhs);
    } else if op == MirOp::Store64 as u16 {
        f(inst.lhs);
        f(inst.rhs);
        f(inst.dst);
    }
}

fn remap_read_regs(inst: &mut MirInst, mut f: impl FnMut(u16) -> u16) {
    let op = inst.op;
    if op == MirOp::Copy as u16
        || op == MirOp::Neg as u16
        || op == MirOp::BrIfZero as u16
        || op == MirOp::Ret as u16
        || op == MirOp::FRet32 as u16
        || op == MirOp::Arg as u16
        || op == MirOp::Load8 as u16
        || op == MirOp::Load16 as u16
        || op == MirOp::Load32 as u16
        || op == MirOp::I64ToF64 as u16
        || op == MirOp::F64ToI64 as u16
        || op == MirOp::I32ToF32 as u16
        || op == MirOp::F32ToI32 as u16
        || op == MirOp::Rotr32 as u16
    {
        inst.lhs = f(inst.lhs);
    } else if (op >= MirOp::Add as u16 && op <= MirOp::Shr as u16)
        || (op >= MirOp::CmpEq as u16 && op <= MirOp::CmpGe as u16)
        || op == MirOp::Ret2 as u16
        || op == MirOp::Load64 as u16
        || op == MirOp::Store8 as u16
        || op == MirOp::Store16 as u16
        || op == MirOp::Store32 as u16
        || (op >= MirOp::FAdd64 as u16 && op <= MirOp::FDiv64 as u16)
        || op == MirOp::FCmpLt64 as u16
        || (op >= MirOp::FAdd32 as u16 && op <= MirOp::FDiv32 as u16)
        || op == MirOp::FCmpLt32 as u16
        || op == MirOp::ShrU as u16
        || (op >= MirOp::DivU as u16 && op <= MirOp::CmpGeU as u16)
        || op == MirOp::BitClear as u16
        || op == MirOp::MulHiU as u16
    {
        inst.lhs = f(inst.lhs);
        inst.rhs = f(inst.rhs);
    } else if op == MirOp::Store64 as u16 {
        inst.lhs = f(inst.lhs);
        inst.rhs = f(inst.rhs);
        inst.dst = f(inst.dst);
    }
}

fn max_reg_in(slice: &[MirInst], init_reg_count: u16) -> usize {
    let mut max_reg = init_reg_count as usize;
    for inst in slice {
        if inst.op == MirOp::Nop as u16 {
            continue;
        }
        if writes_dst(inst.op) {
            max_reg = max_reg.max(inst.dst as usize + 1);
        }
        for_each_read_reg(inst, |r| {
            max_reg = max_reg.max(r as usize + 1);
        });
    }
    max_reg
}

fn max_label_in(slice: &[MirInst]) -> Option<i64> {
    let mut mx: Option<i64> = None;
    for inst in slice {
        if inst.op == MirOp::Label as u16
            || inst.op == MirOp::Jmp as u16
            || inst.op == MirOp::BrIfZero as u16
        {
            mx = Some(mx.map_or(inst.imm, |m| m.max(inst.imm)));
        }
    }
    mx
}

/// Default `-O2` optimization pass preserving full semantic parity across
/// x86-64 and MCU targets.
pub fn optimize_mir_module(module: &mut MirModule) {
    optimize_mir_module_with_level(module, OptLevel::O2);
}

/// Full ABI-aware optimization pipeline (`O0`/`O1`/`O2`/`Os` + MCU or x86-64
/// register/immediate finalization). Must run identically before CPU and GPU
/// codegen to preserve byte-exact GPU<->CPU parity.
pub fn optimize_mir_module_for_abi(module: &mut MirModule, level: OptLevel, abi: TargetAbi) {
    if level == OptLevel::O0 {
        return;
    }
    optimize_mir_module_impl(module, level, abi.is_mcu());
    if abi.is_mcu() {
        strip_64bit_norm_for_mcu_abi(module, abi);
    } else {
        finalize_x86_64_vreg_opt(module, level);
    }
}

/// Universal x86-64 vreg & immediate finalization pass: countdown loops,
/// multi-use foldable constant splitting (`i32` + `0xFFFF_FFFF`), single-use
/// constant sinking, dead-copy coalescing, pure-def sinking, and loop-safe
/// live-range vreg reuse (collapses 100+ loop temps to ~12-16 live vregs).
pub fn finalize_x86_64_vreg_opt(module: &mut MirModule, level: OptLevel) {
    if level == OptLevel::O0 {
        return;
    }
    let mut new_insts = Vec::with_capacity(module.insts.len());
    for func in &mut module.funcs {
        let s = func.inst_offset as usize;
        let e = s
            .saturating_add(func.inst_count as usize)
            .min(module.insts.len());
        let mut fi = module.insts[s..e].to_vec();
        let mut next_reg = max_reg_in(&fi, func.reg_count);

        if level == OptLevel::O2 {
            fold_bool_norm_branches(&mut fi, next_reg);
            simplify_cfg(&mut fi);
            fold_branchless_abs(&mut fi, &mut next_reg, 63);
            fi = opt_local_pass(&fi, &mut next_reg, true, false);
            simplify_cfg(&mut fi);
        }
        if level == OptLevel::O2 || level == OptLevel::Os {
            normalize_counted_loops(&mut fi, &mut next_reg);
            simplify_cfg(&mut fi);
        }
        split_multi_use_foldable_consts_for_target(&mut fi, &mut next_reg, FoldTarget::X86_64);
        sink_single_use_consts_for_target(&mut fi, next_reg, FoldTarget::X86_64);
        coalesce_dead_copies(&mut fi, next_reg);
        sink_pure_def_past_last_read(&mut fi, next_reg);
        coalesce_inplace_loop_updates(&mut fi, next_reg);
        reuse_dead_vregs_for_target(&mut fi, &mut next_reg, FoldTarget::X86_64);
        coalesce_dead_copies(&mut fi, next_reg);
        eliminate_dead_code(&mut fi, next_reg);
        compact_vregs(&mut fi, &mut next_reg);

        let new_off = new_insts.len() as u32;
        for inst in fi {
            if inst.op != MirOp::Nop as u16 {
                new_insts.push(inst);
            }
        }
        func.inst_offset = new_off;
        func.inst_count = (new_insts.len() as u32) - new_off;
        func.reg_count = next_reg.min(u16::MAX as usize) as u16;
    }
    module.insts = new_insts;
}

/// Eliminate 64-bit-ABI sign/zero-extension idioms (`(x << 32) >> 32`, `x & 0xFFFF_FFFF`)
/// that are pure no-ops on native 32-bit MCU registers (`RV32IMAC`, `Thumb-2`),
/// and run universal MCU size/register passes (`normalize_counted_loops`,
/// `hoist_diamond_common_prefix`, `hoist_loop_large_consts`, copy coalescing,
/// target-aware `reuse_dead_vregs`, and `compact_vregs`).
/// Must run identically before CPU and GPU MCU codegen to keep byte parity.
pub fn strip_64bit_norm_for_mcu(module: &mut MirModule) {
    strip_64bit_norm_for_mcu_target(module, false);
}

/// Target-aware variant of [`strip_64bit_norm_for_mcu`] (`is_thumb = true` for Thumb-2).
pub fn strip_64bit_norm_for_mcu_target(module: &mut MirModule, is_thumb: bool) {
    let abi = if is_thumb {
        TargetAbi::Thumbv7em
    } else {
        TargetAbi::Riscv32Imac
    };
    strip_64bit_norm_for_mcu_abi(module, abi);
}

/// Full ABI-aware MCU normalization pass (`Riscv32Imac`, `Thumbv7em`, `Thumbv6m`, `XtensaEsp32s3`).
pub fn strip_64bit_norm_for_mcu_abi(module: &mut MirModule, abi: TargetAbi) {
    let is_thumb = abi.is_thumb();
    let is_v6m = abi.is_thumbv6m();
    let is_xtensa = abi.is_xtensa();
    let fold_target = if is_xtensa {
        FoldTarget::Xtensa
    } else {
        FoldTarget::Mcu { is_thumb, is_v6m }
    };
    let mut new_insts = Vec::with_capacity(module.insts.len());
    for func in &mut module.funcs {
        let s = func.inst_offset as usize;
        let e = s.saturating_add(func.inst_count as usize).min(module.insts.len());
        let mut fi = module.insts[s..e].to_vec();
        let mut next_reg = max_reg_in(&fi, func.reg_count);

        // Track function-wide single-definition constants (survives LICM hoisting
        // of `32` / `0xFFFF_FFFF` out of loops at `-O2`) alongside per-block `cval`.
        let mut def_count = vec![0u32; next_reg];
        let mut single_const = vec![None::<i64>; next_reg];
        for inst in &fi {
            if writes_dst(inst.op) && (inst.dst as usize) < next_reg {
                let d = inst.dst as usize;
                def_count[d] += 1;
                if def_count[d] == 1 && inst.op == MirOp::ConstI64 as u16 {
                    single_const[d] = Some(inst.imm);
                } else {
                    single_const[d] = None;
                }
            }
        }

        // Identify constant registers holding 32 or 0xFFFF_FFFF in each basic block.
        let mut cval = vec![None::<i64>; next_reg];
        let mut shl32_src = vec![None::<u16>; next_reg];
        for i in 0..fi.len() {
            let inst = fi[i];
            match inst.op {
                x if x == MirOp::Nop as u16 => continue,
                x if x == MirOp::Label as u16
                    || x == MirOp::Jmp as u16
                    || x == MirOp::BrIfZero as u16
                    || is_ret_op(x)
                    || x == MirOp::Call as u16 =>
                {
                    cval.fill(None);
                    shl32_src.fill(None);
                    continue;
                }
                x if x == MirOp::ConstI64 as u16 => {
                    let d = inst.dst as usize;
                    if d < next_reg {
                        cval[d] = Some(inst.imm);
                        shl32_src[d] = None;
                    }
                }
                x if x == MirOp::Shl as u16 => {
                    let d = inst.dst as usize;
                    let rhs_is_32 = (inst.rhs as usize) < next_reg
                        && (cval[inst.rhs as usize] == Some(32)
                            || single_const[inst.rhs as usize] == Some(32));
                    if d < next_reg {
                        cval[d] = None;
                        shl32_src[d] = if rhs_is_32 { Some(inst.lhs) } else { None };
                    }
                }
                x if x == MirOp::Shr as u16 || x == MirOp::ShrU as u16 => {
                    let rhs_is_32 = (inst.rhs as usize) < next_reg
                        && (cval[inst.rhs as usize] == Some(32)
                            || single_const[inst.rhs as usize] == Some(32));
                    let src_opt = if (inst.lhs as usize) < next_reg { shl32_src[inst.lhs as usize] } else { None };
                    if rhs_is_32 {
                        if let Some(orig_x) = src_opt {
                            fi[i] = MirInst::new(MirOp::Copy, inst.dst, orig_x, 0, 0);
                        }
                    }
                    let d = inst.dst as usize;
                    if d < next_reg {
                        cval[d] = None;
                        shl32_src[d] = None;
                    }
                }
                x if x == MirOp::BitAnd as u16 => {
                    let l_mask = (inst.lhs as usize) < next_reg
                        && (cval[inst.lhs as usize] == Some(0xFFFF_FFFF)
                            || single_const[inst.lhs as usize] == Some(0xFFFF_FFFF));
                    let r_mask = (inst.rhs as usize) < next_reg
                        && (cval[inst.rhs as usize] == Some(0xFFFF_FFFF)
                            || single_const[inst.rhs as usize] == Some(0xFFFF_FFFF));
                    if r_mask {
                        fi[i] = MirInst::new(MirOp::Copy, inst.dst, inst.lhs, 0, 0);
                    } else if l_mask {
                        fi[i] = MirInst::new(MirOp::Copy, inst.dst, inst.rhs, 0, 0);
                    }
                    let d = inst.dst as usize;
                    if d < next_reg {
                        cval[d] = None;
                        shl32_src[d] = None;
                    }
                }
                _ => {
                    if writes_dst(inst.op) && (inst.dst as usize) < next_reg {
                        let d = inst.dst as usize;
                        cval[d] = None;
                        shl32_src[d] = None;
                    }
                }
            }
        }

        // Propagate copies, re-fold, and run universal MCU size/register passes.
        fi = opt_local_pass(&fi, &mut next_reg, true, true);
        fold_bool_norm_branches(&mut fi, next_reg);
        simplify_mcu_known_bits(&mut fi, next_reg, func.param_count, func.flags);
        eliminate_dead_code(&mut fi, next_reg);
        coalesce_dead_copies(&mut fi, next_reg);
        fold_mcu_signbit_mul(&mut fi, next_reg);
        fold_mcu_lsb_mul(&mut fi, &mut next_reg);
        normalize_counted_loops(&mut fi, &mut next_reg);
        hoist_diamond_common_prefix(&mut fi);
        recognize_mcu_rotr32(&mut fi, next_reg);
        if is_thumb {
            recognize_mcu_bitclear(&mut fi, next_reg);
        }
        fold_signed_range_checks(&mut fi, &mut next_reg, is_thumb);
        fold_branchless_abs(&mut fi, &mut next_reg, 31);
        fold_leaf_tail_returns(&mut fi, is_thumb);
        sink_pure_def_past_last_read(&mut fi, next_reg);
        split_multi_use_foldable_consts_for_target(&mut fi, &mut next_reg, fold_target);
        sink_single_use_consts_for_target(&mut fi, next_reg, fold_target);
        if !is_xtensa {
            hoist_loop_large_consts(&mut fi, next_reg, is_thumb, is_v6m);
        }
        eliminate_dead_code(&mut fi, next_reg);
        coalesce_dead_copies(&mut fi, next_reg);
        coalesce_inplace_loop_updates(&mut fi, next_reg);
        reuse_dead_vregs_for_target(&mut fi, &mut next_reg, fold_target);
        compact_vregs(&mut fi, &mut next_reg);
        if is_xtensa {
            // Re-run leaf tail-return folding after vreg reuse/compaction so functions
            // whose pre-reuse distinct vreg count exceeded `reg_cap` still fold `Jmp(L_ret)` -> `Ret`.
            fold_leaf_tail_returns(&mut fi, false);
        }

        let new_off = new_insts.len() as u32;
        for inst in fi {
            if inst.op != MirOp::Nop as u16 {
                new_insts.push(inst);
            }
        }
        func.inst_offset = new_off;
        func.inst_count = (new_insts.len() as u32) - new_off;
        func.reg_count = next_reg.min(u16::MAX as usize) as u16;
    }
    module.insts = new_insts;
}

/// Optimize `module` according to `level`:
/// - `O0`: untouched
/// - `O1`: fast intra-block copy/const prop, algebraic folds, DCE
/// - `O2`: small leaf-function inlining (`<= 24` insts), `O1`, CSE/GVN, CFG simplification,
///   32-bit rotate recognition, safe unsigned div/rem strength reduction, LICM
/// - `Os`: size-driven (tiny leaf-inlining `<= 4` insts, NO LICM to minimize reg pressure/spills,
///   full const/copy/CSE/CFG/DCE/rotr32)
pub fn optimize_mir_module_with_level(module: &mut MirModule, level: OptLevel) {
    optimize_mir_module_impl(module, level, false);
}

fn optimize_mir_module_impl(module: &mut MirModule, level: OptLevel, is_mcu_32bit: bool) {
    if level == OptLevel::O0 {
        return;
    }

    if level == OptLevel::O2 {
        let max_inline = inline_max_insts();
        if max_inline > 0 {
            inline_small_leaf_functions(module, max_inline);
        }
    } else if level == OptLevel::Os {
        let max_inline = std::env::var("GPURUSTC_INLINE_MAX_INSTS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_OS_INLINE_MAX_INSTS)
            .min(DEFAULT_OS_INLINE_MAX_INSTS);
        if max_inline > 0 {
            inline_small_leaf_functions(module, max_inline);
        }
    }

    let mut new_insts = Vec::with_capacity(module.insts.len());
    for func in &mut module.funcs {
        let start = func.inst_offset as usize;
        let end = start
            .saturating_add(func.inst_count as usize)
            .min(module.insts.len());
        let mut func_insts = module.insts[start..end].to_vec();
        let mut next_reg = max_reg_in(&func_insts, func.reg_count);

        if level == OptLevel::O2 || level == OptLevel::Os {
            // Pass A: CFG cleanup + local opts + CSE + rotate recognition
            func_insts = opt_local_pass(&func_insts, &mut next_reg, true, is_mcu_32bit);
            fold_bool_norm_branches(&mut func_insts, next_reg);
            simplify_cfg(&mut func_insts);
            recognize_rotr32(&mut func_insts);
            elide_redundant_u32_masks(&mut func_insts, &mut next_reg);
            func_insts = opt_local_pass(&func_insts, &mut next_reg, true, is_mcu_32bit);
            if level == OptLevel::O2 {
                // Pass B: LICM only at -O2 (skip at -Os to avoid extra live regs / stack spills)
                hoist_loop_invariants(&mut func_insts, next_reg);
                simplify_cfg(&mut func_insts);
                func_insts = opt_local_pass(&func_insts, &mut next_reg, true, is_mcu_32bit);
            } else {
                simplify_cfg(&mut func_insts);
            }
            eliminate_dead_code(&mut func_insts, next_reg);
            compact_vregs(&mut func_insts, &mut next_reg);
        } else {
            func_insts = opt_local_pass(&func_insts, &mut next_reg, false, is_mcu_32bit);
            fold_bool_norm_branches(&mut func_insts, next_reg);
            eliminate_dead_code(&mut func_insts, next_reg);
            compact_vregs(&mut func_insts, &mut next_reg);
        }

        let new_offset = new_insts.len() as u32;
        for inst in func_insts {
            if inst.op != MirOp::Nop as u16 {
                new_insts.push(inst);
            }
        }
        func.inst_offset = new_offset;
        func.inst_count = (new_insts.len() as u32) - new_offset;
        func.reg_count = next_reg.min(u16::MAX as usize) as u16;
    }

    module.insts = new_insts;
}

/// Module-level pass: inline call-free leaf functions with `<= max_insts`
/// instructions into their callers when register & label budgets permit.
fn inline_small_leaf_functions(module: &mut MirModule, max_insts: usize) {
    let nf = module.funcs.len();
    if nf <= 1 {
        return;
    }
    let orig_funcs = module.funcs.clone();
    let orig_insts = module.insts.clone();

    let mut eligible = vec![false; nf];
    for (idx, f) in orig_funcs.iter().enumerate() {
        let s = f.inst_offset as usize;
        let e = s.saturating_add(f.inst_count as usize).min(orig_insts.len());
        let body = &orig_insts[s..e];
        let has_call = body.iter().any(|i| i.op == MirOp::Call as u16);
        let has_multi_or_vfp_abi = body.iter().any(|i| {
            i.op == MirOp::Ret2 as u16
                || i.op == MirOp::FRet32 as u16
                || i.op == MirOp::FParam32 as u16
        });
        if !has_call
            && !has_multi_or_vfp_abi
            && f.inst_count > 0
            && (f.inst_count as usize) <= max_insts
            && f.param_count <= 4
        {
            eligible[idx] = true;
        }
    }
    if !eligible.iter().any(|&b| b) {
        return;
    }

    let mut new_insts = Vec::with_capacity(orig_insts.len());
    for (caller_idx, caller) in module.funcs.iter_mut().enumerate() {
        let s = orig_funcs[caller_idx].inst_offset as usize;
        let e = s
            .saturating_add(orig_funcs[caller_idx].inst_count as usize)
            .min(orig_insts.len());
        let src = &orig_insts[s..e];

        let mut caller_next_reg = max_reg_in(src, caller.reg_count);
        let mut caller_next_label = max_label_in(src).map_or(0i64, |m| m + 1);
        let mut out = Vec::with_capacity(src.len());
        let mut pending_args: [Option<u16>; 4] = [None; 4];

        let mut i = 0usize;
        while i < src.len() {
            let inst = src[i];
            if inst.op == MirOp::Arg as u16 {
                let aidx = inst.imm as usize;
                // Only defer Arg if the matching Call belongs to an eligible callee.
                let mut j = i + 1;
                while j < src.len() && src[j].op == MirOp::Arg as u16 {
                    j += 1;
                }
                if j < src.len()
                    && src[j].op == MirOp::Call as u16
                    && (src[j].imm as usize) < nf
                    && eligible[src[j].imm as usize]
                    && src[j].imm as usize != caller_idx
                    && aidx < 4
                {
                    pending_args[aidx] = Some(inst.lhs);
                    i += 1;
                    continue;
                }
                pending_args = [None; 4];
                out.push(inst);
                i += 1;
                continue;
            }

            if inst.op == MirOp::Call as u16 {
                let callee_idx = inst.imm as usize;
                if callee_idx < nf && callee_idx != caller_idx && eligible[callee_idx] {
                    let cf = orig_funcs[callee_idx];
                    let cs = cf.inst_offset as usize;
                    let ce = cs.saturating_add(cf.inst_count as usize).min(orig_insts.len());
                    let cbody = &orig_insts[cs..ce];
                    let c_regs = max_reg_in(cbody, cf.reg_count);
                    let c_labels = max_label_in(cbody).map_or(0i64, |m| m + 1);

                    // Verify all referenced params have pending args and budgets fit.
                    let params_ok = cbody.iter().all(|ci| {
                        ci.op != MirOp::Param as u16
                            || ((ci.imm as usize) < 4 && pending_args[ci.imm as usize].is_some())
                    });
                    let reg_budget_ok = caller_next_reg + c_regs <= MAX_TRACKED_REGS;
                    let lbl_budget_ok =
                        (caller_next_label + c_labels + 1) < (MAX_LABELS as i64);

                    if params_ok && reg_budget_ok && lbl_budget_ok && out.len() + cbody.len() <= 512 {
                        let vreg_base = caller_next_reg as u16;
                        caller_next_reg += c_regs;
                        let lbl_base = caller_next_label;
                        let exit_lbl = lbl_base + c_labels;
                        caller_next_label = exit_lbl + 1;

                        let call_dst = inst.dst;
                        // Avoid redundant trailing Jmp if Ret is the very last instruction.
                        let last_non_nop = cbody
                            .iter()
                            .rposition(|ci| ci.op != MirOp::Nop as u16);

                        let mut need_exit_label = false;
                        for (ci_idx, &orig_ci) in cbody.iter().enumerate() {
                            let mut ci = orig_ci;
                            match ci.op {
                                x if x == MirOp::Nop as u16 => continue,
                                x if x == MirOp::Param as u16 => {
                                    let arg_reg = pending_args[ci.imm as usize].unwrap();
                                    out.push(MirInst::new(
                                        MirOp::Copy,
                                        ci.dst + vreg_base,
                                        arg_reg,
                                        0,
                                        0,
                                    ));
                                }
                                x if x == MirOp::Ret as u16 => {
                                    out.push(MirInst::new(
                                        MirOp::Copy,
                                        call_dst,
                                        ci.lhs + vreg_base,
                                        0,
                                        0,
                                    ));
                                    if Some(ci_idx) != last_non_nop {
                                        out.push(MirInst::new(MirOp::Jmp, 0, 0, 0, exit_lbl));
                                        need_exit_label = true;
                                    }
                                }
                                x if x == MirOp::Label as u16
                                    || x == MirOp::Jmp as u16 =>
                                {
                                    ci.imm += lbl_base;
                                    out.push(ci);
                                }
                                x if x == MirOp::BrIfZero as u16 => {
                                    ci.lhs += vreg_base;
                                    ci.imm += lbl_base;
                                    out.push(ci);
                                }
                                _ => {
                                    if writes_dst(ci.op) {
                                        ci.dst += vreg_base;
                                    }
                                    remap_read_regs(&mut ci, |r| r + vreg_base);
                                    out.push(ci);
                                }
                            }
                        }
                        if need_exit_label {
                            out.push(MirInst::new(MirOp::Label, 0, 0, 0, exit_lbl));
                        }
                        pending_args = [None; 4];
                        i += 1;
                        continue;
                    }
                }
                // Could not inline: flush any buffered Arg instructions verbatim!
                for (aidx, maybe_r) in pending_args.iter_mut().enumerate() {
                    if let Some(r) = maybe_r.take() {
                        out.push(MirInst::new(MirOp::Arg, 0, r, 0, aidx as i64));
                    }
                }
                out.push(inst);
                i += 1;
                continue;
            }

            // Flush any stray pending args before unrelated instructions.
            for (aidx, maybe_r) in pending_args.iter_mut().enumerate() {
                if let Some(r) = maybe_r.take() {
                    out.push(MirInst::new(MirOp::Arg, 0, r, 0, aidx as i64));
                }
            }
            out.push(inst);
            i += 1;
        }

        let new_off = new_insts.len() as u32;
        new_insts.extend_from_slice(&out);
        caller.inst_offset = new_off;
        caller.inst_count = out.len() as u32;
        caller.reg_count = caller_next_reg.min(u16::MAX as usize) as u16;
    }

    module.insts = new_insts;
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct CseKey {
    op: u16,
    lhs: u16,
    rhs: u16,
    imm: i64,
}

#[derive(Clone, Copy)]
struct CseEntry {
    key: CseKey,
    dst: u16,
}

fn opt_local_pass(
    src_slice: &[MirInst],
    next_reg: &mut usize,
    enable_o2: bool,
    is_mcu_32bit: bool,
) -> Vec<MirInst> {
    let mut max_reg = *next_reg;
    let mut const_val: Vec<Option<i64>> = vec![None; max_reg];
    let mut copy_of: Vec<Option<u16>> = vec![None; max_reg];
    let mut non_neg: Vec<bool> = vec![false; max_reg];
    let mut cse: Vec<CseEntry> = Vec::with_capacity(CSE_TABLE_CAP);
    let mut func_insts: Vec<MirInst> = Vec::with_capacity(src_slice.len());

    let reset_block = |cv: &mut [Option<i64>],
                       co: &mut [Option<u16>],
                       nn: &mut [bool],
                       cse: &mut Vec<CseEntry>| {
        cv.fill(None);
        co.fill(None);
        nn.fill(false);
        cse.clear();
    };

    let invalidate_reg = |r: u16,
                          cv: &mut [Option<i64>],
                          co: &mut [Option<u16>],
                          nn: &mut [bool],
                          cse: &mut Vec<CseEntry>| {
        let idx = r as usize;
        if idx < cv.len() {
            cv[idx] = None;
            co[idx] = None;
            nn[idx] = false;
        }
        for slot in co.iter_mut() {
            if *slot == Some(r) {
                *slot = None;
            }
        }
        cse.retain(|e| e.dst != r && e.key.lhs != r && e.key.rhs != r);
    };

    let resolve_copy = |r: u16, co: &[Option<u16>]| -> u16 {
        let idx = r as usize;
        if idx < co.len() {
            co[idx].unwrap_or(r)
        } else {
            r
        }
    };

    let get_const = |r: u16, cv: &[Option<i64>]| -> Option<i64> {
        let idx = r as usize;
        if idx < cv.len() { cv[idx] } else { None }
    };

    let is_non_neg_const = |v: i64| -> bool {
        if is_mcu_32bit {
            (v as i32) >= 0
        } else {
            v >= 0
        }
    };

    let is_non_neg = |r: u16, cv: &[Option<i64>], nn: &[bool]| -> bool {
        let idx = r as usize;
        if idx < cv.len() {
            if let Some(v) = cv[idx] {
                return is_non_neg_const(v);
            }
            nn[idx]
        } else {
            false
        }
    };

    for &orig in src_slice {
        let mut inst = orig;
        let op = inst.op;

        if op == MirOp::Nop as u16 {
            continue;
        }
        if op == MirOp::Label as u16 || op == MirOp::Jmp as u16 {
            reset_block(&mut const_val, &mut copy_of, &mut non_neg, &mut cse);
            func_insts.push(inst);
            continue;
        }

        // Copy-propagate read operands
        remap_read_regs(&mut inst, |r| resolve_copy(r, &copy_of));

        // Constant BrIfZero -> Jmp or Nop when -O2 enabled
        if enable_o2 && op == MirOp::BrIfZero as u16 {
            if let Some(cond) = get_const(inst.lhs, &const_val) {
                reset_block(&mut const_val, &mut copy_of, &mut non_neg, &mut cse);
                if cond == 0 {
                    func_insts.push(MirInst::new(MirOp::Jmp, 0, 0, 0, inst.imm));
                }
                continue;
            }
        }

        // Block barriers that read operands before resetting state
        if op == MirOp::BrIfZero as u16
            || is_ret_op(op)
            || op == MirOp::Call as u16
            || op == MirOp::Store64 as u16
            || op == MirOp::Store8 as u16
            || op == MirOp::Store16 as u16
            || op == MirOp::Store32 as u16
            || op == MirOp::Fence as u16
        {
            reset_block(&mut const_val, &mut copy_of, &mut non_neg, &mut cse);
            func_insts.push(inst);
            continue;
        }

        if op == MirOp::Arg as u16 {
            func_insts.push(inst);
            continue;
        }
        if is_param_op(op)
            || op == MirOp::Load64 as u16
            || op == MirOp::Load8 as u16
            || op == MirOp::Load16 as u16
            || op == MirOp::Load32 as u16
        {
            invalidate_reg(inst.dst, &mut const_val, &mut copy_of, &mut non_neg, &mut cse);
            if (op == MirOp::Load8 as u16
                || op == MirOp::Load16 as u16
                || (!is_mcu_32bit && op == MirOp::Load32 as u16))
                && (inst.dst as usize) < non_neg.len()
            {
                non_neg[inst.dst as usize] = true;
            }
            func_insts.push(inst);
            continue;
        }

        let cl = get_const(inst.lhs, &const_val);
        let cr = get_const(inst.rhs, &const_val);
        let lhs_nn = is_non_neg(inst.lhs, &const_val, &non_neg);

        let mut folded_const: Option<i64> = None;
        let mut simplified_copy: Option<u16> = None;
        let mut emit_shift_pair: Option<(MirOp, u16, i64)> = None;
        let mut emit_and_imm: Option<(u16, i64)> = None;
        let mut result_non_neg = false;

        match op {
            x if x == MirOp::ConstI64 as u16 => {
                folded_const = Some(inst.imm);
            }
            x if x == MirOp::Copy as u16 => {
                if inst.dst == inst.lhs {
                    continue;
                }
                if let Some(v) = cl {
                    folded_const = Some(v);
                } else {
                    simplified_copy = Some(inst.lhs);
                    result_non_neg = lhs_nn;
                }
            }
            x if x == MirOp::Neg as u16 => {
                if let Some(a) = cl {
                    folded_const = Some(a.wrapping_neg());
                }
            }
            x if x == MirOp::Rotr32 as u16 => {
                let sh = (inst.imm as u32) & 31;
                result_non_neg = !is_mcu_32bit;
                if let Some(a) = cl {
                    folded_const = Some((a as u32).rotate_right(sh) as u64 as i64);
                } else if sh == 0 && lhs_nn {
                    simplified_copy = Some(inst.lhs);
                }
            }
            x if x == MirOp::Add as u16 => match (cl, cr) {
                (Some(a), Some(b)) => folded_const = Some(a.wrapping_add(b)),
                (_, Some(0)) => {
                    simplified_copy = Some(inst.lhs);
                    result_non_neg = lhs_nn;
                }
                (Some(0), _) => {
                    simplified_copy = Some(inst.rhs);
                    result_non_neg = is_non_neg(inst.rhs, &const_val, &non_neg);
                }
                _ => {}
            },
            x if x == MirOp::Sub as u16 => match (cl, cr) {
                (Some(a), Some(b)) => folded_const = Some(a.wrapping_sub(b)),
                (_, Some(0)) => {
                    simplified_copy = Some(inst.lhs);
                    result_non_neg = lhs_nn;
                }
                (Some(0), _) => {
                    inst = MirInst::new(MirOp::Neg, inst.dst, inst.rhs, 0, 0);
                }
                _ if inst.lhs == inst.rhs => folded_const = Some(0),
                _ => {}
            },
            x if x == MirOp::Mul as u16 => match (cl, cr) {
                (Some(a), Some(b)) => folded_const = Some(a.wrapping_mul(b)),
                (_, Some(0)) | (Some(0), _) => folded_const = Some(0),
                (_, Some(1)) => {
                    simplified_copy = Some(inst.lhs);
                    result_non_neg = lhs_nn;
                }
                (Some(1), _) => {
                    simplified_copy = Some(inst.rhs);
                    result_non_neg = is_non_neg(inst.rhs, &const_val, &non_neg);
                }
                (_, Some(-1)) => {
                    inst = MirInst::new(MirOp::Neg, inst.dst, inst.lhs, 0, 0);
                }
                (Some(-1), _) => {
                    inst = MirInst::new(MirOp::Neg, inst.dst, inst.rhs, 0, 0);
                }
                (_, Some(c))
                    if c > 1 && (c as u64).is_power_of_two() && max_reg < MAX_TRACKED_REGS =>
                {
                    emit_shift_pair = Some((MirOp::Shl, inst.lhs, (c as u64).trailing_zeros() as i64));
                }
                (Some(c), _)
                    if c > 1 && (c as u64).is_power_of_two() && max_reg < MAX_TRACKED_REGS =>
                {
                    emit_shift_pair = Some((MirOp::Shl, inst.rhs, (c as u64).trailing_zeros() as i64));
                }
                _ => {}
            },
            x if x == MirOp::Div as u16 => match (cl, cr) {
                (Some(a), Some(b)) if b != 0 && !(a == i64::MIN && b == -1) => {
                    folded_const = Some(a / b);
                }
                (_, Some(1)) => {
                    simplified_copy = Some(inst.lhs);
                    result_non_neg = lhs_nn;
                }
                (_, Some(c))
                    if enable_o2
                        && lhs_nn
                        && c > 1
                        && (!is_mcu_32bit || c <= 0x4000_0000)
                        && (c as u64).is_power_of_two()
                        && max_reg < MAX_TRACKED_REGS =>
                {
                    emit_shift_pair = Some((MirOp::ShrU, inst.lhs, (c as u64).trailing_zeros() as i64));
                    result_non_neg = true;
                }
                _ => {}
            },
            x if x == MirOp::Rem as u16 => match (cl, cr) {
                (Some(a), Some(b)) if b != 0 && !(a == i64::MIN && b == -1) => {
                    folded_const = Some(a % b);
                }
                (_, Some(1)) => folded_const = Some(0),
                (_, Some(c))
                    if enable_o2
                        && lhs_nn
                        && c > 1
                        && (!is_mcu_32bit || c <= 0x4000_0000)
                        && (c as u64).is_power_of_two()
                        && max_reg < MAX_TRACKED_REGS =>
                {
                    emit_and_imm = Some((inst.lhs, c - 1));
                    result_non_neg = true;
                }
                _ => {}
            },
            x if x == MirOp::BitAnd as u16 => {
                if let (Some(a), _) = (cl, cr) {
                    if is_non_neg_const(a) {
                        result_non_neg = true;
                    }
                }
                if let (_, Some(b)) = (cl, cr) {
                    if is_non_neg_const(b) {
                        result_non_neg = true;
                    }
                }
                match (cl, cr) {
                    (Some(a), Some(b)) => folded_const = Some(a & b),
                    (_, Some(0)) | (Some(0), _) => folded_const = Some(0),
                    (_, Some(-1)) => {
                        simplified_copy = Some(inst.lhs);
                        result_non_neg = lhs_nn;
                    }
                    (Some(-1), _) => {
                        simplified_copy = Some(inst.rhs);
                        result_non_neg = is_non_neg(inst.rhs, &const_val, &non_neg);
                    }
                    _ if inst.lhs == inst.rhs => {
                        simplified_copy = Some(inst.lhs);
                        result_non_neg = lhs_nn;
                    }
                    _ => {}
                }
            }
            x if x == MirOp::BitClear as u16 => match (cl, cr) {
                (Some(a), Some(b)) => folded_const = Some(a & !b),
                (_, Some(0)) => {
                    simplified_copy = Some(inst.lhs);
                    result_non_neg = lhs_nn;
                }
                (_, Some(-1)) => folded_const = Some(0),
                _ if inst.lhs == inst.rhs => folded_const = Some(0),
                _ => {
                    if lhs_nn {
                        result_non_neg = true;
                    }
                }
            },
            x if x == MirOp::BitOr as u16 => match (cl, cr) {
                (Some(a), Some(b)) => folded_const = Some(a | b),
                (_, Some(0)) => {
                    simplified_copy = Some(inst.lhs);
                    result_non_neg = lhs_nn;
                }
                (Some(0), _) => {
                    simplified_copy = Some(inst.rhs);
                    result_non_neg = is_non_neg(inst.rhs, &const_val, &non_neg);
                }
                (_, Some(-1)) | (Some(-1), _) => folded_const = Some(-1),
                _ if inst.lhs == inst.rhs => {
                    simplified_copy = Some(inst.lhs);
                    result_non_neg = lhs_nn;
                }
                _ => {
                    if lhs_nn && is_non_neg(inst.rhs, &const_val, &non_neg) {
                        result_non_neg = true;
                    }
                }
            },
            x if x == MirOp::BitXor as u16 => match (cl, cr) {
                (Some(a), Some(b)) => folded_const = Some(a ^ b),
                (_, Some(0)) => {
                    simplified_copy = Some(inst.lhs);
                    result_non_neg = lhs_nn;
                }
                (Some(0), _) => {
                    simplified_copy = Some(inst.rhs);
                    result_non_neg = is_non_neg(inst.rhs, &const_val, &non_neg);
                }
                _ if inst.lhs == inst.rhs => folded_const = Some(0),
                _ => {
                    if lhs_nn && is_non_neg(inst.rhs, &const_val, &non_neg) {
                        result_non_neg = true;
                    }
                }
            },
            x if x == MirOp::Shl as u16 => match (cl, cr) {
                (Some(a), Some(b)) => folded_const = Some(a.wrapping_shl((b as u32) & 63)),
                (_, Some(b)) if (b & 63) == 0 => {
                    simplified_copy = Some(inst.lhs);
                    result_non_neg = lhs_nn;
                }
                (Some(0), _) => folded_const = Some(0),
                _ => {}
            },
            x if x == MirOp::Shr as u16 => match (cl, cr) {
                (Some(a), Some(b)) => folded_const = Some(a.wrapping_shr((b as u32) & 63)),
                (_, Some(b)) if (b & 63) == 0 => {
                    simplified_copy = Some(inst.lhs);
                    result_non_neg = lhs_nn;
                }
                (Some(0), _) => folded_const = Some(0),
                _ => {
                    if lhs_nn {
                        result_non_neg = true;
                    }
                }
            },
            x if x == MirOp::ShrU as u16 => match (cl, cr) {
                (Some(a), Some(b)) => {
                    folded_const = Some(((a as u64).wrapping_shr((b as u32) & 63)) as i64)
                }
                (_, Some(b)) if (b & 63) == 0 => {
                    simplified_copy = Some(inst.lhs);
                    result_non_neg = lhs_nn;
                }
                (Some(0), _) => folded_const = Some(0),
                _ => {
                    if let Some(b) = cr {
                        if (b & 63) > 0 {
                            result_non_neg = true;
                        }
                    } else if lhs_nn {
                        result_non_neg = true;
                    }
                }
            },
            x if x == MirOp::DivU as u16 => match (cl, cr) {
                (Some(a), Some(b)) if b != 0 => {
                    folded_const = Some(((a as u64) / (b as u64)) as i64);
                }
                (_, Some(1)) => {
                    simplified_copy = Some(inst.lhs);
                    result_non_neg = lhs_nn;
                }
                (_, Some(c))
                    if enable_o2
                        && (c as u64) > 1
                        && (c as u64).is_power_of_two()
                        && max_reg < MAX_TRACKED_REGS =>
                {
                    emit_shift_pair = Some((MirOp::ShrU, inst.lhs, (c as u64).trailing_zeros() as i64));
                    result_non_neg = true;
                }
                _ => {}
            },
            x if x == MirOp::RemU as u16 => match (cl, cr) {
                (Some(a), Some(b)) if b != 0 => {
                    folded_const = Some(((a as u64) % (b as u64)) as i64);
                }
                (_, Some(1)) => folded_const = Some(0),
                (_, Some(c))
                    if enable_o2
                        && (c as u64) > 1
                        && (c as u64).is_power_of_two()
                        && max_reg < MAX_TRACKED_REGS =>
                {
                    emit_and_imm = Some((inst.lhs, ((c as u64) - 1) as i64));
                    result_non_neg = is_non_neg(inst.rhs, &const_val, &non_neg);
                }
                _ => {}
            },
            x if x >= MirOp::CmpEq as u16 && x <= MirOp::CmpGe as u16 => {
                result_non_neg = true;
                if let (Some(a), Some(b)) = (cl, cr) {
                    let cond = match x {
                        o if o == MirOp::CmpEq as u16 => a == b,
                        o if o == MirOp::CmpNe as u16 => a != b,
                        o if o == MirOp::CmpLt as u16 => a < b,
                        o if o == MirOp::CmpLe as u16 => a <= b,
                        o if o == MirOp::CmpGt as u16 => a > b,
                        _ => a >= b,
                    };
                    folded_const = Some(cond as i64);
                }
            }
            x if x >= MirOp::CmpLtU as u16 && x <= MirOp::CmpGeU as u16 => {
                result_non_neg = true;
                if let (Some(a), Some(b)) = (cl, cr) {
                    let (ua, ub) = (a as u64, b as u64);
                    let cond = match x {
                        o if o == MirOp::CmpLtU as u16 => ua < ub,
                        o if o == MirOp::CmpLeU as u16 => ua <= ub,
                        o if o == MirOp::CmpGtU as u16 => ua > ub,
                        _ => ua >= ub,
                    };
                    folded_const = Some(cond as i64);
                }
            }
            _ => {}
        }

        if let Some(val) = folded_const {
            let dst = inst.dst;
            invalidate_reg(dst, &mut const_val, &mut copy_of, &mut non_neg, &mut cse);
            if (dst as usize) < const_val.len() {
                const_val[dst as usize] = Some(val);
                non_neg[dst as usize] = val >= 0;
            }
            func_insts.push(MirInst::new(MirOp::ConstI64, dst, 0, 0, val));
        } else if let Some(src_reg) = simplified_copy {
            let dst = inst.dst;
            if dst == src_reg {
                continue;
            }
            invalidate_reg(dst, &mut const_val, &mut copy_of, &mut non_neg, &mut cse);
            if (dst as usize) < copy_of.len() {
                copy_of[dst as usize] = Some(src_reg);
                non_neg[dst as usize] = result_non_neg;
            }
            func_insts.push(MirInst::new(MirOp::Copy, dst, src_reg, 0, 0));
        } else if let Some((shift_op, var_reg, shift_amt)) = emit_shift_pair {
            let dst = inst.dst;
            let shift_reg = max_reg as u16;
            max_reg += 1;
            const_val.push(Some(shift_amt));
            copy_of.push(None);
            non_neg.push(true);
            invalidate_reg(dst, &mut const_val, &mut copy_of, &mut non_neg, &mut cse);
            if (dst as usize) < non_neg.len() {
                non_neg[dst as usize] = result_non_neg;
            }
            func_insts.push(MirInst::new(MirOp::ConstI64, shift_reg, 0, 0, shift_amt));
            func_insts.push(MirInst::new(shift_op, dst, var_reg, shift_reg, 0));
        } else if let Some((var_reg, mask_val)) = emit_and_imm {
            let dst = inst.dst;
            let mask_reg = max_reg as u16;
            max_reg += 1;
            const_val.push(Some(mask_val));
            copy_of.push(None);
            non_neg.push(mask_val >= 0);
            invalidate_reg(dst, &mut const_val, &mut copy_of, &mut non_neg, &mut cse);
            if (dst as usize) < non_neg.len() {
                non_neg[dst as usize] = result_non_neg;
            }
            func_insts.push(MirInst::new(MirOp::ConstI64, mask_reg, 0, 0, mask_val));
            func_insts.push(MirInst::new(MirOp::BitAnd, dst, var_reg, mask_reg, 0));
        } else {
            // Check intra-block CSE for pure expressions when -O2 is enabled.
            if enable_o2 && is_cse_eligible(inst.op) {
                let (mut l, mut r) = (inst.lhs, inst.rhs);
                if is_commutative(inst.op) && l > r {
                    core::mem::swap(&mut l, &mut r);
                }
                let key = CseKey {
                    op: inst.op,
                    lhs: l,
                    rhs: r,
                    imm: inst.imm,
                };
                if let Some(hit) = cse.iter().find(|e| e.key == key).map(|e| e.dst) {
                    let dst = inst.dst;
                    invalidate_reg(dst, &mut const_val, &mut copy_of, &mut non_neg, &mut cse);
                    if dst != hit {
                        if (dst as usize) < copy_of.len() {
                            copy_of[dst as usize] = Some(hit);
                            non_neg[dst as usize] = result_non_neg;
                        }
                        func_insts.push(MirInst::new(MirOp::Copy, dst, hit, 0, 0));
                    }
                    continue;
                }
                invalidate_reg(inst.dst, &mut const_val, &mut copy_of, &mut non_neg, &mut cse);
                if (inst.dst as usize) < non_neg.len() {
                    non_neg[inst.dst as usize] = result_non_neg;
                }
                if inst.dst != key.lhs && inst.dst != key.rhs {
                    if cse.len() >= CSE_TABLE_CAP {
                        cse.remove(0);
                    }
                    cse.push(CseEntry { key, dst: inst.dst });
                }
                func_insts.push(inst);
            } else {
                invalidate_reg(inst.dst, &mut const_val, &mut copy_of, &mut non_neg, &mut cse);
                if (inst.dst as usize) < non_neg.len() {
                    non_neg[inst.dst as usize] = result_non_neg;
                }
                func_insts.push(inst);
            }
        }
    }

    *next_reg = max_reg;
    func_insts
}

/// Remove unreachable code after `Jmp`/`Ret`, thread `Label L1: Jmp L2` jumps,
/// and erase unreferenced labels so adjacent basic blocks merge.
fn simplify_cfg(insts: &mut Vec<MirInst>) {
    // 1. Thread trivial forwarding labels (`L1: Jmp L2`)
    let mut forward = [i64::MIN; MAX_LABELS];
    for i in 0..insts.len() {
        if insts[i].op != MirOp::Label as u16 {
            continue;
        }
        let l1 = insts[i].imm;
        if !(0..MAX_LABELS as i64).contains(&l1) {
            continue;
        }
        let mut j = i + 1;
        while j < insts.len() && insts[j].op == MirOp::Nop as u16 {
            j += 1;
        }
        if j < insts.len() && insts[j].op == MirOp::Jmp as u16 && insts[j].imm != l1 {
            forward[l1 as usize] = insts[j].imm;
        }
    }
    let resolve_lbl = |mut l: i64| -> i64 {
        for _ in 0..8 {
            if (0..MAX_LABELS as i64).contains(&l) && forward[l as usize] != i64::MIN {
                l = forward[l as usize];
            } else {
                break;
            }
        }
        l
    };
    for inst in insts.iter_mut() {
        if inst.op == MirOp::Jmp as u16 || inst.op == MirOp::BrIfZero as u16 {
            inst.imm = resolve_lbl(inst.imm);
        }
    }

    // 2. Drop unreachable instructions after Jmp/Ret until next Label
    let mut reachable = true;
    for inst in insts.iter_mut() {
        if inst.op == MirOp::Nop as u16 {
            continue;
        }
        if inst.op == MirOp::Label as u16 {
            reachable = true;
            continue;
        }
        if !reachable {
            *inst = MirInst::new(MirOp::Nop, 0, 0, 0, 0);
            continue;
        }
        if inst.op == MirOp::Jmp as u16 || is_ret_op(inst.op) {
            reachable = false;
        }
    }

    // 3. Remove unreferenced labels
    let mut used = [false; MAX_LABELS];
    for inst in insts.iter() {
        if inst.op == MirOp::Jmp as u16 || inst.op == MirOp::BrIfZero as u16 {
            if (0..MAX_LABELS as i64).contains(&inst.imm) {
                used[inst.imm as usize] = true;
            }
        }
    }
    for inst in insts.iter_mut() {
        if inst.op == MirOp::Label as u16
            && (0..MAX_LABELS as i64).contains(&inst.imm)
            && !used[inst.imm as usize]
        {
            *inst = MirInst::new(MirOp::Nop, 0, 0, 0, 0);
        }
    }

    // 4. Remove redundant Jmp directly to the following Label
    let n = insts.len();
    for i in 0..n {
        if insts[i].op != MirOp::Jmp as u16 {
            continue;
        }
        let target = insts[i].imm;
        let mut j = i + 1;
        while j < n && insts[j].op == MirOp::Nop as u16 {
            j += 1;
        }
        if j < n && insts[j].op == MirOp::Label as u16 && insts[j].imm == target {
            insts[i] = MirInst::new(MirOp::Nop, 0, 0, 0, 0);
        }
    }

    insts.retain(|i| i.op != MirOp::Nop as u16);
}

/// Compute registers whose EVERY definition in `insts` is provably in `0..=0xFFFF_FFFF`.
fn compute_u32_clean_regs(insts: &[MirInst]) -> Vec<bool> {
    let nregs = max_reg_in(insts, 0);
    // Track global constant registers that are written exactly once with a value in 0..=0xFFFF_FFFF
    let mut def_count = vec![0u32; nregs];
    let mut sole_const = vec![None::<i64>; nregs];
    for inst in insts {
        if inst.op == MirOp::Nop as u16 || !writes_dst(inst.op) {
            continue;
        }
        let d = inst.dst as usize;
        def_count[d] += 1;
        if def_count[d] == 1 && inst.op == MirOp::ConstI64 as u16 {
            sole_const[d] = Some(inst.imm);
        } else {
            sole_const[d] = None;
        }
    }
    let is_const_u32 = |r: u16| -> bool {
        let idx = r as usize;
        idx < sole_const.len()
            && matches!(sole_const[idx], Some(v) if (0..=0xFFFF_FFFF).contains(&v))
    };

    // Optimistic fixed-point: start every written register as true, then refute invalid defs.
    let mut clean = vec![true; nregs];
    for (r, &cnt) in def_count.iter().enumerate() {
        if cnt == 0 {
            clean[r] = false;
        }
    }
    let mut converged = false;
    for _ in 0..32 {
        let mut changed = false;
        for inst in insts {
            if inst.op == MirOp::Nop as u16 || !writes_dst(inst.op) {
                continue;
            }
            let d = inst.dst as usize;
            if !clean[d] {
                continue;
            }
            let ok = match inst.op {
                x if x == MirOp::ConstI64 as u16 => (0..=0xFFFF_FFFF).contains(&inst.imm),
                x if x == MirOp::Load8 as u16
                    || x == MirOp::Load16 as u16
                    || x == MirOp::Load32 as u16
                    || x == MirOp::Rotr32 as u16
                    || (x >= MirOp::CmpEq as u16 && x <= MirOp::CmpGe as u16)
                    || (x >= MirOp::CmpLtU as u16 && x <= MirOp::CmpGeU as u16)
                    || x == MirOp::FCmpLt64 as u16 => true,
                x if x == MirOp::DivU as u16 => {
                    (inst.lhs as usize) < clean.len() && clean[inst.lhs as usize]
                }
                x if x == MirOp::RemU as u16 => {
                    is_const_u32(inst.rhs)
                        || ((inst.lhs as usize) < clean.len() && clean[inst.lhs as usize])
                        || ((inst.rhs as usize) < clean.len() && clean[inst.rhs as usize])
                }
                x if x == MirOp::BitAnd as u16 => {
                    is_const_u32(inst.lhs)
                        || is_const_u32(inst.rhs)
                        || ((inst.lhs as usize) < clean.len() && clean[inst.lhs as usize])
                        || ((inst.rhs as usize) < clean.len() && clean[inst.rhs as usize])
                }
                x if x == MirOp::Copy as u16
                    || x == MirOp::Shr as u16
                    || x == MirOp::ShrU as u16 =>
                {
                    (inst.lhs as usize) < clean.len() && clean[inst.lhs as usize]
                }
                x if x == MirOp::BitOr as u16 || x == MirOp::BitXor as u16 => {
                    (inst.lhs as usize) < clean.len()
                        && (inst.rhs as usize) < clean.len()
                        && clean[inst.lhs as usize]
                        && clean[inst.rhs as usize]
                }
                _ => false,
            };
            if !ok {
                clean[d] = false;
                changed = true;
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if !converged {
        clean.fill(false);
    }
    clean
}

/// Recognize `((x >> k) | ((x << (32 - k)) & 0xFFFFFFFF))` (for provably 32-bit
/// clean `x`) inside basic blocks and fuse into `MirOp::Rotr32(dst, x, 0, k)`.
/// Also recognizes loop-invariant single-definition `ConstI64` masks/shift counts
/// defined in an enclosing block (e.g. `let m32 = 0xFFFFFFFF;` before a loop).
fn recognize_rotr32(insts: &mut [MirInst]) {
    let clean = compute_u32_clean_regs(insts);
    let nregs = clean.len();
    let mut def_count = vec![0u32; nregs];
    let mut sole_const = vec![None::<i64>; nregs];
    for inst in insts.iter() {
        if inst.op == MirOp::Nop as u16 || !writes_dst(inst.op) {
            continue;
        }
        let d = inst.dst as usize;
        if d < nregs {
            def_count[d] += 1;
            if def_count[d] == 1 && inst.op == MirOp::ConstI64 as u16 {
                sole_const[d] = Some(inst.imm);
            } else {
                sole_const[d] = None;
            }
        }
    }
    #[derive(Clone, Copy)]
    enum Track {
        None,
        Const(i64),
        Shr { x: u16, k: u8 },
        Shl { x: u16, k: u8 },
        ShlMask32 { x: u16, k: u8 },
    }
    let mut track = vec![Track::None; nregs];
    let resolve = |track: &[Track], r: u16| -> Track {
        let idx = r as usize;
        if idx >= nregs {
            return Track::None;
        }
        match track[idx] {
            Track::None => match sole_const[idx] {
                Some(v) => Track::Const(v),
                None => Track::None,
            },
            other => other,
        }
    };

    for inst in insts.iter_mut() {
        let op = inst.op;
        if op == MirOp::Nop as u16 {
            continue;
        }
        if op == MirOp::Label as u16
            || op == MirOp::Jmp as u16
            || op == MirOp::BrIfZero as u16
            || is_ret_op(op)
            || op == MirOp::Call as u16
            || op == MirOp::Store64 as u16
            || op == MirOp::Store8 as u16
            || op == MirOp::Store16 as u16
            || op == MirOp::Store32 as u16
            || op == MirOp::Fence as u16
        {
            track.fill(Track::None);
            continue;
        }

        let dst = inst.dst as usize;
        if !writes_dst(op) || dst >= nregs {
            continue;
        }

        let new_t = match op {
            x if x == MirOp::ConstI64 as u16 => Track::Const(inst.imm),
            x if x == MirOp::Shr as u16 || x == MirOp::ShrU as u16 => {
                if let Track::Const(k) = resolve(&track, inst.rhs) {
                    if (1..32).contains(&k) {
                        Track::Shr { x: inst.lhs, k: k as u8 }
                    } else {
                        Track::None
                    }
                } else {
                    Track::None
                }
            }
            x if x == MirOp::Shl as u16 => {
                if let Track::Const(k) = resolve(&track, inst.rhs) {
                    if (1..32).contains(&k) {
                        Track::Shl { x: inst.lhs, k: k as u8 }
                    } else {
                        Track::None
                    }
                } else {
                    Track::None
                }
            }
            x if x == MirOp::BitAnd as u16 => {
                let l = resolve(&track, inst.lhs);
                let r = resolve(&track, inst.rhs);
                match (l, r) {
                    (Track::Shl { x, k }, Track::Const(0xFFFF_FFFF))
                    | (Track::Const(0xFFFF_FFFF), Track::Shl { x, k }) => Track::ShlMask32 { x, k },
                    _ => Track::None,
                }
            }
            x if x == MirOp::BitOr as u16 => {
                let l = resolve(&track, inst.lhs);
                let r = resolve(&track, inst.rhs);
                let matched = match (l, r) {
                    (Track::Shr { x: x1, k: k1 }, Track::ShlMask32 { x: x2, k: k2 })
                    | (Track::ShlMask32 { x: x2, k: k2 }, Track::Shr { x: x1, k: k1 })
                        if x1 == x2 && k1 + k2 == 32 && (x1 as usize) < clean.len() && clean[x1 as usize] =>
                    {
                        Some((x1, k1))
                    }
                    _ => None,
                };
                if let Some((x, k)) = matched {
                    *inst = MirInst::new(MirOp::Rotr32, inst.dst, x, 0, k as i64);
                }
                Track::None
            }
            _ => Track::None,
        };

        // Invalidate any tracked entry referencing `dst`
        for slot in track.iter_mut() {
            match *slot {
                Track::Shr { x, .. } | Track::Shl { x, .. } | Track::ShlMask32 { x, .. }
                    if x == inst.dst =>
                {
                    *slot = Track::None;
                }
                _ => {}
            }
        }
        track[dst] = new_t;
    }
}

/// Elide redundant `x & 0xFFFF_FFFF` masks when `x` is already provably 32-bit
/// clean (`0..=0xFFFF_FFFF`, e.g. from `Rotr32`, `Load8/16/32`, or bitwise ops
/// over 32-bit clean operands). Also rewrites `((x ^ 0xFFFF_FFFF) & g)` to
/// `((x ^ -1) & g)` when `g` is 32-bit clean so `0xFFFF_FFFF` folds away cleanly.
fn elide_redundant_u32_masks(insts: &mut Vec<MirInst>, next_reg: &mut usize) {
    let clean = compute_u32_clean_regs(insts);
    let nregs = clean.len();
    let mut def_count = vec![0u32; nregs];
    let mut read_count = vec![0u32; nregs];
    let mut sole_const = vec![None::<i64>; nregs];
    let mut def_idx = vec![usize::MAX; nregs];
    for (k, inst) in insts.iter().enumerate() {
        if inst.op == MirOp::Nop as u16 {
            continue;
        }
        for_each_read_reg(inst, |r| {
            let ri = r as usize;
            if ri < nregs {
                read_count[ri] = read_count[ri].saturating_add(1);
            }
        });
        if writes_dst(inst.op) {
            let d = inst.dst as usize;
            if d < nregs {
                def_count[d] += 1;
                def_idx[d] = k;
                if def_count[d] == 1 && inst.op == MirOp::ConstI64 as u16 {
                    sole_const[d] = Some(inst.imm);
                } else {
                    sole_const[d] = None;
                }
            }
        }
    }
    let mut xor_to_neg1: Vec<(usize, u16)> = Vec::new();
    let mut u32_const_narrow: Vec<usize> = Vec::new();
    for inst in insts.iter_mut() {
        if inst.op != MirOp::BitAnd as u16 {
            continue;
        }
        let l = inst.lhs as usize;
        let r = inst.rhs as usize;
        if r < nregs && sole_const[r] == Some(0xFFFF_FFFF) && l < nregs && clean[l] {
            *inst = MirInst::new(MirOp::Copy, inst.dst, inst.lhs, 0, 0);
        } else if l < nregs && sole_const[l] == Some(0xFFFF_FFFF) && r < nregs && clean[r] {
            *inst = MirInst::new(MirOp::Copy, inst.dst, inst.rhs, 0, 0);
        } else {
            // Check `(x & 0xFFFF_FFFF)` where `x = a {+|-|^} C` (single-use) with `C` in `0x8000_0000..=0xFFFF_FFFF`:
            // replacing `C` by `(C as i32) as i64` preserves low 32 bits and folds directly into x86-64 imm32!
            let masked_src = if r < nregs && sole_const[r] == Some(0xFFFF_FFFF) {
                Some(l)
            } else if l < nregs && sole_const[l] == Some(0xFFFF_FFFF) {
                Some(r)
            } else {
                None
            };
            if let Some(ms) = masked_src {
                if ms < nregs && def_count[ms] == 1 && read_count[ms] == 1 && def_idx[ms] != usize::MAX {
                    u32_const_narrow.push(def_idx[ms]);
                }
            }
            // Check `(xor_tmp & g)` where `g` is u32-clean and `xor_tmp = x ^ 0xFFFF_FFFF` (single-use).
            for (cand, other) in [(l, r), (r, l)] {
                if other < nregs
                    && clean[other]
                    && cand < nregs
                    && def_count[cand] == 1
                    && read_count[cand] == 1
                {
                    let di = def_idx[cand];
                    if di != usize::MAX {
                        xor_to_neg1.push((di, cand as u16));
                    }
                }
            }
        }
    }
    let mut insert_before: Vec<(usize, MirInst)> = Vec::new();
    for di in u32_const_narrow {
        let ai = insts[di];
        if !matches!(
            ai.op,
            x if x == MirOp::Add as u16 || x == MirOp::Sub as u16 || x == MirOp::BitXor as u16
        ) || *next_reg >= u16::MAX as usize
        {
            continue;
        }
        let al = ai.lhs as usize;
        let ar = ai.rhs as usize;
        let is_hi_u32 = |v: i64| (0x8000_0000i64..=0xFFFF_FFFFi64).contains(&v);
        if ar < nregs && matches!(sole_const[ar], Some(v) if is_hi_u32(v)) {
            let v = sole_const[ar].unwrap();
            let fresh = *next_reg as u16;
            *next_reg += 1;
            insts[di].rhs = fresh;
            insert_before.push((di, MirInst::new(MirOp::ConstI64, fresh, 0, 0, (v as i32) as i64)));
        } else if ai.op != MirOp::Sub as u16
            && al < nregs
            && matches!(sole_const[al], Some(v) if is_hi_u32(v))
        {
            let v = sole_const[al].unwrap();
            let fresh = *next_reg as u16;
            *next_reg += 1;
            insts[di].lhs = ai.rhs;
            insts[di].rhs = fresh;
            insert_before.push((di, MirInst::new(MirOp::ConstI64, fresh, 0, 0, (v as i32) as i64)));
        }
    }
    for (di, _) in xor_to_neg1 {
        let xi = insts[di];
        if xi.op != MirOp::BitXor as u16 || *next_reg >= u16::MAX as usize {
            continue;
        }
        let xl = xi.lhs as usize;
        let xr = xi.rhs as usize;
        let other_op = if xr < nregs && sole_const[xr] == Some(0xFFFF_FFFF) {
            Some(xi.lhs)
        } else if xl < nregs && sole_const[xl] == Some(0xFFFF_FFFF) {
            Some(xi.rhs)
        } else {
            None
        };
        if let Some(x) = other_op {
            let neg1 = *next_reg as u16;
            *next_reg += 1;
            insts[di] = MirInst::new(MirOp::BitXor, xi.dst, x, neg1, 0);
            insert_before.push((di, MirInst::new(MirOp::ConstI64, neg1, 0, 0, -1)));
        }
    }
    if !insert_before.is_empty() {
        insert_before.sort_by_key(|&(pos, _)| pos);
        let mut rebuilt = Vec::with_capacity(insts.len() + insert_before.len());
        let mut bi = 0usize;
        for (k, &inst) in insts.iter().enumerate() {
            while bi < insert_before.len() && insert_before[bi].0 == k {
                rebuilt.push(insert_before[bi].1);
                bi += 1;
            }
            rebuilt.push(inst);
        }
        *insts = rebuilt;
    }
}

/// Safe Loop-Invariant Code Motion (LICM): hoists pure, unconditionally
/// executed loop-invariant instructions out of single-entry natural loops.
/// NEVER hoists `Load*`, `Store*`, `Call`, `Div`, or `Rem`.
fn hoist_loop_invariants(insts: &mut Vec<MirInst>, next_reg: usize) {
    if insts.len() < 3 {
        return;
    }
    let mut label_idx = [usize::MAX; MAX_LABELS];
    let mut loops: Vec<(usize, usize)> = Vec::new();
    for (k, inst) in insts.iter().enumerate() {
        if inst.op == MirOp::Label as u16 && (0..MAX_LABELS as i64).contains(&inst.imm) {
            label_idx[inst.imm as usize] = k;
        } else if inst.op == MirOp::Jmp as u16 && (0..MAX_LABELS as i64).contains(&inst.imm) {
            let start = label_idx[inst.imm as usize];
            if start != usize::MAX && start < k {
                loops.push((start, k));
            }
        }
    }
    if loops.is_empty() {
        return;
    }

    // Work from innermost loops (shortest span) outward and keep non-overlapping simple loops.
    loops.sort_by_key(|&(s, e)| e - s);
    let mut chosen: Vec<(usize, usize)> = Vec::new();
    for (s, e) in loops {
        if chosen.iter().any(|&(cs, ce)| !(e < cs || s > ce)) {
            continue;
        }
        // Single-entry check: no jump outside [s..=e] may target any label in (s..=e].
        let mut inside_labels = [false; MAX_LABELS];
        for inst in &insts[(s + 1)..=e] {
            if inst.op == MirOp::Label as u16 && (0..MAX_LABELS as i64).contains(&inst.imm) {
                inside_labels[inst.imm as usize] = true;
            }
        }
        let mut single_entry = true;
        for (k, inst) in insts.iter().enumerate() {
            if k >= s && k <= e {
                continue;
            }
            if (inst.op == MirOp::Jmp as u16 || inst.op == MirOp::BrIfZero as u16)
                && (0..MAX_LABELS as i64).contains(&inst.imm)
                && inside_labels[inst.imm as usize]
            {
                single_entry = false;
                break;
            }
        }
        if single_entry {
            chosen.push((s, e));
        }
    }
    if chosen.is_empty() {
        return;
    }

    let mut hoist_before: Vec<Vec<MirInst>> = vec![Vec::new(); insts.len()];
    let mut hoisted_mask = vec![false; insts.len()];
    let mut def_count = vec![0u32; next_reg];
    let mut read_before_def = vec![false; next_reg];
    let mut used_outside = vec![false; next_reg];

    for (s, e) in chosen {
        def_count.fill(0);
        read_before_def.fill(false);
        used_outside.fill(false);
        for (k, inst) in insts.iter().enumerate() {
            if inst.op == MirOp::Nop as u16 || (k >= s && k <= e) {
                continue;
            }
            for_each_read_reg(inst, |r| {
                let idx = r as usize;
                if idx < used_outside.len() {
                    used_outside[idx] = true;
                }
            });
        }
        for k in (s + 1)..=e {
            let inst = insts[k];
            if inst.op == MirOp::Nop as u16 {
                continue;
            }
            for_each_read_reg(&inst, |r| {
                let idx = r as usize;
                if idx < def_count.len() && def_count[idx] == 0 {
                    read_before_def[idx] = true;
                }
            });
            if writes_dst(inst.op) && (inst.dst as usize) < def_count.len() {
                def_count[inst.dst as usize] = def_count[inst.dst as usize].saturating_add(1);
            }
        }

        let mut invariant = vec![true; next_reg];
        for (r, &cnt) in def_count.iter().enumerate() {
            if cnt > 0 {
                invariant[r] = false;
            }
        }

        // Track loop entry header end (before first branch/label/ret) so we only
        // hoist across conditional branches when `dst` is strictly loop-local.
        let mut loop_header_end = e;
        for k in (s + 1)..=e {
            let op = insts[k].op;
            if op == MirOp::Label as u16
                || op == MirOp::BrIfZero as u16
                || op == MirOp::Jmp as u16
                || is_ret_op(op)
            {
                loop_header_end = k;
                break;
            }
        }

        let mut loop_hoisted: Vec<MirInst> = Vec::new();
        loop {
            let mut moved = false;
            for k in (s + 1)..e {
                if hoisted_mask[k] {
                    continue;
                }
                let inst = insts[k];
                if !is_pure_op(inst.op) {
                    continue;
                }
                // Never hoist small/foldable ConstI64 immediates out of loops:
                // doing so breaks immediate folding (`add/cmp/imul/shl/mov r32`)
                // and causes unnecessary live-register pressure / stack spills.
                if inst.op == MirOp::ConstI64 as u16
                    && ((-0x8000_0000..=0x7FFF_FFFF).contains(&inst.imm)
                        || inst.imm == 0xFFFF_FFFF)
                {
                    continue;
                }
                let d = inst.dst as usize;
                if d >= next_reg || def_count[d] != 1 || read_before_def[d] {
                    continue;
                }
                if k >= loop_header_end && used_outside[d] {
                    continue;
                }
                let mut operands_inv = true;
                for_each_read_reg(&inst, |r| {
                    let ri = r as usize;
                    if ri >= invariant.len() || !invariant[ri] {
                        operands_inv = false;
                    }
                });
                if operands_inv {
                    hoisted_mask[k] = true;
                    invariant[d] = true;
                    loop_hoisted.push(inst);
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }
        if !loop_hoisted.is_empty() {
            hoist_before[s].extend(loop_hoisted);
        }
    }

    let mut rebuilt = Vec::with_capacity(insts.len());
    for (k, &inst) in insts.iter().enumerate() {
        if !hoist_before[k].is_empty() {
            rebuilt.extend_from_slice(&hoist_before[k]);
        }
        if !hoisted_mask[k] {
            rebuilt.push(inst);
        }
    }
    *insts = rebuilt;
}

/// Fixed-point dead-instruction elimination (DCE).
fn eliminate_dead_code(func_insts: &mut [MirInst], next_reg: usize) {
    let mut use_count = vec![0u32; next_reg];
    loop {
        use_count.fill(0);
        for inst in func_insts.iter() {
            if inst.op == MirOp::Nop as u16 {
                continue;
            }
            for_each_read_reg(inst, |r| {
                let idx = r as usize;
                if idx < use_count.len() {
                    use_count[idx] = use_count[idx].saturating_add(1);
                }
            });
        }
        let mut changed = false;
        for inst in func_insts.iter_mut() {
            if is_pure_op(inst.op)
                && (inst.dst as usize) < use_count.len()
                && use_count[inst.dst as usize] == 0
            {
                *inst = MirInst::new(MirOp::Nop, 0, 0, 0, 0);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

/// Fold adjacent `op t, ...; copy x, t` into `op x, ...`, eliminating redundant
/// temp moves (unlocks 2-byte RVC / Thumb-1 2-address ops like `c.addi a3, 1`).
/// Supports both single-read `t` and same-block multi-read `t` when `x` is not
/// overwritten before the last read of `t`.
fn coalesce_dead_copies(func_insts: &mut Vec<MirInst>, next_reg: usize) {
    func_insts.retain(|i| i.op != MirOp::Nop as u16);
    if func_insts.len() < 2 {
        return;
    }
    let max_r = max_reg_in(func_insts, 0).max(next_reg);
    if max_r == 0 || max_r >= u16::MAX as usize {
        return;
    }
    let mut def_count = vec![0u32; max_r];
    let mut read_count = vec![0u32; max_r];
    for inst in func_insts.iter() {
        for_each_read_reg(inst, |r| {
            let idx = r as usize;
            if idx < max_r {
                read_count[idx] = read_count[idx].saturating_add(1);
            }
        });
        if writes_dst(inst.op) && (inst.dst as usize) < max_r {
            def_count[inst.dst as usize] = def_count[inst.dst as usize].saturating_add(1);
        }
    }

    let mut k = 0usize;
    while k + 1 < func_insts.len() {
        let cur = func_insts[k];
        let nxt = func_insts[k + 1];
        if writes_dst(cur.op)
            && !is_param_op(cur.op)
            && cur.op != MirOp::ConstI64 as u16
            && nxt.op == MirOp::Copy as u16
        {
            let t = cur.dst as usize;
            let x = nxt.dst;
            if t < max_r && def_count[t] == 1 && nxt.lhs == cur.dst && x != cur.dst {
                if read_count[t] == 1 {
                    func_insts[k].dst = x;
                    func_insts[k + 1] = MirInst::new(MirOp::Nop, 0, 0, 0, 0);
                    k += 2;
                    continue;
                }
                // Same-block multi-read fold: verify all remaining reads of `t`
                // lie in this basic block after `k+1` with no clobber of `x`.
                let mut seen_reads = 1u32;
                let mut last_read_idx = k + 1;
                let mut safe = true;
                let mut x_written_before = false;
                for m in (k + 2)..func_insts.len() {
                    let mi = &func_insts[m];
                    if mi.op == MirOp::Nop as u16 {
                        continue;
                    }
                    if mi.op == MirOp::Label as u16
                        || mi.op == MirOp::Jmp as u16
                        || mi.op == MirOp::BrIfZero as u16
                        || mi.op == MirOp::Call as u16
                        || is_ret_op(mi.op)
                    {
                        break;
                    }
                    let mut reads_t = false;
                    for_each_read_reg(mi, |r| {
                        if r as usize == t {
                            reads_t = true;
                            seen_reads = seen_reads.saturating_add(1);
                        }
                    });
                    if reads_t {
                        if x_written_before {
                            safe = false;
                            break;
                        }
                        last_read_idx = m;
                    }
                    if writes_dst(mi.op) && mi.dst == x {
                        x_written_before = true;
                    }
                    if seen_reads == read_count[t] {
                        break;
                    }
                }
                if safe && seen_reads == read_count[t] {
                    func_insts[k].dst = x;
                    func_insts[k + 1] = MirInst::new(MirOp::Nop, 0, 0, 0, 0);
                    for m in (k + 2)..=last_read_idx {
                        remap_read_regs(&mut func_insts[m], |r| if r as usize == t { x } else { r });
                    }
                    k += 2;
                    continue;
                }
            }
        }
        k += 1;
    }
    func_insts.retain(|i| i.op != MirOp::Nop as u16);
}

#[inline]
fn is_cmp_op(op: u16) -> bool {
    (op >= MirOp::CmpEq as u16 && op <= MirOp::CmpGe as u16)
        || (op >= MirOp::CmpLtU as u16 && op <= MirOp::CmpGeU as u16)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FoldTarget {
    X86_64,
    Mcu { is_thumb: bool, is_v6m: bool },
    Xtensa,
}

#[inline]
fn is_foldable_const_for_target(next_op: u16, imm: i64, target: FoldTarget) -> bool {
    match target {
        FoldTarget::X86_64 => match next_op {
            3 | 4 | 5 | 9 | 10 | 14..=19 | 46..=49 => (-0x8000_0000..=0x7FFF_FFFF).contains(&imm),
            8 => (-0x8000_0000..=0x7FFF_FFFF).contains(&imm) || imm == 0xFFFF_FFFF,
            11 | 12 | 40 => (0..=63).contains(&imm),
            _ => false,
        },
        FoldTarget::Mcu { is_thumb, is_v6m } => {
            is_mcu_foldable_const_for_op(next_op, imm, is_thumb, is_v6m)
        }
        FoldTarget::Xtensa => match next_op {
            x if x == MirOp::Add as u16 => (-128..=127).contains(&imm),
            x if x == MirOp::Sub as u16 => (-127..=128).contains(&imm),
            x if x == MirOp::BitAnd as u16 => {
                (1..=0xFFFF).contains(&imm) && ((imm + 1) & imm) == 0
            }
            x if x == MirOp::Shl as u16
                || x == MirOp::Shr as u16
                || x == MirOp::ShrU as u16 =>
            {
                (0..=31).contains(&imm)
            }
            x if x == MirOp::CmpEq as u16 || x == MirOp::CmpNe as u16 => {
                imm == 0
                    || matches!(
                        imm,
                        -1 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 | 12 | 16 | 32 | 64 | 128 | 256
                    )
            }
            x if x == MirOp::CmpLt as u16 || x == MirOp::CmpGe as u16 => matches!(
                imm,
                -1 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 | 12 | 16 | 32 | 64 | 128 | 256
            ),
            x if x == MirOp::CmpGt as u16 || x == MirOp::CmpLe as u16 => matches!(
                imm,
                -2 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 9 | 11 | 15 | 31 | 63 | 127 | 255
            ),
            x if x == MirOp::CmpLtU as u16 || x == MirOp::CmpGeU as u16 => matches!(
                imm,
                2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 | 12 | 16 | 32 | 64 | 128 | 256 | 32768 | 65536
            ),
            x if x == MirOp::CmpGtU as u16 || x == MirOp::CmpLeU as u16 => matches!(
                imm,
                1 | 2 | 3 | 4 | 5 | 6 | 7 | 9 | 11 | 15 | 31 | 63 | 127 | 255 | 32767 | 65535
            ),
            _ => false,
        },
    }
}

#[inline]
fn is_mcu_foldable_const_for_op(next_op: u16, imm: i64, is_thumb: bool, is_v6m: bool) -> bool {
    if is_thumb {
        match next_op {
            x if x == MirOp::Add as u16 || x == MirOp::Sub as u16 => (-255..=255).contains(&imm),
            x if x == MirOp::BitAnd as u16 => {
                if is_v6m {
                    imm == 0xFF || imm == 0xFFFF
                } else {
                    (0..=255).contains(&imm) || imm == 0xFFFF
                }
            }
            x if x == MirOp::BitOr as u16 || x == MirOp::BitXor as u16 => {
                !is_v6m && (0..=255).contains(&imm)
            }
            x if x == MirOp::Shl as u16
                || x == MirOp::Shr as u16
                || x == MirOp::ShrU as u16 =>
            {
                (0..=31).contains(&imm)
            }
            x if is_cmp_op(x) => (0..=255).contains(&imm),
            _ => false,
        }
    } else {
        match next_op {
            x if x == MirOp::Add as u16
                || x == MirOp::BitOr as u16
                || x == MirOp::BitXor as u16 =>
            {
                (-2048..=2047).contains(&imm)
            }
            x if x == MirOp::BitAnd as u16 => {
                (-2048..=2047).contains(&imm) || imm == 0xFFFF
            }
            x if x == MirOp::Sub as u16 => (-2047..=2048).contains(&imm),
            x if x == MirOp::Shl as u16
                || x == MirOp::Shr as u16
                || x == MirOp::ShrU as u16 =>
            {
                (0..=31).contains(&imm)
            }
            x if is_cmp_op(x) => imm == 0,
            _ => false,
        }
    }
}

/// Rewrite ascending `0..N` counted loops whose trip counter is dead outside the
/// header compare and latch increment into compact `N..0` countdown loops
/// (`c.addi i, -1; c.bnez i, L_head` on RV32 / `subs i, #1; bne.n L_head` on Thumb-2).
///
/// Always emits `Jmp(l_exit)` after the latch backedge so non-fallthrough exits
/// (e.g. `if { while ... } else { while ... }`) never fall through into `else`.
/// Also supports shared pre-branch counters (`let mut i = 0; if c { while i < N } else { while i < M }`).
fn normalize_counted_loops(insts: &mut Vec<MirInst>, next_reg: &mut usize) {
    insts.retain(|i| i.op != MirOp::Nop as u16);
    if insts.len() < 6 || *next_reg + 4 >= u16::MAX as usize {
        return;
    }
    let max_r = max_reg_in(insts, 0).max(*next_reg);
    let mut def_count = vec![0u32; max_r];
    let mut read_count = vec![0u32; max_r];
    let mut sole_const_def = vec![None::<(usize, i64)>; max_r];
    for (k, inst) in insts.iter().enumerate() {
        for_each_read_reg(inst, |r| {
            let idx = r as usize;
            if idx < max_r {
                read_count[idx] = read_count[idx].saturating_add(1);
            }
        });
        if writes_dst(inst.op) && (inst.dst as usize) < max_r {
            let d = inst.dst as usize;
            def_count[d] = def_count[d].saturating_add(1);
            if def_count[d] == 1 && inst.op == MirOp::ConstI64 as u16 {
                sole_const_def[d] = Some((k, inst.imm));
            } else {
                sole_const_def[d] = None;
            }
        }
    }

    let mut label_targets = [0u32; MAX_LABELS];
    let mut label_idx = [usize::MAX; MAX_LABELS];
    for (k, inst) in insts.iter().enumerate() {
        if inst.op == MirOp::Label as u16 && (0..MAX_LABELS as i64).contains(&inst.imm) {
            label_idx[inst.imm as usize] = k;
        } else if (inst.op == MirOp::Jmp as u16 || inst.op == MirOp::BrIfZero as u16)
            && (0..MAX_LABELS as i64).contains(&inst.imm)
        {
            label_targets[inst.imm as usize] = label_targets[inst.imm as usize].saturating_add(1);
        }
    }

    let mut next_label = max_label_in(insts)
        .map(|m| m + 1)
        .unwrap_or(0)
        .max(0) as usize;
    let mut modified = false;
    let mut replacements: Vec<(usize, usize, Vec<MirInst>)> = Vec::new();
    let mut used_ranges: Vec<(usize, usize)> = Vec::new();
    let mut b = 0usize;
    while b < insts.len() {
        if insts[b].op != MirOp::Jmp as u16 || !(0..MAX_LABELS as i64).contains(&insts[b].imm) {
            b += 1;
            continue;
        }
        let l_head = insts[b].imm as usize;
        let h = label_idx[l_head];
        let l_targets = label_targets[l_head];
        if h == usize::MAX || h >= b || (l_targets != 1 && l_targets != 2) {
            b += 1;
            continue;
        }
        // Latch right before Jmp(L_head): [one = ConstI64(1)?] + Add(i, i, one) / Add(i, one, i)
        if b < h + 4 {
            b += 1;
            continue;
        }
        let step_idx = b - 1;
        let step = insts[step_idx];
        if step.op != MirOp::Add as u16 {
            b += 1;
            continue;
        }
        let i_reg = step.dst;
        if (i_reg as usize) >= max_r {
            b += 1;
            continue;
        }
        let is_case_a = def_count[i_reg as usize] == 2 && read_count[i_reg as usize] == 2;
        if is_case_a && l_targets != 1 {
            b += 1;
            continue;
        }
        let one_reg = if step.lhs == i_reg {
            step.rhs
        } else if step.rhs == i_reg {
            step.lhs
        } else {
            b += 1;
            continue;
        };
        if (one_reg as usize) >= max_r
            || !matches!(sole_const_def[one_reg as usize], Some((_, 1)))
        {
            b += 1;
            continue;
        }
        let (one_def_idx, _) = sole_const_def[one_reg as usize].unwrap();
        let latch_start = if one_def_idx + 1 == step_idx
            && def_count[one_reg as usize] == 1
            && read_count[one_reg as usize] == 1
        {
            one_def_idx
        } else {
            step_idx
        };

        // Header at h+1..: [n_reg = ConstI64(N)?], cmp = CmpLt/CmpLtU(i, n_reg), BrIfZero(cmp, L_exit)
        let (n_inline_idx, cmp_idx, br_idx) = if h + 3 < latch_start
            && insts[h + 1].op == MirOp::ConstI64 as u16
            && (insts[h + 2].op == MirOp::CmpLt as u16 || insts[h + 2].op == MirOp::CmpLtU as u16)
            && insts[h + 3].op == MirOp::BrIfZero as u16
            && insts[h + 2].lhs == i_reg
            && insts[h + 2].rhs == insts[h + 1].dst
            && insts[h + 3].lhs == insts[h + 2].dst
        {
            (Some(h + 1), h + 2, h + 3)
        } else if h + 2 < latch_start
            && (insts[h + 1].op == MirOp::CmpLt as u16 || insts[h + 1].op == MirOp::CmpLtU as u16)
            && insts[h + 2].op == MirOp::BrIfZero as u16
            && insts[h + 1].lhs == i_reg
            && insts[h + 2].lhs == insts[h + 1].dst
        {
            (None, h + 1, h + 2)
        } else {
            b += 1;
            continue;
        };
        let n_reg = insts[cmp_idx].rhs as usize;
        let cmp_reg = insts[cmp_idx].dst as usize;
        if n_reg >= max_r || cmp_reg >= max_r || def_count[cmp_reg] != 1 || read_count[cmp_reg] != 1 {
            b += 1;
            continue;
        }
        let Some((n_def_idx, n_val)) = sole_const_def[n_reg] else {
            b += 1;
            continue;
        };
        if !(1..=2047).contains(&n_val) || n_reg == i_reg as usize || one_reg == i_reg {
            b += 1;
            continue;
        }
        let l_exit = insts[br_idx].imm;

        if is_case_a {
            // Pre-header: find `i = ConstI64(0)` with no Label/Jmp/BrIfZero/Call/Ret between it and `h`.
            let mut init_idx = None;
            for m in (0..h).rev() {
                let mi = insts[m];
                if mi.op == MirOp::Label as u16
                    || mi.op == MirOp::Jmp as u16
                    || mi.op == MirOp::BrIfZero as u16
                    || mi.op == MirOp::Call as u16
                    || is_ret_op(mi.op)
                {
                    break;
                }
                if mi.op == MirOp::ConstI64 as u16 && mi.dst == i_reg && mi.imm == 0 {
                    init_idx = Some(m);
                    break;
                }
            }
            let Some(init_pos) = init_idx else {
                b += 1;
                continue;
            };
            if *next_reg + 3 >= u16::MAX as usize {
                break;
            }
            if used_ranges.iter().any(|&(rs, re)| h < re && b + 1 > rs) {
                b += 1;
                continue;
            }
            // Rewrite pre-header init to N and remove header compare/branch.
            insts[init_pos].imm = n_val;
            if let Some(ni) = n_inline_idx {
                if n_def_idx == ni && def_count[n_reg] == 1 && read_count[n_reg] == 1 {
                    insts[ni] = MirInst::new(MirOp::Nop, 0, 0, 0, 0);
                }
            }
            insts[cmp_idx] = MirInst::new(MirOp::Nop, 0, 0, 0, 0);
            insts[br_idx] = MirInst::new(MirOp::Nop, 0, 0, 0, 0);

            let r1 = *next_reg as u16;
            let r0 = (*next_reg + 1) as u16;
            let rc = (*next_reg + 2) as u16;
            *next_reg += 3;
            replacements.push((
                latch_start,
                b + 1,
                vec![
                    MirInst::new(MirOp::ConstI64, r1, 0, 0, 1),
                    MirInst::new(MirOp::Sub, i_reg, i_reg, r1, 0),
                    MirInst::new(MirOp::ConstI64, r0, 0, 0, 0),
                    MirInst::new(MirOp::CmpEq, rc, i_reg, r0, 0),
                    MirInst::new(MirOp::BrIfZero, 0, rc, 0, l_head as i64),
                    MirInst::new(MirOp::Jmp, 0, 0, 0, l_exit),
                ],
            ));
            used_ranges.push((latch_start, b + 1));
            modified = true;
            b += 1;
            continue;
        }

        // Case B: shared pre-branch counter (`let mut i = 0; if c { while i < N } else { while i < M }`).
        // Verify `i_reg` is initialized ONCE to 0 at `k0`, every other def is a loop latch `i += 1`,
        // and every read is either a loop header `CmpLt/CmpLtU(i, _)` or a latch `Add`.
        let mut init_k0: Option<usize> = None;
        let mut case_b_ok = true;
        for (k, inst) in insts.iter().enumerate() {
            let writes_i = writes_dst(inst.op) && inst.dst == i_reg;
            let mut reads_i = false;
            for_each_read_reg(inst, |r| {
                if r == i_reg {
                    reads_i = true;
                }
            });
            if writes_i {
                if inst.op == MirOp::ConstI64 as u16 && inst.imm == 0 && init_k0.is_none() {
                    init_k0 = Some(k);
                } else if inst.op == MirOp::Add as u16 {
                    let other = if inst.lhs == i_reg {
                        inst.rhs
                    } else if inst.rhs == i_reg {
                        inst.lhs
                    } else {
                        case_b_ok = false;
                        break;
                    };
                    let ok_latch = (other as usize) < max_r
                        && matches!(sole_const_def[other as usize], Some((_, 1)))
                        && k + 1 < insts.len()
                        && insts[k + 1].op == MirOp::Jmp as u16
                        && (0..MAX_LABELS as i64).contains(&insts[k + 1].imm)
                        && label_idx[insts[k + 1].imm as usize] < k;
                    if !ok_latch {
                        case_b_ok = false;
                        break;
                    }
                } else {
                    case_b_ok = false;
                    break;
                }
            } else if reads_i {
                let ok_hdr = (inst.op == MirOp::CmpLt as u16 || inst.op == MirOp::CmpLtU as u16)
                    && inst.lhs == i_reg
                    && inst.rhs != i_reg
                    && (inst.dst as usize) < max_r
                    && def_count[inst.dst as usize] == 1
                    && read_count[inst.dst as usize] == 1
                    && k + 1 < insts.len()
                    && insts[k + 1].op == MirOp::BrIfZero as u16
                    && insts[k + 1].lhs == inst.dst;
                if !ok_hdr {
                    case_b_ok = false;
                    break;
                }
            }
        }
        let Some(k0) = init_k0 else {
            b += 1;
            continue;
        };
        if !case_b_ok || k0 >= h {
            b += 1;
            continue;
        }
        // Check `i_reg == 0` is guaranteed entering `h`.
        let mut entry_zero_ok = false;
        if l_targets == 1 {
            // Path 1: straight fallthrough from `k0` (crossing optional `BrIfZero`, no Label/Jmp/Call/Ret).
            for m in (0..h).rev() {
                let mi = insts[m];
                if m == k0 {
                    entry_zero_ok = true;
                    break;
                }
                if mi.op == MirOp::Label as u16
                    || mi.op == MirOp::Jmp as u16
                    || mi.op == MirOp::Call as u16
                    || is_ret_op(mi.op)
                {
                    break;
                }
                if writes_dst(mi.op) && mi.dst == i_reg {
                    break;
                }
            }
        } else if l_targets == 2 {
            // Path 2: sole non-latch jump to `l_head` is a `BrIfZero` in `k0`'s block, with no fallthrough into `h`.
            let no_fallthrough = h > 0
                && (insts[h - 1].op == MirOp::Jmp as u16 || insts[h - 1].op == MirOp::Ret as u16);
            if no_fallthrough {
                let mut br_src: Option<usize> = None;
                let mut other_bad = false;
                for (m, mi) in insts.iter().enumerate() {
                    if m == b {
                        continue;
                    }
                    if (mi.op == MirOp::Jmp as u16 || mi.op == MirOp::BrIfZero as u16)
                        && mi.imm == l_head as i64
                    {
                        if mi.op == MirOp::BrIfZero as u16 && br_src.is_none() {
                            br_src = Some(m);
                        } else {
                            other_bad = true;
                            break;
                        }
                    }
                }
                if !other_bad {
                    if let Some(js) = br_src {
                        for m in (0..js).rev() {
                            let mi = insts[m];
                            if m == k0 {
                                entry_zero_ok = true;
                                break;
                            }
                            if mi.op == MirOp::Label as u16
                                || mi.op == MirOp::Jmp as u16
                                || mi.op == MirOp::Call as u16
                                || is_ret_op(mi.op)
                            {
                                break;
                            }
                            if writes_dst(mi.op) && mi.dst == i_reg {
                                break;
                            }
                        }
                    }
                }
            }
        }
        if !entry_zero_ok || next_label >= MAX_LABELS || *next_reg + 4 >= u16::MAX as usize {
            b += 1;
            continue;
        }
        if used_ranges.iter().any(|&(rs, re)| h < re && b + 1 > rs) {
            b += 1;
            continue;
        }

        // Split header with a fresh counter `i_new` and fresh loop backedge label `l_head_new`
        // so both direct fallthrough and `BrIfZero(..., l_head)` initialize `i_new = N`.
        let l_head_new = next_label;
        next_label += 1;
        let i_new = *next_reg as u16;
        let r1 = (*next_reg + 1) as u16;
        let r0 = (*next_reg + 2) as u16;
        let rc = (*next_reg + 3) as u16;
        *next_reg += 4;

        if let Some(ni) = n_inline_idx {
            if n_def_idx == ni && def_count[n_reg] == 1 && read_count[n_reg] == 1 {
                insts[ni] = MirInst::new(MirOp::Nop, 0, 0, 0, 0);
            }
        }
        insts[cmp_idx] = MirInst::new(MirOp::Nop, 0, 0, 0, 0);
        insts[br_idx] = MirInst::new(MirOp::Nop, 0, 0, 0, 0);

        replacements.push((
            h,
            h + 1,
            vec![
                MirInst::new(MirOp::Label, 0, 0, 0, l_head as i64),
                MirInst::new(MirOp::ConstI64, i_new, 0, 0, n_val),
                MirInst::new(MirOp::Label, 0, 0, 0, l_head_new as i64),
            ],
        ));
        replacements.push((
            latch_start,
            b + 1,
            vec![
                MirInst::new(MirOp::ConstI64, r1, 0, 0, 1),
                MirInst::new(MirOp::Sub, i_new, i_new, r1, 0),
                MirInst::new(MirOp::ConstI64, r0, 0, 0, 0),
                MirInst::new(MirOp::CmpEq, rc, i_new, r0, 0),
                MirInst::new(MirOp::BrIfZero, 0, rc, 0, l_head_new as i64),
                MirInst::new(MirOp::Jmp, 0, 0, 0, l_exit),
            ],
        ));
        used_ranges.push((h, h + 1));
        used_ranges.push((latch_start, b + 1));
        modified = true;
        b += 1;
    }

    if modified {
        replacements.sort_by_key(|r| r.0);
        let mut rebuilt = Vec::with_capacity(insts.len() + 16);
        let mut rep_i = 0usize;
        let mut idx = 0usize;
        while idx < insts.len() {
            if rep_i < replacements.len() && idx == replacements[rep_i].0 {
                rebuilt.extend_from_slice(&replacements[rep_i].2);
                idx = replacements[rep_i].1;
                rep_i += 1;
            } else {
                if insts[idx].op != MirOp::Nop as u16 {
                    rebuilt.push(insts[idx]);
                }
                idx += 1;
            }
        }
        *insts = rebuilt;
        simplify_cfg(insts);
    }
}

/// Hoist identical single-instruction pure prefixes out of `if/else` diamonds
/// where the else branch consists solely of that instruction (e.g. CRC32 `crc >> 1`).
fn hoist_diamond_common_prefix(insts: &mut Vec<MirInst>) {
    insts.retain(|i| i.op != MirOp::Nop as u16);
    if insts.len() < 6 {
        return;
    }
    let max_r = max_reg_in(insts, 0);
    let mut def_count = vec![0u32; max_r];
    let mut read_count = vec![0u32; max_r];
    for inst in insts.iter() {
        for_each_read_reg(inst, |r| {
            let idx = r as usize;
            if idx < max_r {
                read_count[idx] = read_count[idx].saturating_add(1);
            }
        });
        if writes_dst(inst.op) && (inst.dst as usize) < max_r {
            def_count[inst.dst as usize] = def_count[inst.dst as usize].saturating_add(1);
        }
    }
    let mut label_targets = [0u32; MAX_LABELS];
    let mut label_idx = [usize::MAX; MAX_LABELS];
    for (k, inst) in insts.iter().enumerate() {
        if inst.op == MirOp::Label as u16 && (0..MAX_LABELS as i64).contains(&inst.imm) {
            label_idx[inst.imm as usize] = k;
        } else if (inst.op == MirOp::Jmp as u16 || inst.op == MirOp::BrIfZero as u16)
            && (0..MAX_LABELS as i64).contains(&inst.imm)
        {
            label_targets[inst.imm as usize] = label_targets[inst.imm as usize].saturating_add(1);
        }
    }

    let is_hoistable_op = |op: u16| -> bool {
        is_pure_op(op)
            && op != MirOp::ConstI64 as u16
            && op != MirOp::Copy as u16
            && !is_param_op(op)
    };

    let mut br = 0usize;
    while br < insts.len() {
        if insts[br].op != MirOp::BrIfZero as u16 || !(0..MAX_LABELS as i64).contains(&insts[br].imm) {
            br += 1;
            continue;
        }
        let cond = insts[br].lhs;
        let l_else = insts[br].imm as usize;
        let le = label_idx[l_else];
        if le == usize::MAX || le <= br + 1 || label_targets[l_else] != 1 {
            br += 1;
            continue;
        }
        let jmp = le - 1;
        if insts[jmp].op != MirOp::Jmp as u16 || !(0..MAX_LABELS as i64).contains(&insts[jmp].imm) {
            br += 1;
            continue;
        }
        let l_join = insts[jmp].imm as usize;
        let lj = label_idx[l_join];
        if lj == usize::MAX || lj <= le + 1 {
            br += 1;
            continue;
        }
        // Else body must be strictly `[ConstI64(ce, imm_e)?, Op(d, a, b_or_ce)]`.
        let else_slice = &insts[(le + 1)..lj];
        let (e_const, e_op_inst) = if else_slice.len() == 1 && is_hoistable_op(else_slice[0].op) {
            (None, else_slice[0])
        } else if else_slice.len() == 2
            && else_slice[0].op == MirOp::ConstI64 as u16
            && is_hoistable_op(else_slice[1].op)
            && (else_slice[0].dst as usize) < max_r
            && def_count[else_slice[0].dst as usize] == 1
            && read_count[else_slice[0].dst as usize] == 1
            && else_slice[1].rhs == else_slice[0].dst
            && else_slice[1].lhs != else_slice[0].dst
        {
            (Some(else_slice[0]), else_slice[1])
        } else {
            br += 1;
            continue;
        };
        let d = e_op_inst.dst;
        let a = e_op_inst.lhs;
        if d == cond || (d as usize) >= max_r {
            br += 1;
            continue;
        }
        // Then-body must start with identical `[ConstI64(ct, imm_e)?, Op(t, a, b_or_ct)]`.
        let then_slice = &insts[(br + 1)..jmp];
        let (t_len, t_op_inst) = if let Some(ec) = e_const {
            if then_slice.len() >= 2
                && then_slice[0].op == MirOp::ConstI64 as u16
                && then_slice[0].imm == ec.imm
                && (then_slice[0].dst as usize) < max_r
                && def_count[then_slice[0].dst as usize] == 1
                && read_count[then_slice[0].dst as usize] == 1
                && then_slice[1].op == e_op_inst.op
                && then_slice[1].lhs == a
                && then_slice[1].rhs == then_slice[0].dst
                && then_slice[1].imm == e_op_inst.imm
            {
                (2usize, then_slice[1])
            } else {
                br += 1;
                continue;
            }
        } else if !then_slice.is_empty()
            && then_slice[0].op == e_op_inst.op
            && then_slice[0].lhs == a
            && then_slice[0].rhs == e_op_inst.rhs
            && then_slice[0].imm == e_op_inst.imm
        {
            (1usize, then_slice[0])
        } else {
            br += 1;
            continue;
        };
        let t = t_op_inst.dst;
        let rem_start = br + 1 + t_len;
        if t != d {
            if (t as usize) >= max_r {
                br += 1;
                continue;
            }
            // Ensure `t` is not read outside `(br+1..jmp)` and `d` is not read before write in `rem`.
            let mut t_used_outside = false;
            for (m, mi) in insts.iter().enumerate() {
                if m >= br + 1 && m < jmp {
                    continue;
                }
                for_each_read_reg(mi, |r| {
                    if r == t {
                        t_used_outside = true;
                    }
                });
            }
            let mut d_written = false;
            let mut d_read_before_write = false;
            for mi in &insts[rem_start..jmp] {
                for_each_read_reg(mi, |r| {
                    if r == d && !d_written {
                        d_read_before_write = true;
                    }
                });
                if writes_dst(mi.op) && mi.dst == d {
                    d_written = true;
                }
            }
            if t_used_outside || d_read_before_write || !d_written {
                br += 1;
                continue;
            }
        }

        // Determine safe insertion point right before BrIfZero (never split fused Cmp*+BrIfZero!).
        let mut ins_pos = br;
        if br >= 1
            && is_cmp_op(insts[br - 1].op)
            && insts[br - 1].dst == cond
            && (cond as usize) < max_r
            && def_count[cond as usize] == 1
            && read_count[cond as usize] == 1
        {
            let mut cmp_reads_d = false;
            for_each_read_reg(&insts[br - 1], |r| {
                if r == d {
                    cmp_reads_d = true;
                }
            });
            if cmp_reads_d {
                br += 1;
                continue;
            }
            ins_pos = br - 1;
            if ins_pos >= 1 && insts[ins_pos - 1].op == MirOp::ConstI64 as u16 {
                let pc = insts[ins_pos - 1].dst;
                if (pc as usize) < max_r
                    && def_count[pc as usize] == 1
                    && read_count[pc as usize] == 1
                    && insts[ins_pos].rhs == pc
                {
                    ins_pos -= 1;
                }
            }
        }
        // Verify no inst in [ins_pos..br] writes `a`, `e_op_inst.rhs` (if non-const), or reads `d`.
        let mut unsafe_ins = false;
        for mi in &insts[ins_pos..br] {
            for_each_read_reg(mi, |r| {
                if r == d {
                    unsafe_ins = true;
                }
            });
            if writes_dst(mi.op) {
                if mi.dst == a || (e_const.is_none() && mi.dst == e_op_inst.rhs) {
                    unsafe_ins = true;
                }
            }
        }
        if unsafe_ins {
            br += 1;
            continue;
        }

        // Apply transformation.
        let mut hoisted = Vec::with_capacity(2);
        if let Some(ec) = e_const {
            hoisted.push(ec);
        }
        hoisted.push(e_op_inst);
        insts[br].imm = l_join as i64;
        if t != d {
            for mi in &mut insts[rem_start..jmp] {
                remap_read_regs(mi, |r| if r == t { d } else { r });
            }
        }
        for m in (br + 1)..rem_start {
            insts[m] = MirInst::new(MirOp::Nop, 0, 0, 0, 0);
        }
        insts[jmp] = MirInst::new(MirOp::Nop, 0, 0, 0, 0);
        for m in le..lj {
            insts[m] = MirInst::new(MirOp::Nop, 0, 0, 0, 0);
        }
        let hlen = hoisted.len();
        insts.splice(ins_pos..ins_pos, hoisted);
        insts.retain(|i| i.op != MirOp::Nop as u16);
        // Re-sync label tracking by returning after one diamond hoist per pass (safe, tiny functions).
        let _ = hlen;
        simplify_cfg(insts);
        hoist_diamond_common_prefix(insts);
        return;
    }
}

/// Recognize `x & (y ^ 0xFFFF_FFFF)` (bitwise-NOT clear) within a basic block
/// and emit `MirOp::BitClear(dst, x, y)` so ARM Cortex-M emits native `bics`/`bic.w`.
fn recognize_mcu_bitclear(insts: &mut [MirInst], next_reg: usize) {
    let nregs = max_reg_in(insts, 0).max(next_reg);
    if nregs == 0 {
        return;
    }
    let mut const_neg1 = vec![false; nregs];
    let mut not_of: Vec<Option<u16>> = vec![None; nregs];
    for inst in insts.iter_mut() {
        let op = inst.op;
        if op == MirOp::Nop as u16 {
            continue;
        }
        if op == MirOp::Label as u16
            || op == MirOp::Jmp as u16
            || op == MirOp::BrIfZero as u16
            || is_ret_op(op)
            || op == MirOp::Call as u16
        {
            const_neg1.fill(false);
            not_of.fill(None);
            continue;
        }
        if op == MirOp::BitAnd as u16 {
            let l = inst.lhs as usize;
            let r = inst.rhs as usize;
            if r < nregs {
                if let Some(y) = not_of[r] {
                    *inst = MirInst::new(MirOp::BitClear, inst.dst, inst.lhs, y, 0);
                } else if l < nregs {
                    if let Some(y) = not_of[l] {
                        *inst = MirInst::new(MirOp::BitClear, inst.dst, inst.rhs, y, 0);
                    }
                }
            } else if l < nregs {
                if let Some(y) = not_of[l] {
                    *inst = MirInst::new(MirOp::BitClear, inst.dst, inst.rhs, y, 0);
                }
            }
        }
        let d = inst.dst as usize;
        if !writes_dst(inst.op) || d >= nregs {
            continue;
        }
        let mut new_neg1 = false;
        let mut new_not = None;
        if inst.op == MirOp::ConstI64 as u16 && (inst.imm as u32) == 0xFFFF_FFFF {
            new_neg1 = true;
        } else if inst.op == MirOp::BitXor as u16 {
            let l = inst.lhs as usize;
            let r = inst.rhs as usize;
            if r < nregs && const_neg1[r] {
                new_not = Some(inst.lhs);
            } else if l < nregs && const_neg1[l] {
                new_not = Some(inst.rhs);
            }
        }
        // Invalidate any stale not_of pointing at overwritten dst register
        for slot in not_of.iter_mut() {
            if *slot == Some(inst.dst) {
                *slot = None;
            }
        }
        const_neg1[d] = new_neg1;
        not_of[d] = new_not;
    }
}

/// Recognize `(x >>u k1) | (x << k2)` with `k1 + k2 == 32` directly on native
/// 32-bit MCU registers (no `& 0xFFFF_FFFF` mask needed) and emit `MirOp::Rotr32`.
fn recognize_mcu_rotr32(insts: &mut [MirInst], next_reg: usize) {
    #[derive(Clone, Copy)]
    enum Track {
        None,
        Const(i64),
        ShrU { x: u16, k: u8 },
        Shl { x: u16, k: u8 },
    }
    let nregs = max_reg_in(insts, 0).max(next_reg);
    if nregs == 0 {
        return;
    }
    let mut track = vec![Track::None; nregs];
    for inst in insts.iter_mut() {
        let op = inst.op;
        if op == MirOp::Nop as u16 {
            continue;
        }
        if op == MirOp::Label as u16
            || op == MirOp::Jmp as u16
            || op == MirOp::BrIfZero as u16
            || is_ret_op(op)
            || op == MirOp::Call as u16
        {
            track.fill(Track::None);
            continue;
        }
        let d = inst.dst as usize;
        if !writes_dst(op) || d >= nregs {
            continue;
        }
        let new_t = match op {
            x if x == MirOp::ConstI64 as u16 => Track::Const(inst.imm),
            x if x == MirOp::ShrU as u16 => {
                let r = inst.rhs as usize;
                if r < nregs {
                    if let Track::Const(k) = track[r] {
                        if (1..32).contains(&k) {
                            Track::ShrU { x: inst.lhs, k: k as u8 }
                        } else {
                            Track::None
                        }
                    } else {
                        Track::None
                    }
                } else {
                    Track::None
                }
            }
            x if x == MirOp::Shl as u16 => {
                let r = inst.rhs as usize;
                if r < nregs {
                    if let Track::Const(k) = track[r] {
                        if (1..32).contains(&k) {
                            Track::Shl { x: inst.lhs, k: k as u8 }
                        } else {
                            Track::None
                        }
                    } else {
                        Track::None
                    }
                } else {
                    Track::None
                }
            }
            x if x == MirOp::BitOr as u16 => {
                let l = if (inst.lhs as usize) < nregs { track[inst.lhs as usize] } else { Track::None };
                let r = if (inst.rhs as usize) < nregs { track[inst.rhs as usize] } else { Track::None };
                let matched = match (l, r) {
                    (Track::ShrU { x: x1, k: k1 }, Track::Shl { x: x2, k: k2 })
                    | (Track::Shl { x: x2, k: k2 }, Track::ShrU { x: x1, k: k1 })
                        if x1 == x2 && k1 + k2 == 32 =>
                    {
                        Some((x1, k1))
                    }
                    _ => None,
                };
                if let Some((x, k)) = matched {
                    *inst = MirInst::new(MirOp::Rotr32, inst.dst, x, 0, k as i64);
                }
                Track::None
            }
            _ => Track::None,
        };
        for slot in track.iter_mut() {
            match *slot {
                Track::ShrU { x, .. } | Track::Shl { x, .. } if x == inst.dst => {
                    *slot = Track::None;
                }
                _ => {}
            }
        }
        track[d] = new_t;
    }
}

/// Fold consecutive signed range checks (`x >= lo && x <= hi`) jumping to the
/// same fail label into a single unsigned check `((x - lo) as u32) <= (hi - lo)`.
fn fold_signed_range_checks(insts: &mut Vec<MirInst>, next_reg: &mut usize, is_thumb: bool) {
    insts.retain(|i| i.op != MirOp::Nop as u16);
    if insts.len() < 4 || *next_reg + 4 >= u16::MAX as usize {
        return;
    }
    let max_r = max_reg_in(insts, 0).max(*next_reg);
    let mut def_count = vec![0u32; max_r];
    let mut read_count = vec![0u32; max_r];
    let mut sole_const = vec![None::<(usize, i64)>; max_r];
    for (k, inst) in insts.iter().enumerate() {
        for_each_read_reg(inst, |r| {
            let idx = r as usize;
            if idx < max_r {
                read_count[idx] = read_count[idx].saturating_add(1);
            }
        });
        if writes_dst(inst.op) && (inst.dst as usize) < max_r {
            let d = inst.dst as usize;
            def_count[d] = def_count[d].saturating_add(1);
            if def_count[d] == 1 && inst.op == MirOp::ConstI64 as u16 {
                sole_const[d] = Some((k, inst.imm));
            } else {
                sole_const[d] = None;
            }
        }
    }

    let match_bound = |start: usize| -> Option<(usize, usize, bool, u16, i64, i64)> {
        // Returns (end_excl, opt_const_idx, is_ge, x_reg, imm_val, fail_lbl)
        if start + 1 >= insts.len() {
            return None;
        }
        let (ci, cmp_i, br_i) = if insts[start].op == MirOp::ConstI64 as u16
            && start + 2 < insts.len()
            && (insts[start + 1].op == MirOp::CmpGe as u16 || insts[start + 1].op == MirOp::CmpLe as u16)
            && insts[start + 2].op == MirOp::BrIfZero as u16
            && insts[start + 1].rhs == insts[start].dst
            && insts[start + 2].lhs == insts[start + 1].dst
        {
            (Some(start), start + 1, start + 2)
        } else if (insts[start].op == MirOp::CmpGe as u16 || insts[start].op == MirOp::CmpLe as u16)
            && insts[start + 1].op == MirOp::BrIfZero as u16
            && insts[start + 1].lhs == insts[start].dst
        {
            (None, start, start + 1)
        } else {
            return None;
        };
        let cmp = insts[cmp_i];
        let br = insts[br_i];
        let cr = cmp.dst as usize;
        let rr = cmp.rhs as usize;
        if cr >= max_r || rr >= max_r || def_count[cr] != 1 || read_count[cr] != 1 {
            return None;
        }
        let (_, val) = sole_const[rr]?;
        Some((br_i + 1, ci.unwrap_or(usize::MAX), cmp.op == MirOp::CmpGe as u16, cmp.lhs, val, br.imm))
    };

    let mut replacements: Vec<(usize, usize, Vec<MirInst>)> = Vec::new();
    let mut k = 0usize;
    while k < insts.len() {
        if *next_reg + 4 >= u16::MAX as usize {
            break;
        }
        let Some((end1, ci1, is_ge1, x1, v1, lbl1)) = match_bound(k) else {
            k += 1;
            continue;
        };
        let Some((end2, ci2, is_ge2, x2, v2, lbl2)) = match_bound(end1) else {
            k += 1;
            continue;
        };
        if x1 != x2 || lbl1 != lbl2 || is_ge1 == is_ge2 {
            k += 1;
            continue;
        }
        let (lo, hi) = if is_ge1 { (v1, v2) } else { (v2, v1) };
        if lo >= hi {
            k += 1;
            continue;
        }
        let Some(span) = hi.checked_sub(lo) else {
            k += 1;
            continue;
        };
        let span_ok = if is_thumb { (0..=255).contains(&span) } else { (0..=2047).contains(&span) };
        let sub_ok = if is_thumb { (-255..=255).contains(&lo) } else { (-2047..=2048).contains(&lo) };
        if !span_ok || !sub_ok {
            k += 1;
            continue;
        }
        let _ = (ci1, ci2);
        let r_lo = *next_reg as u16;
        let r_diff = (*next_reg + 1) as u16;
        let r_span = (*next_reg + 2) as u16;
        let r_cmp = (*next_reg + 3) as u16;
        *next_reg += 4;
        replacements.push((
            k,
            end2,
            vec![
                MirInst::new(MirOp::ConstI64, r_lo, 0, 0, lo),
                MirInst::new(MirOp::Sub, r_diff, x1, r_lo, 0),
                MirInst::new(MirOp::ConstI64, r_span, 0, 0, span),
                MirInst::new(MirOp::CmpLeU, r_cmp, r_diff, r_span, 0),
                MirInst::new(MirOp::BrIfZero, 0, r_cmp, 0, lbl1),
            ],
        ));
        k = end2;
    }
    if !replacements.is_empty() {
        let mut rebuilt = Vec::with_capacity(insts.len());
        let mut ri = 0usize;
        let mut i = 0usize;
        while i < insts.len() {
            if ri < replacements.len() && i == replacements[ri].0 {
                rebuilt.extend_from_slice(&replacements[ri].2);
                i = replacements[ri].1;
                ri += 1;
            } else {
                rebuilt.push(insts[i]);
                i += 1;
            }
        }
        *insts = rebuilt;
    }
}

/// On small pure leaf functions, replace `Jmp(L_ret)` targeting a label
/// immediately followed by `Ret(v)` with `Ret(v)` directly so MCU backends can
/// fold `ConstI64(v, imm); Ret(v)` directly into `a0`/`r0` + `ret`/`bx lr`.
fn fold_leaf_tail_returns(insts: &mut Vec<MirInst>, is_thumb: bool) {
    insts.retain(|i| i.op != MirOp::Nop as u16);
    if insts.is_empty() {
        return;
    }
    let max_r = max_reg_in(insts, 0);
    let mut seen = vec![false; max_r];
    let mut distinct = 0usize;
    for inst in insts.iter() {
        if inst.op == MirOp::Call as u16 || inst.op == MirOp::Arg as u16 {
            return;
        }
        for_each_read_reg(inst, |r| {
            let idx = r as usize;
            if idx < max_r && !seen[idx] {
                seen[idx] = true;
                distinct += 1;
            }
        });
        if writes_dst(inst.op) && (inst.dst as usize) < max_r && !seen[inst.dst as usize] {
            seen[inst.dst as usize] = true;
            distinct += 1;
        }
    }
    let reg_cap = if is_thumb { 12usize } else { 20usize };
    if distinct > reg_cap {
        return;
    }
    let mut label_ret = [None::<u16>; MAX_LABELS];
    for k in 0..insts.len() {
        if insts[k].op == MirOp::Label as u16 && (0..MAX_LABELS as i64).contains(&insts[k].imm) {
            if k + 1 < insts.len() && insts[k + 1].op == MirOp::Ret as u16 {
                label_ret[insts[k].imm as usize] = Some(insts[k + 1].lhs);
            }
        }
    }
    let mut changed = false;
    for inst in insts.iter_mut() {
        if inst.op == MirOp::Jmp as u16 && (0..MAX_LABELS as i64).contains(&inst.imm) {
            if let Some(rv) = label_ret[inst.imm as usize] {
                *inst = MirInst::new(MirOp::Ret, 0, rv, 0, 0);
                changed = true;
            }
        }
    }
    if changed {
        simplify_cfg(insts);
    }
}

/// Hoist large non-foldable `ConstI64` literals (e.g. 8-byte `lui+addi` CRC32
/// polynomial) out of single-entry loops when loop-carried/live-in register
/// pressure is low enough to avoid pushing callee-saved registers or spilling.
fn hoist_loop_large_consts(insts: &mut Vec<MirInst>, next_reg: usize, is_thumb: bool, is_v6m: bool) {
    insts.retain(|i| i.op != MirOp::Nop as u16);
    if insts.len() < 4 {
        return;
    }
    let max_r = max_reg_in(insts, 0).max(next_reg);
    let mut distinct = 0usize;
    let mut seen_reg = vec![false; max_r];
    let mut def_count = vec![0u32; max_r];
    for inst in insts.iter() {
        for_each_read_reg(inst, |r| {
            let idx = r as usize;
            if idx < max_r && !seen_reg[idx] {
                seen_reg[idx] = true;
                distinct += 1;
            }
        });
        if writes_dst(inst.op) && (inst.dst as usize) < max_r {
            let idx = inst.dst as usize;
            def_count[idx] = def_count[idx].saturating_add(1);
            if !seen_reg[idx] {
                seen_reg[idx] = true;
                distinct += 1;
            }
        }
    }
    let pre_cap = 28usize;
    if distinct > pre_cap {
        return;
    }

    let mut label_idx = [usize::MAX; MAX_LABELS];
    let mut loops: Vec<(usize, usize)> = Vec::new();
    for (k, inst) in insts.iter().enumerate() {
        if inst.op == MirOp::Label as u16 && (0..MAX_LABELS as i64).contains(&inst.imm) {
            label_idx[inst.imm as usize] = k;
        } else if (inst.op == MirOp::Jmp as u16 || inst.op == MirOp::BrIfZero as u16)
            && (0..MAX_LABELS as i64).contains(&inst.imm)
        {
            let s = label_idx[inst.imm as usize];
            if s != usize::MAX && s < k {
                loops.push((s, k));
            }
        }
    }
    if loops.is_empty() {
        return;
    }
    loops.sort_by_key(|&(s, e)| e - s);
    let live_cap = if is_thumb { 5usize } else { 8usize };
    let mut hoist_before: Vec<Vec<MirInst>> = vec![Vec::new(); insts.len()];
    let mut hoisted = vec![false; insts.len()];
    for (s, e) in loops {
        // Count distinct regs read before def inside the loop (live-in / loop-carried).
        let mut loop_def = vec![false; max_r];
        let mut loop_live_in = vec![false; max_r];
        let mut n_live = 0usize;
        for inst in &insts[(s + 1)..=e] {
            for_each_read_reg(inst, |r| {
                let idx = r as usize;
                if idx < max_r && !loop_def[idx] && !loop_live_in[idx] {
                    loop_live_in[idx] = true;
                    n_live += 1;
                }
            });
            if writes_dst(inst.op) && (inst.dst as usize) < max_r {
                loop_def[inst.dst as usize] = true;
            }
        }
        if n_live >= live_cap {
            continue;
        }
        let mut budget = live_cap - n_live;
        // Single-entry check.
        let mut inside_labels = [false; MAX_LABELS];
        for inst in &insts[(s + 1)..=e] {
            if inst.op == MirOp::Label as u16 && (0..MAX_LABELS as i64).contains(&inst.imm) {
                inside_labels[inst.imm as usize] = true;
            }
        }
        let mut single_entry = true;
        for (k, inst) in insts.iter().enumerate() {
            if k >= s && k <= e {
                continue;
            }
            if (inst.op == MirOp::Jmp as u16 || inst.op == MirOp::BrIfZero as u16)
                && (0..MAX_LABELS as i64).contains(&inst.imm)
                && inside_labels[inst.imm as usize]
            {
                single_entry = false;
                break;
            }
        }
        if !single_entry {
            continue;
        }
        for k in (s + 1)..e {
            if budget == 0 {
                break;
            }
            let inst = insts[k];
            if hoisted[k] || inst.op != MirOp::ConstI64 as u16 {
                continue;
            }
            let is_large = if is_thumb {
                inst.imm < 0 || inst.imm > 255
            } else {
                inst.imm < -32 || inst.imm > 31
            };
            if !is_large {
                continue;
            }
            let d = inst.dst as usize;
            if d >= max_r || def_count[d] != 1 {
                continue;
            }
            // Skip constants already folded directly into the immediately following ALU/Cmp op.
            if k + 1 < insts.len()
                && insts[k + 1].rhs == inst.dst
                && insts[k + 1].lhs != inst.dst
                && is_mcu_foldable_const_for_op(insts[k + 1].op, inst.imm, is_thumb, is_v6m)
            {
                continue;
            }
            let mut used_outside = false;
            for (m, mi) in insts.iter().enumerate() {
                if m >= s && m <= e {
                    continue;
                }
                for_each_read_reg(mi, |r| {
                    if r as usize == d {
                        used_outside = true;
                    }
                });
            }
            if used_outside {
                continue;
            }
            hoisted[k] = true;
            hoist_before[s].push(inst);
            budget -= 1;
        }
    }
    let mut rebuilt = Vec::with_capacity(insts.len());
    for (k, &inst) in insts.iter().enumerate() {
        if !hoist_before[k].is_empty() {
            rebuilt.extend_from_slice(&hoist_before[k]);
        }
        if !hoisted[k] {
            rebuilt.push(inst);
        }
    }
    *insts = rebuilt;
}

/// Eliminate redundant `d = CmpNe(x, 0)` boolean normalizations feeding `BrIfZero(d, L)`
/// in the same basic block (both out-of-place `d != x` and in-place `r = CmpNe(r, 0)`).
fn fold_bool_norm_branches(insts: &mut [MirInst], next_reg: usize) {
    let max_r = max_reg_in(insts, 0).max(next_reg);
    if max_r == 0 || insts.len() < 2 {
        return;
    }
    let mut def_count = vec![0u32; max_r];
    let mut read_count = vec![0u32; max_r];
    let mut single_const = vec![None::<i64>; max_r];
    for inst in insts.iter() {
        for_each_read_reg(inst, |r| {
            let ri = r as usize;
            if ri < max_r {
                read_count[ri] = read_count[ri].saturating_add(1);
            }
        });
        if writes_dst(inst.op) && (inst.dst as usize) < max_r {
            let d = inst.dst as usize;
            def_count[d] = def_count[d].saturating_add(1);
            if def_count[d] == 1 && inst.op == MirOp::ConstI64 as u16 {
                single_const[d] = Some(inst.imm);
            } else {
                single_const[d] = None;
            }
        }
    }

    let mut cval = vec![None::<i64>; max_r];
    let n = insts.len();
    for i in 0..n {
        let inst = insts[i];
        match inst.op {
            x if x == MirOp::Nop as u16 => continue,
            x if x == MirOp::Label as u16
                || x == MirOp::Jmp as u16
                || is_ret_op(x)
                || x == MirOp::Call as u16 =>
            {
                cval.fill(None);
                continue;
            }
            x if x == MirOp::ConstI64 as u16 => {
                if (inst.dst as usize) < max_r {
                    cval[inst.dst as usize] = Some(inst.imm);
                }
                continue;
            }
            x if x == MirOp::CmpNe as u16 => {
                let d = inst.dst;
                let l_is_zero = (inst.lhs as usize) < max_r
                    && (cval[inst.lhs as usize] == Some(0) || single_const[inst.lhs as usize] == Some(0));
                let r_is_zero = (inst.rhs as usize) < max_r
                    && (cval[inst.rhs as usize] == Some(0) || single_const[inst.rhs as usize] == Some(0));
                let src_opt = if r_is_zero {
                    Some(inst.lhs)
                } else if l_is_zero {
                    Some(inst.rhs)
                } else {
                    None
                };
                if let Some(x_reg) = src_opt {
                    if (d as usize) < max_r {
                        if d != x_reg {
                            for k in (i + 1)..n {
                                let nk = insts[k];
                                if nk.op == MirOp::Label as u16
                                    || nk.op == MirOp::Jmp as u16
                                    || is_ret_op(nk.op)
                                {
                                    break;
                                }
                                if nk.op == MirOp::BrIfZero as u16 && nk.lhs == d {
                                    insts[k].lhs = x_reg;
                                }
                                if writes_dst(nk.op) && (nk.dst == d || nk.dst == x_reg) {
                                    break;
                                }
                            }
                        } else if read_count[d as usize] == 2 {
                            // In-place `r = CmpNe(r, 0)` whose sole remaining read is a `BrIfZero(r, L)`
                            // later in the same basic block.
                            let mut only_br_after = false;
                            for k in (i + 1)..n {
                                let nk = insts[k];
                                if nk.op == MirOp::Nop as u16 {
                                    continue;
                                }
                                if nk.op == MirOp::Label as u16
                                    || nk.op == MirOp::Jmp as u16
                                    || is_ret_op(nk.op)
                                {
                                    break;
                                }
                                if nk.op == MirOp::BrIfZero as u16 && nk.lhs == d {
                                    only_br_after = true;
                                    break;
                                }
                                let mut reads_d = false;
                                for_each_read_reg(&nk, |r| {
                                    if r == d {
                                        reads_d = true;
                                    }
                                });
                                if reads_d || (writes_dst(nk.op) && nk.dst == d) {
                                    break;
                                }
                            }
                            if only_br_after {
                                insts[i] = MirInst::new(MirOp::Nop, 0, 0, 0, 0);
                            }
                        }
                    }
                }
                if (d as usize) < max_r {
                    cval[d as usize] = None;
                }
            }
            _ => {
                if writes_dst(inst.op) && (inst.dst as usize) < max_r {
                    cval[inst.dst as usize] = None;
                }
            }
        }
    }
}

/// 32-bit MCU known-bits analysis and redundant `BitAnd` elimination.
/// Tracks entry-block self-masks (`p = p & mask`) without removing them, then
/// computes a sound 32-bit upper-bound mask per virtual register via fixed-point
/// union and folds `x & mask` to `Copy(x)` when `(known_bits[x] & !mask) == 0`.
fn simplify_mcu_known_bits(
    insts: &mut [MirInst],
    next_reg: usize,
    param_count: u16,
    func_flags: u32,
) {
    let max_r = max_reg_in(insts, param_count).max(next_reg);
    if max_r == 0 || insts.is_empty() {
        return;
    }

    let hdr = MirFuncHeader {
        inst_offset: 0,
        inst_count: 0,
        param_count,
        reg_count: 0,
        flags: func_flags,
    };

    let mut def_count = vec![0u32; max_r];
    let mut single_const = vec![None::<i64>; max_r];
    for inst in insts.iter() {
        if writes_dst(inst.op) && (inst.dst as usize) < max_r {
            let d = inst.dst as usize;
            def_count[d] = def_count[d].saturating_add(1);
            if def_count[d] == 1 && inst.op == MirOp::ConstI64 as u16 {
                single_const[d] = Some(inst.imm);
            } else {
                single_const[d] = None;
            }
        }
    }

    let mut entry_mask_idx = vec![None::<usize>; max_r];
    let mut entry_mask_val = vec![0xFFFF_FFFFu32; max_r];
    let mut abi_param_mask = vec![None::<u32>; max_r];
    let mut read_before = vec![false; max_r];
    let mut entry_cval = vec![None::<i64>; max_r];
    let mut is_param_reg = vec![false; max_r];
    for r in 0..(param_count as usize).min(max_r) {
        is_param_reg[r] = true;
    }
    for (i, inst) in insts.iter().enumerate() {
        if inst.op == MirOp::Nop as u16 {
            continue;
        }
        if inst.op == MirOp::Label as u16
            || inst.op == MirOp::Jmp as u16
            || inst.op == MirOp::BrIfZero as u16
            || inst.op == MirOp::Call as u16
            || is_ret_op(inst.op)
        {
            break;
        }
        if inst.op == MirOp::Param as u16 && (inst.dst as usize) < max_r {
            let d = inst.dst as usize;
            is_param_reg[d] = true;
            if (0..4).contains(&inst.imm) {
                if let Some(m) = hdr.param_narrow_mask(inst.imm as usize) {
                    abi_param_mask[d] = Some(m);
                }
            }
            continue;
        }
        if inst.op == MirOp::FParam32 as u16 && (inst.dst as usize) < max_r {
            is_param_reg[inst.dst as usize] = true;
            continue;
        }
        if inst.op == MirOp::ConstI64 as u16 && (inst.dst as usize) < max_r {
            entry_cval[inst.dst as usize] = Some(inst.imm);
            continue;
        }
        if inst.op == MirOp::BitAnd as u16 && (inst.dst as usize) < max_r {
            let d = inst.dst as usize;
            if is_param_reg[d] && entry_mask_idx[d].is_none() && !read_before[d] {
                let l_const = if (inst.lhs as usize) < max_r {
                    entry_cval[inst.lhs as usize].or(single_const[inst.lhs as usize])
                } else {
                    None
                };
                let r_const = if (inst.rhs as usize) < max_r {
                    entry_cval[inst.rhs as usize].or(single_const[inst.rhs as usize])
                } else {
                    None
                };
                if inst.lhs == inst.dst && inst.rhs != inst.dst {
                    if let Some(m) = r_const {
                        entry_mask_idx[d] = Some(i);
                        entry_mask_val[d] = m as u32;
                        continue;
                    }
                } else if inst.rhs == inst.dst && inst.lhs != inst.dst {
                    if let Some(m) = l_const {
                        entry_mask_idx[d] = Some(i);
                        entry_mask_val[d] = m as u32;
                        continue;
                    }
                }
            }
        }
        for_each_read_reg(inst, |r| {
            let ri = r as usize;
            if ri < max_r {
                read_before[ri] = true;
            }
        });
        if writes_dst(inst.op) && (inst.dst as usize) < max_r {
            entry_cval[inst.dst as usize] = None;
        }
    }

    let mut protected_idx = vec![false; insts.len()];
    let mut reg_mask = vec![0u32; max_r];
    for r in 0..max_r {
        if let Some(m) = abi_param_mask[r] {
            reg_mask[r] = m;
        } else if let Some(idx) = entry_mask_idx[r] {
            protected_idx[idx] = true;
            reg_mask[r] = entry_mask_val[r];
        } else if is_param_reg[r] {
            reg_mask[r] = 0xFFFF_FFFF;
        }
    }

    // Fixed-point union of possible 1-bits (bit == 0 => provably always 0 on 32-bit MCU).
    let mut cval = vec![None::<i64>; max_r];
    let mut converged = false;
    for _ in 0..32 {
        let mut changed = false;
        cval.fill(None);
        for (i, inst) in insts.iter().enumerate() {
            if inst.op == MirOp::Nop as u16 {
                continue;
            }
            if inst.op == MirOp::Label as u16
                || inst.op == MirOp::Jmp as u16
                || inst.op == MirOp::BrIfZero as u16
                || inst.op == MirOp::Call as u16
                || is_ret_op(inst.op)
            {
                cval.fill(None);
                continue;
            }
            if protected_idx[i] {
                if writes_dst(inst.op) && (inst.dst as usize) < max_r {
                    cval[inst.dst as usize] = None;
                }
                continue;
            }
            let cur_const = |r: u16, cv: &[Option<i64>]| -> Option<i64> {
                let ri = r as usize;
                if ri < max_r {
                    cv[ri].or(single_const[ri])
                } else {
                    None
                }
            };
            let mask_of = |r: u16, rm: &[u32], cv: &[Option<i64>]| -> u32 {
                if let Some(c) = cur_const(r, cv) {
                    c as u32
                } else if (r as usize) < max_r {
                    rm[r as usize]
                } else {
                    0xFFFF_FFFF
                }
            };
            if is_param_op(inst.op) {
                let d = inst.dst as usize;
                if d < max_r
                    && entry_mask_idx[d].is_none()
                    && abi_param_mask[d].is_none()
                    && reg_mask[d] != 0xFFFF_FFFF
                {
                    reg_mask[d] = 0xFFFF_FFFF;
                    changed = true;
                }
                if d < max_r {
                    cval[d] = None;
                }
                continue;
            }
            if writes_dst(inst.op) && (inst.dst as usize) < max_r {
                let d = inst.dst as usize;
                let out_mask = match inst.op {
                    x if x == MirOp::ConstI64 as u16 => inst.imm as u32,
                    x if x == MirOp::Copy as u16 => mask_of(inst.lhs, &reg_mask, &cval),
                    x if x == MirOp::BitAnd as u16 => {
                        mask_of(inst.lhs, &reg_mask, &cval) & mask_of(inst.rhs, &reg_mask, &cval)
                    }
                    x if x == MirOp::BitClear as u16 => {
                        let lm = mask_of(inst.lhs, &reg_mask, &cval);
                        if let Some(rc) = cur_const(inst.rhs, &cval) {
                            lm & !(rc as u32)
                        } else {
                            lm
                        }
                    }
                    x if x == MirOp::BitOr as u16 || x == MirOp::BitXor as u16 => {
                        mask_of(inst.lhs, &reg_mask, &cval) | mask_of(inst.rhs, &reg_mask, &cval)
                    }
                    x if x == MirOp::ShrU as u16 => {
                        if let Some(sh) = cur_const(inst.rhs, &cval) {
                            if (0..=31).contains(&sh) {
                                mask_of(inst.lhs, &reg_mask, &cval) >> (sh as u32)
                            } else {
                                0xFFFF_FFFF
                            }
                        } else {
                            0xFFFF_FFFF
                        }
                    }
                    x if x == MirOp::Shl as u16 => {
                        if let Some(sh) = cur_const(inst.rhs, &cval) {
                            if (0..=31).contains(&sh) {
                                mask_of(inst.lhs, &reg_mask, &cval).wrapping_shl(sh as u32)
                            } else {
                                0xFFFF_FFFF
                            }
                        } else {
                            0xFFFF_FFFF
                        }
                    }
                    x if x == MirOp::Mul as u16 => {
                        let ml = mask_of(inst.lhs, &reg_mask, &cval);
                        let mr = mask_of(inst.rhs, &reg_mask, &cval);
                        if ml <= 1 {
                            mr
                        } else if mr <= 1 {
                            ml
                        } else {
                            0xFFFF_FFFF
                        }
                    }
                    x if x == MirOp::MulHiU as u16 => {
                        let ml = mask_of(inst.lhs, &reg_mask, &cval);
                        let mr = mask_of(inst.rhs, &reg_mask, &cval);
                        if ml <= 1 || mr <= 1 {
                            0
                        } else {
                            0xFFFF_FFFF
                        }
                    }
                    x if is_cmp_op(x) => 1,
                    x if x == MirOp::Load8 as u16 => 0xFF,
                    x if x == MirOp::Load16 as u16 => 0xFFFF,
                    _ => 0xFFFF_FFFF,
                };
                let new_m = reg_mask[d] | out_mask;
                if new_m != reg_mask[d] {
                    reg_mask[d] = new_m;
                    changed = true;
                }
                cval[d] = if inst.op == MirOp::ConstI64 as u16 {
                    Some(inst.imm)
                } else {
                    None
                };
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if !converged {
        return;
    }

    // Rewrite redundant `BitAnd` instructions whose mask preserves all possibly-set bits.
    cval.fill(None);
    for i in 0..insts.len() {
        let inst = insts[i];
        if inst.op == MirOp::Nop as u16 {
            continue;
        }
        if inst.op == MirOp::Label as u16
            || inst.op == MirOp::Jmp as u16
            || inst.op == MirOp::BrIfZero as u16
            || inst.op == MirOp::Call as u16
            || is_ret_op(inst.op)
        {
            cval.fill(None);
            continue;
        }
        if inst.op == MirOp::ConstI64 as u16 {
            if (inst.dst as usize) < max_r {
                cval[inst.dst as usize] = Some(inst.imm);
            }
            continue;
        }
        if !protected_idx[i] && inst.op == MirOp::BitAnd as u16 {
            let l_const = if (inst.lhs as usize) < max_r {
                cval[inst.lhs as usize].or(single_const[inst.lhs as usize])
            } else {
                None
            };
            let r_const = if (inst.rhs as usize) < max_r {
                cval[inst.rhs as usize].or(single_const[inst.rhs as usize])
            } else {
                None
            };
            if let Some(m) = r_const {
                if (inst.lhs as usize) < max_r && (reg_mask[inst.lhs as usize] & !(m as u32)) == 0 {
                    insts[i] = MirInst::new(MirOp::Copy, inst.dst, inst.lhs, 0, 0);
                }
            } else if let Some(m) = l_const {
                if (inst.rhs as usize) < max_r && (reg_mask[inst.rhs as usize] & !(m as u32)) == 0 {
                    insts[i] = MirInst::new(MirOp::Copy, inst.dst, inst.rhs, 0, 0);
                }
            }
        } else if inst.op == MirOp::MulHiU as u16 {
            let ml = if let Some(c) = if (inst.lhs as usize) < max_r {
                cval[inst.lhs as usize].or(single_const[inst.lhs as usize])
            } else {
                None
            } {
                c as u32
            } else if (inst.lhs as usize) < max_r {
                reg_mask[inst.lhs as usize]
            } else {
                0xFFFF_FFFF
            };
            let mr = if let Some(c) = if (inst.rhs as usize) < max_r {
                cval[inst.rhs as usize].or(single_const[inst.rhs as usize])
            } else {
                None
            } {
                c as u32
            } else if (inst.rhs as usize) < max_r {
                reg_mask[inst.rhs as usize]
            } else {
                0xFFFF_FFFF
            };
            if ml <= 1 || mr <= 1 {
                insts[i] = MirInst::new(MirOp::ConstI64, inst.dst, 0, 0, 0);
            }
        }
        if writes_dst(inst.op) && (inst.dst as usize) < max_r {
            cval[inst.dst as usize] = None;
        }
    }
}

/// On 32-bit MCUs, fold `(x >>u 31) * y` into `(x >>s 31) & y`
/// (`asrs r3, r2, #31; ands r3, r0` on Cortex-M0/M4, matching LLVM).
/// Supports multi-use sign-bit masks (e.g. 64-bit `(lo, hi)` `crc64` multiplies
/// where the same `val_hi >>u 31` bit multiplies both `poly_lo` and `poly_hi`).
fn fold_mcu_signbit_mul(insts: &mut [MirInst], next_reg: usize) {
    let max_r = max_reg_in(insts, 0).max(next_reg);
    if max_r == 0 || insts.len() < 2 {
        return;
    }
    let mut def_count = vec![0u32; max_r];
    let mut read_count = vec![0u32; max_r];
    let mut mul_read_count = vec![0u32; max_r];
    let mut single_const = vec![None::<i64>; max_r];
    for inst in insts.iter() {
        for_each_read_reg(inst, |r| {
            let ri = r as usize;
            if ri < max_r {
                read_count[ri] = read_count[ri].saturating_add(1);
            }
        });
        if inst.op == MirOp::Mul as u16 && inst.lhs != inst.rhs {
            if (inst.lhs as usize) < max_r {
                mul_read_count[inst.lhs as usize] =
                    mul_read_count[inst.lhs as usize].saturating_add(1);
            }
            if (inst.rhs as usize) < max_r {
                mul_read_count[inst.rhs as usize] =
                    mul_read_count[inst.rhs as usize].saturating_add(1);
            }
        }
        if writes_dst(inst.op) && (inst.dst as usize) < max_r {
            let d = inst.dst as usize;
            def_count[d] = def_count[d].saturating_add(1);
            if def_count[d] == 1 && inst.op == MirOp::ConstI64 as u16 {
                single_const[d] = Some(inst.imm);
            } else {
                single_const[d] = None;
            }
        }
    }

    let mut cval = vec![None::<i64>; max_r];
    let mut shru31_def = vec![None::<usize>; max_r];
    for i in 0..insts.len() {
        let inst = insts[i];
        match inst.op {
            x if x == MirOp::Nop as u16 => continue,
            x if x == MirOp::Label as u16
                || x == MirOp::Jmp as u16
                || x == MirOp::BrIfZero as u16
                || x == MirOp::Call as u16
                || is_ret_op(x) =>
            {
                cval.fill(None);
                continue;
            }
            x if x == MirOp::ConstI64 as u16 => {
                if (inst.dst as usize) < max_r {
                    cval[inst.dst as usize] = Some(inst.imm);
                }
            }
            x if x == MirOp::ShrU as u16 => {
                let d = inst.dst as usize;
                let rhs_31 = (inst.rhs as usize) < max_r
                    && (cval[inst.rhs as usize] == Some(31)
                        || single_const[inst.rhs as usize] == Some(31));
                if d < max_r {
                    cval[d] = None;
                    if rhs_31
                        && def_count[d] == 1
                        && read_count[d] >= 1
                        && mul_read_count[d] == read_count[d]
                    {
                        shru31_def[d] = Some(i);
                    }
                }
            }
            _ => {
                if writes_dst(inst.op) && (inst.dst as usize) < max_r {
                    cval[inst.dst as usize] = None;
                }
            }
        }
    }

    // Disqualify any pair of candidate signbit masks multiplied together (`Mul(d1, d2)`):
    // converting both would turn `1 * 1 = 1` into `(-1) & (-1) = 0xFFFF_FFFF`.
    for inst in insts.iter() {
        if inst.op == MirOp::Mul as u16 && inst.lhs != inst.rhs {
            let l = inst.lhs as usize;
            let r = inst.rhs as usize;
            if l < max_r && r < max_r && shru31_def[l].is_some() && shru31_def[r].is_some() {
                shru31_def[l] = None;
                shru31_def[r] = None;
            }
        }
    }

    // Rewrite every qualifying single-def `ShrU(_, 31)` -> `Shr(_, 31)` and all its `Mul` consumers -> `BitAnd`.
    let mut converted = vec![false; max_r];
    for d in 0..max_r {
        if let Some(si) = shru31_def[d] {
            insts[si].op = MirOp::Shr as u16;
            converted[d] = true;
        }
    }
    if converted.iter().any(|&b| b) {
        for inst in insts.iter_mut() {
            if inst.op == MirOp::Mul as u16 && inst.lhs != inst.rhs {
                let l_hit = (inst.lhs as usize) < max_r && converted[inst.lhs as usize];
                let r_hit = (inst.rhs as usize) < max_r && converted[inst.rhs as usize];
                if l_hit ^ r_hit {
                    inst.op = MirOp::BitAnd as u16;
                }
            }
        }
    }
}

/// On 32-bit MCUs, fold `(x & 1) * y` (when every use of `b = x & 1` is `Mul(b, y)`)
/// into `((x << 31) >>s 31) & y` (`c.slli 31; c.srai 31; c.and` on RV32IMAC,
/// `lsls #31; asrs #31; ands` on Thumb-1/2), eliminating `mul` and `andi #1` / `movs #1`.
fn fold_mcu_lsb_mul(insts: &mut Vec<MirInst>, next_reg: &mut usize) {
    let max_r = max_reg_in(insts, 0).max(*next_reg);
    if max_r == 0 || insts.len() < 2 || *next_reg + 8 >= u16::MAX as usize {
        return;
    }
    let mut def_count = vec![0u32; max_r];
    let mut read_count = vec![0u32; max_r];
    let mut mul_read_count = vec![0u32; max_r];
    let mut single_const = vec![None::<i64>; max_r];
    for inst in insts.iter() {
        for_each_read_reg(inst, |r| {
            let ri = r as usize;
            if ri < max_r {
                read_count[ri] = read_count[ri].saturating_add(1);
            }
        });
        if inst.op == MirOp::Mul as u16 && inst.lhs != inst.rhs {
            if (inst.lhs as usize) < max_r {
                mul_read_count[inst.lhs as usize] =
                    mul_read_count[inst.lhs as usize].saturating_add(1);
            }
            if (inst.rhs as usize) < max_r {
                mul_read_count[inst.rhs as usize] =
                    mul_read_count[inst.rhs as usize].saturating_add(1);
            }
        }
        if writes_dst(inst.op) && (inst.dst as usize) < max_r {
            let d = inst.dst as usize;
            def_count[d] = def_count[d].saturating_add(1);
            if def_count[d] == 1 && inst.op == MirOp::ConstI64 as u16 {
                single_const[d] = Some(inst.imm);
            } else {
                single_const[d] = None;
            }
        }
    }

    let mut cval = vec![None::<i64>; max_r];
    let mut lsb_src: Vec<Option<(usize, u16)>> = vec![None; max_r];
    for i in 0..insts.len() {
        let inst = insts[i];
        match inst.op {
            x if x == MirOp::Nop as u16 => continue,
            x if x == MirOp::Label as u16
                || x == MirOp::Jmp as u16
                || x == MirOp::BrIfZero as u16
                || x == MirOp::Call as u16
                || is_ret_op(x) =>
            {
                cval.fill(None);
                continue;
            }
            x if x == MirOp::ConstI64 as u16 => {
                if (inst.dst as usize) < max_r {
                    cval[inst.dst as usize] = Some(inst.imm);
                }
            }
            x if x == MirOp::BitAnd as u16 => {
                let d = inst.dst as usize;
                let rhs_1 = (inst.rhs as usize) < max_r
                    && (cval[inst.rhs as usize] == Some(1)
                        || single_const[inst.rhs as usize] == Some(1));
                let lhs_1 = (inst.lhs as usize) < max_r
                    && (cval[inst.lhs as usize] == Some(1)
                        || single_const[inst.lhs as usize] == Some(1));
                if d < max_r {
                    cval[d] = None;
                    if def_count[d] == 1
                        && read_count[d] >= 1
                        && mul_read_count[d] == read_count[d]
                        && (rhs_1 ^ lhs_1)
                    {
                        let x_reg = if rhs_1 { inst.lhs } else { inst.rhs };
                        lsb_src[d] = Some((i, x_reg));
                    }
                }
            }
            _ => {
                if writes_dst(inst.op) && (inst.dst as usize) < max_r {
                    cval[inst.dst as usize] = None;
                }
            }
        }
    }

    // Disqualify any pair of candidate LSB masks multiplied together (`Mul(d1, d2)`):
    // converting both would turn `1 * 1 = 1` into `(-1) & (-1) = 0xFFFF_FFFF`.
    for inst in insts.iter() {
        if inst.op == MirOp::Mul as u16 && inst.lhs != inst.rhs {
            let l = inst.lhs as usize;
            let r = inst.rhs as usize;
            if l < max_r && r < max_r && lsb_src[l].is_some() && lsb_src[r].is_some() {
                lsb_src[l] = None;
                lsb_src[r] = None;
            }
        }
    }

    if !lsb_src.iter().any(|o| o.is_some()) {
        return;
    }

    let mut converted = vec![false; max_r];
    let mut replace_at: Vec<Option<(u16, u16)>> = vec![None; insts.len()];
    for d in 0..max_r {
        if let Some((idx, x_reg)) = lsb_src[d] {
            if *next_reg + 3 < u16::MAX as usize {
                replace_at[idx] = Some((d as u16, x_reg));
                converted[d] = true;
            }
        }
    }
    if !converted.iter().any(|&b| b) {
        return;
    }

    let mut rebuilt = Vec::with_capacity(insts.len() + 12);
    for (i, &inst) in insts.iter().enumerate() {
        if let Some((d_reg, x_reg)) = replace_at[i] {
            let c31_a = *next_reg as u16;
            *next_reg += 1;
            let tmp = *next_reg as u16;
            *next_reg += 1;
            let c31_b = *next_reg as u16;
            *next_reg += 1;
            rebuilt.push(MirInst::new(MirOp::ConstI64, c31_a, 0, 0, 31));
            rebuilt.push(MirInst::new(MirOp::Shl, tmp, x_reg, c31_a, 0));
            rebuilt.push(MirInst::new(MirOp::ConstI64, c31_b, 0, 0, 31));
            rebuilt.push(MirInst::new(MirOp::Shr, d_reg, tmp, c31_b, 0));
        } else if inst.op == MirOp::Mul as u16 && inst.lhs != inst.rhs {
            let l_hit = (inst.lhs as usize) < max_r && converted[inst.lhs as usize];
            let r_hit = (inst.rhs as usize) < max_r && converted[inst.rhs as usize];
            let mut ni = inst;
            if l_hit ^ r_hit {
                ni.op = MirOp::BitAnd as u16;
            }
            rebuilt.push(ni);
        } else {
            rebuilt.push(inst);
        }
    }
    *insts = rebuilt;
}

/// Split single-definition multi-use `ConstI64` values whose EVERY use can fold
/// directly into an MCU immediate operand (e.g. `1` shared by `lo >> 1` and
/// `hi >> 1` in 64-bit shifts) into dedicated single-use `ConstI64`s immediately
/// before each consumer. This unlocks immediate folding (`lsrs #1`, `srli 1`,
/// `andi`, `adds`) and frees a physical register, preventing Thumb-1 stack spills.
fn split_multi_use_foldable_consts_for_target(
    insts: &mut Vec<MirInst>,
    next_reg: &mut usize,
    target: FoldTarget,
) {
    insts.retain(|i| i.op != MirOp::Nop as u16);
    let max_r = max_reg_in(insts, 0).max(*next_reg);
    if max_r == 0 || insts.len() < 3 || *next_reg + 32 >= u16::MAX as usize {
        return;
    }

    let mut def_count = vec![0u32; max_r];
    let mut def_idx = vec![usize::MAX; max_r];
    let mut const_val = vec![None::<i64>; max_r];
    let mut read_count = vec![0u32; max_r];
    for (k, inst) in insts.iter().enumerate() {
        for_each_read_reg(inst, |r| {
            let ri = r as usize;
            if ri < max_r {
                read_count[ri] = read_count[ri].saturating_add(1);
            }
        });
        if writes_dst(inst.op) && (inst.dst as usize) < max_r {
            let d = inst.dst as usize;
            def_count[d] = def_count[d].saturating_add(1);
            def_idx[d] = k;
            if def_count[d] == 1 && inst.op == MirOp::ConstI64 as u16 {
                const_val[d] = Some(inst.imm);
            } else {
                const_val[d] = None;
            }
        }
    }

    let max_reads = if target == FoldTarget::X86_64 { 64 } else { 16 };
    // Check which multi-use constants have EVERY read at a foldable immediate operand slot.
    let mut all_foldable = vec![false; max_r];
    for r in 0..max_r {
        if def_count[r] == 1
            && read_count[r] >= 2
            && read_count[r] <= max_reads
            && const_val[r].is_some()
        {
            all_foldable[r] = true;
        }
    }
    if !all_foldable.iter().any(|&b| b) {
        return;
    }

    for inst in insts.iter() {
        let mut saw = [u16::MAX; 3];
        let mut nsaw = 0usize;
        for_each_read_reg(inst, |r| {
            if nsaw < 3 {
                saw[nsaw] = r;
                nsaw += 1;
            }
        });
        for &r in &saw[..nsaw] {
            let ri = r as usize;
            if ri >= max_r || !all_foldable[ri] {
                continue;
            }
            let val = const_val[ri].unwrap();
            let foldable_here = inst.lhs != inst.rhs
                && is_foldable_const_for_target(inst.op, val, target)
                && (inst.rhs == r || (inst.lhs == r && is_commutative(inst.op)));
            if !foldable_here {
                all_foldable[ri] = false;
            }
        }
    }

    if !all_foldable.iter().any(|&b| b) {
        return;
    }

    let mut drop_def = vec![false; insts.len()];
    for r in 0..max_r {
        if all_foldable[r] && def_idx[r] < insts.len() {
            drop_def[def_idx[r]] = true;
        }
    }

    let mut rebuilt = Vec::with_capacity(insts.len() + 16);
    for (k, &orig) in insts.iter().enumerate() {
        if drop_def[k] {
            continue;
        }
        let mut inst = orig;
        let l_split = (inst.lhs as usize) < max_r && all_foldable[inst.lhs as usize];
        let r_split = (inst.rhs as usize) < max_r && all_foldable[inst.rhs as usize];
        // Note: if both operands were foldable constants, `opt_local_pass` would have folded them;
        // guard safely by splitting only when one operand is a split constant.
        if (l_split ^ r_split) && *next_reg < u16::MAX as usize {
            let c_reg = if r_split { inst.rhs } else { inst.lhs };
            let val = const_val[c_reg as usize].unwrap();
            let fresh = *next_reg as u16;
            *next_reg += 1;
            if l_split {
                inst.lhs = inst.rhs;
                inst.rhs = fresh;
            } else {
                inst.rhs = fresh;
            }
            rebuilt.push(MirInst::new(MirOp::ConstI64, fresh, 0, 0, val));
        }
        rebuilt.push(inst);
    }
    *insts = rebuilt;
}

/// Sink pure single-def arithmetic/bit/shift instructions past the last read
/// of their `lhs` operand within the same basic block (before the first read of
/// `dst`), shortening live ranges so `reuse_dead_vregs` updates `lhs` in-place
/// (eliminating redundant `mov`/`push {r4}` on Thumb-1 and unlocking RVC ops).
fn sink_pure_def_past_last_read(insts: &mut Vec<MirInst>, next_reg: usize) {
    insts.retain(|i| i.op != MirOp::Nop as u16);
    let n = insts.len();
    if n < 3 {
        return;
    }
    let max_r = max_reg_in(insts, 0).max(next_reg);
    let mut def_count = vec![0u32; max_r];
    for inst in insts.iter() {
        if writes_dst(inst.op) && (inst.dst as usize) < max_r {
            def_count[inst.dst as usize] = def_count[inst.dst as usize].saturating_add(1);
        }
    }

    let is_bb_sep = |op: u16| -> bool {
        op == MirOp::Label as u16
            || op == MirOp::Jmp as u16
            || op == MirOp::BrIfZero as u16
            || op == MirOp::Call as u16
            || is_ret_op(op)
            || op == MirOp::Fence as u16
    };
    let is_sinkable = |op: u16| -> bool {
        is_pure_op(op)
            && op != MirOp::ConstI64 as u16
            && op != MirOp::Copy as u16
            && !is_param_op(op)
    };

    let mut bb_start = 0usize;
    while bb_start < n {
        if is_bb_sep(insts[bb_start].op) {
            bb_start += 1;
            continue;
        }
        let mut bb_end = bb_start;
        while bb_end < n && !is_bb_sep(insts[bb_end].op) {
            bb_end += 1;
        }

        let mut steps = 0usize;
        let mut i = bb_start;
        while i + 2 < bb_end && steps < 64 {
            let inst = insts[i];
            let t = inst.dst;
            let x = inst.lhs;
            let r = inst.rhs;
            let reads_r = {
                let mut cnt = 0usize;
                for_each_read_reg(&inst, |_| cnt += 1);
                cnt >= 2
            };
            if !is_sinkable(inst.op)
                || t == x
                || (reads_r && t == r)
                || (t as usize) >= max_r
                || def_count[t as usize] != 1
            {
                i += 1;
                continue;
            }
            let mut first_t = bb_end;
            for j in (i + 1)..bb_end {
                let mut uses_t = false;
                for_each_read_reg(&insts[j], |reg| {
                    if reg == t {
                        uses_t = true;
                    }
                });
                if uses_t {
                    first_t = j;
                    break;
                }
            }
            if first_t <= i + 1 || first_t >= bb_end {
                i += 1;
                continue;
            }
            let mut last_j = None;
            let mut safe = true;
            for j in (i + 1)..first_t {
                let mj = &insts[j];
                let mut reads_x = false;
                for_each_read_reg(mj, |reg| {
                    if reg == x {
                        reads_x = true;
                    }
                });
                if reads_x {
                    last_j = Some(j);
                }
                if writes_dst(mj.op) && (mj.dst == x || mj.dst == t || (reads_r && mj.dst == r)) {
                    safe = false;
                    break;
                }
            }
            if safe {
                if let Some(lj) = last_j {
                    insts[i..=lj].rotate_left(1);
                    steps += 1;
                    continue;
                }
            }
            i += 1;
        }
        bb_start = bb_end + 1;
    }
}

/// Universal branchless `abs`: rewrites single-block
/// `if x < 0 { x = -x }` (or `x <= 0`) into branchless
/// `m = x >> shift_amt; x = (x ^ m) - m` (zero branches, zero mispredicts).
fn fold_branchless_abs(insts: &mut Vec<MirInst>, next_reg: &mut usize, shift_amt: i64) {
    insts.retain(|i| i.op != MirOp::Nop as u16);
    if insts.len() < 4 || *next_reg + 8 >= u16::MAX as usize {
        return;
    }
    let max_r = max_reg_in(insts, 0).max(*next_reg);
    let mut def_count = vec![0u32; max_r];
    let mut read_count = vec![0u32; max_r];
    let mut sole_const = vec![None::<i64>; max_r];
    for inst in insts.iter() {
        for_each_read_reg(inst, |r| {
            let ri = r as usize;
            if ri < max_r {
                read_count[ri] = read_count[ri].saturating_add(1);
            }
        });
        if writes_dst(inst.op) && (inst.dst as usize) < max_r {
            let d = inst.dst as usize;
            def_count[d] = def_count[d].saturating_add(1);
            if def_count[d] == 1 && inst.op == MirOp::ConstI64 as u16 {
                sole_const[d] = Some(inst.imm);
            } else {
                sole_const[d] = None;
            }
        }
    }

    let mut rebuilt = Vec::with_capacity(insts.len() + 16);
    let n = insts.len();
    let mut i = 0usize;
    let mut changed = false;
    while i < n {
        // Match: [c = ConstI64(0)]? ; cmp = CmpLt/CmpLe(x, c) ; BrIfZero(cmp, L) ; Neg ; [Copy]? ; Label(L)
        let (_has_inline_zero, cmp_idx) = if i + 3 < n
            && insts[i].op == MirOp::ConstI64 as u16
            && insts[i].imm == 0
            && (insts[i + 1].op == MirOp::CmpLt as u16 || insts[i + 1].op == MirOp::CmpLe as u16)
            && insts[i + 1].rhs == insts[i].dst
            && (insts[i].dst as usize) < max_r
            && def_count[insts[i].dst as usize] == 1
            && read_count[insts[i].dst as usize] == 1
        {
            (true, i + 1)
        } else if i + 2 < n
            && (insts[i].op == MirOp::CmpLt as u16 || insts[i].op == MirOp::CmpLe as u16)
            && (insts[i].rhs as usize) < max_r
            && sole_const[insts[i].rhs as usize] == Some(0)
        {
            (false, i)
        } else {
            rebuilt.push(insts[i]);
            i += 1;
            continue;
        };

        let cmp = insts[cmp_idx];
        let x = cmp.lhs;
        let cmp_d = cmp.dst as usize;
        if cmp_d >= max_r
            || def_count[cmp_d] != 1
            || read_count[cmp_d] != 1
            || cmp_idx + 3 >= n
        {
            rebuilt.push(insts[i]);
            i += 1;
            continue;
        }
        let br = insts[cmp_idx + 1];
        if br.op != MirOp::BrIfZero as u16 || br.lhs != cmp.dst {
            rebuilt.push(insts[i]);
            i += 1;
            continue;
        }
        let lbl = br.imm;
        let neg = insts[cmp_idx + 2];
        let label_pos_opt = if neg.op == MirOp::Neg as u16
            && neg.lhs == x
            && neg.dst == x
            && insts[cmp_idx + 3].op == MirOp::Label as u16
            && insts[cmp_idx + 3].imm == lbl
        {
            Some(cmp_idx + 3)
        } else if cmp_idx + 4 < n
            && neg.op == MirOp::Neg as u16
            && neg.lhs == x
            && (neg.dst as usize) < max_r
            && def_count[neg.dst as usize] == 1
            && read_count[neg.dst as usize] == 1
            && insts[cmp_idx + 3].op == MirOp::Copy as u16
            && insts[cmp_idx + 3].dst == x
            && insts[cmp_idx + 3].lhs == neg.dst
            && insts[cmp_idx + 4].op == MirOp::Label as u16
            && insts[cmp_idx + 4].imm == lbl
        {
            Some(cmp_idx + 4)
        } else {
            None
        };

        if let Some(lpos) = label_pos_opt {
            if *next_reg + 3 < u16::MAX as usize {
                let r_sh = *next_reg as u16;
                let r_m = (*next_reg + 1) as u16;
                let r_t = (*next_reg + 2) as u16;
                *next_reg += 3;
                rebuilt.push(MirInst::new(MirOp::ConstI64, r_sh, 0, 0, shift_amt));
                rebuilt.push(MirInst::new(MirOp::Shr, r_m, x, r_sh, 0));
                rebuilt.push(MirInst::new(MirOp::BitXor, r_t, x, r_m, 0));
                rebuilt.push(MirInst::new(MirOp::Sub, x, r_t, r_m, 0));
                rebuilt.push(insts[lpos]); // Keep Label(L); simplify_cfg strips if unreferenced
                i = lpos + 1;
                changed = true;
                continue;
            }
        }
        rebuilt.push(insts[i]);
        i += 1;
    }
    if changed {
        *insts = rebuilt;
    }
}

/// Universal intra-block in-place state-update coalescing:
/// when a single-def temporary `t` (`def_count[t] == 1`) is defined at `i`,
/// only read in `(i, j]` inside the same straight-line basic block, and `j`
/// overwrites another vreg `v` that is neither read nor written in `(i, j)` and
/// not directly read at `j`, rewrite `t -> v` in `[i..=j]`.
/// Eliminates redundant temporaries in state-updating loops (dropping e.g.
/// Thumb-1 `crc64` from 9 -> 8 vregs so `leaf_low_mode` activates with 0 spills!).
fn coalesce_inplace_loop_updates(insts: &mut [MirInst], next_reg: usize) {
    let max_r = max_reg_in(insts, 0).max(next_reg);
    if max_r == 0 || insts.len() < 3 {
        return;
    }
    for _pass in 0..2 {
        let mut def_count = vec![0u32; max_r];
        let mut first_read = vec![usize::MAX; max_r];
        let mut last_read = vec![0usize; max_r];
        for (k, inst) in insts.iter().enumerate() {
            if inst.op == MirOp::Nop as u16 {
                continue;
            }
            for_each_read_reg(inst, |r| {
                let ri = r as usize;
                if ri < max_r {
                    if first_read[ri] == usize::MAX {
                        first_read[ri] = k;
                    }
                    last_read[ri] = k;
                }
            });
            if writes_dst(inst.op) && (inst.dst as usize) < max_r {
                def_count[inst.dst as usize] = def_count[inst.dst as usize].saturating_add(1);
            }
        }

        let n = insts.len();
        let mut changed = false;
        let mut bb_start = 0usize;
        while bb_start < n {
            let mut bb_end = bb_start;
            while bb_end < n {
                let op = insts[bb_end].op;
                if op == MirOp::Label as u16
                    || op == MirOp::Jmp as u16
                    || op == MirOp::BrIfZero as u16
                    || op == MirOp::Call as u16
                    || is_ret_op(op)
                {
                    break;
                }
                bb_end += 1;
            }

            // Try to coalesce single-def `t` at `i` into target `v` overwritten at `j` (`i < j`).
            let mut i = bb_start;
            while i < bb_end {
                let di = insts[i];
                let ok_i = writes_dst(di.op)
                    && !is_param_op(di.op)
                    && di.op != MirOp::ConstI64 as u16
                    && !is_cmp_op(di.op)
                    && (di.op < 53 || di.op == 62);
                if !ok_i {
                    i += 1;
                    continue;
                }
                let t = di.dst;
                let ti = t as usize;
                if ti >= max_r
                    || def_count[ti] != 1
                    || first_read[ti] == usize::MAX
                    || first_read[ti] <= i
                    || last_read[ti] >= bb_end
                {
                    i += 1;
                    continue;
                }
                let j = last_read[ti];
                let dj = insts[j];
                if !writes_dst(dj.op)
                    || is_param_op(dj.op)
                    || !(dj.op < 53 || dj.op == 62)
                    || dj.dst == t
                {
                    i += 1;
                    continue;
                }
                let v = dj.dst;
                // Only worthwhile when `v` is actually read at `i` (classic in-place update
                // `t = v >> 1; ...; v = t ^ mask`).
                let mut i_reads_v = false;
                for_each_read_reg(&di, |r| {
                    if r == v {
                        i_reads_v = true;
                    }
                });
                if !i_reads_v {
                    i += 1;
                    continue;
                }
                // Check `v` is never written in (i, j) and never read in (i, j].
                let mut v_conflict = false;
                for k in (i + 1)..=j {
                    let inst = &insts[k];
                    for_each_read_reg(inst, |r| {
                        if r == v {
                            v_conflict = true;
                        }
                    });
                    if k < j && writes_dst(inst.op) && inst.dst == v {
                        v_conflict = true;
                    }
                    if v_conflict {
                        break;
                    }
                }
                if !v_conflict {
                    insts[i].dst = v;
                    for k in (i + 1)..=j {
                        remap_read_regs(&mut insts[k], |r| if r == t { v } else { r });
                    }
                    def_count[ti] = 0;
                    first_read[ti] = usize::MAX;
                    last_read[ti] = 0;
                    changed = true;
                    break; // Recompute read/def spans cleanly on next pass
                }
                i += 1;
            }
            if changed {
                break;
            }
            bb_start = bb_end + 1;
        }
        if !changed {
            break;
        }
    }
}

/// Sink single-def, single-use foldable `ConstI64` instructions within the same
/// basic block to immediately before their sole consumer (swapping commutative
/// operands if needed) so MCU immediate-folding peepholes always trigger.
fn sink_single_use_consts_for_target(
    insts: &mut Vec<MirInst>,
    next_reg: usize,
    target: FoldTarget,
) {
    insts.retain(|i| i.op != MirOp::Nop as u16);
    let max_r = max_reg_in(insts, 0).max(next_reg);
    if max_r == 0 || insts.len() < 3 {
        return;
    }
    let mut def_count = vec![0u32; max_r];
    let mut read_count = vec![0u32; max_r];
    let mut last_read = vec![usize::MAX; max_r];
    for (k, inst) in insts.iter().enumerate() {
        for_each_read_reg(inst, |r| {
            let ri = r as usize;
            if ri < max_r {
                read_count[ri] = read_count[ri].saturating_add(1);
                last_read[ri] = k;
            }
        });
        if writes_dst(inst.op) && (inst.dst as usize) < max_r {
            let d = inst.dst as usize;
            def_count[d] = def_count[d].saturating_add(1);
        }
    }

    let n = insts.len();
    let mut moved = vec![false; n];
    let mut insert_before: Vec<Vec<MirInst>> = vec![Vec::new(); n];
    let mut block_start = 0usize;
    for i in 0..n {
        let inst = insts[i];
        if inst.op == MirOp::Label as u16 {
            block_start = i + 1;
            continue;
        }
        if inst.op == MirOp::Jmp as u16
            || inst.op == MirOp::BrIfZero as u16
            || is_ret_op(inst.op)
        {
            block_start = i + 1;
            continue;
        }
        if inst.op != MirOp::ConstI64 as u16 {
            continue;
        }
        let c = inst.dst as usize;
        if c >= max_r || def_count[c] != 1 || read_count[c] != 1 {
            continue;
        }
        let j = last_read[c];
        if j <= i + 1 || j >= n {
            continue;
        }
        // Ensure consumer is in the same basic block with no label/branch between i and j.
        let mut same_bb = i >= block_start;
        if same_bb {
            for k in (i + 1)..j {
                let op = insts[k].op;
                if op == MirOp::Label as u16
                    || op == MirOp::Jmp as u16
                    || op == MirOp::BrIfZero as u16
                    || is_ret_op(op)
                {
                    same_bb = false;
                    break;
                }
            }
        }
        if !same_bb {
            continue;
        }
        let consumer = insts[j];
        if !is_foldable_const_for_target(consumer.op, inst.imm, target) {
            continue;
        }
        if consumer.lhs == inst.dst && consumer.rhs != inst.dst && is_commutative(consumer.op) {
            insts[j].lhs = consumer.rhs;
            insts[j].rhs = inst.dst;
        }
        if insts[j].rhs == inst.dst && insts[j].lhs != inst.dst {
            moved[i] = true;
            insert_before[j].push(inst);
        }
    }

    if moved.iter().any(|&m| m) {
        let mut rebuilt = Vec::with_capacity(n);
        for (k, &inst) in insts.iter().enumerate() {
            if !insert_before[k].is_empty() {
                rebuilt.extend_from_slice(&insert_before[k]);
            }
            if !moved[k] {
                rebuilt.push(inst);
            }
        }
        *insts = rebuilt;
    }
}

/// Loop-safe greedy linear-scan live-range coloring that reuses dead virtual
/// register slots while pinning only genuinely foldable `ConstI64` and fusable
/// `Cmp* + BrIfZero` single-use temps so MCU `leaf_rvc_mode` / `leaf_low_mode`
/// stay active without pushing callee-saved registers or spilling to stack.
fn reuse_dead_vregs_for_target(
    func_insts: &mut Vec<MirInst>,
    next_reg: &mut usize,
    target: FoldTarget,
) {
    func_insts.retain(|i| i.op != MirOp::Nop as u16);
    if func_insts.is_empty() {
        *next_reg = 0;
        return;
    }
    let max_r = max_reg_in(func_insts, 0).max(*next_reg);
    if max_r == 0 || max_r >= u16::MAX as usize {
        return;
    }

    let mut def_count = vec![0u32; max_r];
    let mut read_count = vec![0u32; max_r];
    let mut first_def = vec![usize::MAX; max_r];
    let mut live_start = vec![usize::MAX; max_r];
    let mut live_end = vec![0usize; max_r];

    let mut label_idx = [usize::MAX; MAX_LABELS];
    for (k, inst) in func_insts.iter().enumerate() {
        if inst.op == MirOp::Label as u16 && (0..MAX_LABELS as i64).contains(&inst.imm) {
            label_idx[inst.imm as usize] = k;
        }
        for_each_read_reg(inst, |r| {
            let idx = r as usize;
            if idx < max_r {
                read_count[idx] = read_count[idx].saturating_add(1);
                if live_start[idx] == usize::MAX {
                    live_start[idx] = k;
                }
                live_end[idx] = k;
            }
        });
        if writes_dst(inst.op) {
            let idx = inst.dst as usize;
            if idx < max_r {
                def_count[idx] = def_count[idx].saturating_add(1);
                if first_def[idx] == usize::MAX {
                    first_def[idx] = k;
                }
                if is_param_op(inst.op) {
                    // Entry incoming ABI registers are live from instruction 0.
                    live_start[idx] = 0;
                } else if live_start[idx] == usize::MAX {
                    live_start[idx] = k;
                }
                live_end[idx] = k;
            }
        }
    }

    // Collect every backward edge (target_label_idx, jump_idx).
    let mut loops: Vec<(usize, usize)> = Vec::new();
    for (k, inst) in func_insts.iter().enumerate() {
        if (inst.op == MirOp::Jmp as u16 || inst.op == MirOp::BrIfZero as u16)
            && (0..MAX_LABELS as i64).contains(&inst.imm)
        {
            let tgt = label_idx[inst.imm as usize];
            if tgt != usize::MAX && tgt < k {
                loops.push((tgt, k));
            }
        }
    }

    // Fixed-point loop liveness extension (handles nested loops & loop-carried values).
    if !loops.is_empty() {
        let mut seen_def_gen = vec![0u32; max_r];
        let mut rbd_gen = vec![0u32; max_r];
        let mut epoch = 0u32;
        let mut converged = false;
        for _ in 0..32 {
            let mut changed = false;
            for &(s, e) in &loops {
                epoch = epoch.wrapping_add(1);
                if epoch == 0 {
                    seen_def_gen.fill(0);
                    rbd_gen.fill(0);
                    epoch = 1;
                }
                for k in s..=e {
                    let inst = &func_insts[k];
                    for_each_read_reg(inst, |r| {
                        let idx = r as usize;
                        if idx < max_r && seen_def_gen[idx] != epoch {
                            rbd_gen[idx] = epoch;
                        }
                    });
                    if writes_dst(inst.op) {
                        let idx = inst.dst as usize;
                        if idx < max_r {
                            seen_def_gen[idx] = epoch;
                        }
                    }
                }
                for r in 0..max_r {
                    if live_start[r] == usize::MAX {
                        continue;
                    }
                    let crosses_entry = live_start[r] < s && live_end[r] >= s;
                    let loop_carried = rbd_gen[r] == epoch;
                    if crosses_entry || loop_carried {
                        if live_start[r] > s {
                            live_start[r] = s;
                            changed = true;
                        }
                        if live_end[r] < e {
                            live_end[r] = e;
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                converged = true;
                break;
            }
        }
        if !converged {
            return;
        }
    }

    // Pin single-use temps that actually fold into k+1 (ConstI64) or fuse with BrIfZero (Cmp*).
    let mut pinned = vec![false; max_r];
    for r in 0..max_r {
        if def_count[r] != 1 || read_count[r] != 1 {
            continue;
        }
        let k = first_def[r];
        if k == usize::MAX || k + 1 >= func_insts.len() {
            continue;
        }
        let def_op = func_insts[k].op;
        let nxt = &func_insts[k + 1];
        if def_op == MirOp::ConstI64 as u16 {
            if nxt.rhs as usize == r
                && nxt.lhs as usize != r
                && is_foldable_const_for_target(nxt.op, func_insts[k].imm, target)
            {
                pinned[r] = true;
            }
        } else if is_cmp_op(def_op)
            && nxt.op == MirOp::BrIfZero as u16
            && nxt.lhs as usize == r
        {
            pinned[r] = true;
        }
    }

    // Detect single shared return vreg so we can hint color 0 (a0 / r0, zero trailing mv!).
    let mut ret_reg: Option<usize> = None;
    let mut multi_ret = false;
    for inst in func_insts.iter() {
        if inst.op == MirOp::Ret as u16 {
            let rv = inst.lhs as usize;
            match ret_reg {
                None => ret_reg = Some(rv),
                Some(prev) if prev == rv => {}
                Some(_) => {
                    multi_ret = true;
                    break;
                }
            }
        }
    }
    if multi_ret {
        ret_reg = None;
    }

    // Greedy linear-scan coloring over non-pinned live ranges [live_start, live_end).
    let mut order: Vec<usize> = (0..max_r)
        .filter(|&r| live_start[r] != usize::MAX && !pinned[r])
        .collect();
    order.sort_by_key(|&r| (live_start[r], r));

    let mut color = vec![u16::MAX; max_r];
    let mut slot_end: Vec<usize> = Vec::new();
    let mut next_color: usize = 0;

    for r in order {
        let s = live_start[r];
        let e = live_end[r].max(s + 1);
        let mut chosen: Option<usize> = None;

        // Prefer color 0 (a0 / r0) for the shared return register if free.
        if ret_reg == Some(r) && !slot_end.is_empty() && slot_end[0] <= s {
            chosen = Some(0);
        }

        // Prefer reusing `lhs`'s color (or commutative `rhs`'s color) if it dies at this def.
        if chosen.is_none() && first_def[r] == s {
            let inst = &func_insts[s];
            let reads_lhs = !is_param_op(inst.op)
                && inst.op != MirOp::ConstI64 as u16
                && inst.op != MirOp::Call as u16;
            if reads_lhs {
                let lhs = inst.lhs as usize;
                if lhs < max_r && !pinned[lhs] && live_end[lhs] == s && color[lhs] != u16::MAX {
                    let c = color[lhs] as usize;
                    if slot_end[c] <= s {
                        chosen = Some(c);
                    }
                }
                if chosen.is_none() && is_commutative(inst.op) {
                    let rhs = inst.rhs as usize;
                    if rhs < max_r && !pinned[rhs] && live_end[rhs] == s && color[rhs] != u16::MAX {
                        let c = color[rhs] as usize;
                        if slot_end[c] <= s {
                            chosen = Some(c);
                        }
                    }
                }
            }
        }

        if chosen.is_none() {
            for (c, &se) in slot_end.iter().enumerate() {
                if se <= s {
                    chosen = Some(c);
                    break;
                }
            }
        }

        let c = match chosen {
            Some(c) => {
                slot_end[c] = e;
                c
            }
            None => {
                let c = next_color;
                next_color += 1;
                slot_end.push(e);
                c
            }
        };
        color[r] = c as u16;
    }

    // Give each pinned single-use temp a dedicated unshared slot.
    for r in 0..max_r {
        if live_start[r] != usize::MAX && pinned[r] {
            color[r] = next_color as u16;
            next_color += 1;
        }
    }

    if next_color >= u16::MAX as usize {
        return;
    }

    for inst in func_insts.iter_mut() {
        remap_read_regs(inst, |r| {
            let idx = r as usize;
            if idx < max_r && color[idx] != u16::MAX { color[idx] } else { r }
        });
        if writes_dst(inst.op) {
            let idx = inst.dst as usize;
            if idx < max_r && color[idx] != u16::MAX {
                inst.dst = color[idx];
            }
        }
    }
    *next_reg = next_color;
}

/// Remap sparse virtual register IDs left behind by DCE/inlining/strength-reduction
/// into dense `0..next_id` slots so MCU backends (64-vreg GPU kernels) keep full
/// register-allocation and byte-exact GPU<->CPU parity.
fn compact_vregs(func_insts: &mut [MirInst], next_reg: &mut usize) {
    let max_r = max_reg_in(func_insts, 0).max(*next_reg);
    if max_r >= u16::MAX as usize {
        return;
    }
    let mut map = vec![u16::MAX; max_r];
    let mut next_id: u16 = 0;

    let mut get_or_alloc = |r: u16| -> u16 {
        let idx = r as usize;
        if idx >= map.len() {
            return r;
        }
        if map[idx] == u16::MAX {
            map[idx] = next_id;
            next_id = next_id.saturating_add(1);
        }
        map[idx]
    };

    for inst in func_insts.iter_mut() {
        if inst.op == MirOp::Nop as u16 {
            continue;
        }
        remap_read_regs(inst, |r| get_or_alloc(r));
        if writes_dst(inst.op) {
            inst.dst = get_or_alloc(inst.dst);
        }
    }

    *next_reg = next_id as usize;
}
