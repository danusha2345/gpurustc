//! x86-64 machine-code emitter (Win64 & System V ABI), COFF/ELF64 object
//! writers, and in-memory JIT executor.
//!
//! The `emit_function_x86_64` instruction stream matches `k_mir_to_x86_64` in
//! `cuda/gpurustc_kernels.cu` byte-for-byte so GPU-compiled functions can be
//! cross-checked directly against this CPU oracle.

use gpurustc_ir::{CodegenFuncMeta, CodegenResult, MirFuncHeader, MirInst, MirModule, MirOp, TargetAbi};

/// Maximum label count per function (matches CUDA kernel).
pub const MAX_LABELS: usize = 64;
/// Maximum jump fixups per function (matches CUDA kernel).
pub const MAX_FIXUPS: usize = 128;

#[inline]
fn slot_disp(reg: u16) -> i32 {
    -((reg as i32 + 1) * 8)
}

#[inline]
fn emit_load_rax(buf: &mut Vec<u8>, reg: u16) {
    // mov rax, [rbp + disp32]  => 48 8B 85 disp32
    buf.extend_from_slice(&[0x48, 0x8B, 0x85]);
    buf.extend_from_slice(&slot_disp(reg).to_le_bytes());
}

#[inline]
fn emit_load_rcx(buf: &mut Vec<u8>, reg: u16) {
    // mov rcx, [rbp + disp32]  => 48 8B 8D disp32
    buf.extend_from_slice(&[0x48, 0x8B, 0x8D]);
    buf.extend_from_slice(&slot_disp(reg).to_le_bytes());
}

#[inline]
fn emit_store_rax(buf: &mut Vec<u8>, reg: u16) {
    // mov [rbp + disp32], rax  => 48 89 85 disp32
    buf.extend_from_slice(&[0x48, 0x89, 0x85]);
    buf.extend_from_slice(&slot_disp(reg).to_le_bytes());
}

/// Emit real x86-64 machine code for a single flat MIR function.
pub fn emit_function_x86_64(func: &MirFuncHeader, insts: &[MirInst], abi: TargetAbi) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(insts.len() * 24 + 64);
    let frame_bytes: i32 = (((func.reg_count as i32 + 1) * 8 + 15) & !15).max(16);

    // Prologue: push rbp; mov rbp, rsp; sub rsp, frame_bytes
    out.extend_from_slice(&[0x55, 0x48, 0x89, 0xE5, 0x48, 0x81, 0xEC]);
    out.extend_from_slice(&frame_bytes.to_le_bytes());

    let mut label_pos = [0usize; MAX_LABELS];
    let mut fixups: Vec<(usize, usize)> = Vec::new(); // (patch_offset, label_id)

    for inst in insts {
        match inst.op {
            x if x == MirOp::Nop as u16 => {}
            x if x == MirOp::Param as u16 => {
                let idx = inst.imm;
                // Move ABI arg register into rax, then store to slot(dst)
                match (abi, idx) {
                    (TargetAbi::Win64, 0) => out.extend_from_slice(&[0x48, 0x89, 0xC8]), // mov rax, rcx
                    (TargetAbi::Win64, 1) => out.extend_from_slice(&[0x48, 0x89, 0xD0]), // mov rax, rdx
                    (TargetAbi::Win64, 2) => out.extend_from_slice(&[0x4C, 0x89, 0xC0]), // mov rax, r8
                    (TargetAbi::Win64, 3) => out.extend_from_slice(&[0x4C, 0x89, 0xC8]), // mov rax, r9
                    (TargetAbi::SysV, 0)  => out.extend_from_slice(&[0x48, 0x89, 0xF8]), // mov rax, rdi
                    (TargetAbi::SysV, 1)  => out.extend_from_slice(&[0x48, 0x89, 0xF0]), // mov rax, rsi
                    (TargetAbi::SysV, 2)  => out.extend_from_slice(&[0x48, 0x89, 0xD0]), // mov rax, rdx
                    (TargetAbi::SysV, 3)  => out.extend_from_slice(&[0x48, 0x89, 0xC8]), // mov rax, rcx
                    _ => return Err(format!("param index {idx} exceeds 4 register args in MVP")),
                }
                emit_store_rax(&mut out, inst.dst);
            }
            x if x == MirOp::ConstI64 as u16 => {
                // movabs rax, imm64 => 48 B8 imm64
                out.extend_from_slice(&[0x48, 0xB8]);
                out.extend_from_slice(&inst.imm.to_le_bytes());
                emit_store_rax(&mut out, inst.dst);
            }
            x if x == MirOp::Copy as u16 => {
                emit_load_rax(&mut out, inst.lhs);
                emit_store_rax(&mut out, inst.dst);
            }
            x if x == MirOp::Add as u16 => {
                emit_load_rax(&mut out, inst.lhs);
                emit_load_rcx(&mut out, inst.rhs);
                out.extend_from_slice(&[0x48, 0x01, 0xC8]); // add rax, rcx
                emit_store_rax(&mut out, inst.dst);
            }
            x if x == MirOp::Sub as u16 => {
                emit_load_rax(&mut out, inst.lhs);
                emit_load_rcx(&mut out, inst.rhs);
                out.extend_from_slice(&[0x48, 0x29, 0xC8]); // sub rax, rcx
                emit_store_rax(&mut out, inst.dst);
            }
            x if x == MirOp::Mul as u16 => {
                emit_load_rax(&mut out, inst.lhs);
                emit_load_rcx(&mut out, inst.rhs);
                out.extend_from_slice(&[0x48, 0x0F, 0xAF, 0xC1]); // imul rax, rcx
                emit_store_rax(&mut out, inst.dst);
            }
            x if x == MirOp::Div as u16 => {
                emit_load_rax(&mut out, inst.lhs);
                emit_load_rcx(&mut out, inst.rhs);
                out.extend_from_slice(&[0x48, 0x99, 0x48, 0xF7, 0xF9]); // cqo; idiv rcx
                emit_store_rax(&mut out, inst.dst);
            }
            x if x == MirOp::Rem as u16 => {
                emit_load_rax(&mut out, inst.lhs);
                emit_load_rcx(&mut out, inst.rhs);
                out.extend_from_slice(&[0x48, 0x99, 0x48, 0xF7, 0xF9, 0x48, 0x89, 0xD0]); // cqo; idiv rcx; mov rax, rdx
                emit_store_rax(&mut out, inst.dst);
            }
            x if x == MirOp::BitAnd as u16 => {
                emit_load_rax(&mut out, inst.lhs);
                emit_load_rcx(&mut out, inst.rhs);
                out.extend_from_slice(&[0x48, 0x21, 0xC8]); // and rax, rcx
                emit_store_rax(&mut out, inst.dst);
            }
            x if x == MirOp::BitOr as u16 => {
                emit_load_rax(&mut out, inst.lhs);
                emit_load_rcx(&mut out, inst.rhs);
                out.extend_from_slice(&[0x48, 0x09, 0xC8]); // or rax, rcx
                emit_store_rax(&mut out, inst.dst);
            }
            x if x == MirOp::BitXor as u16 => {
                emit_load_rax(&mut out, inst.lhs);
                emit_load_rcx(&mut out, inst.rhs);
                out.extend_from_slice(&[0x48, 0x31, 0xC8]); // xor rax, rcx
                emit_store_rax(&mut out, inst.dst);
            }
            x if x == MirOp::Shl as u16 => {
                emit_load_rax(&mut out, inst.lhs);
                emit_load_rcx(&mut out, inst.rhs);
                out.extend_from_slice(&[0x48, 0xD3, 0xE0]); // shl rax, cl
                emit_store_rax(&mut out, inst.dst);
            }
            x if x == MirOp::Shr as u16 => {
                emit_load_rax(&mut out, inst.lhs);
                emit_load_rcx(&mut out, inst.rhs);
                out.extend_from_slice(&[0x48, 0xD3, 0xF8]); // sar rax, cl
                emit_store_rax(&mut out, inst.dst);
            }
            x if x == MirOp::Neg as u16 => {
                emit_load_rax(&mut out, inst.lhs);
                out.extend_from_slice(&[0x48, 0xF7, 0xD8]); // neg rax
                emit_store_rax(&mut out, inst.dst);
            }
            x if x >= MirOp::CmpEq as u16 && x <= MirOp::CmpGe as u16 => {
                emit_load_rax(&mut out, inst.lhs);
                emit_load_rcx(&mut out, inst.rhs);
                // cmp rax, rcx => 48 39 C8; setcc al => 0F 9x C0; movzx rax, al => 48 0F B6 C0
                let setcc: u8 = match x {
                    o if o == MirOp::CmpEq as u16 => 0x94,
                    o if o == MirOp::CmpNe as u16 => 0x95,
                    o if o == MirOp::CmpLt as u16 => 0x9C,
                    o if o == MirOp::CmpLe as u16 => 0x9E,
                    o if o == MirOp::CmpGt as u16 => 0x9F,
                    _ => 0x9D, // CmpGe
                };
                out.extend_from_slice(&[0x48, 0x39, 0xC8, 0x0F, setcc, 0xC0, 0x48, 0x0F, 0xB6, 0xC0]);
                emit_store_rax(&mut out, inst.dst);
            }
            x if x == MirOp::Label as u16 => {
                let id = inst.imm as usize;
                if id >= MAX_LABELS { return Err("too many labels".into()); }
                label_pos[id] = out.len();
            }
            x if x == MirOp::Jmp as u16 => {
                let id = inst.imm as usize;
                out.push(0xE9); // jmp rel32
                let patch = out.len();
                out.extend_from_slice(&[0, 0, 0, 0]);
                fixups.push((patch, id));
            }
            x if x == MirOp::BrIfZero as u16 => {
                let id = inst.imm as usize;
                emit_load_rax(&mut out, inst.lhs);
                out.extend_from_slice(&[0x48, 0x85, 0xC0, 0x0F, 0x84]); // test rax, rax; je rel32
                let patch = out.len();
                out.extend_from_slice(&[0, 0, 0, 0]);
                fixups.push((patch, id));
            }
            x if x == MirOp::Ret as u16 => {
                emit_load_rax(&mut out, inst.lhs);
                // mov rsp, rbp; pop rbp; ret => 48 89 EC 5D C3
                out.extend_from_slice(&[0x48, 0x89, 0xEC, 0x5D, 0xC3]);
            }
            other => return Err(format!("unsupported MirOp {other}")),
        }
    }

    for (patch, lbl) in fixups {
        let target = label_pos[lbl] as i64;
        let next_ip = (patch + 4) as i64;
        let rel = (target - next_ip) as i32;
        out[patch..patch + 4].copy_from_slice(&rel.to_le_bytes());
    }

    Ok(out)
}

/// Compile every function in a `MirModule` on the CPU oracle.
pub fn codegen_module_cpu(module: &MirModule, abi: TargetAbi) -> Result<CodegenResult, String> {
    let mut code = Vec::new();
    let mut metas = Vec::with_capacity(module.funcs.len());
    for f in &module.funcs {
        // Align each function to 16 bytes
        while (code.len() & 15) != 0 { code.push(0xCC); }
        let start = code.len() as u32;
        let slice = &module.insts[f.inst_offset as usize..(f.inst_offset + f.inst_count) as usize];
        let bytes = emit_function_x86_64(f, slice, abi)?;
        let len = bytes.len() as u32;
        code.extend_from_slice(&bytes);
        metas.push(CodegenFuncMeta { code_offset: start, code_len: len, status: 0, reserved: 0 });
    }
    Ok(CodegenResult { abi, func_names: module.func_names.clone(), metas, code })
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

/// Execute a compiled x86-64 function directly in memory (Windows x64 JIT).
#[cfg(windows)]
pub fn jit_exec_i64(res: &CodegenResult, fn_name: &str, args: &[i64]) -> Result<i64, String> {
    unsafe extern "system" {
        fn VirtualAlloc(addr: *mut u8, size: usize, fl_alloc: u32, fl_prot: u32) -> *mut u8;
        fn VirtualFree(addr: *mut u8, size: usize, fl_free: u32) -> i32;
    }
    const MEM_COMMIT_RESERVE: u32 = 0x3000;
    const PAGE_EXECUTE_READWRITE: u32 = 0x40;
    const MEM_RELEASE: u32 = 0x8000;

    let idx = res.func_names.iter().position(|n| n == fn_name)
        .ok_or_else(|| format!("function '{fn_name}' not found"))?;
    let meta = res.metas[idx];
    if meta.status != 0 {
        return Err(format!("function '{fn_name}' failed codegen with status {}", meta.status));
    }
    let bytes = &res.code[meta.code_offset as usize..(meta.code_offset + meta.code_len) as usize];
    let alloc_sz = bytes.len().max(4096);
    unsafe {
        let mem = VirtualAlloc(core::ptr::null_mut(), alloc_sz, MEM_COMMIT_RESERVE, PAGE_EXECUTE_READWRITE);
        if mem.is_null() {
            return Err("VirtualAlloc failed".into());
        }
        core::ptr::copy_nonoverlapping(bytes.as_ptr(), mem, bytes.len());
        let f: extern "C" fn(i64, i64, i64, i64) -> i64 = core::mem::transmute(mem);
        let a0 = *args.first().unwrap_or(&0);
        let a1 = *args.get(1).unwrap_or(&0);
        let a2 = *args.get(2).unwrap_or(&0);
        let a3 = *args.get(3).unwrap_or(&0);
        let ret = f(a0, a1, a2, a3);
        VirtualFree(mem, 0, MEM_RELEASE);
        Ok(ret)
    }
}

#[cfg(test)]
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
        m.funcs.push(MirFuncHeader { inst_offset: 0, inst_count: insts.len() as u32, param_count: 1, reg_count: 7, flags: 0 });
        m.insts = insts;

        let res = codegen_module_cpu(&m, TargetAbi::host_default()).unwrap();
        let coff = write_coff_x64(&res);
        assert_eq!(&coff[0..2], &0x8664u16.to_le_bytes());

        #[cfg(windows)]
        {
            assert_eq!(jit_exec_i64(&res, "fib", &[0]).unwrap(), 0);
            assert_eq!(jit_exec_i64(&res, "fib", &[10]).unwrap(), 55);
            assert_eq!(jit_exec_i64(&res, "fib", &[20]).unwrap(), 6765);
        }
    }
}
