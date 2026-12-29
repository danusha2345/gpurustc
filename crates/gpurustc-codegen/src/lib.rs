//! x86-64 machine-code emitter (Win64 & System V ABI), COFF/ELF64 object
//! writers, and in-memory JIT executor.
//!
//! The `emit_function_x86_64` instruction stream matches `k_mir_to_x86_64` in
//! `cuda/gpurustc_kernels.cu` byte-for-byte so GPU-compiled functions can be
//! cross-checked directly against this CPU oracle.

use gpurustc_ir::{
    CallReloc, CodegenFuncMeta, CodegenResult, MirFuncHeader, MirInst, MirModule, MirOp, TargetAbi,
};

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

/// Emit real x86-64 machine code for a single flat MIR function, returning both
/// the emitted bytes and any intra-module `CallReloc` sites (relative to offset 0).
pub fn emit_function_x86_64_with_relocs(
    func: &MirFuncHeader,
    insts: &[MirInst],
    abi: TargetAbi,
) -> Result<(Vec<u8>, Vec<CallReloc>), String> {
    let mut out = Vec::with_capacity(insts.len() * 24 + 64);
    let frame_bytes: i32 = (((func.reg_count as i32 + 1) * 8 + 15) & !15).max(16);

    // Prologue: push rbp; mov rbp, rsp; sub rsp, frame_bytes
    out.extend_from_slice(&[0x55, 0x48, 0x89, 0xE5, 0x48, 0x81, 0xEC]);
    out.extend_from_slice(&frame_bytes.to_le_bytes());

    let mut label_pos = [0usize; MAX_LABELS];
    let mut fixups: Vec<(usize, usize)> = Vec::new(); // (patch_offset, label_id)
    let mut call_relocs: Vec<CallReloc> = Vec::new();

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
            x if x == MirOp::Arg as u16 => {
                let idx = inst.imm;
                let prefix: [u8; 3] = match (abi, idx) {
                    (TargetAbi::Win64, 0) => [0x48, 0x8B, 0x8D], // mov rcx, [rbp + disp32]
                    (TargetAbi::Win64, 1) => [0x48, 0x8B, 0x95], // mov rdx, [rbp + disp32]
                    (TargetAbi::Win64, 2) => [0x4C, 0x8B, 0x85], // mov r8,  [rbp + disp32]
                    (TargetAbi::Win64, 3) => [0x4C, 0x8B, 0x8D], // mov r9,  [rbp + disp32]
                    (TargetAbi::SysV, 0)  => [0x48, 0x8B, 0xBD], // mov rdi, [rbp + disp32]
                    (TargetAbi::SysV, 1)  => [0x48, 0x8B, 0xB5], // mov rsi, [rbp + disp32]
                    (TargetAbi::SysV, 2)  => [0x48, 0x8B, 0x95], // mov rdx, [rbp + disp32]
                    (TargetAbi::SysV, 3)  => [0x48, 0x8B, 0x8D], // mov rcx, [rbp + disp32]
                    _ => return Err(format!("arg index {idx} exceeds 4 register args")),
                };
                out.extend_from_slice(&prefix);
                out.extend_from_slice(&slot_disp(inst.lhs).to_le_bytes());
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
                emit_store_rax(&mut out, inst.dst);
            }
            x if x == MirOp::Load64 as u16 => {
                emit_load_rax(&mut out, inst.lhs);
                emit_load_rcx(&mut out, inst.rhs);
                out.extend_from_slice(&[0x48, 0x8B, 0x04, 0xC8]); // mov rax, [rax + rcx*8]
                emit_store_rax(&mut out, inst.dst);
            }
            x if x == MirOp::Store64 as u16 => {
                emit_load_rax(&mut out, inst.lhs);
                emit_load_rcx(&mut out, inst.rhs);
                out.extend_from_slice(&[0x48, 0x8D, 0x04, 0xC8]); // lea rax, [rax + rcx*8]
                emit_load_rcx(&mut out, inst.dst);
                out.extend_from_slice(&[0x48, 0x89, 0x08]); // mov [rax], rcx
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
                if id >= MAX_LABELS {
                    return Err("too many labels".into());
                }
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
/// intra-module `call rel32` fixups.
pub fn codegen_module_cpu(module: &MirModule, abi: TargetAbi) -> Result<CodegenResult, String> {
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
    out.extend_from_slice(&62u16.to_le_bytes());      // e_machine = EM_X86_64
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

        #[cfg(windows)]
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
        #[cfg(windows)]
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
        #[cfg(windows)]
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
        #[cfg(windows)]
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
}
