//! ELF32 relocatable object (`.o`) writer for embedded MCU targets:
//! - RISC-V `RV32IMAC` (`EM_RISCV = 243`, `EF_RISCV_RVC = 1`, `.riscv.attributes`)
//! - ARM Cortex-M `Thumb-2` (`EM_ARM = 40`, `EF_ARM_EABI_VER5`, Thumb bit `st_value | 1`, `.ARM.attributes`)
//!
//! Emits per-function `.text.<fn_name>` sections (for `rust-lld --gc-sections`
//! dead-code elimination on real HAL crates) plus standard `.rela.text.<fn>`
//! (`R_RISCV_JAL = 17`) / `.rel.text.<fn>` (`R_ARM_THM_CALL = 10`) relocations
//! for both intra-module and optional external cross-crate calls.

use std::collections::HashMap;

use gpurustc_ir::{CodegenResult, TargetAbi};

use crate::riscv32::encode_j;
use crate::{write_coff_x64, write_elf64_x86_64};

const EM_ARM: u16 = 40;
const EM_XTENSA: u16 = 94;
const EM_RISCV: u16 = 243;
const EF_RISCV_RVC: u32 = 0x0001;
const EF_ARM_EABI_VER5: u32 = 0x0500_0000;
const EF_XTENSA_MACH_BASE: u32 = 0x0000_0300;
const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
const SHT_REL: u32 = 9;
const SHT_ARM_ATTRIBUTES: u32 = 0x7000_0003;
const SHT_RISCV_ATTRIBUTES: u32 = 0x7000_0003;
const SHF_ALLOC: u32 = 0x2;
const SHF_EXECINSTR: u32 = 0x4;
const SHF_INFO_LINK: u32 = 0x40;
const R_ARM_THM_CALL: u32 = 10;
const R_RISCV_JAL: u32 = 17;
const R_XTENSA_SLOT0_OP: u32 = 20;
const MAX_PER_FN_SECTIONS: usize = 10_000;

fn build_riscv_attributes() -> Vec<u8> {
    let isa = b"rv32i2p1_m2p0_a2p1_c2p0\0";
    let mut sub = Vec::new();
    sub.push(1u8); // Tag_File
    let sub_len_pos = sub.len();
    sub.extend_from_slice(&0u32.to_le_bytes());
    sub.push(5u8); // Tag_RISCV_arch
    sub.extend_from_slice(isa);
    let sub_len = sub.len() as u32;
    sub[sub_len_pos..sub_len_pos + 4].copy_from_slice(&sub_len.to_le_bytes());

    let vendor = b"riscv\0";
    let sec_len = 4u32 + vendor.len() as u32 + sub.len() as u32;
    let mut out = Vec::with_capacity(1 + sec_len as usize);
    out.push(b'A');
    out.extend_from_slice(&sec_len.to_le_bytes());
    out.extend_from_slice(vendor);
    out.extend_from_slice(&sub);
    out
}

fn build_arm_attributes(is_v6m: bool) -> Vec<u8> {
    let mut sub = Vec::new();
    sub.push(1u8); // Tag_File
    let sub_len_pos = sub.len();
    sub.extend_from_slice(&0u32.to_le_bytes());
    sub.extend_from_slice(&[6, if is_v6m { 12 } else { 13 }]); // Tag_CPU_arch = v6S-M (12) / v7E-M (13)
    sub.extend_from_slice(&[7, b'M']); // Tag_CPU_arch_profile = 'M'
    sub.extend_from_slice(&[9, if is_v6m { 1 } else { 2 }]); // Tag_THUMB_ISA_use = Thumb-1 (1) / Thumb-2 (2)
    sub.extend_from_slice(&[18, 4]); // Tag_ABI_PCS_wchar_t
    sub.extend_from_slice(&[24, 1]); // Tag_ABI_align_needed
    sub.extend_from_slice(&[25, 1]); // Tag_ABI_align_preserved
    sub.extend_from_slice(&[26, 1]); // Tag_ABI_enum_size
    let sub_len = sub.len() as u32;
    sub[sub_len_pos..sub_len_pos + 4].copy_from_slice(&sub_len.to_le_bytes());

    let vendor = b"aeabi\0";
    let sec_len = 4u32 + vendor.len() as u32 + sub.len() as u32;
    let mut out = Vec::with_capacity(1 + sec_len as usize);
    out.push(b'A');
    out.extend_from_slice(&sec_len.to_le_bytes());
    out.extend_from_slice(vendor);
    out.extend_from_slice(&sub);
    out
}

fn sext(val: u32, bits: u32) -> i32 {
    let shift = 32 - bits;
    ((val << shift) as i32) >> shift
}

/// Write a valid ELF32 relocatable `.o` file with per-function `.text.<fn>`
/// sections and real intra-module `.rela`/`.rel` call relocations so
/// `rust-lld --gc-sections` eliminates dead functions cleanly.
pub fn write_elf32_object(res: &CodegenResult) -> Result<Vec<u8>, String> {
    write_elf32_object_with_ext_calls(res, &[])
}

/// Same as `write_elf32_object`, additionally attaching external undefined
/// `STB_GLOBAL` call relocations given by `(caller_func_idx, local_patch_off, sym_name)`.
pub fn write_elf32_object_with_ext_calls(
    res: &CodegenResult,
    ext_calls: &[(usize, u32, String)],
) -> Result<Vec<u8>, String> {
    let (e_machine, e_flags, attr_name, attr_type, attr_bytes, thumb_bit, is_riscv, is_xtensa) = match res.abi {
        TargetAbi::Riscv32Imac => (
            EM_RISCV,
            EF_RISCV_RVC,
            b".riscv.attributes\0".as_slice(),
            SHT_RISCV_ATTRIBUTES,
            build_riscv_attributes(),
            0u32,
            true,
            false,
        ),
        TargetAbi::Thumbv7em | TargetAbi::Thumbv6m => (
            EM_ARM,
            EF_ARM_EABI_VER5,
            b".ARM.attributes\0".as_slice(),
            SHT_ARM_ATTRIBUTES,
            build_arm_attributes(res.abi.is_thumbv6m()),
            1u32, // Mandatory Thumb interworking LSB on ARM STT_FUNC symbols
            false,
            false,
        ),
        TargetAbi::XtensaEsp32s3 => (
            EM_XTENSA,
            EF_XTENSA_MACH_BASE,
            b".comment\0".as_slice(),
            SHT_PROGBITS,
            b"gpurustc xtensa-esp32s3\0".to_vec(),
            0u32,
            false,
            true,
        ),
        other => {
            return Err(format!(
                "write_elf32_object requires MCU TargetAbi (got {other:?})"
            ));
        }
    };

    let compiled_indices: Vec<usize> = res
        .func_names
        .iter()
        .enumerate()
        .filter_map(|(i, _)| (res.metas[i].status == 0).then_some(i))
        .collect();

    if compiled_indices.is_empty() || compiled_indices.len() > MAX_PER_FN_SECTIONS {
        return write_elf32_single_text(
            res,
            &compiled_indices,
            e_machine,
            e_flags,
            attr_name,
            attr_type,
            &attr_bytes,
            thumb_bit,
        );
    }

    // Build section/symbol indices:
    //   [0] NULL
    //   [1..=M] .text.<fn>
    //   (after scanning) .rela.text.<fn> / .rel.text.<fn> for functions that have calls
    //   symtab, strtab, .*attributes, .shstrtab
    let mut shstrtab = vec![0u8];
    let mut add_shstr = |s: &[u8]| -> u32 {
        let off = shstrtab.len() as u32;
        shstrtab.extend_from_slice(s);
        shstrtab.push(0);
        off
    };

    let mut strtab = vec![0u8];
    let mut symtab = vec![0u8; 16]; // [0] STN_UNDEF

    let mut offset_to_sym: HashMap<u32, u32> = HashMap::with_capacity(compiled_indices.len());
    let mut func_idx_to_sec: HashMap<usize, u32> = HashMap::with_capacity(compiled_indices.len());
    let mut func_texts: Vec<(usize, u32, u32, Vec<u8>)> = Vec::with_capacity(compiled_indices.len());
    // (orig_func_idx, text_sec_idx, text_sh_name_off, fn_bytes)

    for (pos, &orig_i) in compiled_indices.iter().enumerate() {
        let name = &res.func_names[orig_i];
        let meta = res.metas[orig_i];
        let sec_idx = (pos + 1) as u32;
        let sym_idx = (pos + 1) as u32;

        let sec_name = format!(".text.{name}");
        let sh_name_off = add_shstr(sec_name.as_bytes());

        let st_name = strtab.len() as u32;
        strtab.extend_from_slice(name.as_bytes());
        strtab.push(0);

        let mut sym = [0u8; 16];
        sym[0..4].copy_from_slice(&st_name.to_le_bytes());
        sym[4..8].copy_from_slice(&thumb_bit.to_le_bytes()); // st_value = 0 | thumb_bit
        sym[8..12].copy_from_slice(&meta.code_len.to_le_bytes());
        sym[12] = (1 << 4) | 2; // STB_GLOBAL | STT_FUNC
        sym[13] = 0;
        sym[14..16].copy_from_slice(&(sec_idx as u16).to_le_bytes());
        symtab.extend_from_slice(&sym);

        offset_to_sym.insert(meta.code_offset, sym_idx);
        func_idx_to_sec.insert(orig_i, sec_idx);

        let s = meta.code_offset as usize;
        let e = s.saturating_add(meta.code_len as usize).min(res.code.len());
        func_texts.push((orig_i, sec_idx, sh_name_off, res.code[s..e].to_vec()));
    }

    // Intern external undefined symbols
    let mut ext_sym_map: HashMap<String, u32> = HashMap::new();
    let mut ext_by_caller: HashMap<usize, HashMap<u32, u32>> = HashMap::new();
    for (caller_idx, patch_off, sym_name) in ext_calls {
        let sym_idx = *ext_sym_map.entry(sym_name.clone()).or_insert_with(|| {
            let idx = (symtab.len() / 16) as u32;
            let st_name = strtab.len() as u32;
            strtab.extend_from_slice(sym_name.as_bytes());
            strtab.push(0);
            let mut sym = [0u8; 16];
            sym[0..4].copy_from_slice(&st_name.to_le_bytes());
            sym[12] = (1 << 4) | 2; // STB_GLOBAL | STT_FUNC (STN_UNDEF)
            symtab.extend_from_slice(&sym);
            idx
        });
        ext_by_caller
            .entry(*caller_idx)
            .or_default()
            .insert(*patch_off, sym_idx);
    }

    // Scan each function slice for intra-module jal / bl and external call overrides
    // Reloc section payload: (text_sec_idx, sh_name_off, bytes)
    let mut rel_sections: Vec<(u32, u32, Vec<u8>)> = Vec::new();
    for (orig_i, sec_idx, _sh_name_off, bytes) in &mut func_texts {
        let base_off = res.metas[*orig_i].code_offset;
        let caller_exts = ext_by_caller.get(orig_i);
        let mut rel_buf: Vec<u8> = Vec::new();
        let mut pc = 0usize;

        while pc + 2 <= bytes.len() {
            if is_xtensa {
                // Skip inline literal pool placed immediately after `entry` (pc=3 `j after_pool`)
                if pc == 3 && bytes.len() >= 8 && (bytes[3] & 0x3F) == 0x06 {
                    let w = (bytes[3] as u32) | ((bytes[4] as u32) << 8) | ((bytes[5] as u32) << 16);
                    let rel = sext(w >> 6, 18);
                    let next = (pc as i32 + 4 + rel) as usize;
                    if next > pc && next <= bytes.len() {
                        pc = next;
                        continue;
                    }
                }
                if (bytes[pc] & 0x08) != 0 {
                    pc += 2;
                    continue;
                }
                if pc + 3 > bytes.len() {
                    break;
                }
                let insn = (bytes[pc] as u32)
                    | ((bytes[pc + 1] as u32) << 8)
                    | ((bytes[pc + 2] as u32) << 16);
                let mut target_sym: Option<u32> = caller_exts.and_then(|m| m.get(&(pc as u32)).copied());
                if target_sym.is_none() && (insn & 0x3F) == 0x25 {
                    let off18 = sext(insn >> 6, 18);
                    let call_base = (base_off.wrapping_add(pc as u32).wrapping_add(3)) & !3;
                    let target_global = call_base.wrapping_add((off18 << 2) as u32);
                    target_sym = offset_to_sym.get(&target_global).copied();
                }
                if let Some(sym_idx) = target_sym {
                    let zero_call8 = 0x000025u32;
                    bytes[pc] = (zero_call8 & 0xFF) as u8;
                    bytes[pc + 1] = ((zero_call8 >> 8) & 0xFF) as u8;
                    bytes[pc + 2] = ((zero_call8 >> 16) & 0xFF) as u8;
                    // Elf32_Rela (12 B): r_offset, r_info = (sym << 8) | R_XTENSA_SLOT0_OP, r_addend = 0
                    rel_buf.extend_from_slice(&(pc as u32).to_le_bytes());
                    rel_buf.extend_from_slice(&((sym_idx << 8) | R_XTENSA_SLOT0_OP).to_le_bytes());
                    rel_buf.extend_from_slice(&0i32.to_le_bytes());
                }
                pc += 3;
            } else if is_riscv {
                let hw = u16::from_le_bytes([bytes[pc], bytes[pc + 1]]);
                if (hw & 3) != 3 {
                    pc += 2;
                    continue;
                }
                if pc + 4 > bytes.len() {
                    break;
                }
                let insn = u32::from_le_bytes([bytes[pc], bytes[pc + 1], bytes[pc + 2], bytes[pc + 3]]);
                let mut target_sym: Option<u32> = caller_exts.and_then(|m| m.get(&(pc as u32)).copied());
                if target_sym.is_none() && (insn & 0xFFF) == 0x0EF {
                    // jal ra, rel21
                    let imm21 = (((insn >> 31) & 1) << 20)
                        | (((insn >> 12) & 0xFF) << 12)
                        | (((insn >> 20) & 1) << 11)
                        | (((insn >> 21) & 0x3FF) << 1);
                    let rel = sext(imm21, 21);
                    let target_global = base_off.wrapping_add(pc as u32).wrapping_add(rel as u32);
                    target_sym = offset_to_sym.get(&target_global).copied();
                }
                if let Some(sym_idx) = target_sym {
                    let zero_jal = encode_j(1, 0);
                    bytes[pc..pc + 4].copy_from_slice(&zero_jal.to_le_bytes());
                    // Elf32_Rela (12 B): r_offset, r_info, r_addend = 0
                    rel_buf.extend_from_slice(&(pc as u32).to_le_bytes());
                    rel_buf.extend_from_slice(&((sym_idx << 8) | R_RISCV_JAL).to_le_bytes());
                    rel_buf.extend_from_slice(&0i32.to_le_bytes());
                }
                pc += 4;
            } else {
                let hw1 = u16::from_le_bytes([bytes[pc], bytes[pc + 1]]);
                let is_t32 = matches!(hw1 >> 11, 0b11101 | 0b11110 | 0b11111);
                if !is_t32 {
                    pc += 2;
                    continue;
                }
                if pc + 4 > bytes.len() {
                    break;
                }
                let hw2 = u16::from_le_bytes([bytes[pc + 2], bytes[pc + 3]]);
                let mut target_sym: Option<u32> = caller_exts.and_then(|m| m.get(&(pc as u32)).copied());
                if target_sym.is_none() && (hw1 & 0xF800) == 0xF000 && (hw2 & 0xD000) == 0xD000 {
                    // Thumb-2 BL rel25
                    let s = ((hw1 >> 10) & 1) as u32;
                    let j1 = ((hw2 >> 13) & 1) as u32;
                    let j2 = ((hw2 >> 11) & 1) as u32;
                    let i1 = (!(j1 ^ s)) & 1;
                    let i2 = (!(j2 ^ s)) & 1;
                    let imm10 = (hw1 & 0x3FF) as u32;
                    let imm11 = (hw2 & 0x7FF) as u32;
                    let raw = (s << 24) | (i1 << 23) | (i2 << 22) | (imm10 << 12) | (imm11 << 1);
                    let rel = sext(raw, 25);
                    let target_global = base_off
                        .wrapping_add(pc as u32)
                        .wrapping_add(4)
                        .wrapping_add(rel as u32);
                    target_sym = offset_to_sym.get(&target_global).copied();
                }
                if let Some(sym_idx) = target_sym {
                    // ARM ELF BL -4 placeholder (0xF7FF 0xFFFE)
                    bytes[pc..pc + 2].copy_from_slice(&0xF7FFu16.to_le_bytes());
                    bytes[pc + 2..pc + 4].copy_from_slice(&0xFFFEu16.to_le_bytes());
                    // Elf32_Rel (8 B): r_offset, r_info
                    rel_buf.extend_from_slice(&(pc as u32).to_le_bytes());
                    rel_buf.extend_from_slice(&((sym_idx << 8) | R_ARM_THM_CALL).to_le_bytes());
                }
                pc += 4;
            }
        }

        if !rel_buf.is_empty() {
            let prefix = if is_riscv || is_xtensa { ".rela.text." } else { ".rel.text." };
            let rname = format!("{prefix}{}", res.func_names[*orig_i]);
            let rname_off = add_shstr(rname.as_bytes());
            rel_sections.push((*sec_idx, rname_off, rel_buf));
        }
    }

    let sh_symtab_name = add_shstr(b".symtab");
    let sh_strtab_name = add_shstr(b".strtab");
    let sh_attr_name = add_shstr(&attr_name[..attr_name.len() - 1]);
    let sh_shstrtab_name = add_shstr(b".shstrtab");

    let align4 = |v: usize| (v + 3) & !3;
    let num_text = func_texts.len();
    let num_rel = rel_sections.len();
    let symtab_sec_idx = (1 + num_text + num_rel) as u32;
    let strtab_sec_idx = symtab_sec_idx + 1;
    let attr_sec_idx = symtab_sec_idx + 2;
    let shstrtab_sec_idx = symtab_sec_idx + 3;
    let shnum = (shstrtab_sec_idx + 1) as u16;

    // Layout section payloads
    let mut out = Vec::with_capacity(64 + res.code.len() + symtab.len() + strtab.len() + shnum as usize * 40);
    out.resize(52, 0); // ELF32 header placeholder

    let mut shdrs: Vec<(u32, u32, u32, usize, usize, u32, u32, u32, u32)> = Vec::with_capacity(shnum as usize);
    shdrs.push((0, 0, 0, 0, 0, 0, 0, 0, 0)); // [0] NULL

    for (_, _, sh_name_off, bytes) in &func_texts {
        let off = align4(out.len());
        out.resize(off, 0);
        out.extend_from_slice(bytes);
        shdrs.push((
            *sh_name_off,
            SHT_PROGBITS,
            SHF_ALLOC | SHF_EXECINSTR,
            off,
            bytes.len(),
            0,
            0,
            4,
            0,
        ));
    }

    for (target_sec_idx, rname_off, rel_buf) in &rel_sections {
        let off = align4(out.len());
        out.resize(off, 0);
        out.extend_from_slice(rel_buf);
        let (rtype, entsize) = if is_riscv || is_xtensa {
            (SHT_RELA, 12u32)
        } else {
            (SHT_REL, 8u32)
        };
        shdrs.push((
            *rname_off,
            rtype,
            SHF_INFO_LINK,
            off,
            rel_buf.len(),
            symtab_sec_idx,
            *target_sec_idx,
            4,
            entsize,
        ));
    }

    let symtab_off = align4(out.len());
    out.resize(symtab_off, 0);
    out.extend_from_slice(&symtab);
    shdrs.push((sh_symtab_name, SHT_SYMTAB, 0, symtab_off, symtab.len(), strtab_sec_idx, 1, 4, 16));

    let strtab_off = out.len();
    out.extend_from_slice(&strtab);
    shdrs.push((sh_strtab_name, SHT_STRTAB, 0, strtab_off, strtab.len(), 0, 0, 1, 0));

    let attr_off = out.len();
    out.extend_from_slice(&attr_bytes);
    shdrs.push((sh_attr_name, attr_type, 0, attr_off, attr_bytes.len(), 0, 0, 1, 0));

    let shstrtab_off = out.len();
    out.extend_from_slice(&shstrtab);
    shdrs.push((sh_shstrtab_name, SHT_STRTAB, 0, shstrtab_off, shstrtab.len(), 0, 0, 1, 0));

    let shdr_off = align4(out.len());
    out.resize(shdr_off, 0);
    for (name, sh_type, flags, offset, size, link, info, addralign, entsize) in shdrs {
        out.extend_from_slice(&name.to_le_bytes());
        out.extend_from_slice(&sh_type.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // sh_addr
        out.extend_from_slice(&(offset as u32).to_le_bytes());
        out.extend_from_slice(&(size as u32).to_le_bytes());
        out.extend_from_slice(&link.to_le_bytes());
        out.extend_from_slice(&info.to_le_bytes());
        out.extend_from_slice(&addralign.to_le_bytes());
        out.extend_from_slice(&entsize.to_le_bytes());
    }

    // Write ELF32 header
    let mut hdr = [0u8; 52];
    hdr[0..4].copy_from_slice(b"\x7fELF");
    hdr[4] = 1; // ELFCLASS32
    hdr[5] = 1; // ELFDATA2LSB
    hdr[6] = 1; // EV_CURRENT
    hdr[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
    hdr[18..20].copy_from_slice(&e_machine.to_le_bytes());
    hdr[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
    hdr[32..36].copy_from_slice(&(shdr_off as u32).to_le_bytes());
    hdr[36..40].copy_from_slice(&e_flags.to_le_bytes());
    hdr[40..42].copy_from_slice(&52u16.to_le_bytes());
    hdr[46..48].copy_from_slice(&40u16.to_le_bytes());
    hdr[48..50].copy_from_slice(&shnum.to_le_bytes());
    hdr[50..52].copy_from_slice(&(shstrtab_sec_idx as u16).to_le_bytes());
    out[0..52].copy_from_slice(&hdr);

    let _ = attr_sec_idx;
    let _ = func_idx_to_sec;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn write_elf32_single_text(
    res: &CodegenResult,
    compiled_indices: &[usize],
    e_machine: u16,
    e_flags: u32,
    attr_name: &[u8],
    attr_type: u32,
    attr_bytes: &[u8],
    thumb_bit: u32,
) -> Result<Vec<u8>, String> {
    let mut shstrtab = vec![0u8];
    let sh_text_name = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".text\0");
    let sh_symtab_name = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".symtab\0");
    let sh_strtab_name = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".strtab\0");
    let sh_attr_name = shstrtab.len() as u32;
    shstrtab.extend_from_slice(attr_name);
    let sh_shstrtab_name = shstrtab.len() as u32;
    shstrtab.extend_from_slice(b".shstrtab\0");

    let mut strtab = vec![0u8];
    let mut symtab = vec![0u8; 16];
    for &i in compiled_indices {
        let name = &res.func_names[i];
        let meta = res.metas[i];
        let st_name = strtab.len() as u32;
        strtab.extend_from_slice(name.as_bytes());
        strtab.push(0);
        let mut sym = [0u8; 16];
        sym[0..4].copy_from_slice(&st_name.to_le_bytes());
        sym[4..8].copy_from_slice(&(meta.code_offset | thumb_bit).to_le_bytes());
        sym[8..12].copy_from_slice(&meta.code_len.to_le_bytes());
        sym[12] = (1 << 4) | 2;
        sym[14..16].copy_from_slice(&1u16.to_le_bytes());
        symtab.extend_from_slice(&sym);
    }

    let align4 = |v: usize| (v + 3) & !3;
    let text_off = 52usize;
    let symtab_off = align4(text_off + res.code.len());
    let strtab_off = symtab_off + symtab.len();
    let attr_off = strtab_off + strtab.len();
    let shstrtab_off = attr_off + attr_bytes.len();
    let shdr_off = align4(shstrtab_off + shstrtab.len());

    let mut out = Vec::with_capacity(shdr_off + 6 * 40);
    out.extend_from_slice(b"\x7fELF");
    out.push(1);
    out.push(1);
    out.push(1);
    out.extend_from_slice(&[0u8; 9]);
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&e_machine.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(shdr_off as u32).to_le_bytes());
    out.extend_from_slice(&e_flags.to_le_bytes());
    out.extend_from_slice(&52u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&40u16.to_le_bytes());
    out.extend_from_slice(&6u16.to_le_bytes());
    out.extend_from_slice(&5u16.to_le_bytes());

    out.extend_from_slice(&res.code);
    out.resize(symtab_off, 0);
    out.extend_from_slice(&symtab);
    out.extend_from_slice(&strtab);
    out.extend_from_slice(attr_bytes);
    out.extend_from_slice(&shstrtab);
    out.resize(shdr_off, 0);

    let push_shdr = |buf: &mut Vec<u8>,
                     name: u32,
                     sh_type: u32,
                     flags: u32,
                     offset: usize,
                     size: usize,
                     link: u32,
                     info: u32,
                     addralign: u32,
                     entsize: u32| {
        buf.extend_from_slice(&name.to_le_bytes());
        buf.extend_from_slice(&sh_type.to_le_bytes());
        buf.extend_from_slice(&flags.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&(offset as u32).to_le_bytes());
        buf.extend_from_slice(&(size as u32).to_le_bytes());
        buf.extend_from_slice(&link.to_le_bytes());
        buf.extend_from_slice(&info.to_le_bytes());
        buf.extend_from_slice(&addralign.to_le_bytes());
        buf.extend_from_slice(&entsize.to_le_bytes());
    };

    push_shdr(&mut out, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    push_shdr(&mut out, sh_text_name, SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, text_off, res.code.len(), 0, 0, 4, 0);
    push_shdr(&mut out, sh_symtab_name, SHT_SYMTAB, 0, symtab_off, symtab.len(), 3, 1, 4, 16);
    push_shdr(&mut out, sh_strtab_name, SHT_STRTAB, 0, strtab_off, strtab.len(), 0, 0, 1, 0);
    push_shdr(&mut out, sh_attr_name, attr_type, 0, attr_off, attr_bytes.len(), 0, 0, 1, 0);
    push_shdr(&mut out, sh_shstrtab_name, SHT_STRTAB, 0, shstrtab_off, shstrtab.len(), 0, 0, 1, 0);

    Ok(out)
}

/// Unified object-file writer dispatching by `res.abi`:
/// - `Win64` -> COFF `.obj`
/// - `SysV` -> ELF64 `.o`
/// - `Riscv32Imac` / `Thumbv7em` / `Thumbv6m` -> ELF32 `.o`
pub fn write_object_file(res: &CodegenResult) -> Result<Vec<u8>, String> {
    match res.abi {
        TargetAbi::Win64 => Ok(write_coff_x64(res)),
        TargetAbi::SysV | TargetAbi::Aarch64 => Ok(write_elf64_x86_64(res)),
        TargetAbi::Riscv32Imac
        | TargetAbi::Thumbv7em
        | TargetAbi::Thumbv6m
        | TargetAbi::XtensaEsp32s3 => write_elf32_object(res),
    }
}
