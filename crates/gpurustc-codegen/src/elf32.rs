//! ELF32 relocatable object (`.o`) writer for embedded MCU targets:
//! - RISC-V `RV32IMAC` (`EM_RISCV = 243`, `EF_RISCV_RVC = 1`, `.riscv.attributes`)
//! - ARM Cortex-M `Thumb-2` (`EM_ARM = 40`, `EF_ARM_EABI_VER5`, Thumb bit `st_value | 1`, `.ARM.attributes`)

use gpurustc_ir::{CodegenResult, TargetAbi};

use crate::{write_coff_x64, write_elf64_x86_64};

const EM_ARM: u16 = 40;
const EM_RISCV: u16 = 243;
const EF_RISCV_RVC: u32 = 0x0001;
const EF_ARM_EABI_VER5: u32 = 0x0500_0000;
const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_ARM_ATTRIBUTES: u32 = 0x7000_0003;
const SHT_RISCV_ATTRIBUTES: u32 = 0x7000_0003;
const SHF_ALLOC: u32 = 0x2;
const SHF_EXECINSTR: u32 = 0x4;

fn build_riscv_attributes() -> Vec<u8> {
    // Format version 'A', vendor "riscv", file tag (1) with Tag_RISCV_arch (5) = "rv32i2p1_m2p0_a2p1_c2p0"
    let isa = b"rv32i2p1_m2p0_a2p1_c2p0\0";
    let mut sub = Vec::new();
    sub.push(1u8); // Tag_File
    let sub_len_pos = sub.len();
    sub.extend_from_slice(&0u32.to_le_bytes()); // size placeholder
    sub.push(5u8); // Tag_RISCV_arch (ULEB128 = 5)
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

fn build_arm_attributes() -> Vec<u8> {
    // Format version 'A', vendor "aeabi", Tag_File:
    //   Tag_CPU_arch (6) = 13 (ARMv7E-M)
    //   Tag_CPU_arch_profile (7) = 'M' (Microcontroller)
    //   Tag_THUMB_ISA_use (9) = 2 (Thumb-2)
    //   Tag_ABI_PCS_wchar_t (18) = 4
    //   Tag_ABI_FP_denormal (20) = 1
    //   Tag_ABI_FP_exceptions (21) = 0
    //   Tag_ABI_FP_number_model (23) = 1
    //   Tag_ABI_align_needed (24) = 1 (8-byte)
    //   Tag_ABI_align_preserved (25) = 1 (8-byte)
    //   Tag_ABI_enum_size (26) = 1 (small enums)
    //   Tag_ABI_VFP_args (28) = 0 (softfp/base compatible)
    let mut sub = Vec::new();
    sub.push(1u8); // Tag_File
    let sub_len_pos = sub.len();
    sub.extend_from_slice(&0u32.to_le_bytes());
    sub.extend_from_slice(&[6, 13]); // Tag_CPU_arch = v7E-M
    sub.extend_from_slice(&[7, b'M']); // Tag_CPU_arch_profile = 'M'
    sub.extend_from_slice(&[9, 2]); // Tag_THUMB_ISA_use = Thumb-2
    sub.extend_from_slice(&[18, 4]);
    sub.extend_from_slice(&[24, 1]);
    sub.extend_from_slice(&[25, 1]);
    sub.extend_from_slice(&[26, 1]);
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

/// Write a valid ELF32 relocatable `.o` file for RISC-V `RV32IMAC` or ARM Cortex-M `Thumb-2`.
pub fn write_elf32_object(res: &CodegenResult) -> Result<Vec<u8>, String> {
    let (e_machine, e_flags, attr_name, attr_type, attr_bytes, thumb_bit) = match res.abi {
        TargetAbi::Riscv32Imac => (
            EM_RISCV,
            EF_RISCV_RVC,
            b".riscv.attributes\0".as_slice(),
            SHT_RISCV_ATTRIBUTES,
            build_riscv_attributes(),
            0u32,
        ),
        TargetAbi::Thumbv7em => (
            EM_ARM,
            EF_ARM_EABI_VER5,
            b".ARM.attributes\0".as_slice(),
            SHT_ARM_ATTRIBUTES,
            build_arm_attributes(),
            1u32, // Mandatory Thumb interworking LSB on ARM STT_FUNC symbols!
        ),
        other => {
            return Err(format!(
                "write_elf32_object requires MCU TargetAbi (got {other:?})"
            ));
        }
    };

    // Build .shstrtab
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

    // Build .strtab and .symtab (Elf32_Sym = 16 bytes each)
    let mut strtab = vec![0u8];
    let mut symtab = vec![0u8; 16]; // [0] STN_UNDEF
    for (i, name) in res.func_names.iter().enumerate() {
        let meta = res.metas[i];
        if meta.status != 0 {
            continue;
        }
        let st_name = strtab.len() as u32;
        strtab.extend_from_slice(name.as_bytes());
        strtab.push(0);
        let st_value = meta.code_offset | thumb_bit;
        let st_size = meta.code_len;
        let st_info: u8 = (1 << 4) | 2; // STB_GLOBAL | STT_FUNC
        let mut sym = [0u8; 16];
        sym[0..4].copy_from_slice(&st_name.to_le_bytes());
        sym[4..8].copy_from_slice(&st_value.to_le_bytes());
        sym[8..12].copy_from_slice(&st_size.to_le_bytes());
        sym[12] = st_info;
        sym[13] = 0; // st_other
        sym[14..16].copy_from_slice(&1u16.to_le_bytes()); // shndx = .text (1)
        symtab.extend_from_slice(&sym);
    }

    // Add ARM mapping symbol `$t` at offset 0 (local symbol goes before globals? Keep clean: info=1, no extra local needed by lld)
    let align4 = |v: usize| -> usize { (v + 3) & !3 };

    let ehdr_size = 52usize;
    let text_off = ehdr_size;
    let text_len = res.code.len();
    let symtab_off = align4(text_off + text_len);
    let symtab_len = symtab.len();
    let strtab_off = symtab_off + symtab_len;
    let strtab_len = strtab.len();
    let attr_off = strtab_off + strtab_len;
    let attr_len = attr_bytes.len();
    let shstrtab_off = attr_off + attr_len;
    let shstrtab_len = shstrtab.len();
    let shdr_off = align4(shstrtab_off + shstrtab_len);
    let shnum = 6u16; // NULL, .text, .symtab, .strtab, .*attributes, .shstrtab

    let mut out = Vec::with_capacity(shdr_off + shnum as usize * 40);

    // ELF32 Header (52 bytes)
    out.extend_from_slice(b"\x7fELF");
    out.push(1); // ELFCLASS32
    out.push(1); // ELFDATA2LSB
    out.push(1); // EV_CURRENT
    out.extend_from_slice(&[0u8; 9]); // EI_OSABI..EI_PAD
    out.extend_from_slice(&1u16.to_le_bytes()); // e_type = ET_REL
    out.extend_from_slice(&e_machine.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes()); // e_version = EV_CURRENT
    out.extend_from_slice(&0u32.to_le_bytes()); // e_entry
    out.extend_from_slice(&0u32.to_le_bytes()); // e_phoff
    out.extend_from_slice(&(shdr_off as u32).to_le_bytes()); // e_shoff
    out.extend_from_slice(&e_flags.to_le_bytes());
    out.extend_from_slice(&52u16.to_le_bytes()); // e_ehsize
    out.extend_from_slice(&0u16.to_le_bytes()); // e_phentsize
    out.extend_from_slice(&0u16.to_le_bytes()); // e_phnum
    out.extend_from_slice(&40u16.to_le_bytes()); // e_shentsize
    out.extend_from_slice(&shnum.to_le_bytes());
    out.extend_from_slice(&5u16.to_le_bytes()); // e_shstrndx = .shstrtab (5)

    // .text
    out.extend_from_slice(&res.code);
    out.resize(symtab_off, 0);
    // .symtab
    out.extend_from_slice(&symtab);
    // .strtab
    out.extend_from_slice(&strtab);
    // .riscv.attributes / .ARM.attributes
    out.extend_from_slice(&attr_bytes);
    // .shstrtab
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
        buf.extend_from_slice(&0u32.to_le_bytes()); // sh_addr
        buf.extend_from_slice(&(offset as u32).to_le_bytes());
        buf.extend_from_slice(&(size as u32).to_le_bytes());
        buf.extend_from_slice(&link.to_le_bytes());
        buf.extend_from_slice(&info.to_le_bytes());
        buf.extend_from_slice(&addralign.to_le_bytes());
        buf.extend_from_slice(&entsize.to_le_bytes());
    };

    push_shdr(&mut out, 0, 0, 0, 0, 0, 0, 0, 0, 0); // [0] NULL
    push_shdr(&mut out, sh_text_name, SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, text_off, text_len, 0, 0, 4, 0); // [1] .text
    push_shdr(&mut out, sh_symtab_name, SHT_SYMTAB, 0, symtab_off, symtab_len, 3, 1, 4, 16); // [2] .symtab
    push_shdr(&mut out, sh_strtab_name, SHT_STRTAB, 0, strtab_off, strtab_len, 0, 0, 1, 0); // [3] .strtab
    push_shdr(&mut out, sh_attr_name, attr_type, 0, attr_off, attr_len, 0, 0, 1, 0); // [4] .*attributes
    push_shdr(&mut out, sh_shstrtab_name, SHT_STRTAB, 0, shstrtab_off, shstrtab_len, 0, 0, 1, 0); // [5] .shstrtab

    Ok(out)
}

/// Unified object-file writer dispatching by `res.abi`:
/// - `Win64` -> COFF `.obj`
/// - `SysV` -> ELF64 `.o`
/// - `Riscv32Imac` / `Thumbv7em` -> ELF32 `.o`
pub fn write_object_file(res: &CodegenResult) -> Result<Vec<u8>, String> {
    match res.abi {
        TargetAbi::Win64 => Ok(write_coff_x64(res)),
        TargetAbi::SysV => Ok(write_elf64_x86_64(res)),
        TargetAbi::Riscv32Imac | TargetAbi::Thumbv7em => write_elf32_object(res),
    }
}
