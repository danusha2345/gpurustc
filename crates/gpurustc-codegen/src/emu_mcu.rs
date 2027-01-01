//! Deterministic instruction-level emulator for verifying emitted
//! RISC-V `RV32IMAC` and ARM Cortex-M `Thumb-2` machine code bytes
//! (including virtual MMIO peripheral register read/write tracking).

use std::collections::BTreeMap;

use gpurustc_ir::{CodegenResult, TargetAbi};

const CODE_BASE: u32 = 0x0800_0000;
const STACK_TOP: u32 = 0x2001_0000;
const STACK_SIZE: usize = 64 * 1024;
const SENTINEL_RET: u32 = 0xFFFF_FFFE;
const MAX_STEPS: usize = 200_000;

/// Virtual peripheral MMIO register bank for firmware verification.
#[derive(Debug, Default, Clone)]
pub struct MmioBank {
    pub regs: BTreeMap<u32, u32>,
    pub reads: Vec<(u32, u8)>,        // (addr, width_bytes)
    pub writes: Vec<(u32, u32, u8)>,  // (addr, val, width_bytes)
}

impl MmioBank {
    fn read_u8(&mut self, addr: u32) -> u8 {
        self.reads.push((addr, 1));
        let base = addr & !3;
        let shift = (addr & 3) * 8;
        ((self.regs.get(&base).copied().unwrap_or(0) >> shift) & 0xFF) as u8
    }
    fn read_u16(&mut self, addr: u32) -> u16 {
        self.reads.push((addr, 2));
        let base = addr & !3;
        let shift = (addr & 2) * 8;
        ((self.regs.get(&base).copied().unwrap_or(0) >> shift) & 0xFFFF) as u16
    }
    fn read_u32(&mut self, addr: u32) -> u32 {
        self.reads.push((addr, 4));
        self.regs.get(&addr).copied().unwrap_or(0)
    }
    fn write_u8(&mut self, addr: u32, val: u8) {
        self.writes.push((addr, val as u32, 1));
        let base = addr & !3;
        let shift = (addr & 3) * 8;
        let cur = self.regs.get(&base).copied().unwrap_or(0);
        let mask = !(0xFFu32 << shift);
        self.regs.insert(base, (cur & mask) | ((val as u32) << shift));
    }
    fn write_u16(&mut self, addr: u32, val: u16) {
        self.writes.push((addr, val as u32, 2));
        let base = addr & !3;
        let shift = (addr & 2) * 8;
        let cur = self.regs.get(&base).copied().unwrap_or(0);
        let mask = !(0xFFFFu32 << shift);
        self.regs.insert(base, (cur & mask) | ((val as u32) << shift));
    }
    fn write_u32(&mut self, addr: u32, val: u32) {
        self.writes.push((addr, val, 4));
        self.regs.insert(addr, val);
    }
}

struct EmuMem<'a> {
    code: &'a [u8],
    stack: Vec<u8>,
    mmio: &'a mut MmioBank,
}

impl<'a> EmuMem<'a> {
    fn new(code: &'a [u8], mmio: &'a mut MmioBank) -> Self {
        Self {
            code,
            stack: vec![0u8; STACK_SIZE],
            mmio,
        }
    }

    fn stack_off(addr: u32) -> Option<usize> {
        let base = STACK_TOP - STACK_SIZE as u32;
        if addr >= base && addr < STACK_TOP {
            Some((addr - base) as usize)
        } else {
            None
        }
    }

    fn fetch_u16(&self, pc: u32) -> Result<u16, String> {
        let off = pc.wrapping_sub(CODE_BASE) as usize;
        if off + 2 > self.code.len() {
            return Err(format!("fetch_u16 out of bounds at pc=0x{pc:08x}"));
        }
        Ok(u16::from_le_bytes([self.code[off], self.code[off + 1]]))
    }

    fn fetch_u32(&self, pc: u32) -> Result<u32, String> {
        let off = pc.wrapping_sub(CODE_BASE) as usize;
        if off + 4 > self.code.len() {
            return Err(format!("fetch_u32 out of bounds at pc=0x{pc:08x}"));
        }
        Ok(u32::from_le_bytes([
            self.code[off],
            self.code[off + 1],
            self.code[off + 2],
            self.code[off + 3],
        ]))
    }

    fn load_u8(&mut self, addr: u32) -> u8 {
        if let Some(off) = Self::stack_off(addr) {
            self.stack[off]
        } else {
            self.mmio.read_u8(addr)
        }
    }

    fn load_u16(&mut self, addr: u32) -> u16 {
        if let Some(off) = Self::stack_off(addr) {
            u16::from_le_bytes([self.stack[off], self.stack[off + 1]])
        } else {
            self.mmio.read_u16(addr)
        }
    }

    fn load_u32(&mut self, addr: u32) -> u32 {
        if let Some(off) = Self::stack_off(addr) {
            u32::from_le_bytes([
                self.stack[off],
                self.stack[off + 1],
                self.stack[off + 2],
                self.stack[off + 3],
            ])
        } else {
            self.mmio.read_u32(addr)
        }
    }

    fn store_u8(&mut self, addr: u32, v: u8) {
        if let Some(off) = Self::stack_off(addr) {
            self.stack[off] = v;
        } else {
            self.mmio.write_u8(addr, v);
        }
    }

    fn store_u16(&mut self, addr: u32, v: u16) {
        if let Some(off) = Self::stack_off(addr) {
            self.stack[off..off + 2].copy_from_slice(&v.to_le_bytes());
        } else {
            self.mmio.write_u16(addr, v);
        }
    }

    fn store_u32(&mut self, addr: u32, v: u32) {
        if let Some(off) = Self::stack_off(addr) {
            self.stack[off..off + 4].copy_from_slice(&v.to_le_bytes());
        } else {
            self.mmio.write_u32(addr, v);
        }
    }
}

/// Execute emitted RV32IMAC or Thumb-2 machine code in memory against `mmio`.
pub fn emu_exec_i32(
    res: &CodegenResult,
    fn_name: &str,
    args: &[i32],
    mmio: &mut MmioBank,
) -> Result<i32, String> {
    let idx = res
        .func_names
        .iter()
        .position(|n| n == fn_name)
        .ok_or_else(|| format!("function '{fn_name}' not found"))?;
    let meta = res.metas[idx];
    if meta.status != 0 {
        return Err(format!("function '{fn_name}' failed codegen with status {}", meta.status));
    }
    let entry_pc = CODE_BASE + meta.code_offset;
    match res.abi {
        TargetAbi::Riscv32Imac => exec_rv32(&res.code, entry_pc, args, mmio),
        TargetAbi::Thumbv7em => exec_thumbv7m(&res.code, entry_pc, args, mmio, false),
        TargetAbi::Thumbv6m => exec_thumbv7m(&res.code, entry_pc, args, mmio, true),
        TargetAbi::XtensaEsp32s3 => {
            let slots: Vec<u32> = args.iter().map(|&v| v as u32).collect();
            let (a2, _) = exec_xtensa_slots(&res.code, entry_pc, &slots, mmio)?;
            Ok(a2 as i32)
        }
        other => Err(format!("emu_exec_i32 requires MCU TargetAbi (got {other:?})")),
    }
}

fn sext(val: u32, bits: u32) -> i32 {
    let shift = 32 - bits;
    ((val << shift) as i32) >> shift
}

/// Execute emitted RV32IMAC or Thumb-2/Thumb-1 machine code returning `(r0/a0, r1/a1)` as `u64`.
/// Supports up to 8 `u32` ABI slots (RV32: `a0..a7`; Thumb: `r0..r3` + stack `[sp+0..]`).
pub fn emu_exec_u64_slots(
    res: &CodegenResult,
    fn_name: &str,
    slots: &[u32],
    mmio: &mut MmioBank,
) -> Result<u64, String> {
    let idx = res
        .func_names
        .iter()
        .position(|n| n == fn_name)
        .ok_or_else(|| format!("function '{fn_name}' not found"))?;
    let meta = res.metas[idx];
    if meta.status != 0 {
        return Err(format!("function '{fn_name}' failed codegen with status {}", meta.status));
    }
    let entry_pc = CODE_BASE + meta.code_offset;
    let (lo, hi) = match res.abi {
        TargetAbi::Riscv32Imac => exec_rv32_slots(&res.code, entry_pc, slots, mmio)?,
        TargetAbi::Thumbv7em => {
            let (r0, r1, _) = exec_thumb_full(&res.code, entry_pc, slots, &[], mmio, false)?;
            (r0, r1)
        }
        TargetAbi::Thumbv6m => {
            let (r0, r1, _) = exec_thumb_full(&res.code, entry_pc, slots, &[], mmio, true)?;
            (r0, r1)
        }
        TargetAbi::XtensaEsp32s3 => exec_xtensa_slots(&res.code, entry_pc, slots, mmio)?,
        other => return Err(format!("emu_exec_u64_slots requires MCU TargetAbi (got {other:?})")),
    };
    Ok((lo as u64) | ((hi as u64) << 32))
}

/// Execute emitted `Thumbv7em` VFPv4-SP machine code returning `s0` as `f32`.
pub fn emu_exec_thumb_f32(
    res: &CodegenResult,
    fn_name: &str,
    int_args: &[u32],
    f32_args: &[f32],
    mmio: &mut MmioBank,
) -> Result<f32, String> {
    if res.abi != TargetAbi::Thumbv7em {
        return Err(format!("emu_exec_thumb_f32 requires Thumbv7em (got {:?})", res.abi));
    }
    let idx = res
        .func_names
        .iter()
        .position(|n| n == fn_name)
        .ok_or_else(|| format!("function '{fn_name}' not found"))?;
    let meta = res.metas[idx];
    if meta.status != 0 {
        return Err(format!("function '{fn_name}' failed codegen with status {}", meta.status));
    }
    let entry_pc = CODE_BASE + meta.code_offset;
    let (_, _, s0) = exec_thumb_full(&res.code, entry_pc, int_args, f32_args, mmio, false)?;
    Ok(s0)
}

/// Execute emitted `Thumbv7em` VFPv4-SP machine code taking `f32_args` in `s0..` and returning `r0` as `i32`.
pub fn emu_exec_thumb_f32_to_i32(
    res: &CodegenResult,
    fn_name: &str,
    int_args: &[u32],
    f32_args: &[f32],
    mmio: &mut MmioBank,
) -> Result<i32, String> {
    if res.abi != TargetAbi::Thumbv7em {
        return Err(format!(
            "emu_exec_thumb_f32_to_i32 requires Thumbv7em (got {:?})",
            res.abi
        ));
    }
    let idx = res
        .func_names
        .iter()
        .position(|n| n == fn_name)
        .ok_or_else(|| format!("function '{fn_name}' not found"))?;
    let meta = res.metas[idx];
    if meta.status != 0 {
        return Err(format!("function '{fn_name}' failed codegen with status {}", meta.status));
    }
    let entry_pc = CODE_BASE + meta.code_offset;
    let (r0, _, _) = exec_thumb_full(&res.code, entry_pc, int_args, f32_args, mmio, false)?;
    Ok(r0 as i32)
}

fn exec_rv32(code: &[u8], entry_pc: u32, args: &[i32], mmio: &mut MmioBank) -> Result<i32, String> {
    let slots: Vec<u32> = args.iter().map(|&a| a as u32).collect();
    let (lo, _) = exec_rv32_slots(code, entry_pc, &slots, mmio)?;
    Ok(lo as i32)
}

fn exec_rv32_slots(
    code: &[u8],
    entry_pc: u32,
    args: &[u32],
    mmio: &mut MmioBank,
) -> Result<(u32, u32), String> {
    let mut mem = EmuMem::new(code, mmio);
    let mut x = [0u32; 32];
    x[1] = SENTINEL_RET;
    x[2] = STACK_TOP;
    for (i, &a) in args.iter().take(8).enumerate() {
        x[10 + i] = a;
    }
    let mut pc = entry_pc;

    for _ in 0..MAX_STEPS {
        if pc == SENTINEL_RET {
            return Ok((x[10], x[11]));
        }
        x[0] = 0;
        let hw = mem.fetch_u16(pc)?;
        if (hw & 3) != 3 {
            // Compressed 16-bit RVC instruction
            let next_pc = pc + 2;
            if hw == 0x0001 {
                // c.nop
                pc = next_pc;
            } else if hw == 0x8082 {
                // c.jr ra (ret)
                pc = x[1] & !1;
            } else if (hw & 0xF003) == 0x8002 {
                // c.mv rd, rs2
                let rd = ((hw >> 7) & 31) as usize;
                let rs2 = ((hw >> 2) & 31) as usize;
                if rd != 0 {
                    x[rd] = x[rs2];
                }
                pc = next_pc;
            } else if (hw & 0xF003) == 0x9002 {
                // c.add rd, rs2
                let rd = ((hw >> 7) & 31) as usize;
                let rs2 = ((hw >> 2) & 31) as usize;
                if rd != 0 {
                    x[rd] = x[rd].wrapping_add(x[rs2]);
                }
                pc = next_pc;
            } else if (hw & 0xE003) == 0x4001 {
                // c.li rd, imm
                let rd = ((hw >> 7) & 31) as usize;
                let imm = sext((((hw >> 12) & 1) << 5 | ((hw >> 2) & 0x1F)) as u32, 6);
                if rd != 0 {
                    x[rd] = imm as u32;
                }
                pc = next_pc;
            } else if (hw & 0xE003) == 0x0001 {
                // c.addi rd, imm
                let rd = ((hw >> 7) & 31) as usize;
                let imm = sext((((hw >> 12) & 1) << 5 | ((hw >> 2) & 0x1F)) as u32, 6);
                if rd != 0 {
                    x[rd] = x[rd].wrapping_add(imm as u32);
                }
                pc = next_pc;
            } else if (hw & 0xEF83) == 0x6101 {
                // c.addi16sp imm
                let imm10 = (((hw >> 12) & 1) << 9)
                    | (((hw >> 3) & 3) << 7)
                    | (((hw >> 5) & 1) << 6)
                    | (((hw >> 2) & 1) << 5)
                    | (((hw >> 6) & 1) << 4);
                let imm = sext(imm10 as u32, 10);
                x[2] = x[2].wrapping_add(imm as u32);
                pc = next_pc;
            } else if (hw & 0xE003) == 0x6001 {
                // c.lui rd, imm6 (rd != 0, rd != 2)
                let rd = ((hw >> 7) & 31) as usize;
                let imm6 = (((hw >> 12) & 1) << 5) | ((hw >> 2) & 0x1F);
                let imm = sext(imm6 as u32, 6);
                if rd != 0 && rd != 2 {
                    x[rd] = (imm as u32).wrapping_shl(12);
                }
                pc = next_pc;
            } else if (hw & 0xE003) == 0x0002 {
                // c.slli rd, shamt
                let rd = ((hw >> 7) & 31) as usize;
                let sh = ((hw >> 2) & 31) as u32;
                if rd != 0 {
                    x[rd] = x[rd].wrapping_shl(sh);
                }
                pc = next_pc;
            } else if (hw & 0xE003) == 0x4002 {
                // c.lwsp rd, off(sp)
                let rd = ((hw >> 7) & 31) as usize;
                let off = (((hw >> 2) & 3) << 6) | (((hw >> 12) & 1) << 5) | (((hw >> 4) & 7) << 2);
                if rd != 0 {
                    x[rd] = mem.load_u32(x[2].wrapping_add(off as u32));
                }
                pc = next_pc;
            } else if (hw & 0xE003) == 0xC002 {
                // c.swsp rs2, off(sp)
                let rs2 = ((hw >> 2) & 31) as usize;
                let off = (((hw >> 7) & 3) << 6) | (((hw >> 9) & 15) << 2);
                mem.store_u32(x[2].wrapping_add(off as u32), x[rs2]);
                pc = next_pc;
            } else if (hw & 0xE003) == 0x4000 {
                // c.lw rd', off(rs1')
                let rs1 = (((hw >> 7) & 7) + 8) as usize;
                let rd = (((hw >> 2) & 7) + 8) as usize;
                let off = (((hw >> 5) & 1) << 6) | (((hw >> 10) & 7) << 3) | (((hw >> 6) & 1) << 2);
                x[rd] = mem.load_u32(x[rs1].wrapping_add(off as u32));
                pc = next_pc;
            } else if (hw & 0xE003) == 0xC000 {
                // c.sw rs2', off(rs1')
                let rs1 = (((hw >> 7) & 7) + 8) as usize;
                let rs2 = (((hw >> 2) & 7) + 8) as usize;
                let off = (((hw >> 5) & 1) << 6) | (((hw >> 10) & 7) << 3) | (((hw >> 6) & 1) << 2);
                mem.store_u32(x[rs1].wrapping_add(off as u32), x[rs2]);
                pc = next_pc;
            } else if (hw & 0xE803) == 0x8001 {
                // c.srli / c.srai rd', shamt
                let rd = (((hw >> 7) & 7) + 8) as usize;
                let sh = ((hw >> 2) & 31) as u32;
                if (hw & 0x0400) == 0 {
                    x[rd] = x[rd].wrapping_shr(sh);
                } else {
                    x[rd] = ((x[rd] as i32).wrapping_shr(sh)) as u32;
                }
                pc = next_pc;
            } else if (hw & 0xEC03) == 0x8801 {
                // c.andi rd', imm6
                let rd = (((hw >> 7) & 7) + 8) as usize;
                let imm = sext((((hw >> 12) & 1) << 5 | ((hw >> 2) & 0x1F)) as u32, 6);
                x[rd] &= imm as u32;
                pc = next_pc;
            } else if (hw & 0xFC03) == 0x8C01 {
                // c.sub / c.xor / c.or / c.and rd', rs2'
                let rd = (((hw >> 7) & 7) + 8) as usize;
                let rs2 = (((hw >> 2) & 7) + 8) as usize;
                match (hw >> 5) & 3 {
                    0 => x[rd] = x[rd].wrapping_sub(x[rs2]),
                    1 => x[rd] ^= x[rs2],
                    2 => x[rd] |= x[rs2],
                    _ => x[rd] &= x[rs2],
                }
                pc = next_pc;
            } else if (hw & 0xE003) == 0xA001 {
                // c.j imm12
                let imm12 = (((hw >> 12) & 1) << 11)
                    | (((hw >> 8) & 1) << 10)
                    | (((hw >> 9) & 3) << 8)
                    | (((hw >> 6) & 1) << 7)
                    | (((hw >> 7) & 1) << 6)
                    | (((hw >> 2) & 1) << 5)
                    | (((hw >> 11) & 1) << 4)
                    | (((hw >> 3) & 7) << 1);
                let off = sext(imm12 as u32, 12);
                pc = pc.wrapping_add(off as u32);
            } else if (hw & 0xC003) == 0xC001 {
                // c.beqz / c.bnez rs1', imm9
                let rs1 = (((hw >> 7) & 7) + 8) as usize;
                let imm9 = (((hw >> 12) & 1) << 8)
                    | (((hw >> 5) & 3) << 6)
                    | (((hw >> 2) & 1) << 5)
                    | (((hw >> 10) & 3) << 3)
                    | (((hw >> 3) & 3) << 1);
                let off = sext(imm9 as u32, 9);
                let is_bnez = (hw & 0x2000) != 0;
                if (is_bnez && x[rs1] != 0) || (!is_bnez && x[rs1] == 0) {
                    pc = pc.wrapping_add(off as u32);
                } else {
                    pc = next_pc;
                }
            } else {
                return Err(format!("unsupported RVC insn 0x{hw:04x} at pc=0x{pc:08x}"));
            }
            continue;
        }

        let insn = mem.fetch_u32(pc)?;
        let opcode = insn & 0x7F;
        let rd = ((insn >> 7) & 31) as usize;
        let f3 = (insn >> 12) & 7;
        let rs1 = ((insn >> 15) & 31) as usize;
        let rs2 = ((insn >> 20) & 31) as usize;
        let f7 = insn >> 25;
        let mut next_pc = pc + 4;

        match opcode {
            0x33 => {
                let a = x[rs1];
                let b = x[rs2];
                let res = match (f7, f3) {
                    (0x00, 0) => a.wrapping_add(b),
                    (0x20, 0) => a.wrapping_sub(b),
                    (0x01, 0) => a.wrapping_mul(b),
                    (0x01, 4) => {
                        let ia = a as i32;
                        let ib = b as i32;
                        if ib == 0 {
                            u32::MAX
                        } else if ia == i32::MIN && ib == -1 {
                            a
                        } else {
                            (ia / ib) as u32
                        }
                    }
                    (0x01, 3) => (((a as u64) * (b as u64)) >> 32) as u32, // mulhu
                    (0x01, 5) => {
                        if b == 0 { u32::MAX } else { a / b }
                    }
                    (0x01, 6) => {
                        let ia = a as i32;
                        let ib = b as i32;
                        if ib == 0 {
                            a
                        } else if ia == i32::MIN && ib == -1 {
                            0
                        } else {
                            (ia % ib) as u32
                        }
                    }
                    (0x01, 7) => {
                        if b == 0 { a } else { a % b }
                    }
                    (0x00, 1) => a.wrapping_shl(b & 31),
                    (0x00, 2) => ((a as i32) < (b as i32)) as u32,
                    (0x00, 3) => (a < b) as u32,
                    (0x00, 4) => a ^ b,
                    (0x00, 5) => a.wrapping_shr(b & 31),
                    (0x20, 5) => ((a as i32).wrapping_shr(b & 31)) as u32,
                    (0x00, 6) => a | b,
                    (0x00, 7) => a & b,
                    _ => return Err(format!("unsupported RV32 R-type 0x{insn:08x}")),
                };
                if rd != 0 {
                    x[rd] = res;
                }
            }
            0x13 => {
                let imm = sext(insn >> 20, 12);
                let shamt = (insn >> 20) & 31;
                let a = x[rs1];
                let res = match f3 {
                    0 => a.wrapping_add(imm as u32),
                    2 => ((a as i32) < imm) as u32,
                    3 => (a < imm as u32) as u32,
                    4 => a ^ imm as u32,
                    6 => a | imm as u32,
                    7 => a & imm as u32,
                    1 => a.wrapping_shl(shamt),
                    5 => {
                        if f7 == 0x20 {
                            ((a as i32).wrapping_shr(shamt)) as u32
                        } else {
                            a.wrapping_shr(shamt)
                        }
                    }
                    _ => return Err(format!("unsupported RV32 I-type 0x{insn:08x}")),
                };
                if rd != 0 {
                    x[rd] = res;
                }
            }
            0x03 => {
                let imm = sext(insn >> 20, 12);
                let addr = x[rs1].wrapping_add(imm as u32);
                let val = match f3 {
                    4 => mem.load_u8(addr) as u32,
                    5 => mem.load_u16(addr) as u32,
                    2 => mem.load_u32(addr),
                    _ => return Err(format!("unsupported RV32 load f3={f3}")),
                };
                if rd != 0 {
                    x[rd] = val;
                }
            }
            0x23 => {
                let imm12 = ((insn >> 25) << 5) | ((insn >> 7) & 0x1F);
                let imm = sext(imm12, 12);
                let addr = x[rs1].wrapping_add(imm as u32);
                match f3 {
                    0 => mem.store_u8(addr, x[rs2] as u8),
                    1 => mem.store_u16(addr, x[rs2] as u16),
                    2 => mem.store_u32(addr, x[rs2]),
                    _ => return Err(format!("unsupported RV32 store f3={f3}")),
                }
            }
            0x37 => {
                if rd != 0 {
                    x[rd] = insn & 0xFFFF_F000;
                }
            }
            0x63 => {
                let imm13 = (((insn >> 31) & 1) << 12)
                    | (((insn >> 7) & 1) << 11)
                    | (((insn >> 25) & 0x3F) << 5)
                    | (((insn >> 8) & 0xF) << 1);
                let off = sext(imm13, 13);
                let a = x[rs1];
                let b = x[rs2];
                let take = match f3 {
                    0 => a == b,
                    1 => a != b,
                    4 => (a as i32) < (b as i32),
                    5 => (a as i32) >= (b as i32),
                    6 => a < b,
                    7 => a >= b,
                    _ => return Err(format!("unsupported RV32 branch f3={f3}")),
                };
                if take {
                    next_pc = pc.wrapping_add(off as u32);
                }
            }
            0x0F => {
                // FENCE (MISC-MEM) — sequential emulator acts as full barrier
            }
            0x6F => {
                let imm21 = (((insn >> 31) & 1) << 20)
                    | (((insn >> 12) & 0xFF) << 12)
                    | (((insn >> 20) & 1) << 11)
                    | (((insn >> 21) & 0x3FF) << 1);
                let off = sext(imm21, 21);
                if rd != 0 {
                    x[rd] = pc + 4;
                }
                next_pc = pc.wrapping_add(off as u32);
            }
            _ => return Err(format!("unsupported RV32 opcode 0x{opcode:02x} (0x{insn:08x}) at pc=0x{pc:08x}")),
        }
        pc = next_pc;
    }
    Err("RV32 emulator step limit exceeded".into())
}

#[derive(Default, Clone, Copy)]
struct Apsr {
    n: bool,
    z: bool,
    c: bool,
    v: bool,
}

impl Apsr {
    fn set_nz(&mut self, v: u32) {
        self.n = (v as i32) < 0;
        self.z = v == 0;
    }

    fn set_sub(&mut self, a: u32, b: u32) {
        let (res, borrow) = a.overflowing_sub(b);
        let sa = (a as i32) < 0;
        let sb = (b as i32) < 0;
        let sr = (res as i32) < 0;
        self.n = sr;
        self.z = res == 0;
        self.c = !borrow;
        self.v = (sa != sb) && (sr != sa);
    }

    fn cond_passes(&self, cc: u8) -> bool {
        match cc & 0xF {
            0x0 => self.z,
            0x1 => !self.z,
            0x2 => self.c,
            0x3 => !self.c,
            0x4 => self.n,
            0x5 => !self.n,
            0x8 => self.c && !self.z,
            0x9 => !self.c || self.z,
            0xA => self.n == self.v,
            0xB => self.n != self.v,
            0xC => !self.z && (self.n == self.v),
            0xD => self.z || (self.n != self.v),
            0xE => true,
            _ => false,
        }
    }
}

fn exec_thumbv7m(
    code: &[u8],
    entry_pc: u32,
    args: &[i32],
    mmio: &mut MmioBank,
    strict_v6m: bool,
) -> Result<i32, String> {
    let slots: Vec<u32> = args.iter().map(|&a| a as u32).collect();
    let (r0, _, _) = exec_thumb_full(code, entry_pc, &slots, &[], mmio, strict_v6m)?;
    Ok(r0 as i32)
}

fn exec_thumb_full(
    code: &[u8],
    entry_pc: u32,
    args: &[u32],
    f32_args: &[f32],
    mmio: &mut MmioBank,
    strict_v6m: bool,
) -> Result<(u32, u32, f32), String> {
    let mut mem = EmuMem::new(code, mmio);
    let mut r = [0u32; 16];
    let mut s = [0.0f32; 16];
    r[13] = STACK_TOP - 64; // leave room for caller stack args at [sp + 0..]
    r[14] = SENTINEL_RET | 1;
    for (i, &a) in args.iter().take(4).enumerate() {
        r[i] = a;
    }
    for (i, &a) in args.iter().skip(4).take(8).enumerate() {
        mem.store_u32(r[13] + (i as u32) * 4, a);
    }
    for (i, &fv) in f32_args.iter().take(16).enumerate() {
        s[i] = fv;
    }
    let mut apsr = Apsr::default();
    let mut pc = entry_pc & !1;
    let mut it_queue: Vec<u8> = Vec::new(); // condition codes for upcoming instructions

    for _ in 0..MAX_STEPS {
        if pc == SENTINEL_RET {
            return Ok((r[0], r[1], s[0]));
        }
        let in_it = !it_queue.is_empty();
        let cond_exec = if in_it {
            apsr.cond_passes(it_queue.remove(0))
        } else {
            true
        };
        let apsr_before = apsr;

        let hw1 = mem.fetch_u16(pc)?;
        let is_t32 = matches!(hw1 >> 11, 0b11101 | 0b11110 | 0b11111);

        if !is_t32 {
            let next_pc = pc + 2;
            let is_cmp16 = (hw1 & 0xFFC0) == 0x4280
                || (hw1 & 0xF800) == 0x2800
                || (hw1 & 0xFF00) == 0x4500;
            if !cond_exec {
                pc = next_pc;
                continue;
            }
            if hw1 == 0xBF00 {
                // nop
                pc = next_pc;
            } else if (hw1 & 0xFF00) == 0xBF00 {
                if strict_v6m {
                    return Err(format!("illegal Thumb-2 IT insn 0x{hw1:04x} on ARMv6-M at pc=0x{pc:08x}"));
                }
                // IT block (ARMv7-M Table A7-3: bit 3 == firstcond[0] for T, !firstcond[0] for E)
                let firstcond = ((hw1 >> 4) & 0xF) as u8;
                let mask = (hw1 & 0xF) as u8;
                if (mask & 0x7) == 0b100 {
                    it_queue.push(firstcond);
                    let second = if (mask >> 3) == (firstcond & 1) {
                        firstcond
                    } else {
                        firstcond ^ 1
                    };
                    it_queue.push(second);
                } else if mask == 0b1000 {
                    it_queue.push(firstcond);
                } else {
                    return Err(format!("unsupported IT mask 0x{mask:x}"));
                }
                pc = next_pc;
            } else if hw1 == 0x4770 {
                // bx lr
                pc = r[14] & !1;
            } else if (hw1 & 0xF800) == 0x2000 {
                // movs rd, #imm8
                let rd = ((hw1 >> 8) & 7) as usize;
                let imm = (hw1 & 0xFF) as u32;
                r[rd] = imm;
                apsr.set_nz(r[rd]);
                pc = next_pc;
            } else if (hw1 & 0xF800) == 0x3000 {
                // adds rd, #imm8
                let rd = ((hw1 >> 8) & 7) as usize;
                r[rd] = r[rd].wrapping_add((hw1 & 0xFF) as u32);
                apsr.set_nz(r[rd]);
                pc = next_pc;
            } else if (hw1 & 0xF800) == 0x3800 {
                // subs rd, #imm8
                let rd = ((hw1 >> 8) & 7) as usize;
                r[rd] = r[rd].wrapping_sub((hw1 & 0xFF) as u32);
                apsr.set_nz(r[rd]);
                pc = next_pc;
            } else if (hw1 & 0xFE00) == 0x1800 {
                // adds rd, rn, rm
                let rd = (hw1 & 7) as usize;
                let rn = ((hw1 >> 3) & 7) as usize;
                let rm = ((hw1 >> 6) & 7) as usize;
                r[rd] = r[rn].wrapping_add(r[rm]);
                apsr.set_nz(r[rd]);
                pc = next_pc;
            } else if (hw1 & 0xFE00) == 0x1A00 {
                // subs rd, rn, rm
                let rd = (hw1 & 7) as usize;
                let rn = ((hw1 >> 3) & 7) as usize;
                let rm = ((hw1 >> 6) & 7) as usize;
                r[rd] = r[rn].wrapping_sub(r[rm]);
                apsr.set_nz(r[rd]);
                pc = next_pc;
            } else if (hw1 & 0xFE00) == 0x1C00 {
                // adds rd, rn, #imm3
                let rd = (hw1 & 7) as usize;
                let rn = ((hw1 >> 3) & 7) as usize;
                let imm = ((hw1 >> 6) & 7) as u32;
                r[rd] = r[rn].wrapping_add(imm);
                apsr.set_nz(r[rd]);
                pc = next_pc;
            } else if (hw1 & 0xFE00) == 0x1E00 {
                // subs rd, rn, #imm3
                let rd = (hw1 & 7) as usize;
                let rn = ((hw1 >> 3) & 7) as usize;
                let imm = ((hw1 >> 6) & 7) as u32;
                r[rd] = r[rn].wrapping_sub(imm);
                apsr.set_nz(r[rd]);
                pc = next_pc;
            } else if (hw1 & 0xF800) == 0x0000 {
                // lsls rd, rn, #imm5
                let rd = (hw1 & 7) as usize;
                let rn = ((hw1 >> 3) & 7) as usize;
                let sh = ((hw1 >> 6) & 31) as u32;
                r[rd] = r[rn].wrapping_shl(sh);
                apsr.set_nz(r[rd]);
                pc = next_pc;
            } else if (hw1 & 0xF800) == 0x0800 {
                // lsrs rd, rn, #imm5
                let rd = (hw1 & 7) as usize;
                let rn = ((hw1 >> 3) & 7) as usize;
                let sh = ((hw1 >> 6) & 31) as u32;
                r[rd] = if sh == 0 { 0 } else { r[rn].wrapping_shr(sh) };
                apsr.set_nz(r[rd]);
                pc = next_pc;
            } else if (hw1 & 0xF800) == 0x1000 {
                // asrs rd, rn, #imm5
                let rd = (hw1 & 7) as usize;
                let rn = ((hw1 >> 3) & 7) as usize;
                let sh = ((hw1 >> 6) & 31) as u32;
                r[rd] = if sh == 0 {
                    ((r[rn] as i32) >> 31) as u32
                } else {
                    ((r[rn] as i32).wrapping_shr(sh)) as u32
                };
                apsr.set_nz(r[rd]);
                pc = next_pc;
            } else if (hw1 & 0xFFC0) == 0x4000 {
                let rd = (hw1 & 7) as usize;
                let rm = ((hw1 >> 3) & 7) as usize;
                r[rd] &= r[rm];
                apsr.set_nz(r[rd]);
                pc = next_pc;
            } else if (hw1 & 0xFFC0) == 0x4040 {
                let rd = (hw1 & 7) as usize;
                let rm = ((hw1 >> 3) & 7) as usize;
                r[rd] ^= r[rm];
                apsr.set_nz(r[rd]);
                pc = next_pc;
            } else if (hw1 & 0xFFC0) == 0x4080 {
                // lsls rdn, rm (Thumb-1)
                let rd = (hw1 & 7) as usize;
                let rm = ((hw1 >> 3) & 7) as usize;
                let sh = r[rm] & 0xFF;
                r[rd] = if sh >= 32 { 0 } else { r[rd] << sh };
                apsr.set_nz(r[rd]);
                pc = next_pc;
            } else if (hw1 & 0xFFC0) == 0x40C0 {
                // lsrs rdn, rm (Thumb-1)
                let rd = (hw1 & 7) as usize;
                let rm = ((hw1 >> 3) & 7) as usize;
                let sh = r[rm] & 0xFF;
                r[rd] = if sh >= 32 { 0 } else { r[rd] >> sh };
                apsr.set_nz(r[rd]);
                pc = next_pc;
            } else if (hw1 & 0xFFC0) == 0x4100 {
                // asrs rdn, rm (Thumb-1)
                let rd = (hw1 & 7) as usize;
                let rm = ((hw1 >> 3) & 7) as usize;
                let sh = r[rm] & 0xFF;
                r[rd] = if sh >= 32 {
                    ((r[rd] as i32) >> 31) as u32
                } else {
                    ((r[rd] as i32) >> sh) as u32
                };
                apsr.set_nz(r[rd]);
                pc = next_pc;
            } else if (hw1 & 0xFFC0) == 0x41C0 {
                // rors rdn, rm (Thumb-1)
                let rd = (hw1 & 7) as usize;
                let rm = ((hw1 >> 3) & 7) as usize;
                r[rd] = r[rd].rotate_right(r[rm] & 31);
                apsr.set_nz(r[rd]);
                pc = next_pc;
            } else if (hw1 & 0xFFC0) == 0x4240 {
                // rsbs rd, rn, #0
                let rd = (hw1 & 7) as usize;
                let rn = ((hw1 >> 3) & 7) as usize;
                r[rd] = 0u32.wrapping_sub(r[rn]);
                apsr.set_nz(r[rd]);
                pc = next_pc;
            } else if (hw1 & 0xFFC0) == 0x4280 {
                // cmp rn, rm (low regs)
                let rn = (hw1 & 7) as usize;
                let rm = ((hw1 >> 3) & 7) as usize;
                apsr.set_sub(r[rn], r[rm]);
                pc = next_pc;
            } else if (hw1 & 0xFFC0) == 0x4300 {
                let rd = (hw1 & 7) as usize;
                let rm = ((hw1 >> 3) & 7) as usize;
                r[rd] |= r[rm];
                apsr.set_nz(r[rd]);
                pc = next_pc;
            } else if (hw1 & 0xFFC0) == 0x4340 {
                // muls rdm, rn
                let rd = (hw1 & 7) as usize;
                let rn = ((hw1 >> 3) & 7) as usize;
                r[rd] = r[rd].wrapping_mul(r[rn]);
                apsr.set_nz(r[rd]);
                pc = next_pc;
            } else if (hw1 & 0xFFC0) == 0x4380 {
                // bics rd, rm (Thumb-1)
                let rd = (hw1 & 7) as usize;
                let rm = ((hw1 >> 3) & 7) as usize;
                r[rd] &= !r[rm];
                apsr.set_nz(r[rd]);
                pc = next_pc;
            } else if (hw1 & 0xFFC0) == 0x43C0 {
                // mvns rd, rm (Thumb-1)
                let rd = (hw1 & 7) as usize;
                let rm = ((hw1 >> 3) & 7) as usize;
                r[rd] = !r[rm];
                apsr.set_nz(r[rd]);
                pc = next_pc;
            } else if (hw1 & 0xFFC0) == 0xB2C0 {
                // uxtb rd, rm (Thumb-1)
                let rd = (hw1 & 7) as usize;
                let rm = ((hw1 >> 3) & 7) as usize;
                r[rd] = r[rm] & 0xFF;
                pc = next_pc;
            } else if (hw1 & 0xFFC0) == 0xB280 {
                // uxth rd, rm (Thumb-1)
                let rd = (hw1 & 7) as usize;
                let rm = ((hw1 >> 3) & 7) as usize;
                r[rd] = r[rm] & 0xFFFF;
                pc = next_pc;
            } else if (hw1 & 0xF800) == 0x4800 {
                // ldr rt, [pc, #imm8*4] (literal pool inside code section!)
                let rt = ((hw1 >> 8) & 7) as usize;
                let off = ((hw1 & 0xFF) as u32) << 2;
                let addr = ((pc + 4) & !3).wrapping_add(off);
                r[rt] = mem.fetch_u32(addr)?;
                pc = next_pc;
            } else if (hw1 & 0xFF00) == 0x4400 {
                // add rd, rm (high/low reg)
                let rd = ((((hw1 >> 7) & 1) << 3) | (hw1 & 7)) as usize;
                let rm = ((hw1 >> 3) & 0xF) as usize;
                r[rd] = r[rd].wrapping_add(r[rm]);
                pc = next_pc;
            } else if (hw1 & 0xF800) == 0x6000 {
                let rt = (hw1 & 7) as usize;
                let rn = ((hw1 >> 3) & 7) as usize;
                let off = (((hw1 >> 6) & 31) as u32) << 2;
                mem.store_u32(r[rn].wrapping_add(off), r[rt]);
                pc = next_pc;
            } else if (hw1 & 0xF800) == 0x6800 {
                let rt = (hw1 & 7) as usize;
                let rn = ((hw1 >> 3) & 7) as usize;
                let off = (((hw1 >> 6) & 31) as u32) << 2;
                r[rt] = mem.load_u32(r[rn].wrapping_add(off));
                pc = next_pc;
            } else if (hw1 & 0xF800) == 0x7000 {
                let rt = (hw1 & 7) as usize;
                let rn = ((hw1 >> 3) & 7) as usize;
                let off = ((hw1 >> 6) & 31) as u32;
                mem.store_u8(r[rn].wrapping_add(off), r[rt] as u8);
                pc = next_pc;
            } else if (hw1 & 0xF800) == 0x7800 {
                let rt = (hw1 & 7) as usize;
                let rn = ((hw1 >> 3) & 7) as usize;
                let off = ((hw1 >> 6) & 31) as u32;
                r[rt] = mem.load_u8(r[rn].wrapping_add(off)) as u32;
                pc = next_pc;
            } else if (hw1 & 0xF800) == 0x8000 {
                let rt = (hw1 & 7) as usize;
                let rn = ((hw1 >> 3) & 7) as usize;
                let off = (((hw1 >> 6) & 31) as u32) << 1;
                mem.store_u16(r[rn].wrapping_add(off), r[rt] as u16);
                pc = next_pc;
            } else if (hw1 & 0xF800) == 0x8800 {
                let rt = (hw1 & 7) as usize;
                let rn = ((hw1 >> 3) & 7) as usize;
                let off = (((hw1 >> 6) & 31) as u32) << 1;
                r[rt] = mem.load_u16(r[rn].wrapping_add(off)) as u32;
                pc = next_pc;
            } else if (hw1 & 0xF800) == 0x9000 {
                // str rt, [sp, #imm8*4] (Thumb-1)
                let rt = ((hw1 >> 8) & 7) as usize;
                let off = ((hw1 & 0xFF) as u32) << 2;
                mem.store_u32(r[13].wrapping_add(off), r[rt]);
                pc = next_pc;
            } else if (hw1 & 0xF800) == 0x9800 {
                // ldr rt, [sp, #imm8*4] (Thumb-1)
                let rt = ((hw1 >> 8) & 7) as usize;
                let off = ((hw1 & 0xFF) as u32) << 2;
                r[rt] = mem.load_u32(r[13].wrapping_add(off));
                pc = next_pc;
            } else if (hw1 & 0xF000) == 0xD000 && ((hw1 >> 8) & 0xF) < 0xE {
                // b<cc>.n
                let cc = ((hw1 >> 8) & 0xF) as u8;
                let off = sext(((hw1 & 0xFF) as u32) << 1, 9);
                pc = if apsr.cond_passes(cc) {
                    (pc + 4).wrapping_add(off as u32)
                } else {
                    next_pc
                };
            } else if (hw1 & 0xF800) == 0xE000 {
                // b.n
                let off = sext(((hw1 & 0x7FF) as u32) << 1, 12);
                pc = (pc + 4).wrapping_add(off as u32);
            } else if (hw1 & 0xF800) == 0x2800 {
                // cmp rn, #imm8
                let rn = ((hw1 >> 8) & 7) as usize;
                let imm = (hw1 & 0xFF) as u32;
                apsr.set_sub(r[rn], imm);
                pc = next_pc;
            } else if (hw1 & 0xFF00) == 0x4500 {
                // cmp rn, rm
                let rn = ((((hw1 >> 7) & 1) << 3) | (hw1 & 7)) as usize;
                let rm = ((hw1 >> 3) & 0xF) as usize;
                apsr.set_sub(r[rn], r[rm]);
                pc = next_pc;
            } else if (hw1 & 0xFF00) == 0x4600 {
                // mov rd, rm
                let rd = ((((hw1 >> 7) & 1) << 3) | (hw1 & 7)) as usize;
                let rm = ((hw1 >> 3) & 0xF) as usize;
                r[rd] = r[rm];
                pc = next_pc;
            } else if (hw1 & 0xFE00) == 0xB400 {
                // push {r0..r7, lr?}
                let mut mask = hw1 & 0xFF;
                if (hw1 & 0x0100) != 0 {
                    mask |= 1 << 14;
                }
                for reg in (0..15).rev() {
                    if (mask & (1 << reg)) != 0 {
                        r[13] = r[13].wrapping_sub(4);
                        mem.store_u32(r[13], r[reg]);
                    }
                }
                pc = next_pc;
            } else if (hw1 & 0xFE00) == 0xBC00 {
                // pop {r0..r7, pc?}
                let mut mask = hw1 & 0xFF;
                if (hw1 & 0x0100) != 0 {
                    mask |= 1 << 15;
                }
                let mut jumped = false;
                for reg in 0..16 {
                    if (mask & (1 << reg)) != 0 {
                        let v = mem.load_u32(r[13]);
                        r[13] = r[13].wrapping_add(4);
                        if reg == 15 {
                            pc = v & !1;
                            jumped = true;
                        } else {
                            r[reg] = v;
                        }
                    }
                }
                if !jumped {
                    pc = next_pc;
                }
            } else if (hw1 & 0xFF80) == 0xB080 {
                // sub sp, #imm7*4
                r[13] = r[13].wrapping_sub(((hw1 & 0x7F) as u32) << 2);
                pc = next_pc;
            } else if (hw1 & 0xFF80) == 0xB000 {
                // add sp, #imm7*4
                r[13] = r[13].wrapping_add(((hw1 & 0x7F) as u32) << 2);
                pc = next_pc;
            } else {
                return Err(format!("unsupported Thumb-16 insn 0x{hw1:04x} at pc=0x{pc:08x}"));
            }
            if in_it && !is_cmp16 {
                // ARMv7-M A7.3: 16-bit non-compare ALU instructions inside IT do not update APSR.
                apsr = apsr_before;
            }
            continue;
        }

        let hw2 = mem.fetch_u16(pc + 2)?;
        if strict_v6m {
            let is_bl = (hw1 & 0xF800) == 0xF000 && (hw2 & 0xD000) == 0xD000;
            let is_dmb = hw1 == 0xF3BF && (hw2 & 0xFFF0) == 0x8F50;
            if !is_bl && !is_dmb {
                return Err(format!(
                    "illegal 32-bit Thumb-2 insn 0x{hw1:04x}_0x{hw2:04x} on ARMv6-M at pc=0x{pc:08x}"
                ));
            }
        }
        let mut next_pc = pc + 4;
        if !cond_exec {
            pc = next_pc;
            continue;
        }

        let rn = (hw1 & 0xF) as usize;
        let rd = ((hw2 >> 8) & 0xF) as usize;
        let rm = (hw2 & 0xF) as usize;

        if (hw1 & 0xFBF0) == 0xF240 || (hw1 & 0xFBF0) == 0xF2C0 {
            // movw / movt
            let imm16 = (((hw1 & 0xF) << 12)
                | (((hw1 >> 10) & 1) << 11)
                | (((hw2 >> 12) & 7) << 8)
                | (hw2 & 0xFF)) as u32;
            if (hw1 & 0x0080) == 0 {
                r[rd] = imm16;
            } else {
                r[rd] = (r[rd] & 0x0000_FFFF) | (imm16 << 16);
            }
        } else if hw1 == 0xE92D {
            // push.w {mask16}
            for reg in (0..16).rev() {
                if (hw2 & (1 << reg)) != 0 {
                    r[13] = r[13].wrapping_sub(4);
                    mem.store_u32(r[13], r[reg]);
                }
            }
        } else if hw1 == 0xE8BD {
            // pop.w {mask16}
            let mut jumped = false;
            for reg in 0..16 {
                if (hw2 & (1 << reg)) != 0 {
                    let v = mem.load_u32(r[13]);
                    r[13] = r[13].wrapping_add(4);
                    if reg == 15 {
                        next_pc = v & !1;
                        jumped = true;
                    } else {
                        r[reg] = v;
                    }
                }
            }
            let _ = jumped;
        } else if hw1 == 0xF84D && (hw2 & 0x0FFF) == 0x0D04 {
            // str rt, [sp, #-4]!
            let rt = ((hw2 >> 12) & 0xF) as usize;
            r[13] = r[13].wrapping_sub(4);
            mem.store_u32(r[13], r[rt]);
        } else if hw1 == 0xF85D && (hw2 & 0x0FFF) == 0x0B04 {
            // ldr rt, [sp], #4
            let rt = ((hw2 >> 12) & 0xF) as usize;
            r[rt] = mem.load_u32(r[13]);
            r[13] = r[13].wrapping_add(4);
        } else if (hw1 & 0xFFF0) == 0xEB00 {
            r[rd] = r[rn].wrapping_add(r[rm]);
        } else if (hw1 & 0xFFF0) == 0xEBA0 {
            r[rd] = r[rn].wrapping_sub(r[rm]);
        } else if hw1 == 0xEA4F && ((hw2 >> 4) & 3) == 3 {
            // ror.w rd, rm, #imm5 (must precede orr.w since 0xEA4F & 0xFFF0 == 0xEA40)
            let sh = (((hw2 >> 12) & 7) << 2) | ((hw2 >> 6) & 3);
            r[rd] = r[rm].rotate_right(sh as u32);
        } else if (hw1 & 0xFFF0) == 0xEA00 {
            r[rd] = r[rn] & r[rm];
        } else if (hw1 & 0xFFF0) == 0xEA20 {
            // bic.w rd, rn, rm
            r[rd] = r[rn] & !r[rm];
        } else if (hw1 & 0xFFF0) == 0xEA40 {
            r[rd] = r[rn] | r[rm];
        } else if (hw1 & 0xFFF0) == 0xEA80 {
            r[rd] = r[rn] ^ r[rm];
        } else if (hw1 & 0xFBF0) == 0xF000 && (hw2 & 0x8000) == 0 {
            // and.w rd, rn, #imm8 (i=0, imm3=0)
            r[rd] = r[rn] & (hw2 & 0xFF) as u32;
        } else if (hw1 & 0xFBF0) == 0xF040 && (hw2 & 0x8000) == 0 {
            // orr.w rd, rn, #imm8
            r[rd] = r[rn] | (hw2 & 0xFF) as u32;
        } else if (hw1 & 0xFBF0) == 0xF080 && (hw2 & 0x8000) == 0 {
            // eor.w rd, rn, #imm8
            r[rd] = r[rn] ^ (hw2 & 0xFF) as u32;
        } else if (hw1 & 0xFFF0) == 0xF1C0 && (hw2 & 0xF0FF) == 0 {
            // rsb.w rd, rn, #0
            r[rd] = 0u32.wrapping_sub(r[rn]);
        } else if (hw1 & 0xFFF0) == 0xF1B0 && ((hw2 >> 8) & 0xF) == 0xF {
            // cmp.w rn, #imm8
            apsr.set_sub(r[rn], (hw2 & 0xFF) as u32);
        } else if (hw1 & 0xFFF0) == 0xFB00 && (hw2 & 0xF0F0) == 0xF000 {
            // mul rd, rn, rm
            r[rd] = r[rn].wrapping_mul(r[rm]);
        } else if (hw1 & 0xFFF0) == 0xFB00 && (hw2 & 0x00F0) == 0x0010 {
            // mls rd, rn, rm, ra
            let ra = ((hw2 >> 12) & 0xF) as usize;
            r[rd] = r[ra].wrapping_sub(r[rn].wrapping_mul(r[rm]));
        } else if (hw1 & 0xFFF0) == 0xFBB0 && (hw2 & 0xF0F0) == 0xF0F0 {
            // udiv rd, rn, rm
            let a = r[rn];
            let b = r[rm];
            r[rd] = if b == 0 { 0 } else { a / b };
        } else if hw1 == 0xF3BF && (hw2 & 0xFFF0) == 0x8F50 {
            // dmb (full barrier in sequential emulator)
        } else if (hw1 & 0xFFF0) == 0xFB90 && (hw2 & 0xF0F0) == 0xF0F0 {
            // sdiv rd, rn, rm
            let a = r[rn] as i32;
            let b = r[rm] as i32;
            r[rd] = if b == 0 {
                0
            } else if a == i32::MIN && b == -1 {
                r[rn]
            } else {
                (a / b) as u32
            };
        } else if hw1 == 0xFA5F && (hw2 & 0xF0F0) == 0xF080 {
            // uxtb.w rd, rm
            r[rd] = r[rm] & 0xFF;
        } else if hw1 == 0xFA1F && (hw2 & 0xF0F0) == 0xF080 {
            // uxth.w rd, rm
            r[rd] = r[rm] & 0xFFFF;
        } else if (hw1 & 0xFFF0) == 0xFA00 {
            r[rd] = r[rn].wrapping_shl(r[rm] & 255);
        } else if (hw1 & 0xFFF0) == 0xFA20 {
            r[rd] = r[rn].wrapping_shr(r[rm] & 255);
        } else if (hw1 & 0xFFF0) == 0xFA40 {
            r[rd] = ((r[rn] as i32).wrapping_shr(r[rm] & 255)) as u32;
        } else if (hw1 & 0xFFF0) == 0xF890 {
            let rt = ((hw2 >> 12) & 0xF) as usize;
            let off = (hw2 & 0xFFF) as u32;
            r[rt] = mem.load_u8(r[rn].wrapping_add(off)) as u32;
        } else if (hw1 & 0xFFF0) == 0xF8B0 {
            let rt = ((hw2 >> 12) & 0xF) as usize;
            let off = (hw2 & 0xFFF) as u32;
            r[rt] = mem.load_u16(r[rn].wrapping_add(off)) as u32;
        } else if (hw1 & 0xFFF0) == 0xF8D0 {
            let rt = ((hw2 >> 12) & 0xF) as usize;
            let off = (hw2 & 0xFFF) as u32;
            r[rt] = mem.load_u32(r[rn].wrapping_add(off));
        } else if (hw1 & 0xFFF0) == 0xF880 {
            let rt = ((hw2 >> 12) & 0xF) as usize;
            let off = (hw2 & 0xFFF) as u32;
            mem.store_u8(r[rn].wrapping_add(off), r[rt] as u8);
        } else if (hw1 & 0xFFF0) == 0xF8A0 {
            let rt = ((hw2 >> 12) & 0xF) as usize;
            let off = (hw2 & 0xFFF) as u32;
            mem.store_u16(r[rn].wrapping_add(off), r[rt] as u16);
        } else if (hw1 & 0xFFF0) == 0xF8C0 {
            let rt = ((hw2 >> 12) & 0xF) as usize;
            let off = (hw2 & 0xFFF) as u32;
            mem.store_u32(r[rn].wrapping_add(off), r[rt]);
        } else if (hw1 & 0xF800) == 0xF000 && (hw2 & 0xD000) == 0x8000 {
            // T3 B<c>.W
            let cc = ((hw1 >> 6) & 0xF) as u8;
            if apsr.cond_passes(cc) {
                let s = ((hw1 >> 10) & 1) as u32;
                let j1 = ((hw2 >> 13) & 1) as u32;
                let j2 = ((hw2 >> 11) & 1) as u32;
                let imm6 = (hw1 & 0x3F) as u32;
                let imm11 = (hw2 & 0x7FF) as u32;
                let raw = (s << 20) | (j2 << 19) | (j1 << 18) | (imm6 << 12) | (imm11 << 1);
                let off = sext(raw, 21);
                next_pc = (pc + 4).wrapping_add(off as u32);
            }
        } else if (hw1 & 0xFFF0) == 0xFBA0 {
            // umull rd_lo, rd_hi, rn, rm
            let rd_lo = ((hw2 >> 12) & 0xF) as usize;
            let prod = (r[rn] as u64).wrapping_mul(r[rm] as u64);
            r[rd_lo] = prod as u32;
            r[rd] = (prod >> 32) as u32;
        } else if (hw1 & 0xFFF0) == 0xEE00 && (hw2 & 0x0F7F) == 0x0A10 {
            // vmov s<sn>, rt
            let rt = ((hw2 >> 12) & 0xF) as usize;
            let sn = (((hw1 & 0xF) << 1) | ((hw2 >> 7) & 1)) as usize;
            if sn < 16 {
                s[sn] = f32::from_bits(r[rt]);
            }
        } else if (hw1 & 0xFFF0) == 0xEE10 && (hw2 & 0x0F7F) == 0x0A10 {
            // vmov rt, s<sn>
            let rt = ((hw2 >> 12) & 0xF) as usize;
            let sn = (((hw1 & 0xF) << 1) | ((hw2 >> 7) & 1)) as usize;
            if sn < 16 {
                r[rt] = s[sn].to_bits();
            }
        } else if hw1 == 0xEE30 && hw2 == 0x0A20 {
            s[0] = s[0] + s[1];
        } else if hw1 == 0xEE30 && hw2 == 0x0A60 {
            s[0] = s[0] - s[1];
        } else if hw1 == 0xEE20 && hw2 == 0x0A20 {
            s[0] = s[0] * s[1];
        } else if hw1 == 0xEE80 && hw2 == 0x0A20 {
            s[0] = s[0] / s[1];
        } else if hw1 == 0xEEB8 && hw2 == 0x0AC0 {
            s[0] = f32::from_bits(((s[0].to_bits() as i32) as f32).to_bits());
        } else if hw1 == 0xEEBD && hw2 == 0x0AC0 {
            let fv = s[0];
            let iv = if fv.is_nan() {
                0i32
            } else if fv >= i32::MAX as f32 {
                i32::MAX
            } else if fv <= i32::MIN as f32 {
                i32::MIN
            } else {
                fv as i32
            };
            s[0] = f32::from_bits(iv as u32);
        } else if hw1 == 0xEEB4 && hw2 == 0x0A60 {
            // vcmp.f32 s0, s1
            let a = s[0];
            let b = s[1];
            if a.is_nan() || b.is_nan() {
                apsr.n = false;
                apsr.z = false;
                apsr.c = true;
                apsr.v = true;
            } else if a == b {
                apsr.n = false;
                apsr.z = true;
                apsr.c = true;
                apsr.v = false;
            } else if a < b {
                apsr.n = true;
                apsr.z = false;
                apsr.c = false;
                apsr.v = false;
            } else {
                apsr.n = false;
                apsr.z = false;
                apsr.c = true;
                apsr.v = false;
            }
        } else if hw1 == 0xEEF1 && hw2 == 0xFA10 {
            // vmrs APSR_nzcv, FPSCR
        } else if (hw1 & 0xF800) == 0xF000 && ((hw2 & 0xD000) == 0x9000 || (hw2 & 0xD000) == 0xD000) {
            // T4 B.W / T1 BL
            let is_link = (hw2 & 0x4000) != 0;
            let s = ((hw1 >> 10) & 1) as u32;
            let j1 = ((hw2 >> 13) & 1) as u32;
            let j2 = ((hw2 >> 11) & 1) as u32;
            let i1 = (!(j1 ^ s)) & 1;
            let i2 = (!(j2 ^ s)) & 1;
            let imm10 = (hw1 & 0x3FF) as u32;
            let imm11 = (hw2 & 0x7FF) as u32;
            let raw = (s << 24) | (i1 << 23) | (i2 << 22) | (imm10 << 12) | (imm11 << 1);
            let off = sext(raw, 25);
            if is_link {
                r[14] = (pc + 4) | 1;
            }
            next_pc = (pc + 4).wrapping_add(off as u32);
        } else {
            return Err(format!(
                "unsupported Thumb-32 insn 0x{hw1:04x}_0x{hw2:04x} at pc=0x{pc:08x}"
            ));
        }
        pc = next_pc;
    }
    Err("Thumb-2 emulator step limit exceeded".into())
}

/// Software emulator for emitted Tensilica Xtensa LX7 (Windowed ABI) code.
fn exec_xtensa_slots(
    code: &[u8],
    entry_pc: u32,
    slots: &[u32],
    mmio: &mut MmioBank,
) -> Result<(u32, u32), String> {
    // Poison uninitialized stack memory (including [sp+0..16) register-window save area)
    // so reads from skipped/unallocated vregs can never silently pass emulation.
    let mut mem = vec![0xA5u8; STACK_SIZE];
    let stack_base = STACK_TOP - STACK_SIZE as u32;
    let mut sp = STACK_TOP - 64;
    let stack_offset = |addr: u32| -> Option<usize> {
        if addr >= stack_base && addr < STACK_TOP {
            Some((addr - stack_base) as usize)
        } else {
            None
        }
    };
    let read_u8 = |pc: u32| -> Result<u8, String> {
        let off = pc.wrapping_sub(CODE_BASE) as usize;
        code.get(off)
            .copied()
            .ok_or_else(|| format!("Xtensa fetch OOB at 0x{pc:08x}"))
    };
    let load_u8 = |addr: u32, mem: &[u8], mmio: &mut MmioBank| -> Result<u8, String> {
        if let Some(o) = stack_offset(addr) {
            return Ok(mem[o]);
        }
        Ok(mmio.read_u8(addr))
    };
    let load_u16 = |addr: u32, mem: &[u8], mmio: &mut MmioBank| -> Result<u16, String> {
        if let Some(o) = stack_offset(addr) {
            return Ok(u16::from_le_bytes([mem[o], mem[o + 1]]));
        }
        Ok(mmio.read_u16(addr))
    };
    let load_u32 = |addr: u32, mem: &[u8], mmio: &mut MmioBank| -> Result<u32, String> {
        if addr >= CODE_BASE && addr + 4 <= CODE_BASE + code.len() as u32 {
            let o = (addr - CODE_BASE) as usize;
            return Ok(u32::from_le_bytes([code[o], code[o + 1], code[o + 2], code[o + 3]]));
        }
        if let Some(o) = stack_offset(addr) {
            return Ok(u32::from_le_bytes([mem[o], mem[o + 1], mem[o + 2], mem[o + 3]]));
        }
        Ok(mmio.read_u32(addr))
    };
    let store_u8 = |addr: u32, val: u8, mem: &mut [u8], mmio: &mut MmioBank| {
        if let Some(o) = stack_offset(addr) {
            mem[o] = val;
        } else {
            mmio.write_u8(addr, val);
        }
    };
    let store_u16 = |addr: u32, val: u16, mem: &mut [u8], mmio: &mut MmioBank| {
        if let Some(o) = stack_offset(addr) {
            mem[o..o + 2].copy_from_slice(&val.to_le_bytes());
        } else {
            mmio.write_u16(addr, val);
        }
    };
    let store_u32 = |addr: u32, val: u32, mem: &mut [u8], mmio: &mut MmioBank| {
        if let Some(o) = stack_offset(addr) {
            mem[o..o + 4].copy_from_slice(&val.to_le_bytes());
        } else {
            mmio.write_u32(addr, val);
        }
    };

    // Pass extra stack args (>6 slots) above initial entry frame
    let mut a = [0u32; 16];
    a[1] = sp;
    for (i, &val) in slots.iter().enumerate() {
        if i < 6 {
            a[2 + i] = val;
        } else {
            let off = sp.wrapping_add((i as u32 - 6) * 4);
            store_u32(off, val, &mut mem, mmio);
        }
    }
    let _ = &mut sp;
    // Call window stack: saves (caller a[0..16], return_pc)
    let mut frames: Vec<([u32; 16], u32)> = Vec::new();
    let mut f_reg: [f32; 16] = [0.0; 16];
    let mut b_reg: [bool; 16] = [false; 16];
    let mut sar: u32 = 0;
    let mut pc = entry_pc;
    let mut entered_root = false;

    for _step in 0..200_000usize {
        let b0 = read_u8(pc)?;
        let is_narrow = (b0 & 0x08) != 0;
        let next_pc = pc.wrapping_add(if is_narrow { 2 } else { 3 });
        let mut target_pc = next_pc;

        if is_narrow {
            let b1 = read_u8(pc + 1)?;
            let hw = (b0 as u16) | ((b1 as u16) << 8);
            let op0 = hw & 0xF;
            let t = ((hw >> 4) & 0xF) as usize;
            let s = ((hw >> 8) & 0xF) as usize;
            let r = ((hw >> 12) & 0xF) as usize;
            match op0 {
                0x8 => {
                    // l32i.n t, s, imm4*4
                    let addr = a[s].wrapping_add((r as u32) * 4);
                    a[t] = load_u32(addr, &mem, mmio)?;
                }
                0x9 => {
                    // s32i.n t, s, imm4*4
                    let addr = a[s].wrapping_add((r as u32) * 4);
                    store_u32(addr, a[t], &mut mem, mmio);
                }
                0xA => {
                    // add.n r, s, t
                    a[r] = a[s].wrapping_add(a[t]);
                }
                0xB => {
                    // addi.n r, s, imm4 (0 => -1)
                    let imm = if t == 0 { -1i32 } else { t as i32 };
                    a[r] = a[s].wrapping_add(imm as u32);
                }
                0xC => {
                    let op1 = (hw >> 6) & 3;
                    if op1 < 2 {
                        // movi.n s, imm7
                        let raw = ((r as u32) & 0xF) | (((t as u32) & 0x7) << 4);
                        let imm = if (raw & 0x60) == 0x60 {
                            (raw | 0xFFFF_FF80) as i32
                        } else {
                            raw as i32
                        };
                        a[s] = imm as u32;
                    } else if op1 == 2 {
                        // beqz.n s, imm6
                        let imm6 = ((r as u32) & 0xF) | (((t as u32) & 0x3) << 4);
                        if a[s] == 0 {
                            target_pc = pc.wrapping_add(4).wrapping_add(imm6);
                        }
                    } else {
                        // bnez.n s, imm6
                        let imm6 = ((r as u32) & 0xF) | (((t as u32) & 0x3) << 4);
                        if a[s] != 0 {
                            target_pc = pc.wrapping_add(4).wrapping_add(imm6);
                        }
                    }
                }
                0xD => match r {
                    0 => a[t] = a[s], // mov.n t, s
                    15 if s == 0 && t == 1 => {
                        // retw.n
                        if let Some((mut caller_a, ret_pc)) = frames.pop() {
                            // Rotate return window back: callee a2..a3 -> caller a10..a11
                            caller_a[10] = a[2];
                            caller_a[11] = a[3];
                            a = caller_a;
                            target_pc = ret_pc;
                        } else {
                            return Ok((a[2], a[3]));
                        }
                    }
                    15 if s == 0 && t == 3 => {} // nop.n
                    _ => return Err(format!("unsupported Xtensa .n 0x{hw:04x} at pc=0x{pc:08x}")),
                },
                _ => return Err(format!("unsupported Xtensa .n 0x{hw:04x} at pc=0x{pc:08x}")),
            }
        } else {
            let b1 = read_u8(pc + 1)?;
            let b2 = read_u8(pc + 2)?;
            let w = (b0 as u32) | ((b1 as u32) << 8) | ((b2 as u32) << 16);
            let op0 = w & 0xF;
            let t = ((w >> 4) & 0xF) as usize;
            let s = ((w >> 8) & 0xF) as usize;
            let r = ((w >> 12) & 0xF) as usize;
            let op1 = (w >> 16) & 0xF;
            let op2 = (w >> 20) & 0xF;
            match op0 {
                0x0 => match (op2, op1, r) {
                    (0, 0, 1) if s == 0 && t == 0 => {} // nop (rare)
                    (0, 0, 0) if s == 0 => {}
                    (0, 2, 0) if s == 0 && t == 0 => {}
                    (0, 0, 12) if s == 2 && t == 0 => {} // memw (0x0020C0)
                    _ if (w & 0xFFFF_FF) == 0x0020C0 => {} // memw
                    (1, 0, _) => a[r] = a[s] & a[t],
                    (2, 0, _) => a[r] = a[s] | a[t],
                    (3, 0, _) => a[r] = a[s] ^ a[t],
                    (6, 0, _) if s == 0 => a[r] = (a[t] as i32).wrapping_neg() as u32, // neg
                    (6, 0, _) if s == 1 => a[r] = (a[t] as i32).wrapping_abs() as u32, // abs
                    (11, 0, _) => a[r] = a[s].wrapping_mul(8).wrapping_add(a[t]),
                    (12, 0, _) => a[r] = a[s].wrapping_sub(a[t]),
                    _ if op1 == 0 && op2 == 4 => {
                        match r {
                            0 => sar = a[s] & 31, // ssr
                            1 => sar = 32u32.wrapping_sub(a[s] & 31), // ssl
                            4 => {
                                // ssai
                                let sa = (((w >> 4) & 1) << 4) | ((w >> 8) & 0xF);
                                sar = sa;
                            }
                            _ => return Err(format!("unsupported Xtensa SAR op 0x{w:06x}")),
                        }
                    }
                    _ if op1 == 1 => match op2 {
                        0 | 1 => {
                            // slli r, s, 32 - sh
                            let sh = ((w >> 4) & 0xF) | (((w >> 20) & 1) << 4);
                            let sa = (32 - sh) & 31;
                            a[r] = a[s].wrapping_shl(sa);
                        }
                        2 | 3 => {
                            // srai r, t, sa
                            let sa = ((w >> 8) & 0xF) | (((w >> 20) & 1) << 4);
                            a[r] = ((a[t] as i32) >> sa) as u32;
                        }
                        4 => {
                            // srli r, t, sa (0..15)
                            a[r] = a[t] >> s;
                        }
                        8 => {
                            // src r, s, t
                            let sh = sar & 31;
                            let combined = ((a[s] as u64) << 32) | (a[t] as u64);
                            a[r] = (combined >> sh) as u32;
                        }
                        9 => a[r] = a[t].wrapping_shr(sar & 31), // srl
                        10 => a[r] = a[s].wrapping_shl((32u32.wrapping_sub(sar)) & 31), // sll
                        11 => a[r] = ((a[t] as i32) >> (sar & 31)) as u32, // sra
                        _ => return Err(format!("unsupported Xtensa shift 0x{w:06x}")),
                    },
                    _ if op1 == 2 => match op2 {
                        8 => a[r] = a[s].wrapping_mul(a[t]), // mull
                        10 => a[r] = (((a[s] as u64) * (a[t] as u64)) >> 32) as u32, // muluh
                        12 => a[r] = if a[t] == 0 { 0 } else { a[s] / a[t] }, // quou
                        13 => {
                            a[r] = if a[t] == 0 {
                                0
                            } else {
                                (a[s] as i32).wrapping_div(a[t] as i32) as u32
                            };
                        }
                        14 => a[r] = if a[t] == 0 { 0 } else { a[s] % a[t] }, // remu
                        15 => {
                            a[r] = if a[t] == 0 {
                                0
                            } else {
                                (a[s] as i32).wrapping_rem(a[t] as i32) as u32
                            };
                        }
                        _ => return Err(format!("unsupported Xtensa M/D op 0x{w:06x}")),
                    },
                    _ if (op1 & 0xE) == 4 => {
                        // extui r, t, shiftimm, maskimm
                        let sh = ((w >> 8) & 0xF) | (((w >> 16) & 1) << 4);
                        let mb = ((w >> 20) & 0xF) + 1;
                        let mask = if mb == 32 { u32::MAX } else { (1u32 << mb) - 1 };
                        a[r] = (a[t].wrapping_shr(sh)) & mask;
                    }
                    _ if op1 == 10 => match op2 {
                        0 => f_reg[r] = f_reg[s] + f_reg[t], // add.s
                        1 => f_reg[r] = f_reg[s] - f_reg[t], // sub.s
                        2 => f_reg[r] = f_reg[s] * f_reg[t], // mul.s
                        9 => {
                            // trunc.s ar, fs, imm4 (scale = 2^t)
                            let scaled = f_reg[s] * ((1u32 << t) as f32);
                            a[r] = (scaled as i32) as u32;
                        }
                        12 => {
                            // float.s fr, as, imm4 (scale = 2^-t)
                            f_reg[r] = ((a[s] as i32) as f32) / ((1u32 << t) as f32);
                        }
                        15 => match t {
                            0 => f_reg[r] = f_reg[s],                     // mov.s
                            4 => a[r] = f_reg[s].to_bits(),               // rfr
                            5 => f_reg[r] = f32::from_bits(a[s]),         // wfr
                            _ => return Err(format!("unsupported Xtensa FP1 op 0x{w:06x}")),
                        },
                        _ => return Err(format!("unsupported Xtensa FP0 op 0x{w:06x}")),
                    },
                    _ if op1 == 11 => match op2 {
                        2 => b_reg[r] = f_reg[s] == f_reg[t], // oeq.s
                        4 => b_reg[r] = f_reg[s] < f_reg[t],  // olt.s
                        6 => b_reg[r] = f_reg[s] <= f_reg[t], // ole.s
                        13 => {
                            if b_reg[t] {
                                f_reg[r] = f_reg[s]; // movt.s
                            }
                        }
                        _ => return Err(format!("unsupported Xtensa FP-cmp op 0x{w:06x}")),
                    },
                    _ => return Err(format!("unsupported Xtensa op0=0 0x{w:06x} at pc=0x{pc:08x}")),
                },
                0x1 => {
                    // l32r t, off16
                    let off16 = (((w >> 8) & 0xFFFF) | 0xFFFF_0000) as i32;
                    let base = pc.wrapping_add(3) & !3;
                    let addr = base.wrapping_add((off16 << 2) as u32);
                    a[t] = load_u32(addr, &mem, mmio)?;
                }
                0x2 => {
                    let imm8 = (w >> 16) & 0xFF;
                    match r {
                        0 => a[t] = load_u8(a[s].wrapping_add(imm8), &mem, mmio)? as u32,
                        1 => a[t] = load_u16(a[s].wrapping_add(imm8 * 2), &mem, mmio)? as u32,
                        2 => a[t] = load_u32(a[s].wrapping_add(imm8 * 4), &mem, mmio)?,
                        4 => store_u8(a[s].wrapping_add(imm8), a[t] as u8, &mut mem, mmio),
                        5 => store_u16(a[s].wrapping_add(imm8 * 2), a[t] as u16, &mut mem, mmio),
                        6 => store_u32(a[s].wrapping_add(imm8 * 4), a[t], &mut mem, mmio),
                        10 => {
                            // movi t, imm12
                            let raw = ((w >> 16) & 0xFF) | (((w >> 8) & 0xF) << 8);
                            a[t] = sext(raw, 12) as u32;
                        }
                        12 => {
                            // addi t, s, imm8
                            a[t] = a[s].wrapping_add(sext(imm8, 8) as u32);
                        }
                        13 => {
                            // addmi t, s, imm8 << 8
                            a[t] = a[s].wrapping_add((sext(imm8, 8) << 8) as u32);
                        }
                        _ => return Err(format!("unsupported Xtensa op0=2 0x{w:06x}")),
                    }
                }
                0x5 => {
                    // call8 off18
                    let n = (w >> 4) & 3;
                    if n != 2 {
                        return Err(format!("unsupported Xtensa call{n} 0x{w:06x}"));
                    }
                    let off18 = sext(w >> 6, 18);
                    let call_base = pc.wrapping_add(3) & !3;
                    let callee = call_base.wrapping_add((off18 << 2) as u32);
                    let mut callee_a = [0u32; 16];
                    callee_a[0] = next_pc;
                    callee_a[1] = a[1];
                    callee_a[2..8].copy_from_slice(&a[10..16]);
                    frames.push((a, next_pc));
                    a = callee_a;
                    target_pc = callee;
                }
                0x6 => {
                    let n = (w >> 4) & 3;
                    if n == 0 {
                        // j off18
                        let off18 = sext(w >> 6, 18);
                        target_pc = pc.wrapping_add(4).wrapping_add(off18 as u32);
                    } else if n == 3 && ((w >> 6) & 3) == 0 {
                        // entry a1, imm12*8
                        let frame_sz = ((w >> 12) & 0xFFF) * 8;
                        a[s] = a[s].wrapping_sub(frame_sz);
                        entered_root = true;
                    } else if n == 1 && ((w >> 6) & 3) == 0 {
                        // beqz s, imm12
                        let off12 = sext(w >> 12, 12);
                        if a[s] == 0 {
                            target_pc = pc.wrapping_add(4).wrapping_add(off12 as u32);
                        }
                    } else if n == 1 && ((w >> 6) & 3) == 1 {
                        // bnez s, imm12
                        let off12 = sext(w >> 12, 12);
                        if a[s] != 0 {
                            target_pc = pc.wrapping_add(4).wrapping_add(off12 as u32);
                        }
                    } else if (w & 0xFF) == 0x76 && (r == 0 || r == 1) {
                        // bf (r=0) / bt (r=1) bs, rel8
                        let rel = sext(w >> 16, 8);
                        let take = if r == 0 { !b_reg[s] } else { b_reg[s] };
                        if take {
                            target_pc = pc.wrapping_add(4).wrapping_add(rel as u32);
                        }
                    } else if n == 2 || n == 3 {
                        // B4CONST / B4CONSTU immediate branches: beqi(0x26), bnei(0x66),
                        // blti(0xA6), bgei(0xE6), bltui(0xB6), bgeui(0xF6)
                        const B4CONST: [i32; 16] = [-1, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 32, 64, 128, 256];
                        const B4CONSTU: [u32; 16] = [32768, 65536, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 32, 64, 128, 256];
                        let rel = sext(w >> 16, 8);
                        let low_byte = w & 0xFF;
                        let take = match low_byte {
                            0x26 => (a[s] as i32) == B4CONST[r],
                            0x66 => (a[s] as i32) != B4CONST[r],
                            0xA6 => (a[s] as i32) < B4CONST[r],
                            0xE6 => (a[s] as i32) >= B4CONST[r],
                            0xB6 => a[s] < B4CONSTU[r],
                            0xF6 => a[s] >= B4CONSTU[r],
                            _ => return Err(format!("unsupported Xtensa op0=6 0x{w:06x} at pc=0x{pc:08x}")),
                        };
                        if take {
                            target_pc = pc.wrapping_add(4).wrapping_add(rel as u32);
                        }
                    } else {
                        return Err(format!("unsupported Xtensa op0=6 0x{w:06x} at pc=0x{pc:08x}"));
                    }
                }
                0x7 => {
                    let rel = sext(w >> 16, 8);
                    let take = match r {
                        1 => a[s] == a[t],
                        9 => a[s] != a[t],
                        2 => (a[s] as i32) < (a[t] as i32),
                        10 => (a[s] as i32) >= (a[t] as i32),
                        3 => a[s] < a[t],
                        11 => a[s] >= a[t],
                        _ => return Err(format!("unsupported Xtensa bcc 0x{w:06x}")),
                    };
                    if take {
                        target_pc = pc.wrapping_add(4).wrapping_add(rel as u32);
                    }
                }
                _ => return Err(format!("unsupported Xtensa op0={op0} 0x{w:06x} at pc=0x{pc:08x}")),
            }
        }
        let _ = entered_root;
        pc = target_pc;
    }
    Err("Xtensa emulator step limit exceeded".into())
}
