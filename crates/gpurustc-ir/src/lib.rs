//! Shared `#[repr(C)]` GPU/CPU intermediate representation for `gpurustc`.
//!
//! Every struct here has a fixed, pointer-free layout that matches
//! `cuda/gpurustc_kernels.cu` byte-for-byte so buffers can be uploaded directly
//! into GPU VRAM with a single `cuMemcpyHtoD`.

/// Token kinds emitted by both the CPU oracle and CUDA DFA monoid lexer.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKind {
    Eof = 0,
    Ident = 1,
    IntLit = 2,
    StrLit = 3,
    // Keywords
    KwFn = 10,
    KwLet = 11,
    KwMut = 12,
    KwIf = 13,
    KwElse = 14,
    KwWhile = 15,
    KwReturn = 16,
    KwPub = 17,
    KwStruct = 18,
    KwImpl = 19,
    KwTrue = 20,
    KwFalse = 21,
    KwLoop = 22,
    KwBreak = 23,
    KwContinue = 24,
    KwI64 = 25,
    KwU64 = 26,
    KwI32 = 27,
    KwBool = 28,
    // Punctuation & operators
    LParen = 40,
    RParen = 41,
    LBrace = 42,
    RBrace = 43,
    LBracket = 44,
    RBracket = 45,
    Comma = 46,
    Colon = 47,
    Semi = 48,
    Arrow = 49,     // ->
    Plus = 50,
    Minus = 51,
    Star = 52,
    Slash = 53,
    Percent = 54,
    Amp = 55,
    Pipe = 56,
    Caret = 57,
    Shl = 58,       // <<
    Shr = 59,       // >>
    Eq = 60,        // =
    EqEq = 61,      // ==
    Ne = 62,        // !=
    Lt = 63,        // <
    Le = 64,        // <=
    Gt = 65,        // >
    Ge = 66,        // >=
    Bang = 67,      // !
    PlusEq = 68,    // +=
    MinusEq = 69,   // -=
    Unknown = 255,
}

/// Compact 12-byte token matching CUDA `struct GpuToken`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Token {
    pub kind: u16,
    pub flags: u16,
    pub start: u32,
    pub len: u32,
}

impl Token {
    pub fn slice<'a>(&self, src: &'a [u8]) -> &'a str {
        let s = self.start as usize;
        let e = s.saturating_add(self.len as usize).min(src.len());
        core::str::from_utf8(&src[s..e]).unwrap_or("")
    }
}

/// Flat MIR opcodes (matching `cuda/gpurustc_kernels.cu` `enum MirOp`).
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirOp {
    Nop = 0,
    ConstI64 = 1,   // dst = imm
    Copy = 2,       // dst = lhs
    Add = 3,        // dst = lhs + rhs
    Sub = 4,        // dst = lhs - rhs
    Mul = 5,        // dst = lhs * rhs
    Div = 6,        // dst = lhs / rhs (signed i64)
    Rem = 7,        // dst = lhs % rhs (signed i64)
    BitAnd = 8,     // dst = lhs & rhs
    BitOr = 9,      // dst = lhs | rhs
    BitXor = 10,    // dst = lhs ^ rhs
    Shl = 11,       // dst = lhs << rhs
    Shr = 12,       // dst = lhs >> rhs (arithmetic)
    Neg = 13,       // dst = -lhs
    CmpEq = 14,     // dst = (lhs == rhs)
    CmpNe = 15,     // dst = (lhs != rhs)
    CmpLt = 16,     // dst = (lhs < rhs)
    CmpLe = 17,     // dst = (lhs <= rhs)
    CmpGt = 18,     // dst = (lhs > rhs)
    CmpGe = 19,     // dst = (lhs >= rhs)
    Label = 20,     // label id = imm
    Jmp = 21,       // unconditional jump to label id = imm
    BrIfZero = 22,  // if lhs == 0 jump to label id = imm
    Ret = 23,       // return lhs
    Param = 24,     // dst = arg[imm] (0..3 in Win64 / 0..5 in SysV)
    Arg = 25,       // set outgoing call arg[imm] = lhs (0..3)
    Call = 26,      // dst = call func_index(imm)
    Load64 = 27,    // dst = *(i64*)(lhs + rhs * 8)
    Store64 = 28,   // *(i64*)(lhs + rhs * 8) = dst
    Load8 = 29,     // dst = *(u8*)lhs (zero-extended)
    Store8 = 30,    // *(u8*)lhs = rhs as u8
    Load32 = 31,    // dst = *(u32*)lhs (zero-extended)
    Store32 = 32,   // *(u32*)lhs = rhs as u32
    FAdd64 = 33,    // dst = f64(lhs) + f64(rhs) (IEEE-754 bits in u64 vreg)
    FSub64 = 34,    // dst = f64(lhs) - f64(rhs)
    FMul64 = 35,    // dst = f64(lhs) * f64(rhs)
    FDiv64 = 36,    // dst = f64(lhs) / f64(rhs)
    I64ToF64 = 37,  // dst = (lhs as i64) as f64 (bits)
    F64ToI64 = 38,  // dst = f64(lhs) as i64 (truncating toward zero)
    FCmpLt64 = 39,  // dst = (f64(lhs) < f64(rhs)) ? 1 : 0 (false on NaN)
    ShrU = 40,      // dst = (lhs as u64) >> (rhs & 63) (logical unsigned right shift)
    Rotr32 = 41,    // dst = (lhs as u32).rotate_right((imm as u32) & 31) as u64
    Load16 = 42,    // dst = *(u16*)lhs (zero-extended)
    Store16 = 43,   // *(u16*)lhs = rhs as u16
    DivU = 44,      // dst = (lhs as u64) / (rhs as u64) (unsigned)
    RemU = 45,      // dst = (lhs as u64) % (rhs as u64) (unsigned)
    CmpLtU = 46,    // dst = ((lhs as u64) < (rhs as u64))
    CmpLeU = 47,    // dst = ((lhs as u64) <= (rhs as u64))
    CmpGtU = 48,    // dst = ((lhs as u64) > (rhs as u64))
    CmpGeU = 49,    // dst = ((lhs as u64) >= (rhs as u64))
    Fence = 50,     // compiler/hardware memory barrier (never reordered/hoisted/DCE'd)
    BitClear = 51,  // dst = lhs & !rhs (ARM BIC/BICS)
    Ret2 = 52,      // 64-bit little-endian MCU return pair: (a0/r0 = lhs, a1/r1 = rhs)
    FAdd32 = 53,    // dst = f32(lhs) + f32(rhs) (IEEE-754 bits in u32 vreg, Thumbv7em VFPv4-SP)
    FSub32 = 54,    // dst = f32(lhs) - f32(rhs)
    FMul32 = 55,    // dst = f32(lhs) * f32(rhs)
    FDiv32 = 56,    // dst = f32(lhs) / f32(rhs)
    I32ToF32 = 57,  // dst = (lhs as i32) as f32 (bits)
    F32ToI32 = 58,  // dst = f32(lhs) as i32 (truncating toward zero)
    FCmpLt32 = 59,  // dst = (f32(lhs) < f32(rhs)) ? 1 : 0 (false on NaN)
    FParam32 = 60,  // dst = s<imm> (Thumbv7em AAPCS-VFP f32 arg bits)
    FRet32 = 61,    // s0 = lhs; return (Thumbv7em AAPCS-VFP f32 return bits)
    MulHiU = 62,    // dst = (((lhs as u64) * (rhs as u64)) >> 32) as u32
}

/// Optimization level shared by CPU/GPU optimizer and daemon cache keys.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub enum OptLevel {
    O0 = 0,
    O1 = 1,
    #[default]
    O2 = 2,
    Os = 3,
}

impl OptLevel {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::O0,
            1 => Self::O1,
            3 => Self::Os,
            _ => Self::O2,
        }
    }

    pub const fn as_flag_str(self) -> &'static str {
        match self {
            Self::O0 => "O0",
            Self::O1 => "O1",
            Self::O2 => "O2",
            Self::Os => "Os",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "o0" | "-o0" | "none" => Ok(Self::O0),
            "1" | "o1" | "-o1" => Ok(Self::O1),
            "2" | "o2" | "-o2" | "3" | "o3" | "-o3" => Ok(Self::O2),
            "s" | "os" | "-os" | "z" | "oz" | "-oz" => Ok(Self::Os),
            other => Err(format!("unsupported opt-level '{other}' (expected 0, 1, 2, or s)")),
        }
    }
}

/// Error status returned by MCU codegen when a function requires 64-bit integer
/// or IEEE-754 f64 operations unsupported on native 32-bit RV32/Cortex-M targets.
pub const CODEGEN_STATUS_UNSUPPORTED_64BIT_ON_MCU: u32 = 10;

/// 16-byte coalesced GPU-friendly MIR instruction matching CUDA `struct GpuMirInst`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirInst {
    pub op: u16,
    pub dst: u16,
    pub lhs: u16,
    pub rhs: u16,
    pub imm: i64,
}

impl MirInst {
    pub const fn new(op: MirOp, dst: u16, lhs: u16, rhs: u16, imm: i64) -> Self {
        Self { op: op as u16, dst, lhs, rhs, imm }
    }
}

/// 16-byte function descriptor matching CUDA `struct GpuMirFunc`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirFuncHeader {
    pub inst_offset: u32,
    pub inst_count: u32,
    pub param_count: u16,
    pub reg_count: u16,
    pub flags: u32,
}

impl MirFuncHeader {
    /// Encode ABI-guaranteed unsigned narrow parameter width for `param_idx` in `0..4`.
    /// Stored in `flags` bits `0..8` (2 bits per parameter):
    /// `0` = full 32-bit / unknown, `1` = `bool` (`0x1`), `2` = `u8` (`0xFF`), `3` = `u16` (`0xFFFF`).
    #[inline]
    pub fn set_param_narrow_mask(&mut self, param_idx: usize, mask: u32) {
        if param_idx >= 4 {
            return;
        }
        let code = match mask {
            0x1 => 1u32,
            0xFF => 2u32,
            0xFFFF => 3u32,
            _ => 0u32,
        };
        let shift = param_idx * 2;
        self.flags = (self.flags & !(0b11u32 << shift)) | (code << shift);
    }

    /// Decode ABI-guaranteed unsigned narrow parameter mask for `param_idx` in `0..4`.
    #[inline]
    pub const fn param_narrow_mask(&self, param_idx: usize) -> Option<u32> {
        if param_idx >= 4 {
            return None;
        }
        match (self.flags >> (param_idx * 2)) & 0b11 {
            1 => Some(0x1),
            2 => Some(0xFF),
            3 => Some(0xFFFF),
            _ => None,
        }
    }
}

/// Flat module ready for single-shot `cuMemcpyHtoD` upload to VRAM.
#[derive(Debug, Clone, Default)]
pub struct MirModule {
    pub func_names: Vec<String>,
    pub funcs: Vec<MirFuncHeader>,
    pub insts: Vec<MirInst>,
}

/// Target ABI / ISA for multi-architecture codegen.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TargetAbi {
    Win64 = 0,
    SysV = 1,
    Riscv32Imac = 2,
    Thumbv7em = 3,
    Thumbv6m = 4,
    XtensaEsp32s3 = 5,
    Aarch64 = 6,
}

impl TargetAbi {
    pub const fn host_default() -> Self {
        #[cfg(windows)]
        { Self::Win64 }
        #[cfg(not(windows))]
        { Self::SysV }
    }

    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Win64),
            1 => Some(Self::SysV),
            2 => Some(Self::Riscv32Imac),
            3 => Some(Self::Thumbv7em),
            4 => Some(Self::Thumbv6m),
            5 => Some(Self::XtensaEsp32s3),
            6 => Some(Self::Aarch64),
            _ => None,
        }
    }

    pub const fn is_x86_64(self) -> bool {
        matches!(self, Self::Win64 | Self::SysV)
    }

    pub const fn is_mcu(self) -> bool {
        matches!(
            self,
            Self::Riscv32Imac | Self::Thumbv7em | Self::Thumbv6m | Self::XtensaEsp32s3
        )
    }

    pub const fn is_riscv32(self) -> bool {
        matches!(self, Self::Riscv32Imac)
    }

    pub const fn is_thumb(self) -> bool {
        matches!(self, Self::Thumbv7em | Self::Thumbv6m)
    }

    pub const fn is_thumbv6m(self) -> bool {
        matches!(self, Self::Thumbv6m)
    }

    pub const fn is_xtensa(self) -> bool {
        matches!(self, Self::XtensaEsp32s3)
    }

    pub const fn is_aarch64(self) -> bool {
        matches!(self, Self::Aarch64)
    }

    pub const fn object_extension(self) -> &'static str {
        match self {
            Self::Win64 => ".obj",
            Self::SysV
            | Self::Riscv32Imac
            | Self::Thumbv7em
            | Self::Thumbv6m
            | Self::XtensaEsp32s3
            | Self::Aarch64 => ".o",
        }
    }

    pub const fn code_alignment(self) -> usize {
        match self {
            Self::Win64 | Self::SysV => 16,
            Self::Riscv32Imac
            | Self::Thumbv7em
            | Self::Thumbv6m
            | Self::XtensaEsp32s3
            | Self::Aarch64 => 4,
        }
    }

    pub const fn short_name(self) -> &'static str {
        match self {
            Self::Win64 => "win64",
            Self::SysV => "sysv",
            Self::Riscv32Imac => "riscv32imac",
            Self::Thumbv7em => "thumbv7em",
            Self::Thumbv6m => "thumbv6m",
            Self::XtensaEsp32s3 => "xtensa-esp32s3",
            Self::Aarch64 => "aarch64",
        }
    }

    pub fn from_target_triple(triple: &str) -> Option<Self> {
        let t = triple.trim().to_ascii_lowercase();
        if t.starts_with("aarch64") || t == "arm64" {
            Some(Self::Aarch64)
        } else if t.starts_with("xtensa") || t == "esp32s3" || t == "lx7" {
            Some(Self::XtensaEsp32s3)
        } else if t.starts_with("riscv32") || t == "rv32imac" || t == "rv32im" || t == "rv32" {
            Some(Self::Riscv32Imac)
        } else if t.starts_with("thumbv6m")
            || t == "thumb1"
            || t == "cortex-m0"
            || t == "cortex-m0+"
            || t == "armv6m"
        {
            Some(Self::Thumbv6m)
        } else if t.starts_with("thumbv7m")
            || t.starts_with("thumbv7em")
            || t.starts_with("thumbv8m")
            || t == "thumb2"
            || t == "cortex-m"
            || t == "arm-cm"
        {
            Some(Self::Thumbv7em)
        } else if t == "win64" || t == "coff" || t.contains("windows") {
            Some(Self::Win64)
        } else if t == "sysv" || t == "elf" || t == "elf64" || t.contains("linux") || t.contains("darwin") || t.contains("freebsd") {
            Some(Self::SysV)
        } else {
            None
        }
    }
}

/// 16-byte per-function codegen output metadata matching CUDA `struct GpuCodegenMeta`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CodegenFuncMeta {
    pub code_offset: u32,
    pub code_len: u32,
    pub status: u32, // 0 = OK, non-zero = error code
    pub reserved: u32,
}

/// 16-byte function span detected by parallel structural brace-depth scan.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GpuFuncSpan {
    pub tok_start: u32,
    pub tok_end: u32,
    pub byte_start: u32,
    pub byte_end: u32,
}

/// Call-site relocation emitted by CPU/GPU codegen for intra-module `call rel32`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CallReloc {
    pub patch_offset: u32, // byte offset inside `CodegenResult.code`
    pub target_func: u32,  // index into `MirModule.funcs`
}

/// Compiled machine code for an entire `MirModule`.
#[derive(Debug, Clone)]
pub struct CodegenResult {
    pub abi: TargetAbi,
    pub func_names: Vec<String>,
    pub metas: Vec<CodegenFuncMeta>,
    pub code: Vec<u8>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::size_of;

    #[test]
    fn gpu_struct_layouts_are_exact() {
        assert_eq!(size_of::<Token>(), 12);
        assert_eq!(size_of::<MirInst>(), 16);
        assert_eq!(size_of::<MirFuncHeader>(), 16);
        assert_eq!(size_of::<CodegenFuncMeta>(), 16);
    }
}
