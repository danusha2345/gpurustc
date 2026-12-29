#include <stdint.h>

extern "C" {

// ============================================================================
// Phase 1: 9-State DFA Monoid Parallel Rust Lexer (matches gpurustc-lexer)
// ============================================================================
struct DfaTrans {
    uint8_t t[9];
};

static __device__ __forceinline__ DfaTrans dfa_for_byte(uint8_t b) {
    bool is_alpha = (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || b == '_';
    bool is_digit = (b >= '0' && b <= '9');

    uint8_t normal_next = is_alpha ? 1 : (is_digit ? 2 : (b == '"' ? 3 : (b == '/' ? 5 : 0)));
    uint8_t ident_next  = (is_alpha || is_digit) ? 1 : normal_next;
    uint8_t num_next    = (is_digit || is_alpha) ? 2 : normal_next;
    uint8_t str_next    = (b == '\\') ? 4 : (b == '"' ? 0 : 3);
    uint8_t slash_next  = (b == '/') ? 6 : (b == '*' ? 7 : normal_next);
    uint8_t line_next   = (b == '\n') ? 0 : 6;
    uint8_t blk_next    = (b == '*') ? 8 : 7;
    uint8_t star_next   = (b == '/') ? 0 : (b == '*' ? 8 : 7);

    DfaTrans r;
    r.t[0] = normal_next;
    r.t[1] = ident_next;
    r.t[2] = num_next;
    r.t[3] = str_next;
    r.t[4] = 3; // ST_STRING_ESC -> ST_STRING
    r.t[5] = slash_next;
    r.t[6] = line_next;
    r.t[7] = blk_next;
    r.t[8] = star_next;
    return r;
}

static __device__ __forceinline__ DfaTrans dfa_identity() {
    DfaTrans r;
    #pragma unroll
    for (int s = 0; s < 9; ++s) {
        r.t[s] = (uint8_t)s;
    }
    return r;
}

static __device__ __forceinline__ DfaTrans dfa_compose(DfaTrans a, DfaTrans b) {
    DfaTrans r;
    #pragma unroll
    for (int s = 0; s < 9; ++s) {
        r.t[s] = b.t[a.t[s]];
    }
    return r;
}

// 256-thread block inclusive prefix scan over DfaTrans in shared memory.
// Preserves exact left-to-right non-commutative composition order.
static __device__ __forceinline__ DfaTrans block_inclusive_scan_256(
    DfaTrans val,
    DfaTrans s_buf[2][256],
    uint32_t tid
) {
    int cur = 0;
    s_buf[0][tid] = val;
    __syncthreads();
    #pragma unroll
    for (uint32_t offset = 1; offset < 256; offset <<= 1) {
        int nxt = cur ^ 1;
        DfaTrans v = s_buf[cur][tid];
        if (tid >= offset) {
            v = dfa_compose(s_buf[cur][tid - offset], v);
        }
        s_buf[nxt][tid] = v;
        __syncthreads();
        cur = nxt;
    }
    return s_buf[cur][tid];
}

// Pass 1: Each 256-thread block loads 1024 bytes coalesced (4 bytes/thread),
// reduces its 4 bytes in registers, runs a 256-element shared-memory scan,
// and writes the block's total DfaTrans to block_totals[blockIdx.x].
__global__ void k_dfa_block_scan(
    const uint8_t *src,
    DfaTrans *block_totals,
    uint32_t n
) {
    __shared__ uint8_t s_src[1024];
    __shared__ DfaTrans s_buf[2][256];

    uint32_t tid = threadIdx.x;
    uint32_t base = blockIdx.x * 1024u;

    // Coalesced load of 1024 bytes into shared memory
    #pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        uint32_t off = tid + k * 256u;
        uint32_t idx = base + off;
        s_src[off] = (idx < n) ? src[idx] : 0;
    }
    __syncthreads();

    // Compose 4 consecutive bytes per thread in registers
    uint32_t local_off = tid * 4u;
    DfaTrans acc = dfa_identity();
    #pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        if (base + local_off + k < n) {
            acc = dfa_compose(acc, dfa_for_byte(s_src[local_off + k]));
        }
    }

    DfaTrans scanned = block_inclusive_scan_256(acc, s_buf, tid);
    if (tid == 255) {
        block_totals[blockIdx.x] = scanned;
    }
}

// Pass 2: Single-block (256 threads) inclusive prefix scan over block_totals[0..num_blocks].
__global__ void k_dfa_scan_blocks(
    DfaTrans *block_totals,
    uint32_t num_blocks
) {
    __shared__ DfaTrans s_buf[2][256];

    uint32_t tid = threadIdx.x;
    uint32_t chunk = (num_blocks + 255u) / 256u;
    uint32_t start = tid * chunk;
    uint32_t end = start + chunk;
    if (end > num_blocks) end = num_blocks;

    DfaTrans acc = dfa_identity();
    for (uint32_t i = start; i < end; ++i) {
        acc = dfa_compose(acc, block_totals[i]);
        block_totals[i] = acc;
    }

    block_inclusive_scan_256(acc, s_buf, tid);

    if (tid > 0 && start < end) {
        DfaTrans prefix = s_buf[0][tid - 1];
        for (uint32_t i = start; i < end; ++i) {
            block_totals[i] = dfa_compose(prefix, block_totals[i]);
        }
    }
}

// Pass 3: Each 256-thread block applies block_totals[blockIdx.x - 1] (initial state)
// across its 1024 bytes via shared-memory scan and writes final uint8_t states[i] coalesced.
__global__ void k_dfa_apply_prefix(
    const uint8_t *src,
    const DfaTrans *block_totals,
    uint8_t *states,
    uint32_t n
) {
    __shared__ uint8_t s_src[1024];
    __shared__ uint8_t s_out[1024];
    __shared__ DfaTrans s_buf[2][256];

    uint32_t tid = threadIdx.x;
    uint32_t base = blockIdx.x * 1024u;

    // Coalesced load of 1024 bytes
    #pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        uint32_t off = tid + k * 256u;
        uint32_t idx = base + off;
        s_src[off] = (idx < n) ? src[idx] : 0;
    }
    __syncthreads();

    uint32_t local_off = tid * 4u;
    DfaTrans t0 = (base + local_off + 0 < n) ? dfa_for_byte(s_src[local_off + 0]) : dfa_identity();
    DfaTrans t1 = (base + local_off + 1 < n) ? dfa_for_byte(s_src[local_off + 1]) : dfa_identity();
    DfaTrans t2 = (base + local_off + 2 < n) ? dfa_for_byte(s_src[local_off + 2]) : dfa_identity();
    DfaTrans t3 = (base + local_off + 3 < n) ? dfa_for_byte(s_src[local_off + 3]) : dfa_identity();

    DfaTrans acc = dfa_compose(dfa_compose(t0, t1), dfa_compose(t2, t3));
    block_inclusive_scan_256(acc, s_buf, tid);

    uint8_t init_state = (blockIdx.x == 0) ? 0u : block_totals[blockIdx.x - 1].t[0];
    uint8_t st = (tid == 0) ? init_state : s_buf[0][tid - 1].t[init_state];

    st = t0.t[st]; s_out[local_off + 0] = st;
    st = t1.t[st]; s_out[local_off + 1] = st;
    st = t2.t[st]; s_out[local_off + 2] = st;
    st = t3.t[st]; s_out[local_off + 3] = st;
    __syncthreads();

    // Coalesced store of 1024 final states
    #pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        uint32_t off = tid + k * 256u;
        uint32_t idx = base + off;
        if (idx < n) {
            states[idx] = s_out[off];
        }
    }
}

// ============================================================================
// Phase 3: Massively Parallel Per-Function x86-64 Codegen (1 thread / fn)
// Matches gpurustc-ir & gpurustc-codegen byte-for-byte!
// ============================================================================
struct GpuMirInst {
    uint16_t op;
    uint16_t dst;
    uint16_t lhs;
    uint16_t rhs;
    int64_t  imm;
};

struct GpuMirFunc {
    uint32_t inst_offset;
    uint32_t inst_count;
    uint16_t param_count;
    uint16_t reg_count;
    uint32_t flags;
};

struct GpuCodegenMeta {
    uint32_t code_offset;
    uint32_t code_len;
    uint32_t status;
    uint32_t reserved;
};

static __device__ __forceinline__ int32_t slot_disp(uint16_t reg) {
    return -((int32_t)(reg + 1) * 8);
}

static __device__ __forceinline__ void emit_u8(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t v, uint32_t &err) {
    if (pos < cap) buf[pos++] = v; else err = 2;
}

static __device__ __forceinline__ void emit_i32(uint8_t *buf, uint32_t &pos, uint32_t cap, int32_t v, uint32_t &err) {
    uint32_t u = (uint32_t)v;
    emit_u8(buf, pos, cap, (uint8_t)(u & 0xFF), err);
    emit_u8(buf, pos, cap, (uint8_t)((u >> 8) & 0xFF), err);
    emit_u8(buf, pos, cap, (uint8_t)((u >> 16) & 0xFF), err);
    emit_u8(buf, pos, cap, (uint8_t)((u >> 24) & 0xFF), err);
}

static __device__ __forceinline__ void emit_i64(uint8_t *buf, uint32_t &pos, uint32_t cap, int64_t v, uint32_t &err) {
    uint64_t u = (uint64_t)v;
    for (int k = 0; k < 8; ++k) {
        emit_u8(buf, pos, cap, (uint8_t)((u >> (k * 8)) & 0xFF), err);
    }
}

static __device__ __forceinline__ void emit_load_rax(uint8_t *buf, uint32_t &pos, uint32_t cap, uint16_t reg, uint32_t &err) {
    emit_u8(buf, pos, cap, 0x48, err);
    emit_u8(buf, pos, cap, 0x8B, err);
    emit_u8(buf, pos, cap, 0x85, err);
    emit_i32(buf, pos, cap, slot_disp(reg), err);
}

static __device__ __forceinline__ void emit_load_rcx(uint8_t *buf, uint32_t &pos, uint32_t cap, uint16_t reg, uint32_t &err) {
    emit_u8(buf, pos, cap, 0x48, err);
    emit_u8(buf, pos, cap, 0x8B, err);
    emit_u8(buf, pos, cap, 0x8D, err);
    emit_i32(buf, pos, cap, slot_disp(reg), err);
}

static __device__ __forceinline__ void emit_store_rax(uint8_t *buf, uint32_t &pos, uint32_t cap, uint16_t reg, uint32_t &err) {
    emit_u8(buf, pos, cap, 0x48, err);
    emit_u8(buf, pos, cap, 0x89, err);
    emit_u8(buf, pos, cap, 0x85, err);
    emit_i32(buf, pos, cap, slot_disp(reg), err);
}

__global__ void k_mir_to_x86_64(
    const GpuMirFunc *funcs,
    const GpuMirInst *insts,
    uint32_t num_funcs,
    uint32_t abi,
    uint32_t stride_bytes,
    uint8_t *code_out,
    GpuCodegenMeta *meta_out
) {
    uint32_t fid = blockIdx.x * blockDim.x + threadIdx.x;
    if (fid >= num_funcs) return;

    GpuMirFunc fn = funcs[fid];
    uint32_t base_off = fid * stride_bytes;
    uint8_t *buf = code_out + base_off;
    uint32_t pos = 0;
    uint32_t err = 0;

    int32_t frame_bytes = (((int32_t)(fn.reg_count + 1) * 8 + 15) & ~15);
    if (frame_bytes < 16) frame_bytes = 16;

    // Prologue: push rbp; mov rbp, rsp; sub rsp, frame_bytes
    emit_u8(buf, pos, stride_bytes, 0x55, err);
    emit_u8(buf, pos, stride_bytes, 0x48, err);
    emit_u8(buf, pos, stride_bytes, 0x89, err);
    emit_u8(buf, pos, stride_bytes, 0xE5, err);
    emit_u8(buf, pos, stride_bytes, 0x48, err);
    emit_u8(buf, pos, stride_bytes, 0x81, err);
    emit_u8(buf, pos, stride_bytes, 0xEC, err);
    emit_i32(buf, pos, stride_bytes, frame_bytes, err);

    uint32_t label_pos[64];
    uint32_t fix_patch[128];
    uint16_t fix_lbl[128];
    uint32_t n_fix = 0;

    for (uint32_t k = 0; k < fn.inst_count && !err; ++k) {
        GpuMirInst in = insts[fn.inst_offset + k];
        switch (in.op) {
        case 0: break; // Nop
        case 24: { // Param
            if (abi == 0) { // Win64
                if (in.imm == 0) { emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x89, err); emit_u8(buf, pos, stride_bytes, 0xC8, err); }
                else if (in.imm == 1) { emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x89, err); emit_u8(buf, pos, stride_bytes, 0xD0, err); }
                else if (in.imm == 2) { emit_u8(buf, pos, stride_bytes, 0x4C, err); emit_u8(buf, pos, stride_bytes, 0x89, err); emit_u8(buf, pos, stride_bytes, 0xC0, err); }
                else if (in.imm == 3) { emit_u8(buf, pos, stride_bytes, 0x4C, err); emit_u8(buf, pos, stride_bytes, 0x89, err); emit_u8(buf, pos, stride_bytes, 0xC8, err); }
                else err = 3;
            } else { // SysV
                if (in.imm == 0) { emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x89, err); emit_u8(buf, pos, stride_bytes, 0xF8, err); }
                else if (in.imm == 1) { emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x89, err); emit_u8(buf, pos, stride_bytes, 0xF0, err); }
                else if (in.imm == 2) { emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x89, err); emit_u8(buf, pos, stride_bytes, 0xD0, err); }
                else if (in.imm == 3) { emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x89, err); emit_u8(buf, pos, stride_bytes, 0xC8, err); }
                else err = 3;
            }
            emit_store_rax(buf, pos, stride_bytes, in.dst, err);
            break;
        }
        case 1: // ConstI64
            emit_u8(buf, pos, stride_bytes, 0x48, err);
            emit_u8(buf, pos, stride_bytes, 0xB8, err);
            emit_i64(buf, pos, stride_bytes, in.imm, err);
            emit_store_rax(buf, pos, stride_bytes, in.dst, err);
            break;
        case 2: // Copy
            emit_load_rax(buf, pos, stride_bytes, in.lhs, err);
            emit_store_rax(buf, pos, stride_bytes, in.dst, err);
            break;
        case 3: // Add
            emit_load_rax(buf, pos, stride_bytes, in.lhs, err);
            emit_load_rcx(buf, pos, stride_bytes, in.rhs, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x01, err); emit_u8(buf, pos, stride_bytes, 0xC8, err);
            emit_store_rax(buf, pos, stride_bytes, in.dst, err);
            break;
        case 4: // Sub
            emit_load_rax(buf, pos, stride_bytes, in.lhs, err);
            emit_load_rcx(buf, pos, stride_bytes, in.rhs, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x29, err); emit_u8(buf, pos, stride_bytes, 0xC8, err);
            emit_store_rax(buf, pos, stride_bytes, in.dst, err);
            break;
        case 5: // Mul
            emit_load_rax(buf, pos, stride_bytes, in.lhs, err);
            emit_load_rcx(buf, pos, stride_bytes, in.rhs, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0xAF, err); emit_u8(buf, pos, stride_bytes, 0xC1, err);
            emit_store_rax(buf, pos, stride_bytes, in.dst, err);
            break;
        case 6: // Div
            emit_load_rax(buf, pos, stride_bytes, in.lhs, err);
            emit_load_rcx(buf, pos, stride_bytes, in.rhs, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x99, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0xF7, err); emit_u8(buf, pos, stride_bytes, 0xF9, err);
            emit_store_rax(buf, pos, stride_bytes, in.dst, err);
            break;
        case 7: // Rem
            emit_load_rax(buf, pos, stride_bytes, in.lhs, err);
            emit_load_rcx(buf, pos, stride_bytes, in.rhs, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x99, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0xF7, err); emit_u8(buf, pos, stride_bytes, 0xF9, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x89, err); emit_u8(buf, pos, stride_bytes, 0xD0, err);
            emit_store_rax(buf, pos, stride_bytes, in.dst, err);
            break;
        case 8: // BitAnd
            emit_load_rax(buf, pos, stride_bytes, in.lhs, err);
            emit_load_rcx(buf, pos, stride_bytes, in.rhs, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x21, err); emit_u8(buf, pos, stride_bytes, 0xC8, err);
            emit_store_rax(buf, pos, stride_bytes, in.dst, err);
            break;
        case 9: // BitOr
            emit_load_rax(buf, pos, stride_bytes, in.lhs, err);
            emit_load_rcx(buf, pos, stride_bytes, in.rhs, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x09, err); emit_u8(buf, pos, stride_bytes, 0xC8, err);
            emit_store_rax(buf, pos, stride_bytes, in.dst, err);
            break;
        case 10: // BitXor
            emit_load_rax(buf, pos, stride_bytes, in.lhs, err);
            emit_load_rcx(buf, pos, stride_bytes, in.rhs, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x31, err); emit_u8(buf, pos, stride_bytes, 0xC8, err);
            emit_store_rax(buf, pos, stride_bytes, in.dst, err);
            break;
        case 11: // Shl
            emit_load_rax(buf, pos, stride_bytes, in.lhs, err);
            emit_load_rcx(buf, pos, stride_bytes, in.rhs, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0xD3, err); emit_u8(buf, pos, stride_bytes, 0xE0, err);
            emit_store_rax(buf, pos, stride_bytes, in.dst, err);
            break;
        case 12: // Shr
            emit_load_rax(buf, pos, stride_bytes, in.lhs, err);
            emit_load_rcx(buf, pos, stride_bytes, in.rhs, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0xD3, err); emit_u8(buf, pos, stride_bytes, 0xF8, err);
            emit_store_rax(buf, pos, stride_bytes, in.dst, err);
            break;
        case 13: // Neg
            emit_load_rax(buf, pos, stride_bytes, in.lhs, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0xF7, err); emit_u8(buf, pos, stride_bytes, 0xD8, err);
            emit_store_rax(buf, pos, stride_bytes, in.dst, err);
            break;
        case 14: case 15: case 16: case 17: case 18: case 19: {
            uint8_t setcc = (in.op == 14) ? 0x94 : (in.op == 15) ? 0x95 : (in.op == 16) ? 0x9C :
                            (in.op == 17) ? 0x9E : (in.op == 18) ? 0x9F : 0x9D;
            emit_load_rax(buf, pos, stride_bytes, in.lhs, err);
            emit_load_rcx(buf, pos, stride_bytes, in.rhs, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x39, err); emit_u8(buf, pos, stride_bytes, 0xC8, err);
            emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, setcc, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0xB6, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            emit_store_rax(buf, pos, stride_bytes, in.dst, err);
            break;
        }
        case 20: // Label
            if (in.imm >= 0 && in.imm < 64) label_pos[in.imm] = pos; else err = 4;
            break;
        case 21: // Jmp
            emit_u8(buf, pos, stride_bytes, 0xE9, err);
            if (n_fix < 128) { fix_patch[n_fix] = pos; fix_lbl[n_fix] = (uint16_t)in.imm; n_fix++; } else err = 5;
            emit_i32(buf, pos, stride_bytes, 0, err);
            break;
        case 22: // BrIfZero
            emit_load_rax(buf, pos, stride_bytes, in.lhs, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x85, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x84, err);
            if (n_fix < 128) { fix_patch[n_fix] = pos; fix_lbl[n_fix] = (uint16_t)in.imm; n_fix++; } else err = 5;
            emit_i32(buf, pos, stride_bytes, 0, err);
            break;
        case 23: // Ret
            emit_load_rax(buf, pos, stride_bytes, in.lhs, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x89, err); emit_u8(buf, pos, stride_bytes, 0xEC, err);
            emit_u8(buf, pos, stride_bytes, 0x5D, err); emit_u8(buf, pos, stride_bytes, 0xC3, err);
            break;
        case 25: { // Arg (lhs=reg, imm=arg_idx 0..3)
            int32_t disp = slot_disp(in.lhs);
            if (abi == 0) { // Win64: rcx, rdx, r8, r9
                if (in.imm == 0) {
                    emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x8B, err); emit_u8(buf, pos, stride_bytes, 0x8D, err);
                    emit_i32(buf, pos, stride_bytes, disp, err);
                } else if (in.imm == 1) {
                    emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x8B, err); emit_u8(buf, pos, stride_bytes, 0x95, err);
                    emit_i32(buf, pos, stride_bytes, disp, err);
                } else if (in.imm == 2) {
                    emit_u8(buf, pos, stride_bytes, 0x4C, err); emit_u8(buf, pos, stride_bytes, 0x8B, err); emit_u8(buf, pos, stride_bytes, 0x85, err);
                    emit_i32(buf, pos, stride_bytes, disp, err);
                } else if (in.imm == 3) {
                    emit_u8(buf, pos, stride_bytes, 0x4C, err); emit_u8(buf, pos, stride_bytes, 0x8B, err); emit_u8(buf, pos, stride_bytes, 0x8D, err);
                    emit_i32(buf, pos, stride_bytes, disp, err);
                } else {
                    err = 3;
                }
            } else { // SysV: rdi, rsi, rdx, rcx
                if (in.imm == 0) {
                    emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x8B, err); emit_u8(buf, pos, stride_bytes, 0xBD, err);
                    emit_i32(buf, pos, stride_bytes, disp, err);
                } else if (in.imm == 1) {
                    emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x8B, err); emit_u8(buf, pos, stride_bytes, 0xB5, err);
                    emit_i32(buf, pos, stride_bytes, disp, err);
                } else if (in.imm == 2) {
                    emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x8B, err); emit_u8(buf, pos, stride_bytes, 0x95, err);
                    emit_i32(buf, pos, stride_bytes, disp, err);
                } else if (in.imm == 3) {
                    emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x8B, err); emit_u8(buf, pos, stride_bytes, 0x8D, err);
                    emit_i32(buf, pos, stride_bytes, disp, err);
                } else {
                    err = 3;
                }
            }
            break;
        }
        case 26: { // Call (dst=ret_reg, imm=target_func_idx)
            if (in.imm < 0 || (uint64_t)in.imm >= (uint64_t)num_funcs) {
                err = 7;
                break;
            }
            if (abi == 0) { // Win64: sub rsp, 32
                emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x83, err); emit_u8(buf, pos, stride_bytes, 0xEC, err); emit_u8(buf, pos, stride_bytes, 0x20, err);
            }
            emit_u8(buf, pos, stride_bytes, 0xE8, err);
            uint32_t call_patch_pos = pos;
            int32_t rel = (int32_t)((uint32_t)in.imm * stride_bytes) - (int32_t)(base_off + call_patch_pos + 4u);
            emit_i32(buf, pos, stride_bytes, rel, err);
            if (abi == 0) { // Win64: add rsp, 32
                emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x83, err); emit_u8(buf, pos, stride_bytes, 0xC4, err); emit_u8(buf, pos, stride_bytes, 0x20, err);
            }
            emit_store_rax(buf, pos, stride_bytes, in.dst, err);
            break;
        }
        case 27: // Load64 (dst, lhs=base_ptr_reg, rhs=index_reg)
            emit_load_rax(buf, pos, stride_bytes, in.lhs, err);
            emit_load_rcx(buf, pos, stride_bytes, in.rhs, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x8B, err); emit_u8(buf, pos, stride_bytes, 0x04, err); emit_u8(buf, pos, stride_bytes, 0xC8, err);
            emit_store_rax(buf, pos, stride_bytes, in.dst, err);
            break;
        case 28: // Store64 (dst=val_reg, lhs=base_ptr_reg, rhs=index_reg)
            emit_load_rax(buf, pos, stride_bytes, in.lhs, err);
            emit_load_rcx(buf, pos, stride_bytes, in.rhs, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x8D, err); emit_u8(buf, pos, stride_bytes, 0x04, err); emit_u8(buf, pos, stride_bytes, 0xC8, err);
            emit_load_rcx(buf, pos, stride_bytes, in.dst, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x89, err); emit_u8(buf, pos, stride_bytes, 0x08, err);
            break;
        default:
            err = 6;
            break;
        }
    }

    if (!err) {
        for (uint32_t f = 0; f < n_fix; ++f) {
            uint32_t p = fix_patch[f];
            int32_t rel = (int32_t)label_pos[fix_lbl[f]] - (int32_t)(p + 4);
            uint32_t u = (uint32_t)rel;
            buf[p + 0] = (uint8_t)(u & 0xFF);
            buf[p + 1] = (uint8_t)((u >> 8) & 0xFF);
            buf[p + 2] = (uint8_t)((u >> 16) & 0xFF);
            buf[p + 3] = (uint8_t)((u >> 24) & 0xFF);
        }
    }

    meta_out[fid].code_offset = base_off;
    meta_out[fid].code_len = pos;
    meta_out[fid].status = err;
    meta_out[fid].reserved = 0;
}

} // extern "C"
