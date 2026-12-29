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
// Phase 1b: GPU-side Parallel Token & Keyword Scanner
// Runs directly on (src, states, n) already in VRAM after k_dfa_apply_prefix.
// Reduces [total_tokens, fn_count, struct_count, impl_count] in shared memory
// and accumulates into stats_out[4] via atomicAdd.
// ============================================================================
__global__ void k_token_stats_gpu(
    const uint8_t *src,
    const uint8_t *states,
    uint32_t n,
    uint64_t *stats_out
) {
    __shared__ uint32_t s_tok[256];
    __shared__ uint32_t s_fn[256];
    __shared__ uint32_t s_struct[256];
    __shared__ uint32_t s_impl[256];

    uint32_t tid = threadIdx.x;
    uint32_t base = blockIdx.x * 1024u;

    uint32_t local_tok = 0u;
    uint32_t local_fn = 0u;
    uint32_t local_struct = 0u;
    uint32_t local_impl = 0u;

    #pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        uint32_t idx = base + tid + k * 256u;
        if (idx < n) {
            uint8_t st = states[idx];
            uint8_t prev_st = (idx == 0u) ? 0u : states[idx - 1u];
            uint8_t b = src[idx];

            if (st == 1u) {
                // ST_IDENT start
                if (prev_st != 1u) {
                    local_tok += 1u;
                    if (b == 'f' && idx + 2u <= n && src[idx + 1u] == 'n'
                        && (idx + 2u == n || states[idx + 2u] != 1u)) {
                        local_fn += 1u;
                    } else if (b == 's' && idx + 6u <= n
                        && src[idx + 1u] == 't' && src[idx + 2u] == 'r'
                        && src[idx + 3u] == 'u' && src[idx + 4u] == 'c'
                        && src[idx + 5u] == 't'
                        && (idx + 6u == n || states[idx + 6u] != 1u)) {
                        local_struct += 1u;
                    } else if (b == 'i' && idx + 4u <= n
                        && src[idx + 1u] == 'm' && src[idx + 2u] == 'p'
                        && src[idx + 3u] == 'l'
                        && (idx + 4u == n || states[idx + 4u] != 1u)) {
                        local_impl += 1u;
                    }
                }
            } else if (st == 2u) {
                // ST_NUMBER start
                if (prev_st != 2u) {
                    local_tok += 1u;
                }
            } else if (st == 3u) {
                // ST_STRING start (opening '"')
                if (prev_st != 3u && prev_st != 4u) {
                    local_tok += 1u;
                }
            } else if (st == 5u) {
                // ST_SLASH: count as punct only if not starting '//' or '/*'
                if (idx + 1u >= n || (src[idx + 1u] != '/' && src[idx + 1u] != '*')) {
                    local_tok += 1u;
                }
            } else if (st == 0u) {
                // ST_NORMAL: punct if not whitespace, not closing '"', not closing '*/'
                bool is_ws = (b == ' ' || b == '\t' || b == '\n' || b == '\r' || b == 0x0C);
                bool is_str_close = (b == '"' && prev_st == 3u);
                bool is_blk_close = (b == '/' && prev_st == 8u);
                if (!is_ws && !is_str_close && !is_blk_close) {
                    local_tok += 1u;
                }
            }
        }
    }

    s_tok[tid] = local_tok;
    s_fn[tid] = local_fn;
    s_struct[tid] = local_struct;
    s_impl[tid] = local_impl;
    __syncthreads();

    #pragma unroll
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            s_tok[tid]    += s_tok[tid + stride];
            s_fn[tid]     += s_fn[tid + stride];
            s_struct[tid] += s_struct[tid + stride];
            s_impl[tid]   += s_impl[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        if (s_tok[0])    atomicAdd((unsigned long long *)&stats_out[0], (unsigned long long)s_tok[0]);
        if (s_fn[0])     atomicAdd((unsigned long long *)&stats_out[1], (unsigned long long)s_fn[0]);
        if (s_struct[0]) atomicAdd((unsigned long long *)&stats_out[2], (unsigned long long)s_struct[0]);
        if (s_impl[0])   atomicAdd((unsigned long long *)&stats_out[3], (unsigned long long)s_impl[0]);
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

#define MAX_TRACKED_REGS 256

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

static __device__ __forceinline__ void emit_push(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t reg, uint32_t &err) {
    if (reg < 8) {
        emit_u8(buf, pos, cap, (uint8_t)(0x50 + reg), err);
    } else {
        emit_u8(buf, pos, cap, 0x41, err);
        emit_u8(buf, pos, cap, (uint8_t)(0x50 + (reg & 7)), err);
    }
}

static __device__ __forceinline__ void emit_pop(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t reg, uint32_t &err) {
    if (reg < 8) {
        emit_u8(buf, pos, cap, (uint8_t)(0x58 + reg), err);
    } else {
        emit_u8(buf, pos, cap, 0x41, err);
        emit_u8(buf, pos, cap, (uint8_t)(0x58 + (reg & 7)), err);
    }
}

static __device__ __forceinline__ void emit_alu_rr(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t op_mr, uint8_t dst, uint8_t src, uint32_t &err) {
    uint8_t rex = (uint8_t)(0x48 | (((src >> 3) & 1) << 2) | ((dst >> 3) & 1));
    uint8_t modrm = (uint8_t)(0xC0 | ((src & 7) << 3) | (dst & 7));
    emit_u8(buf, pos, cap, rex, err);
    emit_u8(buf, pos, cap, op_mr, err);
    emit_u8(buf, pos, cap, modrm, err);
}

static __device__ __forceinline__ void emit_alu_imm(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t reg, uint8_t ext, int32_t imm, uint32_t &err) {
    uint8_t rex = (uint8_t)(0x48 | ((reg >> 3) & 1));
    uint8_t modrm = (uint8_t)(0xC0 | (ext << 3) | (reg & 7));
    if (imm >= -128 && imm <= 127) {
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, 0x83, err);
        emit_u8(buf, pos, cap, modrm, err);
        emit_u8(buf, pos, cap, (uint8_t)(int8_t)imm, err);
    } else {
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, 0x81, err);
        emit_u8(buf, pos, cap, modrm, err);
        emit_i32(buf, pos, cap, imm, err);
    }
}

static __device__ __forceinline__ void emit_shift_imm(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t reg, uint8_t ext_base, uint8_t imm, uint32_t &err) {
    uint8_t rex = (uint8_t)(0x48 | ((reg >> 3) & 1));
    uint8_t modrm = (uint8_t)(ext_base | (reg & 7));
    if (imm == 1) {
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, 0xD1, err);
        emit_u8(buf, pos, cap, modrm, err);
    } else {
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, 0xC1, err);
        emit_u8(buf, pos, cap, modrm, err);
        emit_u8(buf, pos, cap, imm, err);
    }
}

static __device__ __forceinline__ void emit_imul_imm(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t dst, uint8_t src, int32_t imm, uint32_t &err) {
    uint8_t rex = (uint8_t)(0x48 | (((dst >> 3) & 1) << 2) | ((src >> 3) & 1));
    uint8_t modrm = (uint8_t)(0xC0 | ((dst & 7) << 3) | (src & 7));
    if (imm >= -128 && imm <= 127) {
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, 0x6B, err);
        emit_u8(buf, pos, cap, modrm, err);
        emit_u8(buf, pos, cap, (uint8_t)(int8_t)imm, err);
    } else {
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, 0x69, err);
        emit_u8(buf, pos, cap, modrm, err);
        emit_i32(buf, pos, cap, imm, err);
    }
}

static __device__ __forceinline__ void emit_mov_rr(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t dst, uint8_t src, uint32_t &err) {
    emit_alu_rr(buf, pos, cap, 0x89, dst, src, err);
}

static __device__ __forceinline__ void emit_rbp_mem(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t op, uint8_t reg, int32_t disp, uint32_t &err) {
    uint8_t rex = (uint8_t)(0x48 | (((reg >> 3) & 1) << 2));
    if (disp >= -128 && disp <= 127) {
        uint8_t modrm = (uint8_t)(0x45 | ((reg & 7) << 3));
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, op, err);
        emit_u8(buf, pos, cap, modrm, err);
        emit_u8(buf, pos, cap, (uint8_t)(int8_t)disp, err);
    } else {
        uint8_t modrm = (uint8_t)(0x85 | ((reg & 7) << 3));
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, op, err);
        emit_u8(buf, pos, cap, modrm, err);
        emit_i32(buf, pos, cap, disp, err);
    }
}

static __device__ __forceinline__ void emit_imul_rr(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t dst, uint8_t src, uint32_t &err) {
    uint8_t rex = (uint8_t)(0x48 | (((dst >> 3) & 1) << 2) | ((src >> 3) & 1));
    uint8_t modrm = (uint8_t)(0xC0 | ((dst & 7) << 3) | (src & 7));
    emit_u8(buf, pos, cap, rex, err);
    emit_u8(buf, pos, cap, 0x0F, err);
    emit_u8(buf, pos, cap, 0xAF, err);
    emit_u8(buf, pos, cap, modrm, err);
}

static __device__ __forceinline__ void emit_imul_rm_rbp(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t dst, int32_t disp, uint32_t &err) {
    uint8_t rex = (uint8_t)(0x48 | (((dst >> 3) & 1) << 2));
    if (disp >= -128 && disp <= 127) {
        uint8_t modrm = (uint8_t)(0x45 | ((dst & 7) << 3));
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, 0x0F, err);
        emit_u8(buf, pos, cap, 0xAF, err);
        emit_u8(buf, pos, cap, modrm, err);
        emit_u8(buf, pos, cap, (uint8_t)(int8_t)disp, err);
    } else {
        uint8_t modrm = (uint8_t)(0x85 | ((dst & 7) << 3));
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, 0x0F, err);
        emit_u8(buf, pos, cap, 0xAF, err);
        emit_u8(buf, pos, cap, modrm, err);
        emit_i32(buf, pos, cap, disp, err);
    }
}

static __device__ __forceinline__ void emit_mov_imm64_reg(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t dst, int64_t imm, uint32_t &err) {
    if (imm == 0) {
        if (dst < 8) {
            emit_u8(buf, pos, cap, 0x31, err);
            emit_u8(buf, pos, cap, (uint8_t)(0xC0 | (dst << 3) | dst), err);
        } else {
            uint8_t d = dst & 7;
            emit_u8(buf, pos, cap, 0x45, err);
            emit_u8(buf, pos, cap, 0x31, err);
            emit_u8(buf, pos, cap, (uint8_t)(0xC0 | (d << 3) | d), err);
        }
    } else if (imm > 0 && imm <= 0xFFFFFFFFLL) {
        if (dst < 8) {
            emit_u8(buf, pos, cap, (uint8_t)(0xB8 + dst), err);
        } else {
            emit_u8(buf, pos, cap, 0x41, err);
            emit_u8(buf, pos, cap, (uint8_t)(0xB8 + (dst & 7)), err);
        }
        emit_i32(buf, pos, cap, (int32_t)(uint32_t)imm, err);
    } else if (imm >= -2147483648LL && imm < 0) {
        uint8_t rex = (uint8_t)(0x48 | ((dst >> 3) & 1));
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, 0xC7, err);
        emit_u8(buf, pos, cap, (uint8_t)(0xC0 | (dst & 7)), err);
        emit_i32(buf, pos, cap, (int32_t)imm, err);
    } else {
        uint8_t rex = (uint8_t)(0x48 | ((dst >> 3) & 1));
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, (uint8_t)(0xB8 + (dst & 7)), err);
        emit_i64(buf, pos, cap, imm, err);
    }
}

static __device__ __forceinline__ bool is_foldable_const(
    const GpuMirInst *insts,
    uint32_t inst_offset,
    uint32_t inst_count,
    uint32_t k,
    const uint16_t *reg_uses
) {
    if (k + 1 >= inst_count) return false;
    GpuMirInst cur = insts[inst_offset + k];
    if (cur.op != 1) return false;
    uint16_t c = cur.dst;
    if (c >= MAX_TRACKED_REGS || reg_uses[c] != 2) return false;
    GpuMirInst nxt = insts[inst_offset + k + 1];
    if (nxt.rhs != c || nxt.lhs == c) return false;
    switch (nxt.op) {
    case 3: case 4: case 5: case 8: case 9: case 10:
    case 14: case 15: case 16: case 17: case 18: case 19:
        return cur.imm >= -2147483648LL && cur.imm <= 2147483647LL;
    case 11: case 12:
        return cur.imm >= 0 && cur.imm <= 63;
    default:
        return false;
    }
}

static __device__ __forceinline__ bool can_elide_spill_store(
    const GpuMirInst *insts,
    uint32_t inst_offset,
    uint32_t inst_count,
    uint32_t k,
    uint16_t dst,
    const uint16_t *reg_uses
) {
    if (dst >= MAX_TRACKED_REGS || reg_uses[dst] != 2) return false;
    uint32_t nk = k + 1;
    if (nk < inst_count && is_foldable_const(insts, inst_offset, inst_count, nk, reg_uses)) {
        nk += 1;
    }
    if (nk >= inst_count) return false;
    GpuMirInst nxt = insts[inst_offset + nk];
    if (nxt.lhs == dst) {
        return (nxt.op >= 2 && nxt.op <= 19) || nxt.op == 22 || nxt.op == 23 || nxt.op == 27 || nxt.op == 28;
    } else if (nxt.rhs == dst && nk == k + 1) {
        return nxt.op == 3 || nxt.op == 5 || nxt.op == 8 || nxt.op == 9 || nxt.op == 10;
    }
    return false;
}

struct GpuRegAlloc {
    uint16_t reg_uses[MAX_TRACKED_REGS];
    int8_t  vreg_phys[MAX_TRACKED_REGS];
    int16_t vreg_spill[MAX_TRACKED_REGS];
    uint8_t saved_regs[8];
    uint32_t n_saved;
    int32_t n_spills_tracked;
    int32_t sub_rsp;
};

static __device__ __forceinline__ int8_t ra_phys(const GpuRegAlloc &ra, uint16_t reg) {
    return (reg < MAX_TRACKED_REGS) ? ra.vreg_phys[reg] : (int8_t)-1;
}

static __device__ __forceinline__ int32_t ra_spill_disp(const GpuRegAlloc &ra, uint16_t reg) {
    int32_t slot = (reg < MAX_TRACKED_REGS)
        ? (int32_t)ra.vreg_spill[reg]
        : (ra.n_spills_tracked + ((int32_t)reg - MAX_TRACKED_REGS));
    return -(((int32_t)ra.n_saved + slot + 1) * 8);
}

static __device__ __forceinline__ void ra_emit_load(const GpuRegAlloc &ra, uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t dst_phys, uint16_t vreg, int32_t &rax_vreg, uint32_t &err) {
    if (dst_phys == 0 && rax_vreg == (int32_t)vreg) {
        return;
    }
    int8_t p = ra_phys(ra, vreg);
    if (p >= 0) {
        if ((uint8_t)p != dst_phys) {
            emit_mov_rr(buf, pos, cap, dst_phys, (uint8_t)p, err);
        }
    } else {
        emit_rbp_mem(buf, pos, cap, 0x8B, dst_phys, ra_spill_disp(ra, vreg), err);
    }
    if (dst_phys == 0) {
        rax_vreg = (int32_t)vreg;
    }
}

static __device__ __forceinline__ void ra_emit_store(const GpuRegAlloc &ra, uint8_t *buf, uint32_t &pos, uint32_t cap, uint16_t vreg, uint8_t src_phys, uint32_t &err) {
    int8_t p = ra_phys(ra, vreg);
    if (p >= 0) {
        if ((uint8_t)p != src_phys) {
            emit_mov_rr(buf, pos, cap, (uint8_t)p, src_phys, err);
        }
    } else {
        emit_rbp_mem(buf, pos, cap, 0x89, src_phys, ra_spill_disp(ra, vreg), err);
    }
}

static __device__ __forceinline__ void ra_emit_store_rax_or_elide(
    const GpuRegAlloc &ra,
    uint8_t *buf,
    uint32_t &pos,
    uint32_t cap,
    const GpuMirInst *insts,
    uint32_t inst_offset,
    uint32_t inst_count,
    uint32_t k,
    uint16_t dst,
    int32_t &rax_vreg,
    uint32_t &err
) {
    int8_t pd = ra_phys(ra, dst);
    if (pd >= 0) {
        emit_mov_rr(buf, pos, cap, (uint8_t)pd, 0, err);
    } else if (!can_elide_spill_store(insts, inst_offset, inst_count, k, dst, ra.reg_uses)) {
        emit_rbp_mem(buf, pos, cap, 0x89, 0, ra_spill_disp(ra, dst), err);
    }
    rax_vreg = (int32_t)dst;
}

static __device__ __forceinline__ void bump_use(uint16_t *uses, uint32_t *scores, uint16_t r, uint32_t w) {
    if (r < MAX_TRACKED_REGS) {
        if (uses[r] < 65535u) uses[r]++;
        uint32_t ns = scores[r] + w;
        scores[r] = (ns < scores[r]) ? 0xFFFFFFFFu : ns;
    }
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

    // 1-pass loop-weighted frequency physical register allocation (matches CPU oracle byte-for-byte)
    GpuRegAlloc ra;
    uint32_t reg_score[MAX_TRACKED_REGS];
    for (int r = 0; r < MAX_TRACKED_REGS; ++r) {
        ra.reg_uses[r] = 0;
        reg_score[r] = 0;
        ra.vreg_phys[r] = -1;
        ra.vreg_spill[r] = -1;
    }

    uint32_t label_idx[64];
    for (int l = 0; l < 64; ++l) label_idx[l] = 0xFFFFFFFFu;
    uint32_t loop_start[16];
    uint32_t loop_end[16];
    uint32_t n_loops = 0;
    for (uint32_t k = 0; k < fn.inst_count; ++k) {
        GpuMirInst in = insts[fn.inst_offset + k];
        if (in.op == 20) {
            if (in.imm >= 0 && in.imm < 64) label_idx[in.imm] = k;
        } else if (in.op == 21) {
            if (in.imm >= 0 && in.imm < 64 && label_idx[in.imm] != 0xFFFFFFFFu && label_idx[in.imm] < k && n_loops < 16) {
                loop_start[n_loops] = label_idx[in.imm];
                loop_end[n_loops] = k;
                n_loops++;
            }
        }
    }

    bool has_call = false;
    int64_t max_param = -1;
    for (uint32_t k = 0; k < fn.inst_count; ++k) {
        uint32_t w = 1;
        for (uint32_t l = 0; l < n_loops; ++l) {
            if (k >= loop_start[l] && k <= loop_end[l] && w < 64) {
                w *= 8;
            }
        }
        GpuMirInst in = insts[fn.inst_offset + k];
        switch (in.op) {
        case 0: case 20: case 21: break;
        case 1: bump_use(ra.reg_uses, reg_score, in.dst, w); break;
        case 2: case 13:
            bump_use(ra.reg_uses, reg_score, in.dst, w);
            bump_use(ra.reg_uses, reg_score, in.lhs, w);
            break;
        case 3: case 4: case 5: case 6: case 7: case 8: case 9: case 10: case 11: case 12:
        case 14: case 15: case 16: case 17: case 18: case 19:
        case 27: case 28:
            bump_use(ra.reg_uses, reg_score, in.dst, w);
            bump_use(ra.reg_uses, reg_score, in.lhs, w);
            bump_use(ra.reg_uses, reg_score, in.rhs, w);
            break;
        case 22: case 23:
            bump_use(ra.reg_uses, reg_score, in.lhs, w);
            break;
        case 24:
            if (in.imm > max_param) max_param = in.imm;
            bump_use(ra.reg_uses, reg_score, in.dst, w);
            break;
        case 25:
            has_call = true;
            bump_use(ra.reg_uses, reg_score, in.lhs, w);
            break;
        case 26:
            has_call = true;
            bump_use(ra.reg_uses, reg_score, in.dst, w);
            break;
        default: break;
        }
    }

    uint8_t pool[12];
    uint32_t pool_len = 0;
    if (!has_call) {
        pool[pool_len++] = 10; // r10
        pool[pool_len++] = 11; // r11
        if (abi != 0 || max_param < 2) {
            pool[pool_len++] = 8; // r8
            pool[pool_len++] = 9; // r9
        }
    }
    pool[pool_len++] = 3;  // rbx
    pool[pool_len++] = 12; // r12
    pool[pool_len++] = 13; // r13
    pool[pool_len++] = 14; // r14
    pool[pool_len++] = 15; // r15
    if (abi == 0) {
        pool[pool_len++] = 6; // rsi
        pool[pool_len++] = 7; // rdi
    }

    ra.n_saved = 0;
    for (uint32_t s = 0; s < pool_len; ++s) {
        uint8_t phys = pool[s];
        int best_r = MAX_TRACKED_REGS;
        uint32_t best_s = 0;
        for (int r = 0; r < MAX_TRACKED_REGS; ++r) {
            if (ra.vreg_phys[r] == -1 && reg_score[r] > best_s) {
                best_s = reg_score[r];
                best_r = r;
            }
        }
        if (best_r == MAX_TRACKED_REGS) break;
        ra.vreg_phys[best_r] = (int8_t)phys;
        if (phys == 3 || phys == 6 || phys == 7 || phys >= 12) {
            ra.saved_regs[ra.n_saved++] = phys;
        }
    }

    int32_t n_spills_tracked = 0;
    for (int r = 0; r < MAX_TRACKED_REGS; ++r) {
        if (ra.vreg_phys[r] == -1 && ra.reg_uses[r] > 0) {
            ra.vreg_spill[r] = (int16_t)n_spills_tracked;
            n_spills_tracked++;
        }
    }
    ra.n_spills_tracked = n_spills_tracked;

    int32_t extra_spills = (fn.reg_count > MAX_TRACKED_REGS) ? ((int32_t)fn.reg_count - MAX_TRACKED_REGS) : 0;
    int32_t n_spills = n_spills_tracked + extra_spills;
    int32_t total_needed = ((int32_t)ra.n_saved + n_spills) * 8;
    int32_t total_aligned = (total_needed + 15) & ~15;
    ra.sub_rsp = total_aligned - (int32_t)ra.n_saved * 8;

    // Prologue: push rbp; mov rbp, rsp; push saved_regs...; sub rsp, sub_rsp
    emit_u8(buf, pos, stride_bytes, 0x55, err);
    emit_u8(buf, pos, stride_bytes, 0x48, err);
    emit_u8(buf, pos, stride_bytes, 0x89, err);
    emit_u8(buf, pos, stride_bytes, 0xE5, err);
    for (uint32_t i = 0; i < ra.n_saved; ++i) {
        emit_push(buf, pos, stride_bytes, ra.saved_regs[i], err);
    }
    if (ra.sub_rsp > 0) {
        if (ra.sub_rsp <= 127) {
            emit_u8(buf, pos, stride_bytes, 0x48, err);
            emit_u8(buf, pos, stride_bytes, 0x83, err);
            emit_u8(buf, pos, stride_bytes, 0xEC, err);
            emit_u8(buf, pos, stride_bytes, (uint8_t)ra.sub_rsp, err);
        } else {
            emit_u8(buf, pos, stride_bytes, 0x48, err);
            emit_u8(buf, pos, stride_bytes, 0x81, err);
            emit_u8(buf, pos, stride_bytes, 0xEC, err);
            emit_i32(buf, pos, stride_bytes, ra.sub_rsp, err);
        }
    }

    uint32_t label_pos[64];
    uint32_t fix_patch[128];
    uint16_t fix_lbl[128];
    uint32_t n_fix = 0;
    int32_t rax_vreg = -1;
    bool has_folded_imm = false;
    int64_t folded_imm = 0;

    uint32_t k = 0;
    while (k < fn.inst_count && !err) {
        GpuMirInst in = insts[fn.inst_offset + k];
        if (!has_folded_imm && is_foldable_const(insts, fn.inst_offset, fn.inst_count, k, ra.reg_uses)) {
            has_folded_imm = true;
            folded_imm = in.imm;
            k += 1;
            continue;
        }
        bool use_imm = has_folded_imm;
        int64_t imm_val = folded_imm;
        has_folded_imm = false;

        switch (in.op) {
        case 0: break; // Nop
        case 24: { // Param
            uint8_t src_reg = 0;
            if (abi == 0) { // Win64
                if (in.imm == 0) src_reg = 1;
                else if (in.imm == 1) src_reg = 2;
                else if (in.imm == 2) src_reg = 8;
                else if (in.imm == 3) src_reg = 9;
                else { err = 3; break; }
            } else { // SysV
                if (in.imm == 0) src_reg = 7;
                else if (in.imm == 1) src_reg = 6;
                else if (in.imm == 2) src_reg = 2;
                else if (in.imm == 3) src_reg = 1;
                else { err = 3; break; }
            }
            ra_emit_store(ra, buf, pos, stride_bytes, in.dst, src_reg, err);
            if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
            break;
        }
        case 1: { // ConstI64
            int8_t pd = ra_phys(ra, in.dst);
            if (pd >= 0) {
                emit_mov_imm64_reg(buf, pos, stride_bytes, (uint8_t)pd, in.imm, err);
                if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
            } else if (in.imm >= -2147483648LL && in.imm <= 2147483647LL) {
                emit_rbp_mem(buf, pos, stride_bytes, 0xC7, 0, ra_spill_disp(ra, in.dst), err);
                emit_i32(buf, pos, stride_bytes, (int32_t)in.imm, err);
                if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
            } else {
                emit_mov_imm64_reg(buf, pos, stride_bytes, 0, in.imm, err);
                ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
            }
            break;
        }
        case 2: { // Copy
            if (in.dst != in.lhs) {
                int8_t pd = ra_phys(ra, in.dst);
                int8_t pl = ra_phys(ra, in.lhs);
                if (rax_vreg == (int32_t)in.lhs) {
                    ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
                } else if (pd >= 0 && pl >= 0) {
                    emit_mov_rr(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pl, err);
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else if (pd >= 0) {
                    emit_rbp_mem(buf, pos, stride_bytes, 0x8B, (uint8_t)pd, ra_spill_disp(ra, in.lhs), err);
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else if (pl >= 0) {
                    emit_rbp_mem(buf, pos, stride_bytes, 0x89, (uint8_t)pl, ra_spill_disp(ra, in.dst), err);
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else {
                    ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                    ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
                }
            }
            break;
        }
        case 3: case 4: case 8: case 9: case 10: { // Add, Sub, BitAnd, BitOr, BitXor
            uint8_t op_mr   = (in.op == 3) ? 0x01 : (in.op == 4) ? 0x29 : (in.op == 8) ? 0x21 : (in.op == 9) ? 0x09 : 0x31;
            uint8_t op_rm   = (in.op == 3) ? 0x03 : (in.op == 4) ? 0x2B : (in.op == 8) ? 0x23 : (in.op == 9) ? 0x0B : 0x33;
            uint8_t imm_ext = (in.op == 3) ? 0    : (in.op == 4) ? 5    : (in.op == 8) ? 4    : (in.op == 9) ? 1    : 6;
            bool is_comm = (in.op != 4);
            int8_t pd = ra_phys(ra, in.dst);
            if (use_imm) {
                if (in.dst == in.lhs && pd >= 0) {
                    emit_alu_imm(buf, pos, stride_bytes, (uint8_t)pd, imm_ext, (int32_t)imm_val, err);
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else {
                    ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                    emit_alu_imm(buf, pos, stride_bytes, 0, imm_ext, (int32_t)imm_val, err);
                    ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
                }
            } else {
                uint16_t lhs = in.lhs;
                uint16_t rhs = in.rhs;
                if (in.dst == lhs && pd >= 0) {
                    int8_t pr = ra_phys(ra, rhs);
                    if (pr >= 0) {
                        emit_alu_rr(buf, pos, stride_bytes, op_mr, (uint8_t)pd, (uint8_t)pr, err);
                    } else if (rax_vreg == (int32_t)rhs) {
                        emit_alu_rr(buf, pos, stride_bytes, op_mr, (uint8_t)pd, 0, err);
                    } else {
                        emit_rbp_mem(buf, pos, stride_bytes, op_rm, (uint8_t)pd, ra_spill_disp(ra, rhs), err);
                    }
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else {
                    if (is_comm && rax_vreg == (int32_t)rhs && rax_vreg != (int32_t)lhs) {
                        uint16_t tmp = lhs; lhs = rhs; rhs = tmp;
                    }
                    ra_emit_load(ra, buf, pos, stride_bytes, 0, lhs, rax_vreg, err);
                    int8_t pr = ra_phys(ra, rhs);
                    if (pr >= 0) {
                        emit_alu_rr(buf, pos, stride_bytes, op_mr, 0, (uint8_t)pr, err);
                    } else {
                        emit_rbp_mem(buf, pos, stride_bytes, op_rm, 0, ra_spill_disp(ra, rhs), err);
                    }
                    ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
                }
            }
            break;
        }
        case 5: { // Mul
            int8_t pd = ra_phys(ra, in.dst);
            if (use_imm) {
                if (in.dst == in.lhs && pd >= 0) {
                    emit_imul_imm(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pd, (int32_t)imm_val, err);
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else {
                    int8_t pl = ra_phys(ra, in.lhs);
                    if (pd >= 0 && pl >= 0) {
                        emit_imul_imm(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pl, (int32_t)imm_val, err);
                        if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                    } else {
                        ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                        emit_imul_imm(buf, pos, stride_bytes, 0, 0, (int32_t)imm_val, err);
                        ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
                    }
                }
            } else {
                uint16_t lhs = in.lhs;
                uint16_t rhs = in.rhs;
                if (in.dst == lhs && pd >= 0) {
                    int8_t pr = ra_phys(ra, rhs);
                    if (pr >= 0) {
                        emit_imul_rr(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pr, err);
                    } else if (rax_vreg == (int32_t)rhs) {
                        emit_imul_rr(buf, pos, stride_bytes, (uint8_t)pd, 0, err);
                    } else {
                        emit_imul_rm_rbp(buf, pos, stride_bytes, (uint8_t)pd, ra_spill_disp(ra, rhs), err);
                    }
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else {
                    if (rax_vreg == (int32_t)rhs && rax_vreg != (int32_t)lhs) {
                        uint16_t tmp = lhs; lhs = rhs; rhs = tmp;
                    }
                    ra_emit_load(ra, buf, pos, stride_bytes, 0, lhs, rax_vreg, err);
                    int8_t pr = ra_phys(ra, rhs);
                    if (pr >= 0) {
                        emit_imul_rr(buf, pos, stride_bytes, 0, (uint8_t)pr, err);
                    } else {
                        emit_imul_rm_rbp(buf, pos, stride_bytes, 0, ra_spill_disp(ra, rhs), err);
                    }
                    ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
                }
            }
            break;
        }
        case 6: // Div
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            ra_emit_load(ra, buf, pos, stride_bytes, 1, in.rhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x99, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0xF7, err); emit_u8(buf, pos, stride_bytes, 0xF9, err);
            ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
            break;
        case 7: // Rem
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            ra_emit_load(ra, buf, pos, stride_bytes, 1, in.rhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x99, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0xF7, err); emit_u8(buf, pos, stride_bytes, 0xF9, err);
            rax_vreg = -1;
            ra_emit_store(ra, buf, pos, stride_bytes, in.dst, 2, err);
            break;
        case 11: case 12: { // Shl, Shr
            uint8_t ext = (in.op == 11) ? 0xE0 : 0xF8;
            int8_t pd = ra_phys(ra, in.dst);
            if (use_imm) {
                if (in.dst == in.lhs && pd >= 0) {
                    emit_shift_imm(buf, pos, stride_bytes, (uint8_t)pd, ext, (uint8_t)imm_val, err);
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else {
                    ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                    emit_shift_imm(buf, pos, stride_bytes, 0, ext, (uint8_t)imm_val, err);
                    ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
                }
            } else if (in.dst == in.lhs && pd >= 0) {
                ra_emit_load(ra, buf, pos, stride_bytes, 1, in.rhs, rax_vreg, err);
                uint8_t p = (uint8_t)pd;
                uint8_t rex = (uint8_t)(0x48 | ((p >> 3) & 1));
                emit_u8(buf, pos, stride_bytes, rex, err);
                emit_u8(buf, pos, stride_bytes, 0xD3, err);
                emit_u8(buf, pos, stride_bytes, (uint8_t)(ext | (p & 7)), err);
                if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
            } else {
                ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                ra_emit_load(ra, buf, pos, stride_bytes, 1, in.rhs, rax_vreg, err);
                emit_u8(buf, pos, stride_bytes, 0x48, err);
                emit_u8(buf, pos, stride_bytes, 0xD3, err);
                emit_u8(buf, pos, stride_bytes, ext, err);
                ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
            }
            break;
        }
        case 13: { // Neg
            int8_t pd = ra_phys(ra, in.dst);
            if (in.dst == in.lhs && pd >= 0) {
                uint8_t p = (uint8_t)pd;
                uint8_t rex = (uint8_t)(0x48 | ((p >> 3) & 1));
                emit_u8(buf, pos, stride_bytes, rex, err);
                emit_u8(buf, pos, stride_bytes, 0xF7, err);
                emit_u8(buf, pos, stride_bytes, (uint8_t)(0xD8 | (p & 7)), err);
                if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
            } else {
                ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0xF7, err); emit_u8(buf, pos, stride_bytes, 0xD8, err);
                ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
            }
            break;
        }
        case 14: case 15: case 16: case 17: case 18: case 19: {
            uint8_t setcc = (in.op == 14) ? 0x94 : (in.op == 15) ? 0x95 : (in.op == 16) ? 0x9C :
                            (in.op == 17) ? 0x9E : (in.op == 18) ? 0x9F : 0x9D;
            int8_t pl = ra_phys(ra, in.lhs);
            if (use_imm) {
                if (pl >= 0) {
                    emit_alu_imm(buf, pos, stride_bytes, (uint8_t)pl, 7, (int32_t)imm_val, err);
                } else {
                    ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                    emit_alu_imm(buf, pos, stride_bytes, 0, 7, (int32_t)imm_val, err);
                }
            } else {
                int8_t pr = ra_phys(ra, in.rhs);
                if (pl >= 0) {
                    if (pr >= 0) {
                        emit_alu_rr(buf, pos, stride_bytes, 0x39, (uint8_t)pl, (uint8_t)pr, err);
                    } else if (rax_vreg == (int32_t)in.rhs) {
                        emit_alu_rr(buf, pos, stride_bytes, 0x39, (uint8_t)pl, 0, err);
                    } else {
                        emit_rbp_mem(buf, pos, stride_bytes, 0x3B, (uint8_t)pl, ra_spill_disp(ra, in.rhs), err);
                    }
                } else {
                    ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                    if (pr >= 0) {
                        emit_alu_rr(buf, pos, stride_bytes, 0x39, 0, (uint8_t)pr, err);
                    } else {
                        emit_rbp_mem(buf, pos, stride_bytes, 0x3B, 0, ra_spill_disp(ra, in.rhs), err);
                    }
                }
            }
            if (k + 1 < fn.inst_count) {
                GpuMirInst nxt = insts[fn.inst_offset + k + 1];
                if (nxt.op == 22 && nxt.lhs == in.dst && in.dst < MAX_TRACKED_REGS && ra.reg_uses[in.dst] == 2) {
                    uint8_t inv_jcc = (uint8_t)((setcc - 0x10) ^ 1);
                    emit_u8(buf, pos, stride_bytes, 0x0F, err);
                    emit_u8(buf, pos, stride_bytes, inv_jcc, err);
                    if (n_fix < 128) { fix_patch[n_fix] = pos; fix_lbl[n_fix] = (uint16_t)nxt.imm; n_fix++; } else err = 5;
                    emit_i32(buf, pos, stride_bytes, 0, err);
                    k += 2;
                    continue;
                }
            }
            emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, setcc, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0xB6, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
            break;
        }
        case 20: // Label
            if (in.imm >= 0 && in.imm < 64) label_pos[in.imm] = pos; else err = 4;
            rax_vreg = -1;
            break;
        case 21: // Jmp
            emit_u8(buf, pos, stride_bytes, 0xE9, err);
            if (n_fix < 128) { fix_patch[n_fix] = pos; fix_lbl[n_fix] = (uint16_t)in.imm; n_fix++; } else err = 5;
            emit_i32(buf, pos, stride_bytes, 0, err);
            rax_vreg = -1;
            break;
        case 22: { // BrIfZero
            int8_t pl = ra_phys(ra, in.lhs);
            if (pl >= 0) {
                emit_alu_rr(buf, pos, stride_bytes, 0x85, (uint8_t)pl, (uint8_t)pl, err);
            } else {
                ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x85, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            }
            emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x84, err);
            if (n_fix < 128) { fix_patch[n_fix] = pos; fix_lbl[n_fix] = (uint16_t)in.imm; n_fix++; } else err = 5;
            emit_i32(buf, pos, stride_bytes, 0, err);
            break;
        }
        case 23: // Ret
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            if (ra.sub_rsp > 0) {
                if (ra.n_saved == 0) {
                    emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x89, err); emit_u8(buf, pos, stride_bytes, 0xEC, err);
                } else {
                    int8_t disp = (int8_t)(-((int32_t)ra.n_saved * 8));
                    emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x8D, err); emit_u8(buf, pos, stride_bytes, 0x65, err);
                    emit_u8(buf, pos, stride_bytes, (uint8_t)disp, err);
                }
            }
            for (int i = (int)ra.n_saved - 1; i >= 0; --i) {
                emit_pop(buf, pos, stride_bytes, ra.saved_regs[i], err);
            }
            emit_u8(buf, pos, stride_bytes, 0x5D, err); emit_u8(buf, pos, stride_bytes, 0xC3, err);
            rax_vreg = -1;
            break;
        case 25: { // Arg (lhs=reg, imm=arg_idx 0..3)
            uint8_t dst_reg = 0;
            if (abi == 0) { // Win64: rcx, rdx, r8, r9
                if (in.imm == 0) dst_reg = 1;
                else if (in.imm == 1) dst_reg = 2;
                else if (in.imm == 2) dst_reg = 8;
                else if (in.imm == 3) dst_reg = 9;
                else { err = 3; break; }
            } else { // SysV: rdi, rsi, rdx, rcx
                if (in.imm == 0) dst_reg = 7;
                else if (in.imm == 1) dst_reg = 6;
                else if (in.imm == 2) dst_reg = 2;
                else if (in.imm == 3) dst_reg = 1;
                else { err = 3; break; }
            }
            ra_emit_load(ra, buf, pos, stride_bytes, dst_reg, in.lhs, rax_vreg, err);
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
            ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
            break;
        }
        case 27: // Load64 (dst, lhs=base_ptr_reg, rhs=index_reg)
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            ra_emit_load(ra, buf, pos, stride_bytes, 1, in.rhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x8B, err); emit_u8(buf, pos, stride_bytes, 0x04, err); emit_u8(buf, pos, stride_bytes, 0xC8, err);
            ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
            break;
        case 28: // Store64 (dst=val_reg, lhs=base_ptr_reg, rhs=index_reg)
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            ra_emit_load(ra, buf, pos, stride_bytes, 1, in.rhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x8D, err); emit_u8(buf, pos, stride_bytes, 0x04, err); emit_u8(buf, pos, stride_bytes, 0xC8, err);
            rax_vreg = -1;
            ra_emit_load(ra, buf, pos, stride_bytes, 1, in.dst, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x89, err); emit_u8(buf, pos, stride_bytes, 0x08, err);
            break;
        default:
            err = 6;
            break;
        }
        k += 1;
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
