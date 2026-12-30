#include <stdint.h>

#if defined(__HIP__) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif
#include <hip/hip_runtime.h>
#define GPURUSTC_LAUNCH_BOUNDS_64 __launch_bounds__(64, 4)
#else
#define GPURUSTC_LAUNCH_BOUNDS_64 __launch_bounds__(64, 8)
#endif

extern "C" {

// ============================================================================
// Phase 1: 9-State DFA Monoid Parallel Rust Lexer (matches gpurustc-lexer)
// 36-bit nibble-packed uint64_t monoid (9 states x 4 bits): zero array indexing,
// zero AMDGPU scratch spills, clean 8-byte aligned 4 KiB LDS scan buffer.
// ============================================================================
typedef uint64_t DfaTrans;

static __device__ __forceinline__ DfaTrans dfa_identity() {
    return 0x0000000876543210ull;
}

static __device__ __forceinline__ DfaTrans dfa_for_byte(uint8_t b) {
    bool is_alpha = (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || b == '_';
    bool is_digit = (b >= '0' && b <= '9');

    uint64_t normal_next = is_alpha ? 1ull : (is_digit ? 2ull : (b == '"' ? 3ull : (b == '/' ? 5ull : 0ull)));
    uint64_t ident_next  = (is_alpha || is_digit) ? 1ull : normal_next;
    uint64_t num_next    = (is_digit || is_alpha) ? 2ull : normal_next;
    uint64_t str_next    = (b == '\\') ? 4ull : (b == '"' ? 0ull : 3ull);
    uint64_t slash_next  = (b == '/') ? 6ull : (b == '*' ? 7ull : normal_next);
    uint64_t line_next   = (b == '\n') ? 0ull : 6ull;
    uint64_t blk_next    = (b == '*') ? 8ull : 7ull;
    uint64_t star_next   = (b == '/') ? 0ull : (b == '*' ? 8ull : 7ull);

    return normal_next
        | (ident_next << 4)
        | (num_next   << 8)
        | (str_next   << 12)
        | (3ull       << 16) // ST_STRING_ESC -> ST_STRING
        | (slash_next << 20)
        | (line_next  << 24)
        | (blk_next   << 28)
        | (star_next  << 32);
}

static __device__ __forceinline__ DfaTrans dfa_compose(DfaTrans a, DfaTrans b) {
    DfaTrans r = 0ull;
    #pragma unroll
    for (int s = 0; s < 9; ++s) {
        uint32_t mid = (uint32_t)((a >> (s * 4)) & 0xFu);
        uint64_t dst = (b >> (mid * 4u)) & 0xFull;
        r |= (dst << (s * 4));
    }
    return r;
}

// 256-thread block inclusive prefix scan over 64-bit packed DfaTrans in shared memory.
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

// Pass 1: Each 256-thread block loads 1024 bytes coalesced (4 bytes/thread via
// 32-bit word loads on full blocks — zero s_src LDS, zero first barrier),
// reduces its 4 bytes in registers, runs a 256-element shared-memory scan,
// and writes the block's total DfaTrans to block_totals[blockIdx.x].
__global__ void k_dfa_block_scan(
    const uint8_t *src,
    DfaTrans *block_totals,
    uint32_t n
) {
    __shared__ DfaTrans s_buf[2][256];

    uint32_t tid = threadIdx.x;
    uint32_t base = blockIdx.x * 1024u;
    DfaTrans acc;

    if (base + 1024u <= n) {
        uint32_t w = ((const uint32_t *)(src + base))[tid];
        DfaTrans t0 = dfa_for_byte((uint8_t)(w & 0xFFu));
        DfaTrans t1 = dfa_for_byte((uint8_t)((w >> 8) & 0xFFu));
        DfaTrans t2 = dfa_for_byte((uint8_t)((w >> 16) & 0xFFu));
        DfaTrans t3 = dfa_for_byte((uint8_t)((w >> 24) & 0xFFu));
        acc = dfa_compose(dfa_compose(t0, t1), dfa_compose(t2, t3));
    } else {
        uint32_t local_off = tid * 4u;
        acc = dfa_identity();
        #pragma unroll
        for (uint32_t k = 0; k < 4; ++k) {
            uint32_t idx = base + local_off + k;
            if (idx < n) {
                acc = dfa_compose(acc, dfa_for_byte(src[idx]));
            }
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
// across its 1024 bytes via 32-bit coalesced word loads/stores and writes final uint8_t states[i].
__global__ void k_dfa_apply_prefix(
    const uint8_t *src,
    const DfaTrans *block_totals,
    uint8_t *states,
    uint32_t n
) {
    __shared__ DfaTrans s_buf[2][256];

    uint32_t tid = threadIdx.x;
    uint32_t base = blockIdx.x * 1024u;
    uint32_t local_off = tid * 4u;
    bool full = (base + 1024u <= n);

    uint8_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
    if (full) {
        uint32_t w = ((const uint32_t *)(src + base))[tid];
        b0 = (uint8_t)(w & 0xFFu);
        b1 = (uint8_t)((w >> 8) & 0xFFu);
        b2 = (uint8_t)((w >> 16) & 0xFFu);
        b3 = (uint8_t)((w >> 24) & 0xFFu);
    } else {
        if (base + local_off + 0u < n) b0 = src[base + local_off + 0u];
        if (base + local_off + 1u < n) b1 = src[base + local_off + 1u];
        if (base + local_off + 2u < n) b2 = src[base + local_off + 2u];
        if (base + local_off + 3u < n) b3 = src[base + local_off + 3u];
    }

    DfaTrans t0 = (full || base + local_off + 0u < n) ? dfa_for_byte(b0) : dfa_identity();
    DfaTrans t1 = (full || base + local_off + 1u < n) ? dfa_for_byte(b1) : dfa_identity();
    DfaTrans t2 = (full || base + local_off + 2u < n) ? dfa_for_byte(b2) : dfa_identity();
    DfaTrans t3 = (full || base + local_off + 3u < n) ? dfa_for_byte(b3) : dfa_identity();

    DfaTrans acc = dfa_compose(dfa_compose(t0, t1), dfa_compose(t2, t3));
    block_inclusive_scan_256(acc, s_buf, tid);

    uint8_t init_state = (blockIdx.x == 0u) ? 0u : (uint8_t)(block_totals[blockIdx.x - 1u] & 0xFull);
    uint8_t st = (tid == 0u) ? init_state : (uint8_t)((s_buf[0][tid - 1u] >> (init_state * 4u)) & 0xFull);

    uint8_t st0 = (uint8_t)((t0 >> (st * 4u)) & 0xFull);
    uint8_t st1 = (uint8_t)((t1 >> (st0 * 4u)) & 0xFull);
    uint8_t st2 = (uint8_t)((t2 >> (st1 * 4u)) & 0xFull);
    uint8_t st3 = (uint8_t)((t3 >> (st2 * 4u)) & 0xFull);

    if (full) {
        uint32_t st4 = (uint32_t)st0
            | ((uint32_t)st1 << 8)
            | ((uint32_t)st2 << 16)
            | ((uint32_t)st3 << 24);
        ((uint32_t *)(states + base))[tid] = st4;
    } else {
        if (base + local_off + 0u < n) states[base + local_off + 0u] = st0;
        if (base + local_off + 1u < n) states[base + local_off + 1u] = st1;
        if (base + local_off + 2u < n) states[base + local_off + 2u] = st2;
        if (base + local_off + 3u < n) states[base + local_off + 3u] = st3;
    }
}

// Fused Pass 3+4: Applies block_totals prefix -> states[i] (32-bit coalesced) AND
// reduces net brace delta (+1 '{', -1 '}' when state == 0) into block_deltas[blockIdx.x]
// while src & states are already hot in registers (4 KiB LDS total, zero extra barriers).
__global__ void k_dfa_apply_and_brace_scan(
    const uint8_t *src,
    const DfaTrans *block_totals,
    uint8_t *states,
    int32_t *block_deltas,
    uint32_t n
) {
    __shared__ DfaTrans s_buf[2][256];

    uint32_t tid = threadIdx.x;
    uint32_t base = blockIdx.x * 1024u;
    uint32_t local_off = tid * 4u;
    bool full = (base + 1024u <= n);

    uint8_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
    if (full) {
        uint32_t w = ((const uint32_t *)(src + base))[tid];
        b0 = (uint8_t)(w & 0xFFu);
        b1 = (uint8_t)((w >> 8) & 0xFFu);
        b2 = (uint8_t)((w >> 16) & 0xFFu);
        b3 = (uint8_t)((w >> 24) & 0xFFu);
    } else {
        if (base + local_off + 0u < n) b0 = src[base + local_off + 0u];
        if (base + local_off + 1u < n) b1 = src[base + local_off + 1u];
        if (base + local_off + 2u < n) b2 = src[base + local_off + 2u];
        if (base + local_off + 3u < n) b3 = src[base + local_off + 3u];
    }

    DfaTrans t0 = (full || base + local_off + 0u < n) ? dfa_for_byte(b0) : dfa_identity();
    DfaTrans t1 = (full || base + local_off + 1u < n) ? dfa_for_byte(b1) : dfa_identity();
    DfaTrans t2 = (full || base + local_off + 2u < n) ? dfa_for_byte(b2) : dfa_identity();
    DfaTrans t3 = (full || base + local_off + 3u < n) ? dfa_for_byte(b3) : dfa_identity();

    DfaTrans acc = dfa_compose(dfa_compose(t0, t1), dfa_compose(t2, t3));
    block_inclusive_scan_256(acc, s_buf, tid);

    uint8_t init_state = (blockIdx.x == 0u) ? 0u : (uint8_t)(block_totals[blockIdx.x - 1u] & 0xFull);
    uint8_t st = (tid == 0u) ? init_state : (uint8_t)((s_buf[0][tid - 1u] >> (init_state * 4u)) & 0xFull);
    int32_t local_delta = 0;

    uint8_t st0 = (uint8_t)((t0 >> (st * 4u)) & 0xFull);
    uint8_t st1 = (uint8_t)((t1 >> (st0 * 4u)) & 0xFull);
    uint8_t st2 = (uint8_t)((t2 >> (st1 * 4u)) & 0xFull);
    uint8_t st3 = (uint8_t)((t3 >> (st2 * 4u)) & 0xFull);

    if (full) {
        if (st0 == 0u) local_delta += (b0 == '{') ? 1 : ((b0 == '}') ? -1 : 0);
        if (st1 == 0u) local_delta += (b1 == '{') ? 1 : ((b1 == '}') ? -1 : 0);
        if (st2 == 0u) local_delta += (b2 == '{') ? 1 : ((b2 == '}') ? -1 : 0);
        if (st3 == 0u) local_delta += (b3 == '{') ? 1 : ((b3 == '}') ? -1 : 0);
        uint32_t st4 = (uint32_t)st0
            | ((uint32_t)st1 << 8)
            | ((uint32_t)st2 << 16)
            | ((uint32_t)st3 << 24);
        ((uint32_t *)(states + base))[tid] = st4;
    } else {
        if (base + local_off + 0u < n) {
            states[base + local_off + 0u] = st0;
            if (st0 == 0u) local_delta += (b0 == '{') ? 1 : ((b0 == '}') ? -1 : 0);
        }
        if (base + local_off + 1u < n) {
            states[base + local_off + 1u] = st1;
            if (st1 == 0u) local_delta += (b1 == '{') ? 1 : ((b1 == '}') ? -1 : 0);
        }
        if (base + local_off + 2u < n) {
            states[base + local_off + 2u] = st2;
            if (st2 == 0u) local_delta += (b2 == '{') ? 1 : ((b2 == '}') ? -1 : 0);
        }
        if (base + local_off + 3u < n) {
            states[base + local_off + 3u] = st3;
            if (st3 == 0u) local_delta += (b3 == '{') ? 1 : ((b3 == '}') ? -1 : 0);
        }
    }

    // Reuse s_buf[0] (2 KiB) for 256-thread brace-delta reduction
    __syncthreads();
    int32_t *s_delta = (int32_t *)s_buf[0];
    s_delta[tid] = local_delta;
    __syncthreads();

    #pragma unroll
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            s_delta[tid] += s_delta[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        block_deltas[blockIdx.x] = s_delta[0];
    }
}

static __device__ __forceinline__ bool dfa_is_ident_byte(uint8_t b) {
    return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') || b == '_';
}

// Fused Pass 3+4 for corpus_stats_only_gpu: applies DFA prefix and counts
// [total_tokens, fn_count, struct_count, impl_count] directly in LDS with ZERO
// global `states` buffer writes or reads (cuts corpus VRAM footprint in half!).
__global__ void k_dfa_apply_and_token_stats(
    const uint8_t *src,
    const DfaTrans *block_totals,
    uint32_t n,
    uint64_t *stats_out
) {
    __shared__ uint32_t s_src32[256];
    __shared__ DfaTrans s_buf[2][256];

    uint32_t tid = threadIdx.x;
    uint32_t base = blockIdx.x * 1024u;
    uint32_t local_off = tid * 4u;
    bool full = (base + 1024u <= n);

    uint8_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
    if (full) {
        uint32_t w = ((const uint32_t *)(src + base))[tid];
        s_src32[tid] = w;
        b0 = (uint8_t)(w & 0xFFu);
        b1 = (uint8_t)((w >> 8) & 0xFFu);
        b2 = (uint8_t)((w >> 16) & 0xFFu);
        b3 = (uint8_t)((w >> 24) & 0xFFu);
    } else {
        if (base + local_off + 0u < n) b0 = src[base + local_off + 0u];
        if (base + local_off + 1u < n) b1 = src[base + local_off + 1u];
        if (base + local_off + 2u < n) b2 = src[base + local_off + 2u];
        if (base + local_off + 3u < n) b3 = src[base + local_off + 3u];
        s_src32[tid] = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
    }

    DfaTrans t0 = (full || base + local_off + 0u < n) ? dfa_for_byte(b0) : dfa_identity();
    DfaTrans t1 = (full || base + local_off + 1u < n) ? dfa_for_byte(b1) : dfa_identity();
    DfaTrans t2 = (full || base + local_off + 2u < n) ? dfa_for_byte(b2) : dfa_identity();
    DfaTrans t3 = (full || base + local_off + 3u < n) ? dfa_for_byte(b3) : dfa_identity();

    DfaTrans acc = dfa_compose(dfa_compose(t0, t1), dfa_compose(t2, t3));
    block_inclusive_scan_256(acc, s_buf, tid);

    uint8_t init_state = (blockIdx.x == 0u) ? 0u : (uint8_t)(block_totals[blockIdx.x - 1u] & 0xFull);
    uint8_t prev_block_st = (tid == 0u) ? init_state : (uint8_t)((s_buf[0][tid - 1u] >> (init_state * 4u)) & 0xFull);

    uint8_t st0 = (uint8_t)((t0 >> (prev_block_st * 4u)) & 0xFull);
    uint8_t st1 = (uint8_t)((t1 >> (st0 * 4u)) & 0xFull);
    uint8_t st2 = (uint8_t)((t2 >> (st1 * 4u)) & 0xFull);
    uint8_t st3 = (uint8_t)((t3 >> (st2 * 4u)) & 0xFull);

    const uint8_t *s_src = (const uint8_t *)s_src32;
    uint8_t bs[4] = { b0, b1, b2, b3 };
    uint8_t sts[4] = { st0, st1, st2, st3 };
    uint8_t psts[4] = { prev_block_st, st0, st1, st2 };

    uint32_t local_tok = 0u;
    uint32_t local_fn = 0u;
    uint32_t local_struct = 0u;
    uint32_t local_impl = 0u;

    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        uint32_t off = local_off + k;
        uint32_t idx = base + off;
        if (full || idx < n) {
            uint8_t st = sts[k];
            uint8_t prev_st = psts[k];
            uint8_t b = bs[k];

            if (st == 1u) {
                if (prev_st != 1u) {
                    local_tok += 1u;
                    if (b == 'f' && idx + 2u <= n) {
                        uint8_t c1 = (off + 1u < 1024u) ? s_src[off + 1u] : src[idx + 1u];
                        if (c1 == 'n') {
                            bool end_ok = (idx + 2u == n)
                                || !dfa_is_ident_byte((off + 2u < 1024u) ? s_src[off + 2u] : src[idx + 2u]);
                            if (end_ok) local_fn += 1u;
                        }
                    } else if (b == 's' && idx + 6u <= n) {
                        uint8_t c1 = (off + 1u < 1024u) ? s_src[off + 1u] : src[idx + 1u];
                        uint8_t c2 = (off + 2u < 1024u) ? s_src[off + 2u] : src[idx + 2u];
                        uint8_t c3 = (off + 3u < 1024u) ? s_src[off + 3u] : src[idx + 3u];
                        uint8_t c4 = (off + 4u < 1024u) ? s_src[off + 4u] : src[idx + 4u];
                        uint8_t c5 = (off + 5u < 1024u) ? s_src[off + 5u] : src[idx + 5u];
                        if (c1 == 't' && c2 == 'r' && c3 == 'u' && c4 == 'c' && c5 == 't') {
                            bool end_ok = (idx + 6u == n)
                                || !dfa_is_ident_byte((off + 6u < 1024u) ? s_src[off + 6u] : src[idx + 6u]);
                            if (end_ok) local_struct += 1u;
                        }
                    } else if (b == 'i' && idx + 4u <= n) {
                        uint8_t c1 = (off + 1u < 1024u) ? s_src[off + 1u] : src[idx + 1u];
                        uint8_t c2 = (off + 2u < 1024u) ? s_src[off + 2u] : src[idx + 2u];
                        uint8_t c3 = (off + 3u < 1024u) ? s_src[off + 3u] : src[idx + 3u];
                        if (c1 == 'm' && c2 == 'p' && c3 == 'l') {
                            bool end_ok = (idx + 4u == n)
                                || !dfa_is_ident_byte((off + 4u < 1024u) ? s_src[off + 4u] : src[idx + 4u]);
                            if (end_ok) local_impl += 1u;
                        }
                    }
                }
            } else if (st == 2u) {
                if (prev_st != 2u) local_tok += 1u;
            } else if (st == 3u) {
                if (prev_st != 3u && prev_st != 4u) local_tok += 1u;
            } else if (st == 5u) {
                uint8_t c1 = (idx + 1u < n) ? ((off + 1u < 1024u) ? s_src[off + 1u] : src[idx + 1u]) : 0u;
                if (idx + 1u >= n || (c1 != '/' && c1 != '*')) local_tok += 1u;
            } else if (st == 0u) {
                bool is_ws = (b == ' ' || b == '\t' || b == '\n' || b == '\r' || b == 0x0C);
                bool is_str_close = (b == '"' && prev_st == 3u);
                bool is_blk_close = (b == '/' && prev_st == 8u);
                if (!is_ws && !is_str_close && !is_blk_close) local_tok += 1u;
            }
        }
    }

    // Reuse s_buf (4 KiB = 4 x 256 x uint32_t) for block-level stats reduction
    __syncthreads();
    uint32_t *s_red = (uint32_t *)s_buf;
    uint32_t *s_tok    = s_red;
    uint32_t *s_fn     = s_red + 256u;
    uint32_t *s_struct = s_red + 512u;
    uint32_t *s_impl   = s_red + 768u;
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
// Phase 1c / Phase 2: GPU Structural Brace-Depth & Top-Level `fn` Span Finder
// Runs directly on (src, states, n) already in VRAM after k_dfa_apply_prefix.
// Eliminates the 16 MB states D2H copy & single-threaded CPU token scan.
// ============================================================================
static __device__ __forceinline__ int32_t block_inclusive_scan_i32_256(
    int32_t val,
    int32_t s_buf[2][256],
    uint32_t tid
) {
    int cur = 0;
    s_buf[0][tid] = val;
    __syncthreads();
    #pragma unroll
    for (uint32_t offset = 1u; offset < 256u; offset <<= 1) {
        int nxt = cur ^ 1;
        int32_t v = s_buf[cur][tid];
        if (tid >= offset) {
            v += s_buf[cur][tid - offset];
        }
        s_buf[nxt][tid] = v;
        __syncthreads();
        cur = nxt;
    }
    return s_buf[cur][tid];
}

// Pass 1c-1: Each 256-thread block sums net brace delta (+1 '{', -1 '}' when
// states[i] == 0) across 1024 bytes and writes block_deltas[blockIdx.x].
__global__ void k_brace_block_scan(
    const uint8_t *src,
    const uint8_t *states,
    int32_t *block_deltas,
    uint32_t n
) {
    __shared__ int32_t s_delta[256];

    uint32_t tid = threadIdx.x;
    uint32_t base = blockIdx.x * 1024u;
    int32_t local_delta = 0;

    #pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        uint32_t idx = base + tid + k * 256u;
        if (idx < n && states[idx] == 0u) {
            uint8_t b = src[idx];
            if (b == '{') {
                local_delta += 1;
            } else if (b == '}') {
                local_delta -= 1;
            }
        }
    }

    s_delta[tid] = local_delta;
    __syncthreads();

    #pragma unroll
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            s_delta[tid] += s_delta[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        block_deltas[blockIdx.x] = s_delta[0];
    }
}

// Pass 1c-2: Single-block (256 threads) inclusive prefix sum over block_deltas[0..num_blocks].
__global__ void k_brace_scan_blocks(
    int32_t *block_deltas,
    uint32_t num_blocks
) {
    __shared__ int32_t s_buf[2][256];

    uint32_t tid = threadIdx.x;
    uint32_t chunk = (num_blocks + 255u) / 256u;
    uint32_t start = tid * chunk;
    uint32_t end = start + chunk;
    if (end > num_blocks) end = num_blocks;

    int32_t acc = 0;
    for (uint32_t i = start; i < end; ++i) {
        acc += block_deltas[i];
        block_deltas[i] = acc;
    }

    block_inclusive_scan_i32_256(acc, s_buf, tid);

    if (tid > 0u && start < end) {
        int32_t prefix = s_buf[0][tid - 1u];
        for (uint32_t i = start; i < end; ++i) {
            block_deltas[i] += prefix;
        }
    }
}

static __device__ __forceinline__ uint32_t block_inclusive_scan_u32_256(
    uint32_t val,
    uint32_t s_buf[2][256],
    uint32_t tid
) {
    int cur = 0;
    s_buf[0][tid] = val;
    __syncthreads();
    #pragma unroll
    for (uint32_t offset = 1u; offset < 256u; offset <<= 1) {
        int nxt = cur ^ 1;
        uint32_t v = s_buf[cur][tid];
        if (tid >= offset) {
            v += s_buf[cur][tid - offset];
        }
        s_buf[nxt][tid] = v;
        __syncthreads();
        cur = nxt;
    }
    return s_buf[cur][tid];
}

static __device__ __forceinline__ bool is_top_level_fn_start(
    const uint8_t *src,
    const uint8_t *states,
    const uint8_t *s_src,
    const uint8_t *s_st,
    uint32_t off,
    uint32_t idx,
    uint32_t n,
    int32_t d_before,
    uint8_t b,
    uint8_t st
) {
    if (d_before != 0 || st != 1u || b != 'f' || idx + 2u > n) {
        return false;
    }
    uint8_t prev_st = (off > 0u) ? s_st[off - 1u] : ((idx == 0u) ? 0u : states[idx - 1u]);
    if (prev_st == 1u) {
        return false;
    }
    uint8_t b1 = (off + 1u < 1024u) ? s_src[off + 1u] : src[idx + 1u];
    if (b1 != 'n') {
        return false;
    }
    uint8_t st2 = (idx + 2u == n)
        ? 0u
        : ((off + 2u < 1024u) ? s_st[off + 2u] : states[idx + 2u]);
    return st2 != 1u;
}

// Pass 1c-2b: Each 256-thread block resolves per-byte brace depth over 1024 bytes
// and reduces ONLY the block's top-level `fn` start count and depth 1->0 closing `}`
// end count into block_start_counts[b] and block_end_counts[b] (zero atomicAdd).
__global__ void k_fn_span_count_blocks(
    const uint8_t *src,
    const uint8_t *states,
    const int32_t *block_deltas,
    uint32_t n,
    uint32_t *block_start_counts,
    uint32_t *block_end_counts
) {
    __shared__ uint8_t s_src[1024];
    __shared__ uint8_t s_st[1024];
    __shared__ int32_t s_scan[2][256];

    uint32_t tid = threadIdx.x;
    uint32_t base = blockIdx.x * 1024u;

    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        uint32_t off = tid + k * 256u;
        uint32_t idx = base + off;
        if (idx < n) {
            s_src[off] = src[idx];
            s_st[off] = states[idx];
        } else {
            s_src[off] = 0u;
            s_st[off] = 0u;
        }
    }
    __syncthreads();

    uint32_t local_off = tid * 4u;
    int32_t acc = 0;
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        uint32_t off = local_off + k;
        if (base + off < n && s_st[off] == 0u) {
            uint8_t b = s_src[off];
            if (b == '{') acc += 1;
            else if (b == '}') acc -= 1;
        }
    }

    block_inclusive_scan_i32_256(acc, s_scan, tid);

    int32_t block_init = (blockIdx.x == 0u) ? 0 : block_deltas[blockIdx.x - 1u];
    int32_t depth = block_init + ((tid == 0u) ? 0 : s_scan[0][tid - 1u]);

    uint32_t local_starts = 0u;
    uint32_t local_ends = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        uint32_t off = local_off + k;
        uint32_t idx = base + off;
        if (idx >= n) break;

        uint8_t b = s_src[off];
        uint8_t st = s_st[off];
        int32_t d_before = depth;
        int32_t delta = (st == 0u) ? ((b == '{') ? 1 : ((b == '}') ? -1 : 0)) : 0;
        depth = d_before + delta;

        if (is_top_level_fn_start(src, states, s_src, s_st, off, idx, n, d_before, b, st)) {
            local_starts += 1u;
        }
        if (d_before == 1 && depth == 0) {
            local_ends += 1u;
        }
    }

    // Reuse s_scan[0] and s_scan[1] for block-level count reductions
    __syncthreads();
    uint32_t *s_starts = (uint32_t *)s_scan[0];
    uint32_t *s_ends = (uint32_t *)s_scan[1];
    s_starts[tid] = local_starts;
    s_ends[tid] = local_ends;
    __syncthreads();

    #pragma unroll
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            s_starts[tid] += s_starts[tid + stride];
            s_ends[tid] += s_ends[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        block_start_counts[blockIdx.x] = s_starts[0];
        block_end_counts[blockIdx.x] = s_ends[0];
    }
}

// Pass 1c-2c: Single-block (256 threads) inclusive prefix sum over both
// block_start_counts[0..num_blocks] and block_end_counts[0..num_blocks].
// Writes total counts [total_starts, total_ends] into totals_out[0..2].
__global__ void k_u32_scan_blocks(
    uint32_t *block_start_counts,
    uint32_t *block_end_counts,
    uint32_t num_blocks,
    uint32_t *totals_out
) {
    __shared__ uint32_t s_buf[2][256];

    uint32_t tid = threadIdx.x;
    uint32_t chunk = (num_blocks + 255u) / 256u;
    uint32_t start = tid * chunk;
    uint32_t end = start + chunk;
    if (end > num_blocks) end = num_blocks;

    // Scan block_start_counts
    uint32_t acc_s = 0u;
    for (uint32_t i = start; i < end; ++i) {
        acc_s += block_start_counts[i];
        block_start_counts[i] = acc_s;
    }
    block_inclusive_scan_u32_256(acc_s, s_buf, tid);
    if (tid > 0u && start < end) {
        uint32_t prefix_s = s_buf[0][tid - 1u];
        for (uint32_t i = start; i < end; ++i) {
            block_start_counts[i] += prefix_s;
        }
    }
    __syncthreads();

    // Scan block_end_counts
    uint32_t acc_e = 0u;
    for (uint32_t i = start; i < end; ++i) {
        acc_e += block_end_counts[i];
        block_end_counts[i] = acc_e;
    }
    block_inclusive_scan_u32_256(acc_e, s_buf, tid);
    if (tid > 0u && start < end) {
        uint32_t prefix_e = s_buf[0][tid - 1u];
        for (uint32_t i = start; i < end; ++i) {
            block_end_counts[i] += prefix_e;
        }
    }
    __syncthreads();

    if (tid == 0u && totals_out != nullptr) {
        totals_out[0] = (num_blocks > 0u) ? block_start_counts[num_blocks - 1u] : 0u;
        totals_out[1] = (num_blocks > 0u) ? block_end_counts[num_blocks - 1u] : 0u;
    }
}

// Pass 1c-3 (Deterministic Ordered): Emits strictly ascending byte-sorted
// fn_starts and fn_ends directly in VRAM using block + intra-block prefix sums
// (ZERO atomicAdd, ZERO host sort).
__global__ void k_find_fn_spans_ordered(
    const uint8_t *src,
    const uint8_t *states,
    const int32_t *block_deltas,
    const uint32_t *block_start_counts,
    const uint32_t *block_end_counts,
    uint32_t n,
    uint32_t *fn_starts,
    uint32_t *fn_ends,
    uint32_t max_fns
) {
    uint32_t b_start_base = (blockIdx.x == 0u) ? 0u : block_start_counts[blockIdx.x - 1u];
    uint32_t b_start_end  = block_start_counts[blockIdx.x];
    uint32_t b_end_base   = (blockIdx.x == 0u) ? 0u : block_end_counts[blockIdx.x - 1u];
    uint32_t b_end_end    = block_end_counts[blockIdx.x];
    if (b_start_base == b_start_end && b_end_base == b_end_end) {
        return;
    }

    __shared__ uint8_t s_src[1024];
    __shared__ uint8_t s_st[1024];
    __shared__ int32_t s_scan[2][256];

    uint32_t tid = threadIdx.x;
    uint32_t base = blockIdx.x * 1024u;

    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        uint32_t off = tid + k * 256u;
        uint32_t idx = base + off;
        if (idx < n) {
            s_src[off] = src[idx];
            s_st[off] = states[idx];
        } else {
            s_src[off] = 0u;
            s_st[off] = 0u;
        }
    }
    __syncthreads();

    uint32_t local_off = tid * 4u;
    int32_t acc = 0;
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        uint32_t off = local_off + k;
        if (base + off < n && s_st[off] == 0u) {
            uint8_t b = s_src[off];
            if (b == '{') acc += 1;
            else if (b == '}') acc -= 1;
        }
    }

    block_inclusive_scan_i32_256(acc, s_scan, tid);

    int32_t block_init = (blockIdx.x == 0u) ? 0 : block_deltas[blockIdx.x - 1u];
    int32_t depth = block_init + ((tid == 0u) ? 0 : s_scan[0][tid - 1u]);

    uint8_t start_mask = 0u;
    uint8_t end_mask = 0u;
    uint32_t local_starts = 0u;
    uint32_t local_ends = 0u;

    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        uint32_t off = local_off + k;
        uint32_t idx = base + off;
        if (idx >= n) break;

        uint8_t b = s_src[off];
        uint8_t st = s_st[off];
        int32_t d_before = depth;
        int32_t delta = (st == 0u) ? ((b == '{') ? 1 : ((b == '}') ? -1 : 0)) : 0;
        depth = d_before + delta;

        if (is_top_level_fn_start(src, states, s_src, s_st, off, idx, n, d_before, b, st)) {
            start_mask |= (uint8_t)(1u << k);
            local_starts += 1u;
        }
        if (d_before == 1 && depth == 0) {
            end_mask |= (uint8_t)(1u << k);
            local_ends += 1u;
        }
    }

    // Intra-block inclusive prefix scans for start & end ranks (reusing s_scan)
    __syncthreads();
    uint32_t (*s_uscan)[256] = (uint32_t (*)[256])s_scan;

    block_inclusive_scan_u32_256(local_starts, s_uscan, tid);
    uint32_t s_rank = (tid == 0u) ? 0u : s_uscan[0][tid - 1u];
    __syncthreads();

    block_inclusive_scan_u32_256(local_ends, s_uscan, tid);
    uint32_t e_rank = (tid == 0u) ? 0u : s_uscan[0][tid - 1u];

    uint32_t s_pos = b_start_base + s_rank;
    uint32_t e_pos = b_end_base + e_rank;

    #pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        uint32_t idx = base + local_off + k;
        if ((start_mask >> k) & 1u) {
            if (s_pos < max_fns) {
                fn_starts[s_pos] = idx;
            }
            s_pos += 1u;
        }
        if ((end_mask >> k) & 1u) {
            if (e_pos < max_fns) {
                fn_ends[e_pos] = idx;
            }
            e_pos += 1u;
        }
    }
}

// Pass 1c-3 (Legacy atomic): Each 256-thread block resolves exact per-byte brace depth over 1024 bytes,
// records every top-level `fn` keyword byte offset into fn_starts (counts[0])
// and every depth 1->0 closing `}` byte offset into fn_ends (counts[1]).
__global__ void k_find_fn_spans(
    const uint8_t *src,
    const uint8_t *states,
    const int32_t *block_deltas,
    uint32_t n,
    uint32_t *fn_starts,
    uint32_t *fn_ends,
    uint32_t *counts,
    uint32_t max_fns
) {
    __shared__ uint8_t s_src[1024];
    __shared__ uint8_t s_st[1024];
    __shared__ int32_t s_scan[2][256];

    uint32_t tid = threadIdx.x;
    uint32_t base = blockIdx.x * 1024u;

    // Coalesced load of 1024 bytes of src and states
    #pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        uint32_t off = tid + k * 256u;
        uint32_t idx = base + off;
        if (idx < n) {
            s_src[off] = src[idx];
            s_st[off] = states[idx];
        } else {
            s_src[off] = 0u;
            s_st[off] = 0u;
        }
    }
    __syncthreads();

    uint32_t local_off = tid * 4u;
    int32_t acc = 0;
    #pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        uint32_t off = local_off + k;
        if (base + off < n && s_st[off] == 0u) {
            uint8_t b = s_src[off];
            if (b == '{') acc += 1;
            else if (b == '}') acc -= 1;
        }
    }

    block_inclusive_scan_i32_256(acc, s_scan, tid);

    int32_t block_init = (blockIdx.x == 0u) ? 0 : block_deltas[blockIdx.x - 1u];
    int32_t depth = block_init + ((tid == 0u) ? 0 : s_scan[0][tid - 1u]);

    #pragma unroll
    for (uint32_t k = 0; k < 4; ++k) {
        uint32_t off = local_off + k;
        uint32_t idx = base + off;
        if (idx >= n) break;

        uint8_t b = s_src[off];
        uint8_t st = s_st[off];
        int32_t d_before = depth;
        int32_t delta = (st == 0u) ? ((b == '{') ? 1 : ((b == '}') ? -1 : 0)) : 0;
        depth = d_before + delta;

        // Top-level `fn` keyword start at brace depth 0
        if (d_before == 0 && st == 1u && b == 'f' && idx + 2u <= n) {
            uint8_t prev_st = (off > 0u) ? s_st[off - 1u] : ((idx == 0u) ? 0u : states[idx - 1u]);
            if (prev_st != 1u) {
                uint8_t b1 = (off + 1u < 1024u) ? s_src[off + 1u] : src[idx + 1u];
                if (b1 == 'n') {
                    uint8_t st2 = (idx + 2u == n)
                        ? 0u
                        : ((off + 2u < 1024u) ? s_st[off + 2u] : states[idx + 2u]);
                    if (st2 != 1u) {
                        uint32_t slot = atomicAdd(&counts[0], 1u);
                        if (slot < max_fns) {
                            fn_starts[slot] = idx;
                        }
                    }
                }
            }
        }

        // Top-level closing `}` (depth 1 -> 0)
        if (d_before == 1 && depth == 0) {
            uint32_t slot = atomicAdd(&counts[1], 1u);
            if (slot < max_fns) {
                fn_ends[slot] = idx;
            }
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

} // extern "C"

template <bool Small>
struct VregLocType { using type = int16_t; };
template <>
struct VregLocType<true> { using type = uint8_t; };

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

template <int MAX_REGS, uint32_t LOC_STRIDE = 1u>
struct GpuRegAlloc {
    static constexpr bool SMALL_LOC = (MAX_REGS <= 64);
    using LocT = typename VregLocType<SMALL_LOC>::type;

    // 2-bit saturating use counter per vreg (0, 1, 2, 3+): exact for ==0, >0, ==2 checks.
    uint32_t reg_uses_bits[MAX_REGS / 16];
    // Combined phys/spill location (private array when LOC_STRIDE==1, transposed LDS when LOC_STRIDE==64):
    //   SMALL_LOC: 0..15 = phys reg, 16..79 = spill slot (v - 16), 0xFF = unassigned
    //   LARGE_LOC: 0..15 = phys reg, -1 = unassigned, <= -2 = spill slot (-v - 2)
    LocT vreg_loc_storage[LOC_STRIDE == 1u ? MAX_REGS : 1];
    LocT *vreg_loc_ptr;
    uint8_t saved_regs[8];
    uint32_t n_saved;
    int32_t n_spills_tracked;
    int32_t sub_rsp;

    __device__ __forceinline__ void init(LocT *ext_loc = nullptr) {
        vreg_loc_ptr = (LOC_STRIDE == 1u) ? vreg_loc_storage : ext_loc;
        #pragma unroll
        for (int i = 0; i < MAX_REGS / 16; ++i) {
            reg_uses_bits[i] = 0u;
        }
        const LocT none = SMALL_LOC ? (LocT)0xFFu : (LocT)-1;
        for (int r = 0; r < MAX_REGS; ++r) {
            vreg_loc_ptr[(uint32_t)r * LOC_STRIDE] = none;
        }
        n_saved = 0;
        n_spills_tracked = 0;
        sub_rsp = 0;
    }

    __device__ __forceinline__ uint32_t uses(uint16_t r) const {
        return (reg_uses_bits[r >> 4] >> ((r & 15u) * 2u)) & 3u;
    }

    __device__ __forceinline__ void inc_use(uint16_t r) {
        uint32_t word = r >> 4;
        uint32_t shift = (r & 15u) * 2u;
        uint32_t v = (reg_uses_bits[word] >> shift) & 3u;
        if (v < 3u) {
            reg_uses_bits[word] = (reg_uses_bits[word] & ~(3u << shift)) | ((v + 1u) << shift);
        }
    }

    __device__ __forceinline__ bool is_unassigned(int r) const {
        LocT v = vreg_loc_ptr[(uint32_t)r * LOC_STRIDE];
        return SMALL_LOC ? (v == (LocT)0xFFu) : (v == (LocT)-1);
    }

    __device__ __forceinline__ void set_phys(int r, uint8_t p) {
        vreg_loc_ptr[(uint32_t)r * LOC_STRIDE] = (LocT)p;
    }

    __device__ __forceinline__ void set_spill(int r, int32_t slot) {
        vreg_loc_ptr[(uint32_t)r * LOC_STRIDE] = SMALL_LOC ? (LocT)(16 + slot) : (LocT)(-2 - slot);
    }

    __device__ __forceinline__ int8_t phys(uint16_t reg) const {
        if (reg >= MAX_REGS) return (int8_t)-1;
        if (SMALL_LOC) {
            uint8_t v = (uint8_t)vreg_loc_ptr[(uint32_t)reg * LOC_STRIDE];
            return (v < 16u) ? (int8_t)v : (int8_t)-1;
        } else {
            int16_t v = (int16_t)vreg_loc_ptr[(uint32_t)reg * LOC_STRIDE];
            return (v >= 0) ? (int8_t)v : (int8_t)-1;
        }
    }

    __device__ __forceinline__ int32_t spill_disp(uint16_t reg) const {
        int32_t slot;
        if (reg < MAX_REGS) {
            if (SMALL_LOC) {
                uint8_t v = (uint8_t)vreg_loc_ptr[(uint32_t)reg * LOC_STRIDE];
                slot = (v >= 16u && v != 0xFFu) ? ((int32_t)v - 16) : -1;
            } else {
                int16_t v = (int16_t)vreg_loc_ptr[(uint32_t)reg * LOC_STRIDE];
                slot = (v <= -2) ? (-(int32_t)v - 2) : -1;
            }
        } else {
            slot = n_spills_tracked + ((int32_t)reg - MAX_REGS);
        }
        return -(((int32_t)n_saved + slot + 1) * 8);
    }
};

template <int MAX_REGS, uint32_t LOC_STRIDE>
static __device__ __forceinline__ bool is_foldable_const(
    const GpuMirInst *insts,
    uint32_t inst_offset,
    uint32_t inst_count,
    uint32_t k,
    const GpuRegAlloc<MAX_REGS, LOC_STRIDE> &ra
) {
    if (k + 1 >= inst_count) return false;
    GpuMirInst cur = insts[inst_offset + k];
    if (cur.op != 1) return false;
    uint16_t c = cur.dst;
    if (c >= MAX_REGS || ra.uses(c) != 2u) return false;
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

template <int MAX_REGS, uint32_t LOC_STRIDE>
static __device__ __forceinline__ bool can_elide_spill_store(
    const GpuMirInst *insts,
    uint32_t inst_offset,
    uint32_t inst_count,
    uint32_t k,
    uint16_t dst,
    const GpuRegAlloc<MAX_REGS, LOC_STRIDE> &ra
) {
    if (dst >= MAX_REGS || ra.uses(dst) != 2u) return false;
    uint32_t nk = k + 1;
    if (nk < inst_count && is_foldable_const(insts, inst_offset, inst_count, nk, ra)) {
        nk += 1;
    }
    if (nk >= inst_count) return false;
    GpuMirInst nxt = insts[inst_offset + nk];
    if (nxt.lhs == dst) {
        return (nxt.op >= 2 && nxt.op <= 19) || nxt.op == 22 || nxt.op == 23 || (nxt.op >= 27 && nxt.op <= 39);
    } else if (nxt.rhs == dst && nk == k + 1) {
        return nxt.op == 3 || nxt.op == 5 || nxt.op == 8 || nxt.op == 9 || nxt.op == 10;
    }
    return false;
}

template <int MAX_REGS, uint32_t LOC_STRIDE>
static __device__ __forceinline__ void ra_emit_load(const GpuRegAlloc<MAX_REGS, LOC_STRIDE> &ra, uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t dst_phys, uint16_t vreg, int32_t &rax_vreg, uint32_t &err) {
    if (dst_phys == 0 && rax_vreg == (int32_t)vreg) {
        return;
    }
    int8_t p = ra.phys(vreg);
    if (p >= 0) {
        if ((uint8_t)p != dst_phys) {
            emit_mov_rr(buf, pos, cap, dst_phys, (uint8_t)p, err);
        }
    } else {
        emit_rbp_mem(buf, pos, cap, 0x8B, dst_phys, ra.spill_disp(vreg), err);
    }
    if (dst_phys == 0) {
        rax_vreg = (int32_t)vreg;
    }
}

template <int MAX_REGS, uint32_t LOC_STRIDE>
static __device__ __forceinline__ void ra_emit_store(const GpuRegAlloc<MAX_REGS, LOC_STRIDE> &ra, uint8_t *buf, uint32_t &pos, uint32_t cap, uint16_t vreg, uint8_t src_phys, uint32_t &err) {
    int8_t p = ra.phys(vreg);
    if (p >= 0) {
        if ((uint8_t)p != src_phys) {
            emit_mov_rr(buf, pos, cap, (uint8_t)p, src_phys, err);
        }
    } else {
        emit_rbp_mem(buf, pos, cap, 0x89, src_phys, ra.spill_disp(vreg), err);
    }
}

template <int MAX_REGS, uint32_t LOC_STRIDE>
static __device__ __forceinline__ void ra_emit_store_rax_or_elide(
    const GpuRegAlloc<MAX_REGS, LOC_STRIDE> &ra,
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
    int8_t pd = ra.phys(dst);
    if (pd >= 0) {
        emit_mov_rr(buf, pos, cap, (uint8_t)pd, 0, err);
    } else if (!can_elide_spill_store(insts, inst_offset, inst_count, k, dst, ra)) {
        emit_rbp_mem(buf, pos, cap, 0x89, 0, ra.spill_disp(dst), err);
    }
    rax_vreg = (int32_t)dst;
}

template <int MAX_REGS, uint32_t LOC_STRIDE>
static __device__ __forceinline__ void bump_use(GpuRegAlloc<MAX_REGS, LOC_STRIDE> &ra, uint32_t *scores, uint16_t r, uint32_t w) {
    if (r < MAX_REGS) {
        ra.inc_use(r);
        uint32_t &slot = scores[(uint32_t)r * LOC_STRIDE];
        uint32_t ns = slot + w;
        slot = (ns < slot) ? 0xFFFFFFFFu : ns;
    }
}

template <int MAX_REGS, typename OffsetT, uint32_t LOC_STRIDE = 1u>
static __device__ __forceinline__ void mir_to_x86_64_impl(
    const GpuMirFunc *funcs,
    const GpuMirInst *insts,
    uint32_t num_funcs,
    uint32_t abi,
    uint32_t stride_bytes,
    uint8_t *code_out,
    GpuCodegenMeta *meta_out,
    typename VregLocType<(MAX_REGS <= 64)>::type *lds_loc = nullptr,
    uint32_t *lds_tbl = nullptr
) {
    uint32_t fid = blockIdx.x * blockDim.x + threadIdx.x;
    if (fid >= num_funcs) return;

    GpuMirFunc fn = funcs[fid];
    uint32_t base_off = fid * stride_bytes;
    uint8_t *buf = code_out + base_off;
    uint32_t pos = 0;
    uint32_t err = 0;

    // 1-pass loop-weighted frequency physical register allocation (matches CPU oracle byte-for-byte).
    // On AMDGPU small kernel (LOC_STRIDE==64), vreg_loc & label/score tables live in bank-conflict-free
    // transposed LDS (20 KiB/WG, 3 WG/CU) to slash private scratch pressure.
    GpuRegAlloc<MAX_REGS, LOC_STRIDE> ra;
    ra.init(lds_loc);

    union Scratch {
        struct {
            uint32_t reg_score[LOC_STRIDE == 1u ? MAX_REGS : 1];
            OffsetT loop_start[16];
            OffsetT loop_end[16];
        } ra;
        struct {
            OffsetT label_pos[LOC_STRIDE == 1u ? 64 : 1];
            OffsetT fix_patch[128];
            uint8_t fix_lbl[128];
        } cg;
    } sc;

    uint32_t *tbl_ptr = (LOC_STRIDE == 1u) ? sc.ra.reg_score : lds_tbl;

    const uint32_t NO_LBL32 = 0xFFFFFFFFu;
    for (int l = 0; l < 64; ++l) tbl_ptr[(uint32_t)l * LOC_STRIDE] = NO_LBL32;
    uint32_t n_loops = 0;
    for (uint32_t k = 0; k < fn.inst_count; ++k) {
        GpuMirInst in = insts[fn.inst_offset + k];
        if (in.op == 20) {
            if (in.imm >= 0 && in.imm < 64) tbl_ptr[(uint32_t)in.imm * LOC_STRIDE] = k;
        } else if (in.op == 21) {
            if (in.imm >= 0 && in.imm < 64) {
                uint32_t lidx = tbl_ptr[(uint32_t)in.imm * LOC_STRIDE];
                if (lidx != NO_LBL32 && lidx < k && n_loops < 16) {
                    sc.ra.loop_start[n_loops] = (OffsetT)lidx;
                    sc.ra.loop_end[n_loops] = (OffsetT)k;
                    n_loops++;
                }
            }
        }
    }

    for (int r = 0; r < MAX_REGS; ++r) tbl_ptr[(uint32_t)r * LOC_STRIDE] = 0u;

    bool has_call = false;
    int64_t max_param = -1;
    for (uint32_t k = 0; k < fn.inst_count; ++k) {
        uint32_t w = 1;
        for (uint32_t l = 0; l < n_loops; ++l) {
            if (k >= (uint32_t)sc.ra.loop_start[l] && k <= (uint32_t)sc.ra.loop_end[l] && w < 64) {
                w *= 8;
            }
        }
        GpuMirInst in = insts[fn.inst_offset + k];
        switch (in.op) {
        case 0: case 20: case 21: break;
        case 1: bump_use(ra, tbl_ptr, in.dst, w); break;
        case 2: case 13: case 29: case 31: case 37: case 38:
            bump_use(ra, tbl_ptr, in.dst, w);
            bump_use(ra, tbl_ptr, in.lhs, w);
            break;
        case 30: case 32:
            bump_use(ra, tbl_ptr, in.lhs, w);
            bump_use(ra, tbl_ptr, in.rhs, w);
            break;
        case 3: case 4: case 5: case 6: case 7: case 8: case 9: case 10: case 11: case 12:
        case 14: case 15: case 16: case 17: case 18: case 19:
        case 27: case 28: case 33: case 34: case 35: case 36: case 39:
            bump_use(ra, tbl_ptr, in.dst, w);
            bump_use(ra, tbl_ptr, in.lhs, w);
            bump_use(ra, tbl_ptr, in.rhs, w);
            break;
        case 22: case 23:
            bump_use(ra, tbl_ptr, in.lhs, w);
            break;
        case 24:
            if (in.imm > max_param) max_param = in.imm;
            bump_use(ra, tbl_ptr, in.dst, w);
            break;
        case 25:
            has_call = true;
            bump_use(ra, tbl_ptr, in.lhs, w);
            break;
        case 26:
            has_call = true;
            bump_use(ra, tbl_ptr, in.dst, w);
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
        int best_r = MAX_REGS;
        uint32_t best_s = 0;
        for (int r = 0; r < MAX_REGS; ++r) {
            uint32_t rs = tbl_ptr[(uint32_t)r * LOC_STRIDE];
            if (ra.is_unassigned(r) && rs > best_s) {
                best_s = rs;
                best_r = r;
            }
        }
        if (best_r == MAX_REGS) break;
        ra.set_phys(best_r, phys);
        if (phys == 3 || phys == 6 || phys == 7 || phys >= 12) {
            ra.saved_regs[ra.n_saved++] = phys;
        }
    }

    int32_t n_spills_tracked = 0;
    for (int r = 0; r < MAX_REGS; ++r) {
        if (ra.is_unassigned(r) && ra.uses((uint16_t)r) > 0u) {
            ra.set_spill(r, n_spills_tracked);
            n_spills_tracked++;
        }
    }
    ra.n_spills_tracked = n_spills_tracked;

    int32_t extra_spills = (fn.reg_count > MAX_REGS) ? ((int32_t)fn.reg_count - MAX_REGS) : 0;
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

    uint32_t n_fix = 0;
    int32_t rax_vreg = -1;
    bool has_folded_imm = false;
    int64_t folded_imm = 0;

    uint32_t k = 0;
    while (k < fn.inst_count && !err) {
        GpuMirInst in = insts[fn.inst_offset + k];
        if (!has_folded_imm && is_foldable_const(insts, fn.inst_offset, fn.inst_count, k, ra)) {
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
            int8_t pd = ra.phys(in.dst);
            if (pd >= 0) {
                emit_mov_imm64_reg(buf, pos, stride_bytes, (uint8_t)pd, in.imm, err);
                if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
            } else if (in.imm >= -2147483648LL && in.imm <= 2147483647LL) {
                emit_rbp_mem(buf, pos, stride_bytes, 0xC7, 0, ra.spill_disp(in.dst), err);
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
                int8_t pd = ra.phys(in.dst);
                int8_t pl = ra.phys(in.lhs);
                if (rax_vreg == (int32_t)in.lhs) {
                    ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
                } else if (pd >= 0 && pl >= 0) {
                    emit_mov_rr(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pl, err);
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else if (pd >= 0) {
                    emit_rbp_mem(buf, pos, stride_bytes, 0x8B, (uint8_t)pd, ra.spill_disp(in.lhs), err);
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else if (pl >= 0) {
                    emit_rbp_mem(buf, pos, stride_bytes, 0x89, (uint8_t)pl, ra.spill_disp(in.dst), err);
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
            int8_t pd = ra.phys(in.dst);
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
                    int8_t pr = ra.phys(rhs);
                    if (pr >= 0) {
                        emit_alu_rr(buf, pos, stride_bytes, op_mr, (uint8_t)pd, (uint8_t)pr, err);
                    } else if (rax_vreg == (int32_t)rhs) {
                        emit_alu_rr(buf, pos, stride_bytes, op_mr, (uint8_t)pd, 0, err);
                    } else {
                        emit_rbp_mem(buf, pos, stride_bytes, op_rm, (uint8_t)pd, ra.spill_disp(rhs), err);
                    }
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else {
                    if (is_comm && rax_vreg == (int32_t)rhs && rax_vreg != (int32_t)lhs) {
                        uint16_t tmp = lhs; lhs = rhs; rhs = tmp;
                    }
                    ra_emit_load(ra, buf, pos, stride_bytes, 0, lhs, rax_vreg, err);
                    int8_t pr = ra.phys(rhs);
                    if (pr >= 0) {
                        emit_alu_rr(buf, pos, stride_bytes, op_mr, 0, (uint8_t)pr, err);
                    } else {
                        emit_rbp_mem(buf, pos, stride_bytes, op_rm, 0, ra.spill_disp(rhs), err);
                    }
                    ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
                }
            }
            break;
        }
        case 5: { // Mul
            int8_t pd = ra.phys(in.dst);
            if (use_imm) {
                if (in.dst == in.lhs && pd >= 0) {
                    emit_imul_imm(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pd, (int32_t)imm_val, err);
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else {
                    int8_t pl = ra.phys(in.lhs);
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
                    int8_t pr = ra.phys(rhs);
                    if (pr >= 0) {
                        emit_imul_rr(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pr, err);
                    } else if (rax_vreg == (int32_t)rhs) {
                        emit_imul_rr(buf, pos, stride_bytes, (uint8_t)pd, 0, err);
                    } else {
                        emit_imul_rm_rbp(buf, pos, stride_bytes, (uint8_t)pd, ra.spill_disp(rhs), err);
                    }
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else {
                    if (rax_vreg == (int32_t)rhs && rax_vreg != (int32_t)lhs) {
                        uint16_t tmp = lhs; lhs = rhs; rhs = tmp;
                    }
                    ra_emit_load(ra, buf, pos, stride_bytes, 0, lhs, rax_vreg, err);
                    int8_t pr = ra.phys(rhs);
                    if (pr >= 0) {
                        emit_imul_rr(buf, pos, stride_bytes, 0, (uint8_t)pr, err);
                    } else {
                        emit_imul_rm_rbp(buf, pos, stride_bytes, 0, ra.spill_disp(rhs), err);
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
            int8_t pd = ra.phys(in.dst);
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
            int8_t pd = ra.phys(in.dst);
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
            int8_t pl = ra.phys(in.lhs);
            if (use_imm) {
                if (pl >= 0) {
                    emit_alu_imm(buf, pos, stride_bytes, (uint8_t)pl, 7, (int32_t)imm_val, err);
                } else {
                    ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                    emit_alu_imm(buf, pos, stride_bytes, 0, 7, (int32_t)imm_val, err);
                }
            } else {
                int8_t pr = ra.phys(in.rhs);
                if (pl >= 0) {
                    if (pr >= 0) {
                        emit_alu_rr(buf, pos, stride_bytes, 0x39, (uint8_t)pl, (uint8_t)pr, err);
                    } else if (rax_vreg == (int32_t)in.rhs) {
                        emit_alu_rr(buf, pos, stride_bytes, 0x39, (uint8_t)pl, 0, err);
                    } else {
                        emit_rbp_mem(buf, pos, stride_bytes, 0x3B, (uint8_t)pl, ra.spill_disp(in.rhs), err);
                    }
                } else {
                    ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                    if (pr >= 0) {
                        emit_alu_rr(buf, pos, stride_bytes, 0x39, 0, (uint8_t)pr, err);
                    } else {
                        emit_rbp_mem(buf, pos, stride_bytes, 0x3B, 0, ra.spill_disp(in.rhs), err);
                    }
                }
            }
            if (k + 1 < fn.inst_count) {
                GpuMirInst nxt = insts[fn.inst_offset + k + 1];
                if (nxt.op == 22 && nxt.lhs == in.dst && in.dst < MAX_REGS && ra.uses(in.dst) == 2u) {
                    uint8_t inv_jcc = (uint8_t)((setcc - 0x10) ^ 1);
                    emit_u8(buf, pos, stride_bytes, 0x0F, err);
                    emit_u8(buf, pos, stride_bytes, inv_jcc, err);
                    if (n_fix < 128) { sc.cg.fix_patch[n_fix] = (OffsetT)pos; sc.cg.fix_lbl[n_fix] = (uint8_t)nxt.imm; n_fix++; } else err = 5;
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
            if (in.imm >= 0 && in.imm < 64) {
                if (LOC_STRIDE == 1u) sc.cg.label_pos[in.imm] = (OffsetT)pos;
                else tbl_ptr[(uint32_t)in.imm * LOC_STRIDE] = pos;
            } else err = 4;
            rax_vreg = -1;
            break;
        case 21: // Jmp
            emit_u8(buf, pos, stride_bytes, 0xE9, err);
            if (n_fix < 128) { sc.cg.fix_patch[n_fix] = (OffsetT)pos; sc.cg.fix_lbl[n_fix] = (uint8_t)in.imm; n_fix++; } else err = 5;
            emit_i32(buf, pos, stride_bytes, 0, err);
            rax_vreg = -1;
            break;
        case 22: { // BrIfZero
            int8_t pl = ra.phys(in.lhs);
            if (pl >= 0) {
                emit_alu_rr(buf, pos, stride_bytes, 0x85, (uint8_t)pl, (uint8_t)pl, err);
            } else {
                ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x85, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            }
            emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x84, err);
            if (n_fix < 128) { sc.cg.fix_patch[n_fix] = (OffsetT)pos; sc.cg.fix_lbl[n_fix] = (uint8_t)in.imm; n_fix++; } else err = 5;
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
        case 29: // Load8 (dst, lhs=ptr)
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0xB6, err); emit_u8(buf, pos, stride_bytes, 0x00, err);
            ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
            break;
        case 30: // Store8 (lhs=ptr, rhs=val)
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            ra_emit_load(ra, buf, pos, stride_bytes, 1, in.rhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x88, err); emit_u8(buf, pos, stride_bytes, 0x08, err);
            break;
        case 31: // Load32 (dst, lhs=ptr)
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x8B, err); emit_u8(buf, pos, stride_bytes, 0x00, err);
            ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
            break;
        case 32: // Store32 (lhs=ptr, rhs=val)
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            ra_emit_load(ra, buf, pos, stride_bytes, 1, in.rhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x89, err); emit_u8(buf, pos, stride_bytes, 0x08, err);
            break;
        case 33: case 34: case 35: case 36: { // FAdd64, FSub64, FMul64, FDiv64
            uint8_t sse_op = (in.op == 33) ? 0x58 : (in.op == 34) ? 0x5C : (in.op == 35) ? 0x59 : 0x5E;
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            ra_emit_load(ra, buf, pos, stride_bytes, 1, in.rhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x66, err); emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x6E, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            emit_u8(buf, pos, stride_bytes, 0x66, err); emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x6E, err); emit_u8(buf, pos, stride_bytes, 0xC9, err);
            emit_u8(buf, pos, stride_bytes, 0xF2, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, sse_op, err); emit_u8(buf, pos, stride_bytes, 0xC1, err);
            emit_u8(buf, pos, stride_bytes, 0x66, err); emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x7E, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
            break;
        }
        case 37: // I64ToF64
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0xF2, err); emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x2A, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            emit_u8(buf, pos, stride_bytes, 0x66, err); emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x7E, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
            break;
        case 38: // F64ToI64
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x66, err); emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x6E, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            emit_u8(buf, pos, stride_bytes, 0xF2, err); emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x2C, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
            break;
        case 39: // FCmpLt64
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            ra_emit_load(ra, buf, pos, stride_bytes, 1, in.rhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x66, err); emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x6E, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            emit_u8(buf, pos, stride_bytes, 0x66, err); emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x6E, err); emit_u8(buf, pos, stride_bytes, 0xC9, err);
            emit_u8(buf, pos, stride_bytes, 0x31, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            emit_u8(buf, pos, stride_bytes, 0x66, err); emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x2E, err); emit_u8(buf, pos, stride_bytes, 0xC8, err);
            emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0x97, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
            break;
        default:
            err = 6;
            break;
        }
        k += 1;
    }

    if (!err) {
        for (uint32_t f = 0; f < n_fix; ++f) {
            uint32_t p = (uint32_t)sc.cg.fix_patch[f];
            uint32_t lpos = (LOC_STRIDE == 1u)
                ? (uint32_t)sc.cg.label_pos[sc.cg.fix_lbl[f]]
                : tbl_ptr[(uint32_t)sc.cg.fix_lbl[f] * LOC_STRIDE];
            int32_t rel = (int32_t)lpos - (int32_t)(p + 4);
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

extern "C" {

// Fast-path specialized kernel for functions with <= 64 vregs and stride <= 65535 bytes
// (~6x smaller per-thread local memory stack frame).
__global__ GPURUSTC_LAUNCH_BOUNDS_64 void k_mir_to_x86_64_small(
    const GpuMirFunc *funcs,
    const GpuMirInst *insts,
    uint32_t num_funcs,
    uint32_t abi,
    uint32_t stride_bytes,
    uint8_t *code_out,
    GpuCodegenMeta *meta_out
) {
#if defined(__HIP__) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    __shared__ uint8_t s_vreg_loc[64][64];
    __shared__ uint32_t s_tbl[64][64];
    uint32_t tid = threadIdx.x;
    mir_to_x86_64_impl<64, uint16_t, 64u>(
        funcs, insts, num_funcs, abi, stride_bytes, code_out, meta_out,
        &s_vreg_loc[0][tid], &s_tbl[0][tid]
    );
#else
    mir_to_x86_64_impl<64, uint16_t, 1u>(funcs, insts, num_funcs, abi, stride_bytes, code_out, meta_out);
#endif
}

// Full-range kernel supporting up to 256 tracked vregs and >64 KiB per-function stride.
__global__ GPURUSTC_LAUNCH_BOUNDS_64 void k_mir_to_x86_64(
    const GpuMirFunc *funcs,
    const GpuMirInst *insts,
    uint32_t num_funcs,
    uint32_t abi,
    uint32_t stride_bytes,
    uint8_t *code_out,
    GpuCodegenMeta *meta_out
) {
    mir_to_x86_64_impl<256, uint32_t>(funcs, insts, num_funcs, abi, stride_bytes, code_out, meta_out);
}

} // extern "C"

// ============================================================================
// Phase 2b: 100% VRAM-Resident Per-Function Rust-to-MIR Parser (1 thread / fn)
// Parses &src[fn_starts[fid] ..= fn_ends[fid]] directly into GpuMirFunc +
// GpuMirInst[] with zero recursion and <= 128 B local state, feeding
// k_mir_to_x86_64_small back-to-back in VRAM with zero MIR host roundtrip.
// On any unsupported construct or syntax error, sets atomicOr(fail_flag, 1u)
// so the host falls back seamlessly to the full CPU parallel parser.
// ============================================================================

enum GpuTokKind : uint8_t {
    GT_EOF = 0,
    GT_IDENT,
    GT_INT,
    GT_KW_FN,
    GT_KW_PUB,
    GT_KW_LET,
    GT_KW_MUT,
    GT_KW_IF,
    GT_KW_ELSE,
    GT_KW_WHILE,
    GT_KW_RETURN,
    GT_KW_TRUE,
    GT_KW_FALSE,
    GT_LPAREN,
    GT_RPAREN,
    GT_LBRACE,
    GT_RBRACE,
    GT_COMMA,
    GT_COLON,
    GT_SEMI,
    GT_ARROW,
    GT_PLUS,
    GT_MINUS,
    GT_STAR,
    GT_SLASH,
    GT_PERCENT,
    GT_AMP,
    GT_PIPE,
    GT_CARET,
    GT_SHL,
    GT_SHR,
    GT_EQ,
    GT_EQEQ,
    GT_NE,
    GT_LT,
    GT_LE,
    GT_GT,
    GT_GE,
    GT_PLUSEQ,
    GT_MINUSEQ,
    GT_UNKNOWN
};

struct GpuTok {
    uint32_t start;
    uint16_t len;
    uint8_t  kind;
};

static __device__ __forceinline__ bool gp_is_alpha(uint8_t b) {
    return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || b == '_';
}

static __device__ __forceinline__ bool gp_is_digit(uint8_t b) {
    return b >= '0' && b <= '9';
}

static __device__ __forceinline__ void gp_skip_ws(const uint8_t *src, uint32_t &pos, uint32_t end) {
    while (pos < end) {
        uint8_t b = src[pos];
        if (b == ' ' || b == '\t' || b == '\n' || b == '\r' || b == 0x0C) {
            pos++;
        } else if (b == '/' && pos + 1u < end && src[pos + 1u] == '/') {
            pos += 2u;
            while (pos < end && src[pos] != '\n') pos++;
        } else if (b == '/' && pos + 1u < end && src[pos + 1u] == '*') {
            pos += 2u;
            while (pos + 1u < end && !(src[pos] == '*' && src[pos + 1u] == '/')) pos++;
            pos = (pos + 2u <= end) ? (pos + 2u) : end;
        } else {
            break;
        }
    }
}

static __device__ __forceinline__ GpuTok gp_next_tok(const uint8_t *src, uint32_t &pos, uint32_t end) {
    gp_skip_ws(src, pos, end);
    GpuTok t;
    t.start = pos;
    t.len = 0;
    t.kind = GT_EOF;
    if (pos >= end) return t;

    uint8_t b = src[pos];
    if (gp_is_alpha(b)) {
        uint32_t s = pos;
        pos++;
        while (pos < end && (gp_is_alpha(src[pos]) || gp_is_digit(src[pos]))) pos++;
        uint32_t len = pos - s;
        if (len > 255u) {
            t.kind = GT_UNKNOWN;
            return t;
        }
        t.len = (uint16_t)len;
        uint8_t kind = GT_IDENT;
        if (len == 2u) {
            if (b == 'f' && src[s + 1u] == 'n') kind = GT_KW_FN;
            else if (b == 'i' && src[s + 1u] == 'f') kind = GT_KW_IF;
        } else if (len == 3u) {
            if (b == 'l' && src[s + 1u] == 'e' && src[s + 2u] == 't') kind = GT_KW_LET;
            else if (b == 'm' && src[s + 1u] == 'u' && src[s + 2u] == 't') kind = GT_KW_MUT;
            else if (b == 'p' && src[s + 1u] == 'u' && src[s + 2u] == 'b') kind = GT_KW_PUB;
            else if (b == 'f' && src[s + 1u] == 'o' && src[s + 2u] == 'r') kind = GT_UNKNOWN;
        } else if (len == 4u) {
            if (b == 'e' && src[s + 1u] == 'l' && src[s + 2u] == 's' && src[s + 3u] == 'e') kind = GT_KW_ELSE;
            else if (b == 't' && src[s + 1u] == 'r' && src[s + 2u] == 'u' && src[s + 3u] == 'e') kind = GT_KW_TRUE;
            else if (b == 'l' && src[s + 1u] == 'o' && src[s + 2u] == 'o' && src[s + 3u] == 'p') kind = GT_UNKNOWN;
        } else if (len == 5u) {
            if (b == 'w' && src[s + 1u] == 'h' && src[s + 2u] == 'i' && src[s + 3u] == 'l' && src[s + 4u] == 'e') kind = GT_KW_WHILE;
            else if (b == 'f' && src[s + 1u] == 'a' && src[s + 2u] == 'l' && src[s + 3u] == 's' && src[s + 4u] == 'e') kind = GT_KW_FALSE;
            else if (b == 'b' && src[s + 1u] == 'r' && src[s + 2u] == 'e' && src[s + 3u] == 'a' && src[s + 4u] == 'k') kind = GT_UNKNOWN;
        } else if (len == 6u) {
            if (b == 'r' && src[s + 1u] == 'e' && src[s + 2u] == 't' && src[s + 3u] == 'u' && src[s + 4u] == 'r' && src[s + 5u] == 'n') kind = GT_KW_RETURN;
        } else if (len == 8u) {
            if (b == 'c' && src[s + 1u] == 'o' && src[s + 2u] == 'n' && src[s + 3u] == 't' && src[s + 4u] == 'i' && src[s + 5u] == 'n' && src[s + 6u] == 'u' && src[s + 7u] == 'e') kind = GT_UNKNOWN;
        }
        t.kind = kind;
        return t;
    }

    if (gp_is_digit(b)) {
        uint32_t s = pos;
        pos++;
        while (pos < end && (gp_is_digit(src[pos]) || gp_is_alpha(src[pos]))) pos++;
        uint32_t len = pos - s;
        if (len > 255u) {
            t.kind = GT_UNKNOWN;
            return t;
        }
        t.len = (uint16_t)len;
        t.kind = GT_INT;
        return t;
    }

    uint8_t b1 = (pos + 1u < end) ? src[pos + 1u] : 0u;
    pos++;
    t.len = 1;
    switch (b) {
    case '(': t.kind = GT_LPAREN; break;
    case ')': t.kind = GT_RPAREN; break;
    case '{': t.kind = GT_LBRACE; break;
    case '}': t.kind = GT_RBRACE; break;
    case ',': t.kind = GT_COMMA; break;
    case ':': t.kind = GT_COLON; break;
    case ';': t.kind = GT_SEMI; break;
    case '*': t.kind = GT_STAR; break;
    case '/': t.kind = GT_SLASH; break;
    case '%': t.kind = GT_PERCENT; break;
    case '^': t.kind = GT_CARET; break;
    case '&':
        if (b1 == '&') { pos++; t.len = 2; t.kind = GT_UNKNOWN; }
        else t.kind = GT_AMP;
        break;
    case '|':
        if (b1 == '|') { pos++; t.len = 2; t.kind = GT_UNKNOWN; }
        else t.kind = GT_PIPE;
        break;
    case '+':
        if (b1 == '=') { pos++; t.len = 2; t.kind = GT_PLUSEQ; }
        else t.kind = GT_PLUS;
        break;
    case '-':
        if (b1 == '>') { pos++; t.len = 2; t.kind = GT_ARROW; }
        else if (b1 == '=') { pos++; t.len = 2; t.kind = GT_MINUSEQ; }
        else t.kind = GT_MINUS;
        break;
    case '=':
        if (b1 == '=') { pos++; t.len = 2; t.kind = GT_EQEQ; }
        else t.kind = GT_EQ;
        break;
    case '!':
        if (b1 == '=') { pos++; t.len = 2; t.kind = GT_NE; }
        else t.kind = GT_UNKNOWN;
        break;
    case '<':
        if (b1 == '=') { pos++; t.len = 2; t.kind = GT_LE; }
        else if (b1 == '<') { pos++; t.len = 2; t.kind = GT_SHL; }
        else t.kind = GT_LT;
        break;
    case '>':
        if (b1 == '=') { pos++; t.len = 2; t.kind = GT_GE; }
        else if (b1 == '>') { pos++; t.len = 2; t.kind = GT_SHR; }
        else t.kind = GT_GT;
        break;
    default:
        t.kind = GT_UNKNOWN;
        break;
    }
    return t;
}

static __device__ __forceinline__ bool gp_parse_int(const uint8_t *src, uint32_t start, uint16_t len, int64_t &out) {
    uint32_t end = start + (uint32_t)len;
    // Strip optional integer type suffixes (i64, u64, i32, u32, usize, isize)
    if (len >= 5u && src[end - 4u] == 's' && src[end - 3u] == 'i' && src[end - 2u] == 'z' && src[end - 1u] == 'e'
        && (src[end - 5u] == 'u' || src[end - 5u] == 'i')) {
        end -= 5u;
    } else if (len >= 3u && (src[end - 3u] == 'i' || src[end - 3u] == 'u')
        && ((src[end - 2u] == '6' && src[end - 1u] == '4') || (src[end - 2u] == '3' && src[end - 1u] == '2'))) {
        end -= 3u;
    }
    uint32_t p = start;
    if (p >= end) return false;

    uint64_t acc = 0;
    bool any_digit = false;
    if (p + 2u <= end && src[p] == '0' && (src[p + 1u] == 'x' || src[p + 1u] == 'X')) {
        p += 2u;
        while (p < end) {
            uint8_t c = src[p++];
            if (c == '_') continue;
            uint64_t d;
            if (c >= '0' && c <= '9') d = (uint64_t)(c - '0');
            else if (c >= 'a' && c <= 'f') d = (uint64_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = (uint64_t)(c - 'A' + 10);
            else return false;
            acc = (acc << 4) | d;
            any_digit = true;
        }
    } else {
        while (p < end) {
            uint8_t c = src[p++];
            if (c == '_') continue;
            if (c < '0' || c > '9') return false;
            acc = acc * 10ull + (uint64_t)(c - '0');
            any_digit = true;
        }
    }
    if (!any_digit) return false;
    out = (int64_t)acc;
    return true;
}

struct GpuParseState {
    const uint8_t *src;
    uint32_t fn_start;
    uint32_t pos;
    uint32_t end;
    GpuTok cur;
    GpuMirInst *insts;
    uint32_t inst_stride;
    uint32_t n_insts;
    uint16_t next_reg;
    uint8_t  next_label;
    uint8_t  n_vars;
    uint16_t var_off[16];
    uint8_t  var_len[16];
    uint8_t  var_reg[16];

    __device__ __forceinline__ void advance() {
        cur = gp_next_tok(src, pos, end);
    }

    __device__ __forceinline__ int alloc_reg() {
        if (next_reg >= 64u) return -1;
        return (int)(next_reg++);
    }

    __device__ __forceinline__ int alloc_label() {
        if (next_label >= 64u) return -1;
        return (int)(next_label++);
    }

    __device__ __forceinline__ bool emit(uint16_t op, uint16_t dst, uint16_t lhs, uint16_t rhs, int64_t imm) {
        if (n_insts >= inst_stride) return false;
        GpuMirInst in;
        in.op = op;
        in.dst = dst;
        in.lhs = lhs;
        in.rhs = rhs;
        in.imm = imm;
        insts[n_insts++] = in;
        return true;
    }

    __device__ __forceinline__ int get_var(uint32_t start, uint16_t len) const {
        for (int i = (int)n_vars - 1; i >= 0; --i) {
            if ((uint16_t)var_len[i] == len) {
                uint32_t vstart = fn_start + (uint32_t)var_off[i];
                bool eq = true;
                for (uint16_t j = 0; j < len; ++j) {
                    if (src[vstart + j] != src[start + j]) { eq = false; break; }
                }
                if (eq) return (int)var_reg[i];
            }
        }
        return -1;
    }

    __device__ __forceinline__ bool set_var(uint32_t start, uint16_t len, uint8_t reg) {
        if (len > 255u) return false;
        uint32_t rel = start - fn_start;
        if (rel > 65535u) return false;
        for (int i = (int)n_vars - 1; i >= 0; --i) {
            if ((uint16_t)var_len[i] == len) {
                uint32_t vstart = fn_start + (uint32_t)var_off[i];
                bool eq = true;
                for (uint16_t j = 0; j < len; ++j) {
                    if (src[vstart + j] != src[start + j]) { eq = false; break; }
                }
                if (eq) {
                    var_reg[i] = reg;
                    return true;
                }
            }
        }
        if (n_vars >= 16u) return false;
        var_off[n_vars] = (uint16_t)rel;
        var_len[n_vars] = (uint8_t)len;
        var_reg[n_vars] = reg;
        n_vars++;
        return true;
    }
};

static __device__ __forceinline__ uint8_t gp_tok_to_binop(uint8_t k) {
    switch (k) {
    case GT_PIPE:    return 9;  // BitOr
    case GT_CARET:   return 10; // BitXor
    case GT_AMP:     return 8;  // BitAnd
    case GT_EQEQ:    return 14; // CmpEq
    case GT_NE:      return 15; // CmpNe
    case GT_LT:      return 16; // CmpLt
    case GT_LE:      return 17; // CmpLe
    case GT_GT:      return 18; // CmpGt
    case GT_GE:      return 19; // CmpGe
    case GT_SHL:     return 11; // Shl
    case GT_SHR:     return 12; // Shr
    case GT_PLUS:    return 3;  // Add
    case GT_MINUS:   return 4;  // Sub
    case GT_STAR:    return 5;  // Mul
    case GT_SLASH:   return 6;  // Div
    case GT_PERCENT: return 7;  // Rem
    default:         return 0;
    }
}

static __device__ __forceinline__ uint8_t gp_binop_prec(uint8_t op) {
    if (op == 9) return 1;
    if (op == 10) return 2;
    if (op == 8) return 3;
    if (op >= 14 && op <= 19) return 4;
    if (op == 11 || op == 12) return 5;
    if (op == 3 || op == 4) return 6;
    if (op >= 5 && op <= 7) return 7;
    return 0;
}

static __device__ __forceinline__ int gp_parse_expr(GpuParseState &st) {
    uint8_t val_stk[16];
    uint8_t op_stk[16];
    uint8_t vtop = 0;
    uint8_t otop = 0;
    uint8_t paren_depth = 0;
    bool want_operand = true;

    for (;;) {
        if (want_operand) {
            if (st.cur.kind == GT_MINUS) {
                if (otop >= 16u) return -1;
                op_stk[otop++] = 0xFFu; // unary neg
                st.advance();
                continue;
            }
            if (st.cur.kind == GT_LPAREN) {
                if (otop >= 16u) return -1;
                op_stk[otop++] = 0xFEu; // lparen
                paren_depth++;
                st.advance();
                continue;
            }
            int reg = -1;
            if (st.cur.kind == GT_INT) {
                int64_t val = 0;
                if (!gp_parse_int(st.src, st.cur.start, st.cur.len, val)) return -1;
                reg = st.alloc_reg();
                if (reg < 0 || !st.emit(1 /*ConstI64*/, (uint16_t)reg, 0, 0, val)) return -1;
                st.advance();
            } else if (st.cur.kind == GT_KW_TRUE || st.cur.kind == GT_KW_FALSE) {
                int64_t val = (st.cur.kind == GT_KW_TRUE) ? 1 : 0;
                reg = st.alloc_reg();
                if (reg < 0 || !st.emit(1 /*ConstI64*/, (uint16_t)reg, 0, 0, val)) return -1;
                st.advance();
            } else if (st.cur.kind == GT_IDENT) {
                uint32_t s = st.cur.start;
                uint16_t l = st.cur.len;
                st.advance();
                // Function calls / pointer intrinsics -> CPU fallback
                if (st.cur.kind == GT_LPAREN) return -1;
                reg = st.get_var(s, l);
                if (reg < 0) return -1;
            } else {
                return -1;
            }
            if (vtop >= 16u) return -1;
            val_stk[vtop++] = (uint8_t)reg;
            while (otop > 0u && op_stk[otop - 1u] == 0xFFu) {
                otop--;
                int dst = st.alloc_reg();
                if (dst < 0 || !st.emit(13 /*Neg*/, (uint16_t)dst, val_stk[vtop - 1u], 0, 0)) return -1;
                val_stk[vtop - 1u] = (uint8_t)dst;
            }
            want_operand = false;
        } else {
            if (st.cur.kind == GT_RPAREN && paren_depth > 0u) {
                st.advance();
                paren_depth--;
                while (otop > 0u && op_stk[otop - 1u] != 0xFEu) {
                    uint8_t op = op_stk[--otop];
                    if (vtop < 2u) return -1;
                    uint8_t rhs = val_stk[--vtop];
                    uint8_t lhs = val_stk[--vtop];
                    int dst = st.alloc_reg();
                    if (dst < 0 || !st.emit(op, (uint16_t)dst, lhs, rhs, 0)) return -1;
                    val_stk[vtop++] = (uint8_t)dst;
                }
                if (otop == 0u || op_stk[otop - 1u] != 0xFEu) return -1;
                otop--;
                while (otop > 0u && op_stk[otop - 1u] == 0xFFu) {
                    otop--;
                    int dst = st.alloc_reg();
                    if (dst < 0 || !st.emit(13 /*Neg*/, (uint16_t)dst, val_stk[vtop - 1u], 0, 0)) return -1;
                    val_stk[vtop - 1u] = (uint8_t)dst;
                }
                continue;
            }
            uint8_t bop = gp_tok_to_binop(st.cur.kind);
            if (bop != 0u) {
                uint8_t prec = gp_binop_prec(bop);
                while (otop > 0u && op_stk[otop - 1u] != 0xFEu && gp_binop_prec(op_stk[otop - 1u]) >= prec) {
                    uint8_t op = op_stk[--otop];
                    if (vtop < 2u) return -1;
                    uint8_t rhs = val_stk[--vtop];
                    uint8_t lhs = val_stk[--vtop];
                    int dst = st.alloc_reg();
                    if (dst < 0 || !st.emit(op, (uint16_t)dst, lhs, rhs, 0)) return -1;
                    val_stk[vtop++] = (uint8_t)dst;
                }
                if (otop >= 16u) return -1;
                op_stk[otop++] = bop;
                st.advance();
                want_operand = true;
            } else {
                break;
            }
        }
    }

    if (paren_depth != 0u) return -1;
    while (otop > 0u) {
        uint8_t op = op_stk[--otop];
        if (op == 0xFEu || op == 0xFFu || vtop < 2u) return -1;
        uint8_t rhs = val_stk[--vtop];
        uint8_t lhs = val_stk[--vtop];
        int dst = st.alloc_reg();
        if (dst < 0 || !st.emit(op, (uint16_t)dst, lhs, rhs, 0)) return -1;
        val_stk[vtop++] = (uint8_t)dst;
    }
    if (vtop != 1u) return -1;
    return (int)val_stk[0];
}

struct GpuCfFrame {
    uint8_t kind;  // 0=fn body, 1=if-then, 2=if-else, 3=while
    uint8_t lbl_a; // if-then: lbl_else; while: lbl_head
    uint8_t lbl_b; // if-then/if-else: lbl_end; while: lbl_exit
    uint8_t flags; // bit 0: has_outer_end (from else-if chain)
};

extern "C" {

__global__ GPURUSTC_LAUNCH_BOUNDS_64 void k_parse_fns_gpu(
    const uint8_t *src,
    const uint32_t *fn_starts,
    const uint32_t *fn_ends,
    uint32_t num_funcs,
    uint32_t inst_stride,
    GpuMirFunc *funcs_out,
    GpuMirInst *insts_out,
    uint32_t *fail_flag
) {
    uint32_t fid = blockIdx.x * blockDim.x + threadIdx.x;
    if (fid >= num_funcs) return;

    // Zero output header up front so back-to-back optimizer/codegen kernels never read
    // uninitialized metadata if this function bails out and sets fail_flag.
    GpuMirFunc zero_hdr = { 0u, 0u, 0u, 0u, 0u };
    funcs_out[fid] = zero_hdr;

    uint32_t fn_start = fn_starts[fid];
    uint32_t fn_end = fn_ends[fid];
    if (fn_end <= fn_start || (fn_end - fn_start) >= 65535u
        || (fid + 1u < num_funcs && fn_starts[fid + 1u] <= fn_end)) {
        atomicOr(fail_flag, 1u);
        return;
    }

    GpuParseState st;
    st.src = src;
    st.fn_start = fn_start;
    st.pos = fn_start;
    st.end = fn_end + 1u;
    st.insts = insts_out + (uint64_t)fid * (uint64_t)inst_stride;
    st.inst_stride = inst_stride;
    st.n_insts = 0;
    st.next_reg = 0;
    st.next_label = 0;
    st.n_vars = 0;
    st.advance();

    // Optional `pub`, required `fn <ident> (`
    if (st.cur.kind == GT_KW_PUB) st.advance();
    if (st.cur.kind != GT_KW_FN) { atomicOr(fail_flag, 1u); return; }
    st.advance();
    if (st.cur.kind != GT_IDENT) { atomicOr(fail_flag, 1u); return; }
    st.advance();
    if (st.cur.kind != GT_LPAREN) { atomicOr(fail_flag, 1u); return; }
    st.advance();

    uint16_t param_count = 0;
    while (st.cur.kind != GT_RPAREN && st.cur.kind != GT_EOF) {
        if (st.cur.kind == GT_KW_MUT) st.advance();
        if (st.cur.kind != GT_IDENT) { atomicOr(fail_flag, 1u); return; }
        uint32_t pstart = st.cur.start;
        uint16_t plen = st.cur.len;
        st.advance();
        if (st.cur.kind == GT_COLON) {
            st.advance();
            if (st.cur.kind != GT_IDENT) { atomicOr(fail_flag, 1u); return; }
            st.advance();
        }
        int reg = st.alloc_reg();
        if (reg < 0 || !st.set_var(pstart, plen, (uint8_t)reg)
            || !st.emit(24 /*Param*/, (uint16_t)reg, 0, 0, (int64_t)param_count)) {
            atomicOr(fail_flag, 1u);
            return;
        }
        param_count++;
        if (st.cur.kind == GT_COMMA) st.advance();
        else break;
    }
    if (st.cur.kind != GT_RPAREN) { atomicOr(fail_flag, 1u); return; }
    st.advance();

    if (st.cur.kind == GT_ARROW) {
        st.advance();
        if (st.cur.kind != GT_IDENT) { atomicOr(fail_flag, 1u); return; }
        st.advance();
    }
    if (st.cur.kind != GT_LBRACE) { atomicOr(fail_flag, 1u); return; }
    st.advance();

    GpuCfFrame cf_stk[8];
    uint8_t cf_top = 0;
    cf_stk[cf_top++] = { 0, 0, 0, 0 };

    while (cf_top > 0u) {
        uint8_t k = st.cur.kind;
        if (k == GT_RBRACE) {
            st.advance();
            GpuCfFrame f = cf_stk[--cf_top];
            if (f.kind == 0u) {
                break;
            } else if (f.kind == 3u) { // while
                if (!st.emit(21 /*Jmp*/, 0, 0, 0, (int64_t)f.lbl_a)
                    || !st.emit(20 /*Label*/, 0, 0, 0, (int64_t)f.lbl_b)) {
                    atomicOr(fail_flag, 1u);
                    return;
                }
            } else if (f.kind == 2u) { // if-else
                if (!st.emit(20 /*Label*/, 0, 0, 0, (int64_t)f.lbl_b)) {
                    atomicOr(fail_flag, 1u);
                    return;
                }
            } else if (f.kind == 1u) { // if-then
                if (st.cur.kind == GT_KW_ELSE) {
                    st.advance();
                    if (!st.emit(21 /*Jmp*/, 0, 0, 0, (int64_t)f.lbl_b)
                        || !st.emit(20 /*Label*/, 0, 0, 0, (int64_t)f.lbl_a)) {
                        atomicOr(fail_flag, 1u);
                        return;
                    }
                    if (st.cur.kind == GT_KW_IF) {
                        st.advance();
                        int cond = gp_parse_expr(st);
                        int lbl_else2 = st.alloc_label();
                        if (cond < 0 || lbl_else2 < 0
                            || !st.emit(22 /*BrIfZero*/, 0, (uint16_t)cond, 0, (int64_t)lbl_else2)
                            || st.cur.kind != GT_LBRACE || cf_top >= 8u) {
                            atomicOr(fail_flag, 1u);
                            return;
                        }
                        st.advance();
                        cf_stk[cf_top++] = { 1, (uint8_t)lbl_else2, f.lbl_b, 1 };
                    } else if (st.cur.kind == GT_LBRACE && cf_top < 8u) {
                        st.advance();
                        cf_stk[cf_top++] = { 2, 0, f.lbl_b, 0 };
                    } else {
                        atomicOr(fail_flag, 1u);
                        return;
                    }
                } else {
                    if (!st.emit(20 /*Label*/, 0, 0, 0, (int64_t)f.lbl_a)) {
                        atomicOr(fail_flag, 1u);
                        return;
                    }
                    if ((f.flags & 1u) && !st.emit(20 /*Label*/, 0, 0, 0, (int64_t)f.lbl_b)) {
                        atomicOr(fail_flag, 1u);
                        return;
                    }
                }
            }
            continue;
        }

        if (k == GT_KW_LET) {
            st.advance();
            if (st.cur.kind == GT_KW_MUT) st.advance();
            if (st.cur.kind != GT_IDENT) { atomicOr(fail_flag, 1u); return; }
            uint32_t vstart = st.cur.start;
            uint16_t vlen = st.cur.len;
            st.advance();
            if (st.cur.kind == GT_COLON) {
                st.advance();
                if (st.cur.kind != GT_IDENT) { atomicOr(fail_flag, 1u); return; }
                st.advance();
            }
            if (st.cur.kind != GT_EQ) { atomicOr(fail_flag, 1u); return; }
            st.advance();
            int val = gp_parse_expr(st);
            if (val < 0 || st.cur.kind != GT_SEMI) { atomicOr(fail_flag, 1u); return; }
            st.advance();
            int dst = st.alloc_reg();
            if (dst < 0 || !st.emit(2 /*Copy*/, (uint16_t)dst, (uint16_t)val, 0, 0)
                || !st.set_var(vstart, vlen, (uint8_t)dst)) {
                atomicOr(fail_flag, 1u);
                return;
            }
            continue;
        }

        if (k == GT_KW_RETURN) {
            st.advance();
            int val = gp_parse_expr(st);
            if (val < 0) { atomicOr(fail_flag, 1u); return; }
            if (st.cur.kind == GT_SEMI) st.advance();
            if (!st.emit(23 /*Ret*/, 0, (uint16_t)val, 0, 0)) {
                atomicOr(fail_flag, 1u);
                return;
            }
            continue;
        }

        if (k == GT_KW_IF) {
            st.advance();
            int cond = gp_parse_expr(st);
            int lbl_else = st.alloc_label();
            int lbl_end = st.alloc_label();
            if (cond < 0 || lbl_else < 0 || lbl_end < 0
                || !st.emit(22 /*BrIfZero*/, 0, (uint16_t)cond, 0, (int64_t)lbl_else)
                || st.cur.kind != GT_LBRACE || cf_top >= 8u) {
                atomicOr(fail_flag, 1u);
                return;
            }
            st.advance();
            cf_stk[cf_top++] = { 1, (uint8_t)lbl_else, (uint8_t)lbl_end, 0 };
            continue;
        }

        if (k == GT_KW_WHILE) {
            st.advance();
            int lbl_head = st.alloc_label();
            int lbl_exit = st.alloc_label();
            if (lbl_head < 0 || lbl_exit < 0
                || !st.emit(20 /*Label*/, 0, 0, 0, (int64_t)lbl_head)) {
                atomicOr(fail_flag, 1u);
                return;
            }
            int cond = gp_parse_expr(st);
            if (cond < 0
                || !st.emit(22 /*BrIfZero*/, 0, (uint16_t)cond, 0, (int64_t)lbl_exit)
                || st.cur.kind != GT_LBRACE || cf_top >= 8u) {
                atomicOr(fail_flag, 1u);
                return;
            }
            st.advance();
            cf_stk[cf_top++] = { 3, (uint8_t)lbl_head, (uint8_t)lbl_exit, 0 };
            continue;
        }

        // Assignment: ident (= | += | -= | <op>=) expr ;
        if (k == GT_IDENT) {
            uint32_t saved_pos = st.pos;
            GpuTok saved_cur = st.cur;
            st.advance();
            uint8_t nk = st.cur.kind;
            uint16_t assign_op = 0;
            if (nk == GT_EQ) {
                assign_op = 2; // Copy
                st.advance();
            } else if (nk == GT_PLUSEQ) {
                assign_op = 3; // Add
                st.advance();
            } else if (nk == GT_MINUSEQ) {
                assign_op = 4; // Sub
                st.advance();
            } else {
                uint8_t bop = gp_tok_to_binop(nk);
                if (bop != 0u && bop != 14u && bop != 15u && bop != 16u && bop != 17u && bop != 18u && bop != 19u) {
                    uint32_t saved_pos2 = st.pos;
                    GpuTok saved_cur2 = st.cur;
                    st.advance();
                    if (st.cur.kind == GT_EQ) {
                        assign_op = bop;
                        st.advance();
                    } else {
                        st.pos = saved_pos2;
                        st.cur = saved_cur2;
                    }
                }
            }

            if (assign_op != 0u) {
                int dst = st.get_var(saved_cur.start, saved_cur.len);
                int rhs = gp_parse_expr(st);
                if (dst < 0 || rhs < 0 || st.cur.kind != GT_SEMI) {
                    atomicOr(fail_flag, 1u);
                    return;
                }
                st.advance();
                bool ok = (assign_op == 2u)
                    ? st.emit(2 /*Copy*/, (uint16_t)dst, (uint16_t)rhs, 0, 0)
                    : st.emit(assign_op, (uint16_t)dst, (uint16_t)dst, (uint16_t)rhs, 0);
                if (!ok) { atomicOr(fail_flag, 1u); return; }
                continue;
            }
            // Restore and fall through to expression statement
            st.pos = saved_pos;
            st.cur = saved_cur;
        }

        // Expression statement or implicit return before `}`
        int val = gp_parse_expr(st);
        if (val < 0) { atomicOr(fail_flag, 1u); return; }
        if (st.cur.kind == GT_SEMI) {
            st.advance();
        } else if (st.cur.kind == GT_RBRACE) {
            if (!st.emit(23 /*Ret*/, 0, (uint16_t)val, 0, 0)) {
                atomicOr(fail_flag, 1u);
                return;
            }
        } else {
            atomicOr(fail_flag, 1u);
            return;
        }
    }

    if (st.cur.kind != GT_EOF) {
        atomicOr(fail_flag, 1u);
        return;
    }

    // Ensure function ends with a Ret (matches gpurustc-frontend)
    if (st.n_insts == 0u || st.insts[st.n_insts - 1u].op != 23u) {
        int z = st.alloc_reg();
        if (z < 0 || !st.emit(1 /*ConstI64*/, (uint16_t)z, 0, 0, 0)
            || !st.emit(23 /*Ret*/, 0, (uint16_t)z, 0, 0)) {
            atomicOr(fail_flag, 1u);
            return;
        }
    }

    GpuMirFunc hdr;
    hdr.inst_offset = fid * inst_stride;
    hdr.inst_count = st.n_insts;
    hdr.param_count = param_count;
    hdr.reg_count = st.next_reg;
    hdr.flags = 0u;
    funcs_out[fid] = hdr;
}

// ============================================================================
// Phase 2b: VRAM-Resident Per-Function MIR Optimizer (1 thread / fn)
// Runs in-place on (funcs, insts) between k_parse_fns_gpu and k_mir_to_x86_64_small.
// Intra-basic-block copy propagation, constant folding, algebraic identities,
// fixed-point DCE, and in-place compaction. Resets state at Label/Jmp/BrIfZero/
// Ret/Call/Store barriers so loop-carried variables are never mis-folded.
// ============================================================================
static __device__ __forceinline__ int gpurustc_ctz64(uint64_t m) {
#if defined(__HIP__) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return __ffsll((unsigned long long)m) - 1;
#else
    return __ffsll((long long)m) - 1;
#endif
}

static __device__ __forceinline__ void opt_invalidate_reg(
    uint16_t r,
    uint64_t &has_const_mask,
    uint64_t &has_copy_mask,
    uint8_t *copy_of,
    uint32_t copy_stride
) {
    if (r < 64u) {
        uint64_t bit = 1ull << r;
        has_const_mask &= ~bit;
        has_copy_mask &= ~bit;
    }
    uint64_t m = has_copy_mask;
    while (m != 0ull) {
        int j = gpurustc_ctz64(m);
        m &= (m - 1ull);
        if ((uint16_t)copy_of[(uint32_t)j * copy_stride] == r) {
            has_copy_mask &= ~(1ull << j);
        }
    }
}

__global__ GPURUSTC_LAUNCH_BOUNDS_64 void k_optimize_mir_gpu(
    GpuMirFunc *funcs,
    GpuMirInst *insts,
    uint32_t num_funcs,
    uint32_t inst_stride
) {
#if defined(__HIP__) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    // Transposed bank-conflict-free LDS (20 KiB/workgroup, 3 WG/CU on RDNA3/4)
    // eliminates 272 B/lane AMDGPU private scratch & cuts VGPR pressure drastically.
    __shared__ int32_t s_cval[64][64];
    __shared__ uint8_t s_copy_of[64][64];
    uint32_t tid = threadIdx.x;
    int32_t *cval_base = &s_cval[0][tid];
    uint8_t *copy_base = &s_copy_of[0][tid];
    constexpr uint32_t STRIDE = 64u;
#else
    int32_t cval_arr[64];
    uint8_t copy_arr[64];
    int32_t *cval_base = cval_arr;
    uint8_t *copy_base = copy_arr;
    constexpr uint32_t STRIDE = 1u;
#endif

    uint32_t fid = blockIdx.x * blockDim.x + threadIdx.x;
    if (fid >= num_funcs) return;

    GpuMirFunc fn = funcs[fid];
    uint32_t count = fn.inst_count;
    if (fn.reg_count > 64u || count == 0u || count > inst_stride) return;

    GpuMirInst *fi = insts + fn.inst_offset;

    uint64_t has_const_mask = 0ull;
    uint64_t has_copy_mask = 0ull;

    // Pass 1: Intra-basic-block copy propagation, constant folding, algebraic identities
    for (uint32_t k = 0u; k < count; ++k) {
        GpuMirInst in = fi[k];
        uint16_t op = in.op;
        if (op == 0u) continue; // Nop

        if (op == 20u || op == 21u) { // Label, Jmp
            has_const_mask = 0ull;
            has_copy_mask = 0ull;
            continue;
        }

        // Copy-propagate read operands
        if (op == 2u || op == 13u || op == 22u || op == 23u || op == 25u
            || op == 29u || op == 31u || op == 37u || op == 38u) {
            if (in.lhs < 64u && ((has_copy_mask >> in.lhs) & 1ull)) {
                in.lhs = (uint16_t)copy_base[(uint32_t)in.lhs * STRIDE];
            }
        } else if ((op >= 3u && op <= 12u) || (op >= 14u && op <= 19u)
            || op == 27u || op == 30u || op == 32u
            || (op >= 33u && op <= 36u) || op == 39u) {
            if (in.lhs < 64u && ((has_copy_mask >> in.lhs) & 1ull)) {
                in.lhs = (uint16_t)copy_base[(uint32_t)in.lhs * STRIDE];
            }
            if (in.rhs < 64u && ((has_copy_mask >> in.rhs) & 1ull)) {
                in.rhs = (uint16_t)copy_base[(uint32_t)in.rhs * STRIDE];
            }
        } else if (op == 28u) { // Store64
            if (in.lhs < 64u && ((has_copy_mask >> in.lhs) & 1ull)) {
                in.lhs = (uint16_t)copy_base[(uint32_t)in.lhs * STRIDE];
            }
            if (in.rhs < 64u && ((has_copy_mask >> in.rhs) & 1ull)) {
                in.rhs = (uint16_t)copy_base[(uint32_t)in.rhs * STRIDE];
            }
            if (in.dst < 64u && ((has_copy_mask >> in.dst) & 1ull)) {
                in.dst = (uint16_t)copy_base[(uint32_t)in.dst * STRIDE];
            }
        }

        // Block barriers that read operands before resetting state
        if (op == 22u || op == 23u || op == 26u || op == 28u || op == 30u || op == 32u) {
            has_const_mask = 0ull;
            has_copy_mask = 0ull;
            fi[k] = in;
            continue;
        }
        if (op == 25u) { // Arg
            fi[k] = in;
            continue;
        }
        if (op == 24u || op == 27u || op == 29u || op == 31u) { // Param, Load*
            opt_invalidate_reg(in.dst, has_const_mask, has_copy_mask, copy_base, STRIDE);
            fi[k] = in;
            continue;
        }

        bool has_l = (in.lhs < 64u) && (((has_const_mask >> in.lhs) & 1ull) != 0ull);
        bool has_r = (in.rhs < 64u) && (((has_const_mask >> in.rhs) & 1ull) != 0ull);
        int64_t cl = has_l ? (int64_t)cval_base[(uint32_t)in.lhs * STRIDE] : 0LL;
        int64_t cr = has_r ? (int64_t)cval_base[(uint32_t)in.rhs * STRIDE] : 0LL;

        bool folded = false;
        int64_t fval = 0LL;
        bool simplified_copy = false;
        uint16_t copy_src = 0u;

        switch (op) {
        case 1u: // ConstI64
            folded = true;
            fval = in.imm;
            break;
        case 2u: // Copy
            if (in.dst == in.lhs) {
                in.op = 0u; in.dst = 0u; in.lhs = 0u; in.rhs = 0u; in.imm = 0LL;
                fi[k] = in;
                continue;
            }
            if (has_l) {
                folded = true;
                fval = cl;
            } else {
                simplified_copy = true;
                copy_src = in.lhs;
            }
            break;
        case 13u: // Neg
            if (has_l) {
                folded = true;
                fval = (int64_t)(0ull - (uint64_t)cl);
            }
            break;
        case 3u: // Add
            if (has_l && has_r) {
                folded = true;
                fval = (int64_t)((uint64_t)cl + (uint64_t)cr);
            } else if (has_r && cr == 0LL) {
                simplified_copy = true;
                copy_src = in.lhs;
            } else if (has_l && cl == 0LL) {
                simplified_copy = true;
                copy_src = in.rhs;
            }
            break;
        case 4u: // Sub
            if (has_l && has_r) {
                folded = true;
                fval = (int64_t)((uint64_t)cl - (uint64_t)cr);
            } else if (has_r && cr == 0LL) {
                simplified_copy = true;
                copy_src = in.lhs;
            } else if (in.lhs == in.rhs) {
                folded = true;
                fval = 0LL;
            }
            break;
        case 5u: // Mul
            if (has_l && has_r) {
                folded = true;
                fval = (int64_t)((uint64_t)cl * (uint64_t)cr);
            } else if ((has_r && cr == 0LL) || (has_l && cl == 0LL)) {
                folded = true;
                fval = 0LL;
            } else if (has_r && cr == 1LL) {
                simplified_copy = true;
                copy_src = in.lhs;
            } else if (has_l && cl == 1LL) {
                simplified_copy = true;
                copy_src = in.rhs;
            } else if (has_r && cr == -1LL) {
                in.op = 13u; in.rhs = 0u; in.imm = 0LL;
            } else if (has_l && cl == -1LL) {
                in.op = 13u; in.lhs = in.rhs; in.rhs = 0u; in.imm = 0LL;
            }
            break;
        case 6u: // Div
            if (has_l && has_r && cr != 0LL && !(cl == (-9223372036854775807LL - 1LL) && cr == -1LL)) {
                folded = true;
                fval = cl / cr;
            } else if (has_r && cr == 1LL) {
                simplified_copy = true;
                copy_src = in.lhs;
            }
            break;
        case 7u: // Rem
            if (has_l && has_r && cr != 0LL && !(cl == (-9223372036854775807LL - 1LL) && cr == -1LL)) {
                folded = true;
                fval = cl % cr;
            } else if (has_r && cr == 1LL) {
                folded = true;
                fval = 0LL;
            }
            break;
        case 8u: // BitAnd
            if (has_l && has_r) {
                folded = true;
                fval = cl & cr;
            } else if ((has_r && cr == 0LL) || (has_l && cl == 0LL)) {
                folded = true;
                fval = 0LL;
            } else if (has_r && cr == -1LL) {
                simplified_copy = true;
                copy_src = in.lhs;
            } else if (has_l && cl == -1LL) {
                simplified_copy = true;
                copy_src = in.rhs;
            } else if (in.lhs == in.rhs) {
                simplified_copy = true;
                copy_src = in.lhs;
            }
            break;
        case 9u: // BitOr
            if (has_l && has_r) {
                folded = true;
                fval = cl | cr;
            } else if (has_r && cr == 0LL) {
                simplified_copy = true;
                copy_src = in.lhs;
            } else if (has_l && cl == 0LL) {
                simplified_copy = true;
                copy_src = in.rhs;
            } else if ((has_r && cr == -1LL) || (has_l && cl == -1LL)) {
                folded = true;
                fval = -1LL;
            } else if (in.lhs == in.rhs) {
                simplified_copy = true;
                copy_src = in.lhs;
            }
            break;
        case 10u: // BitXor
            if (has_l && has_r) {
                folded = true;
                fval = cl ^ cr;
            } else if (has_r && cr == 0LL) {
                simplified_copy = true;
                copy_src = in.lhs;
            } else if (has_l && cl == 0LL) {
                simplified_copy = true;
                copy_src = in.rhs;
            } else if (in.lhs == in.rhs) {
                folded = true;
                fval = 0LL;
            }
            break;
        case 11u: // Shl
            if (has_l && has_r) {
                folded = true;
                fval = (int64_t)((uint64_t)cl << ((uint32_t)cr & 63u));
            } else if (has_r && (cr & 63LL) == 0LL) {
                simplified_copy = true;
                copy_src = in.lhs;
            } else if (has_l && cl == 0LL) {
                folded = true;
                fval = 0LL;
            }
            break;
        case 12u: // Shr (arithmetic)
            if (has_l && has_r) {
                uint32_t sh = (uint32_t)cr & 63u;
                folded = true;
                fval = (cl >= 0LL)
                    ? (int64_t)((uint64_t)cl >> sh)
                    : (int64_t)(~((~(uint64_t)cl) >> sh));
            } else if (has_r && (cr & 63LL) == 0LL) {
                simplified_copy = true;
                copy_src = in.lhs;
            } else if (has_l && cl == 0LL) {
                folded = true;
                fval = 0LL;
            }
            break;
        case 14u: case 15u: case 16u: case 17u: case 18u: case 19u: // CmpEq..CmpGe
            if (has_l && has_r) {
                bool cond = (op == 14u) ? (cl == cr)
                    : (op == 15u) ? (cl != cr)
                    : (op == 16u) ? (cl < cr)
                    : (op == 17u) ? (cl <= cr)
                    : (op == 18u) ? (cl > cr)
                    : (cl >= cr);
                folded = true;
                fval = cond ? 1LL : 0LL;
            }
            break;
        default:
            break;
        }

        if (folded) {
            opt_invalidate_reg(in.dst, has_const_mask, has_copy_mask, copy_base, STRIDE);
            if (in.dst < 64u && fval >= -2147483648LL && fval <= 2147483647LL) {
                has_const_mask |= (1ull << in.dst);
                cval_base[(uint32_t)in.dst * STRIDE] = (int32_t)fval;
            }
            in.op = 1u; in.lhs = 0u; in.rhs = 0u; in.imm = fval;
            fi[k] = in;
        } else if (simplified_copy) {
            if (in.dst == copy_src) {
                in.op = 0u; in.dst = 0u; in.lhs = 0u; in.rhs = 0u; in.imm = 0LL;
                fi[k] = in;
            } else {
                opt_invalidate_reg(in.dst, has_const_mask, has_copy_mask, copy_base, STRIDE);
                if (in.dst < 64u && copy_src < 64u) {
                    has_copy_mask |= (1ull << in.dst);
                    copy_base[(uint32_t)in.dst * STRIDE] = (uint8_t)copy_src;
                }
                in.op = 2u; in.lhs = copy_src; in.rhs = 0u; in.imm = 0LL;
                fi[k] = in;
            }
        } else {
            opt_invalidate_reg(in.dst, has_const_mask, has_copy_mask, copy_base, STRIDE);
            fi[k] = in;
        }
    }

    // Pass 2: Fixed-point dead-instruction elimination (up to 4 iterations)
    for (int iter = 0; iter < 4; ++iter) {
        uint64_t used_mask = 0ull;
        for (uint32_t k = 0u; k < count; ++k) {
            GpuMirInst in = fi[k];
            uint16_t op = in.op;
            if (op == 0u || op == 1u || op == 20u || op == 21u || op == 24u || op == 26u) {
                continue;
            }
            if (op == 2u || op == 13u || op == 22u || op == 23u || op == 25u
                || op == 29u || op == 31u || op == 37u || op == 38u) {
                if (in.lhs < 64u) used_mask |= (1ull << in.lhs);
            } else if ((op >= 3u && op <= 12u) || (op >= 14u && op <= 19u)
                || op == 27u || op == 30u || op == 32u
                || (op >= 33u && op <= 36u) || op == 39u) {
                if (in.lhs < 64u) used_mask |= (1ull << in.lhs);
                if (in.rhs < 64u) used_mask |= (1ull << in.rhs);
            } else if (op == 28u) { // Store64
                if (in.lhs < 64u) used_mask |= (1ull << in.lhs);
                if (in.rhs < 64u) used_mask |= (1ull << in.rhs);
                if (in.dst < 64u) used_mask |= (1ull << in.dst);
            }
        }

        bool changed = false;
        for (uint32_t k = 0u; k < count; ++k) {
            GpuMirInst in = fi[k];
            uint16_t op = in.op;
            bool is_pure = (op == 1u || op == 2u || op == 3u || op == 4u || op == 5u
                || (op >= 8u && op <= 19u)
                || (op >= 33u && op <= 39u));
            if (is_pure && in.dst < 64u && (((used_mask >> in.dst) & 1ull) == 0ull)) {
                fi[k].op = 0u;
                changed = true;
            }
        }
        if (!changed) break;
    }

    // Pass 3: Compact non-Nop instructions in-place and update inst_count
    uint32_t write_idx = 0u;
    for (uint32_t k = 0u; k < count; ++k) {
        GpuMirInst in = fi[k];
        if (in.op != 0u) {
            if (write_idx != k) {
                fi[write_idx] = in;
            }
            write_idx++;
        }
    }
    funcs[fid].inst_count = write_idx;
}

// ============================================================================
// Phase 3b: 2-Pass GPU VRAM Code Compaction (0 spills)
// Packs fixed-stride machine code (d_code) into a tightly packed 16-byte-aligned
// destination buffer (dst_code) and updates metas[fid].code_offset in place,
// eliminating ~85% empty padding waste in PCIe D2H.
// ============================================================================
__global__ void k_compact_code_block_sums(
    const GpuCodegenMeta *metas,
    uint32_t num_funcs,
    uint32_t *block_sums
) {
    __shared__ uint32_t s_sum[256];

    uint32_t tid = threadIdx.x;
    uint32_t fid = blockIdx.x * 256u + tid;
    uint32_t aligned_len = (fid < num_funcs) ? ((metas[fid].code_len + 15u) & ~15u) : 0u;

    s_sum[tid] = aligned_len;
    __syncthreads();

    #pragma unroll
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        block_sums[blockIdx.x] = s_sum[0];
    }
}

__global__ void k_compact_code_scan_blocks(
    uint32_t *block_sums,
    uint32_t num_blocks,
    uint32_t *total_bytes_out
) {
    __shared__ uint32_t s_buf[2][256];

    uint32_t tid = threadIdx.x;
    uint32_t chunk = (num_blocks + 255u) / 256u;
    uint32_t start = tid * chunk;
    uint32_t end = start + chunk;
    if (end > num_blocks) end = num_blocks;

    uint32_t acc = 0u;
    for (uint32_t i = start; i < end; ++i) {
        acc += block_sums[i];
        block_sums[i] = acc;
    }
    block_inclusive_scan_u32_256(acc, s_buf, tid);
    if (tid > 0u && start < end) {
        uint32_t prefix = s_buf[0][tid - 1u];
        for (uint32_t i = start; i < end; ++i) {
            block_sums[i] += prefix;
        }
    }
    __syncthreads();

    if (tid == 0u && total_bytes_out != nullptr) {
        total_bytes_out[0] = (num_blocks > 0u) ? block_sums[num_blocks - 1u] : 0u;
    }
}

__global__ void k_compact_code_copy(
    const uint8_t *src_code,
    uint32_t src_stride,
    GpuCodegenMeta *metas,
    const uint32_t *block_sums,
    uint32_t num_funcs,
    uint8_t *dst_code
) {
    __shared__ uint32_t s_buf[2][256];

    uint32_t tid = threadIdx.x;
    uint32_t fid = blockIdx.x * 256u + tid;
    uint32_t len = (fid < num_funcs) ? metas[fid].code_len : 0u;
    uint32_t aligned_len = (len + 15u) & ~15u;

    uint32_t local_incl = block_inclusive_scan_u32_256(aligned_len, s_buf, tid);
    if (fid >= num_funcs) return;

    uint32_t local_excl = local_incl - aligned_len;
    uint32_t block_base = (blockIdx.x == 0u) ? 0u : block_sums[blockIdx.x - 1u];
    uint32_t new_off = block_base + local_excl;

    const uint8_t *src = src_code + (uint64_t)fid * (uint64_t)src_stride;
    uint8_t *dst = dst_code + (uint64_t)new_off;

    // Both src and dst are 16-byte aligned; copy 4-byte words then tail bytes.
    uint32_t words = len >> 2;
    const uint32_t *src32 = (const uint32_t *)src;
    uint32_t *dst32 = (uint32_t *)dst;
    for (uint32_t i = 0u; i < words; ++i) {
        dst32[i] = src32[i];
    }
    for (uint32_t i = words << 2; i < len; ++i) {
        dst[i] = src[i];
    }
    for (uint32_t i = len; i < aligned_len; ++i) {
        dst[i] = 0u;
    }

    metas[fid].code_offset = new_off;
}

} // extern "C"
