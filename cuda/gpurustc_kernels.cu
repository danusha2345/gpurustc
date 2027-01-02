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
    if (ext == 5 && imm == 128) { ext = 0; imm = -128; }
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

static __device__ __forceinline__ void emit_mov32_rr(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t dst, uint8_t src, uint32_t &err) {
    if (dst == src) return;
    uint8_t rex = (uint8_t)((((src >> 3) & 1) << 2) | ((dst >> 3) & 1));
    if (rex != 0) emit_u8(buf, pos, cap, (uint8_t)(0x40 | rex), err);
    emit_u8(buf, pos, cap, 0x89, err);
    emit_u8(buf, pos, cap, (uint8_t)(0xC0 | ((src & 7) << 3) | (dst & 7)), err);
}

static __device__ __forceinline__ void emit_ror32_imm(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t reg, uint8_t imm, uint32_t &err) {
    uint8_t sh = imm & 31u;
    if (sh == 0u) {
        if (reg >= 8) emit_u8(buf, pos, cap, 0x45, err);
        uint8_t r = reg & 7u;
        emit_u8(buf, pos, cap, 0x89, err);
        emit_u8(buf, pos, cap, (uint8_t)(0xC0 | (r << 3) | r), err);
        return;
    }
    if (reg >= 8) emit_u8(buf, pos, cap, 0x41, err);
    uint8_t modrm = (uint8_t)(0xC8 | (reg & 7u));
    if (sh == 1u) {
        emit_u8(buf, pos, cap, 0xD1, err);
        emit_u8(buf, pos, cap, modrm, err);
    } else {
        emit_u8(buf, pos, cap, 0xC1, err);
        emit_u8(buf, pos, cap, modrm, err);
        emit_u8(buf, pos, cap, sh, err);
    }
}

static __device__ __forceinline__ void emit_lea_rr(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t dst, uint8_t base, uint8_t index, uint32_t &err) {
    if (index == 4 || ((base & 7) == 5 && (index & 7) != 5)) {
        uint8_t tmp = base; base = index; index = tmp;
    }
    uint8_t rex = (uint8_t)(0x48 | (((dst >> 3) & 1) << 2) | (((index >> 3) & 1) << 1) | ((base >> 3) & 1));
    uint8_t sib = (uint8_t)(((index & 7) << 3) | (base & 7));
    if ((base & 7) == 5) {
        uint8_t modrm = (uint8_t)(0x44 | ((dst & 7) << 3));
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, 0x8D, err);
        emit_u8(buf, pos, cap, modrm, err);
        emit_u8(buf, pos, cap, sib, err);
        emit_u8(buf, pos, cap, 0x00, err);
    } else {
        uint8_t modrm = (uint8_t)(0x04 | ((dst & 7) << 3));
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, 0x8D, err);
        emit_u8(buf, pos, cap, modrm, err);
        emit_u8(buf, pos, cap, sib, err);
    }
}

static __device__ __forceinline__ void emit_lea_ri(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t dst, uint8_t base, int32_t disp, uint32_t &err) {
    uint8_t rex = (uint8_t)(0x48 | (((dst >> 3) & 1) << 2) | ((base >> 3) & 1));
    bool need_sib = ((base & 7) == 4);
    if (disp >= -128 && disp <= 127) {
        uint8_t modrm = (uint8_t)(0x40 | ((dst & 7) << 3) | (base & 7));
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, 0x8D, err);
        emit_u8(buf, pos, cap, modrm, err);
        if (need_sib) emit_u8(buf, pos, cap, 0x24, err);
        emit_u8(buf, pos, cap, (uint8_t)(int8_t)disp, err);
    } else {
        uint8_t modrm = (uint8_t)(0x80 | ((dst & 7) << 3) | (base & 7));
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, 0x8D, err);
        emit_u8(buf, pos, cap, modrm, err);
        if (need_sib) emit_u8(buf, pos, cap, 0x24, err);
        emit_i32(buf, pos, cap, disp, err);
    }
}

static __device__ __forceinline__ void emit_lea_scale_self(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t dst, uint8_t src, uint8_t scale_bits, uint32_t &err) {
    uint8_t rex = (uint8_t)(0x48 | (((dst >> 3) & 1) << 2) | (((src >> 3) & 1) << 1) | ((src >> 3) & 1));
    uint8_t sib = (uint8_t)((scale_bits << 6) | ((src & 7) << 3) | (src & 7));
    if ((src & 7) == 5) {
        uint8_t modrm = (uint8_t)(0x44 | ((dst & 7) << 3));
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, 0x8D, err);
        emit_u8(buf, pos, cap, modrm, err);
        emit_u8(buf, pos, cap, sib, err);
        emit_u8(buf, pos, cap, 0x00, err);
    } else {
        uint8_t modrm = (uint8_t)(0x04 | ((dst & 7) << 3));
        emit_u8(buf, pos, cap, rex, err);
        emit_u8(buf, pos, cap, 0x8D, err);
        emit_u8(buf, pos, cap, modrm, err);
        emit_u8(buf, pos, cap, sib, err);
    }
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

static __device__ __forceinline__ void emit_zext8_rr(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t dst, uint8_t src, uint32_t &err) {
    uint8_t rex = (uint8_t)((((dst >> 3) & 1) << 2) | ((src >> 3) & 1));
    if (rex != 0 || (src >= 4 && src <= 7)) emit_u8(buf, pos, cap, (uint8_t)(0x40 | rex), err);
    emit_u8(buf, pos, cap, 0x0F, err);
    emit_u8(buf, pos, cap, 0xB6, err);
    emit_u8(buf, pos, cap, (uint8_t)(0xC0 | ((dst & 7) << 3) | (src & 7)), err);
}

static __device__ __forceinline__ void emit_zext16_rr(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t dst, uint8_t src, uint32_t &err) {
    uint8_t rex = (uint8_t)((((dst >> 3) & 1) << 2) | ((src >> 3) & 1));
    if (rex != 0) emit_u8(buf, pos, cap, (uint8_t)(0x40 | rex), err);
    emit_u8(buf, pos, cap, 0x0F, err);
    emit_u8(buf, pos, cap, 0xB7, err);
    emit_u8(buf, pos, cap, (uint8_t)(0xC0 | ((dst & 7) << 3) | (src & 7)), err);
}

static __device__ __forceinline__ bool can_short_fwd_x86(
    const GpuMirInst *insts,
    uint32_t inst_offset,
    uint32_t inst_count,
    uint32_t from_k,
    uint32_t lbl
) {
    if (lbl >= 64u) return false;
    uint32_t lim = from_k + 7u;
    if (lim > inst_count) lim = inst_count;
    for (uint32_t j = from_k + 1u; j < lim; ++j) {
        GpuMirInst jj = insts[inst_offset + j];
        if (jj.op == 20u && jj.imm == (int64_t)lbl) return true;
        if (jj.op == 6u || jj.op == 7u || jj.op == 26u || jj.op == 27u || jj.op == 28u
            || (jj.op >= 33u && jj.op <= 39u) || jj.op == 44u || jj.op == 45u || jj.op == 50u) {
            return false;
        }
    }
    return false;
}

static __device__ __forceinline__ void emit_zext32_rr(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t dst, uint8_t src, uint32_t &err) {
    uint8_t rex = (uint8_t)((((src >> 3) & 1) << 2) | ((dst >> 3) & 1));
    if (rex != 0) emit_u8(buf, pos, cap, (uint8_t)(0x40 | rex), err);
    emit_u8(buf, pos, cap, 0x89, err);
    emit_u8(buf, pos, cap, (uint8_t)(0xC0 | ((src & 7) << 3) | (dst & 7)), err);
}

static __device__ __forceinline__ void emit_mem64_sib8(uint8_t *buf, uint32_t &pos, uint32_t cap, uint8_t op, uint8_t reg, uint8_t base, uint8_t index, uint32_t &err) {
    uint8_t rex = (uint8_t)(0x48 | (((reg >> 3) & 1) << 2) | (((index >> 3) & 1) << 1) | ((base >> 3) & 1));
    uint8_t sib = (uint8_t)(0xC0 | ((index & 7) << 3) | (base & 7));
    emit_u8(buf, pos, cap, rex, err);
    emit_u8(buf, pos, cap, op, err);
    if ((base & 7) == 5) {
        emit_u8(buf, pos, cap, (uint8_t)(0x44 | ((reg & 7) << 3)), err);
        emit_u8(buf, pos, cap, sib, err);
        emit_u8(buf, pos, cap, 0x00, err);
    } else {
        emit_u8(buf, pos, cap, (uint8_t)(0x04 | ((reg & 7) << 3)), err);
        emit_u8(buf, pos, cap, sib, err);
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
    case 3: case 4: case 5: case 9: case 10:
    case 14: case 15: case 16: case 17: case 18: case 19:
    case 46: case 47: case 48: case 49:
        return cur.imm >= -2147483648LL && cur.imm <= 2147483647LL;
    case 8:
        return (cur.imm >= -2147483648LL && cur.imm <= 2147483647LL) || cur.imm == 0xFFFFFFFFLL;
    case 11: case 12: case 40:
        return cur.imm >= 0 && cur.imm <= 63;
    default:
        return false;
    }
}

template <int MAX_REGS, uint32_t LOC_STRIDE>
static __device__ __forceinline__ bool is_fused_cmp_br_x86(
    const GpuMirInst *insts,
    uint32_t inst_offset,
    uint32_t inst_count,
    uint32_t k,
    const GpuRegAlloc<MAX_REGS, LOC_STRIDE> &ra
) {
    if (k + 1 >= inst_count) return false;
    GpuMirInst cur = insts[inst_offset + k];
    bool is_cmp = (cur.op >= 14 && cur.op <= 19) || (cur.op >= 46 && cur.op <= 49);
    if (!is_cmp) return false;
    uint16_t d = cur.dst;
    if (d >= MAX_REGS || ra.uses(d) != 2u) return false;
    GpuMirInst nxt = insts[inst_offset + k + 1];
    return nxt.op == 22 && nxt.lhs == d;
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
        return (nxt.op >= 2 && nxt.op <= 19) || nxt.op == 22 || nxt.op == 23 || (nxt.op >= 27 && nxt.op <= 43);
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
        } else if (in.op == 21 || in.op == 22) {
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
    bool has_div = false;
    bool uses_rcx = false;
    bool entry_params_prefix = true;
    bool seen_non_param = false;
    int64_t max_param = -1;
    for (uint32_t k = 0; k < fn.inst_count; ++k) {
        GpuMirInst in = insts[fn.inst_offset + k];
        if (in.op == 24) {
            if (seen_non_param) entry_params_prefix = false;
        } else if (in.op != 0) {
            seen_non_param = true;
        }
        if (in.op == 6 || in.op == 7 || in.op == 44 || in.op == 45) {
            has_div = true;
            uses_rcx = true;
        } else if (in.op == 27 || in.op == 28 || in.op == 30 || in.op == 32
                   || (in.op >= 33 && in.op <= 36) || in.op == 39 || in.op == 43) {
            uses_rcx = true;
        }
        uint32_t w = 1;
        for (uint32_t l = 0; l < n_loops; ++l) {
            if (k >= (uint32_t)sc.ra.loop_start[l] && k <= (uint32_t)sc.ra.loop_end[l] && w < 64) {
                w *= 8;
            }
        }
        switch (in.op) {
        case 0: case 20: case 21: break;
        case 1: bump_use(ra, tbl_ptr, in.dst, w); break;
        case 2: case 13: case 29: case 31: case 37: case 38: case 41: case 42:
            bump_use(ra, tbl_ptr, in.dst, w);
            bump_use(ra, tbl_ptr, in.lhs, w);
            break;
        case 30: case 32: case 43:
            bump_use(ra, tbl_ptr, in.lhs, w);
            bump_use(ra, tbl_ptr, in.rhs, w);
            break;
        case 3: case 4: case 5: case 6: case 7: case 8: case 9: case 10: case 11: case 12:
        case 14: case 15: case 16: case 17: case 18: case 19:
        case 27: case 28: case 33: case 34: case 35: case 36: case 39: case 40:
        case 44: case 45: case 46: case 47: case 48: case 49:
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

    uint64_t skip_bits[4] = {0ull, 0ull, 0ull, 0ull};
    auto is_skip = [&](int r) -> bool {
        return ((skip_bits[r >> 6] >> (r & 63)) & 1ull) != 0ull;
    };
    for (uint32_t k = 0; k < fn.inst_count; ++k) {
        if (is_foldable_const(insts, fn.inst_offset, fn.inst_count, k, ra)
            || is_fused_cmp_br_x86(insts, fn.inst_offset, fn.inst_count, k, ra)) {
            uint16_t d = insts[fn.inst_offset + k].dst;
            if (d < MAX_REGS) skip_bits[d >> 6] |= (1ull << (d & 63));
        }
        uint16_t opk = insts[fn.inst_offset + k].op;
        if ((opk == 11 || opk == 12 || opk == 40)
            && !(k > 0 && is_foldable_const(insts, fn.inst_offset, fn.inst_count, k - 1, ra))) {
            uses_rcx = true;
        }
    }

    auto abi_param_reg = [&](int64_t idx) -> int8_t {
        if (abi == 0) {
            if (idx == 0) return 1;
            if (idx == 1) return 2;
            if (idx == 2) return 8;
            if (idx == 3) return 9;
        } else {
            if (idx == 0) return 7;
            if (idx == 1) return 6;
            if (idx == 2) return 2;
            if (idx == 3) return 1;
        }
        return -1;
    };

    uint16_t phys_taken_mask = 0u;
    uint16_t param_abi_blocked_mask = 0u;
    if (!has_call && entry_params_prefix) {
        for (uint32_t k = 0; k < fn.inst_count; ++k) {
            GpuMirInst in = insts[fn.inst_offset + k];
            if (in.op == 0) continue;
            if (in.op != 24) break;
            int8_t p = abi_param_reg(in.imm);
            if (p >= 0) {
                bool can_use = (p != 1 || !uses_rcx) && (p != 2 || !has_div);
                uint16_t d = in.dst;
                if (can_use && d < MAX_REGS && !is_skip(d) && ra.is_unassigned(d)
                    && (((phys_taken_mask >> p) & 1u) == 0u)) {
                    ra.set_phys(d, (uint8_t)p);
                    phys_taken_mask |= (uint16_t)(1u << p);
                } else {
                    param_abi_blocked_mask |= (uint16_t)(1u << p);
                }
            }
        }
    } else if (!has_call) {
        int64_t lim = (max_param < 3) ? max_param : 3;
        for (int64_t i = 0; i <= lim; ++i) {
            int8_t p = abi_param_reg(i);
            if (p >= 0) param_abi_blocked_mask |= (uint16_t)(1u << p);
        }
    }

    uint32_t used_vregs = 0u;
    uint32_t already_assigned = 0u;
    for (int r = 0; r < MAX_REGS; ++r) {
        if (ra.uses((uint16_t)r) > 0u && !is_skip(r)) used_vregs++;
        if (ra.phys((uint16_t)r) >= 0) already_assigned++;
    }
    uint8_t pool[15];
    uint32_t pool_len = 0;
    auto push_pool = [&](uint8_t r) {
        if ((((phys_taken_mask >> r) & 1u) == 0u) && (((param_abi_blocked_mask >> r) & 1u) == 0u)) {
            pool[pool_len++] = r;
        }
    };
    if (!has_call) {
        push_pool(10); // r10
        push_pool(11); // r11
        push_pool(8);  // r8
        push_pool(9);  // r9
        if (!has_div) push_pool(2); // rdx
        if (!uses_rcx) push_pool(1); // rcx
        if (abi != 0) {
            push_pool(7); // rdi
            push_pool(6); // rsi
        }
    }
    push_pool(3);  // rbx
    push_pool(12); // r12
    push_pool(13); // r13
    push_pool(14); // r14
    push_pool(15); // r15
    if (abi == 0) {
        push_pool(6); // rsi
        push_pool(7); // rdi
    }
    if (!has_call && fn.reg_count <= MAX_REGS && used_vregs == already_assigned + pool_len + 1u) {
        push_pool(5); // rbp (safe because omit_fp becomes true with 0 spills!)
    }

    ra.n_saved = 0;
    for (uint32_t s = 0; s < pool_len; ++s) {
        uint8_t phys = pool[s];
        int best_r = MAX_REGS;
        uint32_t best_s = 0;
        for (int r = 0; r < MAX_REGS; ++r) {
            uint32_t rs = tbl_ptr[(uint32_t)r * LOC_STRIDE];
            if (ra.is_unassigned(r) && !is_skip(r) && rs > best_s) {
                best_s = rs;
                best_r = r;
            }
        }
        if (best_r == MAX_REGS) break;
        ra.set_phys(best_r, phys);
        phys_taken_mask |= (uint16_t)(1u << phys);
        if (phys == 3 || phys == 5 || phys >= 12 || (abi == 0 && (phys == 6 || phys == 7))) {
            ra.saved_regs[ra.n_saved++] = phys;
        }
    }

    int32_t n_spills_tracked = 0;
    for (int r = 0; r < MAX_REGS; ++r) {
        if (ra.is_unassigned(r) && ra.uses((uint16_t)r) > 0u && !is_skip(r)) {
            ra.set_spill(r, n_spills_tracked);
            n_spills_tracked++;
        }
    }
    ra.n_spills_tracked = n_spills_tracked;

    int32_t extra_spills = (fn.reg_count > MAX_REGS) ? ((int32_t)fn.reg_count - MAX_REGS) : 0;
    int32_t n_spills = n_spills_tracked + extra_spills;
    bool omit_fp = (!has_call && n_spills == 0);
    if (omit_fp) {
        ra.sub_rsp = 0;
    } else {
        int32_t total_needed = ((int32_t)ra.n_saved + n_spills) * 8;
        int32_t total_aligned = (total_needed + 15) & ~15;
        ra.sub_rsp = total_aligned - (int32_t)ra.n_saved * 8;
    }

    // Prologue: optional frame pointer; push saved_regs...; sub rsp, sub_rsp
    if (!omit_fp) {
        emit_u8(buf, pos, stride_bytes, 0x55, err);
        emit_u8(buf, pos, stride_bytes, 0x48, err);
        emit_u8(buf, pos, stride_bytes, 0x89, err);
        emit_u8(buf, pos, stride_bytes, 0xE5, err);
    }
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
    uint64_t label_seen_mask = 0ull;
    int32_t rax_vreg = -1;
    int32_t flags_nz_vreg = -1;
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
        int32_t prev_flags_nz = flags_nz_vreg;
        flags_nz_vreg = -1;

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
                int8_t pl = ra.phys(in.lhs);
                if (in.op == 8 && (imm_val == 0xFFLL || imm_val == 0xFFFFLL || imm_val == 0xFFFFFFFFLL)) {
                    if (pd >= 0 && pl >= 0) {
                        if (imm_val == 0xFFLL) emit_zext8_rr(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pl, err);
                        else if (imm_val == 0xFFFFLL) emit_zext16_rr(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pl, err);
                        else emit_zext32_rr(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pl, err);
                        if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                    } else {
                        ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                        if (imm_val == 0xFFLL) emit_zext8_rr(buf, pos, stride_bytes, 0, 0, err);
                        else if (imm_val == 0xFFFFLL) emit_zext16_rr(buf, pos, stride_bytes, 0, 0, err);
                        else emit_zext32_rr(buf, pos, stride_bytes, 0, 0, err);
                        ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
                    }
                } else if (in.dst == in.lhs && pd >= 0) {
                    emit_alu_imm(buf, pos, stride_bytes, (uint8_t)pd, imm_ext, (int32_t)imm_val, err);
                    flags_nz_vreg = (int32_t)in.dst;
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else if (in.op == 3 && pd >= 0 && pl >= 0 && imm_val != 0) {
                    emit_lea_ri(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pl, (int32_t)imm_val, err);
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else if (in.op == 4 && pd >= 0 && pl >= 0 && imm_val > -2147483648LL && imm_val != 0) {
                    emit_lea_ri(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pl, -(int32_t)imm_val, err);
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else if (pd >= 0 && pl >= 0) {
                    emit_mov_rr(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pl, err);
                    emit_alu_imm(buf, pos, stride_bytes, (uint8_t)pd, imm_ext, (int32_t)imm_val, err);
                    flags_nz_vreg = (int32_t)in.dst;
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else {
                    ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                    emit_alu_imm(buf, pos, stride_bytes, 0, imm_ext, (int32_t)imm_val, err);
                    ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
                    flags_nz_vreg = (int32_t)in.dst;
                }
            } else {
                uint16_t lhs = in.lhs;
                uint16_t rhs = in.rhs;
                if (is_comm && in.dst == rhs && in.dst != lhs) {
                    uint16_t tmp = lhs; lhs = rhs; rhs = tmp;
                }
                int8_t pl = ra.phys(lhs);
                int8_t pr = ra.phys(rhs);
                if (in.dst == lhs && pd >= 0) {
                    if (pr >= 0) {
                        emit_alu_rr(buf, pos, stride_bytes, op_mr, (uint8_t)pd, (uint8_t)pr, err);
                    } else if (rax_vreg == (int32_t)rhs) {
                        emit_alu_rr(buf, pos, stride_bytes, op_mr, (uint8_t)pd, 0, err);
                    } else {
                        emit_rbp_mem(buf, pos, stride_bytes, op_rm, (uint8_t)pd, ra.spill_disp(rhs), err);
                    }
                    flags_nz_vreg = (int32_t)in.dst;
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else if (in.op == 3 && pd >= 0 && pl >= 0 && pr >= 0) {
                    emit_lea_rr(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pl, (uint8_t)pr, err);
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else if (pd >= 0 && pl >= 0 && ((pr >= 0 && pd != pr) || pr < 0)) {
                    emit_mov_rr(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pl, err);
                    if (pr >= 0) {
                        emit_alu_rr(buf, pos, stride_bytes, op_mr, (uint8_t)pd, (uint8_t)pr, err);
                    } else if (rax_vreg == (int32_t)rhs) {
                        emit_alu_rr(buf, pos, stride_bytes, op_mr, (uint8_t)pd, 0, err);
                    } else {
                        emit_rbp_mem(buf, pos, stride_bytes, op_rm, (uint8_t)pd, ra.spill_disp(rhs), err);
                    }
                    flags_nz_vreg = (int32_t)in.dst;
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else {
                    if (is_comm && rax_vreg == (int32_t)rhs && rax_vreg != (int32_t)lhs) {
                        uint16_t tmp = lhs; lhs = rhs; rhs = tmp;
                    }
                    ra_emit_load(ra, buf, pos, stride_bytes, 0, lhs, rax_vreg, err);
                    int8_t pr2 = ra.phys(rhs);
                    if (pr2 >= 0) {
                        emit_alu_rr(buf, pos, stride_bytes, op_mr, 0, (uint8_t)pr2, err);
                    } else {
                        emit_rbp_mem(buf, pos, stride_bytes, op_rm, 0, ra.spill_disp(rhs), err);
                    }
                    ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
                    flags_nz_vreg = (int32_t)in.dst;
                }
            }
            break;
        }
        case 5: { // Mul
            int8_t pd = ra.phys(in.dst);
            if (use_imm) {
                int8_t pl = ra.phys(in.lhs);
                if (pd >= 0 && pl >= 0 && (imm_val == 3 || imm_val == 5 || imm_val == 9)) {
                    uint8_t scale = (imm_val == 3) ? 1 : (imm_val == 5) ? 2 : 3;
                    emit_lea_scale_self(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pl, scale, err);
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else if (in.dst == in.lhs && pd >= 0) {
                    emit_imul_imm(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pd, (int32_t)imm_val, err);
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else if (pd >= 0 && pl >= 0) {
                    emit_imul_imm(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pl, (int32_t)imm_val, err);
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else {
                    ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                    emit_imul_imm(buf, pos, stride_bytes, 0, 0, (int32_t)imm_val, err);
                    ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
                }
            } else {
                uint16_t lhs = in.lhs;
                uint16_t rhs = in.rhs;
                if (in.dst == rhs && in.dst != lhs) {
                    uint16_t tmp = lhs; lhs = rhs; rhs = tmp;
                }
                int8_t pl = ra.phys(lhs);
                int8_t pr = ra.phys(rhs);
                if (in.dst == lhs && pd >= 0) {
                    if (pr >= 0) {
                        emit_imul_rr(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pr, err);
                    } else if (rax_vreg == (int32_t)rhs) {
                        emit_imul_rr(buf, pos, stride_bytes, (uint8_t)pd, 0, err);
                    } else {
                        emit_imul_rm_rbp(buf, pos, stride_bytes, (uint8_t)pd, ra.spill_disp(rhs), err);
                    }
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else if (pd >= 0 && pl >= 0 && ((pr >= 0 && pd != pr) || pr < 0)) {
                    emit_mov_rr(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pl, err);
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
                    int8_t pr2 = ra.phys(rhs);
                    if (pr2 >= 0) {
                        emit_imul_rr(buf, pos, stride_bytes, 0, (uint8_t)pr2, err);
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
        case 44: // DivU
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            ra_emit_load(ra, buf, pos, stride_bytes, 1, in.rhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x31, err); emit_u8(buf, pos, stride_bytes, 0xD2, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0xF7, err); emit_u8(buf, pos, stride_bytes, 0xF1, err);
            ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
            break;
        case 45: // RemU
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            ra_emit_load(ra, buf, pos, stride_bytes, 1, in.rhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x31, err); emit_u8(buf, pos, stride_bytes, 0xD2, err);
            emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0xF7, err); emit_u8(buf, pos, stride_bytes, 0xF1, err);
            rax_vreg = -1;
            ra_emit_store(ra, buf, pos, stride_bytes, in.dst, 2, err);
            break;
        case 50: // Fence (mfence)
            emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0xAE, err); emit_u8(buf, pos, stride_bytes, 0xF0, err);
            rax_vreg = -1;
            break;
        case 11: case 12: case 40: { // Shl, Shr, ShrU
            uint8_t ext = (in.op == 11) ? 0xE0 : (in.op == 40) ? 0xE8 : 0xF8;
            int8_t pd = ra.phys(in.dst);
            int8_t pl = ra.phys(in.lhs);
            if (use_imm) {
                if (in.dst == in.lhs && pd >= 0) {
                    emit_shift_imm(buf, pos, stride_bytes, (uint8_t)pd, ext, (uint8_t)imm_val, err);
                    if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
                } else if (pd >= 0 && pl >= 0) {
                    emit_mov_rr(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pl, err);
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
        case 14: case 15: case 16: case 17: case 18: case 19:
        case 46: case 47: case 48: case 49: {
            uint8_t setcc = (in.op == 14) ? 0x94 : (in.op == 15) ? 0x95 : (in.op == 16) ? 0x9C :
                            (in.op == 17) ? 0x9E : (in.op == 18) ? 0x9F : (in.op == 19) ? 0x9D :
                            (in.op == 46) ? 0x92 : (in.op == 47) ? 0x96 : (in.op == 48) ? 0x97 : 0x93;
            int8_t pl = ra.phys(in.lhs);
            bool is_eq_ne_zero = use_imm && imm_val == 0 && (in.op == 14 || in.op == 15);
            bool is_signed_zero = use_imm && imm_val == 0 && (in.op >= 14 && in.op <= 19);
            if (is_eq_ne_zero && prev_flags_nz == (int32_t)in.lhs) {
                // ZF already reflects in.lhs == 0!
            } else if (is_signed_zero && pl >= 0) {
                emit_alu_rr(buf, pos, stride_bytes, 0x85, (uint8_t)pl, (uint8_t)pl, err);
            } else if (use_imm) {
                if (pl >= 0) {
                    emit_alu_imm(buf, pos, stride_bytes, (uint8_t)pl, 7, (int32_t)imm_val, err);
                } else {
                    ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                    if (is_signed_zero) {
                        emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x85, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
                    } else {
                        emit_alu_imm(buf, pos, stride_bytes, 0, 7, (int32_t)imm_val, err);
                    }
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
                    uint32_t lbl = (uint32_t)nxt.imm;
                    if (lbl < 64u && ((label_seen_mask >> lbl) & 1ull)) {
                        uint32_t lpos = (LOC_STRIDE == 1u)
                            ? (uint32_t)sc.cg.label_pos[lbl]
                            : tbl_ptr[lbl * LOC_STRIDE];
                        int64_t rel = (int64_t)lpos - (int64_t)(pos + 2u);
                        if (rel >= -128 && rel <= 127) {
                            emit_u8(buf, pos, stride_bytes, (uint8_t)(inv_jcc - 0x10), err);
                            emit_u8(buf, pos, stride_bytes, (uint8_t)(int8_t)rel, err);
                            k += 2;
                            continue;
                        }
                    }
                    if (can_short_fwd_x86(insts, fn.inst_offset, fn.inst_count, k + 1u, lbl)) {
                        emit_u8(buf, pos, stride_bytes, (uint8_t)(inv_jcc - 0x10), err);
                        if (n_fix < 128) { sc.cg.fix_patch[n_fix] = (OffsetT)pos; sc.cg.fix_lbl[n_fix] = (uint8_t)(lbl | 0x80u); n_fix++; } else err = 5;
                        emit_u8(buf, pos, stride_bytes, 0, err);
                        k += 2;
                        continue;
                    }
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
                label_seen_mask |= (1ull << (uint32_t)in.imm);
            } else err = 4;
            rax_vreg = -1;
            break;
        case 21: { // Jmp
            uint32_t lbl = (uint32_t)in.imm;
            if (lbl < 64u && ((label_seen_mask >> lbl) & 1ull)) {
                uint32_t lpos = (LOC_STRIDE == 1u)
                    ? (uint32_t)sc.cg.label_pos[lbl]
                    : tbl_ptr[lbl * LOC_STRIDE];
                int64_t rel = (int64_t)lpos - (int64_t)(pos + 2u);
                if (rel >= -128 && rel <= 127) {
                    emit_u8(buf, pos, stride_bytes, 0xEB, err);
                    emit_u8(buf, pos, stride_bytes, (uint8_t)(int8_t)rel, err);
                    rax_vreg = -1;
                    break;
                }
            }
            if (can_short_fwd_x86(insts, fn.inst_offset, fn.inst_count, k, lbl)) {
                emit_u8(buf, pos, stride_bytes, 0xEB, err);
                if (n_fix < 128) { sc.cg.fix_patch[n_fix] = (OffsetT)pos; sc.cg.fix_lbl[n_fix] = (uint8_t)(lbl | 0x80u); n_fix++; } else err = 5;
                emit_u8(buf, pos, stride_bytes, 0, err);
                rax_vreg = -1;
                break;
            }
            emit_u8(buf, pos, stride_bytes, 0xE9, err);
            if (n_fix < 128) { sc.cg.fix_patch[n_fix] = (OffsetT)pos; sc.cg.fix_lbl[n_fix] = (uint8_t)in.imm; n_fix++; } else err = 5;
            emit_i32(buf, pos, stride_bytes, 0, err);
            rax_vreg = -1;
            break;
        }
        case 22: { // BrIfZero
            int8_t pl = ra.phys(in.lhs);
            if (prev_flags_nz == (int32_t)in.lhs) {
                // ZF already set!
            } else if (pl >= 0) {
                emit_alu_rr(buf, pos, stride_bytes, 0x85, (uint8_t)pl, (uint8_t)pl, err);
            } else {
                ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x85, err); emit_u8(buf, pos, stride_bytes, 0xC0, err);
            }
            uint32_t lbl = (uint32_t)in.imm;
            if (lbl < 64u && ((label_seen_mask >> lbl) & 1ull)) {
                uint32_t lpos = (LOC_STRIDE == 1u)
                    ? (uint32_t)sc.cg.label_pos[lbl]
                    : tbl_ptr[lbl * LOC_STRIDE];
                int64_t rel = (int64_t)lpos - (int64_t)(pos + 2u);
                if (rel >= -128 && rel <= 127) {
                    emit_u8(buf, pos, stride_bytes, 0x74, err);
                    emit_u8(buf, pos, stride_bytes, (uint8_t)(int8_t)rel, err);
                    break;
                }
            }
            if (can_short_fwd_x86(insts, fn.inst_offset, fn.inst_count, k, lbl)) {
                emit_u8(buf, pos, stride_bytes, 0x74, err);
                if (n_fix < 128) { sc.cg.fix_patch[n_fix] = (OffsetT)pos; sc.cg.fix_lbl[n_fix] = (uint8_t)(lbl | 0x80u); n_fix++; } else err = 5;
                emit_u8(buf, pos, stride_bytes, 0, err);
                break;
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
            if (!omit_fp) {
                emit_u8(buf, pos, stride_bytes, 0x5D, err);
            }
            emit_u8(buf, pos, stride_bytes, 0xC3, err);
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
        case 27: { // Load64 (dst, lhs=base_ptr_reg, rhs=index_reg)
            int8_t pd = ra.phys(in.dst);
            int8_t pb = ra.phys(in.lhs);
            int8_t pi = ra.phys(in.rhs);
            if (pd >= 0 && pb >= 0 && pi >= 0) {
                emit_mem64_sib8(buf, pos, stride_bytes, 0x8B, (uint8_t)pd, (uint8_t)pb, (uint8_t)pi, err);
                if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
            } else {
                ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                ra_emit_load(ra, buf, pos, stride_bytes, 1, in.rhs, rax_vreg, err);
                emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x8B, err); emit_u8(buf, pos, stride_bytes, 0x04, err); emit_u8(buf, pos, stride_bytes, 0xC8, err);
                ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
            }
            break;
        }
        case 28: { // Store64 (dst=val_reg, lhs=base_ptr_reg, rhs=index_reg)
            int8_t pv = ra.phys(in.dst);
            int8_t pb = ra.phys(in.lhs);
            int8_t pi = ra.phys(in.rhs);
            if (pv >= 0 && pb >= 0 && pi >= 0) {
                emit_mem64_sib8(buf, pos, stride_bytes, 0x89, (uint8_t)pv, (uint8_t)pb, (uint8_t)pi, err);
            } else {
                ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                ra_emit_load(ra, buf, pos, stride_bytes, 1, in.rhs, rax_vreg, err);
                emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x8D, err); emit_u8(buf, pos, stride_bytes, 0x04, err); emit_u8(buf, pos, stride_bytes, 0xC8, err);
                rax_vreg = -1;
                ra_emit_load(ra, buf, pos, stride_bytes, 1, in.dst, rax_vreg, err);
                emit_u8(buf, pos, stride_bytes, 0x48, err); emit_u8(buf, pos, stride_bytes, 0x89, err); emit_u8(buf, pos, stride_bytes, 0x08, err);
            }
            break;
        }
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
        case 42: // Load16 (dst, lhs=ptr)
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x0F, err); emit_u8(buf, pos, stride_bytes, 0xB7, err); emit_u8(buf, pos, stride_bytes, 0x00, err);
            ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
            break;
        case 43: // Store16 (lhs=ptr, rhs=val)
            ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
            ra_emit_load(ra, buf, pos, stride_bytes, 1, in.rhs, rax_vreg, err);
            emit_u8(buf, pos, stride_bytes, 0x66, err); emit_u8(buf, pos, stride_bytes, 0x89, err); emit_u8(buf, pos, stride_bytes, 0x08, err);
            break;
        case 41: { // Rotr32 (dst, lhs, imm=shift)
            uint8_t sh = (uint8_t)in.imm & 31u;
            int8_t pd = ra.phys(in.dst);
            int8_t pl = ra.phys(in.lhs);
            if (pd >= 0 && pl >= 0) {
                emit_mov32_rr(buf, pos, stride_bytes, (uint8_t)pd, (uint8_t)pl, err);
                emit_ror32_imm(buf, pos, stride_bytes, (uint8_t)pd, sh, err);
                if (rax_vreg == (int32_t)in.dst) rax_vreg = -1;
            } else {
                ra_emit_load(ra, buf, pos, stride_bytes, 0, in.lhs, rax_vreg, err);
                emit_ror32_imm(buf, pos, stride_bytes, 0, sh, err);
                ra_emit_store_rax_or_elide(ra, buf, pos, stride_bytes, insts, fn.inst_offset, fn.inst_count, k, in.dst, rax_vreg, err);
            }
            break;
        }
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
            uint8_t raw_lbl = sc.cg.fix_lbl[f];
            bool is_rel8 = (raw_lbl & 0x80u) != 0u;
            uint32_t lbl = (uint32_t)(raw_lbl & 0x7Fu);
            uint32_t lpos = (LOC_STRIDE == 1u)
                ? (uint32_t)sc.cg.label_pos[lbl]
                : tbl_ptr[lbl * LOC_STRIDE];
            if (is_rel8) {
                int64_t rel = (int64_t)lpos - (int64_t)(p + 1u);
                if (rel < -128 || rel > 127) { err = 5; break; }
                buf[p] = (uint8_t)(int8_t)rel;
            } else {
                int32_t rel = (int32_t)lpos - (int32_t)(p + 4);
                uint32_t u = (uint32_t)rel;
                buf[p + 0] = (uint8_t)(u & 0xFF);
                buf[p + 1] = (uint8_t)((u >> 8) & 0xFF);
                buf[p + 2] = (uint8_t)((u >> 16) & 0xFF);
                buf[p + 3] = (uint8_t)((u >> 24) & 0xFF);
            }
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
    uint64_t is_u32_max_mask = 0ull;

    // Pass 1: Intra-basic-block copy propagation, constant folding, algebraic identities
    for (uint32_t k = 0u; k < count; ++k) {
        GpuMirInst in = fi[k];
        uint16_t op = in.op;
        if (op == 0u) continue; // Nop

        if (op == 20u || op == 21u) { // Label, Jmp
            has_const_mask = 0ull;
            has_copy_mask = 0ull;
            is_u32_max_mask = 0ull;
            continue;
        }

        // Copy-propagate read operands
        if (op == 2u || op == 13u || op == 22u || op == 23u || op == 25u
            || op == 29u || op == 31u || op == 37u || op == 38u || op == 41u || op == 42u) {
            if (in.lhs < 64u && ((has_copy_mask >> in.lhs) & 1ull)) {
                in.lhs = (uint16_t)copy_base[(uint32_t)in.lhs * STRIDE];
            }
        } else if ((op >= 3u && op <= 12u) || (op >= 14u && op <= 19u)
            || op == 27u || op == 30u || op == 32u || op == 43u
            || (op >= 33u && op <= 36u) || op == 39u || op == 40u
            || (op >= 44u && op <= 49u)) {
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

        // Fold constant BrIfZero -> Jmp or Nop
        if (op == 22u && in.lhs < 64u && (((has_const_mask >> in.lhs) & 1ull) != 0ull)) {
            int64_t cond = (int64_t)cval_base[(uint32_t)in.lhs * STRIDE];
            has_const_mask = 0ull;
            has_copy_mask = 0ull;
            is_u32_max_mask = 0ull;
            if (cond == 0LL) {
                in.op = 21u; in.dst = 0u; in.lhs = 0u; in.rhs = 0u;
            } else {
                in.op = 0u; in.dst = 0u; in.lhs = 0u; in.rhs = 0u; in.imm = 0LL;
            }
            fi[k] = in;
            continue;
        }

        // Block barriers that read operands before resetting state
        if (op == 22u || op == 23u || op == 26u || op == 28u || op == 30u || op == 32u || op == 43u || op == 50u) {
            has_const_mask = 0ull;
            has_copy_mask = 0ull;
            is_u32_max_mask = 0ull;
            fi[k] = in;
            continue;
        }
        if (op == 25u) { // Arg
            fi[k] = in;
            continue;
        }
        if (op == 24u || op == 27u || op == 29u || op == 31u || op == 42u) { // Param, Load*
            opt_invalidate_reg(in.dst, has_const_mask, has_copy_mask, copy_base, STRIDE);
            if (in.dst < 64u) is_u32_max_mask &= ~(1ull << in.dst);
            fi[k] = in;
            continue;
        }

        bool has_l_u32max = (in.lhs < 64u) && (((is_u32_max_mask >> in.lhs) & 1ull) != 0ull);
        bool has_r_u32max = (in.rhs < 64u) && (((is_u32_max_mask >> in.rhs) & 1ull) != 0ull);
        bool has_l = has_l_u32max || ((in.lhs < 64u) && (((has_const_mask >> in.lhs) & 1ull) != 0ull));
        bool has_r = has_r_u32max || ((in.rhs < 64u) && (((has_const_mask >> in.rhs) & 1ull) != 0ull));
        int64_t cl = has_l_u32max ? 0xFFFFFFFFLL : (has_l ? (int64_t)cval_base[(uint32_t)in.lhs * STRIDE] : 0LL);
        int64_t cr = has_r_u32max ? 0xFFFFFFFFLL : (has_r ? (int64_t)cval_base[(uint32_t)in.rhs * STRIDE] : 0LL);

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
        case 44u: // DivU
            if (has_l && has_r && cr != 0LL) {
                folded = true;
                fval = (int64_t)((uint64_t)cl / (uint64_t)cr);
            } else if (has_r && cr == 1LL) {
                simplified_copy = true;
                copy_src = in.lhs;
            }
            break;
        case 45u: // RemU
            if (has_l && has_r && cr != 0LL) {
                folded = true;
                fval = (int64_t)((uint64_t)cl % (uint64_t)cr);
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
        case 40u: // ShrU (logical right shift)
            if (has_l && has_r) {
                uint32_t sh = (uint32_t)cr & 63u;
                folded = true;
                fval = (int64_t)((uint64_t)cl >> sh);
            } else if (has_r && (cr & 63LL) == 0LL) {
                simplified_copy = true;
                copy_src = in.lhs;
            } else if (has_l && cl == 0LL) {
                folded = true;
                fval = 0LL;
            }
            break;
        case 41u: // Rotr32
            if (has_l) {
                uint32_t v = (uint32_t)(uint64_t)cl;
                uint32_t sh = (uint32_t)in.imm & 31u;
                uint32_t rot = (sh == 0u) ? v : ((v >> sh) | (v << (32u - sh)));
                folded = true;
                fval = (int64_t)(uint64_t)rot;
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
        case 46u: case 47u: case 48u: case 49u: // CmpLtU..CmpGeU
            if (has_l && has_r) {
                uint64_t ul = (uint64_t)cl, ur = (uint64_t)cr;
                bool cond = (op == 46u) ? (ul < ur)
                    : (op == 47u) ? (ul <= ur)
                    : (op == 48u) ? (ul > ur)
                    : (ul >= ur);
                folded = true;
                fval = cond ? 1LL : 0LL;
            }
            break;
        default:
            break;
        }

        if (folded) {
            opt_invalidate_reg(in.dst, has_const_mask, has_copy_mask, copy_base, STRIDE);
            if (in.dst < 64u) {
                is_u32_max_mask &= ~(1ull << in.dst);
                if (fval == 0xFFFFFFFFLL) {
                    is_u32_max_mask |= (1ull << in.dst);
                } else if (fval >= -2147483648LL && fval <= 2147483647LL) {
                    has_const_mask |= (1ull << in.dst);
                    cval_base[(uint32_t)in.dst * STRIDE] = (int32_t)fval;
                }
            }
            in.op = 1u; in.lhs = 0u; in.rhs = 0u; in.imm = fval;
            fi[k] = in;
        } else if (simplified_copy) {
            if (in.dst == copy_src) {
                in.op = 0u; in.dst = 0u; in.lhs = 0u; in.rhs = 0u; in.imm = 0LL;
                fi[k] = in;
            } else {
                opt_invalidate_reg(in.dst, has_const_mask, has_copy_mask, copy_base, STRIDE);
                if (in.dst < 64u) {
                    is_u32_max_mask &= ~(1ull << in.dst);
                    if (copy_src < 64u) {
                        has_copy_mask |= (1ull << in.dst);
                        copy_base[(uint32_t)in.dst * STRIDE] = (uint8_t)copy_src;
                    }
                }
                in.op = 2u; in.lhs = copy_src; in.rhs = 0u; in.imm = 0LL;
                fi[k] = in;
            }
        } else {
            opt_invalidate_reg(in.dst, has_const_mask, has_copy_mask, copy_base, STRIDE);
            if (in.dst < 64u) is_u32_max_mask &= ~(1ull << in.dst);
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
                || op == 29u || op == 31u || op == 37u || op == 38u || op == 41u || op == 42u) {
                if (in.lhs < 64u) used_mask |= (1ull << in.lhs);
            } else if ((op >= 3u && op <= 12u) || (op >= 14u && op <= 19u)
                || op == 27u || op == 30u || op == 32u || op == 43u
                || (op >= 33u && op <= 36u) || op == 39u || op == 40u
                || (op >= 44u && op <= 49u)) {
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
                || (op >= 33u && op <= 41u)
                || (op >= 46u && op <= 49u));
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


// ============================================================================
// Phase 3c: Parallel MCU Codegen — RISC-V RV32IMAC (1 thread / fn)
// Byte-for-byte mirror of crates/gpurustc-codegen/src/riscv32.rs (CUDA + HIP).
// ============================================================================
static __device__ __forceinline__ bool rv_is_rvc(uint8_t r) {
    return r >= 8u && r <= 15u;
}

static __device__ __forceinline__ void emit_u16_le(uint8_t *buf, uint32_t &pos, uint32_t cap, uint16_t v, uint32_t &err) {
    emit_u8(buf, pos, cap, (uint8_t)(v & 0xFFu), err);
    emit_u8(buf, pos, cap, (uint8_t)((v >> 8) & 0xFFu), err);
}

static __device__ __forceinline__ void emit_u32_le(uint8_t *buf, uint32_t &pos, uint32_t cap, uint32_t v, uint32_t &err) {
    emit_u8(buf, pos, cap, (uint8_t)(v & 0xFFu), err);
    emit_u8(buf, pos, cap, (uint8_t)((v >> 8) & 0xFFu), err);
    emit_u8(buf, pos, cap, (uint8_t)((v >> 16) & 0xFFu), err);
    emit_u8(buf, pos, cap, (uint8_t)((v >> 24) & 0xFFu), err);
}

static __device__ __forceinline__ bool mcu_unsupported_64bit(const GpuMirInst &in) {
    if (in.op == 27u || in.op == 28u || (in.op >= 33u && in.op <= 39u)) return true;
    if (in.op == 1u && (in.imm < -2147483648LL || in.imm > 4294967295LL)) return true;
    return false;
}

static __device__ __forceinline__ bool mcu_op_writes_dst(uint16_t op) {
    switch (op) {
    case 0u: case 20u: case 21u: case 22u: case 23u:
    case 25u: case 28u: case 30u: case 32u: case 43u: case 50u:
    case 52u: case 61u:
        return false;
    default:
        return true;
    }
}

static __device__ __forceinline__ bool mcu_func_unsupported_64bit(const GpuMirInst *insts, uint32_t off, uint32_t cnt) {
    uint8_t def_cnt[64];
    uint8_t single_tag[64]; // 0 = unknown/multi, 1 = shift 0..31, 2 = bad shift (<0 || >=32)
    uint8_t cval_tag[64];
    for (int r = 0; r < 64; ++r) { def_cnt[r] = 0u; single_tag[r] = 0u; cval_tag[r] = 0u; }
    for (uint32_t k = 0u; k < cnt; ++k) {
        GpuMirInst in = insts[off + k];
        if (mcu_unsupported_64bit(in)) return true;
        if (mcu_op_writes_dst(in.op) && in.dst < 64u) {
            uint8_t d = (uint8_t)in.dst;
            if (def_cnt[d] < 2u) def_cnt[d]++;
            if (def_cnt[d] == 1u && in.op == 1u) {
                single_tag[d] = (in.imm >= 0LL && in.imm < 32LL) ? 1u : 2u;
            } else {
                single_tag[d] = 0u;
            }
        }
    }
    for (uint32_t k = 0u; k < cnt; ++k) {
        GpuMirInst in = insts[off + k];
        if (in.op == 0u) continue;
        if (in.op == 20u || in.op == 21u || in.op == 22u || in.op == 23u || in.op == 26u || in.op == 52u || in.op == 61u) {
            for (int r = 0; r < 64; ++r) cval_tag[r] = 0u;
            continue;
        }
        if (in.op == 1u) {
            if (in.dst < 64u) cval_tag[in.dst] = (in.imm >= 0LL && in.imm < 32LL) ? 1u : 2u;
            continue;
        }
        if (in.op == 11u || in.op == 12u || in.op == 40u) {
            if (in.rhs < 64u) {
                uint8_t tag = (cval_tag[in.rhs] != 0u) ? cval_tag[in.rhs] : single_tag[in.rhs];
                if (tag == 2u) return true;
            }
        }
        if (mcu_op_writes_dst(in.op) && in.dst < 64u) {
            cval_tag[in.dst] = 0u;
        }
    }
    return false;
}

static __device__ __forceinline__ void rv_r(uint8_t *b, uint32_t &p, uint32_t c, uint32_t f7, uint8_t rs2, uint8_t rs1, uint32_t f3, uint8_t rd, uint32_t &e) {
    emit_u32_le(b, p, c, (f7 << 25) | (((uint32_t)rs2 & 31u) << 20) | (((uint32_t)rs1 & 31u) << 15) | (f3 << 12) | (((uint32_t)rd & 31u) << 7) | 0x33u, e);
}

static __device__ __forceinline__ void rv_i(uint8_t *b, uint32_t &p, uint32_t c, uint32_t op, uint32_t f3, uint8_t rd, uint8_t rs1, int32_t imm, uint32_t &e) {
    emit_u32_le(b, p, c, (((uint32_t)imm & 0xFFFu) << 20) | (((uint32_t)rs1 & 31u) << 15) | (f3 << 12) | (((uint32_t)rd & 31u) << 7) | op, e);
}

static __device__ __forceinline__ void rv_s(uint8_t *b, uint32_t &p, uint32_t c, uint32_t f3, uint8_t rs1, uint8_t rs2, int32_t imm, uint32_t &e) {
    uint32_t u = (uint32_t)imm;
    emit_u32_le(b, p, c, (((u >> 5) & 0x7Fu) << 25) | (((uint32_t)rs2 & 31u) << 20) | (((uint32_t)rs1 & 31u) << 15) | (f3 << 12) | ((u & 0x1Fu) << 7) | 0x23u, e);
}

static __device__ __forceinline__ void rv_lui(uint8_t *b, uint32_t &p, uint32_t c, uint8_t rd, uint32_t imm20, uint32_t &e) {
    if (rd != 0u && rd != 2u && ((imm20 >= 1u && imm20 <= 31u) || (imm20 >= 0xFFFE0u && imm20 <= 0xFFFFFu))) {
        uint32_t nz = imm20 & 0x3Fu;
        emit_u16_le(b, p, c, (uint16_t)(0x6001u | (((nz >> 5) & 1u) << 12) | ((uint16_t)rd << 7) | ((nz & 0x1Fu) << 2)), e);
        return;
    }
    emit_u32_le(b, p, c, (imm20 << 12) | (((uint32_t)rd & 31u) << 7) | 0x37u, e);
}

static __device__ __forceinline__ uint32_t rv_enc_b(uint32_t f3, uint8_t rs1, uint8_t rs2, int32_t imm) {
    uint32_t u = (uint32_t)imm;
    return (((u >> 12) & 1u) << 31) | (((u >> 5) & 0x3Fu) << 25) | (((uint32_t)rs2 & 31u) << 20) | (((uint32_t)rs1 & 31u) << 15) | (f3 << 12) | (((u >> 1) & 0xFu) << 8) | (((u >> 11) & 1u) << 7) | 0x63u;
}

static __device__ __forceinline__ uint32_t rv_enc_j(uint8_t rd, int32_t imm) {
    uint32_t u = (uint32_t)imm;
    return (((u >> 20) & 1u) << 31) | (((u >> 1) & 0x3FFu) << 21) | (((u >> 11) & 1u) << 20) | (((u >> 12) & 0xFFu) << 12) | (((uint32_t)rd & 31u) << 7) | 0x6Fu;
}

static __device__ __forceinline__ uint16_t rv_enc_c_j(int32_t imm) {
    uint32_t u = (uint32_t)imm;
    return (uint16_t)(0xA001u
        | (((u >> 11) & 1u) << 12)
        | (((u >> 4) & 1u) << 11)
        | (((u >> 8) & 3u) << 9)
        | (((u >> 10) & 1u) << 8)
        | (((u >> 6) & 1u) << 7)
        | (((u >> 7) & 1u) << 6)
        | (((u >> 1) & 7u) << 3)
        | (((u >> 5) & 1u) << 2));
}

static __device__ __forceinline__ uint16_t rv_enc_c_b(bool is_bnez, uint8_t rs1, int32_t imm) {
    uint32_t u = (uint32_t)imm;
    uint16_t base = is_bnez ? 0xE001u : 0xC001u;
    return (uint16_t)(base
        | (((u >> 8) & 1u) << 12)
        | (((u >> 3) & 3u) << 10)
        | (((uint16_t)(rs1 - 8u)) << 7)
        | (((u >> 6) & 3u) << 5)
        | (((u >> 1) & 3u) << 3)
        | (((u >> 5) & 1u) << 2));
}

static __device__ __forceinline__ void rv_mv(uint8_t *b, uint32_t &p, uint32_t c, uint8_t rd, uint8_t rs, uint32_t &e) {
    if (rd == rs) return;
    if (rd != 0u && rs != 0u) emit_u16_le(b, p, c, (uint16_t)(0x8002u | ((uint16_t)rd << 7) | ((uint16_t)rs << 2)), e);
    else rv_i(b, p, c, 0x13u, 0u, rd, rs, 0, e);
}

static __device__ __forceinline__ void rv_li32(uint8_t *b, uint32_t &p, uint32_t c, uint8_t rd, uint32_t val, uint32_t &e) {
    int32_t s = (int32_t)val;
    if (s >= -32 && s <= 31 && rd != 0u) {
        uint8_t u = (uint8_t)(int8_t)s;
        emit_u16_le(b, p, c, (uint16_t)(0x4001u | (((uint16_t)(u >> 5) & 1u) << 12) | ((uint16_t)rd << 7) | (((uint16_t)(u & 0x1Fu)) << 2)), e);
        return;
    }
    if (s >= -2048 && s <= 2047) {
        rv_i(b, p, c, 0x13u, 0u, rd, 0u, s, e);
        return;
    }
    uint32_t hi = (val + 0x800u) >> 12;
    int32_t lo = s - (int32_t)(hi << 12);
    rv_lui(b, p, c, rd, hi, e);
    if (lo != 0) rv_i(b, p, c, 0x13u, 0u, rd, rd, lo, e);
}

static __device__ __forceinline__ void rv_addi(uint8_t *b, uint32_t &p, uint32_t c, uint8_t rd, uint8_t rs1, int32_t imm, uint32_t &e) {
    if (imm == 0 && rd == rs1) return;
    if (rd == 2u && rs1 == 2u && imm != 0 && (imm & 15) == 0 && imm >= -512 && imm <= 496) {
        uint32_t u = (uint32_t)imm;
        emit_u16_le(b, p, c, (uint16_t)(0x6101u
            | (((u >> 9) & 1u) << 12)
            | (((u >> 4) & 1u) << 6)
            | (((u >> 6) & 1u) << 5)
            | (((u >> 7) & 3u) << 3)
            | (((u >> 5) & 1u) << 2)), e);
    } else if (rd == rs1 && rd != 0u && imm >= -32 && imm <= 31 && imm != 0) {
        uint8_t u = (uint8_t)(int8_t)imm;
        emit_u16_le(b, p, c, (uint16_t)(0x0001u | (((uint16_t)(u >> 5) & 1u) << 12) | ((uint16_t)rd << 7) | (((uint16_t)(u & 0x1Fu)) << 2)), e);
    } else if (imm >= -2048 && imm <= 2047) {
        rv_i(b, p, c, 0x13u, 0u, rd, rs1, imm, e);
    } else {
        rv_li32(b, p, c, 7u, (uint32_t)imm, e);
        rv_r(b, p, c, 0u, 7u, rs1, 0u, rd, e);
    }
}

static __device__ __forceinline__ void rv_add_rr(uint8_t *b, uint32_t &p, uint32_t c, uint8_t rd, uint8_t rs1, uint8_t rs2, uint32_t &e) {
    if (rd == rs1 && rd != 0u && rs2 != 0u) emit_u16_le(b, p, c, (uint16_t)(0x9002u | ((uint16_t)rd << 7) | ((uint16_t)rs2 << 2)), e);
    else if (rd == rs2 && rd != 0u && rs1 != 0u) emit_u16_le(b, p, c, (uint16_t)(0x9002u | ((uint16_t)rd << 7) | ((uint16_t)rs1 << 2)), e);
    else rv_r(b, p, c, 0u, rs2, rs1, 0u, rd, e);
}

static __device__ __forceinline__ void rv_rvc_alu_or_r(uint8_t *b, uint32_t &p, uint32_t c, uint32_t f7, uint32_t f3, uint16_t subop, bool comm, uint8_t rd, uint8_t rs1, uint8_t rs2, uint32_t &e) {
    if (rv_is_rvc(rd) && rd == rs1 && rv_is_rvc(rs2)) {
        emit_u16_le(b, p, c, (uint16_t)(0x8C01u | (subop << 5) | (((uint16_t)(rd - 8u)) << 7) | (((uint16_t)(rs2 - 8u)) << 2)), e);
    } else if (comm && rv_is_rvc(rd) && rd == rs2 && rv_is_rvc(rs1)) {
        emit_u16_le(b, p, c, (uint16_t)(0x8C01u | (subop << 5) | (((uint16_t)(rd - 8u)) << 7) | (((uint16_t)(rs1 - 8u)) << 2)), e);
    } else {
        rv_r(b, p, c, f7, rs2, rs1, f3, rd, e);
    }
}

static __device__ __forceinline__ void rv_lw_sp(uint8_t *b, uint32_t &p, uint32_t c, uint8_t rd, int32_t disp, uint32_t &e) {
    if (rd != 0u && disp >= 0 && disp <= 252 && (disp & 3) == 0) {
        uint32_t u = (uint32_t)disp;
        emit_u16_le(b, p, c, (uint16_t)(0x4002u
            | (((u >> 5) & 1u) << 12)
            | ((uint16_t)rd << 7)
            | (((u >> 2) & 7u) << 4)
            | (((u >> 6) & 3u) << 2)), e);
    } else if (disp >= 0 && disp <= 2047) {
        rv_i(b, p, c, 0x03u, 2u, rd, 2u, disp, e);
    } else {
        rv_li32(b, p, c, 7u, (uint32_t)disp, e);
        rv_r(b, p, c, 0u, 7u, 2u, 0u, 7u, e);
        rv_i(b, p, c, 0x03u, 2u, rd, 7u, 0, e);
    }
}

static __device__ __forceinline__ void rv_sw_sp(uint8_t *b, uint32_t &p, uint32_t c, uint8_t rs2, int32_t disp, uint32_t &e) {
    if (disp >= 0 && disp <= 252 && (disp & 3) == 0) {
        uint32_t u = (uint32_t)disp;
        emit_u16_le(b, p, c, (uint16_t)(0xC002u
            | (((u >> 2) & 15u) << 9)
            | (((u >> 6) & 3u) << 7)
            | ((uint16_t)rs2 << 2)), e);
    } else if (disp >= 0 && disp <= 2047) {
        rv_s(b, p, c, 2u, 2u, rs2, disp, e);
    } else {
        rv_li32(b, p, c, 7u, (uint32_t)disp, e);
        rv_r(b, p, c, 0u, 7u, 2u, 0u, 7u, e);
        rv_s(b, p, c, 2u, 7u, rs2, 0, e);
    }
}

static __device__ __forceinline__ bool rv_foldable_const(const GpuMirInst *insts, uint32_t off, uint32_t cnt, uint32_t k, const uint16_t *uses) {
    if (k + 1u >= cnt) return false;
    GpuMirInst cur = insts[off + k];
    if (cur.op != 1u || cur.dst >= 64u || uses[cur.dst] != 2u) return false;
    GpuMirInst nxt = insts[off + k + 1u];
    if (nxt.rhs != cur.dst || nxt.lhs == cur.dst) return false;
    switch (nxt.op) {
    case 3u: case 9u: case 10u: return cur.imm >= -2048LL && cur.imm <= 2047LL;
    case 8u: return (cur.imm >= -2048LL && cur.imm <= 2047LL) || cur.imm == 0xFFFFLL;
    case 4u: return cur.imm >= -2047LL && cur.imm <= 2048LL;
    case 11u: case 12u: case 40u: return cur.imm >= 0LL && cur.imm <= 31LL;
    case 14u: case 15u: case 16u: case 17u: case 18u: case 19u:
    case 46u: case 47u: case 48u: case 49u: return cur.imm == 0LL;
    default: return false;
    }
}

static __device__ __forceinline__ bool mcu_is_fused_cmp_br(const GpuMirInst *insts, uint32_t off, uint32_t cnt, uint32_t k, const uint16_t *uses) {
    if (k + 1u >= cnt) return false;
    GpuMirInst cur = insts[off + k];
    bool is_cmp = (cur.op >= 14u && cur.op <= 19u) || (cur.op >= 46u && cur.op <= 49u);
    if (!is_cmp || cur.dst >= 64u || uses[cur.dst] != 2u) return false;
    GpuMirInst nxt = insts[off + k + 1u];
    return nxt.op == 22u && nxt.lhs == cur.dst;
}

__global__ GPURUSTC_LAUNCH_BOUNDS_64 void k_mir_to_riscv32(
    const GpuMirFunc *funcs,
    const GpuMirInst *insts,
    uint32_t num_funcs,
    uint32_t abi,
    uint32_t stride_bytes,
    uint8_t *code_out,
    GpuCodegenMeta *meta_out
) {
    (void)abi;
    uint32_t fid = blockIdx.x * blockDim.x + threadIdx.x;
    if (fid >= num_funcs) return;

    GpuMirFunc fn = funcs[fid];
    uint32_t base_off = fid * stride_bytes;
    uint8_t *buf = code_out + base_off;
    uint32_t pos = 0u;
    uint32_t err = 0u;

    if (mcu_func_unsupported_64bit(insts, fn.inst_offset, fn.inst_count)) {
        meta_out[fid].code_offset = base_off;
        meta_out[fid].code_len = 0u;
        meta_out[fid].status = 10u;
        meta_out[fid].reserved = 0u;
        return;
    }
    for (uint32_t k = 0u; k < fn.inst_count; ++k) {
        uint16_t op = insts[fn.inst_offset + k].op;
        if (op >= 53u && op <= 61u) {
            meta_out[fid].code_offset = base_off;
            meta_out[fid].code_len = 0u;
            meta_out[fid].status = 10u;
            meta_out[fid].reserved = 0u;
            return;
        }
    }

    uint16_t reg_uses[64];
    uint32_t reg_score[64];
    int8_t vreg_phys[64];
    int16_t vreg_spill[64];
    for (int r = 0; r < 64; ++r) { reg_uses[r] = 0u; reg_score[r] = 0u; vreg_phys[r] = -1; vreg_spill[r] = -1; }

    uint32_t label_idx[64];
    for (int l = 0; l < 64; ++l) label_idx[l] = 0xFFFFFFFFu;
    uint32_t loop_s[16], loop_e[16], n_loops = 0u;
    for (uint32_t k = 0u; k < fn.inst_count; ++k) {
        GpuMirInst in = insts[fn.inst_offset + k];
        if (in.op == 20u && in.imm >= 0 && in.imm < 64) label_idx[in.imm] = k;
        else if (in.op == 21u && in.imm >= 0 && in.imm < 64) {
            uint32_t li = label_idx[in.imm];
            if (li != 0xFFFFFFFFu && li < k && n_loops < 16u) { loop_s[n_loops] = li; loop_e[n_loops] = k; n_loops++; }
        }
    }

    bool has_call = false;
    bool has_param_4_7 = false;
    for (uint32_t k = 0u; k < fn.inst_count; ++k) {
        uint32_t w = 1u;
        for (uint32_t l = 0u; l < n_loops; ++l) if (k >= loop_s[l] && k <= loop_e[l] && w < 64u) w *= 8u;
        GpuMirInst in = insts[fn.inst_offset + k];
        auto bump = [&](uint16_t r) { if (r < 64u) { reg_uses[r]++; reg_score[r] += w; } };
        switch (in.op) {
        case 0u: case 20u: case 21u: case 50u: break;
        case 1u: bump(in.dst); break;
        case 2u: case 13u: case 29u: case 31u: case 41u: case 42u: bump(in.dst); bump(in.lhs); break;
        case 30u: case 32u: case 43u: bump(in.lhs); bump(in.rhs); break;
        case 3u: case 4u: case 5u: case 6u: case 7u: case 8u: case 9u: case 10u: case 11u: case 12u:
        case 14u: case 15u: case 16u: case 17u: case 18u: case 19u: case 40u:
        case 44u: case 45u: case 46u: case 47u: case 48u: case 49u: case 51u: case 62u:
            bump(in.dst); bump(in.lhs); bump(in.rhs); break;
        case 22u: case 23u: bump(in.lhs); break;
        case 52u: bump(in.lhs); bump(in.rhs); break;
        case 24u: if (in.imm >= 4) has_param_4_7 = true; bump(in.dst); break;
        case 25u: has_call = true; bump(in.lhs); break;
        case 26u: has_call = true; bump(in.dst); break;
        default: break;
        }
    }

    uint64_t skip_mask = 0ull;
    for (uint32_t k = 0u; k < fn.inst_count; ++k) {
        if (rv_foldable_const(insts, fn.inst_offset, fn.inst_count, k, reg_uses)
            || mcu_is_fused_cmp_br(insts, fn.inst_offset, fn.inst_count, k, reg_uses)) {
            skip_mask |= (1ull << insts[fn.inst_offset + k].dst);
        }
    }
    uint32_t used_vregs = 0u;
    for (int r = 0; r < 64; ++r) {
        if (reg_uses[r] > 0u && (((skip_mask >> r) & 1ull) == 0ull)) used_vregs++;
    }

    uint32_t phys_taken_mask = 0u;
    uint8_t saved[13];
    uint32_t n_saved = 0u;
    if (has_call) saved[n_saved++] = 1u; // ra

    bool leaf_rvc_mode = !has_call && used_vregs <= 12u && fn.reg_count <= 64u;
    if (leaf_rvc_mode) {
        for (uint32_t k = 0u; k < fn.inst_count; ++k) {
            GpuMirInst in = insts[fn.inst_offset + k];
            if (in.op == 20u || in.op == 21u || in.op == 22u || in.op == 26u) break;
            if (in.op == 24u && in.imm >= 0 && in.imm <= 7) {
                uint16_t d = in.dst;
                uint32_t p = 10u + (uint32_t)in.imm;
                if (d < 64u && vreg_phys[d] == -1 && (((phys_taken_mask >> p) & 1u) == 0u)) {
                    vreg_phys[d] = (int8_t)p;
                    phys_taken_mask |= (1u << p);
                }
            }
        }
    }

    uint8_t pool[24];
    uint32_t plen = 0u;
    if (leaf_rvc_mode) {
        pool[plen++]=10; pool[plen++]=11; pool[plen++]=12; pool[plen++]=13;
        pool[plen++]=14; pool[plen++]=15; pool[plen++]=16; pool[plen++]=17;
        pool[plen++]=28; pool[plen++]=29; pool[plen++]=30; pool[plen++]=31;
    } else if (!has_call) {
        pool[plen++]=28; pool[plen++]=29; pool[plen++]=30; pool[plen++]=31;
        if (!has_param_4_7) {
            pool[plen++]=14; pool[plen++]=15; pool[plen++]=16; pool[plen++]=17;
        }
    }
    pool[plen++]=8; pool[plen++]=9; pool[plen++]=18; pool[plen++]=19;
    pool[plen++]=20; pool[plen++]=21; pool[plen++]=22; pool[plen++]=23;
    pool[plen++]=24; pool[plen++]=25; pool[plen++]=26; pool[plen++]=27;

    for (uint32_t s = 0u; s < plen; ++s) {
        uint8_t ph = pool[s];
        if ((phys_taken_mask >> ph) & 1u) continue;
        int best_r = 64;
        uint32_t best_s = 0u;
        for (int r = 0; r < 64; ++r) {
            if (vreg_phys[r] == -1 && (((skip_mask >> r) & 1ull) == 0ull) && reg_score[r] > best_s) {
                best_s = reg_score[r]; best_r = r;
            }
        }
        if (best_r == 64) break;
        vreg_phys[best_r] = (int8_t)ph;
        phys_taken_mask |= (1u << ph);
        if (ph == 8u || ph == 9u || (ph >= 18u && ph <= 27u)) saved[n_saved++] = ph;
    }
    int32_t n_spills = 0;
    for (int r = 0; r < 64; ++r) {
        if (vreg_phys[r] == -1 && reg_uses[r] > 0u && (((skip_mask >> r) & 1ull) == 0ull)) {
            vreg_spill[r] = (int16_t)(n_spills++);
        }
    }
    int32_t extra_spills = (fn.reg_count > 64u) ? ((int32_t)fn.reg_count - 64) : 0;
    int32_t raw_b = ((int32_t)n_saved + n_spills + extra_spills) * 4;
    int32_t frame_sz = (raw_b == 0) ? 0 : ((raw_b + 15) & ~15);

    auto phys = [&](uint16_t r) -> int8_t { return (r < 64u) ? vreg_phys[r] : (int8_t)-1; };
    auto sdisp = [&](uint16_t r) -> int32_t { return ((r < 64u) ? (int32_t)vreg_spill[r] : (n_spills + ((int32_t)r - 64))) * 4; };
    auto load_into = [&](uint8_t dst, uint16_t vr) {
        int8_t ph = phys(vr);
        if (ph >= 0) rv_mv(buf, pos, stride_bytes, dst, (uint8_t)ph, err);
        else rv_lw_sp(buf, pos, stride_bytes, dst, sdisp(vr), err);
    };
    auto rread = [&](uint8_t sc, uint16_t vr) -> uint8_t {
        int8_t ph = phys(vr);
        if (ph >= 0) return (uint8_t)ph;
        rv_lw_sp(buf, pos, stride_bytes, sc, sdisp(vr), err);
        return sc;
    };
    auto store_from = [&](uint16_t vr, uint8_t sr) {
        int8_t ph = phys(vr);
        if (ph >= 0) rv_mv(buf, pos, stride_bytes, (uint8_t)ph, sr, err);
        else rv_sw_sp(buf, pos, stride_bytes, sr, sdisp(vr), err);
    };
    auto dreg = [&](uint16_t vr) -> uint8_t { int8_t ph = phys(vr); return (ph >= 0) ? (uint8_t)ph : 5u; };

    if (frame_sz > 0) {
        rv_addi(buf, pos, stride_bytes, 2u, 2u, -frame_sz, err);
        for (uint32_t i = 0u; i < n_saved; ++i) rv_sw_sp(buf, pos, stride_bytes, saved[i], frame_sz - (int32_t)((i + 1u) * 4u), err);
    }

    uint32_t rv_lbl_inst[64];
    for (int l = 0; l < 64; ++l) rv_lbl_inst[l] = 0xFFFFFFFFu;
    for (uint32_t pk = 0u; pk < fn.inst_count; ++pk) {
        GpuMirInst ii = insts[fn.inst_offset + pk];
        if (ii.op == 20u && ii.imm >= 0 && ii.imm < 64) rv_lbl_inst[ii.imm] = pk;
    }

    uint32_t lpos[64];
    for (int l = 0; l < 64; ++l) lpos[l] = 0u;
    uint64_t label_seen_mask = 0ull;
    uint32_t bf_pos[64], bf_lbl[64], bf_f3[64];
    uint8_t bf_r1[64], bf_r2[64];
    uint32_t n_bf = 0u;
    uint32_t jf_pos[64], jf_lbl[64];
    uint32_t n_jf = 0u;
    uint32_t cj_pos[64], cj_lbl[64];
    uint32_t n_cj = 0u;
    uint32_t cb_pos[64], cb_lbl[64];
    uint8_t cb_bnez[64], cb_rs1[64];
    uint32_t n_cb = 0u;
    bool has_fimm = false;
    int64_t fimm = 0LL;

    uint32_t k = 0u;
    while (k < fn.inst_count && !err) {
        GpuMirInst in = insts[fn.inst_offset + k];
        if (!has_fimm && rv_foldable_const(insts, fn.inst_offset, fn.inst_count, k, reg_uses)) {
            has_fimm = true; fimm = in.imm; k++; continue;
        }
        bool use_imm = has_fimm;
        int64_t imm_val = fimm;
        has_fimm = false;

        switch (in.op) {
        case 0u: break;
        case 50u: emit_u32_le(buf, pos, stride_bytes, 0x0330000Fu, err); break;
        case 24u:
            if (in.imm < 0 || in.imm > 7) { err = 3u; break; }
            store_from(in.dst, (uint8_t)(10 + (int)in.imm));
            break;
        case 25u:
            if (in.imm < 0 || in.imm > 7) { err = 3u; break; }
            load_into((uint8_t)(10 + (int)in.imm), in.lhs);
            break;
        case 26u: {
            if (in.imm < 0 || (uint64_t)in.imm >= (uint64_t)num_funcs) { err = 7u; break; }
            int32_t rel = (int32_t)((uint32_t)in.imm * stride_bytes) - (int32_t)(base_off + pos);
            emit_u32_le(buf, pos, stride_bytes, rv_enc_j(1u, rel), err);
            store_from(in.dst, 10u);
            break;
        }
        case 1u: {
            if (frame_sz == 0 && k + 1u < fn.inst_count) {
                GpuMirInst nxt = insts[fn.inst_offset + k + 1u];
                if (nxt.op == 23u && nxt.lhs == in.dst) {
                    rv_li32(buf, pos, stride_bytes, 10u, (uint32_t)in.imm, err);
                    emit_u16_le(buf, pos, stride_bytes, 0x8082u, err);
                    k += 2u;
                    continue;
                }
            }
            uint8_t d = dreg(in.dst);
            rv_li32(buf, pos, stride_bytes, d, (uint32_t)in.imm, err);
            if (phys(in.dst) < 0) rv_sw_sp(buf, pos, stride_bytes, d, sdisp(in.dst), err);
            break;
        }
        case 2u:
            if (frame_sz == 0 && k + 1u < fn.inst_count) {
                GpuMirInst nxt = insts[fn.inst_offset + k + 1u];
                if (nxt.op == 23u && nxt.lhs == in.dst) {
                    load_into(10u, in.lhs);
                    emit_u16_le(buf, pos, stride_bytes, 0x8082u, err);
                    k += 2u;
                    continue;
                }
            }
            if (in.dst != in.lhs) {
                int8_t pd = phys(in.dst);
                if (pd >= 0) load_into((uint8_t)pd, in.lhs);
                else { uint8_t s = rread(5u, in.lhs); rv_sw_sp(buf, pos, stride_bytes, s, sdisp(in.dst), err); }
            }
            break;
        case 3u: {
            uint8_t d = dreg(in.dst);
            uint8_t l = rread(5u, in.lhs);
            if (use_imm) rv_addi(buf, pos, stride_bytes, d, l, (int32_t)imm_val, err);
            else { uint8_t r = rread(6u, in.rhs); rv_add_rr(buf, pos, stride_bytes, d, l, r, err); }
            if (phys(in.dst) < 0) rv_sw_sp(buf, pos, stride_bytes, d, sdisp(in.dst), err);
            break;
        }
        case 4u: {
            uint8_t d = dreg(in.dst);
            uint8_t l = rread(5u, in.lhs);
            if (use_imm) rv_addi(buf, pos, stride_bytes, d, l, -(int32_t)imm_val, err);
            else { uint8_t r = rread(6u, in.rhs); rv_rvc_alu_or_r(buf, pos, stride_bytes, 0x20u, 0u, 0u, false, d, l, r, err); }
            if (phys(in.dst) < 0) rv_sw_sp(buf, pos, stride_bytes, d, sdisp(in.dst), err);
            break;
        }
        case 5u: case 6u: case 7u: case 44u: case 45u: {
            uint32_t f3 = (in.op == 5u) ? 0u : (in.op == 6u) ? 4u : (in.op == 44u) ? 5u : (in.op == 7u) ? 6u : 7u;
            uint8_t d = dreg(in.dst);
            uint8_t l = rread(5u, in.lhs);
            uint8_t r = rread(6u, in.rhs);
            rv_r(buf, pos, stride_bytes, 1u, r, l, f3, d, err);
            if (phys(in.dst) < 0) rv_sw_sp(buf, pos, stride_bytes, d, sdisp(in.dst), err);
            break;
        }
        case 8u: case 9u: case 10u: {
            uint32_t f3 = (in.op == 8u) ? 7u : (in.op == 9u) ? 6u : 4u;
            uint16_t subop = (in.op == 8u) ? 3u : (in.op == 9u) ? 2u : 1u;
            uint8_t d = dreg(in.dst);
            uint8_t l = rread(5u, in.lhs);
            if (use_imm) {
                int32_t iv = (int32_t)imm_val;
                if (in.op == 8u && imm_val == 0xFFFFLL) {
                    if (d == l && d != 0u) emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0x0002u | ((uint16_t)d << 7) | (16u << 2)), err);
                    else emit_u32_le(buf, pos, stride_bytes, (16u << 20) | (((uint32_t)l & 31u) << 15) | (1u << 12) | (((uint32_t)d & 31u) << 7) | 0x13u, err);
                    if (rv_is_rvc(d)) emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0x8001u | (((uint16_t)(d - 8u)) << 7) | (16u << 2)), err);
                    else emit_u32_le(buf, pos, stride_bytes, (16u << 20) | (((uint32_t)d & 31u) << 15) | (5u << 12) | (((uint32_t)d & 31u) << 7) | 0x13u, err);
                } else if (in.op == 8u && rv_is_rvc(d) && d == l && iv >= -32 && iv <= 31) {
                    uint8_t u = (uint8_t)(int8_t)iv;
                    emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0x8801u | (((uint16_t)(u >> 5) & 1u) << 12) | (((uint16_t)(d - 8u)) << 7) | (((uint16_t)(u & 0x1Fu)) << 2)), err);
                } else {
                    rv_i(buf, pos, stride_bytes, 0x13u, f3, d, l, iv, err);
                }
            } else {
                uint8_t r = rread(6u, in.rhs);
                rv_rvc_alu_or_r(buf, pos, stride_bytes, 0u, f3, subop, true, d, l, r, err);
            }
            if (phys(in.dst) < 0) rv_sw_sp(buf, pos, stride_bytes, d, sdisp(in.dst), err);
            break;
        }
        case 11u: case 12u: case 40u: {
            uint32_t f7 = (in.op == 12u) ? 0x20u : 0u;
            uint32_t f3 = (in.op == 11u) ? 1u : 5u;
            uint8_t d = dreg(in.dst);
            uint8_t l = rread(5u, in.lhs);
            if (use_imm) {
                uint32_t sh = (uint32_t)imm_val & 31u;
                if (sh == 0u) rv_mv(buf, pos, stride_bytes, d, l, err);
                else if (in.op == 11u && d == l && d != 0u) emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0x0002u | ((uint16_t)d << 7) | ((uint16_t)sh << 2)), err);
                else if (in.op == 40u && d == l && rv_is_rvc(d)) emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0x8001u | (((uint16_t)(d - 8u)) << 7) | ((uint16_t)sh << 2)), err);
                else if (in.op == 12u && d == l && rv_is_rvc(d)) emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0x8401u | (((uint16_t)(d - 8u)) << 7) | ((uint16_t)sh << 2)), err);
                else emit_u32_le(buf, pos, stride_bytes, (f7 << 25) | (sh << 20) | (((uint32_t)l & 31u) << 15) | (f3 << 12) | (((uint32_t)d & 31u) << 7) | 0x13u, err);
            } else {
                uint8_t r = rread(6u, in.rhs);
                rv_r(buf, pos, stride_bytes, f7, r, l, f3, d, err);
            }
            if (phys(in.dst) < 0) rv_sw_sp(buf, pos, stride_bytes, d, sdisp(in.dst), err);
            break;
        }
        case 41u: {
            uint32_t sh = (uint32_t)in.imm & 31u;
            uint8_t d = dreg(in.dst);
            uint8_t l = rread(5u, in.lhs);
            if (sh == 0u) rv_mv(buf, pos, stride_bytes, d, l, err);
            else if (d == l && rv_is_rvc(d)) {
                emit_u32_le(buf, pos, stride_bytes, (sh << 20) | ((uint32_t)d << 15) | (5u << 12) | (6u << 7) | 0x13u, err);
                emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0x0002u | ((uint16_t)d << 7) | ((uint16_t)(32u - sh) << 2)), err);
                rv_r(buf, pos, stride_bytes, 0u, 6u, d, 6u, d, err);
            } else {
                emit_u32_le(buf, pos, stride_bytes, (sh << 20) | ((uint32_t)l << 15) | (5u << 12) | (6u << 7) | 0x13u, err);
                emit_u32_le(buf, pos, stride_bytes, ((32u - sh) << 20) | ((uint32_t)l << 15) | (1u << 12) | (7u << 7) | 0x13u, err);
                rv_r(buf, pos, stride_bytes, 0u, 7u, 6u, 6u, d, err);
            }
            if (phys(in.dst) < 0) rv_sw_sp(buf, pos, stride_bytes, d, sdisp(in.dst), err);
            break;
        }
        case 13u: {
            uint8_t d = dreg(in.dst);
            uint8_t l = rread(5u, in.lhs);
            rv_r(buf, pos, stride_bytes, 0x20u, l, 0u, 0u, d, err);
            if (phys(in.dst) < 0) rv_sw_sp(buf, pos, stride_bytes, d, sdisp(in.dst), err);
            break;
        }
        case 29u: case 42u: case 31u: {
            uint8_t d = dreg(in.dst);
            uint8_t p = rread(5u, in.lhs);
            if (in.op == 31u && rv_is_rvc(d) && rv_is_rvc(p)) {
                emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0x4000u | (((uint16_t)(p - 8u)) << 7) | (((uint16_t)(d - 8u)) << 2)), err);
            } else {
                uint32_t f3 = (in.op == 29u) ? 4u : (in.op == 42u) ? 5u : 2u;
                rv_i(buf, pos, stride_bytes, 0x03u, f3, d, p, 0, err);
            }
            if (phys(in.dst) < 0) rv_sw_sp(buf, pos, stride_bytes, d, sdisp(in.dst), err);
            break;
        }
        case 30u: case 43u: case 32u: {
            uint8_t p = rread(5u, in.lhs);
            uint8_t v = rread(6u, in.rhs);
            if (in.op == 32u && rv_is_rvc(p) && rv_is_rvc(v)) {
                emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0xC000u | (((uint16_t)(p - 8u)) << 7) | (((uint16_t)(v - 8u)) << 2)), err);
            } else {
                uint32_t f3 = (in.op == 30u) ? 0u : (in.op == 43u) ? 1u : 2u;
                rv_s(buf, pos, stride_bytes, f3, p, v, 0, err);
            }
            break;
        }
        case 14u: case 15u: case 16u: case 17u: case 18u: case 19u:
        case 46u: case 47u: case 48u: case 49u: {
            uint8_t l = rread(5u, in.lhs);
            uint8_t r = use_imm ? 0u : rread(6u, in.rhs);
            if (k + 1u < fn.inst_count) {
                GpuMirInst nxt = insts[fn.inst_offset + k + 1u];
                if (nxt.op == 22u && nxt.lhs == in.dst && in.dst < 64u && reg_uses[in.dst] == 2u) {
                    uint32_t lbl = (uint32_t)nxt.imm;
                    uint32_t f3; uint8_t rs1, rs2;
                    if (in.op == 14u) { f3 = 1u; rs1 = l; rs2 = r; }
                    else if (in.op == 15u) { f3 = 0u; rs1 = l; rs2 = r; }
                    else if (in.op == 16u) { f3 = 5u; rs1 = l; rs2 = r; }
                    else if (in.op == 17u) { f3 = 4u; rs1 = r; rs2 = l; }
                    else if (in.op == 18u) { f3 = 5u; rs1 = r; rs2 = l; }
                    else if (in.op == 19u) { f3 = 4u; rs1 = l; rs2 = r; }
                    else if (in.op == 46u) { f3 = 7u; rs1 = l; rs2 = r; }
                    else if (in.op == 47u) { f3 = 6u; rs1 = r; rs2 = l; }
                    else if (in.op == 48u) { f3 = 7u; rs1 = r; rs2 = l; }
                    else { f3 = 6u; rs1 = l; rs2 = r; }
                    if ((f3 == 0u || f3 == 1u) && rs2 == 0u && rv_is_rvc(rs1) && lbl < 64u) {
                        if ((label_seen_mask >> lbl) & 1ull) {
                            int32_t rel = (int32_t)lpos[lbl] - (int32_t)pos;
                            if (rel >= -256 && rel <= 254 && (rel & 1) == 0) {
                                emit_u16_le(buf, pos, stride_bytes, rv_enc_c_b(f3 == 1u, rs1, rel), err);
                                k += 2u;
                                continue;
                            }
                        } else if (rv_lbl_inst[lbl] != 0xFFFFFFFFu && frame_sz <= 252 && rv_lbl_inst[lbl] > k && (rv_lbl_inst[lbl] - k) <= 18u) {
                            if (n_cb < 64u) { cb_pos[n_cb] = pos; cb_lbl[n_cb] = lbl; cb_bnez[n_cb] = (uint8_t)(f3 == 1u); cb_rs1[n_cb] = rs1; n_cb++; }
                            else err = 5u;
                            emit_u16_le(buf, pos, stride_bytes, rv_enc_c_b(f3 == 1u, rs1, 0), err);
                            k += 2u;
                            continue;
                        }
                    }
                    if (n_bf < 64u) { bf_pos[n_bf] = pos; bf_lbl[n_bf] = lbl; bf_f3[n_bf] = f3; bf_r1[n_bf] = rs1; bf_r2[n_bf] = rs2; n_bf++; }
                    else err = 5u;
                    emit_u32_le(buf, pos, stride_bytes, rv_enc_b(f3, rs1, rs2, 0), err);
                    k += 2u;
                    continue;
                }
            }
            uint8_t d = dreg(in.dst);
            if (in.op == 14u) {
                if (r == 0u) rv_i(buf, pos, stride_bytes, 0x13u, 3u, d, l, 1, err);
                else { rv_r(buf, pos, stride_bytes, 0u, r, l, 4u, d, err); rv_i(buf, pos, stride_bytes, 0x13u, 3u, d, d, 1, err); }
            } else if (in.op == 15u) {
                if (r == 0u) rv_r(buf, pos, stride_bytes, 0u, l, 0u, 3u, d, err);
                else { rv_r(buf, pos, stride_bytes, 0u, r, l, 4u, d, err); rv_r(buf, pos, stride_bytes, 0u, d, 0u, 3u, d, err); }
            } else if (in.op == 16u) rv_r(buf, pos, stride_bytes, 0u, r, l, 2u, d, err);
            else if (in.op == 17u) { rv_r(buf, pos, stride_bytes, 0u, l, r, 2u, d, err); rv_i(buf, pos, stride_bytes, 0x13u, 4u, d, d, 1, err); }
            else if (in.op == 18u) rv_r(buf, pos, stride_bytes, 0u, l, r, 2u, d, err);
            else if (in.op == 19u) { rv_r(buf, pos, stride_bytes, 0u, r, l, 2u, d, err); rv_i(buf, pos, stride_bytes, 0x13u, 4u, d, d, 1, err); }
            else if (in.op == 46u) rv_r(buf, pos, stride_bytes, 0u, r, l, 3u, d, err);
            else if (in.op == 47u) { rv_r(buf, pos, stride_bytes, 0u, l, r, 3u, d, err); rv_i(buf, pos, stride_bytes, 0x13u, 4u, d, d, 1, err); }
            else if (in.op == 48u) rv_r(buf, pos, stride_bytes, 0u, l, r, 3u, d, err);
            else { rv_r(buf, pos, stride_bytes, 0u, r, l, 3u, d, err); rv_i(buf, pos, stride_bytes, 0x13u, 4u, d, d, 1, err); }
            if (phys(in.dst) < 0) rv_sw_sp(buf, pos, stride_bytes, d, sdisp(in.dst), err);
            break;
        }
        case 20u:
            if (in.imm >= 0 && in.imm < 64) { lpos[in.imm] = pos; label_seen_mask |= (1ull << in.imm); }
            else err = 4u;
            break;
        case 21u: {
            uint32_t lbl = (uint32_t)in.imm;
            if (frame_sz == 0 && lbl < 64u && rv_lbl_inst[lbl] != 0xFFFFFFFFu) {
                uint32_t nk = rv_lbl_inst[lbl] + 1u;
                if (nk < fn.inst_count && insts[fn.inst_offset + nk].op == 23u) {
                    load_into(10u, insts[fn.inst_offset + nk].lhs);
                    emit_u16_le(buf, pos, stride_bytes, 0x8082u, err);
                    k++;
                    continue;
                }
            }
            if (lbl < 64u) {
                if ((label_seen_mask >> lbl) & 1ull) {
                    int32_t rel = (int32_t)lpos[lbl] - (int32_t)pos;
                    if (rel >= -2048 && rel <= 2046 && (rel & 1) == 0) {
                        emit_u16_le(buf, pos, stride_bytes, rv_enc_c_j(rel), err);
                        k++;
                        continue;
                    }
                } else if (rv_lbl_inst[lbl] != 0xFFFFFFFFu && frame_sz <= 252 && rv_lbl_inst[lbl] > k && (rv_lbl_inst[lbl] - k) <= 100u) {
                    if (n_cj < 64u) { cj_pos[n_cj] = pos; cj_lbl[n_cj] = lbl; n_cj++; }
                    else err = 5u;
                    emit_u16_le(buf, pos, stride_bytes, 0xA001u, err);
                    k++;
                    continue;
                }
            }
            if (n_jf < 64u) { jf_pos[n_jf] = pos; jf_lbl[n_jf] = lbl; n_jf++; }
            else err = 5u;
            emit_u32_le(buf, pos, stride_bytes, rv_enc_j(0u, 0), err);
            break;
        }
        case 22u: {
            uint32_t lbl = (uint32_t)in.imm;
            uint8_t l = rread(5u, in.lhs);
            if (rv_is_rvc(l) && lbl < 64u) {
                if ((label_seen_mask >> lbl) & 1ull) {
                    int32_t rel = (int32_t)lpos[lbl] - (int32_t)pos;
                    if (rel >= -256 && rel <= 254 && (rel & 1) == 0) {
                        emit_u16_le(buf, pos, stride_bytes, rv_enc_c_b(false, l, rel), err);
                        k++;
                        continue;
                    }
                } else if (rv_lbl_inst[lbl] != 0xFFFFFFFFu && frame_sz <= 252 && rv_lbl_inst[lbl] > k && (rv_lbl_inst[lbl] - k) <= 18u) {
                    if (n_cb < 64u) { cb_pos[n_cb] = pos; cb_lbl[n_cb] = lbl; cb_bnez[n_cb] = 0u; cb_rs1[n_cb] = l; n_cb++; }
                    else err = 5u;
                    emit_u16_le(buf, pos, stride_bytes, rv_enc_c_b(false, l, 0), err);
                    k++;
                    continue;
                }
            }
            if (n_bf < 64u) { bf_pos[n_bf] = pos; bf_lbl[n_bf] = lbl; bf_f3[n_bf] = 0u; bf_r1[n_bf] = l; bf_r2[n_bf] = 0u; n_bf++; }
            else err = 5u;
            emit_u32_le(buf, pos, stride_bytes, rv_enc_b(0u, l, 0u, 0), err);
            break;
        }
        case 62u: {
            uint8_t d = dreg(in.dst);
            uint8_t l = rread(5u, in.lhs);
            uint8_t r = rread(6u, in.rhs);
            rv_r(buf, pos, stride_bytes, 0x01u, r, l, 3u, d, err);
            if (phys(in.dst) < 0) rv_sw_sp(buf, pos, stride_bytes, d, sdisp(in.dst), err);
            break;
        }
        case 23u:
            load_into(10u, in.lhs);
            if (frame_sz > 0) {
                for (uint32_t i = 0u; i < n_saved; ++i) rv_lw_sp(buf, pos, stride_bytes, saved[i], frame_sz - (int32_t)((i + 1u) * 4u), err);
                rv_addi(buf, pos, stride_bytes, 2u, 2u, frame_sz, err);
            }
            emit_u16_le(buf, pos, stride_bytes, 0x8082u, err);
            break;
        case 52u: {
            int8_t pl = phys(in.lhs);
            int8_t pr = phys(in.rhs);
            if (pr == 10 && pl == 11) {
                rv_mv(buf, pos, stride_bytes, 5u, 10u, err);
                rv_mv(buf, pos, stride_bytes, 10u, 11u, err);
                rv_mv(buf, pos, stride_bytes, 11u, 5u, err);
            } else if (pr == 10) {
                load_into(11u, in.rhs);
                load_into(10u, in.lhs);
            } else {
                load_into(10u, in.lhs);
                load_into(11u, in.rhs);
            }
            if (frame_sz > 0) {
                for (uint32_t i = 0u; i < n_saved; ++i) rv_lw_sp(buf, pos, stride_bytes, saved[i], frame_sz - (int32_t)((i + 1u) * 4u), err);
                rv_addi(buf, pos, stride_bytes, 2u, 2u, frame_sz, err);
            }
            emit_u16_le(buf, pos, stride_bytes, 0x8082u, err);
            break;
        }
        default:
            err = 6u;
            break;
        }
        k++;
    }

    if (!err) {
        for (uint32_t f = 0u; f < n_cj; ++f) {
            int32_t rel = (int32_t)lpos[cj_lbl[f]] - (int32_t)cj_pos[f];
            if (rel < -2048 || rel > 2046 || (rel & 1)) { err = 5u; break; }
            uint16_t hw = rv_enc_c_j(rel);
            uint32_t p0 = cj_pos[f];
            buf[p0+0] = (uint8_t)(hw & 0xFFu); buf[p0+1] = (uint8_t)((hw >> 8) & 0xFFu);
        }
        for (uint32_t f = 0u; f < n_cb && !err; ++f) {
            int32_t rel = (int32_t)lpos[cb_lbl[f]] - (int32_t)cb_pos[f];
            if (rel < -256 || rel > 254 || (rel & 1)) { err = 5u; break; }
            uint16_t hw = rv_enc_c_b(cb_bnez[f] != 0u, cb_rs1[f], rel);
            uint32_t p0 = cb_pos[f];
            buf[p0+0] = (uint8_t)(hw & 0xFFu); buf[p0+1] = (uint8_t)((hw >> 8) & 0xFFu);
        }
        for (uint32_t f = 0u; f < n_bf && !err; ++f) {
            int32_t rel = (int32_t)lpos[bf_lbl[f]] - (int32_t)bf_pos[f];
            if (rel < -4096 || rel > 4094 || (rel & 1)) { err = 5u; break; }
            uint32_t insn = rv_enc_b(bf_f3[f], bf_r1[f], bf_r2[f], rel);
            uint32_t p0 = bf_pos[f];
            buf[p0+0] = (uint8_t)(insn & 0xFFu); buf[p0+1] = (uint8_t)((insn >> 8) & 0xFFu);
            buf[p0+2] = (uint8_t)((insn >> 16) & 0xFFu); buf[p0+3] = (uint8_t)((insn >> 24) & 0xFFu);
        }
        for (uint32_t f = 0u; f < n_jf && !err; ++f) {
            int32_t rel = (int32_t)lpos[jf_lbl[f]] - (int32_t)jf_pos[f];
            if (rel < -1048576 || rel > 1048574 || (rel & 1)) { err = 5u; break; }
            uint32_t insn = rv_enc_j(0u, rel);
            uint32_t p0 = jf_pos[f];
            buf[p0+0] = (uint8_t)(insn & 0xFFu); buf[p0+1] = (uint8_t)((insn >> 8) & 0xFFu);
            buf[p0+2] = (uint8_t)((insn >> 16) & 0xFFu); buf[p0+3] = (uint8_t)((insn >> 24) & 0xFFu);
        }
    }

    meta_out[fid].code_offset = base_off;
    meta_out[fid].code_len = pos;
    meta_out[fid].status = err;
    meta_out[fid].reserved = 0u;
}

// ============================================================================
// Phase 3d: Parallel MCU Codegen — ARM Cortex-M Thumb-2 (1 thread / fn)
// Byte-for-byte mirror of crates/gpurustc-codegen/src/thumbv7m.rs (CUDA + HIP).
// ============================================================================
static __device__ __forceinline__ void th_t32(uint8_t *b, uint32_t &p, uint32_t c, uint16_t hw1, uint16_t hw2, uint32_t &e) {
    emit_u16_le(b, p, c, hw1, e);
    emit_u16_le(b, p, c, hw2, e);
}

static __device__ __forceinline__ void th_mov_rr(uint8_t *b, uint32_t &p, uint32_t c, uint8_t rd, uint8_t rm, uint32_t &e) {
    if (rd == rm) return;
    emit_u16_le(b, p, c, (uint16_t)(0x4600u | ((((uint16_t)rd >> 3) & 1u) << 7) | ((uint16_t)rm << 3) | ((uint16_t)rd & 7u)), e);
}

static __device__ __forceinline__ void th_movw(uint8_t *b, uint32_t &p, uint32_t c, uint8_t rd, uint16_t imm16, uint32_t &e) {
    uint16_t i = (imm16 >> 11) & 1u, imm4 = (imm16 >> 12) & 0xFu, imm3 = (imm16 >> 8) & 7u, imm8 = imm16 & 0xFFu;
    th_t32(b, p, c, (uint16_t)(0xF240u | (i << 10) | imm4), (uint16_t)((imm3 << 12) | ((uint16_t)rd << 8) | imm8), e);
}

static __device__ __forceinline__ void th_movt(uint8_t *b, uint32_t &p, uint32_t c, uint8_t rd, uint16_t imm16, uint32_t &e) {
    uint16_t i = (imm16 >> 11) & 1u, imm4 = (imm16 >> 12) & 0xFu, imm3 = (imm16 >> 8) & 7u, imm8 = imm16 & 0xFFu;
    th_t32(b, p, c, (uint16_t)(0xF2C0u | (i << 10) | imm4), (uint16_t)((imm3 << 12) | ((uint16_t)rd << 8) | imm8), e);
}

static __device__ __forceinline__ void th_li32_v6m(
    uint8_t *b, uint32_t &p, uint32_t c, uint8_t rd, uint32_t val,
    uint32_t *lit_vals, uint32_t &n_lit,
    uint32_t *lit_fix_pos, uint8_t *lit_fix_idx, uint8_t *lit_fix_rd, uint32_t &n_lit_fix,
    bool allow_lit_pool, uint32_t &e
) {
    if (val <= 255u) { emit_u16_le(b, p, c, (uint16_t)(0x2000u | ((uint16_t)rd << 8) | (uint16_t)val), e); return; }
    uint32_t neg = 0u - val;
    if (neg <= 255u) {
        emit_u16_le(b, p, c, (uint16_t)(0x2000u | ((uint16_t)rd << 8) | (uint16_t)neg), e);
        emit_u16_le(b, p, c, (uint16_t)(0x4240u | ((uint16_t)rd << 3) | (uint16_t)rd), e);
        return;
    }
    uint32_t inv = ~val;
    if (inv <= 255u) {
        emit_u16_le(b, p, c, (uint16_t)(0x2000u | ((uint16_t)rd << 8) | (uint16_t)inv), e);
        emit_u16_le(b, p, c, (uint16_t)(0x43C0u | ((uint16_t)rd << 3) | (uint16_t)rd), e);
        return;
    }
    uint32_t tz = (val == 0u) ? 32u : (uint32_t)gpurustc_ctz64((uint64_t)val);
    if (tz > 0u && tz < 32u && (val >> tz) <= 255u) {
        emit_u16_le(b, p, c, (uint16_t)(0x2000u | ((uint16_t)rd << 8) | (uint16_t)(val >> tz)), e);
        emit_u16_le(b, p, c, (uint16_t)(((uint16_t)tz << 6) | ((uint16_t)rd << 3) | (uint16_t)rd), e);
        return;
    }
    if (allow_lit_pool && n_lit_fix < 64u) {
        int found = -1;
        for (uint32_t li = 0u; li < n_lit; ++li) {
            if (lit_vals[li] == val) { found = (int)li; break; }
        }
        if (found < 0 && n_lit < 32u) {
            found = (int)n_lit;
            lit_vals[n_lit++] = val;
        }
        if (found >= 0) {
            lit_fix_pos[n_lit_fix] = p;
            lit_fix_idx[n_lit_fix] = (uint8_t)found;
            lit_fix_rd[n_lit_fix] = rd;
            n_lit_fix++;
            emit_u16_le(b, p, c, (uint16_t)(0x4800u | ((uint16_t)rd << 8)), e);
            return;
        }
    }
    int top = ((val >> 24) != 0u) ? 3 : ((val >> 16) != 0u) ? 2 : 1;
    uint16_t btop = (uint16_t)((val >> (top * 8)) & 0xFFu);
    emit_u16_le(b, p, c, (uint16_t)(0x2000u | ((uint16_t)rd << 8) | btop), e);
    for (int bi = top - 1; bi >= 0; --bi) {
        emit_u16_le(b, p, c, (uint16_t)(0x0200u | ((uint16_t)rd << 3) | (uint16_t)rd), e);
        uint16_t byte = (uint16_t)((val >> (bi * 8)) & 0xFFu);
        if (byte != 0u) emit_u16_le(b, p, c, (uint16_t)(0x3000u | ((uint16_t)rd << 8) | byte), e);
    }
}

static __device__ __forceinline__ void th_li32(uint8_t *b, uint32_t &p, uint32_t c, uint8_t rd, uint32_t val, uint32_t &e) {
    if (val <= 255u && rd < 8u) { emit_u16_le(b, p, c, (uint16_t)(0x2000u | ((uint16_t)rd << 8) | (uint16_t)val), e); return; }
    th_movw(b, p, c, rd, (uint16_t)(val & 0xFFFFu), e);
    uint16_t hi = (uint16_t)(val >> 16);
    if (hi != 0u) th_movt(b, p, c, rd, hi, e);
}

static __device__ __forceinline__ void th_add_rr(uint8_t *b, uint32_t &p, uint32_t c, uint8_t rd, uint8_t rn, uint8_t rm, uint32_t &e) {
    if (rd == rn) emit_u16_le(b, p, c, (uint16_t)(0x4400u | ((((uint16_t)rd >> 3) & 1u) << 7) | ((uint16_t)rm << 3) | ((uint16_t)rd & 7u)), e);
    else if (rd == rm) emit_u16_le(b, p, c, (uint16_t)(0x4400u | ((((uint16_t)rd >> 3) & 1u) << 7) | ((uint16_t)rn << 3) | ((uint16_t)rd & 7u)), e);
    else if (rd < 8u && rn < 8u && rm < 8u) emit_u16_le(b, p, c, (uint16_t)(0x1800u | ((uint16_t)rm << 6) | ((uint16_t)rn << 3) | (uint16_t)rd), e);
    else th_t32(b, p, c, (uint16_t)(0xEB00u | rn), (uint16_t)(((uint16_t)rd << 8) | rm), e);
}

static __device__ __forceinline__ void th_sub_rr(uint8_t *b, uint32_t &p, uint32_t c, uint8_t rd, uint8_t rn, uint8_t rm, uint32_t &e) {
    if (rd < 8u && rn < 8u && rm < 8u) emit_u16_le(b, p, c, (uint16_t)(0x1A00u | ((uint16_t)rm << 6) | ((uint16_t)rn << 3) | (uint16_t)rd), e);
    else th_t32(b, p, c, (uint16_t)(0xEBA0u | rn), (uint16_t)(((uint16_t)rd << 8) | rm), e);
}

static __device__ __forceinline__ void th_add_ri(uint8_t *b, uint32_t &p, uint32_t c, uint8_t rd, uint8_t rn, int32_t imm, uint32_t &e) {
    if (imm == 0) { th_mov_rr(b, p, c, rd, rn, e); return; }
    if (rd < 8u && rn < 8u) {
        if (rd == rn && imm >= 0 && imm <= 255) { emit_u16_le(b, p, c, (uint16_t)(0x3000u | ((uint16_t)rd << 8) | (uint16_t)imm), e); return; }
        if (rd == rn && imm >= -255 && imm <= -1) { emit_u16_le(b, p, c, (uint16_t)(0x3800u | ((uint16_t)rd << 8) | (uint16_t)(-imm)), e); return; }
        if (imm >= 1 && imm <= 7) { emit_u16_le(b, p, c, (uint16_t)(0x1C00u | ((uint16_t)imm << 6) | ((uint16_t)rn << 3) | (uint16_t)rd), e); return; }
        if (imm >= -7 && imm <= -1) { emit_u16_le(b, p, c, (uint16_t)(0x1E00u | ((uint16_t)(-imm) << 6) | ((uint16_t)rn << 3) | (uint16_t)rd), e); return; }
        if (imm >= 0 && imm <= 255) { th_mov_rr(b, p, c, rd, rn, e); emit_u16_le(b, p, c, (uint16_t)(0x3000u | ((uint16_t)rd << 8) | (uint16_t)imm), e); return; }
        if (imm >= -255 && imm <= -1) { th_mov_rr(b, p, c, rd, rn, e); emit_u16_le(b, p, c, (uint16_t)(0x3800u | ((uint16_t)rd << 8) | (uint16_t)(-imm)), e); return; }
    }
    th_li32(b, p, c, 12u, (uint32_t)imm, e);
    th_add_rr(b, p, c, rd, rn, 12u, e);
}

static __device__ __forceinline__ void th_comm_logic_t1(uint8_t *b, uint32_t &p, uint32_t c, uint16_t t1_op, uint16_t t2_hi, uint8_t rd, uint8_t rn, uint8_t rm, uint32_t &e) {
    if (rd < 8u && rn < 8u && rm < 8u) {
        if (rd == rn) { emit_u16_le(b, p, c, (uint16_t)(t1_op | ((uint16_t)rm << 3) | (uint16_t)rd), e); return; }
        if (rd == rm) { emit_u16_le(b, p, c, (uint16_t)(t1_op | ((uint16_t)rn << 3) | (uint16_t)rd), e); return; }
        th_mov_rr(b, p, c, rd, rn, e);
        emit_u16_le(b, p, c, (uint16_t)(t1_op | ((uint16_t)rm << 3) | (uint16_t)rd), e);
        return;
    }
    th_t32(b, p, c, (uint16_t)(t2_hi | rn), (uint16_t)(((uint16_t)rd << 8) | rm), e);
}

static __device__ __forceinline__ void th_mul_rr(uint8_t *b, uint32_t &p, uint32_t c, uint8_t rd, uint8_t rn, uint8_t rm, bool is_v6m, uint32_t &e) {
    if (rd < 8u && rn < 8u && rm < 8u) {
        if (rd == rn) { emit_u16_le(b, p, c, (uint16_t)(0x4340u | ((uint16_t)rm << 3) | (uint16_t)rd), e); return; }
        if (rd == rm) { emit_u16_le(b, p, c, (uint16_t)(0x4340u | ((uint16_t)rn << 3) | (uint16_t)rd), e); return; }
        if (is_v6m) {
            th_mov_rr(b, p, c, rd, rn, e);
            emit_u16_le(b, p, c, (uint16_t)(0x4340u | ((uint16_t)rm << 3) | (uint16_t)rd), e);
            return;
        }
    }
    th_t32(b, p, c, (uint16_t)(0xFB00u | rn), (uint16_t)(0xF000u | ((uint16_t)rd << 8) | rm), e);
}

static __device__ __forceinline__ void th_shift_imm(uint8_t *b, uint32_t &p, uint32_t c, uint16_t t1_op, uint16_t t2_hi, uint8_t rd, uint8_t rn, uint8_t imm5, uint32_t &e) {
    uint8_t sh = imm5 & 31u;
    if (sh == 0u) { th_mov_rr(b, p, c, rd, rn, e); return; }
    if (rd < 8u && rn < 8u) emit_u16_le(b, p, c, (uint16_t)(t1_op | ((uint16_t)sh << 6) | ((uint16_t)rn << 3) | (uint16_t)rd), e);
    else { th_li32(b, p, c, 12u, (uint32_t)sh, e); th_t32(b, p, c, (uint16_t)(t2_hi | rn), (uint16_t)(0xF000u | ((uint16_t)rd << 8) | 12u), e); }
}

static __device__ __forceinline__ void th_ldr_sp(uint8_t *b, uint32_t &p, uint32_t c, uint8_t rt, int32_t off, bool is_v6m, uint32_t &e) {
    if (is_v6m) {
        if (off < 0 || off > 1020 || (off & 3) != 0) { e = 5u; return; }
        emit_u16_le(b, p, c, (uint16_t)(0x9800u | ((uint16_t)rt << 8) | ((uint16_t)(off >> 2) & 0xFFu)), e);
        return;
    }
    if (off >= 0 && off <= 4095) th_t32(b, p, c, 0xF8DDu, (uint16_t)(((uint16_t)rt << 12) | (uint16_t)off), e);
    else {
        th_li32(b, p, c, 12u, (uint32_t)off, e);
        th_add_rr(b, p, c, 12u, 13u, 12u, e);
        th_t32(b, p, c, 0xF8DCu, (uint16_t)((uint16_t)rt << 12), e);
    }
}

static __device__ __forceinline__ void th_str_sp(uint8_t *b, uint32_t &p, uint32_t c, uint8_t rt, int32_t off, bool is_v6m, uint32_t &e) {
    if (is_v6m) {
        if (off < 0 || off > 1020 || (off & 3) != 0) { e = 5u; return; }
        emit_u16_le(b, p, c, (uint16_t)(0x9000u | ((uint16_t)rt << 8) | ((uint16_t)(off >> 2) & 0xFFu)), e);
        return;
    }
    if (off >= 0 && off <= 4095) th_t32(b, p, c, 0xF8CDu, (uint16_t)(((uint16_t)rt << 12) | (uint16_t)off), e);
    else {
        th_li32(b, p, c, 12u, (uint32_t)off, e);
        th_add_rr(b, p, c, 12u, 13u, 12u, e);
        th_t32(b, p, c, 0xF8CCu, (uint16_t)((uint16_t)rt << 12), e);
    }
}

static __device__ __forceinline__ void th_enc_b_cond_w(uint8_t cc, int32_t rel, uint16_t &hw1, uint16_t &hw2) {
    uint32_t u = (uint32_t)rel;
    uint16_t s = (uint16_t)((u >> 20) & 1u), j2 = (uint16_t)((u >> 19) & 1u), j1 = (uint16_t)((u >> 18) & 1u);
    uint16_t imm6 = (uint16_t)((u >> 12) & 0x3Fu), imm11 = (uint16_t)((u >> 1) & 0x7FFu);
    hw1 = (uint16_t)(0xF000u | (s << 10) | ((uint16_t)cc << 6) | imm6);
    hw2 = (uint16_t)(0x8000u | (j1 << 13) | (j2 << 11) | imm11);
}

static __device__ __forceinline__ void th_enc_b_w_or_bl(int32_t rel, bool is_link, uint16_t &hw1, uint16_t &hw2) {
    uint32_t u = (uint32_t)rel;
    uint16_t s = (uint16_t)((u >> 24) & 1u), i1 = (uint16_t)((u >> 23) & 1u), i2 = (uint16_t)((u >> 22) & 1u);
    uint16_t j1 = (uint16_t)((i1 ^ 1u) ^ s), j2 = (uint16_t)((i2 ^ 1u) ^ s);
    uint16_t imm10 = (uint16_t)((u >> 12) & 0x3FFu), imm11 = (uint16_t)((u >> 1) & 0x7FFu);
    hw1 = (uint16_t)(0xF000u | (s << 10) | imm10);
    hw2 = (uint16_t)((is_link ? 0xD000u : 0x9000u) | (j1 << 13) | (j2 << 11) | imm11);
}

static __device__ __forceinline__ bool th_foldable_const(const GpuMirInst *insts, uint32_t off, uint32_t cnt, uint32_t k, const uint16_t *uses, bool is_v6m) {
    if (k + 1u >= cnt) return false;
    GpuMirInst cur = insts[off + k];
    if (cur.op != 1u || cur.dst >= 64u || uses[cur.dst] != 2u) return false;
    GpuMirInst nxt = insts[off + k + 1u];
    if (nxt.rhs != cur.dst || nxt.lhs == cur.dst) return false;
    switch (nxt.op) {
    case 3u: case 4u: return cur.imm >= -255LL && cur.imm <= 255LL;
    case 8u: return is_v6m ? (cur.imm == 0xFFLL || cur.imm == 0xFFFFLL) : ((cur.imm >= 0LL && cur.imm <= 255LL) || cur.imm == 0xFFFFLL);
    case 9u: case 10u: return !is_v6m && cur.imm >= 0LL && cur.imm <= 255LL;
    case 11u: case 12u: case 40u: return cur.imm >= 0LL && cur.imm <= 31LL;
    case 14u: case 15u: case 16u: case 17u: case 18u: case 19u:
    case 46u: case 47u: case 48u: case 49u: return cur.imm >= 0LL && cur.imm <= 255LL;
    default: return false;
    }
}

static __device__ __forceinline__ bool th_can_short_fwd_bcn(
    const GpuMirInst *insts,
    uint32_t off,
    uint32_t k,
    uint32_t target_k,
    int32_t spill_bytes,
    bool is_v6m
) {
    if (target_k <= k || (target_k - k) > 32u || spill_bytes > 508) return false;
    uint32_t est = 0u;
    for (uint32_t idx = k + 1u; idx < target_k; ++idx) {
        GpuMirInst ii = insts[off + idx];
        switch (ii.op) {
        case 0u: case 20u: case 24u: case 60u: break;
        case 1u:
            if (ii.imm >= 0LL && ii.imm <= 255LL) est += (spill_bytes == 0) ? 4u : 8u;
            else est += is_v6m ? 16u : 10u;
            break;
        case 62u: est += is_v6m ? 64u : 10u; break;
        case 26u: case 6u: case 7u: case 44u: case 45u: est += 32u; break;
        case 21u: case 22u: est += 8u; break;
        default: est += (spill_bytes == 0) ? 8u : 14u; break;
        }
        if (est > 240u) return false;
    }
    return est <= 240u;
}

__global__ GPURUSTC_LAUNCH_BOUNDS_64 void k_mir_to_thumbv7m(
    const GpuMirFunc *funcs,
    const GpuMirInst *insts,
    uint32_t num_funcs,
    uint32_t abi,
    uint32_t stride_bytes,
    uint8_t *code_out,
    GpuCodegenMeta *meta_out
) {
    bool is_v6m = (abi == 4u);
    uint32_t fid = blockIdx.x * blockDim.x + threadIdx.x;
    if (fid >= num_funcs) return;

    GpuMirFunc fn = funcs[fid];
    uint32_t base_off = fid * stride_bytes;
    uint8_t *buf = code_out + base_off;
    uint32_t pos = 0u;
    uint32_t err = 0u;

    if (mcu_func_unsupported_64bit(insts, fn.inst_offset, fn.inst_count)) {
        meta_out[fid].code_offset = base_off;
        meta_out[fid].code_len = 0u;
        meta_out[fid].status = 10u;
        meta_out[fid].reserved = 0u;
        return;
    }
    if (is_v6m) {
        for (uint32_t k = 0u; k < fn.inst_count; ++k) {
            GpuMirInst chk = insts[fn.inst_offset + k];
            if (chk.op == 6u || chk.op == 7u || chk.op == 44u || chk.op == 45u || (chk.op >= 53u && chk.op <= 61u)) {
                meta_out[fid].code_offset = base_off;
                meta_out[fid].code_len = 0u;
                meta_out[fid].status = 10u;
                meta_out[fid].reserved = 0u;
                return;
            }
        }
    }

    uint16_t reg_uses[64];
    uint32_t reg_score[64];
    int8_t vreg_phys[64];
    int16_t vreg_spill[64];
    for (int r = 0; r < 64; ++r) { reg_uses[r] = 0u; reg_score[r] = 0u; vreg_phys[r] = -1; vreg_spill[r] = -1; }

    uint32_t label_idx[64];
    for (int l = 0; l < 64; ++l) label_idx[l] = 0xFFFFFFFFu;
    uint32_t loop_s[16], loop_e[16], n_loops = 0u;
    for (uint32_t k = 0u; k < fn.inst_count; ++k) {
        GpuMirInst in = insts[fn.inst_offset + k];
        if (in.op == 20u && in.imm >= 0 && in.imm < 64) label_idx[in.imm] = k;
        else if (in.op == 21u && in.imm >= 0 && in.imm < 64) {
            uint32_t li = label_idx[in.imm];
            if (li != 0xFFFFFFFFu && li < k && n_loops < 16u) { loop_s[n_loops] = li; loop_e[n_loops] = k; n_loops++; }
        }
    }

    bool has_call = false;
    for (uint32_t k = 0u; k < fn.inst_count; ++k) {
        uint32_t w = 1u;
        for (uint32_t l = 0u; l < n_loops; ++l) if (k >= loop_s[l] && k <= loop_e[l] && w < 64u) w *= 8u;
        GpuMirInst in = insts[fn.inst_offset + k];
        auto bump = [&](uint16_t r) { if (r < 64u) { reg_uses[r]++; reg_score[r] += w; } };
        switch (in.op) {
        case 0u: case 20u: case 21u: case 50u: break;
        case 1u: bump(in.dst); break;
        case 2u: case 13u: case 29u: case 31u: case 41u: case 42u: bump(in.dst); bump(in.lhs); break;
        case 30u: case 32u: case 43u: bump(in.lhs); bump(in.rhs); break;
        case 3u: case 4u: case 5u: case 6u: case 7u: case 8u: case 9u: case 10u: case 11u: case 12u:
        case 14u: case 15u: case 16u: case 17u: case 18u: case 19u: case 40u:
        case 44u: case 45u: case 46u: case 47u: case 48u: case 49u: case 51u:
        case 53u: case 54u: case 55u: case 56u: case 59u: case 62u:
            bump(in.dst); bump(in.lhs); bump(in.rhs); break;
        case 57u: case 58u: bump(in.dst); bump(in.lhs); break;
        case 22u: case 23u: case 61u: bump(in.lhs); break;
        case 52u: bump(in.lhs); bump(in.rhs); break;
        case 24u: case 60u: bump(in.dst); break;
        case 25u: has_call = true; bump(in.lhs); break;
        case 26u: has_call = true; bump(in.dst); break;
        default: break;
        }
    }

    uint64_t skip_mask = 0ull;
    for (uint32_t k = 0u; k < fn.inst_count; ++k) {
        if (th_foldable_const(insts, fn.inst_offset, fn.inst_count, k, reg_uses, is_v6m)
            || mcu_is_fused_cmp_br(insts, fn.inst_offset, fn.inst_count, k, reg_uses)) {
            skip_mask |= (1ull << insts[fn.inst_offset + k].dst);
        }
    }
    uint32_t used_vregs = 0u;
    for (int r = 0; r < 64; ++r) {
        if (reg_uses[r] > 0u && (((skip_mask >> r) & 1ull) == 0ull)) used_vregs++;
    }

    bool leaf_low_mode = !has_call && used_vregs <= 8u && fn.reg_count <= 64u;
    uint16_t phys_taken_mask = 0u;
    uint16_t saved_mask = has_call ? (uint16_t)(1u << 14) : 0u;
    uint32_t n_saved = has_call ? 1u : 0u;

    if (leaf_low_mode) {
        for (uint32_t k = 0u; k < fn.inst_count; ++k) {
            GpuMirInst in = insts[fn.inst_offset + k];
            if (in.op == 20u || in.op == 21u || in.op == 22u || in.op == 26u) break;
            if (in.op == 24u && in.imm >= 0 && in.imm <= 3) {
                uint16_t d = in.dst;
                uint32_t p = (uint32_t)in.imm;
                if (d < 64u && vreg_phys[d] == -1 && (((phys_taken_mask >> p) & 1u) == 0u)) {
                    vreg_phys[d] = (int8_t)p;
                    phys_taken_mask |= (uint16_t)(1u << p);
                }
            }
        }
        for (uint8_t ph = 0u; ph <= 7u; ++ph) {
            if ((phys_taken_mask >> ph) & 1u) continue;
            int best_r = 64;
            uint32_t best_s = 0u;
            for (int r = 0; r < 64; ++r) {
                if (vreg_phys[r] == -1 && (((skip_mask >> r) & 1ull) == 0ull) && reg_score[r] > best_s) {
                    best_s = reg_score[r]; best_r = r;
                }
            }
            if (best_r == 64) break;
            vreg_phys[best_r] = (int8_t)ph;
            phys_taken_mask |= (uint16_t)(1u << ph);
            if (ph >= 4u) { saved_mask |= (uint16_t)(1u << ph); n_saved++; }
        }
    } else {
        uint16_t param_r23_blocked_mask = 0u;
        if (!has_call) {
            for (uint32_t k = 0u; k < fn.inst_count; ++k) {
                GpuMirInst in = insts[fn.inst_offset + k];
                if (in.op == 20u || in.op == 21u || in.op == 22u || in.op == 26u) break;
                if (in.op == 24u && (in.imm == 2 || in.imm == 3)) {
                    uint16_t d = in.dst;
                    uint32_t p = (uint32_t)in.imm;
                    if (d < 64u && (((skip_mask >> d) & 1ull) == 0ull)
                        && vreg_phys[d] == -1 && (((phys_taken_mask >> p) & 1u) == 0u)) {
                        vreg_phys[d] = (int8_t)p;
                        phys_taken_mask |= (uint16_t)(1u << p);
                    } else {
                        param_r23_blocked_mask |= (uint16_t)(1u << p);
                    }
                }
            }
        }
        uint8_t min_ph = !has_call ? 2u : 4u;
        uint8_t max_ph = is_v6m ? 7u : 11u;
        for (uint8_t ph = min_ph; ph <= max_ph; ++ph) {
            if (((phys_taken_mask >> ph) & 1u) != 0u
                || (ph < 4u && (((param_r23_blocked_mask >> ph) & 1u) != 0u))) {
                continue;
            }
            int best_r = 64;
            uint32_t best_s = 0u;
            for (int r = 0; r < 64; ++r) {
                if (vreg_phys[r] == -1 && (((skip_mask >> r) & 1ull) == 0ull) && reg_score[r] > best_s) {
                    best_s = reg_score[r]; best_r = r;
                }
            }
            if (best_r == 64) break;
            vreg_phys[best_r] = (int8_t)ph;
            phys_taken_mask |= (uint16_t)(1u << ph);
            if (ph >= 4u) {
                saved_mask |= (uint16_t)(1u << ph);
                n_saved++;
            }
        }
    }
    int8_t v6m_rotr_scratch = -1;
    if (is_v6m) {
        uint32_t n_rotr = 0u;
        for (uint32_t k = 0u; k < fn.inst_count; ++k) if (insts[fn.inst_offset + k].op == 41u) n_rotr++;
        if (n_rotr > 0u) {
            if (!leaf_low_mode) {
                v6m_rotr_scratch = 1;
            } else {
                for (uint8_t ph = 0u; ph < 4u; ++ph) {
                    if (((phys_taken_mask >> ph) & 1u) == 0u) { v6m_rotr_scratch = (int8_t)ph; break; }
                }
                if (v6m_rotr_scratch < 0 && n_rotr >= 2u) {
                    for (uint8_t ph = 4u; ph < 8u; ++ph) {
                        if (((phys_taken_mask >> ph) & 1u) == 0u) {
                            phys_taken_mask |= (uint16_t)(1u << ph);
                            saved_mask |= (uint16_t)(1u << ph);
                            n_saved++;
                            v6m_rotr_scratch = (int8_t)ph;
                            break;
                        }
                    }
                }
            }
        }
    }
    int32_t n_spills = 0;
    for (int r = 0; r < 64; ++r) {
        if (vreg_phys[r] == -1 && reg_uses[r] > 0u && (((skip_mask >> r) & 1ull) == 0ull)) {
            vreg_spill[r] = (int16_t)(n_spills++);
        }
    }
    int32_t extra_spills = (fn.reg_count > 64u) ? ((int32_t)fn.reg_count - 64) : 0;
    int32_t n_spills_tot = n_spills + extra_spills;
    int32_t spill_b = (!has_call && n_spills_tot == 0) ? 0 : ((((int32_t)n_saved + n_spills_tot) * 4 + 7) & ~7) - (int32_t)n_saved * 4;
    if (is_v6m && spill_b > 1020) {
        meta_out[fid].code_offset = base_off;
        meta_out[fid].code_len = 0u;
        meta_out[fid].status = 10u;
        meta_out[fid].reserved = 0u;
        return;
    }

    auto phys = [&](uint16_t r) -> int8_t { return (r < 64u) ? vreg_phys[r] : (int8_t)-1; };
    auto sdisp = [&](uint16_t r) -> int32_t { return ((r < 64u) ? (int32_t)vreg_spill[r] : (n_spills + ((int32_t)r - 64))) * 4; };
    auto load_into = [&](uint8_t dst, uint16_t vr) {
        int8_t ph = phys(vr);
        if (ph >= 0) th_mov_rr(buf, pos, stride_bytes, dst, (uint8_t)ph, err);
        else th_ldr_sp(buf, pos, stride_bytes, dst, sdisp(vr), is_v6m, err);
    };
    auto rread = [&](uint8_t sc, uint16_t vr) -> uint8_t {
        int8_t ph = phys(vr);
        if (ph >= 0) return (uint8_t)ph;
        th_ldr_sp(buf, pos, stride_bytes, sc, sdisp(vr), is_v6m, err);
        return sc;
    };
    auto store_from = [&](uint16_t vr, uint8_t sr) {
        int8_t ph = phys(vr);
        if (ph >= 0) th_mov_rr(buf, pos, stride_bytes, (uint8_t)ph, sr, err);
        else th_str_sp(buf, pos, stride_bytes, sr, sdisp(vr), is_v6m, err);
    };
    auto dreg = [&](uint16_t vr) -> uint8_t { int8_t ph = phys(vr); return (ph >= 0) ? (uint8_t)ph : 0u; };

    if (n_saved == 1u) {
        uint8_t reg = (uint8_t)gpurustc_ctz64((uint64_t)saved_mask);
        if (reg < 8u || reg == 14u) emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0xB400u | ((reg == 14u) ? 0x0100u : (uint16_t)(1u << reg))), err);
        else th_t32(buf, pos, stride_bytes, 0xF84Du, (uint16_t)(((uint16_t)reg << 12) | 0x0D04u), err);
    } else if (n_saved >= 2u) {
        if ((saved_mask & 0x0F00u) == 0u) emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0xB400u | (saved_mask & 0xFFu) | (((saved_mask >> 14) & 1u) << 8)), err);
        else th_t32(buf, pos, stride_bytes, 0xE92Du, saved_mask, err);
    }
    if (spill_b > 0) {
        if (spill_b <= 508 && (spill_b & 3) == 0) emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0xB080u | (uint16_t)(spill_b >> 2)), err);
        else if (is_v6m) {
            int32_t rem = spill_b;
            while (rem > 0) { int32_t ch = (rem > 508) ? 508 : rem; emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0xB080u | (uint16_t)(ch >> 2)), err); rem -= ch; }
        } else { th_li32(buf, pos, stride_bytes, 12u, (uint32_t)spill_b, err); th_sub_rr(buf, pos, stride_bytes, 13u, 13u, 12u, err); }
    }

    // Hoist entry-block AAPCS32 Param (r0..r3 first, then stack slots 4..7, and VFP s0..s15)
    int32_t caller_arg_base = (int32_t)n_saved * 4 + spill_b;
    for (int pass = 0; pass < 2 && !err; ++pass) {
        for (uint32_t pk = 0u; pk < fn.inst_count && !err; ++pk) {
            GpuMirInst in = insts[fn.inst_offset + pk];
            if (in.op == 20u || in.op == 21u || in.op == 22u || in.op == 26u) break;
            if (pass == 0 && in.op == 24u && in.imm >= 0 && in.imm <= 3) {
                if (phys(in.dst) != (int8_t)in.imm) {
                    store_from(in.dst, (uint8_t)in.imm);
                }
            } else if (pass == 1 && in.op == 24u) {
                if (in.imm < 0 || in.imm > 7) { err = 3u; break; }
                if (in.imm >= 4) {
                    int32_t off = caller_arg_base + ((int32_t)in.imm - 4) * 4;
                    int8_t pd = phys(in.dst);
                    if (pd >= 0 && pd < 8) {
                        th_ldr_sp(buf, pos, stride_bytes, (uint8_t)pd, off, is_v6m, err);
                    } else if (pd >= 8) {
                        emit_u16_le(buf, pos, stride_bytes, 0xB401u, err);
                        th_ldr_sp(buf, pos, stride_bytes, 0u, off + 4, is_v6m, err);
                        th_mov_rr(buf, pos, stride_bytes, (uint8_t)pd, 0u, err);
                        emit_u16_le(buf, pos, stride_bytes, 0xBC01u, err);
                    } else {
                        emit_u16_le(buf, pos, stride_bytes, 0xB401u, err);
                        th_ldr_sp(buf, pos, stride_bytes, 0u, off + 4, is_v6m, err);
                        th_str_sp(buf, pos, stride_bytes, 0u, sdisp(in.dst) + 4, is_v6m, err);
                        emit_u16_le(buf, pos, stride_bytes, 0xBC01u, err);
                    }
                }
            } else if (pass == 1 && in.op == 60u) {
                if (in.imm < 0 || in.imm > 15) { err = 3u; break; }
                uint16_t sn = (uint16_t)in.imm;
                int8_t pd = phys(in.dst);
                if (pd >= 0) {
                    th_t32(buf, pos, stride_bytes, (uint16_t)(0xEE10u | ((sn >> 1) & 0xFu)), (uint16_t)(((uint16_t)pd << 12) | 0x0A10u | ((sn & 1u) << 7)), err);
                } else {
                    emit_u16_le(buf, pos, stride_bytes, 0xB401u, err);
                    th_t32(buf, pos, stride_bytes, (uint16_t)(0xEE10u | ((sn >> 1) & 0xFu)), (uint16_t)(0x0A10u | ((sn & 1u) << 7)), err);
                    th_str_sp(buf, pos, stride_bytes, 0u, sdisp(in.dst) + 4, is_v6m, err);
                    emit_u16_le(buf, pos, stride_bytes, 0xBC01u, err);
                }
            }
        }
    }

    uint32_t th_lbl_inst[64];
    for (int l = 0; l < 64; ++l) th_lbl_inst[l] = 0xFFFFFFFFu;
    for (uint32_t pk = 0u; pk < fn.inst_count; ++pk) {
        GpuMirInst ii = insts[fn.inst_offset + pk];
        if (ii.op == 20u && ii.imm >= 0 && ii.imm < 64) th_lbl_inst[ii.imm] = pk;
    }

    uint32_t lpos[64];
    for (int l = 0; l < 64; ++l) lpos[l] = 0u;
    uint64_t label_seen_mask = 0ull;
    uint32_t cf_pos[64], cf_lbl[64]; uint8_t cf_cc[64]; uint32_t n_cf = 0u;
    uint32_t bf_pos[64], bf_lbl[64]; uint32_t n_bf = 0u;
    uint32_t bcn_pos[64], bcn_lbl[64]; uint8_t bcn_cc[64]; uint32_t n_bcn = 0u;
    uint32_t bn_pos[64], bn_lbl[64]; uint32_t n_bn = 0u;
    uint32_t lit_vals[32]; uint32_t n_lit = 0u;
    uint32_t lit_fix_pos[64]; uint8_t lit_fix_idx[64]; uint8_t lit_fix_rd[64]; uint32_t n_lit_fix = 0u;
    bool allow_lit_pool = is_v6m && (fn.inst_count <= 140u);
    bool has_fimm = false;
    int64_t fimm = 0LL;
    bool seen_non_entry = false;
    int8_t nz_reg = -1;

    uint32_t k = 0u;
    while (k < fn.inst_count && !err) {
        GpuMirInst in = insts[fn.inst_offset + k];
        if (!has_fimm && th_foldable_const(insts, fn.inst_offset, fn.inst_count, k, reg_uses, is_v6m)) {
            has_fimm = true; fimm = in.imm; k++; continue;
        }
        bool use_imm = has_fimm;
        int64_t imm_val = fimm;
        has_fimm = false;
        int8_t prev_nz = nz_reg;
        nz_reg = -1;

        if (in.op == 20u || in.op == 21u || in.op == 22u || in.op == 26u) seen_non_entry = true;

        switch (in.op) {
        case 0u: break;
        case 50u: th_t32(buf, pos, stride_bytes, 0xF3BFu, 0x8F5Fu, err); break;
        case 24u: case 60u:
            if (!seen_non_entry) break;
            err = 3u;
            break;
        case 25u:
            if (in.imm < 0 || in.imm > 3) { err = 3u; break; }
            load_into((uint8_t)in.imm, in.lhs);
            break;
        case 26u: {
            if (in.imm < 0 || (uint64_t)in.imm >= (uint64_t)num_funcs) { err = 7u; break; }
            int32_t rel = (int32_t)((uint32_t)in.imm * stride_bytes) - (int32_t)(base_off + pos + 4u);
            uint16_t hw1, hw2; th_enc_b_w_or_bl(rel, true, hw1, hw2);
            th_t32(buf, pos, stride_bytes, hw1, hw2, err);
            store_from(in.dst, 0u);
            break;
        }
        case 1u: {
            if (n_saved == 0u && spill_b == 0 && k + 1u < fn.inst_count) {
                GpuMirInst nxt = insts[fn.inst_offset + k + 1u];
                if (nxt.op == 23u && nxt.lhs == in.dst) {
                    if (is_v6m) th_li32_v6m(buf, pos, stride_bytes, 0u, (uint32_t)in.imm, lit_vals, n_lit, lit_fix_pos, lit_fix_idx, lit_fix_rd, n_lit_fix, allow_lit_pool, err);
                    else th_li32(buf, pos, stride_bytes, 0u, (uint32_t)in.imm, err);
                    emit_u16_le(buf, pos, stride_bytes, 0x4770u, err);
                    k += 2u;
                    continue;
                }
            }
            uint8_t d = dreg(in.dst);
            if (is_v6m) th_li32_v6m(buf, pos, stride_bytes, d, (uint32_t)in.imm, lit_vals, n_lit, lit_fix_pos, lit_fix_idx, lit_fix_rd, n_lit_fix, allow_lit_pool, err);
            else th_li32(buf, pos, stride_bytes, d, (uint32_t)in.imm, err);
            if (phys(in.dst) < 0) th_str_sp(buf, pos, stride_bytes, d, sdisp(in.dst), is_v6m, err);
            break;
        }
        case 2u:
            if (n_saved == 0u && spill_b == 0 && k + 1u < fn.inst_count) {
                GpuMirInst nxt = insts[fn.inst_offset + k + 1u];
                if (nxt.op == 23u && nxt.lhs == in.dst) {
                    load_into(0u, in.lhs);
                    emit_u16_le(buf, pos, stride_bytes, 0x4770u, err);
                    k += 2u;
                    continue;
                }
            }
            if (in.dst != in.lhs) {
                int8_t pd = phys(in.dst);
                if (pd >= 0) load_into((uint8_t)pd, in.lhs);
                else { uint8_t s = rread(0u, in.lhs); th_str_sp(buf, pos, stride_bytes, s, sdisp(in.dst), is_v6m, err); }
            }
            break;
        case 3u: case 4u: {
            uint8_t d = dreg(in.dst), l = rread(0u, in.lhs);
            if (use_imm) {
                int32_t iv = (in.op == 3u) ? (int32_t)imm_val : -(int32_t)imm_val;
                th_add_ri(buf, pos, stride_bytes, d, l, iv, err);
                if (phys(in.dst) >= 0 && d < 8u && l < 8u && iv != 0) nz_reg = (int8_t)d;
            } else {
                uint8_t r = rread(1u, in.rhs);
                if (in.op == 3u) {
                    th_add_rr(buf, pos, stride_bytes, d, l, r, err);
                    if (phys(in.dst) >= 0 && d < 8u && l < 8u && r < 8u && d != l && d != r) nz_reg = (int8_t)d;
                } else {
                    th_sub_rr(buf, pos, stride_bytes, d, l, r, err);
                    if (phys(in.dst) >= 0 && d < 8u && l < 8u && r < 8u) nz_reg = (int8_t)d;
                }
            }
            if (phys(in.dst) < 0) th_str_sp(buf, pos, stride_bytes, d, sdisp(in.dst), is_v6m, err);
            break;
        }
        case 11u: case 12u: case 40u: {
            uint8_t d = dreg(in.dst), l = rread(0u, in.lhs);
            uint16_t t1_op = (in.op == 11u) ? 0x0000u : (in.op == 40u) ? 0x0800u : 0x1000u;
            uint16_t t2_hi = (in.op == 11u) ? 0xFA00u : (in.op == 40u) ? 0xFA20u : 0xFA40u;
            if (use_imm) {
                uint8_t sh = (uint8_t)imm_val & 31u;
                th_shift_imm(buf, pos, stride_bytes, t1_op, t2_hi, d, l, sh, err);
                if (phys(in.dst) >= 0 && d < 8u && l < 8u && sh != 0u) nz_reg = (int8_t)d;
            } else {
                uint8_t r = rread(1u, in.rhs);
                if (is_v6m) {
                    uint16_t t1_rr = (in.op == 11u) ? 0x4080u : (in.op == 40u) ? 0x40C0u : 0x4100u;
                    if (d == l) emit_u16_le(buf, pos, stride_bytes, (uint16_t)(t1_rr | ((uint16_t)r << 3) | (uint16_t)d), err);
                    else if (d != r) { th_mov_rr(buf, pos, stride_bytes, d, l, err); emit_u16_le(buf, pos, stride_bytes, (uint16_t)(t1_rr | ((uint16_t)r << 3) | (uint16_t)d), err); }
                    else {
                        th_mov_rr(buf, pos, stride_bytes, 12u, l, err);
                        emit_u16_le(buf, pos, stride_bytes, (uint16_t)(t1_rr | ((uint16_t)d << 3) | (uint16_t)l), err);
                        th_mov_rr(buf, pos, stride_bytes, d, l, err);
                        th_mov_rr(buf, pos, stride_bytes, l, 12u, err);
                    }
                } else {
                    th_t32(buf, pos, stride_bytes, (uint16_t)(t2_hi | l), (uint16_t)(0xF000u | ((uint16_t)d << 8) | r), err);
                }
            }
            if (phys(in.dst) < 0) th_str_sp(buf, pos, stride_bytes, d, sdisp(in.dst), is_v6m, err);
            break;
        }
        case 5u: case 6u: case 7u: case 44u: case 45u: case 8u: case 9u: case 10u: case 51u: {
            uint8_t d = dreg(in.dst), l = rread(0u, in.lhs);
            if (use_imm && (in.op == 8u || in.op == 9u || in.op == 10u)) {
                if (in.op == 8u && imm_val == 0xFFLL) {
                    if (d < 8u && l < 8u) emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0xB2C0u | ((uint16_t)l << 3) | (uint16_t)d), err);
                    else th_t32(buf, pos, stride_bytes, 0xFA5Fu, (uint16_t)(0xF080u | ((uint16_t)d << 8) | (uint16_t)l), err);
                } else if (in.op == 8u && imm_val == 0xFFFFLL) {
                    if (d < 8u && l < 8u) emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0xB280u | ((uint16_t)l << 3) | (uint16_t)d), err);
                    else th_t32(buf, pos, stride_bytes, 0xFA1Fu, (uint16_t)(0xF080u | ((uint16_t)d << 8) | (uint16_t)l), err);
                } else {
                    uint16_t hi = (in.op == 8u) ? 0xF000u : (in.op == 9u) ? 0xF040u : 0xF080u;
                    th_t32(buf, pos, stride_bytes, (uint16_t)(hi | l), (uint16_t)(((uint16_t)d << 8) | ((uint16_t)imm_val & 0xFFu)), err);
                }
            } else {
                uint8_t r = rread(1u, in.rhs);
                if (in.op == 5u) th_mul_rr(buf, pos, stride_bytes, d, l, r, is_v6m, err);
                else if (in.op == 6u) th_t32(buf, pos, stride_bytes, (uint16_t)(0xFB90u | l), (uint16_t)(0xF0F0u | ((uint16_t)d << 8) | r), err);
                else if (in.op == 44u) th_t32(buf, pos, stride_bytes, (uint16_t)(0xFBB0u | l), (uint16_t)(0xF0F0u | ((uint16_t)d << 8) | r), err);
                else if (in.op == 7u) {
                    th_t32(buf, pos, stride_bytes, (uint16_t)(0xFB90u | l), (uint16_t)(0xFCF0u | r), err);
                    th_t32(buf, pos, stride_bytes, 0xFB0Cu, (uint16_t)(((uint16_t)l << 12) | ((uint16_t)d << 8) | 0x0010u | r), err);
                } else if (in.op == 45u) {
                    th_t32(buf, pos, stride_bytes, (uint16_t)(0xFBB0u | l), (uint16_t)(0xFCF0u | r), err);
                    th_t32(buf, pos, stride_bytes, 0xFB0Cu, (uint16_t)(((uint16_t)l << 12) | ((uint16_t)d << 8) | 0x0010u | r), err);
                } else if (in.op == 8u) {
                    th_comm_logic_t1(buf, pos, stride_bytes, 0x4000u, 0xEA00u, d, l, r, err);
                    if (phys(in.dst) >= 0 && d < 8u && l < 8u && r < 8u) nz_reg = (int8_t)d;
                } else if (in.op == 9u) {
                    th_comm_logic_t1(buf, pos, stride_bytes, 0x4300u, 0xEA40u, d, l, r, err);
                    if (phys(in.dst) >= 0 && d < 8u && l < 8u && r < 8u) nz_reg = (int8_t)d;
                } else if (in.op == 51u) {
                    if (d < 8u && l < 8u && r < 8u) {
                        if (d == l) { emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0x4380u | ((uint16_t)r << 3) | (uint16_t)d), err); if (phys(in.dst) >= 0) nz_reg = (int8_t)d; }
                        else if (d != r) { th_mov_rr(buf, pos, stride_bytes, d, l, err); emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0x4380u | ((uint16_t)r << 3) | (uint16_t)d), err); if (phys(in.dst) >= 0) nz_reg = (int8_t)d; }
                        else if (is_v6m) {
                            th_mov_rr(buf, pos, stride_bytes, 12u, l, err);
                            emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0x4380u | ((uint16_t)d << 3) | (uint16_t)l), err);
                            th_mov_rr(buf, pos, stride_bytes, d, l, err);
                            th_mov_rr(buf, pos, stride_bytes, l, 12u, err);
                        } else th_t32(buf, pos, stride_bytes, (uint16_t)(0xEA20u | l), (uint16_t)(((uint16_t)d << 8) | r), err);
                    } else th_t32(buf, pos, stride_bytes, (uint16_t)(0xEA20u | l), (uint16_t)(((uint16_t)d << 8) | r), err);
                } else {
                    th_comm_logic_t1(buf, pos, stride_bytes, 0x4040u, 0xEA80u, d, l, r, err);
                    if (phys(in.dst) >= 0 && d < 8u && l < 8u && r < 8u) nz_reg = (int8_t)d;
                }
            }
            if (phys(in.dst) < 0) th_str_sp(buf, pos, stride_bytes, d, sdisp(in.dst), is_v6m, err);
            break;
        }
        case 41u: {
            uint8_t sh = (uint8_t)in.imm & 31u;
            uint8_t d = dreg(in.dst), l = rread(0u, in.lhs);
            if (sh == 0u) th_mov_rr(buf, pos, stride_bytes, d, l, err);
            else if (is_v6m) {
                if (v6m_rotr_scratch >= 0 && (uint8_t)v6m_rotr_scratch != d && (uint8_t)v6m_rotr_scratch != l) {
                    uint8_t sc = (uint8_t)v6m_rotr_scratch;
                    if (d != l) th_mov_rr(buf, pos, stride_bytes, d, l, err);
                    emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0x2000u | ((uint16_t)sc << 8) | (uint16_t)sh), err);
                    emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0x41C0u | ((uint16_t)sc << 3) | (uint16_t)d), err);
                } else {
                    uint8_t tmp = (d == 0u) ? 1u : 0u;
                    if (d != l) th_mov_rr(buf, pos, stride_bytes, d, l, err);
                    th_mov_rr(buf, pos, stride_bytes, 12u, tmp, err);
                    emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0x2000u | ((uint16_t)tmp << 8) | (uint16_t)sh), err);
                    emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0x41C0u | ((uint16_t)tmp << 3) | (uint16_t)d), err);
                    th_mov_rr(buf, pos, stride_bytes, tmp, 12u, err);
                }
            } else {
                uint16_t imm3 = ((uint16_t)(sh >> 2)) & 7u, imm2 = (uint16_t)(sh & 3u);
                th_t32(buf, pos, stride_bytes, 0xEA4Fu, (uint16_t)((imm3 << 12) | ((uint16_t)d << 8) | (imm2 << 6) | 0x0030u | l), err);
            }
            if (phys(in.dst) < 0) th_str_sp(buf, pos, stride_bytes, d, sdisp(in.dst), is_v6m, err);
            break;
        }
        case 13u: {
            uint8_t d = dreg(in.dst), l = rread(0u, in.lhs);
            if (d < 8u && l < 8u) {
                emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0x4240u | ((uint16_t)l << 3) | (uint16_t)d), err);
                if (phys(in.dst) >= 0) nz_reg = (int8_t)d;
            } else th_t32(buf, pos, stride_bytes, (uint16_t)(0xF1C0u | l), (uint16_t)((uint16_t)d << 8), err);
            if (phys(in.dst) < 0) th_str_sp(buf, pos, stride_bytes, d, sdisp(in.dst), is_v6m, err);
            break;
        }
        case 29u: case 42u: case 31u: {
            uint8_t d = dreg(in.dst), p = rread(0u, in.lhs);
            if (d < 8u && p < 8u) {
                uint16_t base = (in.op == 29u) ? 0x7800u : (in.op == 42u) ? 0x8800u : 0x6800u;
                emit_u16_le(buf, pos, stride_bytes, (uint16_t)(base | ((uint16_t)p << 3) | (uint16_t)d), err);
            } else {
                uint16_t hi = (in.op == 29u) ? 0xF890u : (in.op == 42u) ? 0xF8B0u : 0xF8D0u;
                th_t32(buf, pos, stride_bytes, (uint16_t)(hi | p), (uint16_t)((uint16_t)d << 12), err);
            }
            if (phys(in.dst) < 0) th_str_sp(buf, pos, stride_bytes, d, sdisp(in.dst), is_v6m, err);
            break;
        }
        case 30u: case 43u: case 32u: {
            uint8_t p = rread(0u, in.lhs), v = rread(1u, in.rhs);
            if (p < 8u && v < 8u) {
                uint16_t base = (in.op == 30u) ? 0x7000u : (in.op == 43u) ? 0x8000u : 0x6000u;
                emit_u16_le(buf, pos, stride_bytes, (uint16_t)(base | ((uint16_t)p << 3) | (uint16_t)v), err);
            } else {
                uint16_t hi = (in.op == 30u) ? 0xF880u : (in.op == 43u) ? 0xF8A0u : 0xF8C0u;
                th_t32(buf, pos, stride_bytes, (uint16_t)(hi | p), (uint16_t)((uint16_t)v << 12), err);
            }
            break;
        }
        case 14u: case 15u: case 16u: case 17u: case 18u: case 19u:
        case 46u: case 47u: case 48u: case 49u: {
            uint8_t l = rread(0u, in.lhs);
            if (use_imm) {
                bool skip_cmp = (in.op == 14u || in.op == 15u) && imm_val == 0LL && phys(in.lhs) >= 0 && (int8_t)l == prev_nz;
                if (!skip_cmp) {
                    if (l < 8u) emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0x2800u | ((uint16_t)l << 8) | ((uint16_t)imm_val & 0xFFu)), err);
                    else th_t32(buf, pos, stride_bytes, (uint16_t)(0xF1B0u | l), (uint16_t)(0x0F00u | ((uint16_t)imm_val & 0xFFu)), err);
                }
            } else {
                uint8_t r = rread(1u, in.rhs);
                if (l < 8u && r < 8u) emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0x4280u | ((uint16_t)r << 3) | (uint16_t)l), err);
                else emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0x4500u | ((((uint16_t)l >> 3) & 1u) << 7) | ((uint16_t)r << 3) | ((uint16_t)l & 7u)), err);
            }
            uint8_t cc = (in.op == 14u) ? 0x0u : (in.op == 15u) ? 0x1u : (in.op == 16u) ? 0xBu :
                         (in.op == 17u) ? 0xDu : (in.op == 18u) ? 0xCu : (in.op == 19u) ? 0xAu :
                         (in.op == 46u) ? 0x3u : (in.op == 47u) ? 0x9u : (in.op == 48u) ? 0x8u : 0x2u;
            if (k + 1u < fn.inst_count) {
                GpuMirInst nxt = insts[fn.inst_offset + k + 1u];
                if (nxt.op == 22u && nxt.lhs == in.dst && in.dst < 64u && reg_uses[in.dst] == 2u) {
                    uint8_t inv = cc ^ 1u;
                    uint32_t lbl = (uint32_t)nxt.imm;
                    if (lbl < 64u) {
                        if ((label_seen_mask >> lbl) & 1ull) {
                            int32_t rel = (int32_t)lpos[lbl] - (int32_t)(pos + 4u);
                            if (rel >= -256 && rel <= 254 && (rel & 1) == 0) {
                                emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0xD000u | ((uint16_t)inv << 8) | (((uint16_t)(rel >> 1)) & 0xFFu)), err);
                                k += 2u;
                                continue;
                            }
                            if (is_v6m) {
                                emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0xD000u | ((uint16_t)cc << 8)), err);
                                int32_t rel2 = (int32_t)lpos[lbl] - (int32_t)(pos + 4u);
                                if (rel2 < -2048 || rel2 > 2046 || (rel2 & 1)) { err = 5u; break; }
                                emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0xE000u | (((uint16_t)(rel2 >> 1)) & 0x7FFu)), err);
                                k += 2u;
                                continue;
                            }
                        } else if (th_lbl_inst[lbl] != 0xFFFFFFFFu && th_can_short_fwd_bcn(insts, fn.inst_offset, k, th_lbl_inst[lbl], spill_b, is_v6m)) {
                            if (n_bcn < 64u) { bcn_pos[n_bcn] = pos; bcn_lbl[n_bcn] = lbl; bcn_cc[n_bcn] = inv; n_bcn++; }
                            else err = 5u;
                            emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0xD000u | ((uint16_t)inv << 8)), err);
                            k += 2u;
                            continue;
                        } else if (is_v6m) {
                            emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0xD000u | ((uint16_t)cc << 8)), err);
                            if (n_bn < 64u) { bn_pos[n_bn] = pos; bn_lbl[n_bn] = lbl; n_bn++; }
                            else err = 5u;
                            emit_u16_le(buf, pos, stride_bytes, 0xE000u, err);
                            k += 2u;
                            continue;
                        }
                    }
                    if (n_cf < 64u) { cf_pos[n_cf] = pos; cf_lbl[n_cf] = lbl; cf_cc[n_cf] = inv; n_cf++; }
                    else err = 5u;
                    uint16_t hw1, hw2; th_enc_b_cond_w(inv, 0, hw1, hw2);
                    th_t32(buf, pos, stride_bytes, hw1, hw2, err);
                    k += 2u;
                    continue;
                }
            }
            int8_t pd = phys(in.dst);
            uint8_t td = (pd >= 0 && pd < 8) ? (uint8_t)pd : 0u;
            if (is_v6m) {
                emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0xD000u | ((uint16_t)(cc ^ 1u) << 8) | 0x0001u), err);
                emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0x2001u | ((uint16_t)td << 8)), err);
                emit_u16_le(buf, pos, stride_bytes, 0xE000u, err);
                emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0x2000u | ((uint16_t)td << 8)), err);
            } else {
                uint16_t mask = (uint16_t)(((((uint16_t)(cc ^ 1u)) & 1u) << 3) | 4u);
                emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0xBF00u | ((uint16_t)cc << 4) | mask), err);
                emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0x2001u | ((uint16_t)td << 8)), err);
                emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0x2000u | ((uint16_t)td << 8)), err);
            }
            if (pd < 0 || pd >= 8) store_from(in.dst, td);
            break;
        }
        case 20u:
            if (in.imm >= 0 && in.imm < 64) { lpos[in.imm] = pos; label_seen_mask |= (1ull << in.imm); }
            else err = 4u;
            break;
        case 21u: {
            uint32_t lbl = (uint32_t)in.imm;
            if (n_saved == 0u && spill_b == 0 && lbl < 64u && th_lbl_inst[lbl] != 0xFFFFFFFFu) {
                uint32_t nk = th_lbl_inst[lbl] + 1u;
                if (nk < fn.inst_count && insts[fn.inst_offset + nk].op == 23u) {
                    load_into(0u, insts[fn.inst_offset + nk].lhs);
                    emit_u16_le(buf, pos, stride_bytes, 0x4770u, err);
                    k++;
                    continue;
                }
            }
            if (lbl < 64u) {
                if ((label_seen_mask >> lbl) & 1ull) {
                    int32_t rel = (int32_t)lpos[lbl] - (int32_t)(pos + 4u);
                    if (rel >= -2048 && rel <= 2046 && (rel & 1) == 0) {
                        emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0xE000u | (((uint16_t)(rel >> 1)) & 0x7FFu)), err);
                        k++;
                        continue;
                    }
                } else if (is_v6m || (th_lbl_inst[lbl] != 0xFFFFFFFFu && spill_b <= 508 && th_lbl_inst[lbl] > k && (th_lbl_inst[lbl] - k) <= 100u)) {
                    if (n_bn < 64u) { bn_pos[n_bn] = pos; bn_lbl[n_bn] = lbl; n_bn++; }
                    else err = 5u;
                    emit_u16_le(buf, pos, stride_bytes, 0xE000u, err);
                    k++;
                    continue;
                }
            }
            if (is_v6m) { err = 5u; break; }
            if (n_bf < 64u) { bf_pos[n_bf] = pos; bf_lbl[n_bf] = lbl; n_bf++; }
            else err = 5u;
            uint16_t hw1, hw2; th_enc_b_w_or_bl(0, false, hw1, hw2);
            th_t32(buf, pos, stride_bytes, hw1, hw2, err);
            break;
        }
        case 22u: {
            uint32_t lbl = (uint32_t)in.imm;
            uint8_t l = rread(0u, in.lhs);
            if (!(phys(in.lhs) >= 0 && (int8_t)l == prev_nz)) {
                if (l < 8u) emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0x2800u | ((uint16_t)l << 8)), err);
                else th_t32(buf, pos, stride_bytes, (uint16_t)(0xF1B0u | l), 0x0F00u, err);
            }
            if (lbl < 64u) {
                if ((label_seen_mask >> lbl) & 1ull) {
                    int32_t rel = (int32_t)lpos[lbl] - (int32_t)(pos + 4u);
                    if (rel >= -256 && rel <= 254 && (rel & 1) == 0) {
                        emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0xD000u | (((uint16_t)(rel >> 1)) & 0xFFu)), err);
                        k++;
                        continue;
                    }
                    if (is_v6m) {
                        emit_u16_le(buf, pos, stride_bytes, 0xD100u, err); // bne.n +0 (skip b.n)
                        int32_t rel2 = (int32_t)lpos[lbl] - (int32_t)(pos + 4u);
                        if (rel2 < -2048 || rel2 > 2046 || (rel2 & 1)) { err = 5u; break; }
                        emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0xE000u | (((uint16_t)(rel2 >> 1)) & 0x7FFu)), err);
                        k++;
                        continue;
                    }
                } else if (th_lbl_inst[lbl] != 0xFFFFFFFFu && th_can_short_fwd_bcn(insts, fn.inst_offset, k, th_lbl_inst[lbl], spill_b, is_v6m)) {
                    if (n_bcn < 64u) { bcn_pos[n_bcn] = pos; bcn_lbl[n_bcn] = lbl; bcn_cc[n_bcn] = 0x0u; n_bcn++; }
                    else err = 5u;
                    emit_u16_le(buf, pos, stride_bytes, 0xD000u, err);
                    k++;
                    continue;
                } else if (is_v6m) {
                    emit_u16_le(buf, pos, stride_bytes, 0xD100u, err); // bne.n +0 (skip b.n)
                    if (n_bn < 64u) { bn_pos[n_bn] = pos; bn_lbl[n_bn] = lbl; n_bn++; }
                    else err = 5u;
                    emit_u16_le(buf, pos, stride_bytes, 0xE000u, err);
                    k++;
                    continue;
                }
            }
            if (n_cf < 64u) { cf_pos[n_cf] = pos; cf_lbl[n_cf] = lbl; cf_cc[n_cf] = 0x0u; n_cf++; }
            else err = 5u;
            uint16_t hw1, hw2; th_enc_b_cond_w(0x0u, 0, hw1, hw2);
            th_t32(buf, pos, stride_bytes, hw1, hw2, err);
            break;
        }
        case 62u: {
            if (!is_v6m) {
                uint8_t d = dreg(in.dst);
                uint8_t l = rread(0u, in.lhs);
                uint8_t r = rread(1u, in.rhs);
                th_t32(buf, pos, stride_bytes, (uint16_t)(0xFBA0u | l), (uint16_t)((12u << 12) | ((uint16_t)d << 8) | r), err);
                if (phys(in.dst) < 0) th_str_sp(buf, pos, stride_bytes, d, sdisp(in.dst), false, err);
            } else {
                emit_u16_le(buf, pos, stride_bytes, 0xB47Fu, err);
                auto load_arg = [&](uint8_t dst_r, uint16_t vreg) {
                    int8_t p = phys(vreg);
                    if (p >= 0 && p <= 6) th_ldr_sp(buf, pos, stride_bytes, dst_r, (int32_t)p * 4, true, err);
                    else if (p >= 7) th_mov_rr(buf, pos, stride_bytes, dst_r, (uint8_t)p, err);
                    else th_ldr_sp(buf, pos, stride_bytes, dst_r, sdisp(vreg) + 28, true, err);
                };
                load_arg(0u, in.lhs);
                load_arg(1u, in.rhs);
                emit_u16_le(buf, pos, stride_bytes, 0xB282u, err);
                emit_u16_le(buf, pos, stride_bytes, 0x0C03u, err);
                emit_u16_le(buf, pos, stride_bytes, 0xB28Cu, err);
                emit_u16_le(buf, pos, stride_bytes, 0x0C0Du, err);
                th_mov_rr(buf, pos, stride_bytes, 6u, 2u, err);
                emit_u16_le(buf, pos, stride_bytes, 0x4366u, err);
                emit_u16_le(buf, pos, stride_bytes, 0x0C36u, err);
                emit_u16_le(buf, pos, stride_bytes, 0x436Au, err);
                emit_u16_le(buf, pos, stride_bytes, 0x435Cu, err);
                emit_u16_le(buf, pos, stride_bytes, 0x436Bu, err);
                emit_u16_le(buf, pos, stride_bytes, 0xB290u, err);
                emit_u16_le(buf, pos, stride_bytes, 0x1836u, err);
                emit_u16_le(buf, pos, stride_bytes, 0xB2A0u, err);
                emit_u16_le(buf, pos, stride_bytes, 0x1836u, err);
                emit_u16_le(buf, pos, stride_bytes, 0x0C36u, err);
                emit_u16_le(buf, pos, stride_bytes, 0x0C12u, err);
                emit_u16_le(buf, pos, stride_bytes, 0x189Bu, err);
                emit_u16_le(buf, pos, stride_bytes, 0x0C24u, err);
                emit_u16_le(buf, pos, stride_bytes, 0x191Bu, err);
                emit_u16_le(buf, pos, stride_bytes, 0x199Bu, err);
                th_mov_rr(buf, pos, stride_bytes, 12u, 3u, err);
                emit_u16_le(buf, pos, stride_bytes, 0xBC7Fu, err);
                int8_t pd = phys(in.dst);
                if (pd >= 0) th_mov_rr(buf, pos, stride_bytes, (uint8_t)pd, 12u, err);
                else {
                    emit_u16_le(buf, pos, stride_bytes, 0xB401u, err);
                    th_mov_rr(buf, pos, stride_bytes, 0u, 12u, err);
                    th_str_sp(buf, pos, stride_bytes, 0u, sdisp(in.dst) + 4, true, err);
                    emit_u16_le(buf, pos, stride_bytes, 0xBC01u, err);
                }
            }
            break;
        }
        case 53u: case 54u: case 55u: case 56u: {
            uint8_t d = dreg(in.dst);
            uint8_t l = rread(0u, in.lhs);
            uint8_t r = rread(1u, in.rhs);
            th_t32(buf, pos, stride_bytes, 0xEE00u, (uint16_t)(((uint16_t)l << 12) | 0x0A10u), err);
            th_t32(buf, pos, stride_bytes, 0xEE00u, (uint16_t)(((uint16_t)r << 12) | 0x0A90u), err);
            uint16_t h1 = (in.op == 53u) ? 0xEE30u : (in.op == 54u) ? 0xEE30u : (in.op == 55u) ? 0xEE20u : 0xEE80u;
            uint16_t h2 = (in.op == 54u) ? 0x0A60u : 0x0A20u;
            th_t32(buf, pos, stride_bytes, h1, h2, err);
            th_t32(buf, pos, stride_bytes, 0xEE10u, (uint16_t)(((uint16_t)d << 12) | 0x0A10u), err);
            if (phys(in.dst) < 0) th_str_sp(buf, pos, stride_bytes, d, sdisp(in.dst), false, err);
            break;
        }
        case 57u: case 58u: {
            uint8_t d = dreg(in.dst);
            uint8_t l = rread(0u, in.lhs);
            th_t32(buf, pos, stride_bytes, 0xEE00u, (uint16_t)(((uint16_t)l << 12) | 0x0A10u), err);
            if (in.op == 57u) th_t32(buf, pos, stride_bytes, 0xEEB8u, 0x0AC0u, err);
            else th_t32(buf, pos, stride_bytes, 0xEEBDu, 0x0AC0u, err);
            th_t32(buf, pos, stride_bytes, 0xEE10u, (uint16_t)(((uint16_t)d << 12) | 0x0A10u), err);
            if (phys(in.dst) < 0) th_str_sp(buf, pos, stride_bytes, d, sdisp(in.dst), false, err);
            break;
        }
        case 59u: {
            uint8_t d = dreg(in.dst);
            uint8_t l = rread(0u, in.lhs);
            uint8_t r = rread(1u, in.rhs);
            th_t32(buf, pos, stride_bytes, 0xEE00u, (uint16_t)(((uint16_t)l << 12) | 0x0A10u), err);
            th_t32(buf, pos, stride_bytes, 0xEE00u, (uint16_t)(((uint16_t)r << 12) | 0x0A90u), err);
            th_t32(buf, pos, stride_bytes, 0xEEB4u, 0x0A60u, err);
            th_t32(buf, pos, stride_bytes, 0xEEF1u, 0xFA10u, err);
            th_movw(buf, pos, stride_bytes, d, 0u, err);
            emit_u16_le(buf, pos, stride_bytes, 0xD501u, err);
            th_movw(buf, pos, stride_bytes, d, 1u, err);
            if (phys(in.dst) < 0) th_str_sp(buf, pos, stride_bytes, d, sdisp(in.dst), false, err);
            break;
        }
        case 23u: case 52u: case 61u:
            if (in.op == 23u) {
                load_into(0u, in.lhs);
            } else if (in.op == 52u) {
                int8_t pl = phys(in.lhs);
                int8_t pr = phys(in.rhs);
                if (pr == 0 && pl == 1) {
                    th_mov_rr(buf, pos, stride_bytes, 12u, 0u, err);
                    th_mov_rr(buf, pos, stride_bytes, 0u, 1u, err);
                    th_mov_rr(buf, pos, stride_bytes, 1u, 12u, err);
                } else if (pr == 0) {
                    load_into(1u, in.rhs);
                    load_into(0u, in.lhs);
                } else {
                    load_into(0u, in.lhs);
                    load_into(1u, in.rhs);
                }
            } else {
                uint8_t rl = rread(0u, in.lhs);
                th_t32(buf, pos, stride_bytes, 0xEE00u, (uint16_t)(((uint16_t)rl << 12) | 0x0A10u), err);
            }
            if (spill_b > 0) {
                if (spill_b <= 508 && (spill_b & 3) == 0) emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0xB000u | (uint16_t)(spill_b >> 2)), err);
                else if (is_v6m) {
                    int32_t rem = spill_b;
                    while (rem > 0) { int32_t ch = (rem > 508) ? 508 : rem; emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0xB000u | (uint16_t)(ch >> 2)), err); rem -= ch; }
                } else { th_li32(buf, pos, stride_bytes, 12u, (uint32_t)spill_b, err); th_add_rr(buf, pos, stride_bytes, 13u, 13u, 12u, err); }
            }
            if (n_saved == 0u) emit_u16_le(buf, pos, stride_bytes, 0x4770u, err);
            else if (n_saved == 1u) {
                uint8_t reg = (uint8_t)gpurustc_ctz64((uint64_t)saved_mask);
                if (reg == 14u) emit_u16_le(buf, pos, stride_bytes, 0xBD00u, err);
                else if (reg < 8u) { emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0xBC00u | (uint16_t)(1u << reg)), err); emit_u16_le(buf, pos, stride_bytes, 0x4770u, err); }
                else { th_t32(buf, pos, stride_bytes, 0xF85Du, (uint16_t)(((uint16_t)reg << 12) | 0x0B04u), err); emit_u16_le(buf, pos, stride_bytes, 0x4770u, err); }
            } else if (has_call) {
                uint16_t pm = (uint16_t)((saved_mask & 0x0FFFu) | (1u << 15));
                if ((pm & 0x0F00u) == 0u) emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0xBC00u | (pm & 0xFFu) | 0x0100u), err);
                else th_t32(buf, pos, stride_bytes, 0xE8BDu, pm, err);
            } else {
                if ((saved_mask & 0x0F00u) == 0u) emit_u16_le(buf, pos, stride_bytes, (uint16_t)(0xBC00u | (saved_mask & 0xFFu)), err);
                else th_t32(buf, pos, stride_bytes, 0xE8BDu, saved_mask, err);
                emit_u16_le(buf, pos, stride_bytes, 0x4770u, err);
            }
            break;
        default:
            err = 6u;
            break;
        }
        k++;
    }

    if (!err) {
        for (uint32_t f = 0u; f < n_bcn; ++f) {
            int32_t rel = (int32_t)lpos[bcn_lbl[f]] - (int32_t)(bcn_pos[f] + 4u);
            if (rel < -256 || rel > 254 || (rel & 1)) { err = 5u; break; }
            uint16_t hw = (uint16_t)(0xD000u | ((uint16_t)bcn_cc[f] << 8) | (((uint16_t)(rel >> 1)) & 0xFFu));
            uint32_t p0 = bcn_pos[f];
            buf[p0+0] = (uint8_t)(hw & 0xFFu); buf[p0+1] = (uint8_t)((hw >> 8) & 0xFFu);
        }
        for (uint32_t f = 0u; f < n_bn && !err; ++f) {
            int32_t rel = (int32_t)lpos[bn_lbl[f]] - (int32_t)(bn_pos[f] + 4u);
            if (rel < -2048 || rel > 2046 || (rel & 1)) { err = 5u; break; }
            uint16_t hw = (uint16_t)(0xE000u | (((uint16_t)(rel >> 1)) & 0x7FFu));
            uint32_t p0 = bn_pos[f];
            buf[p0+0] = (uint8_t)(hw & 0xFFu); buf[p0+1] = (uint8_t)((hw >> 8) & 0xFFu);
        }
        for (uint32_t f = 0u; f < n_cf && !err; ++f) {
            int32_t rel = (int32_t)lpos[cf_lbl[f]] - (int32_t)(cf_pos[f] + 4u);
            if (rel < -1048576 || rel > 1048574 || (rel & 1)) { err = 5u; break; }
            uint16_t hw1, hw2; th_enc_b_cond_w(cf_cc[f], rel, hw1, hw2);
            uint32_t p0 = cf_pos[f];
            buf[p0+0] = (uint8_t)(hw1 & 0xFFu); buf[p0+1] = (uint8_t)((hw1 >> 8) & 0xFFu);
            buf[p0+2] = (uint8_t)(hw2 & 0xFFu); buf[p0+3] = (uint8_t)((hw2 >> 8) & 0xFFu);
        }
        for (uint32_t f = 0u; f < n_bf && !err; ++f) {
            int32_t rel = (int32_t)lpos[bf_lbl[f]] - (int32_t)(bf_pos[f] + 4u);
            if (rel < -16777216 || rel > 16777214 || (rel & 1)) { err = 5u; break; }
            uint16_t hw1, hw2; th_enc_b_w_or_bl(rel, false, hw1, hw2);
            uint32_t p0 = bf_pos[f];
            buf[p0+0] = (uint8_t)(hw1 & 0xFFu); buf[p0+1] = (uint8_t)((hw1 >> 8) & 0xFFu);
            buf[p0+2] = (uint8_t)(hw2 & 0xFFu); buf[p0+3] = (uint8_t)((hw2 >> 8) & 0xFFu);
        }
        if (!err && is_v6m && n_lit > 0u) {
            if ((pos & 3u) != 0u) emit_u16_le(buf, pos, stride_bytes, 0x46C0u, err);
            uint32_t pool_base = pos;
            for (uint32_t li = 0u; li < n_lit && !err; ++li) {
                emit_u32_le(buf, pos, stride_bytes, lit_vals[li], err);
            }
            for (uint32_t lf = 0u; lf < n_lit_fix && !err; ++lf) {
                uint32_t pp = lit_fix_pos[lf];
                uint32_t pc_al = (pp + 4u) & ~3u;
                int32_t disp = (int32_t)(pool_base + (uint32_t)lit_fix_idx[lf] * 4u) - (int32_t)pc_al;
                if (disp < 0 || (disp & 3) != 0 || (disp >> 2) > 255) { err = 5u; break; }
                uint16_t hw = (uint16_t)(0x4800u | ((uint16_t)lit_fix_rd[lf] << 8) | (uint16_t)(disp >> 2));
                buf[pp+0] = (uint8_t)(hw & 0xFFu); buf[pp+1] = (uint8_t)((hw >> 8) & 0xFFu);
            }
        }
    }

    meta_out[fid].code_offset = base_off;
    meta_out[fid].code_len = pos;
    meta_out[fid].status = err;
    meta_out[fid].reserved = 0u;
}

// =========================================================================
// 22. Tensilica Xtensa LX7 (xtensa-esp32s3-none-elf) Windowed ABI Codegen
//     Matches crates/gpurustc-codegen/src/xtensa.rs byte-for-byte.
// =========================================================================

static __device__ __forceinline__ void emit_u24_le(uint8_t *buf, uint32_t &pos, uint32_t stride, uint32_t v, uint32_t &err) {
    if (pos + 3u > stride) { err = 4u; return; }
    buf[pos + 0u] = (uint8_t)(v & 0xFFu);
    buf[pos + 1u] = (uint8_t)((v >> 8) & 0xFFu);
    buf[pos + 2u] = (uint8_t)((v >> 16) & 0xFFu);
    pos += 3u;
}

static __device__ __forceinline__ void xt_patch_u24(uint8_t *buf, uint32_t p, uint32_t v) {
    buf[p + 0u] = (uint8_t)(v & 0xFFu);
    buf[p + 1u] = (uint8_t)((v >> 8) & 0xFFu);
    buf[p + 2u] = (uint8_t)((v >> 16) & 0xFFu);
}

static __device__ __forceinline__ uint32_t xt_ctz32(uint32_t v) {
    return (uint32_t)gpurustc_ctz64((uint64_t)v);
}

static __device__ __forceinline__ bool xt_can_inline_imm(int32_t v) {
    if (v >= -2048 && v <= 2047) return true;
    uint32_t u = (uint32_t)v;
    if (u != 0u && (u & (u - 1u)) == 0u) return true;
    int64_t v64 = (int64_t)v;
    int64_t hi = (v64 + 128LL) >> 8;
    if (hi < -128LL) hi = -128LL;
    if (hi > 127LL) hi = 127LL;
    int64_t lo = v64 - (hi << 8);
    return lo >= -2048LL && lo <= 2047LL;
}

static __device__ __forceinline__ bool xt_is_pow2_mask(int64_t imm) {
    return imm >= 1LL && imm <= 0xFFFFLL && (((imm + 1LL) & imm) == 0LL);
}

static __device__ __forceinline__ int xt_b4const_idx(int64_t v) {
    switch (v) {
    case -1LL: return 0; case 1LL: return 1; case 2LL: return 2; case 3LL: return 3;
    case 4LL: return 4; case 5LL: return 5; case 6LL: return 6; case 7LL: return 7;
    case 8LL: return 8; case 10LL: return 9; case 12LL: return 10; case 16LL: return 11;
    case 32LL: return 12; case 64LL: return 13; case 128LL: return 14; case 256LL: return 15;
    default: return -1;
    }
}

static __device__ __forceinline__ int xt_b4constu_idx(int64_t v) {
    switch (v) {
    case 32768LL: return 0; case 65536LL: return 1; case 2LL: return 2; case 3LL: return 3;
    case 4LL: return 4; case 5LL: return 5; case 6LL: return 6; case 7LL: return 7;
    case 8LL: return 8; case 10LL: return 9; case 12LL: return 10; case 16LL: return 11;
    case 32LL: return 12; case 64LL: return 13; case 128LL: return 14; case 256LL: return 15;
    default: return -1;
    }
}

static __device__ __forceinline__ bool xt_b4_for_fused_cmp(
    uint16_t op, int64_t imm, uint32_t &inv_b4, uint32_t &true_b4, uint32_t &r_idx
) {
    int r = -1;
    switch (op) {
    case 14u: r = xt_b4const_idx(imm); inv_b4 = 0x66u; true_b4 = 0x26u; break;
    case 15u: r = xt_b4const_idx(imm); inv_b4 = 0x26u; true_b4 = 0x66u; break;
    case 16u: r = xt_b4const_idx(imm); inv_b4 = 0xE6u; true_b4 = 0xA6u; break;
    case 19u: r = xt_b4const_idx(imm); inv_b4 = 0xA6u; true_b4 = 0xE6u; break;
    case 18u: if (imm < 2147483647LL) { r = xt_b4const_idx(imm + 1LL); inv_b4 = 0xA6u; true_b4 = 0xE6u; } break;
    case 17u: if (imm < 2147483647LL) { r = xt_b4const_idx(imm + 1LL); inv_b4 = 0xE6u; true_b4 = 0xA6u; } break;
    case 46u: r = xt_b4constu_idx(imm); inv_b4 = 0xF6u; true_b4 = 0xB6u; break;
    case 49u: r = xt_b4constu_idx(imm); inv_b4 = 0xB6u; true_b4 = 0xF6u; break;
    case 48u: if (imm >= 0LL && imm < 4294967295LL) { r = xt_b4constu_idx(imm + 1LL); inv_b4 = 0xB6u; true_b4 = 0xF6u; } break;
    case 47u: if (imm >= 0LL && imm < 4294967295LL) { r = xt_b4constu_idx(imm + 1LL); inv_b4 = 0xF6u; true_b4 = 0xB6u; } break;
    default: return false;
    }
    if (r < 0) return false;
    r_idx = (uint32_t)r;
    return true;
}

static __device__ __forceinline__ bool xt_reg_dead_after(
    const GpuMirInst *insts, uint32_t off, uint32_t cnt, uint32_t after_k, uint16_t reg
) {
    for (uint32_t j = after_k + 1u; j < cnt; ++j) {
        GpuMirInst ii = insts[off + j];
        uint16_t op = ii.op;
        if (op == 0u) continue;
        if (op == 20u || op == 21u) return false;
        bool reads = false;
        if (op == 22u || op == 23u || op == 25u) reads = (ii.lhs == reg);
        else if (op == 1u || op == 24u || op == 26u || op == 50u) reads = false;
        else if (op == 2u || op == 13u || op == 29u || op == 42u || op == 31u || op == 41u) reads = (ii.lhs == reg);
        else if (op == 28u) reads = (ii.lhs == reg || ii.rhs == reg || ii.dst == reg);
        else reads = (ii.lhs == reg || ii.rhs == reg);
        if (reads) return false;
        if (op == 23u || op == 52u) return true;
        if (op == 22u) return false;
        bool writes = (op != 30u && op != 43u && op != 32u && op != 28u && op != 25u && op != 50u);
        if (writes && ii.dst == reg) return true;
    }
    return true;
}

static __device__ __forceinline__ uint32_t xt_enc_b4(uint32_t subop, uint8_t s, uint32_t r_idx, int32_t rel) {
    return subop | ((r_idx & 0xFu) << 12) | ((uint32_t)s << 8) | (((uint32_t)(uint8_t)(int8_t)rel) << 16);
}

static __device__ __forceinline__ bool xt_cmp_subop(uint16_t op, uint32_t &true_op, bool &swap_lr, uint32_t &inv_op) {
    switch (op) {
    case 14u: true_op = 1u; swap_lr = false; inv_op = 9u; return true;
    case 15u: true_op = 9u; swap_lr = false; inv_op = 1u; return true;
    case 16u: true_op = 2u; swap_lr = false; inv_op = 10u; return true;
    case 17u: true_op = 10u; swap_lr = true; inv_op = 2u; return true;
    case 18u: true_op = 2u; swap_lr = true; inv_op = 10u; return true;
    case 19u: true_op = 10u; swap_lr = false; inv_op = 2u; return true;
    case 46u: true_op = 3u; swap_lr = false; inv_op = 11u; return true;
    case 47u: true_op = 11u; swap_lr = true; inv_op = 3u; return true;
    case 48u: true_op = 3u; swap_lr = true; inv_op = 11u; return true;
    case 49u: true_op = 11u; swap_lr = false; inv_op = 3u; return true;
    default: return false;
    }
}

static __device__ __forceinline__ bool xt_fused_cmp_br(
    const GpuMirInst *insts,
    uint32_t off,
    uint32_t cnt,
    uint32_t k,
    const uint16_t *uses
) {
    if (k + 1u >= cnt) return false;
    GpuMirInst c = insts[off + k];
    GpuMirInst n = insts[off + k + 1u];
    uint32_t t_op, i_op; bool sw;
    return n.op == 22u && xt_cmp_subop(c.op, t_op, sw, i_op) && n.lhs == c.dst && c.dst < 64u && uses[c.dst] == 2u;
}

static __device__ __forceinline__ bool xt_foldable_const(
    const GpuMirInst *insts,
    uint32_t off,
    uint32_t cnt,
    uint32_t k,
    const uint16_t *uses
) {
    if (k + 1u >= cnt) return false;
    GpuMirInst cur = insts[off + k];
    if (cur.op != 1u || cur.dst >= 64u || uses[cur.dst] != 2u) return false;
    GpuMirInst nxt = insts[off + k + 1u];
    if (nxt.rhs != cur.dst || nxt.lhs == cur.dst) return false;
    uint32_t inv_b4, true_b4, r_idx;
    switch (nxt.op) {
    case 3u: return cur.imm >= -128LL && cur.imm <= 127LL;
    case 4u: return cur.imm >= -127LL && cur.imm <= 128LL;
    case 8u: return xt_is_pow2_mask(cur.imm);
    case 11u: case 12u: case 40u: return cur.imm >= 0LL && cur.imm <= 31LL;
    case 14u: case 15u:
        return cur.imm == 0LL || (k + 2u < cnt && xt_fused_cmp_br(insts, off, cnt, k + 1u, uses) && xt_b4_for_fused_cmp(nxt.op, cur.imm, inv_b4, true_b4, r_idx));
    case 16u: case 17u: case 18u: case 19u: case 46u: case 47u: case 48u: case 49u:
        return k + 2u < cnt && xt_fused_cmp_br(insts, off, cnt, k + 1u, uses) && xt_b4_for_fused_cmp(nxt.op, cur.imm, inv_b4, true_b4, r_idx);
    default: return false;
    }
}

static __device__ __forceinline__ void xt_mov_rr(uint8_t *buf, uint32_t &pos, uint32_t stride, uint8_t rd, uint8_t rs, uint32_t &err) {
    if (rd == rs) return;
    emit_u16_le(buf, pos, stride, (uint16_t)(0x000Du | ((uint16_t)rs << 8) | ((uint16_t)rd << 4)), err);
}

static __device__ __forceinline__ void xt_rrr(uint8_t *buf, uint32_t &pos, uint32_t stride, uint32_t op, uint8_t r, uint8_t s, uint8_t t, uint32_t &err) {
    emit_u24_le(buf, pos, stride, op | ((uint32_t)r << 12) | ((uint32_t)s << 8) | ((uint32_t)t << 4), err);
}

static __device__ __forceinline__ void xt_add_n(uint8_t *buf, uint32_t &pos, uint32_t stride, uint8_t r, uint8_t s, uint8_t t, uint32_t &err) {
    emit_u16_le(buf, pos, stride, (uint16_t)(0x000Au | ((uint16_t)r << 12) | ((uint16_t)s << 8) | ((uint16_t)t << 4)), err);
}

static __device__ __forceinline__ void xt_addi(uint8_t *buf, uint32_t &pos, uint32_t stride, uint8_t t, uint8_t s, int32_t imm, uint32_t &err) {
    if (imm == 0) { xt_mov_rr(buf, pos, stride, t, s, err); return; }
    if (imm == -1 || (imm >= 1 && imm <= 15)) {
        uint16_t i4 = (imm == -1) ? 0u : (uint16_t)imm;
        emit_u16_le(buf, pos, stride, (uint16_t)(0x000Bu | ((uint16_t)t << 12) | ((uint16_t)s << 8) | (i4 << 4)), err);
        return;
    }
    uint32_t u = (uint32_t)(uint8_t)(int8_t)imm;
    emit_u24_le(buf, pos, stride, 0x00C002u | ((uint32_t)t << 4) | ((uint32_t)s << 8) | (u << 16), err);
}

static __device__ __forceinline__ void xt_addmi(uint8_t *buf, uint32_t &pos, uint32_t stride, uint8_t t, uint8_t s, int32_t imm8_hi, uint32_t &err) {
    uint32_t u = (uint32_t)(uint8_t)(int8_t)imm8_hi;
    emit_u24_le(buf, pos, stride, 0x00D002u | ((uint32_t)t << 4) | ((uint32_t)s << 8) | (u << 16), err);
}

static __device__ __forceinline__ void xt_movi(uint8_t *buf, uint32_t &pos, uint32_t stride, uint8_t t, int32_t imm, uint32_t &err) {
    if (imm >= -32 && imm <= 95) {
        uint32_t u7 = (uint32_t)imm & 0x7Fu;
        emit_u16_le(buf, pos, stride, (uint16_t)(0x000Cu | ((u7 & 0xFu) << 12) | ((uint16_t)t << 8) | (((u7 >> 4) & 7u) << 4)), err);
        return;
    }
    uint32_t u12 = (uint32_t)imm & 0xFFFu;
    emit_u24_le(buf, pos, stride, 0x00A002u | ((uint32_t)t << 4) | (((u12 >> 8) & 0xFu) << 8) | ((u12 & 0xFFu) << 16), err);
}

static __device__ __forceinline__ void xt_l32i(uint8_t *buf, uint32_t &pos, uint32_t stride, uint8_t t, uint8_t s, int32_t off, uint32_t &err) {
    if (off < 0 || off > 1020 || (off & 3) != 0) { err = 5u; return; }
    if (off <= 60) {
        emit_u16_le(buf, pos, stride, (uint16_t)(0x0008u | ((uint16_t)(off >> 2) << 12) | ((uint16_t)s << 8) | ((uint16_t)t << 4)), err);
    } else {
        emit_u24_le(buf, pos, stride, 0x002002u | ((uint32_t)t << 4) | ((uint32_t)s << 8) | ((((uint32_t)(off >> 2)) & 0xFFu) << 16), err);
    }
}

static __device__ __forceinline__ void xt_s32i(uint8_t *buf, uint32_t &pos, uint32_t stride, uint8_t t, uint8_t s, int32_t off, uint32_t &err) {
    if (off < 0 || off > 1020 || (off & 3) != 0) { err = 5u; return; }
    if (off <= 60) {
        emit_u16_le(buf, pos, stride, (uint16_t)(0x0009u | ((uint16_t)(off >> 2) << 12) | ((uint16_t)s << 8) | ((uint16_t)t << 4)), err);
    } else {
        emit_u24_le(buf, pos, stride, 0x006002u | ((uint32_t)t << 4) | ((uint32_t)s << 8) | ((((uint32_t)(off >> 2)) & 0xFFu) << 16), err);
    }
}

static __device__ __forceinline__ void xt_extui(uint8_t *buf, uint32_t &pos, uint32_t stride, uint8_t r, uint8_t t, uint32_t sh, uint32_t mb, uint32_t &err) {
    emit_u24_le(buf, pos, stride, 0x040000u | (((mb - 1u) & 0xFu) << 20) | (((sh >> 4) & 1u) << 16) | ((uint32_t)r << 12) | ((sh & 0xFu) << 8) | ((uint32_t)t << 4), err);
}

static __device__ __forceinline__ uint32_t xt_enc_j(int32_t rel) {
    return 0x000006u | (((uint32_t)rel & 0x3FFFFu) << 6);
}

static __device__ __forceinline__ uint32_t xt_enc_bz(bool is_nz, uint8_t s, int32_t rel) {
    return (is_nz ? 0x000056u : 0x000016u) | ((uint32_t)s << 8) | (((uint32_t)rel & 0xFFFu) << 12);
}

static __device__ __forceinline__ uint16_t xt_enc_bz_n(bool is_nz, uint8_t s, int32_t rel) {
    uint32_t u = (uint32_t)rel & 0x3Fu;
    return (uint16_t)((is_nz ? 0x00CCu : 0x008Cu) | (((u >> 4) & 3u) << 4) | ((uint32_t)s << 8) | ((u & 0xFu) << 12));
}

static __device__ __forceinline__ uint32_t xt_enc_bcc(uint32_t subop, uint8_t s, uint8_t t, int32_t rel) {
    return 0x000007u | (subop << 12) | ((uint32_t)s << 8) | ((uint32_t)t << 4) | (((uint32_t)(uint8_t)(int8_t)rel) << 16);
}

static __device__ __forceinline__ uint32_t xt_enc_call8(int32_t off18) {
    return 0x000025u | (((uint32_t)off18 & 0x3FFFFu) << 6);
}

static __device__ __forceinline__ bool xt_can_short_fwd_bz_n(
    const GpuMirInst *insts,
    uint32_t off,
    uint32_t k,
    uint32_t target_k,
    bool has_spills
) {
    if (target_k <= k || (target_k - k) > 20u) return false;
    uint32_t est = 0u;
    for (uint32_t i = k + 1u; i < target_k; ++i) {
        GpuMirInst ii = insts[off + i];
        switch (ii.op) {
        case 0u: case 20u: case 24u: case 60u: break;
        case 1u: est += (ii.imm >= -32LL && ii.imm <= 95LL) ? (has_spills ? 5u : 2u) : 6u; break;
        case 26u: est += 12u; break;
        case 53u: case 54u: case 55u: case 57u: case 58u: case 59u: est += has_spills ? 22u : 16u; break;
        default: est += has_spills ? 9u : 6u; break;
        }
        if (est > 58u) return false;
    }
    return est <= 58u;
}

__global__ GPURUSTC_LAUNCH_BOUNDS_64 void k_mir_to_xtensa(
    const GpuMirFunc *funcs,
    const GpuMirInst *insts,
    uint32_t num_funcs,
    uint32_t abi,
    uint32_t stride_bytes,
    uint8_t *code_out,
    GpuCodegenMeta *meta_out
) {
    (void)abi;
    uint32_t fid = blockIdx.x * blockDim.x + threadIdx.x;
    if (fid >= num_funcs) return;

    GpuMirFunc fn = funcs[fid];
    uint32_t base_off = fid * stride_bytes;
    uint8_t *buf = code_out + base_off;
    uint32_t pos = 0u;
    uint32_t err = 0u;

    if (mcu_func_unsupported_64bit(insts, fn.inst_offset, fn.inst_count)) {
        meta_out[fid].code_offset = base_off;
        meta_out[fid].code_len = 0u;
        meta_out[fid].status = 10u;
        meta_out[fid].reserved = 0u;
        return;
    }
    for (uint32_t k = 0u; k < fn.inst_count; ++k) {
        GpuMirInst chk = insts[fn.inst_offset + k];
        if (chk.op == 56u) {
            meta_out[fid].code_offset = base_off;
            meta_out[fid].code_len = 0u;
            meta_out[fid].status = 10u;
            meta_out[fid].reserved = 0u;
            return;
        }
    }

    uint16_t reg_uses[64];
    uint32_t reg_score[64];
    int8_t vreg_phys[64];
    int16_t vreg_spill[64];
    for (int r = 0; r < 64; ++r) {
        reg_uses[r] = 0u;
        reg_score[r] = 0u;
        vreg_phys[r] = -1;
        vreg_spill[r] = -1;
    }
    uint32_t lbl_idx[64], loop_end[64];
    for (int l = 0; l < 64; ++l) { lbl_idx[l] = 0xFFFFFFFFu; loop_end[l] = 0xFFFFFFFFu; }

    bool has_call = false;
    for (uint32_t k = 0u; k < fn.inst_count; ++k) {
        GpuMirInst in = insts[fn.inst_offset + k];
        if (in.op == 26u) has_call = true;
        if (in.op == 20u && in.imm >= 0 && in.imm < 64) lbl_idx[in.imm] = k;
        else if ((in.op == 21u || in.op == 22u) && in.imm >= 0 && in.imm < 64) {
            uint32_t st = lbl_idx[in.imm];
            if (st != 0xFFFFFFFFu && st < k) loop_end[st] = k;
        }
    }

    auto add_use = [&](uint16_t r, uint32_t depth) {
        if (r < 64u) {
            if (reg_uses[r] < 65535u) reg_uses[r]++;
            uint32_t w = (depth == 0u) ? 1u : (depth == 1u ? 8u : 32u);
            reg_score[r] += w;
        }
    };

    uint32_t loop_depth = 0u;
    for (uint32_t k = 0u; k < fn.inst_count; ++k) {
        if (k < 64u && loop_end[k] != 0xFFFFFFFFu) loop_depth++;
        GpuMirInst in = insts[fn.inst_offset + k];
        uint16_t op = in.op;
        if (op == 0u || op == 20u || op == 21u) {
        } else if (op == 1u || op == 24u || op == 60u) {
            add_use(in.dst, loop_depth);
        } else if (op == 22u || op == 23u || op == 61u || op == 25u) {
            add_use(in.lhs, loop_depth);
        } else if (op == 2u || op == 13u || op == 29u || op == 42u || op == 31u || op == 41u || op == 57u || op == 58u || op == 26u) {
            add_use(in.dst, loop_depth);
            if (op != 26u) add_use(in.lhs, loop_depth);
        } else if (op == 28u) {
            add_use(in.lhs, loop_depth);
            add_use(in.rhs, loop_depth);
            add_use(in.dst, loop_depth);
        } else if (op == 30u || op == 43u || op == 32u || op == 52u) {
            add_use(in.lhs, loop_depth);
            add_use(in.rhs, loop_depth);
        } else if (op != 50u) {
            add_use(in.dst, loop_depth);
            add_use(in.lhs, loop_depth);
            add_use(in.rhs, loop_depth);
        }
        if (loop_depth > 0u) {
            for (int l = 0; l < 64; ++l) {
                if (loop_end[l] == k) { loop_depth--; break; }
            }
        }
    }

    uint64_t skip_mask = 0ull;
    for (uint32_t k = 0u; k < fn.inst_count; ++k) {
        if (xt_foldable_const(insts, fn.inst_offset, fn.inst_count, k, reg_uses)
            || xt_fused_cmp_br(insts, fn.inst_offset, fn.inst_count, k, reg_uses)) {
            uint16_t d = insts[fn.inst_offset + k].dst;
            if (d < 64u) skip_mask |= (1ull << d);
        }
    }

    uint32_t used_vregs = 0u;
    for (int r = 0; r < 64; ++r) {
        if (reg_uses[r] > 0u && (((skip_mask >> r) & 1ull) == 0ull)) used_vregs++;
    }

    bool needs_scratch = false;
    for (uint32_t k = 0u; k < fn.inst_count; ++k) {
        uint16_t op = insts[fn.inst_offset + k].op;
        uint32_t t_op, i_op; bool sw;
        if (op == 51u || op == 27u || op == 28u || op == 52u
            || (xt_cmp_subop(op, t_op, sw, i_op) && !xt_fused_cmp_br(insts, fn.inst_offset, fn.inst_count, k, reg_uses))) {
            needs_scratch = true;
            break;
        }
    }

    uint8_t s0 = has_call ? 8u : 14u;
    uint8_t s1 = has_call ? 9u : 15u;
    uint8_t pool_max = (!has_call && !needs_scratch && used_vregs <= 14u && fn.reg_count <= 64u) ? 15u : (!has_call ? 13u : 7u);
    uint16_t phys_taken_mask = 0u;

    for (uint32_t k = 0u; k < fn.inst_count; ++k) {
        GpuMirInst in = insts[fn.inst_offset + k];
        if (in.op == 20u || in.op == 21u || in.op == 22u || in.op == 26u) break;
        if (in.op == 24u && in.imm >= 0 && in.imm <= 5) {
            uint16_t d = in.dst;
            uint8_t p = (uint8_t)(2 + (int)in.imm);
            if (d < 64u && (((skip_mask >> d) & 1ull) == 0ull)
                && vreg_phys[d] == -1 && (((phys_taken_mask >> p) & 1u) == 0u) && p <= pool_max) {
                vreg_phys[d] = (int8_t)p;
                phys_taken_mask |= (uint16_t)(1u << p);
            }
        }
    }
    for (uint8_t ph = 2u; ph <= pool_max; ++ph) {
        if ((phys_taken_mask >> ph) & 1u) continue;
        int best_r = 64;
        uint32_t best_s = 0u;
        for (int r = 0; r < 64; ++r) {
            if (vreg_phys[r] == -1 && (((skip_mask >> r) & 1ull) == 0ull) && reg_score[r] > best_s) {
                best_s = reg_score[r]; best_r = r;
            }
        }
        if (best_r == 64) break;
        vreg_phys[best_r] = (int8_t)ph;
        phys_taken_mask |= (uint16_t)(1u << ph);
    }

    int32_t n_spills_tracked = 0;
    for (int r = 0; r < 64; ++r) {
        if (vreg_phys[r] == -1 && reg_uses[r] > 0u && (((skip_mask >> r) & 1ull) == 0ull)) {
            vreg_spill[r] = (int16_t)n_spills_tracked;
            n_spills_tracked++;
        }
    }
    int32_t extra_spills = (fn.reg_count > 64u) ? ((int32_t)fn.reg_count - 64) : 0;
    int32_t n_spills = n_spills_tracked + extra_spills;
    int32_t min_frame = has_call ? 32 : 16;
    int32_t spill_base = 16;
    int32_t raw_frame = spill_base + n_spills * 4;
    int32_t frame_sz = (((raw_frame > min_frame ? raw_frame : min_frame)) + 15) & ~15;
    bool has_spills = frame_sz > min_frame;

    auto phys = [&](uint16_t r) -> int8_t { return (r < 64u) ? vreg_phys[r] : -1; };
    auto sdisp = [&](uint16_t r) -> int32_t {
        int32_t slot = (r < 64u) ? (int32_t)vreg_spill[r] : (n_spills_tracked + (int32_t)r - 64);
        return spill_base + slot * 4;
    };
    auto rread = [&](uint8_t sc, uint16_t r) -> uint8_t {
        int8_t p = phys(r);
        if (p >= 0) return (uint8_t)p;
        xt_l32i(buf, pos, stride_bytes, sc, 1u, sdisp(r), err);
        return sc;
    };
    auto load_into = [&](uint8_t dst, uint16_t r) {
        int8_t p = phys(r);
        if (p >= 0) xt_mov_rr(buf, pos, stride_bytes, dst, (uint8_t)p, err);
        else xt_l32i(buf, pos, stride_bytes, dst, 1u, sdisp(r), err);
    };
    auto store_from = [&](uint16_t r, uint8_t src) {
        int8_t p = phys(r);
        if (p >= 0) xt_mov_rr(buf, pos, stride_bytes, (uint8_t)p, src, err);
        else xt_s32i(buf, pos, stride_bytes, src, 1u, sdisp(r), err);
    };
    auto dreg = [&](uint16_t r) -> uint8_t {
        int8_t p = phys(r);
        return (p >= 0) ? (uint8_t)p : s0;
    };

    // Collect deduplicated 32-bit literal pool (cap 32 words)
    uint32_t lits[32];
    uint32_t n_lits = 0u;
    for (uint32_t k = 0u; k < fn.inst_count; ++k) {
        GpuMirInst in = insts[fn.inst_offset + k];
        if (in.op == 1u && !xt_foldable_const(insts, fn.inst_offset, fn.inst_count, k, reg_uses)) {
            uint32_t v = (uint32_t)in.imm;
            if (!xt_can_inline_imm((int32_t)v)) {
                bool found = false;
                for (uint32_t i = 0u; i < n_lits; ++i) if (lits[i] == v) { found = true; break; }
                if (!found && n_lits < 32u) lits[n_lits++] = v;
            }
        }
    }

    // Offset 0: entry sp, frame_sz
    emit_u24_le(buf, pos, stride_bytes, 0x000036u | (1u << 8) | ((((uint32_t)(frame_sz / 8)) & 0xFFFu) << 12), err);
    const uint32_t lit_base = 8u;
    if (n_lits > 0u) {
        uint32_t after_pool = lit_base + n_lits * 4u;
        int32_t rel = (int32_t)after_pool - (int32_t)(pos + 4u);
        emit_u24_le(buf, pos, stride_bytes, xt_enc_j(rel), err);
        emit_u16_le(buf, pos, stride_bytes, 0xF03Du, err); // nop.n
        for (uint32_t i = 0u; i < n_lits; ++i) emit_u32_le(buf, pos, stride_bytes, lits[i], err);
    }

    auto emit_li32 = [&](uint8_t t, uint32_t val) {
        int32_t s = (int32_t)val;
        if (s >= -2048 && s <= 2047) { xt_movi(buf, pos, stride_bytes, t, s, err); return; }
        if (val != 0u && (val & (val - 1u)) == 0u) {
            xt_movi(buf, pos, stride_bytes, t, 1, err);
            uint32_t sa = xt_ctz32(val);
            uint32_t sh = 32u - (sa & 31u);
            emit_u24_le(buf, pos, stride_bytes, 0x010000u | (((sh >> 4) & 1u) << 20) | ((uint32_t)t << 12) | ((uint32_t)t << 8) | ((sh & 0xFu) << 4), err);
            return;
        }
        if (xt_can_inline_imm(s)) {
            int64_t s64 = (int64_t)s;
            int64_t hi = (s64 + 128LL) >> 8;
            if (hi < -128LL) hi = -128LL;
            if (hi > 127LL) hi = 127LL;
            int32_t lo = (int32_t)(s64 - (hi << 8));
            xt_movi(buf, pos, stride_bytes, t, lo, err);
            if (hi != 0LL) xt_addmi(buf, pos, stride_bytes, t, t, (int32_t)hi, err);
            return;
        }
        for (uint32_t i = 0u; i < n_lits; ++i) {
            if (lits[i] == val) {
                uint32_t base = (pos + 3u) & ~3u;
                int32_t diff = (int32_t)(lit_base + i * 4u) - (int32_t)base;
                uint32_t off16 = ((uint32_t)(diff >> 2)) & 0xFFFFu;
                emit_u24_le(buf, pos, stride_bytes, 0x000001u | ((uint32_t)t << 4) | (off16 << 8), err);
                return;
            }
        }
        err = 5u;
    };

    for (int pass = 0; pass < 2; ++pass) {
        for (uint32_t k = 0u; k < fn.inst_count; ++k) {
            GpuMirInst in = insts[fn.inst_offset + k];
            if (in.op == 20u || in.op == 21u || in.op == 22u || in.op == 26u) break;
            if (in.op != 24u) continue;
            if (pass == 0 && in.imm >= 0 && in.imm <= 5) {
                int8_t expected = (int8_t)(2 + (int)in.imm);
                if (phys(in.dst) != expected) store_from(in.dst, (uint8_t)expected);
            } else if (pass == 1 && in.imm >= 6) {
                int32_t off = frame_sz + ((int32_t)in.imm - 6) * 4;
                uint8_t d = dreg(in.dst);
                xt_l32i(buf, pos, stride_bytes, d, 1u, off, err);
                if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err);
            }
        }
    }

    uint32_t xt_lbl_inst[64];
    uint32_t lpos[64];
    for (int l = 0; l < 64; ++l) { xt_lbl_inst[l] = 0xFFFFFFFFu; lpos[l] = 0u; }
    for (uint32_t pk = 0u; pk < fn.inst_count; ++pk) {
        GpuMirInst ii = insts[fn.inst_offset + pk];
        if (ii.op == 20u && ii.imm >= 0 && ii.imm < 64) xt_lbl_inst[ii.imm] = pk;
    }

    uint64_t label_seen_mask = 0ull;
    uint32_t fx_pos[64], fx_sub[64];
    uint8_t fx_lbl[64], fx_kind[64], fx_s[64], fx_t[64];
    uint32_t n_fx = 0u;
    bool has_fimm = false;
    int64_t fimm = 0LL;

    uint32_t k = 0u;
    while (k < fn.inst_count && !err) {
        GpuMirInst in = insts[fn.inst_offset + k];
        if (!has_fimm && xt_foldable_const(insts, fn.inst_offset, fn.inst_count, k, reg_uses)) {
            has_fimm = true; fimm = in.imm; k++; continue;
        }
        bool use_imm = has_fimm;
        int64_t imm_val = fimm;
        has_fimm = false;

        if (xt_fused_cmp_br(insts, fn.inst_offset, fn.inst_count, k, reg_uses)) {
            GpuMirInst br = insts[fn.inst_offset + k + 1u];
            uint32_t lbl = (uint32_t)br.imm;
            if (use_imm && imm_val == 0LL && (in.op == 14u || in.op == 15u)) {
                bool is_nz = (in.op == 14u);
                uint8_t l = rread(s0, in.lhs);
                if (lbl < 64u) {
                    if ((label_seen_mask >> lbl) & 1ull) {
                        int32_t rel = (int32_t)lpos[lbl] - (int32_t)(pos + 4u);
                        if (rel >= -2048 && rel <= 2047) {
                            emit_u24_le(buf, pos, stride_bytes, xt_enc_bz(is_nz, l, rel), err);
                        } else {
                            emit_u16_le(buf, pos, stride_bytes, xt_enc_bz_n(!is_nz, l, 1), err);
                            int32_t jrel = (int32_t)lpos[lbl] - (int32_t)(pos + 4u);
                            emit_u24_le(buf, pos, stride_bytes, xt_enc_j(jrel), err);
                        }
                    } else if (xt_lbl_inst[lbl] != 0xFFFFFFFFu && xt_can_short_fwd_bz_n(insts, fn.inst_offset, k + 1u, xt_lbl_inst[lbl], has_spills)) {
                        if (n_fx < 64u) { fx_pos[n_fx] = pos; fx_lbl[n_fx] = (uint8_t)lbl; fx_kind[n_fx] = is_nz ? 4u : 3u; fx_s[n_fx] = l; fx_t[n_fx] = 0u; fx_sub[n_fx] = 0u; n_fx++; }
                        else err = 5u;
                        emit_u16_le(buf, pos, stride_bytes, xt_enc_bz_n(is_nz, l, 0), err);
                    } else {
                        if (n_fx < 64u) { fx_pos[n_fx] = pos; fx_lbl[n_fx] = (uint8_t)lbl; fx_kind[n_fx] = is_nz ? 2u : 1u; fx_s[n_fx] = l; fx_t[n_fx] = 0u; fx_sub[n_fx] = 0u; n_fx++; }
                        else err = 5u;
                        emit_u24_le(buf, pos, stride_bytes, xt_enc_bz(is_nz, l, 0), err);
                    }
                }
                k += 2u;
                continue;
            }
            uint32_t inv_b4, true_b4, r_idx;
            if (use_imm && xt_b4_for_fused_cmp(in.op, imm_val, inv_b4, true_b4, r_idx)) {
                uint8_t l = rread(s0, in.lhs);
                if (lbl < 64u) {
                    if ((label_seen_mask >> lbl) & 1ull) {
                        int32_t rel = (int32_t)lpos[lbl] - (int32_t)(pos + 4u);
                        if (rel >= -128 && rel <= 127) {
                            emit_u24_le(buf, pos, stride_bytes, xt_enc_b4(inv_b4, l, r_idx, rel), err);
                        } else {
                            emit_u24_le(buf, pos, stride_bytes, xt_enc_b4(true_b4, l, r_idx, 2), err);
                            int32_t jrel = (int32_t)lpos[lbl] - (int32_t)(pos + 4u);
                            emit_u24_le(buf, pos, stride_bytes, xt_enc_j(jrel), err);
                        }
                    } else if (xt_lbl_inst[lbl] != 0xFFFFFFFFu && xt_lbl_inst[lbl] > k + 1u && (xt_lbl_inst[lbl] - (k + 1u)) <= 10u && !has_spills) {
                        if (n_fx < 64u) { fx_pos[n_fx] = pos; fx_lbl[n_fx] = (uint8_t)lbl; fx_kind[n_fx] = 6u; fx_s[n_fx] = l; fx_t[n_fx] = (uint8_t)r_idx; fx_sub[n_fx] = inv_b4; n_fx++; }
                        else err = 5u;
                        emit_u24_le(buf, pos, stride_bytes, xt_enc_b4(inv_b4, l, r_idx, 0), err);
                    } else {
                        emit_u24_le(buf, pos, stride_bytes, xt_enc_b4(true_b4, l, r_idx, 2), err);
                        if (n_fx < 64u) { fx_pos[n_fx] = pos; fx_lbl[n_fx] = (uint8_t)lbl; fx_kind[n_fx] = 0u; fx_s[n_fx] = 0u; fx_t[n_fx] = 0u; fx_sub[n_fx] = 0u; n_fx++; }
                        else err = 5u;
                        emit_u24_le(buf, pos, stride_bytes, xt_enc_j(0), err);
                    }
                }
                k += 2u;
                continue;
            }
            uint32_t true_op, inv_op; bool swap_lr;
            if (xt_cmp_subop(in.op, true_op, swap_lr, inv_op)) {
                uint8_t l = rread(s0, in.lhs);
                uint8_t r = rread(s1, in.rhs);
                if (swap_lr) { uint8_t tmp = l; l = r; r = tmp; }
                if (lbl < 64u) {
                    if ((label_seen_mask >> lbl) & 1ull) {
                        int32_t rel = (int32_t)lpos[lbl] - (int32_t)(pos + 4u);
                        if (rel >= -128 && rel <= 127) {
                            emit_u24_le(buf, pos, stride_bytes, xt_enc_bcc(inv_op, l, r, rel), err);
                        } else {
                            emit_u24_le(buf, pos, stride_bytes, xt_enc_bcc(true_op, l, r, 2), err);
                            int32_t jrel = (int32_t)lpos[lbl] - (int32_t)(pos + 4u);
                            emit_u24_le(buf, pos, stride_bytes, xt_enc_j(jrel), err);
                        }
                    } else if (xt_lbl_inst[lbl] != 0xFFFFFFFFu && xt_lbl_inst[lbl] > k + 1u && (xt_lbl_inst[lbl] - (k + 1u)) <= 10u && !has_spills) {
                        if (n_fx < 64u) { fx_pos[n_fx] = pos; fx_lbl[n_fx] = (uint8_t)lbl; fx_kind[n_fx] = 5u; fx_s[n_fx] = l; fx_t[n_fx] = r; fx_sub[n_fx] = inv_op; n_fx++; }
                        else err = 5u;
                        emit_u24_le(buf, pos, stride_bytes, xt_enc_bcc(inv_op, l, r, 0), err);
                    } else {
                        emit_u24_le(buf, pos, stride_bytes, xt_enc_bcc(true_op, l, r, 2), err);
                        if (n_fx < 64u) { fx_pos[n_fx] = pos; fx_lbl[n_fx] = (uint8_t)lbl; fx_kind[n_fx] = 0u; fx_s[n_fx] = 0u; fx_t[n_fx] = 0u; fx_sub[n_fx] = 0u; n_fx++; }
                        else err = 5u;
                        emit_u24_le(buf, pos, stride_bytes, xt_enc_j(0), err);
                    }
                }
                k += 2u;
                continue;
            }
        }

        switch (in.op) {
        case 0u: case 24u: case 60u: break;
        case 50u: emit_u24_le(buf, pos, stride_bytes, 0x0020C0u, err); break;
        case 25u:
            if (in.imm < 0 || in.imm > 5) { err = 3u; break; }
            load_into((uint8_t)(10 + (int)in.imm), in.lhs);
            break;
        case 26u: {
            if (in.imm < 0 || (uint64_t)in.imm >= (uint64_t)num_funcs) { err = 7u; break; }
            uint32_t tgt = (uint32_t)in.imm * stride_bytes;
            uint32_t call_base = (base_off + pos + 3u) & ~3u;
            int32_t off18 = ((int32_t)tgt - (int32_t)call_base) >> 2;
            emit_u24_le(buf, pos, stride_bytes, xt_enc_call8(off18), err);
            store_from(in.dst, 10u);
            break;
        }
        case 1u: {
            if (k + 1u < fn.inst_count && insts[fn.inst_offset + k + 1u].op == 23u && insts[fn.inst_offset + k + 1u].lhs == in.dst) {
                emit_li32(2u, (uint32_t)in.imm);
                emit_u16_le(buf, pos, stride_bytes, 0xF01Du, err);
                k += 1u;
            } else {
                uint8_t d = dreg(in.dst);
                emit_li32(d, (uint32_t)in.imm);
                if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err);
            }
            break;
        }
        case 2u:
            if (k + 1u < fn.inst_count && insts[fn.inst_offset + k + 1u].op == 23u && insts[fn.inst_offset + k + 1u].lhs == in.dst) {
                load_into(2u, in.lhs);
                emit_u16_le(buf, pos, stride_bytes, 0xF01Du, err);
                k += 1u;
            } else if (in.dst != in.lhs) {
                int8_t pd = phys(in.dst);
                if (pd >= 0) load_into((uint8_t)pd, in.lhs);
                else { uint8_t s = rread(s0, in.lhs); xt_s32i(buf, pos, stride_bytes, s, 1u, sdisp(in.dst), err); }
            }
            break;
        case 3u: {
            uint8_t d = dreg(in.dst), l = rread(s0, in.lhs);
            if (use_imm) xt_addi(buf, pos, stride_bytes, d, l, (int32_t)imm_val, err);
            else { uint8_t r = rread(s1, in.rhs); xt_add_n(buf, pos, stride_bytes, d, l, r, err); }
            if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err);
            break;
        }
        case 4u: {
            uint8_t d = dreg(in.dst), l = rread(s0, in.lhs);
            if (use_imm) xt_addi(buf, pos, stride_bytes, d, l, -(int32_t)imm_val, err);
            else { uint8_t r = rread(s1, in.rhs); xt_rrr(buf, pos, stride_bytes, 0xC00000u, d, l, r, err); }
            if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err);
            break;
        }
        case 5u: { uint8_t d = dreg(in.dst), l = rread(s0, in.lhs), r = rread(s1, in.rhs); xt_rrr(buf, pos, stride_bytes, 0x820000u, d, l, r, err); if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err); break; }
        case 62u: { uint8_t d = dreg(in.dst), l = rread(s0, in.lhs), r = rread(s1, in.rhs); xt_rrr(buf, pos, stride_bytes, 0xA20000u, d, l, r, err); if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err); break; }
        case 6u: { uint8_t d = dreg(in.dst), l = rread(s0, in.lhs), r = rread(s1, in.rhs); xt_rrr(buf, pos, stride_bytes, 0xD20000u, d, l, r, err); if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err); break; }
        case 44u: { uint8_t d = dreg(in.dst), l = rread(s0, in.lhs), r = rread(s1, in.rhs); xt_rrr(buf, pos, stride_bytes, 0xC20000u, d, l, r, err); if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err); break; }
        case 7u: { uint8_t d = dreg(in.dst), l = rread(s0, in.lhs), r = rread(s1, in.rhs); xt_rrr(buf, pos, stride_bytes, 0xF20000u, d, l, r, err); if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err); break; }
        case 45u: { uint8_t d = dreg(in.dst), l = rread(s0, in.lhs), r = rread(s1, in.rhs); xt_rrr(buf, pos, stride_bytes, 0xE20000u, d, l, r, err); if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err); break; }
        case 8u: {
            uint8_t d = dreg(in.dst), l = rread(s0, in.lhs);
            if (use_imm && xt_is_pow2_mask(imm_val)) xt_extui(buf, pos, stride_bytes, d, l, 0u, xt_ctz32((uint32_t)imm_val + 1u), err);
            else { uint8_t r = rread(s1, in.rhs); xt_rrr(buf, pos, stride_bytes, 0x100000u, d, l, r, err); }
            if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err);
            break;
        }
        case 9u: { uint8_t d = dreg(in.dst), l = rread(s0, in.lhs), r = rread(s1, in.rhs); xt_rrr(buf, pos, stride_bytes, 0x200000u, d, l, r, err); if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err); break; }
        case 10u: { uint8_t d = dreg(in.dst), l = rread(s0, in.lhs), r = rread(s1, in.rhs); xt_rrr(buf, pos, stride_bytes, 0x300000u, d, l, r, err); if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err); break; }
        case 51u: {
            uint8_t d = dreg(in.dst), l = rread(s0, in.lhs), r = rread(s1, in.rhs);
            if (d == l) {
                xt_movi(buf, pos, stride_bytes, s0, -1, err);
                xt_rrr(buf, pos, stride_bytes, 0x300000u, s0, r, s0, err);
                xt_rrr(buf, pos, stride_bytes, 0x100000u, d, l, s0, err);
            } else {
                xt_movi(buf, pos, stride_bytes, d, -1, err);
                xt_rrr(buf, pos, stride_bytes, 0x300000u, d, r, d, err);
                xt_rrr(buf, pos, stride_bytes, 0x100000u, d, l, d, err);
            }
            if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err);
            break;
        }
        case 13u: { uint8_t d = dreg(in.dst), l = rread(s0, in.lhs); xt_rrr(buf, pos, stride_bytes, 0x600000u, d, 0u, l, err); if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err); break; }
        case 11u: {
            uint8_t d = dreg(in.dst), l = rread(s0, in.lhs);
            if (use_imm) {
                uint32_t sa = (uint32_t)imm_val & 31u;
                if (sa == 0u) xt_mov_rr(buf, pos, stride_bytes, d, l, err);
                else { uint32_t sh = 32u - sa; emit_u24_le(buf, pos, stride_bytes, 0x010000u | (((sh >> 4) & 1u) << 20) | ((uint32_t)d << 12) | ((uint32_t)l << 8) | ((sh & 0xFu) << 4), err); }
            } else {
                uint8_t r = rread(s1, in.rhs);
                emit_u24_le(buf, pos, stride_bytes, 0x401000u | ((uint32_t)r << 8), err);
                emit_u24_le(buf, pos, stride_bytes, 0xA10000u | ((uint32_t)d << 12) | ((uint32_t)l << 8), err);
            }
            if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err);
            break;
        }
        case 40u: {
            uint8_t d = dreg(in.dst), l = rread(s0, in.lhs);
            if (use_imm) {
                uint32_t sa = (uint32_t)imm_val & 31u;
                if (sa == 0u) xt_mov_rr(buf, pos, stride_bytes, d, l, err);
                else if (sa <= 15u) emit_u24_le(buf, pos, stride_bytes, 0x410000u | ((uint32_t)d << 12) | (sa << 8) | ((uint32_t)l << 4), err);
                else xt_extui(buf, pos, stride_bytes, d, l, sa, 32u - sa, err);
            } else {
                uint8_t r = rread(s1, in.rhs);
                emit_u24_le(buf, pos, stride_bytes, 0x400000u | ((uint32_t)r << 8), err);
                emit_u24_le(buf, pos, stride_bytes, 0x910000u | ((uint32_t)d << 12) | ((uint32_t)l << 4), err);
            }
            if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err);
            break;
        }
        case 12u: {
            bool emitted_abs = false;
            if (use_imm && imm_val == 31LL && k + 2u < fn.inst_count) {
                uint16_t m = in.dst, x_reg = in.lhs;
                GpuMirInst i1 = insts[fn.inst_offset + k + 1u];
                GpuMirInst i2 = insts[fn.inst_offset + k + 2u];
                if (m != x_reg
                    && i1.op == 10u
                    && ((i1.lhs == x_reg && i1.rhs == m) || (i1.lhs == m && i1.rhs == x_reg))
                    && i1.dst != m
                    && i2.op == 4u && i2.lhs == i1.dst && i2.rhs == m && i2.dst != m
                    && xt_reg_dead_after(insts, fn.inst_offset, fn.inst_count, k + 2u, m)
                    && (i2.dst == i1.dst || xt_reg_dead_after(insts, fn.inst_offset, fn.inst_count, k + 2u, i1.dst))) {
                    uint8_t d = dreg(i2.dst), l = rread(s0, x_reg);
                    xt_rrr(buf, pos, stride_bytes, 0x600000u, d, 1u, l, err); // abs d, l
                    if (phys(i2.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(i2.dst), err);
                    k += 2u;
                    emitted_abs = true;
                }
            }
            if (!emitted_abs) {
                uint8_t d = dreg(in.dst), l = rread(s0, in.lhs);
                if (use_imm) {
                    uint32_t sa = (uint32_t)imm_val & 31u;
                    if (sa == 0u) xt_mov_rr(buf, pos, stride_bytes, d, l, err);
                    else emit_u24_le(buf, pos, stride_bytes, 0x210000u | (((sa >> 4) & 1u) << 20) | ((uint32_t)d << 12) | ((sa & 0xFu) << 8) | ((uint32_t)l << 4), err);
                } else {
                    uint8_t r = rread(s1, in.rhs);
                    emit_u24_le(buf, pos, stride_bytes, 0x400000u | ((uint32_t)r << 8), err);
                    emit_u24_le(buf, pos, stride_bytes, 0xB10000u | ((uint32_t)d << 12) | ((uint32_t)l << 4), err);
                }
                if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err);
            }
            break;
        }
        case 41u: {
            uint8_t d = dreg(in.dst), l = rread(s0, in.lhs);
            uint32_t sa = (uint32_t)in.imm & 31u;
            if (sa == 0u) xt_mov_rr(buf, pos, stride_bytes, d, l, err);
            else {
                emit_u24_le(buf, pos, stride_bytes, 0x404000u | (((sa >> 4) & 1u) << 4) | ((sa & 0xFu) << 8), err);
                xt_rrr(buf, pos, stride_bytes, 0x810000u, d, l, l, err);
            }
            if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err);
            break;
        }
        case 14u: case 15u: case 16u: case 17u: case 18u: case 19u:
        case 46u: case 47u: case 48u: case 49u: {
            uint32_t true_op, inv_op; bool swap_lr;
            xt_cmp_subop(in.op, true_op, swap_lr, inv_op);
            uint8_t d = dreg(in.dst), l = rread(s0, in.lhs);
            if (use_imm && imm_val == 0LL && (in.op == 14u || in.op == 15u)) {
                bool is_eq = (in.op == 14u);
                if (d == l) {
                    xt_movi(buf, pos, stride_bytes, s1, 0, err);
                    emit_u16_le(buf, pos, stride_bytes, xt_enc_bz_n(!is_eq, l, 0), err);
                    xt_movi(buf, pos, stride_bytes, s1, 1, err);
                    xt_mov_rr(buf, pos, stride_bytes, d, s1, err);
                } else {
                    xt_movi(buf, pos, stride_bytes, d, 0, err);
                    emit_u16_le(buf, pos, stride_bytes, xt_enc_bz_n(!is_eq, l, 0), err);
                    xt_movi(buf, pos, stride_bytes, d, 1, err);
                }
            } else {
                uint8_t r = rread(s1, in.rhs);
                if (swap_lr) { uint8_t tmp = l; l = r; r = tmp; }
                if (d == l || d == r) {
                    uint8_t tmp = (s0 != l && s0 != r) ? s0 : s1;
                    emit_u24_le(buf, pos, stride_bytes, xt_enc_bcc(true_op, l, r, 4), err);
                    xt_movi(buf, pos, stride_bytes, tmp, 0, err);
                    emit_u24_le(buf, pos, stride_bytes, xt_enc_j(1), err);
                    xt_movi(buf, pos, stride_bytes, tmp, 1, err);
                    xt_mov_rr(buf, pos, stride_bytes, d, tmp, err);
                } else {
                    xt_movi(buf, pos, stride_bytes, d, 1, err);
                    emit_u24_le(buf, pos, stride_bytes, xt_enc_bcc(true_op, l, r, 1), err);
                    xt_movi(buf, pos, stride_bytes, d, 0, err);
                }
            }
            if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err);
            break;
        }
        case 29u: { uint8_t d = dreg(in.dst), l = rread(s0, in.lhs); emit_u24_le(buf, pos, stride_bytes, 0x000002u | ((uint32_t)d << 4) | ((uint32_t)l << 8), err); if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err); break; }
        case 42u: { uint8_t d = dreg(in.dst), l = rread(s0, in.lhs); emit_u24_le(buf, pos, stride_bytes, 0x001002u | ((uint32_t)d << 4) | ((uint32_t)l << 8), err); if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err); break; }
        case 31u: { uint8_t d = dreg(in.dst), l = rread(s0, in.lhs); xt_l32i(buf, pos, stride_bytes, d, l, 0, err); if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err); break; }
        case 27u: { uint8_t d = dreg(in.dst), l = rread(s0, in.lhs), r = rread(s1, in.rhs); xt_rrr(buf, pos, stride_bytes, 0xB00000u, s0, r, l, err); xt_l32i(buf, pos, stride_bytes, d, s0, 0, err); if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err); break; }
        case 30u: { uint8_t l = rread(s0, in.lhs), r = rread(s1, in.rhs); emit_u24_le(buf, pos, stride_bytes, 0x004002u | ((uint32_t)r << 4) | ((uint32_t)l << 8), err); break; }
        case 43u: { uint8_t l = rread(s0, in.lhs), r = rread(s1, in.rhs); emit_u24_le(buf, pos, stride_bytes, 0x005002u | ((uint32_t)r << 4) | ((uint32_t)l << 8), err); break; }
        case 32u: { uint8_t l = rread(s0, in.lhs), r = rread(s1, in.rhs); xt_s32i(buf, pos, stride_bytes, r, l, 0, err); break; }
        case 28u: { uint8_t l = rread(s0, in.lhs), r = rread(s1, in.rhs); xt_rrr(buf, pos, stride_bytes, 0xB00000u, s0, r, l, err); uint8_t vr = rread(s1, in.dst); xt_s32i(buf, pos, stride_bytes, vr, s0, 0, err); break; }
        case 20u: {
            uint32_t lbl = (uint32_t)in.imm;
            if (lbl < 64u) { lpos[lbl] = pos; label_seen_mask |= (1ull << lbl); }
            break;
        }
        case 21u: {
            uint32_t lbl = (uint32_t)in.imm;
            if (lbl < 64u) {
                if ((label_seen_mask >> lbl) & 1ull) {
                    int32_t rel = (int32_t)lpos[lbl] - (int32_t)(pos + 4u);
                    emit_u24_le(buf, pos, stride_bytes, xt_enc_j(rel), err);
                } else {
                    if (n_fx < 64u) { fx_pos[n_fx] = pos; fx_lbl[n_fx] = (uint8_t)lbl; fx_kind[n_fx] = 0u; fx_s[n_fx] = 0u; fx_t[n_fx] = 0u; fx_sub[n_fx] = 0u; n_fx++; }
                    else err = 5u;
                    emit_u24_le(buf, pos, stride_bytes, xt_enc_j(0), err);
                }
            }
            break;
        }
        case 22u: {
            uint32_t lbl = (uint32_t)in.imm;
            uint8_t l = rread(s0, in.lhs);
            if (lbl < 64u) {
                if ((label_seen_mask >> lbl) & 1ull) {
                    int32_t rel = (int32_t)lpos[lbl] - (int32_t)(pos + 4u);
                    if (rel >= -2048 && rel <= 2047) emit_u24_le(buf, pos, stride_bytes, xt_enc_bz(false, l, rel), err);
                    else {
                        emit_u16_le(buf, pos, stride_bytes, xt_enc_bz_n(true, l, 1), err);
                        int32_t jrel = (int32_t)lpos[lbl] - (int32_t)(pos + 4u);
                        emit_u24_le(buf, pos, stride_bytes, xt_enc_j(jrel), err);
                    }
                } else if (xt_lbl_inst[lbl] != 0xFFFFFFFFu && xt_can_short_fwd_bz_n(insts, fn.inst_offset, k, xt_lbl_inst[lbl], has_spills)) {
                    if (n_fx < 64u) { fx_pos[n_fx] = pos; fx_lbl[n_fx] = (uint8_t)lbl; fx_kind[n_fx] = 3u; fx_s[n_fx] = l; fx_t[n_fx] = 0u; fx_sub[n_fx] = 0u; n_fx++; }
                    else err = 5u;
                    emit_u16_le(buf, pos, stride_bytes, xt_enc_bz_n(false, l, 0), err);
                } else {
                    if (n_fx < 64u) { fx_pos[n_fx] = pos; fx_lbl[n_fx] = (uint8_t)lbl; fx_kind[n_fx] = 1u; fx_s[n_fx] = l; fx_t[n_fx] = 0u; fx_sub[n_fx] = 0u; n_fx++; }
                    else err = 5u;
                    emit_u24_le(buf, pos, stride_bytes, xt_enc_bz(false, l, 0), err);
                }
            }
            break;
        }
        case 53u: case 54u: case 55u: {
            uint8_t d = dreg(in.dst), l = rread(s0, in.lhs), r = rread(s1, in.rhs);
            emit_u24_le(buf, pos, stride_bytes, 0xFA0050u | ((uint32_t)l << 8), err); // wfr f0, l
            emit_u24_le(buf, pos, stride_bytes, 0xFA1050u | ((uint32_t)r << 8), err); // wfr f1, r
            uint32_t fp_op = (in.op == 53u) ? 0x0A0010u : ((in.op == 54u) ? 0x1A0010u : 0x2A0010u);
            emit_u24_le(buf, pos, stride_bytes, fp_op, err);
            emit_u24_le(buf, pos, stride_bytes, 0xFA0040u | ((uint32_t)d << 12), err); // rfr d, f0
            if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err);
            break;
        }
        case 57u: {
            uint8_t d = dreg(in.dst), l = rread(s0, in.lhs);
            emit_u24_le(buf, pos, stride_bytes, 0xCA0000u | ((uint32_t)l << 8), err);  // float.s f0, l, 0
            emit_u24_le(buf, pos, stride_bytes, 0xFA0040u | ((uint32_t)d << 12), err); // rfr d, f0
            if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err);
            break;
        }
        case 58u: {
            uint8_t d = dreg(in.dst), l = rread(s0, in.lhs);
            emit_u24_le(buf, pos, stride_bytes, 0xFA0050u | ((uint32_t)l << 8), err);  // wfr f0, l
            emit_u24_le(buf, pos, stride_bytes, 0x9A0000u | ((uint32_t)d << 12), err); // trunc.s d, f0, 0
            if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err);
            break;
        }
        case 59u: {
            uint8_t d = dreg(in.dst), l = rread(s0, in.lhs), r = rread(s1, in.rhs);
            emit_u24_le(buf, pos, stride_bytes, 0xFA0050u | ((uint32_t)l << 8), err); // wfr f0, l
            emit_u24_le(buf, pos, stride_bytes, 0xFA1050u | ((uint32_t)r << 8), err); // wfr f1, r
            emit_u24_le(buf, pos, stride_bytes, 0x4B0010u, err);                     // olt.s b0, f0, f1
            xt_movi(buf, pos, stride_bytes, d, 0, err);
            emit_u24_le(buf, pos, stride_bytes, 0x010076u, err);                     // bf b0, +1
            xt_movi(buf, pos, stride_bytes, d, 1, err);
            if (phys(in.dst) < 0) xt_s32i(buf, pos, stride_bytes, d, 1u, sdisp(in.dst), err);
            break;
        }
        case 23u: case 61u:
            load_into(2u, in.lhs);
            emit_u16_le(buf, pos, stride_bytes, 0xF01Du, err); // retw.n
            break;
        case 52u: {
            int8_t pl = phys(in.lhs), pr = phys(in.rhs);
            if (pr == 2 && pl == 3) {
                xt_mov_rr(buf, pos, stride_bytes, s0, 2u, err);
                xt_mov_rr(buf, pos, stride_bytes, 2u, 3u, err);
                xt_mov_rr(buf, pos, stride_bytes, 3u, s0, err);
            } else if (pr == 2) {
                load_into(3u, in.rhs);
                load_into(2u, in.lhs);
            } else {
                load_into(2u, in.lhs);
                load_into(3u, in.rhs);
            }
            emit_u16_le(buf, pos, stride_bytes, 0xF01Du, err); // retw.n
            break;
        }
        default:
            err = 6u;
            break;
        }
        k++;
    }

    if (!err) {
        for (uint32_t f = 0u; f < n_fx; ++f) {
            uint32_t p = fx_pos[f];
            int32_t rel = (int32_t)lpos[fx_lbl[f]] - (int32_t)(p + 4u);
            switch (fx_kind[f]) {
            case 0u: xt_patch_u24(buf, p, xt_enc_j(rel)); break;
            case 1u:
                if (rel < -2048 || rel > 2047) { err = 5u; break; }
                xt_patch_u24(buf, p, xt_enc_bz(false, fx_s[f], rel));
                break;
            case 2u:
                if (rel < -2048 || rel > 2047) { err = 5u; break; }
                xt_patch_u24(buf, p, xt_enc_bz(true, fx_s[f], rel));
                break;
            case 3u: {
                if (rel < 0 || rel > 63) { err = 5u; break; }
                uint16_t hw = xt_enc_bz_n(false, fx_s[f], rel);
                buf[p + 0u] = (uint8_t)(hw & 0xFFu); buf[p + 1u] = (uint8_t)((hw >> 8) & 0xFFu);
                break;
            }
            case 4u: {
                if (rel < 0 || rel > 63) { err = 5u; break; }
                uint16_t hw = xt_enc_bz_n(true, fx_s[f], rel);
                buf[p + 0u] = (uint8_t)(hw & 0xFFu); buf[p + 1u] = (uint8_t)((hw >> 8) & 0xFFu);
                break;
            }
            case 5u:
                if (rel < -128 || rel > 127) { err = 5u; break; }
                xt_patch_u24(buf, p, xt_enc_bcc(fx_sub[f], fx_s[f], fx_t[f], rel));
                break;
            case 6u:
                if (rel < -128 || rel > 127) { err = 5u; break; }
                xt_patch_u24(buf, p, xt_enc_b4(fx_sub[f], fx_s[f], (uint32_t)fx_t[f], rel));
                break;
            default: err = 5u; break;
            }
            if (err) break;
        }
    }

    meta_out[fid].code_offset = base_off;
    meta_out[fid].code_len = pos;
    meta_out[fid].status = err;
    meta_out[fid].reserved = 0u;
}

// ============================================================================
// Wave 23: 23rd GPU Kernel — Native AArch64 (ARM64 / AAPCS64) 64-bit Backend
// Byte-for-byte mirror of `crates/gpurustc-codegen/src/aarch64.rs`.
// ============================================================================

static __device__ __forceinline__ void aa_emit_u32(
    uint8_t *buf, uint32_t &pos, uint32_t stride, uint32_t w, uint32_t &err
) {
    if (pos + 4u > stride) { err = 5u; return; }
    buf[pos + 0u] = (uint8_t)(w & 0xFFu);
    buf[pos + 1u] = (uint8_t)((w >> 8) & 0xFFu);
    buf[pos + 2u] = (uint8_t)((w >> 16) & 0xFFu);
    buf[pos + 3u] = (uint8_t)((w >> 24) & 0xFFu);
    pos += 4u;
}

static __device__ __forceinline__ void aa_patch_u32(uint8_t *buf, uint32_t p, uint32_t w) {
    buf[p + 0u] = (uint8_t)(w & 0xFFu);
    buf[p + 1u] = (uint8_t)((w >> 8) & 0xFFu);
    buf[p + 2u] = (uint8_t)((w >> 16) & 0xFFu);
    buf[p + 3u] = (uint8_t)((w >> 24) & 0xFFu);
}

static __device__ __forceinline__ void aa_mov_rr(
    uint8_t *buf, uint32_t &pos, uint32_t stride, uint8_t rd, uint8_t rm, uint32_t &err
) {
    if (rd != rm) aa_emit_u32(buf, pos, stride, 0xAA0003E0u | ((uint32_t)rm << 16) | (uint32_t)rd, err);
}

static __device__ __forceinline__ void aa_ldr_sp(
    uint8_t *buf, uint32_t &pos, uint32_t stride, uint8_t rt, int32_t off, uint32_t &err
) {
    if (off < 0 || off > 32760 || (off & 7) != 0) { err = 5u; return; }
    uint32_t imm12 = ((uint32_t)off >> 3) & 0xFFFu;
    aa_emit_u32(buf, pos, stride, 0xF9400000u | (imm12 << 10) | (31u << 5) | (uint32_t)rt, err);
}

static __device__ __forceinline__ void aa_str_sp(
    uint8_t *buf, uint32_t &pos, uint32_t stride, uint8_t rt, int32_t off, uint32_t &err
) {
    if (off < 0 || off > 32760 || (off & 7) != 0) { err = 5u; return; }
    uint32_t imm12 = ((uint32_t)off >> 3) & 0xFFFu;
    aa_emit_u32(buf, pos, stride, 0xF9000000u | (imm12 << 10) | (31u << 5) | (uint32_t)rt, err);
}

static __device__ __forceinline__ void aa_stp_sp(
    uint8_t *buf, uint32_t &pos, uint32_t stride, uint8_t rt1, uint8_t rt2, int32_t off, uint32_t &err
) {
    uint32_t imm7 = ((uint32_t)(off >> 3)) & 0x7Fu;
    aa_emit_u32(buf, pos, stride, 0xA9000000u | (imm7 << 15) | ((uint32_t)rt2 << 10) | (31u << 5) | (uint32_t)rt1, err);
}

static __device__ __forceinline__ void aa_ldp_sp(
    uint8_t *buf, uint32_t &pos, uint32_t stride, uint8_t rt1, uint8_t rt2, int32_t off, uint32_t &err
) {
    uint32_t imm7 = ((uint32_t)(off >> 3)) & 0x7Fu;
    aa_emit_u32(buf, pos, stride, 0xA9400000u | (imm7 << 15) | ((uint32_t)rt2 << 10) | (31u << 5) | (uint32_t)rt1, err);
}

static __device__ __forceinline__ void aa_li64(
    uint8_t *buf, uint32_t &pos, uint32_t stride, uint8_t rd, uint64_t val, uint32_t &err
) {
    uint32_t h0 = (uint32_t)(val & 0xFFFFull);
    uint32_t h1 = (uint32_t)((val >> 16) & 0xFFFFull);
    uint32_t h2 = (uint32_t)((val >> 32) & 0xFFFFull);
    uint32_t h3 = (uint32_t)((val >> 48) & 0xFFFFull);
    uint32_t zc = (h0 == 0u) + (h1 == 0u) + (h2 == 0u) + (h3 == 0u);
    uint32_t oc = (h0 == 0xFFFFu) + (h1 == 0xFFFFu) + (h2 == 0xFFFFu) + (h3 == 0xFFFFu);
    if (oc > zc) {
        uint64_t inv = ~val;
        bool first = true;
        for (uint32_t hw = 0u; hw < 4u; ++hw) {
            uint32_t chunk = (uint32_t)((val >> (hw * 16u)) & 0xFFFFull);
            if (chunk != 0xFFFFu) {
                if (first) {
                    uint32_t nchunk = (uint32_t)((inv >> (hw * 16u)) & 0xFFFFull);
                    aa_emit_u32(buf, pos, stride, 0x92800000u | (hw << 21) | (nchunk << 5) | (uint32_t)rd, err);
                    first = false;
                } else {
                    aa_emit_u32(buf, pos, stride, 0xF2800000u | (hw << 21) | (chunk << 5) | (uint32_t)rd, err);
                }
            }
        }
        if (first) aa_emit_u32(buf, pos, stride, 0x92800000u | (uint32_t)rd, err);
    } else {
        bool first = true;
        for (uint32_t hw = 0u; hw < 4u; ++hw) {
            uint32_t chunk = (uint32_t)((val >> (hw * 16u)) & 0xFFFFull);
            if (chunk != 0u) {
                if (first) {
                    aa_emit_u32(buf, pos, stride, 0xD2800000u | (hw << 21) | (chunk << 5) | (uint32_t)rd, err);
                    first = false;
                } else {
                    aa_emit_u32(buf, pos, stride, 0xF2800000u | (hw << 21) | (chunk << 5) | (uint32_t)rd, err);
                }
            }
        }
        if (first) aa_emit_u32(buf, pos, stride, 0xD2800000u | (uint32_t)rd, err);
    }
}

static __device__ __forceinline__ int32_t aa_cmp_cond(uint16_t op) {
    switch (op) {
    case 14u: return 0;  // CmpEq
    case 15u: return 1;  // CmpNe
    case 49u: return 2;  // CmpGeU
    case 46u: return 3;  // CmpLtU
    case 48u: return 8;  // CmpGtU
    case 47u: return 9;  // CmpLeU
    case 19u: return 10; // CmpGe
    case 16u: return 11; // CmpLt
    case 18u: return 12; // CmpGt
    case 17u: return 13; // CmpLe
    default: return -1;
    }
}

static __device__ __forceinline__ bool aa_fused_cmp_br(
    const GpuMirInst *insts, uint32_t off, uint32_t cnt, uint32_t k, const uint16_t *uses
) {
    if (k + 1u >= cnt) return false;
    GpuMirInst c = insts[off + k];
    GpuMirInst n = insts[off + k + 1u];
    return aa_cmp_cond(c.op) >= 0 && n.op == 22u && n.lhs == c.dst && c.dst < 64u && uses[c.dst] == 2u;
}

__global__ GPURUSTC_LAUNCH_BOUNDS_64 void k_mir_to_aarch64(
    const GpuMirFunc *funcs,
    const GpuMirInst *insts,
    uint32_t num_funcs,
    uint32_t abi,
    uint32_t stride_bytes,
    uint8_t *code_out,
    GpuCodegenMeta *meta_out
) {
    (void)abi;
    uint32_t fid = blockIdx.x * blockDim.x + threadIdx.x;
    if (fid >= num_funcs) return;

    GpuMirFunc fn = funcs[fid];
    uint32_t base_off = fid * stride_bytes;
    uint8_t *buf = code_out + base_off;
    uint32_t pos = 0u;
    uint32_t err = 0u;

    uint16_t reg_uses[64];
    uint32_t reg_score[64];
    int8_t vreg_phys[64];
    int16_t vreg_spill[64];
    for (int r = 0; r < 64; ++r) {
        reg_uses[r] = 0u; reg_score[r] = 0u; vreg_phys[r] = -1; vreg_spill[r] = -1;
    }
    uint32_t lbl_idx[64], loop_end[64];
    for (int l = 0; l < 64; ++l) { lbl_idx[l] = 0xFFFFFFFFu; loop_end[l] = 0xFFFFFFFFu; }

    bool has_call = false;
    for (uint32_t k = 0u; k < fn.inst_count; ++k) {
        GpuMirInst in = insts[fn.inst_offset + k];
        if (in.op == 26u) has_call = true;
        if (in.op == 20u && in.imm >= 0 && in.imm < 64) lbl_idx[in.imm] = k;
        else if ((in.op == 21u || in.op == 22u) && in.imm >= 0 && in.imm < 64) {
            uint32_t st = lbl_idx[in.imm];
            if (st != 0xFFFFFFFFu && st < k && st < 64u) loop_end[st] = k;
        }
    }

    auto add_use = [&](uint16_t r, uint32_t depth) {
        if (r < 64u) {
            if (reg_uses[r] < 65535u) reg_uses[r]++;
            uint32_t w = (depth == 0u) ? 1u : (depth == 1u ? 8u : 32u);
            reg_score[r] += w;
        }
    };

    uint32_t depth = 0u;
    for (uint32_t k = 0u; k < fn.inst_count; ++k) {
        if (k < 64u && loop_end[k] != 0xFFFFFFFFu) depth++;
        GpuMirInst in = insts[fn.inst_offset + k];
        uint16_t op = in.op;
        if (op == 0u || op == 20u || op == 21u || op == 50u) {
        } else if (op == 1u || op == 24u || op == 60u) {
            add_use(in.dst, depth);
        } else if (op == 22u || op == 23u || op == 61u || op == 25u) {
            add_use(in.lhs, depth);
        } else if (op == 2u || op == 13u || op == 27u || op == 31u || op == 42u || op == 29u || op == 41u || op == 37u || op == 38u || op == 57u || op == 58u || op == 26u) {
            add_use(in.dst, depth);
            if (op != 26u) add_use(in.lhs, depth);
        } else if (op == 28u || op == 32u || op == 43u || op == 30u || op == 52u) {
            add_use(in.lhs, depth);
            add_use(in.rhs, depth);
        } else {
            add_use(in.dst, depth);
            add_use(in.lhs, depth);
            add_use(in.rhs, depth);
        }
        if (depth > 0u) {
            for (int l = 0; l < 64; ++l) {
                if (loop_end[l] == k) { depth--; break; }
            }
        }
    }

    uint16_t def_cnt[64];
    int64_t gconst_val[64];
    uint64_t is_const_def = 0ull;
    for (int r = 0; r < 64; ++r) { def_cnt[r] = 0u; gconst_val[r] = 0LL; }
    for (uint32_t k = 0u; k < fn.inst_count; ++k) {
        GpuMirInst in = insts[fn.inst_offset + k];
        uint16_t op = in.op;
        bool has_dst = !(op == 0u || op == 20u || op == 21u || op == 50u || op == 22u
            || op == 23u || op == 61u || op == 52u || op == 25u
            || op == 28u || op == 32u || op == 43u || op == 30u);
        if (has_dst && in.dst < 64u) {
            if (def_cnt[in.dst] < 65535u) def_cnt[in.dst]++;
            if (op == 1u) {
                is_const_def |= (1ull << in.dst);
                gconst_val[in.dst] = in.imm;
            }
        }
    }
    uint64_t gconst_mask = 0ull;
    for (int r = 0; r < 64; ++r) {
        if (def_cnt[r] == 1u && (((is_const_def >> r) & 1ull) != 0ull) && reg_uses[r] >= 2u) {
            gconst_mask |= (1ull << r);
        }
    }
    for (uint32_t k = 0u; k < fn.inst_count; ++k) {
        GpuMirInst in = insts[fn.inst_offset + k];
        uint16_t op = in.op;
        if (op == 0u || op == 20u || op == 21u || op == 50u || op == 1u || op == 24u || op == 60u || op == 26u) continue;
        if (in.lhs < 64u) gconst_mask &= ~(1ull << in.lhs);
        bool has_rhs = !(op == 22u || op == 23u || op == 61u || op == 25u
            || op == 2u || op == 13u || op == 27u || op == 31u || op == 42u || op == 29u
            || op == 41u || op == 37u || op == 38u || op == 57u || op == 58u);
        if (has_rhs && in.rhs < 64u && (((gconst_mask >> in.rhs) & 1ull) != 0ull)) {
            int64_t v = gconst_val[in.rhs];
            bool ok = false;
            if (op == 11u || op == 12u || op == 40u) ok = (v >= 1LL && v <= 63LL);
            else if (op == 3u || op == 4u || aa_cmp_cond(op) >= 0) ok = (v >= 0LL && v <= 4095LL);
            if (!ok) gconst_mask &= ~(1ull << in.rhs);
        }
    }

    uint64_t skip_mask = gconst_mask;
    for (uint32_t k = 0u; k < fn.inst_count; ++k) {
        if (aa_fused_cmp_br(insts, fn.inst_offset, fn.inst_count, k, reg_uses)) {
            uint16_t d = insts[fn.inst_offset + k].dst;
            if (d < 64u) skip_mask |= (1ull << d);
        }
    }

    int8_t pool_start = has_call ? 19 : 0;
    int32_t pool_count = has_call ? 10 : 16;
    uint32_t used_phys_mask = 0u;
    if (!has_call) {
        for (uint32_t k = 0u; k < fn.inst_count; ++k) {
            GpuMirInst in = insts[fn.inst_offset + k];
            if ((in.op == 24u || in.op == 60u) && in.imm >= 0 && in.imm <= 7 && in.dst < 64u) {
                int r = (int)in.dst;
                int p = (int)in.imm;
                if (vreg_phys[r] < 0 && ((used_phys_mask >> p) & 1u) == 0u && (((skip_mask >> r) & 1ull) == 0ull)) {
                    vreg_phys[r] = (int8_t)p;
                    used_phys_mask |= (1u << p);
                }
            }
        }
    }

    int8_t next_p = pool_start;
    while (true) {
        while ((int32_t)next_p < (int32_t)pool_start + pool_count && ((used_phys_mask >> next_p) & 1u) != 0u) next_p++;
        if ((int32_t)next_p >= (int32_t)pool_start + pool_count) break;
        int best_r = -1;
        uint32_t best_s = 0u;
        for (int r = 0; r < 64; ++r) {
            if (reg_uses[r] > 0u && (((skip_mask >> r) & 1ull) == 0ull) && vreg_phys[r] < 0 && reg_score[r] > best_s) {
                best_s = reg_score[r];
                best_r = r;
            }
        }
        if (best_r < 0) break;
        vreg_phys[best_r] = next_p;
        used_phys_mask |= (1u << next_p);
        next_p++;
    }

    int32_t n_spills = 0;
    for (int r = 0; r < 64; ++r) {
        if (reg_uses[r] > 0u && (((skip_mask >> r) & 1ull) == 0ull) && vreg_phys[r] < 0) {
            vreg_spill[r] = (int16_t)n_spills;
            n_spills++;
        }
    }
    int32_t extra = (fn.reg_count > 64u) ? ((int32_t)fn.reg_count - 64) : 0;
    int32_t total_spills = n_spills + extra;
    int32_t save_bytes = has_call ? 96 : 0;
    int32_t frame_sz = (save_bytes + total_spills * 8 + 15) & ~15;
    if (frame_sz > 4095 || (total_spills > 0 && save_bytes + (total_spills - 1) * 8 > 32760)) {
        meta_out[fid].code_offset = base_off;
        meta_out[fid].code_len = 0u;
        meta_out[fid].status = 5u;
        meta_out[fid].reserved = 0u;
        return;
    }

    const uint8_t IP0 = 16u, IP1 = 17u;
    auto phys = [&](uint16_t r) -> int8_t { return (r < 64u) ? vreg_phys[r] : (int8_t)-1; };
    auto soff = [&](uint16_t r) -> int32_t {
        int32_t slot = (r < 64u) ? (int32_t)vreg_spill[r] : (total_spills - ((int32_t)r - 64) - 1);
        if (slot < 0) slot = 0;
        return save_bytes + slot * 8;
    };
    auto dreg = [&](uint16_t r) -> uint8_t { int8_t p = phys(r); return (p >= 0) ? (uint8_t)p : IP0; };
    auto rread = [&](uint8_t sc, uint16_t r) -> uint8_t {
        int8_t p = phys(r);
        if (p >= 0) return (uint8_t)p;
        aa_ldr_sp(buf, pos, stride_bytes, sc, soff(r), err);
        return sc;
    };
    auto load_into = [&](uint8_t dst, uint16_t r) {
        int8_t p = phys(r);
        if (p >= 0) aa_mov_rr(buf, pos, stride_bytes, dst, (uint8_t)p, err);
        else aa_ldr_sp(buf, pos, stride_bytes, dst, soff(r), err);
    };
    auto emit_epi = [&]() {
        if (has_call) {
            aa_ldp_sp(buf, pos, stride_bytes, 29u, 30u, 0, err);
            aa_ldp_sp(buf, pos, stride_bytes, 19u, 20u, 16, err);
            aa_ldp_sp(buf, pos, stride_bytes, 21u, 22u, 32, err);
            aa_ldp_sp(buf, pos, stride_bytes, 23u, 24u, 48, err);
            aa_ldp_sp(buf, pos, stride_bytes, 25u, 26u, 64, err);
            aa_ldp_sp(buf, pos, stride_bytes, 27u, 28u, 80, err);
        }
        if (frame_sz > 0) aa_emit_u32(buf, pos, stride_bytes, 0x91000000u | (((uint32_t)frame_sz & 0xFFFu) << 10) | (31u << 5) | 31u, err);
        aa_emit_u32(buf, pos, stride_bytes, 0xD65F03C0u, err);
    };

    if (frame_sz > 0) aa_emit_u32(buf, pos, stride_bytes, 0xD1000000u | (((uint32_t)frame_sz & 0xFFFu) << 10) | (31u << 5) | 31u, err);
    if (has_call) {
        aa_stp_sp(buf, pos, stride_bytes, 29u, 30u, 0, err);
        aa_stp_sp(buf, pos, stride_bytes, 19u, 20u, 16, err);
        aa_stp_sp(buf, pos, stride_bytes, 21u, 22u, 32, err);
        aa_stp_sp(buf, pos, stride_bytes, 23u, 24u, 48, err);
        aa_stp_sp(buf, pos, stride_bytes, 25u, 26u, 64, err);
        aa_stp_sp(buf, pos, stride_bytes, 27u, 28u, 80, err);
    }

    for (uint32_t k = 0u; k < fn.inst_count; ++k) {
        GpuMirInst in = insts[fn.inst_offset + k];
        if (in.op == 24u || in.op == 60u) {
            if (in.imm < 0 || in.imm > 7) { err = 3u; break; }
            uint8_t src_reg = (uint8_t)in.imm;
            int8_t pd = phys(in.dst);
            if (pd >= 0) aa_mov_rr(buf, pos, stride_bytes, (uint8_t)pd, src_reg, err);
            else if (in.dst >= 64u || reg_uses[in.dst] > 0u) aa_str_sp(buf, pos, stride_bytes, src_reg, soff(in.dst), err);
        }
    }

    uint32_t lpos[64];
    for (int l = 0; l < 64; ++l) lpos[l] = 0u;
    uint32_t fx_pos[64], fx_aux[64];
    uint8_t fx_lbl[64], fx_kind[64];
    uint32_t n_fx = 0u;
    bool adj_imm_valid = false;
    int64_t adj_imm_val = 0LL;

    uint32_t k = 0u;
    while (k < fn.inst_count && !err) {
        GpuMirInst in = insts[fn.inst_offset + k];
        if (in.op == 1u && in.dst < 64u && (((gconst_mask >> in.dst) & 1ull) != 0ull)) {
            k++; continue;
        }
        if (!adj_imm_valid && in.op == 1u) {
            uint32_t nk = k + 1u;
            while (nk < fn.inst_count) {
                GpuMirInst sk = insts[fn.inst_offset + nk];
                if (sk.op == 1u && sk.dst < 64u && (((gconst_mask >> sk.dst) & 1ull) != 0ull)) nk++;
                else break;
            }
            if (nk < fn.inst_count) {
                GpuMirInst nxt = insts[fn.inst_offset + nk];
                if (nxt.rhs == in.dst && nxt.lhs != in.dst && nxt.dst == in.dst) {
                    bool ok = false;
                    if (nxt.op == 11u || nxt.op == 12u || nxt.op == 40u) ok = (in.imm >= 1LL && in.imm <= 63LL);
                    else if (nxt.op == 3u || nxt.op == 4u || aa_cmp_cond(nxt.op) >= 0) ok = (in.imm >= 0LL && in.imm <= 4095LL);
                    if (ok) {
                        adj_imm_valid = true; adj_imm_val = in.imm; k++; continue;
                    }
                }
            }
        }
        bool g_imm = (in.rhs < 64u) && (((gconst_mask >> in.rhs) & 1ull) != 0ull);
        bool use_imm = adj_imm_valid || g_imm;
        int64_t imm_val = adj_imm_valid ? adj_imm_val : (g_imm ? gconst_val[in.rhs] : 0LL);
        adj_imm_valid = false;

        if (aa_fused_cmp_br(insts, fn.inst_offset, fn.inst_count, k, reg_uses)) {
            uint32_t cond = (uint32_t)aa_cmp_cond(in.op);
            GpuMirInst br = insts[fn.inst_offset + k + 1u];
            uint32_t lbl = (uint32_t)br.imm;
            uint8_t l = rread(IP0, in.lhs);
            if (use_imm && imm_val == 0LL && (in.op == 14u || in.op == 15u)) {
                if (lbl < 64u) {
                    uint8_t fk = (in.op == 14u) ? 3u : 1u;
                    uint32_t base = (in.op == 14u) ? 0xB5000000u : 0xB4000000u;
                    if (n_fx < 64u) { fx_pos[n_fx] = pos; fx_lbl[n_fx] = (uint8_t)lbl; fx_kind[n_fx] = fk; fx_aux[n_fx] = (uint32_t)l; n_fx++; }
                    else err = 5u;
                    aa_emit_u32(buf, pos, stride_bytes, base | (uint32_t)l, err);
                }
            } else {
                if (use_imm) {
                    aa_emit_u32(buf, pos, stride_bytes, 0xF100001Fu | (((uint32_t)imm_val & 0xFFFu) << 10) | ((uint32_t)l << 5), err);
                } else {
                    uint8_t r = rread(IP1, in.rhs);
                    aa_emit_u32(buf, pos, stride_bytes, 0xEB00001Fu | ((uint32_t)r << 16) | ((uint32_t)l << 5), err);
                }
                if (lbl < 64u) {
                    if (n_fx < 64u) { fx_pos[n_fx] = pos; fx_lbl[n_fx] = (uint8_t)lbl; fx_kind[n_fx] = 2u; fx_aux[n_fx] = cond ^ 1u; n_fx++; }
                    else err = 5u;
                    aa_emit_u32(buf, pos, stride_bytes, 0x54000000u | (cond ^ 1u), err);
                }
            }
            k += 2u;
            continue;
        }

        if (use_imm && imm_val == 63LL && in.op == 12u && k + 2u < fn.inst_count && in.dst != in.lhs) {
            uint16_t m = in.dst, x = in.lhs;
            GpuMirInst i1 = insts[fn.inst_offset + k + 1u];
            GpuMirInst i2 = insts[fn.inst_offset + k + 2u];
            bool is_xor = (i1.op == 10u) && ((i1.lhs == x && i1.rhs == m) || (i1.lhs == m && i1.rhs == x)) && (i1.dst != m);
            bool is_sub = (i2.op == 4u) && (i2.lhs == i1.dst) && (i2.rhs == m);
            bool m_dead = (m == i2.dst) || (m < 64u && reg_uses[m] == 3u);
            bool t_dead = (i1.dst == i2.dst) || (i1.dst < 64u && reg_uses[i1.dst] == 2u);
            if (is_xor && is_sub && m_dead && t_dead) {
                uint8_t d = dreg(i2.dst), xl = rread(IP0, x);
                aa_emit_u32(buf, pos, stride_bytes, 0xF100001Fu | ((uint32_t)xl << 5), err);
                aa_emit_u32(buf, pos, stride_bytes, 0xDA800400u | ((uint32_t)xl << 16) | (10u << 12) | ((uint32_t)xl << 5) | (uint32_t)d, err);
                if (phys(i2.dst) < 0) aa_str_sp(buf, pos, stride_bytes, d, soff(i2.dst), err);
                k += 3u;
                continue;
            }
        }

        if (!use_imm && in.op == 5u && k + 1u < fn.inst_count) {
            GpuMirInst nxt = insts[fn.inst_offset + k + 1u];
            bool dead_after = (nxt.dst == in.dst) || (in.dst < 64u && reg_uses[in.dst] == 2u);
            bool ok_fuse = false, is_sub = false;
            uint16_t acc = 0u;
            if (dead_after && nxt.op == 3u && (nxt.lhs == in.dst || nxt.rhs == in.dst) && nxt.lhs != nxt.rhs) {
                acc = (nxt.lhs == in.dst) ? nxt.rhs : nxt.lhs;
                ok_fuse = true; is_sub = false;
            } else if (dead_after && nxt.op == 4u && nxt.rhs == in.dst && nxt.lhs != in.dst) {
                acc = nxt.lhs;
                ok_fuse = true; is_sub = true;
            }
            if (ok_fuse) {
                int8_t pa = phys(acc);
                if (pa >= 0) {
                    uint8_t d = dreg(nxt.dst), l = rread(IP0, in.lhs), r = rread(IP1, in.rhs);
                    uint32_t base = is_sub ? 0x9B008000u : 0x9B000000u;
                    aa_emit_u32(buf, pos, stride_bytes, base | ((uint32_t)r << 16) | ((uint32_t)pa << 10) | ((uint32_t)l << 5) | (uint32_t)d, err);
                    if (phys(nxt.dst) < 0) aa_str_sp(buf, pos, stride_bytes, d, soff(nxt.dst), err);
                    k += 2u;
                    continue;
                }
            }
        }

        switch (in.op) {
        case 0u: case 24u: case 60u: break;
        case 50u: aa_emit_u32(buf, pos, stride_bytes, 0xD5033BBFu, err); break;
        case 20u: if (in.imm >= 0 && in.imm < 64) lpos[in.imm] = pos; break;
        case 1u: {
            uint8_t d = dreg(in.dst);
            aa_li64(buf, pos, stride_bytes, d, (uint64_t)in.imm, err);
            if (phys(in.dst) < 0) aa_str_sp(buf, pos, stride_bytes, d, soff(in.dst), err);
            break;
        }
        case 2u:
            if (in.dst != in.lhs) {
                int8_t pd = phys(in.dst);
                if (pd >= 0) load_into((uint8_t)pd, in.lhs);
                else { uint8_t s = rread(IP0, in.lhs); aa_str_sp(buf, pos, stride_bytes, s, soff(in.dst), err); }
            }
            break;
        case 3u: case 4u: {
            uint8_t d = dreg(in.dst), l = rread(IP0, in.lhs);
            if (use_imm) {
                uint32_t base = (in.op == 3u) ? 0x91000000u : 0xD1000000u;
                aa_emit_u32(buf, pos, stride_bytes, base | (((uint32_t)imm_val & 0xFFFu) << 10) | ((uint32_t)l << 5) | (uint32_t)d, err);
            } else {
                uint8_t r = rread(IP1, in.rhs);
                uint32_t base = (in.op == 3u) ? 0x8B000000u : 0xCB000000u;
                aa_emit_u32(buf, pos, stride_bytes, base | ((uint32_t)r << 16) | ((uint32_t)l << 5) | (uint32_t)d, err);
            }
            if (phys(in.dst) < 0) aa_str_sp(buf, pos, stride_bytes, d, soff(in.dst), err);
            break;
        }
        case 5u: {
            uint8_t d = dreg(in.dst), l = rread(IP0, in.lhs), r = rread(IP1, in.rhs);
            aa_emit_u32(buf, pos, stride_bytes, 0x9B007C00u | ((uint32_t)r << 16) | ((uint32_t)l << 5) | (uint32_t)d, err);
            if (phys(in.dst) < 0) aa_str_sp(buf, pos, stride_bytes, d, soff(in.dst), err);
            break;
        }
        case 62u: {
            uint8_t d = dreg(in.dst), l = rread(IP0, in.lhs), r = rread(IP1, in.rhs);
            aa_emit_u32(buf, pos, stride_bytes, 0x9BC07C00u | ((uint32_t)r << 16) | ((uint32_t)l << 5) | (uint32_t)d, err);
            if (phys(in.dst) < 0) aa_str_sp(buf, pos, stride_bytes, d, soff(in.dst), err);
            break;
        }
        case 6u: case 44u: {
            uint8_t d = dreg(in.dst), l = rread(IP0, in.lhs), r = rread(IP1, in.rhs);
            uint32_t base = (in.op == 6u) ? 0x9AC00C00u : 0x9AC00800u;
            aa_emit_u32(buf, pos, stride_bytes, base | ((uint32_t)r << 16) | ((uint32_t)l << 5) | (uint32_t)d, err);
            if (phys(in.dst) < 0) aa_str_sp(buf, pos, stride_bytes, d, soff(in.dst), err);
            break;
        }
        case 7u: case 45u: {
            uint8_t d = dreg(in.dst), l = rread(IP0, in.lhs), r = rread(IP1, in.rhs);
            uint8_t q = (l != IP0 && r != IP0) ? IP0 : ((d != l && d != r) ? d : IP0);
            uint32_t base = (in.op == 7u) ? 0x9AC00C00u : 0x9AC00800u;
            if (q == l) {
                aa_emit_u32(buf, pos, stride_bytes, base | ((uint32_t)r << 16) | ((uint32_t)l << 5) | (uint32_t)IP0, err);
                aa_emit_u32(buf, pos, stride_bytes, 0x9B007C00u | ((uint32_t)r << 16) | ((uint32_t)IP0 << 5) | (uint32_t)IP0, err);
                aa_ldr_sp(buf, pos, stride_bytes, IP1, soff(in.lhs), err);
                aa_emit_u32(buf, pos, stride_bytes, 0xCB000000u | ((uint32_t)IP0 << 16) | ((uint32_t)IP1 << 5) | (uint32_t)d, err);
            } else {
                aa_emit_u32(buf, pos, stride_bytes, base | ((uint32_t)r << 16) | ((uint32_t)l << 5) | (uint32_t)q, err);
                aa_emit_u32(buf, pos, stride_bytes, 0x9B008000u | ((uint32_t)r << 16) | ((uint32_t)l << 10) | ((uint32_t)q << 5) | (uint32_t)d, err);
            }
            if (phys(in.dst) < 0) aa_str_sp(buf, pos, stride_bytes, d, soff(in.dst), err);
            break;
        }
        case 8u: case 9u: case 10u: case 51u: {
            uint8_t d = dreg(in.dst), l = rread(IP0, in.lhs), r = rread(IP1, in.rhs);
            uint32_t base = (in.op == 8u) ? 0x8A000000u : ((in.op == 9u) ? 0xAA000000u : ((in.op == 10u) ? 0xCA000000u : 0x8A200000u));
            aa_emit_u32(buf, pos, stride_bytes, base | ((uint32_t)r << 16) | ((uint32_t)l << 5) | (uint32_t)d, err);
            if (phys(in.dst) < 0) aa_str_sp(buf, pos, stride_bytes, d, soff(in.dst), err);
            break;
        }
        case 11u: case 12u: case 40u: {
            uint8_t d = dreg(in.dst), l = rread(IP0, in.lhs);
            if (use_imm) {
                uint32_t s = (uint32_t)imm_val & 63u;
                uint32_t w = (in.op == 11u)
                    ? (0xD3400000u | (((64u - s) & 63u) << 16) | (((63u - s) & 63u) << 10) | ((uint32_t)l << 5) | (uint32_t)d)
                    : ((in.op == 12u)
                        ? (0x9340FC00u | (s << 16) | ((uint32_t)l << 5) | (uint32_t)d)
                        : (0xD340FC00u | (s << 16) | ((uint32_t)l << 5) | (uint32_t)d));
                aa_emit_u32(buf, pos, stride_bytes, w, err);
            } else {
                uint8_t r = rread(IP1, in.rhs);
                uint32_t base = (in.op == 11u) ? 0x9AC02000u : ((in.op == 12u) ? 0x9AC02800u : 0x9AC02400u);
                aa_emit_u32(buf, pos, stride_bytes, base | ((uint32_t)r << 16) | ((uint32_t)l << 5) | (uint32_t)d, err);
            }
            if (phys(in.dst) < 0) aa_str_sp(buf, pos, stride_bytes, d, soff(in.dst), err);
            break;
        }
        case 13u: {
            uint8_t d = dreg(in.dst), l = rread(IP0, in.lhs);
            aa_emit_u32(buf, pos, stride_bytes, 0xCB0003E0u | ((uint32_t)l << 16) | (uint32_t)d, err);
            if (phys(in.dst) < 0) aa_str_sp(buf, pos, stride_bytes, d, soff(in.dst), err);
            break;
        }
        case 41u: {
            uint8_t d = dreg(in.dst), l = rread(IP0, in.lhs);
            uint32_t sa = (uint32_t)in.imm & 31u;
            aa_emit_u32(buf, pos, stride_bytes, 0x13800000u | ((uint32_t)l << 16) | (sa << 10) | ((uint32_t)l << 5) | (uint32_t)d, err);
            if (phys(in.dst) < 0) aa_str_sp(buf, pos, stride_bytes, d, soff(in.dst), err);
            break;
        }
        case 14u: case 15u: case 16u: case 17u: case 18u: case 19u:
        case 46u: case 47u: case 48u: case 49u: {
            uint32_t cond = (uint32_t)aa_cmp_cond(in.op);
            uint8_t d = dreg(in.dst), l = rread(IP0, in.lhs);
            if (use_imm) {
                aa_emit_u32(buf, pos, stride_bytes, 0xF100001Fu | (((uint32_t)imm_val & 0xFFFu) << 10) | ((uint32_t)l << 5), err);
            } else {
                uint8_t r = rread(IP1, in.rhs);
                aa_emit_u32(buf, pos, stride_bytes, 0xEB00001Fu | ((uint32_t)r << 16) | ((uint32_t)l << 5), err);
            }
            aa_emit_u32(buf, pos, stride_bytes, 0x9A9F07E0u | ((cond ^ 1u) << 12) | (uint32_t)d, err);
            if (phys(in.dst) < 0) aa_str_sp(buf, pos, stride_bytes, d, soff(in.dst), err);
            break;
        }
        case 27u: case 31u: case 42u: case 29u: {
            uint8_t d = dreg(in.dst), ptr = rread(IP0, in.lhs);
            uint32_t base = (in.op == 27u) ? 0xF9400000u : ((in.op == 31u) ? 0xB9400000u : ((in.op == 42u) ? 0x79400000u : 0x39400000u));
            aa_emit_u32(buf, pos, stride_bytes, base | ((uint32_t)ptr << 5) | (uint32_t)d, err);
            if (phys(in.dst) < 0) aa_str_sp(buf, pos, stride_bytes, d, soff(in.dst), err);
            break;
        }
        case 28u: case 32u: case 43u: case 30u: {
            uint8_t ptr = rread(IP0, in.lhs), val = rread(IP1, in.rhs);
            uint32_t base = (in.op == 28u) ? 0xF9000000u : ((in.op == 32u) ? 0xB9000000u : ((in.op == 43u) ? 0x79000000u : 0x39000000u));
            aa_emit_u32(buf, pos, stride_bytes, base | ((uint32_t)ptr << 5) | (uint32_t)val, err);
            break;
        }
        case 21u:
            if (in.imm >= 0 && in.imm < 64) {
                if (n_fx < 64u) { fx_pos[n_fx] = pos; fx_lbl[n_fx] = (uint8_t)in.imm; fx_kind[n_fx] = 0u; fx_aux[n_fx] = 0u; n_fx++; }
                else err = 5u;
                aa_emit_u32(buf, pos, stride_bytes, 0x14000000u, err);
            }
            break;
        case 22u:
            if (in.imm >= 0 && in.imm < 64) {
                uint8_t l = rread(IP0, in.lhs);
                if (n_fx < 64u) { fx_pos[n_fx] = pos; fx_lbl[n_fx] = (uint8_t)in.imm; fx_kind[n_fx] = 1u; fx_aux[n_fx] = (uint32_t)l; n_fx++; }
                else err = 5u;
                aa_emit_u32(buf, pos, stride_bytes, 0xB4000000u | (uint32_t)l, err);
            }
            break;
        case 25u:
            if (in.imm < 0 || in.imm > 7) { err = 3u; break; }
            load_into((uint8_t)in.imm, in.lhs);
            break;
        case 26u: {
            if (in.imm < 0 || (uint64_t)in.imm >= (uint64_t)num_funcs) { err = 7u; break; }
            int64_t tgt = (int64_t)((uint32_t)in.imm * stride_bytes);
            int64_t cur = (int64_t)(base_off + pos);
            int64_t imm26 = (tgt - cur) >> 2;
            if (imm26 < -(1LL << 25) || imm26 >= (1LL << 25)) { err = 5u; break; }
            aa_emit_u32(buf, pos, stride_bytes, 0x94000000u | ((uint32_t)imm26 & 0x03FFFFFFu), err);
            int8_t pd = phys(in.dst);
            if (pd >= 0) aa_mov_rr(buf, pos, stride_bytes, (uint8_t)pd, 0u, err);
            else if (in.dst >= 64u || reg_uses[in.dst] > 0u) aa_str_sp(buf, pos, stride_bytes, 0u, soff(in.dst), err);
            break;
        }
        case 33u: case 34u: case 35u: case 36u: {
            uint8_t d = dreg(in.dst), l = rread(IP0, in.lhs), r = rread(IP1, in.rhs);
            aa_emit_u32(buf, pos, stride_bytes, 0x9E670000u | ((uint32_t)l << 5), err);
            aa_emit_u32(buf, pos, stride_bytes, 0x9E670001u | ((uint32_t)r << 5), err);
            uint32_t fp_op = (in.op == 33u) ? 0x1E612800u : ((in.op == 34u) ? 0x1E613800u : ((in.op == 35u) ? 0x1E610800u : 0x1E611800u));
            aa_emit_u32(buf, pos, stride_bytes, fp_op, err);
            aa_emit_u32(buf, pos, stride_bytes, 0x9E660000u | (uint32_t)d, err);
            if (phys(in.dst) < 0) aa_str_sp(buf, pos, stride_bytes, d, soff(in.dst), err);
            break;
        }
        case 37u: {
            uint8_t d = dreg(in.dst), l = rread(IP0, in.lhs);
            aa_emit_u32(buf, pos, stride_bytes, 0x9E620000u | ((uint32_t)l << 5), err);
            aa_emit_u32(buf, pos, stride_bytes, 0x9E660000u | (uint32_t)d, err);
            if (phys(in.dst) < 0) aa_str_sp(buf, pos, stride_bytes, d, soff(in.dst), err);
            break;
        }
        case 38u: {
            uint8_t d = dreg(in.dst), l = rread(IP0, in.lhs);
            aa_emit_u32(buf, pos, stride_bytes, 0x9E670000u | ((uint32_t)l << 5), err);
            aa_emit_u32(buf, pos, stride_bytes, 0x9E780000u | (uint32_t)d, err);
            if (phys(in.dst) < 0) aa_str_sp(buf, pos, stride_bytes, d, soff(in.dst), err);
            break;
        }
        case 39u: {
            uint8_t d = dreg(in.dst), l = rread(IP0, in.lhs), r = rread(IP1, in.rhs);
            aa_emit_u32(buf, pos, stride_bytes, 0x9E670000u | ((uint32_t)l << 5), err);
            aa_emit_u32(buf, pos, stride_bytes, 0x9E670001u | ((uint32_t)r << 5), err);
            aa_emit_u32(buf, pos, stride_bytes, 0x1E612000u, err);
            aa_emit_u32(buf, pos, stride_bytes, 0x9A9F57E0u | (uint32_t)d, err);
            if (phys(in.dst) < 0) aa_str_sp(buf, pos, stride_bytes, d, soff(in.dst), err);
            break;
        }
        case 53u: case 54u: case 55u: case 56u: {
            uint8_t d = dreg(in.dst), l = rread(IP0, in.lhs), r = rread(IP1, in.rhs);
            aa_emit_u32(buf, pos, stride_bytes, 0x1E270000u | ((uint32_t)l << 5), err);
            aa_emit_u32(buf, pos, stride_bytes, 0x1E270001u | ((uint32_t)r << 5), err);
            uint32_t fp_op = (in.op == 53u) ? 0x1E212800u : ((in.op == 54u) ? 0x1E213800u : ((in.op == 55u) ? 0x1E210800u : 0x1E211800u));
            aa_emit_u32(buf, pos, stride_bytes, fp_op, err);
            aa_emit_u32(buf, pos, stride_bytes, 0x1E260000u | (uint32_t)d, err);
            if (phys(in.dst) < 0) aa_str_sp(buf, pos, stride_bytes, d, soff(in.dst), err);
            break;
        }
        case 57u: {
            uint8_t d = dreg(in.dst), l = rread(IP0, in.lhs);
            aa_emit_u32(buf, pos, stride_bytes, 0x1E220000u | ((uint32_t)l << 5), err);
            aa_emit_u32(buf, pos, stride_bytes, 0x1E260000u | (uint32_t)d, err);
            if (phys(in.dst) < 0) aa_str_sp(buf, pos, stride_bytes, d, soff(in.dst), err);
            break;
        }
        case 58u: {
            uint8_t d = dreg(in.dst), l = rread(IP0, in.lhs);
            aa_emit_u32(buf, pos, stride_bytes, 0x1E270000u | ((uint32_t)l << 5), err);
            aa_emit_u32(buf, pos, stride_bytes, 0x1E380000u | (uint32_t)d, err);
            if (phys(in.dst) < 0) aa_str_sp(buf, pos, stride_bytes, d, soff(in.dst), err);
            break;
        }
        case 59u: {
            uint8_t d = dreg(in.dst), l = rread(IP0, in.lhs), r = rread(IP1, in.rhs);
            aa_emit_u32(buf, pos, stride_bytes, 0x1E270000u | ((uint32_t)l << 5), err);
            aa_emit_u32(buf, pos, stride_bytes, 0x1E270001u | ((uint32_t)r << 5), err);
            aa_emit_u32(buf, pos, stride_bytes, 0x1E212000u, err);
            aa_emit_u32(buf, pos, stride_bytes, 0x9A9F57E0u | (uint32_t)d, err);
            if (phys(in.dst) < 0) aa_str_sp(buf, pos, stride_bytes, d, soff(in.dst), err);
            break;
        }
        case 23u: case 61u:
            load_into(0u, in.lhs);
            emit_epi();
            break;
        case 52u: {
            int8_t pl = phys(in.lhs), pr = phys(in.rhs);
            if (pr == 0 && pl == 1) {
                aa_mov_rr(buf, pos, stride_bytes, IP0, 0u, err);
                aa_mov_rr(buf, pos, stride_bytes, 0u, 1u, err);
                aa_mov_rr(buf, pos, stride_bytes, 1u, IP0, err);
            } else if (pr == 0) {
                load_into(1u, in.rhs);
                load_into(0u, in.lhs);
            } else {
                load_into(0u, in.lhs);
                load_into(1u, in.rhs);
            }
            emit_epi();
            break;
        }
        default: err = 6u; break;
        }
        k++;
    }

    if (!err) {
        for (uint32_t f = 0u; f < n_fx; ++f) {
            uint32_t p = fx_pos[f];
            int32_t imm = ((int32_t)lpos[fx_lbl[f]] - (int32_t)p) >> 2;
            switch (fx_kind[f]) {
            case 0u:
                aa_patch_u32(buf, p, 0x14000000u | ((uint32_t)imm & 0x03FFFFFFu));
                break;
            case 1u:
                if (imm < -(1 << 18) || imm >= (1 << 18)) { err = 5u; break; }
                aa_patch_u32(buf, p, 0xB4000000u | (((uint32_t)imm & 0x7FFFFu) << 5) | fx_aux[f]);
                break;
            case 2u:
                if (imm < -(1 << 18) || imm >= (1 << 18)) { err = 5u; break; }
                aa_patch_u32(buf, p, 0x54000000u | (((uint32_t)imm & 0x7FFFFu) << 5) | fx_aux[f]);
                break;
            case 3u:
                if (imm < -(1 << 18) || imm >= (1 << 18)) { err = 5u; break; }
                aa_patch_u32(buf, p, 0xB5000000u | (((uint32_t)imm & 0x7FFFFu) << 5) | fx_aux[f]);
                break;
            default: err = 5u; break;
            }
            if (err) break;
        }
    }

    meta_out[fid].code_offset = base_off;
    meta_out[fid].code_len = pos;
    meta_out[fid].status = err;
    meta_out[fid].reserved = 0u;
}

} // extern "C"
