// Real-world 4x4 integer DCT & SAD video-encoder kernel benchmark
// (modeled after GCL6 / H.264-style 4x4 forward integer butterfly + SAD + quantization).
// Compiles identically under both `rustc` and `gpurustc` with exact bit-for-bit
// identical i64 outputs.

pub fn sad_4x4(src_seed: i64, ref_seed: i64, stride: i64, bias: i64) -> i64 {
    let mut sad: i64 = 0;
    let mut s: i64 = src_seed & 0x7FFFFFFF;
    let mut r: i64 = ref_seed & 0x7FFFFFFF;
    let mut row: i64 = 0;

    while row < 4 {
        let mut col: i64 = 0;
        while col < 4 {
            let p_src: i64 = (s + row * stride + col * 13) & 255;
            let p_ref: i64 = (r + row * stride + col * 11 + bias) & 255;
            let mut diff: i64 = p_src - p_ref;
            if diff < 0 {
                diff = -diff;
            }
            sad += diff;
            s = (s * 1103515245 + 12345) & 0x7FFFFFFF;
            r = (r * 1103515245 + 54321) & 0x7FFFFFFF;
            col += 1;
        }
        row += 1;
    }

    return sad;
}

pub fn dct_energy_4x4(dc_base: i64, h_grad: i64, v_grad: i64, quant: i64) -> i64 {
    // 2D separable 4x4 integer forward DCT with basis:
    //   [ 1,  1,  1,  1 ]
    //   [ 2,  1, -1, -2 ]
    //   [ 1, -1, -1,  1 ]
    //   [ 1, -2,  2, -1 ]
    // Computes horizontal 1D butterfly per row, projects onto vertical basis,
    // and sums dead-zone quantized L1 energy across all 16 coefficients.
    let mut q: i64 = quant;
    if q <= 0 {
        q = 1;
    }

    let mut v0_c0: i64 = 0;
    let mut v0_c1: i64 = 0;
    let mut v0_c2: i64 = 0;
    let mut v0_c3: i64 = 0;

    let mut v1_c0: i64 = 0;
    let mut v1_c1: i64 = 0;
    let mut v1_c2: i64 = 0;
    let mut v1_c3: i64 = 0;

    let mut v2_c0: i64 = 0;
    let mut v2_c1: i64 = 0;
    let mut v2_c2: i64 = 0;
    let mut v2_c3: i64 = 0;

    let mut v3_c0: i64 = 0;
    let mut v3_c1: i64 = 0;
    let mut v3_c2: i64 = 0;
    let mut v3_c3: i64 = 0;

    let mut row: i64 = 0;
    while row < 4 {
        let base: i64 = dc_base + row * v_grad;
        let x0: i64 = ((base) & 255) - 128;
        let x1: i64 = ((base + h_grad) & 255) - 128;
        let x2: i64 = ((base + h_grad * 2) & 255) - 128;
        let x3: i64 = ((base + h_grad * 3) & 255) - 128;

        // Horizontal 1D butterfly
        let s0: i64 = x0 + x3;
        let s1: i64 = x1 + x2;
        let d0: i64 = x0 - x3;
        let d1: i64 = x1 - x2;

        let t0: i64 = s0 + s1;
        let t2: i64 = s0 - s1;
        let t1: i64 = (d0 << 1) + d1;
        let t3: i64 = d0 - (d1 << 1);

        // Vertical basis weights for this row
        let mut w1: i64 = 2;
        let mut w2: i64 = 1;
        let mut w3: i64 = 1;
        if row == 1 {
            w1 = 1;
            w2 = -1;
            w3 = -2;
        } else if row == 2 {
            w1 = -1;
            w2 = -1;
            w3 = 2;
        } else if row == 3 {
            w1 = -2;
            w2 = 1;
            w3 = -1;
        }

        v0_c0 += t0;
        v0_c1 += t1;
        v0_c2 += t2;
        v0_c3 += t3;

        v1_c0 += t0 * w1;
        v1_c1 += t1 * w1;
        v1_c2 += t2 * w1;
        v1_c3 += t3 * w1;

        v2_c0 += t0 * w2;
        v2_c1 += t1 * w2;
        v2_c2 += t2 * w2;
        v2_c3 += t3 * w2;

        v3_c0 += t0 * w3;
        v3_c1 += t1 * w3;
        v3_c2 += t2 * w3;
        v3_c3 += t3 * w3;

        row += 1;
    }

    // Fold absolute values of all 16 2D-DCT coefficients via 4-step loop
    let mut energy: i64 = 0;
    let mut k: i64 = 0;
    while k < 4 {
        let mut a: i64 = v0_c0;
        let mut b: i64 = v0_c1;
        let mut c: i64 = v0_c2;
        let mut d: i64 = v0_c3;
        if k == 1 {
            a = v1_c0;
            b = v1_c1;
            c = v1_c2;
            d = v1_c3;
        } else if k == 2 {
            a = v2_c0;
            b = v2_c1;
            c = v2_c2;
            d = v2_c3;
        } else if k == 3 {
            a = v3_c0;
            b = v3_c1;
            c = v3_c2;
            d = v3_c3;
        }
        if a < 0 { a = -a; }
        if b < 0 { b = -b; }
        if c < 0 { c = -c; }
        if d < 0 { d = -d; }
        energy += (a / q) + (b / q) + (c / q) + (d / q);
        k += 1;
    }

    return energy;
}

pub fn bench_video_kernel(iters: i64, seed: i64) -> i64 {
    let mut acc: i64 = 0;
    let mut s: i64 = (seed ^ 0x13579BDF) & 0x7FFFFFFF;
    let mut it: i64 = 0;

    while it < iters {
        let mut sad: i64 = 0;
        let mut v0: i64 = 0;
        let mut v1: i64 = 0;
        let mut v2: i64 = 0;
        let mut v3: i64 = 0;

        let mut row: i64 = 0;
        while row < 4 {
            // Generate 4 residual pixels (src - pred) in [-255, 255]
            let s0: i64 = s & 255;
            let r0: i64 = (s >> 8) & 255;
            let s1: i64 = (s >> 16) & 255;
            let r1: i64 = ((s >> 23) ^ row) & 255;
            s = (s * 1103515245 + 12345) & 0x7FFFFFFF;
            let s2: i64 = s & 255;
            let r2: i64 = (s >> 8) & 255;
            let s3: i64 = (s >> 16) & 255;
            let r3: i64 = ((s >> 23) + row) & 255;
            s = (s * 1103515245 + 12345) & 0x7FFFFFFF;

            let e0: i64 = s0 - r0;
            let e1: i64 = s1 - r1;
            let e2: i64 = s2 - r2;
            let e3: i64 = s3 - r3;

            // 4-pixel SAD contribution
            let mut a0: i64 = e0;
            let mut a1: i64 = e1;
            let mut a2: i64 = e2;
            let mut a3: i64 = e3;
            if a0 < 0 { a0 = -a0; }
            if a1 < 0 { a1 = -a1; }
            if a2 < 0 { a2 = -a2; }
            if a3 < 0 { a3 = -a3; }
            sad += a0 + a1 + a2 + a3;

            // Horizontal 4-point integer DCT butterfly
            let p0: i64 = e0 + e3;
            let p1: i64 = e1 + e2;
            let m0: i64 = e0 - e3;
            let m1: i64 = e1 - e2;

            let t0: i64 = p0 + p1;
            let t2: i64 = p0 - p1;
            let t1: i64 = (m0 << 1) + m1;
            let t3: i64 = m0 - (m1 << 1);

            // Row energy summary fed into vertical 4-point butterfly
            let mut u0: i64 = t0;
            let mut u1: i64 = t1;
            let mut u2: i64 = t2;
            let mut u3: i64 = t3;
            if u0 < 0 { u0 = -u0; }
            if u1 < 0 { u1 = -u1; }
            if u2 < 0 { u2 = -u2; }
            if u3 < 0 { u3 = -u3; }
            let row_e: i64 = (u0 + u1 + u2 + u3) >> 2;

            if row == 0 {
                v0 = row_e;
            } else if row == 1 {
                v1 = row_e;
            } else if row == 2 {
                v2 = row_e;
            } else {
                v3 = row_e;
            }
            row += 1;
        }

        // Vertical 4-point integer DCT butterfly on row energies
        let vp0: i64 = v0 + v3;
        let vp1: i64 = v1 + v2;
        let vm0: i64 = v0 - v3;
        let vm1: i64 = v1 - v2;

        let mut c0: i64 = vp0 + vp1;
        let mut c2: i64 = vp0 - vp1;
        let mut c1: i64 = (vm0 << 1) + vm1;
        let mut c3: i64 = vm0 - (vm1 << 1);
        if c0 < 0 { c0 = -c0; }
        if c1 < 0 { c1 = -c1; }
        if c2 < 0 { c2 = -c2; }
        if c3 < 0 { c3 = -c3; }

        let rd_cost: i64 = sad + ((c0 + c1 + c2 + c3) >> 3);
        acc = (acc + rd_cost) & 0x7FFFFFFFFFFFFFFF;
        it += 1;
    }

    return acc;
}
