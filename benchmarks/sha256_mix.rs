// Real-world 64-round SHA-256-style bitwise compression & mixing benchmark.
// Compiles identically under both `rustc` and `gpurustc` with exact bit-for-bit
// identical i64 outputs (all 32-bit state words masked to 0..=0xFFFF_FFFF so
// arithmetic/logical right shifts and additions never overflow signed i64).

pub fn sha256_compress_block(seed: i64, msg0: i64, msg1: i64, msg2: i64) -> i64 {
    let m32: i64 = 0xFFFFFFFF;

    let mut a: i64 = (0x6a09e667 ^ seed) & m32;
    let mut b: i64 = (0xbb67ae85 ^ msg0) & m32;
    let mut c: i64 = (0x3c6ef372 ^ msg1) & m32;
    let mut d: i64 = (0xa54ff53a ^ msg2) & m32;
    let mut e: i64 = 0x510e527f;
    let mut f: i64 = 0x9b05688c;
    let mut g: i64 = 0x1f83d9ab;
    let mut h: i64 = 0x5be0cd19;

    let mut w0: i64 = (msg0 + 0x428a2f98) & m32;
    let mut w1: i64 = (msg1 + 0x71374491) & m32;
    let mut w2: i64 = (msg2 + 0xb5c0fbcf) & m32;
    let mut w3: i64 = ((seed ^ msg0 ^ msg1 ^ msg2) + 0xe9b5dba5) & m32;
    let mut k: i64 = 0x428a2f98;

    let mut r: i64 = 0;
    while r < 64 {
        // Sigma1(e) = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25)
        let s1: i64 = (((e >> 6) | ((e << 26) & m32))
            ^ ((e >> 11) | ((e << 21) & m32))
            ^ ((e >> 25) | ((e << 7) & m32)))
            & m32;
        // Ch(e, f, g) = (e & f) ^ (~e & g)
        let ch: i64 = (e & f) ^ ((e ^ m32) & g);
        let t1: i64 = (h + s1 + ch + k + w0) & m32;

        // Sigma0(a) = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22)
        let s0: i64 = (((a >> 2) | ((a << 30) & m32))
            ^ ((a >> 13) | ((a << 19) & m32))
            ^ ((a >> 22) | ((a << 10) & m32)))
            & m32;
        // Maj(a, b, c) = (a & b) ^ (a & c) ^ (b & c)
        let maj: i64 = (a & b) ^ (a & c) ^ (b & c);
        let t2: i64 = (s0 + maj) & m32;

        h = g;
        g = f;
        f = e;
        e = (d + t1) & m32;
        d = c;
        c = b;
        b = a;
        a = (t1 + t2) & m32;

        // Rolling SHA-256-style sigma0 message schedule expansion
        let sw: i64 = (((w1 >> 7) | ((w1 << 25) & m32))
            ^ ((w1 >> 18) | ((w1 << 14) & m32))
            ^ (w1 >> 3))
            & m32;
        let wn: i64 = (w0 + sw + w2 + w3) & m32;
        w0 = w1;
        w1 = w2;
        w2 = w3;
        w3 = wn;

        k = (k + 0x9e3779b9) & m32;
        r += 1;
    }

    let hi: i64 = (a ^ c ^ e ^ g) & m32;
    let lo: i64 = (b ^ d ^ f ^ h) & m32;
    return (hi << 32) | lo;
}

pub fn bench_hash(rounds: i64, seed: i64) -> i64 {
    let m32: i64 = 0xFFFFFFFF;

    // FIPS 180-4 SHA-256 initial hash values
    let mut h0: i64 = (0x6a09e667 ^ seed) & m32;
    let mut h1: i64 = 0xbb67ae85;
    let mut h2: i64 = 0x3c6ef372;
    let mut h3: i64 = 0xa54ff53a;
    let mut h4: i64 = 0x510e527f;
    let mut h5: i64 = 0x9b05688c;
    let mut h6: i64 = 0x1f83d9ab;
    let mut h7: i64 = 0x5be0cd19;

    let mut iter: i64 = 0;
    while iter < rounds {
        let mut a: i64 = h0;
        let mut b: i64 = h1;
        let mut c: i64 = h2;
        let mut d: i64 = h3;
        let mut e: i64 = h4;
        let mut f: i64 = h5;
        let mut g: i64 = h6;
        let mut h: i64 = h7;

        let mut w0: i64 = (h0 ^ iter) & m32;
        let mut w1: i64 = (h1 + 0x428a2f98) & m32;
        let mut w2: i64 = (h2 ^ 0x71374491) & m32;
        let mut w3: i64 = (h3 + 0xb5c0fbcf) & m32;
        let mut k: i64 = (0x428a2f98 + iter) & m32;

        let mut r: i64 = 0;
        while r < 64 {
            let s1: i64 = (((e >> 6) | ((e << 26) & m32))
                ^ ((e >> 11) | ((e << 21) & m32))
                ^ ((e >> 25) | ((e << 7) & m32)))
                & m32;
            let ch: i64 = (e & f) ^ ((e ^ m32) & g);
            let t1: i64 = (h + s1 + ch + k + w0) & m32;

            let s0: i64 = (((a >> 2) | ((a << 30) & m32))
                ^ ((a >> 13) | ((a << 19) & m32))
                ^ ((a >> 22) | ((a << 10) & m32)))
                & m32;
            let maj: i64 = (a & b) ^ (a & c) ^ (b & c);
            let t2: i64 = (s0 + maj) & m32;

            h = g;
            g = f;
            f = e;
            e = (d + t1) & m32;
            d = c;
            c = b;
            b = a;
            a = (t1 + t2) & m32;

            let sw: i64 = (((w1 >> 7) | ((w1 << 25) & m32))
                ^ ((w1 >> 18) | ((w1 << 14) & m32))
                ^ (w1 >> 3))
                & m32;
            let wn: i64 = (w0 + sw + w2 + w3) & m32;
            w0 = w1;
            w1 = w2;
            w2 = w3;
            w3 = wn;

            k = (k + 0x9e3779b9) & m32;
            r += 1;
        }

        h0 = (h0 + a) & m32;
        h1 = (h1 + b) & m32;
        h2 = (h2 + c) & m32;
        h3 = (h3 + d) & m32;
        h4 = (h4 + e) & m32;
        h5 = (h5 + f) & m32;
        h6 = (h6 + g) & m32;
        h7 = (h7 + h) & m32;
        iter += 1;
    }

    let hi: i64 = (h0 ^ h2 ^ h4 ^ h6) & m32;
    let lo: i64 = (h1 ^ h3 ^ h5 ^ h7) & m32;
    return (hi << 32) | lo;
}
