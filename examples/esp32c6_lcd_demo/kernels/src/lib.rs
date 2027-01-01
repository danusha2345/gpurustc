#![no_std]

#[unsafe(no_mangle)]
pub extern "C" fn gpu_pid_step_q8(err: i32, prev_err: i32, integral: i32, kp: i32) -> i32 {
    let deriv = err - prev_err;
    let p_term = err * kp;
    let i_term = integral * 2;
    let d_term = deriv * 5;
    (p_term + i_term + d_term) >> 8
}

#[unsafe(no_mangle)]
pub extern "C" fn gpu_crc32_step(crc_in: u32, byte_val: u32) -> u32 {
    let mut crc = crc_in ^ (byte_val & 0xFF);
    let mut bit: u32 = 0;
    while bit < 8 {
        if (crc & 1) != 0 {
            crc = (crc >> 1) ^ 0xEDB88320;
        } else {
            crc = crc >> 1;
        }
        bit += 1;
    }
    crc
}

#[unsafe(no_mangle)]
pub extern "C" fn gpu_adc_clamp_scale(raw: i32, offset: i32, max_val: i32) -> i32 {
    let mut v = raw - offset;
    if v < 0 {
        v = 0;
    }
    if v > max_val {
        v = max_val;
    }
    v * 3
}

#[unsafe(no_mangle)]
pub extern "C" fn gpu_fib_mcu(n: i32) -> i32 {
    let mut a = 0;
    let mut b = 1;
    let mut i = 0;
    while i < n {
        let t = a + b;
        a = b;
        b = t;
        i += 1;
    }
    a
}

#[unsafe(no_mangle)]
pub extern "C" fn gpu_plasma_rgb565(x: u32, y: u32, frame: u32) -> u32 {
    let f = frame & 0xFF;
    let mut r = (x + f) & 0x3F;
    if r >= 32 {
        r = 63 - r;
    }
    let mut b = ((y >> 1) + f + f) & 0x3F;
    if b >= 32 {
        b = 63 - b;
    }
    let g = ((x ^ y) + f) & 0x3F;
    (r << 11) | (g << 5) | b
}
