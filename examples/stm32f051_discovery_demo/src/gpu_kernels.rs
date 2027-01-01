//! ARM Cortex-M0 (`thumbv6m-none-eabi`, pure 16-bit Thumb-1) firmware kernels
//! compiled by `gpurustc` on 2x NVIDIA RTX 3090 GPUs and linked into the live
//! STM32F051R8T6 Discovery Kit firmware (`src/main.rs`).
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
            crc = (crc >> 1) ^ 0xEDB8_8320;
        } else {
            crc >>= 1;
        }
        bit += 1;
    }
    crc
}

#[unsafe(no_mangle)]
pub extern "C" fn gpu_gpio_set_mask(gpio_odr_addr: u32, set_mask: u32, clear_mask: u32) -> u32 {
    let ptr = gpio_odr_addr as *mut u32;
    let cur = unsafe { core::ptr::read_volatile(ptr) };
    let next = (cur & (clear_mask ^ 0xFFFF_FFFF)) | set_mask;
    unsafe { core::ptr::write_volatile(ptr, next) };
    next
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
pub extern "C" fn gpu_chacha_mix(mut a: u32, mut b: u32, mut c: u32, mut d: u32) -> u32 {
    a = a.wrapping_add(b);
    d ^= a;
    d = (d << 16) | (d >> 16);
    c = c.wrapping_add(d);
    b ^= c;
    b = (b << 12) | (b >> 20);
    a = a.wrapping_add(b);
    d ^= a;
    d = (d << 8) | (d >> 24);
    c = c.wrapping_add(d);
    b ^= c;
    b = (b << 7) | (b >> 25);
    a ^ b ^ c ^ d
}

#[unsafe(no_mangle)]
pub extern "C" fn gpu_crc8_rs(poly: u8, reflect: bool, mut value: u8) -> u8 {
    let mut i = 0;
    if reflect {
        while i < 8 {
            value = (value >> 1) ^ ((value & 1) * poly);
            i += 1;
        }
    } else {
        while i < 8 {
            value = (value << 1) ^ (((value >> 7) & 1) * poly);
            i += 1;
        }
    }
    value
}

#[unsafe(no_mangle)]
pub extern "C" fn gpu_crc16_rs(poly: u16, reflect: bool, mut value: u16) -> u16 {
    if reflect {
        let mut i = 0;
        while i < 8 {
            value = (value >> 1) ^ ((value & 1) * poly);
            i += 1;
        }
    } else {
        value <<= 8;
        let mut i = 0;
        while i < 8 {
            value = (value << 1) ^ (((value >> 15) & 1) * poly);
            i += 1;
        }
    }
    value
}

#[unsafe(no_mangle)]
pub extern "C" fn gpu_crc32_rs(poly: u32, reflect: bool, mut value: u32) -> u32 {
    if reflect {
        let mut i = 0;
        while i < 8 {
            value = (value >> 1) ^ ((value & 1) * poly);
            i += 1;
        }
    } else {
        value <<= 24;
        let mut i = 0;
        while i < 8 {
            value = (value << 1) ^ (((value >> 31) & 1) * poly);
            i += 1;
        }
    }
    value
}

#[unsafe(no_mangle)]
pub extern "C" fn gpu_crc64_rs(poly: u64, reflect: bool, mut value: u64) -> u64 {
    if reflect {
        let mut i = 0;
        while i < 8 {
            value = (value >> 1) ^ ((value & 1) * poly);
            i += 1;
        }
    } else {
        value <<= 56;
        let mut i = 0;
        while i < 8 {
            value = (value << 1) ^ (((value >> 63) & 1) * poly);
            i += 1;
        }
    }
    value
}
