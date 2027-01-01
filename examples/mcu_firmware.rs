//! Sample `#![no_std]` MCU firmware kernels compatible with `gpurustc`
//! targeting both RISC-V (`riscv32imac-unknown-none-elf`, e.g. ESP32-C3/C6)
//! and ARM Cortex-M (`thumbv7em-none-eabihf`, e.g. STM32F4/F7/H7, RP2350).

#![no_std]

#[unsafe(no_mangle)]
pub extern "C" fn pid_step_q8(err: i32, prev_err: i32, integral: i32, kp: i32) -> i32 {
    let deriv = err - prev_err;
    let p_term = err * kp;
    let i_term = integral * 2;
    let d_term = deriv * 5;
    (p_term + i_term + d_term) >> 8
}

#[unsafe(no_mangle)]
pub extern "C" fn crc32_step(crc_in: u32, byte_val: u32) -> u32 {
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
pub extern "C" fn gpio_set_mask(gpio_odr_addr: u32, set_mask: u32, clear_mask: u32) -> u32 {
    let ptr = gpio_odr_addr as *mut u32;
    let cur = unsafe { core::ptr::read_volatile(ptr) };
    let next = (cur & (clear_mask ^ 0xFFFF_FFFF)) | set_mask;
    unsafe { core::ptr::write_volatile(ptr, next) };
    next
}

#[unsafe(no_mangle)]
pub extern "C" fn adc_clamp_scale(raw: i32, offset: i32, max_val: i32) -> i32 {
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
pub extern "C" fn fib_mcu(n: i32) -> i32 {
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
