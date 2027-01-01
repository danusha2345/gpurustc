//! Live bare-metal HIL demo for STM32F051R8T6 Discovery Kit (ARM Cortex-M0,
//! `thumbv6m-none-eabi`, 64 KB Flash, 8 KB RAM, 8 MHz HSI).
//!
//! - Runs 6 `gpurustc` 2x RTX 3090 GPU-compiled pure Thumb-1 kernels vs
//!   `rustc -Os` reference implementations on real Cortex-M0 silicon.
//! - Measures exact SysTick cycle counts for both GPU-compiled and `rustc -Os`.
//! - Writes a 64-byte `#[repr(C)]` telemetry block at `0x2000_0000` readable via
//!   `st-flash read`.
//! - Lights Green LED (`PC9`) solid on `PASS 9/9` and blinks Blue LED (`PC8`)
//!   directly via the GPU-compiled `gpu_gpio_set_mask` MMIO kernel (pressing
//!   User Button `PA0` speeds up the blink rate).
#![no_std]
#![no_main]

use core::panic::PanicInfo;
use core::ptr::{read_volatile, write_volatile};

const RCC_AHBENR: *mut u32 = 0x4002_1014 as *mut u32;
const GPIOA_IDR: *const u32 = 0x4800_0010 as *const u32;
const GPIOC_MODER: *mut u32 = 0x4800_0800 as *mut u32;
const GPIOC_ODR_ADDR: u32 = 0x4800_0814;

const SYST_CSR: *mut u32 = 0xE000_E010 as *mut u32;
const SYST_RVR: *mut u32 = 0xE000_E014 as *mut u32;
const SYST_CVR: *mut u32 = 0xE000_E018 as *mut u32;

const LED_BLUE_MASK: u32 = 1 << 8;  // PC8 (LD4)
const LED_GREEN_MASK: u32 = 1 << 9; // PC9 (LD3)

const TELEMETRY_MAGIC: u32 = 0x5731_354F; // "W15O"

#[repr(C)]
pub struct Telemetry {
    pub magic: u32,
    pub pass_count: u32,
    pub total_count: u32,
    pub heartbeat: u32,
    pub gpu_crc_cycles: u32,
    pub ref_crc_cycles: u32,
    pub gpu_chacha_cycles: u32,
    pub ref_chacha_cycles: u32,
    pub gpu_fib_cycles: u32,
    pub ref_fib_cycles: u32,
    pub out_pid: u32,
    pub out_crc: u32,
    pub out_gpio: u32,
    pub out_adc: u32,
    pub out_fib: u32,
    pub out_chacha: u32,
    pub gpu_crc_rs_cycles: u32,
    pub ref_crc_rs_cycles: u32,
    pub out_crc8_rs: u32,
    pub out_crc16_rs: u32,
    pub out_crc32_rs: u32,
    pub gpu_crc64_cycles: u32,
    pub ref_crc64_cycles: u32,
    pub out_crc64_lo: u32,
    pub out_crc64_hi: u32,
}

#[unsafe(link_section = ".telemetry")]
#[unsafe(no_mangle)]
pub static mut TELEMETRY: Telemetry = Telemetry {
    magic: 0,
    pass_count: 0,
    total_count: 0,
    heartbeat: 0,
    gpu_crc_cycles: 0,
    ref_crc_cycles: 0,
    gpu_chacha_cycles: 0,
    ref_chacha_cycles: 0,
    gpu_fib_cycles: 0,
    ref_fib_cycles: 0,
    out_pid: 0,
    out_crc: 0,
    out_gpio: 0,
    out_adc: 0,
    out_fib: 0,
    out_chacha: 0,
    gpu_crc_rs_cycles: 0,
    ref_crc_rs_cycles: 0,
    out_crc8_rs: 0,
    out_crc16_rs: 0,
    out_crc32_rs: 0,
    gpu_crc64_cycles: 0,
    ref_crc64_cycles: 0,
    out_crc64_lo: 0,
    out_crc64_hi: 0,
};

extern "C" {
    fn gpu_pid_step_q8(err: i32, prev_err: i32, integral: i32, kp: i32) -> i32;
    fn gpu_crc32_step(crc_in: u32, byte_val: u32) -> u32;
    fn gpu_gpio_set_mask(gpio_odr_addr: u32, set_mask: u32, clear_mask: u32) -> u32;
    fn gpu_adc_clamp_scale(raw: i32, offset: i32, max_val: i32) -> i32;
    fn gpu_fib_mcu(n: i32) -> i32;
    fn gpu_chacha_mix(a: u32, b: u32, c: u32, d: u32) -> u32;
    fn gpu_crc8_rs(poly: u8, reflect: bool, value: u8) -> u8;
    fn gpu_crc16_rs(poly: u16, reflect: bool, value: u16) -> u16;
    fn gpu_crc32_rs(poly: u32, reflect: bool, value: u32) -> u32;
    fn gpu_crc64_rs(poly: u64, reflect: bool, value: u64) -> u64;
}

#[inline(never)]
fn ref_crc64_rs(poly: u64, reflect: bool, mut value: u64) -> u64 {
    if reflect {
        let mut i = 0;
        while i < 8 {
            value = (value >> 1) ^ ((value & 1).wrapping_mul(poly));
            i += 1;
        }
    } else {
        value <<= 56;
        let mut i = 0;
        while i < 8 {
            value = (value << 1) ^ (((value >> 63) & 1).wrapping_mul(poly));
            i += 1;
        }
    }
    value
}

#[inline(never)]
fn ref_crc8_rs(poly: u8, reflect: bool, mut value: u8) -> u8 {
    let mut i = 0;
    if reflect {
        while i < 8 {
            value = (value >> 1) ^ ((value & 1).wrapping_mul(poly));
            i += 1;
        }
    } else {
        while i < 8 {
            value = (value << 1) ^ (((value >> 7) & 1).wrapping_mul(poly));
            i += 1;
        }
    }
    value
}

#[inline(never)]
fn ref_crc16_rs(poly: u16, reflect: bool, mut value: u16) -> u16 {
    if reflect {
        let mut i = 0;
        while i < 8 {
            value = (value >> 1) ^ ((value & 1).wrapping_mul(poly));
            i += 1;
        }
    } else {
        value <<= 8;
        let mut i = 0;
        while i < 8 {
            value = (value << 1) ^ (((value >> 15) & 1).wrapping_mul(poly));
            i += 1;
        }
    }
    value
}

#[inline(never)]
fn ref_crc32_rs(poly: u32, reflect: bool, mut value: u32) -> u32 {
    if reflect {
        let mut i = 0;
        while i < 8 {
            value = (value >> 1) ^ ((value & 1).wrapping_mul(poly));
            i += 1;
        }
    } else {
        value <<= 24;
        let mut i = 0;
        while i < 8 {
            value = (value << 1) ^ (((value >> 31) & 1).wrapping_mul(poly));
            i += 1;
        }
    }
    value
}

#[inline(never)]
fn ref_pid_step_q8(err: i32, prev_err: i32, integral: i32, kp: i32) -> i32 {
    let deriv = err - prev_err;
    let p_term = err * kp;
    let i_term = integral * 2;
    let d_term = deriv * 5;
    (p_term + i_term + d_term) >> 8
}

#[inline(never)]
fn ref_crc32_step(crc_in: u32, byte_val: u32) -> u32 {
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

#[inline(never)]
fn ref_adc_clamp_scale(raw: i32, offset: i32, max_val: i32) -> i32 {
    let mut v = raw - offset;
    if v < 0 {
        v = 0;
    }
    if v > max_val {
        v = max_val;
    }
    v * 3
}

#[inline(never)]
fn ref_fib_mcu(n: i32) -> i32 {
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

#[inline(never)]
fn ref_chacha_mix(mut a: u32, mut b: u32, mut c: u32, mut d: u32) -> u32 {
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

#[inline(always)]
fn systick_init() {
    unsafe {
        write_volatile(SYST_CSR, 0);
        write_volatile(SYST_RVR, 0x00FF_FFFF);
        write_volatile(SYST_CVR, 0);
        write_volatile(SYST_CSR, 0x5); // ENABLE | CLKSOURCE=HCLK
    }
}

#[inline(always)]
fn systick_now() -> u32 {
    unsafe { read_volatile(SYST_CVR) & 0x00FF_FFFF }
}

#[inline(always)]
fn systick_elapsed(start: u32, end: u32) -> u32 {
    start.wrapping_sub(end) & 0x00FF_FFFF
}

#[inline(never)]
fn delay_cycles(mut n: u32) {
    while n != 0 {
        core::hint::black_box(&mut n);
        n -= 1;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn Reset() -> ! {
    // Enable GPIOA (PA0 user button) and GPIOC (PC8 blue, PC9 green LEDs)
    unsafe {
        let ahb = read_volatile(RCC_AHBENR);
        write_volatile(RCC_AHBENR, ahb | (1 << 17) | (1 << 19));
        let moder = read_volatile(GPIOC_MODER);
        let cleared = moder & !((0b11 << 16) | (0b11 << 18));
        write_volatile(GPIOC_MODER, cleared | (0b01 << 16) | (0b01 << 18));
    }
    systick_init();

    // 1. Functional bit-exact verification (9/9 GPU kernels vs rustc -Os)
    let mut pass = 0u32;

    let g_pid = unsafe { gpu_pid_step_q8(100, 80, 50, 12) };
    let r_pid = ref_pid_step_q8(100, 80, 50, 12);
    if g_pid == r_pid {
        pass += 1;
    }

    let g_crc = unsafe { gpu_crc32_step(0xFFFF_FFFF, 0x31) };
    let r_crc = ref_crc32_step(0xFFFF_FFFF, 0x31);
    if g_crc == r_crc {
        pass += 1;
    }

    let mut scratch_reg: u32 = 0x0000_00F0;
    let g_gpio = unsafe { gpu_gpio_set_mask(&mut scratch_reg as *mut u32 as u32, 0x05, 0x20) };
    let r_gpio = (0x0000_00F0u32 & !0x20u32) | 0x05u32;
    if g_gpio == r_gpio && unsafe { read_volatile(&scratch_reg) } == r_gpio {
        pass += 1;
    }

    let g_adc = unsafe { gpu_adc_clamp_scale(75, 50, 100) }
        + unsafe { gpu_adc_clamp_scale(10, 50, 100) }
        + unsafe { gpu_adc_clamp_scale(180, 50, 100) };
    let r_adc = ref_adc_clamp_scale(75, 50, 100)
        + ref_adc_clamp_scale(10, 50, 100)
        + ref_adc_clamp_scale(180, 50, 100);
    if g_adc == r_adc {
        pass += 1;
    }

    let g_fib = unsafe { gpu_fib_mcu(20) };
    let r_fib = ref_fib_mcu(20);
    if g_fib == r_fib {
        pass += 1;
    }

    let g_cha = unsafe { gpu_chacha_mix(0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF01) };
    let r_cha = ref_chacha_mix(0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF01);
    if g_cha == r_cha {
        pass += 1;
    }

    let g_c8_t = unsafe { gpu_crc8_rs(0x07, true, 0xA5) };
    let g_c8_f = unsafe { gpu_crc8_rs(0x07, false, 0xA5) };
    if g_c8_t == ref_crc8_rs(0x07, true, 0xA5) && g_c8_f == ref_crc8_rs(0x07, false, 0xA5) {
        pass += 1;
    }

    let g_c16_t = unsafe { gpu_crc16_rs(0x1021, true, 0x3132) };
    let g_c16_f = unsafe { gpu_crc16_rs(0x1021, false, 0x3132) };
    if g_c16_t == ref_crc16_rs(0x1021, true, 0x3132) && g_c16_f == ref_crc16_rs(0x1021, false, 0x3132) {
        pass += 1;
    }

    let g_c32_t = unsafe { gpu_crc32_rs(0xEDB8_8320, true, 0xFFFF_FFFF) };
    let g_c32_f = unsafe { gpu_crc32_rs(0x04C1_1DB7, false, 0x0000_0031) };
    if g_c32_t == ref_crc32_rs(0xEDB8_8320, true, 0xFFFF_FFFF)
        && g_c32_f == ref_crc32_rs(0x04C1_1DB7, false, 0x0000_0031)
    {
        pass += 1;
    }

    let g_c64_t = unsafe { gpu_crc64_rs(0xC96C_5795_D787_0F42, true, 0x0123_4567_89AB_CDEF) };
    let g_c64_f = unsafe { gpu_crc64_rs(0x42F0_E1EB_A9EA_3693, false, 0x0000_0000_0000_0031) };
    if g_c64_t == ref_crc64_rs(0xC96C_5795_D787_0F42, true, 0x0123_4567_89AB_CDEF)
        && g_c64_f == ref_crc64_rs(0x42F0_E1EB_A9EA_3693, false, 0x0000_0000_0000_0031)
    {
        pass += 1;
    }
    let out_crc64 = g_c64_t ^ g_c64_f;

    // 2. On-chip SysTick cycle benchmarks (GPU Thumb-1 vs rustc -Os)
    let t0 = systick_now();
    let mut acc = 0xFFFF_FFFFu32;
    for i in 0..256u32 {
        acc = unsafe { gpu_crc32_step(acc, i & 0xFF) };
    }
    let gpu_crc_cycles = systick_elapsed(t0, systick_now());
    core::hint::black_box(acc);

    let t0 = systick_now();
    let mut acc2 = 0xFFFF_FFFFu32;
    for i in 0..256u32 {
        acc2 = ref_crc32_step(acc2, i & 0xFF);
    }
    let ref_crc_cycles = systick_elapsed(t0, systick_now());
    core::hint::black_box(acc2);

    let t0 = systick_now();
    let mut ca = 0x1234_5678u32;
    for i in 0..512u32 {
        ca = unsafe { gpu_chacha_mix(ca, i, ca ^ 0xA5A5_5A5A, i.wrapping_mul(3)) };
    }
    let gpu_chacha_cycles = systick_elapsed(t0, systick_now());
    core::hint::black_box(ca);

    let t0 = systick_now();
    let mut ca2 = 0x1234_5678u32;
    for i in 0..512u32 {
        ca2 = ref_chacha_mix(ca2, i, ca2 ^ 0xA5A5_5A5A, i.wrapping_mul(3));
    }
    let ref_chacha_cycles = systick_elapsed(t0, systick_now());
    core::hint::black_box(ca2);

    let t0 = systick_now();
    let mut fsum = 0i32;
    for _ in 0..64u32 {
        fsum = fsum.wrapping_add(unsafe { gpu_fib_mcu(20) });
    }
    let gpu_fib_cycles = systick_elapsed(t0, systick_now());
    core::hint::black_box(fsum);

    let t0 = systick_now();
    let mut fsum2 = 0i32;
    for _ in 0..64u32 {
        fsum2 = fsum2.wrapping_add(ref_fib_mcu(20));
    }
    let ref_fib_cycles = systick_elapsed(t0, systick_now());
    core::hint::black_box(fsum2);

    let t0 = systick_now();
    let mut rs1 = 0u32;
    for i in 0..128u32 {
        rs1 ^= unsafe { gpu_crc32_rs(0x04C1_1DB7, (i & 1) != 0, i ^ rs1) };
    }
    let gpu_crc_rs_cycles = systick_elapsed(t0, systick_now());
    core::hint::black_box(rs1);

    let t0 = systick_now();
    let mut rs2 = 0u32;
    for i in 0..128u32 {
        rs2 ^= ref_crc32_rs(0x04C1_1DB7, (i & 1) != 0, i ^ rs2);
    }
    let ref_crc_rs_cycles = systick_elapsed(t0, systick_now());
    core::hint::black_box(rs2);

    let t0 = systick_now();
    let mut c64_g = 0u64;
    for i in 0..64u64 {
        c64_g ^= unsafe { gpu_crc64_rs(0x42F0_E1EB_A9EA_3693, (i & 1) != 0, i ^ c64_g) };
    }
    let gpu_crc64_cycles = systick_elapsed(t0, systick_now());
    core::hint::black_box(c64_g);

    let t0 = systick_now();
    let mut c64_r = 0u64;
    for i in 0..64u64 {
        c64_r ^= ref_crc64_rs(0x42F0_E1EB_A9EA_3693, (i & 1) != 0, i ^ c64_r);
    }
    let ref_crc64_cycles = systick_elapsed(t0, systick_now());
    core::hint::black_box(c64_r);

    // 3. Publish SRAM telemetry at 0x2000_0000
    unsafe {
        let t = &raw mut TELEMETRY;
        write_volatile(&raw mut (*t).pass_count, pass);
        write_volatile(&raw mut (*t).total_count, 10);
        write_volatile(&raw mut (*t).heartbeat, 1);
        write_volatile(&raw mut (*t).gpu_crc_cycles, gpu_crc_cycles);
        write_volatile(&raw mut (*t).ref_crc_cycles, ref_crc_cycles);
        write_volatile(&raw mut (*t).gpu_chacha_cycles, gpu_chacha_cycles);
        write_volatile(&raw mut (*t).ref_chacha_cycles, ref_chacha_cycles);
        write_volatile(&raw mut (*t).gpu_fib_cycles, gpu_fib_cycles);
        write_volatile(&raw mut (*t).ref_fib_cycles, ref_fib_cycles);
        write_volatile(&raw mut (*t).out_pid, g_pid as u32);
        write_volatile(&raw mut (*t).out_crc, g_crc);
        write_volatile(&raw mut (*t).out_gpio, g_gpio);
        write_volatile(&raw mut (*t).out_adc, g_adc as u32);
        write_volatile(&raw mut (*t).out_fib, g_fib as u32);
        write_volatile(&raw mut (*t).out_chacha, g_cha);
        write_volatile(&raw mut (*t).gpu_crc_rs_cycles, gpu_crc_rs_cycles);
        write_volatile(&raw mut (*t).ref_crc_rs_cycles, ref_crc_rs_cycles);
        write_volatile(&raw mut (*t).out_crc8_rs, ((g_c8_t as u32) << 8) | g_c8_f as u32);
        write_volatile(&raw mut (*t).out_crc16_rs, ((g_c16_t as u32) << 16) | g_c16_f as u32);
        write_volatile(&raw mut (*t).out_crc32_rs, g_c32_t ^ g_c32_f);
        write_volatile(&raw mut (*t).gpu_crc64_cycles, gpu_crc64_cycles);
        write_volatile(&raw mut (*t).ref_crc64_cycles, ref_crc64_cycles);
        write_volatile(&raw mut (*t).out_crc64_lo, out_crc64 as u32);
        write_volatile(&raw mut (*t).out_crc64_hi, (out_crc64 >> 32) as u32);
        write_volatile(&raw mut (*t).magic, TELEMETRY_MAGIC);
    }

    // 4. Visual LED indication via GPU-compiled `gpu_gpio_set_mask`:
    //    Green PC9 solid ON when PASS 10/10, Blue PC8 blinking live.
    if pass == 10 {
        unsafe { gpu_gpio_set_mask(GPIOC_ODR_ADDR, LED_GREEN_MASK, 0) };
    }
    let mut hb = 1u32;
    let mut blue_on = false;
    loop {
        blue_on = !blue_on;
        unsafe {
            if blue_on {
                gpu_gpio_set_mask(GPIOC_ODR_ADDR, LED_BLUE_MASK, 0);
            } else {
                gpu_gpio_set_mask(GPIOC_ODR_ADDR, 0, LED_BLUE_MASK);
            }
            hb = hb.wrapping_add(1);
            let t = &raw mut TELEMETRY;
            write_volatile(&raw mut (*t).heartbeat, hb);
        }
        let btn = unsafe { read_volatile(GPIOA_IDR) & 1 } != 0;
        delay_cycles(if btn { 90_000 } else { 320_000 });
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn DefaultExceptionHandler() -> ! {
    loop {}
}

#[unsafe(link_section = ".vector_table.reset_vector")]
#[unsafe(no_mangle)]
pub static RESET_VECTOR: unsafe extern "C" fn() -> ! = Reset;

#[unsafe(link_section = ".vector_table.exceptions")]
#[unsafe(no_mangle)]
pub static EXCEPTIONS: [unsafe extern "C" fn() -> !; 14] = [DefaultExceptionHandler; 14];

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {}
}
