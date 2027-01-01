#![no_std]
#![no_main]

use core::{
    hint::black_box,
    pin::pin,
    task::{Context, Poll, Waker},
};
use esp_hal::{
    Blocking,
    gpio::{Level, Output, OutputConfig},
    i2c::master::{Config as I2cConfig, I2c},
    main,
    spi::{
        Mode,
        master::{Config as SpiConfig, Spi},
    },
    time::{Instant, Rate},
    timer::timg::TimerGroup,
    uart::{Config as UartConfig, Uart},
};
use esp_radio::wifi::{Config as WifiConfig, ControllerConfig, WifiController, scan::ScanConfig, sta::StationConfig};

esp_bootloader_esp_idf::esp_app_desc!();

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}

struct UartLog<'a> {
    uart: Uart<'a, Blocking>,
}

impl<'a> UartLog<'a> {
    fn s(&mut self, msg: &str) {
        let _ = self.uart.write(msg.as_bytes());
    }

    fn bytes_sanitized(&mut self, data: &[u8]) {
        for &b in data {
            let c = if (32..=126).contains(&b) { b } else { b'?' };
            let _ = self.uart.write(&[c]);
        }
    }

    fn u64_dec(&mut self, mut v: u64) {
        let mut buf = [0u8; 20];
        let mut i = 0usize;
        if v == 0 {
            let _ = self.uart.write(b"0");
            return;
        }
        while v > 0 {
            buf[i] = b'0' + (v % 10) as u8;
            v /= 10;
            i += 1;
        }
        while i > 0 {
            i -= 1;
            let _ = self.uart.write(&[buf[i]]);
        }
    }

    fn i32_dec(&mut self, v: i32) {
        if v < 0 {
            let _ = self.uart.write(b"-");
            self.u64_dec((-(v as i64)) as u64);
        } else {
            self.u64_dec(v as u64);
        }
    }

    fn hex8(&mut self, v: u8) {
        const HEX: &[u8; 16] = b"0123456789ABCDEF";
        let buf = [b'0', b'x', HEX[(v >> 4) as usize], HEX[(v & 0xF) as usize]];
        let _ = self.uart.write(&buf);
    }

    fn hex32(&mut self, v: u32) {
        const HEX: &[u8; 16] = b"0123456789ABCDEF";
        let mut buf = [0u8; 10];
        buf[0] = b'0';
        buf[1] = b'x';
        for i in 0..8 {
            buf[2 + i] = HEX[((v >> (28 - i * 4)) & 0xF) as usize];
        }
        let _ = self.uart.write(&buf);
    }

    fn nl(&mut self) {
        let _ = self.uart.write(b"\r\n");
    }
}

fn delay_ms(ms: u64) {
    let start = Instant::now();
    while start.elapsed().as_millis() < ms {}
}

fn block_on_poll<F: core::future::Future>(fut: F) -> F::Output {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut pinned = pin!(fut);
    loop {
        match pinned.as_mut().poll(&mut cx) {
            Poll::Ready(out) => return out,
            Poll::Pending => delay_ms(2),
        }
    }
}

unsafe extern "C" {
    fn gpu_rssi_to_bar_px(rssi_dbm: i32, max_h: i32) -> i32;
    fn gpu_rssi_to_rgb565(rssi_dbm: i32) -> u32;
    fn gpu_imu_fuse_q16(angle_q16: i32, gyro_dps_q8: i32, accel_angle_q16: i32, dt_ms: i32) -> i32;
    fn gpu_biquad_iir_q12(x: i32, x1: i32, y1: i32, alpha_q12: i32) -> i32;
    fn gpu_chacha_mix(a: u32, b: u32, c: u32, d: u32) -> u32;
    fn gpu_crc32_step(crc_in: u32, byte_val: u32) -> u32;
    fn gpu_spectrum_pixel_rgb565(x: u32, y: u32, bar_h: u32, color565: u32) -> u32;
    fn gpu_tilt_horizon_rgb565(x: u32, y: u32, pitch_px: i32, roll_q8: i32) -> u32;
    fn gpu_telemetry_pipeline(rssi_dbm: i32, prev_smooth: i32, crc_in: u32, max_h: i32) -> u32;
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
fn ref_rssi_to_bar_px(rssi_dbm: i32, max_h: i32) -> i32 {
    let mut r = rssi_dbm;
    if r < -95 { r = -95; }
    if r > -35 { r = -35; }
    ((r + 95) * max_h) / 60
}

#[inline(never)]
fn ref_rssi_to_rgb565(rssi_dbm: i32) -> u32 {
    if rssi_dbm >= -55 { 0x07E0 }
    else if rssi_dbm >= -72 { 0xFFE0 }
    else if rssi_dbm >= -85 { 0xFD20 }
    else { 0xF800 }
}

#[inline(never)]
fn ref_imu_fuse_q16(angle_q16: i32, gyro_dps_q8: i32, accel_angle_q16: i32, dt_ms: i32) -> i32 {
    let pred = angle_q16.wrapping_add(gyro_dps_q8.wrapping_mul(dt_ms) >> 2);
    let fused = pred.wrapping_mul(15).wrapping_add(accel_angle_q16) >> 4;
    if fused > 32768 { 32768 } else if fused < -32768 { -32768 } else { fused }
}

#[inline(never)]
fn ref_biquad_iir_q12(x: i32, x1: i32, y1: i32, alpha_q12: i32) -> i32 {
    let avg = x.wrapping_add(x1) >> 1;
    let inv = 4096 - alpha_q12;
    alpha_q12.wrapping_mul(avg).wrapping_add(inv.wrapping_mul(y1)) >> 12
}

#[inline(never)]
fn ref_chacha_mix(mut a: u32, mut b: u32, mut c: u32, mut d: u32) -> u32 {
    let mut i: u32 = 0;
    while i < 8 {
        a = a.wrapping_add(b);
        d ^= a;
        d = d.rotate_right(16);
        c = c.wrapping_add(d);
        b ^= c;
        b = b.rotate_right(20);
        a = a.wrapping_add(c);
        d ^= b;
        i += 1;
    }
    a ^ b ^ c ^ d
}

#[inline(never)]
fn ref_crc32_step(crc_in: u32, byte_val: u32) -> u32 {
    let mut crc = crc_in ^ (byte_val & 0xFF);
    let mut bit: u32 = 0;
    while bit < 8 {
        if (crc & 1) != 0 { crc = (crc >> 1) ^ 0xEDB88320; } else { crc >>= 1; }
        bit += 1;
    }
    crc
}

#[inline(never)]
fn ref_spectrum_pixel_rgb565(x: u32, y: u32, bar_h: u32, color565: u32) -> u32 {
    let from_bot = 191 - y;
    let in_slot = x & 15;
    if in_slot >= 12 { 0x0841 }
    else if from_bot < bar_h { if from_bot + 3 >= bar_h { 0xFFFF } else { color565 } }
    else if (y & 31) == 0 { 0x2104 }
    else { 0x0000 }
}

#[inline(never)]
fn ref_tilt_horizon_rgb565(x: u32, y: u32, pitch_px: i32, roll_q8: i32) -> u32 {
    let dx = (x as i32) - 86;
    let line_y = 53 + pitch_px + ((dx * roll_q8) >> 8);
    let yi = y as i32;
    let diff = (yi - line_y).abs();
    if diff <= 1 { 0xFFFF }
    else if yi >= 51 && yi <= 55 && dx >= -10 && dx <= 10 { 0xFFE0 }
    else if yi < line_y { 0x0359 }
    else { 0x2AE4 }
}

#[inline(never)]
fn ref_telemetry_pipeline(rssi_dbm: i32, prev_smooth: i32, crc_in: u32, max_h: i32) -> u32 {
    let smooth = ref_biquad_iir_q12(rssi_dbm, rssi_dbm, prev_smooth, 1024);
    let bar = ref_rssi_to_bar_px(smooth, max_h);
    let crc = ref_crc32_step(crc_in, bar as u32);
    crc ^ ((bar as u32) & 0xFF)
}

const LCD_W: u16 = 172;
const LCD_COL_OFFSET: u16 = 34;

struct St7789<'a> {
    spi: Spi<'a, Blocking>,
    cs: Output<'a>,
    dc: Output<'a>,
    rst: Output<'a>,
}

impl<'a> St7789<'a> {
    fn write_cmd(&mut self, cmd: u8) {
        self.dc.set_low();
        self.cs.set_low();
        let _ = self.spi.write(&[cmd]);
        self.cs.set_high();
    }

    fn write_data(&mut self, data: &[u8]) {
        self.dc.set_high();
        self.cs.set_low();
        let _ = self.spi.write(data);
        self.cs.set_high();
    }

    fn init(&mut self) {
        self.rst.set_high();
        delay_ms(20);
        self.rst.set_low();
        delay_ms(50);
        self.rst.set_high();
        delay_ms(120);
        self.write_cmd(0x01);
        delay_ms(150);
        self.write_cmd(0x11);
        delay_ms(120);
        self.write_cmd(0x3A);
        self.write_data(&[0x55]);
        self.write_cmd(0x36);
        self.write_data(&[0x00]);
        self.write_cmd(0x21);
        self.write_cmd(0x13);
        delay_ms(10);
        self.write_cmd(0x29);
        delay_ms(50);
    }

    fn set_window(&mut self, x0: u16, y0: u16, x1: u16, y1: u16) {
        let xs = x0 + LCD_COL_OFFSET;
        let xe = x1 + LCD_COL_OFFSET;
        self.write_cmd(0x2A);
        self.write_data(&[(xs >> 8) as u8, xs as u8, (xe >> 8) as u8, xe as u8]);
        self.write_cmd(0x2B);
        self.write_data(&[(y0 >> 8) as u8, y0 as u8, (y1 >> 8) as u8, y1 as u8]);
        self.write_cmd(0x2C);
    }

    fn fill_rows(&mut self, y0: u16, y1: u16, color: u16) {
        let mut row = [0u8; LCD_W as usize * 2];
        let hi = (color >> 8) as u8;
        let lo = (color & 0xFF) as u8;
        for c in row.chunks_exact_mut(2) {
            c[0] = hi;
            c[1] = lo;
        }
        self.set_window(0, y0, LCD_W - 1, y1);
        self.dc.set_high();
        self.cs.set_low();
        for _ in y0..=y1 {
            let _ = self.spi.write(&row);
        }
        self.cs.set_high();
    }

    fn render_spectrum(&mut self, bars: &[u32; 13], colors: &[u32; 13]) {
        let mut row = [0u8; LCD_W as usize * 2];
        self.set_window(0, 18, LCD_W - 1, 209);
        self.dc.set_high();
        self.cs.set_low();
        for y in 0u32..192 {
            for x in 0u32..LCD_W as u32 {
                let ch = (x / 16) as usize;
                let (bh, col) = if ch < 13 && x < 208 { (bars[ch], colors[ch]) } else { (0, 0) };
                let px = unsafe { gpu_spectrum_pixel_rgb565(x, y, bh, col) } as u16;
                let idx = (x as usize) * 2;
                row[idx] = (px >> 8) as u8;
                row[idx + 1] = (px & 0xFF) as u8;
            }
            let _ = self.spi.write(&row);
        }
        self.cs.set_high();
    }

    fn render_horizon(&mut self, pitch_px: i32, roll_q8: i32) {
        let mut row = [0u8; LCD_W as usize * 2];
        self.set_window(0, 214, LCD_W - 1, 319);
        self.dc.set_high();
        self.cs.set_low();
        for y in 0u32..106 {
            for x in 0u32..LCD_W as u32 {
                let px = unsafe { gpu_tilt_horizon_rgb565(x, y, pitch_px, roll_q8) } as u16;
                let idx = (x as usize) * 2;
                row[idx] = (px >> 8) as u8;
                row[idx + 1] = (px & 0xFF) as u8;
            }
            let _ = self.spi.write(&row);
        }
        self.cs.set_high();
    }
}

#[derive(Clone, Copy)]
enum ImuKind {
    None,
    Qmi8658(u8),
}

fn probe_i2c_bus<'d>(
    i2c: &mut I2c<'d, Blocking>,
    label: &str,
    log: &mut UartLog<'_>,
) -> (usize, ImuKind) {
    let mut found = 0usize;
    let mut imu = ImuKind::None;
    for addr in 0x08u8..=0x77u8 {
        if i2c.write(addr, &[]).is_ok() {
            found += 1;
            log.s("[I2C ");
            log.s(label);
            log.s("] ACK addr=");
            log.hex8(addr);
            if addr == 0x6B || addr == 0x6A {
                let mut who = [0u8; 1];
                if i2c.write_read(addr, &[0x00], &mut who).is_ok() {
                    log.s(" WHO_AM_I=");
                    log.hex8(who[0]);
                    if who[0] == 0x05 {
                        log.s(" (QMI8658!)");
                        imu = ImuKind::Qmi8658(addr);
                        let _ = i2c.write(addr, &[0x02, 0x40]); // CTRL1 auto-inc
                        let _ = i2c.write(addr, &[0x03, 0x05]); // CTRL2 accel 2g 250Hz
                        let _ = i2c.write(addr, &[0x04, 0x45]); // CTRL3 gyro 512dps 250Hz
                        let _ = i2c.write(addr, &[0x08, 0x03]); // CTRL7 enable A+G
                    }
                }
            }
            log.nl();
        }
    }
    (found, imu)
}

#[main]
fn main() -> ! {
    let peripherals = esp_hal::init(esp_hal::Config::default());
    esp_alloc::heap_allocator!(size: 72 * 1024);
    let uart = Uart::new(
        peripherals.UART0,
        UartConfig::default().with_baudrate(115_200),
    )
    .unwrap()
    .with_tx(peripherals.GPIO16);
    let mut log = UartLog { uart };

    log.nl();
    log.s("==========================================================");
    log.nl();
    log.s("[ESP32-C6 W15] Wi-Fi 6 + LCD + 13 GPU Kernels (incl. crc64-rs)");
    log.nl();
    log.s("==========================================================");
    log.nl();

    // 1. On-chip parity suite (all 9 kernels, incl. cross-function R_RISCV_JAL pipeline!)
    let mut pass = 0u64;

    let mut ok = true;
    for r in [-105i32, -95, -80, -60, -35, -10] {
        if unsafe { gpu_rssi_to_bar_px(r, 180) } != ref_rssi_to_bar_px(r, 180) { ok = false; }
    }
    if ok { pass += 1; log.s("[OK] 1/13 gpu_rssi_to_bar_px"); } else { log.s("[FAIL] 1/13 rssi_bar"); }
    log.nl();

    let mut ok = true;
    for r in [-95i32, -85, -84, -72, -71, -55, -54, -30] {
        if unsafe { gpu_rssi_to_rgb565(r) } != ref_rssi_to_rgb565(r) { ok = false; }
    }
    if ok { pass += 1; log.s("[OK] 2/13 gpu_rssi_to_rgb565"); } else { log.s("[FAIL] 2/13 rssi_rgb"); }
    log.nl();

    let mut ok = true;
    let mut ga = 0i32;
    let mut ra = 0i32;
    for step in 0i32..20 {
        let g = (step * 7) - 50;
        let a = (step * 1200) - 10000;
        ga = unsafe { gpu_imu_fuse_q16(ga, g, a, 16) };
        ra = ref_imu_fuse_q16(ra, g, a, 16);
        if ga != ra { ok = false; }
    }
    if ok { pass += 1; log.s("[OK] 3/13 gpu_imu_fuse_q16"); } else { log.s("[FAIL] 3/13 imu_fuse"); }
    log.nl();

    let ok = unsafe { gpu_biquad_iir_q12(-50, -70, -65, 1024) }
        == ref_biquad_iir_q12(-50, -70, -65, 1024);
    if ok { pass += 1; log.s("[OK] 4/13 gpu_biquad_iir_q12"); } else { log.s("[FAIL] 4/13 biquad"); }
    log.nl();

    let gc = unsafe { gpu_chacha_mix(0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF01) };
    let rc = ref_chacha_mix(0x1122_3344, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF01);
    if gc == rc { pass += 1; log.s("[OK] 5/13 gpu_chacha_mix="); log.hex32(gc); } else { log.s("[FAIL] 5/13 chacha"); }
    log.nl();

    let mut g_crc = 0xFFFF_FFFFu32;
    let mut r_crc = 0xFFFF_FFFFu32;
    for b in 0u32..128 {
        g_crc = unsafe { gpu_crc32_step(g_crc, b) };
        r_crc = ref_crc32_step(r_crc, b);
    }
    if g_crc == r_crc { pass += 1; log.s("[OK] 6/13 gpu_crc32_step"); } else { log.s("[FAIL] 6/13 crc32"); }
    log.nl();

    let mut gs = 0u32;
    let mut rs = 0u32;
    for y in (0u32..192).step_by(4) {
        for x in (0u32..172).step_by(4) {
            gs = gs.wrapping_add(unsafe { gpu_spectrum_pixel_rgb565(x, y, 110, 0x07E0) });
            rs = rs.wrapping_add(ref_spectrum_pixel_rgb565(x, y, 110, 0x07E0));
        }
    }
    if gs == rs { pass += 1; log.s("[OK] 7/13 gpu_spectrum_pixel_rgb565"); } else { log.s("[FAIL] 7/13 spectrum"); }
    log.nl();

    let mut gh = 0u32;
    let mut rh = 0u32;
    for y in (0u32..106).step_by(3) {
        for x in (0u32..172).step_by(4) {
            gh = gh.wrapping_add(unsafe { gpu_tilt_horizon_rgb565(x, y, -8, 64) });
            rh = rh.wrapping_add(ref_tilt_horizon_rgb565(x, y, -8, 64));
        }
    }
    if gh == rh { pass += 1; log.s("[OK] 8/13 gpu_tilt_horizon_rgb565"); } else { log.s("[FAIL] 8/13 horizon"); }
    log.nl();

    let mut gp = 0x1234_5678u32;
    let mut rp = 0x1234_5678u32;
    for step in 0i32..16 {
        let rssi = -92 + step * 3;
        gp = unsafe { gpu_telemetry_pipeline(rssi, -70, gp, 180) };
        rp = ref_telemetry_pipeline(rssi, -70, rp, 180);
    }
    if gp == rp {
        pass += 1;
        log.s("[OK] 9/13 gpu_telemetry_pipeline (3x R_RISCV_JAL) out=");
        log.hex32(gp);
    } else {
        log.s("[FAIL] 9/13 pipeline");
    }
    log.nl();

    let mut ok = true;
    for &rf in &[false, true] {
        for &(p, v) in &[(0x07u8, 0xA5u8), (0x31, 0x31), (0x9B, 0xFF)] {
            if unsafe { gpu_crc8_rs(p, rf, v) } != ref_crc8_rs(p, rf, v) { ok = false; }
        }
    }
    if ok { pass += 1; log.s("[OK] 10/13 gpu_crc8_rs (reflect T/F)"); } else { log.s("[FAIL] 10/13 crc8_rs"); }
    log.nl();

    let mut ok = true;
    for &rf in &[false, true] {
        for &(p, v) in &[(0x1021u16, 0x3132u16), (0x8005, 0xABCD), (0xA001, 0xFFFF)] {
            if unsafe { gpu_crc16_rs(p, rf, v) } != ref_crc16_rs(p, rf, v) { ok = false; }
        }
    }
    if ok { pass += 1; log.s("[OK] 11/13 gpu_crc16_rs (reflect T/F)"); } else { log.s("[FAIL] 11/13 crc16_rs"); }
    log.nl();

    let mut ok = true;
    for &rf in &[false, true] {
        for &(p, v) in &[(0x04C1_1DB7u32, 0x0000_0031u32), (0xEDB8_8320, 0xFFFF_FFFF), (0x1EDC_6F41, 0x8000_0001)] {
            if unsafe { gpu_crc32_rs(p, rf, v) } != ref_crc32_rs(p, rf, v) { ok = false; }
        }
    }
    if ok { pass += 1; log.s("[OK] 12/13 gpu_crc32_rs (reflect T/F)"); } else { log.s("[FAIL] 12/13 crc32_rs"); }
    log.nl();

    let mut ok = true;
    for &rf in &[false, true] {
        for &(p, v) in &[
            (0x42F0_E1EB_A9EA_3693u64, 0x0000_0000_0000_0031u64),
            (0xC96C_5795_D787_0F42u64, 0x0123_4567_89AB_CDEFu64),
            (0x95AC_9329_AC4B_C9B5u64, 0xFFFF_FFFF_FFFF_FFFFu64),
        ] {
            if unsafe { gpu_crc64_rs(p, rf, v) } != ref_crc64_rs(p, rf, v) { ok = false; }
        }
    }
    if ok { pass += 1; log.s("[OK] 13/13 gpu_crc64_rs (reflect T/F)"); } else { log.s("[FAIL] 13/13 crc64_rs"); }
    log.nl();

    // Hardware microsecond benchmark: ChaCha ARX + Telemetry pipeline + crc32_rs (reflect T/F)
    let t0 = Instant::now();
    let mut cc_g = 1u32;
    for i in 0u32..4_000 {
        cc_g ^= unsafe { gpu_chacha_mix(black_box(i), black_box(cc_g), 0x9E37_79B9, 0x7F4A_7C15) };
    }
    let chacha_g_us = t0.elapsed().as_micros();

    let t1 = Instant::now();
    let mut cc_r = 1u32;
    for i in 0u32..4_000 {
        cc_r ^= ref_chacha_mix(black_box(i), black_box(cc_r), 0x9E37_79B9, 0x7F4A_7C15);
    }
    let chacha_r_us = t1.elapsed().as_micros();
    black_box((cc_g, cc_r));

    let t2 = Instant::now();
    let mut tp_g = 0xFFFF_FFFFu32;
    for i in 0i32..2_000 {
        tp_g = unsafe { gpu_telemetry_pipeline(black_box(-88 + (i & 31)), -65, black_box(tp_g), 180) };
    }
    let pipe_g_us = t2.elapsed().as_micros();

    let t3 = Instant::now();
    let mut tp_r = 0xFFFF_FFFFu32;
    for i in 0i32..2_000 {
        tp_r = ref_telemetry_pipeline(black_box(-88 + (i & 31)), -65, black_box(tp_r), 180);
    }
    let pipe_r_us = t3.elapsed().as_micros();
    black_box((tp_g, tp_r));

    let t4 = Instant::now();
    let mut c32_g = 0u32;
    for i in 0u32..4_000 {
        c32_g ^= unsafe { gpu_crc32_rs(0x04C1_1DB7, (i & 1) != 0, black_box(i ^ c32_g)) };
    }
    let crc_rs_g_us = t4.elapsed().as_micros();

    let t5 = Instant::now();
    let mut c32_r = 0u32;
    for i in 0u32..4_000 {
        c32_r ^= ref_crc32_rs(0x04C1_1DB7, (i & 1) != 0, black_box(i ^ c32_r));
    }
    let crc_rs_r_us = t5.elapsed().as_micros();
    black_box((c32_g, c32_r));

    let t6 = Instant::now();
    let mut c64_g = 0u64;
    for i in 0u64..2_000 {
        c64_g ^= unsafe { gpu_crc64_rs(0x42F0_E1EB_A9EA_3693, (i & 1) != 0, black_box(i ^ c64_g)) };
    }
    let crc64_rs_g_us = t6.elapsed().as_micros();

    let t7 = Instant::now();
    let mut c64_r = 0u64;
    for i in 0u64..2_000 {
        c64_r ^= ref_crc64_rs(0x42F0_E1EB_A9EA_3693, (i & 1) != 0, black_box(i ^ c64_r));
    }
    let crc64_rs_r_us = t7.elapsed().as_micros();
    black_box((c64_g, c64_r));

    log.s("[W15 HIL] PASS ");
    log.u64_dec(pass);
    log.s("/13 | chacha4k: gpu=");
    log.u64_dec(chacha_g_us);
    log.s("us ref=");
    log.u64_dec(chacha_r_us);
    log.s("us | pipe2k: gpu=");
    log.u64_dec(pipe_g_us);
    log.s("us ref=");
    log.u64_dec(pipe_r_us);
    log.s("us | crc32rs4k: gpu=");
    log.u64_dec(crc_rs_g_us);
    log.s("us ref=");
    log.u64_dec(crc_rs_r_us);
    log.s("us | crc64rs2k: gpu=");
    log.u64_dec(crc64_rs_g_us);
    log.s("us ref=");
    log.u64_dec(crc64_rs_r_us);
    log.s("us");
    log.nl();

    // 2. I2C IMU auto-probe (GPIO18/19 first, then GPIO2/3)
    let mut i2c_opt: Option<I2c<'_, Blocking>> = None;
    let mut imu_kind = ImuKind::None;
    let mut i2c_primary = I2c::new(
        peripherals.I2C0,
        I2cConfig::default().with_frequency(Rate::from_khz(100)),
    )
    .unwrap()
    .with_sda(peripherals.GPIO18)
    .with_scl(peripherals.GPIO19);
    let (n1, k1) = probe_i2c_bus(&mut i2c_primary, "18/19", &mut log);
    log.s("[I2C] GPIO18/19 devices=");
    log.u64_dec(n1 as u64);
    log.nl();
    if matches!(k1, ImuKind::Qmi8658(_)) {
        imu_kind = k1;
        i2c_opt = Some(i2c_primary);
    } else {
        drop(i2c_primary);
        log.s("[I2C] no QMI8658 on GPIO18/19 (non-touch LCD-1.47); using synthetic gyro wave in gpu_imu_fuse_q16");
        log.nl();
    }

    // 3. Init ST7789 1.47" LCD (SCLK=GPIO7, MOSI=GPIO6, CS=GPIO14, DC=GPIO15, RST=GPIO21, BL=GPIO22)
    let spi = Spi::new(
        peripherals.SPI2,
        SpiConfig::default()
            .with_frequency(Rate::from_mhz(40))
            .with_mode(Mode::_0),
    )
    .unwrap()
    .with_sck(peripherals.GPIO7)
    .with_mosi(peripherals.GPIO6);
    let cs = Output::new(peripherals.GPIO14, Level::High, OutputConfig::default());
    let dc = Output::new(peripherals.GPIO15, Level::Low, OutputConfig::default());
    let rst = Output::new(peripherals.GPIO21, Level::High, OutputConfig::default());
    let mut bl = Output::new(peripherals.GPIO22, Level::Low, OutputConfig::default());
    let mut lcd = St7789 { spi, cs, dc, rst };
    lcd.init();
    lcd.fill_rows(0, 15, if pass == 13 { 0x07E0 } else { 0xF800 });
    lcd.fill_rows(16, 17, 0xFFFF);
    lcd.fill_rows(210, 213, 0x4208);
    bl.set_high();

    // 4. Start esp-rtos preemptive scheduler & real 2.4 GHz Wi-Fi 6 controller!
    let timg0 = TimerGroup::new(peripherals.TIMG0);
    esp_rtos::start(timg0.timer0);
    let ctrl_cfg = ControllerConfig::default()
        .with_initial_config(WifiConfig::Station(StationConfig::default()));
    let mut wifi = WifiController::new(peripherals.WIFI, ctrl_cfg).unwrap();
    log.s("[WIFI] esp-radio 1.0.0-rc.0 + esp-rtos started OK!");
    log.nl();

    let mut ch_smooth = [-95i32; 13];
    let mut bars = [0u32; 13];
    let mut colors = [0x07E0u32; 13];
    let mut angle_q16 = 0i32;
    let mut scan_round = 0u32;
    let mut crc_stream = 0xFFFF_FFFFu32;

    loop {
        // Real 2.4 GHz Wi-Fi scan
        let t_scan = Instant::now();
        let scan_cfg = ScanConfig::default().with_max(16);
        let mut ch_peak = [-100i32; 13];
        match block_on_poll(wifi.scan_async(&scan_cfg)) {
            Ok(aps) => {
                let scan_ms = t_scan.elapsed().as_millis();
                log.s("[WIFI] scan#");
                log.u64_dec(scan_round as u64);
                log.s(" found=");
                log.u64_dec(aps.len() as u64);
                log.s(" APs in ");
                log.u64_dec(scan_ms);
                log.s("ms");
                log.nl();
                for (idx, ap) in aps.iter().enumerate() {
                    let ch = ap.channel as usize;
                    let rssi = ap.signal_strength as i32;
                    if (1..=13).contains(&ch) && rssi > ch_peak[ch - 1] {
                        ch_peak[ch - 1] = rssi;
                    }
                    if scan_round < 2 && idx < 8 {
                        log.s("  ch=");
                        log.u64_dec(ap.channel as u64);
                        log.s(" rssi=");
                        log.i32_dec(rssi);
                        log.s("dBm ssid=");
                        log.bytes_sanitized(ap.ssid.as_bytes());
                        log.nl();
                    }
                }
            }
            Err(_) => {
                log.s("[WIFI] scan err");
                log.nl();
            }
        }

        // Process all 13 channels via GPU-compiled pipeline & display kernels!
        for ch in 0..13 {
            let s = unsafe { gpu_biquad_iir_q12(ch_peak[ch], ch_peak[ch], ch_smooth[ch], 2048) };
            ch_smooth[ch] = s;
            bars[ch] = unsafe { gpu_rssi_to_bar_px(s, 184) }.max(2) as u32;
            colors[ch] = unsafe { gpu_rssi_to_rgb565(s) };
            crc_stream = unsafe { gpu_telemetry_pipeline(s, ch_smooth[ch], crc_stream, 184) };
        }
        let t_spec = Instant::now();
        lcd.render_spectrum(&bars, &colors);
        let spec_us = t_spec.elapsed().as_micros();
        log.s("[LCD] spec_us=");
        log.u64_dec(spec_us);
        log.s(" tele_crc=");
        log.hex32(crc_stream);
        log.nl();

        // Render 12 smooth horizon frames using GPU-compiled IMU filter + horizon shader
        for f in 0i32..12 {
            let (gyro_q8, accel_q16) = match (imu_kind, i2c_opt.as_mut()) {
                (ImuKind::Qmi8658(addr), Some(i2c)) => {
                    let mut raw = [0u8; 12];
                    if i2c.write_read(addr, &[0x35], &mut raw).is_ok() {
                        let ax = i16::from_le_bytes([raw[0], raw[1]]) as i32;
                        let gx = i16::from_le_bytes([raw[6], raw[7]]) as i32;
                        (gx >> 4, ax * 2)
                    } else {
                        (0, 0)
                    }
                }
                _ => {
                    let phase = ((scan_round as i32) * 12 + f) & 31;
                    let tri = if phase < 16 { phase - 8 } else { 24 - phase };
                    (tri * 12, tri * 2400)
                }
            };
            angle_q16 = unsafe { gpu_imu_fuse_q16(angle_q16, gyro_q8, accel_q16, 16) };
            let pitch = (angle_q16 >> 10).clamp(-30, 30);
            let roll_q8 = (angle_q16 >> 8).clamp(-120, 120);
            lcd.render_horizon(pitch, roll_q8);
        }
        scan_round = scan_round.wrapping_add(1);
    }
}
