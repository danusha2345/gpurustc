#![no_std]
#![no_main]

use core::hint::black_box;
use esp_hal::{
    Blocking,
    gpio::{Level, Output, OutputConfig},
    main,
    spi::{
        Mode,
        master::{Config as SpiConfig, Spi},
    },
    time::{Instant, Rate},
    uart::{Config as UartConfig, Uart},
};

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

unsafe extern "C" {
    fn gpu_pid_step_q8(err: i32, prev_err: i32, integral: i32, kp: i32) -> i32;
    fn gpu_crc32_step(crc_in: u32, byte_val: u32) -> u32;
    fn gpu_adc_clamp_scale(raw: i32, offset: i32, max_val: i32) -> i32;
    fn gpu_fib_mcu(n: i32) -> i32;
    fn gpu_plasma_rgb565(x: u32, y: u32, frame: u32) -> u32;
}

#[inline(never)]
fn ref_pid_step_q8(err: i32, prev_err: i32, integral: i32, kp: i32) -> i32 {
    let deriv = err.wrapping_sub(prev_err);
    let p_term = err.wrapping_mul(kp);
    let i_term = integral.wrapping_mul(2);
    let d_term = deriv.wrapping_mul(5);
    p_term.wrapping_add(i_term).wrapping_add(d_term) >> 8
}

#[inline(never)]
fn ref_crc32_step(crc_in: u32, byte_val: u32) -> u32 {
    let mut crc = crc_in ^ (byte_val & 0xFF);
    let mut bit: u32 = 0;
    while bit < 8 {
        if (crc & 1) != 0 {
            crc = (crc >> 1) ^ 0xEDB88320;
        } else {
            crc >>= 1;
        }
        bit += 1;
    }
    crc
}

#[inline(never)]
fn ref_adc_clamp_scale(raw: i32, offset: i32, max_val: i32) -> i32 {
    let mut v = raw.wrapping_sub(offset);
    if v < 0 {
        v = 0;
    }
    if v > max_val {
        v = max_val;
    }
    v.wrapping_mul(3)
}

#[inline(never)]
fn ref_fib_mcu(n: i32) -> i32 {
    let mut a: i32 = 0;
    let mut b: i32 = 1;
    let mut i: i32 = 0;
    while i < n {
        let t = a.wrapping_add(b);
        a = b;
        b = t;
        i += 1;
    }
    a
}

#[inline(never)]
fn ref_plasma_rgb565(x: u32, y: u32, frame: u32) -> u32 {
    let f = frame & 0xFF;
    let mut r = x.wrapping_add(f) & 0x3F;
    if r >= 32 {
        r = 63 - r;
    }
    let mut b = (y >> 1).wrapping_add(f).wrapping_add(f) & 0x3F;
    if b >= 32 {
        b = 63 - b;
    }
    let g = (x ^ y).wrapping_add(f) & 0x3F;
    (r << 11) | (g << 5) | b
}

// Waveshare ESP32-C6-LCD-1.47 ST7789 172x320 constants
const LCD_W: u16 = 172;
const LCD_H: u16 = 320;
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

        self.write_cmd(0x01); // SWRESET
        delay_ms(150);
        self.write_cmd(0x11); // SLPOUT
        delay_ms(120);

        self.write_cmd(0x3A); // COLMOD
        self.write_data(&[0x55]); // 16-bit RGB565
        self.write_cmd(0x36); // MADCTL
        self.write_data(&[0x00]); // portrait
        self.write_cmd(0x21); // INVON (IPS ST7789)
        self.write_cmd(0x13); // NORON
        delay_ms(10);
        self.write_cmd(0x29); // DISPON
        delay_ms(50);
    }

    fn set_window(&mut self, x0: u16, y0: u16, x1: u16, y1: u16) {
        let xs = x0 + LCD_COL_OFFSET;
        let xe = x1 + LCD_COL_OFFSET;
        self.write_cmd(0x2A); // CASET
        self.write_data(&[(xs >> 8) as u8, xs as u8, (xe >> 8) as u8, xe as u8]);
        self.write_cmd(0x2B); // RASET
        self.write_data(&[(y0 >> 8) as u8, y0 as u8, (y1 >> 8) as u8, y1 as u8]);
        self.write_cmd(0x2C); // RAMWR
    }

    fn fill_rows(&mut self, y0: u16, y1: u16, color: u16) {
        let mut row = [0u8; LCD_W as usize * 2];
        let hi = (color >> 8) as u8;
        let lo = (color & 0xFF) as u8;
        for chunk in row.chunks_exact_mut(2) {
            chunk[0] = hi;
            chunk[1] = lo;
        }
        self.set_window(0, y0, LCD_W - 1, y1);
        self.dc.set_high();
        self.cs.set_low();
        for _ in y0..=y1 {
            let _ = self.spi.write(&row);
        }
        self.cs.set_high();
    }

    fn render_plasma_gpu(&mut self, y_start: u16, frame: u32) {
        let mut row = [0u8; LCD_W as usize * 2];
        self.set_window(0, y_start, LCD_W - 1, LCD_H - 1);
        self.dc.set_high();
        self.cs.set_low();
        for y in y_start..LCD_H {
            for x in 0..LCD_W {
                let px = unsafe { gpu_plasma_rgb565(x as u32, y as u32, frame) } as u16;
                let idx = (x as usize) * 2;
                row[idx] = (px >> 8) as u8;
                row[idx + 1] = (px & 0xFF) as u8;
            }
            let _ = self.spi.write(&row);
        }
        self.cs.set_high();
    }
}

#[main]
fn main() -> ! {
    let peripherals = esp_hal::init(esp_hal::Config::default());
    let uart = Uart::new(
        peripherals.UART0,
        UartConfig::default().with_baudrate(115_200),
    )
    .unwrap()
    .with_tx(peripherals.GPIO16);
    let mut log = UartLog { uart };

    log.nl();
    log.s("[ESP32-C6 HIL] gpurustc Wave 9B RV32IMAC -Os (zero core::fmt)");
    log.nl();

    let mut pass_count = 0u64;

    // 1. pid_step_q8
    let mut ok = true;
    for err in [-1200i32, -25, 0, 17, 512, 4095] {
        for prev in [-800i32, 0, 300] {
            if unsafe { gpu_pid_step_q8(err, prev, 123, 64) }
                != ref_pid_step_q8(err, prev, 123, 64)
            {
                ok = false;
            }
        }
    }
    if ok {
        pass_count += 1;
        log.s("[OK] 1/5 gpu_pid_step_q8");
        log.nl();
    } else {
        log.s("[FAIL] 1/5 gpu_pid_step_q8");
        log.nl();
    }

    // 2. crc32_step (256-byte chain)
    let mut gc = 0xFFFF_FFFFu32;
    let mut rc = 0xFFFF_FFFFu32;
    for b in 0u32..256 {
        gc = unsafe { gpu_crc32_step(gc, b) };
        rc = ref_crc32_step(rc, b);
    }
    if gc == rc {
        pass_count += 1;
        log.s("[OK] 2/5 gpu_crc32_step crc=");
        log.hex32(!gc);
        log.nl();
    } else {
        log.s("[FAIL] 2/5 gpu_crc32_step");
        log.nl();
    }

    // 3. adc_clamp_scale
    let mut ok = true;
    for raw in [-50i32, 0, 100, 500, 1200, 4095, 9000] {
        if unsafe { gpu_adc_clamp_scale(raw, 250, 3000) } != ref_adc_clamp_scale(raw, 250, 3000) {
            ok = false;
        }
    }
    if ok {
        pass_count += 1;
        log.s("[OK] 3/5 gpu_adc_clamp_scale");
        log.nl();
    } else {
        log.s("[FAIL] 3/5 gpu_adc_clamp_scale");
        log.nl();
    }

    // 4. fib_mcu(0..=30)
    let mut ok = true;
    for n in 0i32..=30 {
        if unsafe { gpu_fib_mcu(n) } != ref_fib_mcu(n) {
            ok = false;
        }
    }
    if ok {
        pass_count += 1;
        log.s("[OK] 4/5 gpu_fib_mcu fib(30)=");
        log.u64_dec(unsafe { gpu_fib_mcu(30) } as u64);
        log.nl();
    } else {
        log.s("[FAIL] 4/5 gpu_fib_mcu");
        log.nl();
    }

    // 5. full 172x320 = 55,040-pixel checksum
    let mut gs = 0u32;
    let mut rs = 0u32;
    for y in 0u32..LCD_H as u32 {
        for x in 0u32..LCD_W as u32 {
            gs = gs.wrapping_add(unsafe { gpu_plasma_rgb565(x, y, 7) });
            rs = rs.wrapping_add(ref_plasma_rgb565(x, y, 7));
        }
    }
    if gs == rs {
        pass_count += 1;
        log.s("[OK] 5/5 gpu_plasma_rgb565 sum=");
        log.hex32(gs);
        log.nl();
    } else {
        log.s("[FAIL] 5/5 gpu_plasma_rgb565");
        log.nl();
    }

    // Benchmarks on real 160 MHz ESP32-C6 silicon
    let t0 = Instant::now();
    let mut ai = 0i32;
    for i in 0i32..10_000 {
        ai = ai.wrapping_add(unsafe {
            gpu_pid_step_q8(black_box(i), black_box(i - 3), black_box(42), black_box(19))
        });
    }
    let gpu_pid_us = t0.elapsed().as_micros();

    let t1 = Instant::now();
    let mut ar = 0i32;
    for i in 0i32..10_000 {
        ar = ar.wrapping_add(ref_pid_step_q8(
            black_box(i),
            black_box(i - 3),
            black_box(42),
            black_box(19),
        ));
    }
    let ref_pid_us = t1.elapsed().as_micros();
    black_box((ai, ar));

    let t2 = Instant::now();
    let mut gc = 0xFFFF_FFFFu32;
    for i in 0u32..4_096 {
        gc = unsafe { gpu_crc32_step(black_box(gc), black_box(i)) };
    }
    let gpu_crc_us = t2.elapsed().as_micros();

    let t3 = Instant::now();
    let mut rc = 0xFFFF_FFFFu32;
    for i in 0u32..4_096 {
        rc = ref_crc32_step(black_box(rc), black_box(i));
    }
    let ref_crc_us = t3.elapsed().as_micros();
    black_box((gc, rc));

    let t4 = Instant::now();
    let mut gp = 0u32;
    for y in 0u32..LCD_H as u32 {
        for x in 0u32..LCD_W as u32 {
            gp = gp.wrapping_add(unsafe {
                gpu_plasma_rgb565(black_box(x), black_box(y), black_box(1))
            });
        }
    }
    let gpu_plasma_us = t4.elapsed().as_micros();

    let t5 = Instant::now();
    let mut rp = 0u32;
    for y in 0u32..LCD_H as u32 {
        for x in 0u32..LCD_W as u32 {
            rp = rp.wrapping_add(ref_plasma_rgb565(black_box(x), black_box(y), black_box(1)));
        }
    }
    let ref_plasma_us = t5.elapsed().as_micros();
    black_box((gp, rp));

    log.s("[ESP32-C6 HIL] PASS ");
    log.u64_dec(pass_count);
    log.s("/5 | pid10k: gpu=");
    log.u64_dec(gpu_pid_us);
    log.s("us ref=");
    log.u64_dec(ref_pid_us);
    log.s("us | crc4k: gpu=");
    log.u64_dec(gpu_crc_us);
    log.s("us ref=");
    log.u64_dec(ref_crc_us);
    log.s("us | plasma55k: gpu=");
    log.u64_dec(gpu_plasma_us);
    log.s("us ref=");
    log.u64_dec(ref_plasma_us);
    log.s("us");
    log.nl();

    // Initialize ST7789 172x320 SPI LCD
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
    lcd.fill_rows(0, 23, if pass_count == 5 { 0x07E0 } else { 0xF800 });
    lcd.fill_rows(24, 25, 0xFFFF);
    bl.set_high();

    let mut frame = 0u32;
    loop {
        let tf = Instant::now();
        lcd.render_plasma_gpu(26, frame);
        let render_us = tf.elapsed().as_micros();
        if frame < 5 || (frame % 30) == 0 {
            log.s("[ESP32-C6 LCD] frame=");
            log.u64_dec(frame as u64);
            log.s(" render_us=");
            log.u64_dec(render_us);
            log.s(" (~");
            log.u64_dec(if render_us > 0 { 1_000_000 / render_us } else { 0 });
            log.s(" FPS) banner=");
            log.s(if pass_count == 5 { "GREEN_PASS" } else { "RED_FAIL" });
            log.nl();
        }
        frame = frame.wrapping_add(1);
    }
}
