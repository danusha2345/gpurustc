#![no_std]

#[unsafe(no_mangle)]
pub extern "C" fn gpu_rssi_to_bar_px(rssi_dbm: i32, max_h: i32) -> i32 {
    let mut r = rssi_dbm;
    if r < -95 {
        r = -95;
    }
    if r > -35 {
        r = -35;
    }
    ((r + 95) * max_h) / 60
}

#[unsafe(no_mangle)]
pub extern "C" fn gpu_rssi_to_rgb565(rssi_dbm: i32) -> u32 {
    if rssi_dbm >= -55 {
        0x07E0 // bright green
    } else if rssi_dbm >= -72 {
        0xFFE0 // yellow
    } else if rssi_dbm >= -85 {
        0xFD20 // orange
    } else {
        0xF800 // red
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn gpu_imu_fuse_q16(
    angle_q16: i32,
    gyro_dps_q8: i32,
    accel_angle_q16: i32,
    dt_ms: i32,
) -> i32 {
    let pred = angle_q16 + ((gyro_dps_q8 * dt_ms) >> 2);
    let fused = (pred * 15 + accel_angle_q16) >> 4;
    if fused > 32768 {
        32768
    } else if fused < -32768 {
        -32768
    } else {
        fused
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn gpu_biquad_iir_q12(x: i32, x1: i32, y1: i32, alpha_q12: i32) -> i32 {
    let avg = (x + x1) >> 1;
    let inv = 4096 - alpha_q12;
    (alpha_q12 * avg + inv * y1) >> 12
}

#[unsafe(no_mangle)]
pub extern "C" fn gpu_chacha_mix(mut a: u32, mut b: u32, mut c: u32, mut d: u32) -> u32 {
    let mut i: u32 = 0;
    while i < 8 {
        a = a + b;
        d = d ^ a;
        d = (d >> 16) | (d << 16);
        c = c + d;
        b = b ^ c;
        b = (b >> 20) | (b << 12);
        a = a + c;
        d = d ^ b;
        i = i + 1;
    }
    a ^ b ^ c ^ d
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
        bit = bit + 1;
    }
    crc
}

#[unsafe(no_mangle)]
pub extern "C" fn gpu_spectrum_pixel_rgb565(x: u32, y: u32, bar_h: u32, color565: u32) -> u32 {
    let from_bot = 191 - y;
    let in_slot = x & 15;
    if in_slot >= 12 {
        0x0841 // dark separator
    } else if from_bot < bar_h {
        if from_bot + 3 >= bar_h {
            0xFFFF // peak cap
        } else {
            color565
        }
    } else if (y & 31) == 0 {
        0x2104 // subtle horizontal grid
    } else {
        0x0000
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn gpu_tilt_horizon_rgb565(x: u32, y: u32, pitch_px: i32, roll_q8: i32) -> u32 {
    let dx = (x as i32) - 86;
    let line_y = 53 + pitch_px + ((dx * roll_q8) >> 8);
    let yi = y as i32;
    let mut diff = yi - line_y;
    if diff < 0 {
        diff = 0 - diff;
    }
    if diff <= 1 {
        0xFFFF // horizon line
    } else if yi >= 51 && yi <= 55 && dx >= -10 && dx <= 10 {
        0xFFE0 // center aircraft reticle
    } else if yi < line_y {
        0x0359 // sky blue
    } else {
        0x2AE4 // ground green
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn gpu_telemetry_pipeline(
    rssi_dbm: i32,
    prev_smooth: i32,
    crc_in: u32,
    max_h: i32,
) -> u32 {
    let smooth = gpu_biquad_iir_q12(rssi_dbm, rssi_dbm, prev_smooth, 1024);
    let bar = gpu_rssi_to_bar_px(smooth, max_h);
    let crc = gpu_crc32_step(crc_in, bar as u32);
    crc ^ ((bar as u32) & 0xFF)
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
