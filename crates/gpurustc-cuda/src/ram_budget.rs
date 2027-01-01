//! Adaptive host RAM & pinned DMA budget controller (zero external crates).
//!
//! Queries live physical RAM (`GlobalMemoryStatusEx` on Windows, `/proc/meminfo`
//! on Linux) so pinned page-locked DMA buffers and multi-stream double-buffering
//! scale automatically across 8 GiB laptops, 128 GiB desktops, and 192+ GiB
//! workstations without risking OOM or swap thrashing.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostRamInfo {
    pub total_bytes: u64,
    pub avail_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RamBudget {
    pub total_ram_bytes: u64,
    pub avail_ram_bytes: u64,
    /// Per-GPU cap for pinned (page-locked) host DMA allocations / registrations.
    pub pinned_budget_bytes: usize,
    /// Maximum overlapping pipeline stream slots (`0`, `1`, or `2`).
    pub max_pipeline_slots: usize,
    /// `"auto"` or `"env"`.
    pub budget_source: &'static str,
}

const ONE_MIB: u64 = 1024 * 1024;
const ONE_GIB: u64 = 1024 * 1024 * 1024;
const FALLBACK_TOTAL_BYTES: u64 = 8 * ONE_GIB;
const FALLBACK_AVAIL_BYTES: u64 = 4 * ONE_GIB;
const MAX_TOTAL_PINNED_BYTES: u64 = 2 * ONE_GIB;
const MAX_PER_GPU_PINNED_BYTES: u64 = ONE_GIB;

#[cfg(windows)]
#[repr(C)]
struct MemoryStatusEx {
    dw_length: u32,
    dw_memory_load: u32,
    ull_total_phys: u64,
    ull_avail_phys: u64,
    ull_total_page_file: u64,
    ull_avail_page_file: u64,
    ull_total_virtual: u64,
    ull_avail_virtual: u64,
    ull_avail_extended_virtual: u64,
}

#[cfg(windows)]
unsafe extern "system" {
    fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
}

/// Query host physical memory capacity and currently available RAM.
pub fn query_host_ram() -> HostRamInfo {
    #[cfg(windows)]
    {
        let mut status = MemoryStatusEx {
            dw_length: core::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
        if ok != 0 && status.ull_total_phys > 0 {
            return HostRamInfo {
                total_bytes: status.ull_total_phys,
                avail_bytes: status.ull_avail_phys.min(status.ull_total_phys),
            };
        }
        return HostRamInfo {
            total_bytes: FALLBACK_TOTAL_BYTES,
            avail_bytes: FALLBACK_AVAIL_BYTES,
        };
    }

    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            let mut total_kib = None;
            let mut avail_kib = None;
            let mut free_kib = None;
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    total_kib = parse_meminfo_kib(rest);
                } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    avail_kib = parse_meminfo_kib(rest);
                } else if let Some(rest) = line.strip_prefix("MemFree:") {
                    free_kib = parse_meminfo_kib(rest);
                }
            }
            if let Some(total) = total_kib {
                let total_bytes = total.saturating_mul(1024);
                let avail_bytes = avail_kib
                    .or(free_kib)
                    .unwrap_or(total / 2)
                    .saturating_mul(1024)
                    .min(total_bytes);
                if total_bytes > 0 {
                    return HostRamInfo {
                        total_bytes,
                        avail_bytes,
                    };
                }
            }
        }
        return HostRamInfo {
            total_bytes: FALLBACK_TOTAL_BYTES,
            avail_bytes: FALLBACK_AVAIL_BYTES,
        };
    }

    #[cfg(not(any(windows, target_os = "linux")))]
    {
        HostRamInfo {
            total_bytes: FALLBACK_TOTAL_BYTES,
            avail_bytes: FALLBACK_AVAIL_BYTES,
        }
    }
}

#[cfg(any(target_os = "linux", test))]
fn parse_meminfo_kib(rest: &str) -> Option<u64> {
    rest.split_whitespace().next()?.parse::<u64>().ok()
}

/// Compute adaptive pinned RAM budget and stream slot count from host RAM,
/// active GPU count, and optional `GPURUSTC_RAM_BUDGET_MB` override (`"auto"` or integer MiB).
pub fn resolve_ram_budget(
    ram: HostRamInfo,
    gpu_count: usize,
    env_override_mb: Option<&str>,
) -> RamBudget {
    let gpus = gpu_count.max(1) as u64;
    let mut budget_source = "auto";
    let pinned_budget_u64 = if let Some(raw) = env_override_mb {
        let trimmed = raw.trim();
        if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("auto") {
            if let Ok(mb) = trimmed.parse::<u64>() {
                budget_source = "env";
                mb.saturating_mul(ONE_MIB)
            } else {
                auto_per_gpu_pinned_bytes(ram, gpus)
            }
        } else {
            auto_per_gpu_pinned_bytes(ram, gpus)
        }
    } else {
        auto_per_gpu_pinned_bytes(ram, gpus)
    };

    let pinned_budget_bytes = pinned_budget_u64.min(usize::MAX as u64) as usize;
    let max_pipeline_slots = if pinned_budget_bytes >= (64 * ONE_MIB as usize) {
        2
    } else if pinned_budget_bytes >= (16 * ONE_MIB as usize) {
        1
    } else {
        0
    };

    RamBudget {
        total_ram_bytes: ram.total_bytes,
        avail_ram_bytes: ram.avail_bytes,
        pinned_budget_bytes,
        max_pipeline_slots,
        budget_source,
    }
}

#[inline]
fn auto_per_gpu_pinned_bytes(ram: HostRamInfo, gpu_count: u64) -> u64 {
    if ram.avail_bytes < ONE_GIB {
        return 0;
    }
    let total_cap = ram
        .avail_bytes
        .saturating_mul(15)
        .checked_div(100)
        .unwrap_or(0)
        .min(MAX_TOTAL_PINNED_BYTES);
    (total_cap / gpu_count.max(1)).min(MAX_PER_GPU_PINNED_BYTES)
}

/// Convenience helper reading `query_host_ram()` and `GPURUSTC_RAM_BUDGET_MB`.
pub fn current_ram_budget(gpu_count: usize) -> RamBudget {
    let raw = std::env::var("GPURUSTC_RAM_BUDGET_MB").ok();
    resolve_ram_budget(query_host_ram(), gpu_count, raw.as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_host_ram_returns_sane_values() {
        let ram = query_host_ram();
        assert!(ram.total_bytes >= 64 * ONE_MIB);
        assert!(ram.avail_bytes <= ram.total_bytes);
    }

    #[test]
    fn resolve_ram_budget_scales_with_ram_and_gpu_count() {
        // Low RAM (< 1 GiB free) disables pinned pool safely.
        let low = resolve_ram_budget(
            HostRamInfo {
                total_bytes: 2 * ONE_GIB,
                avail_bytes: 512 * ONE_MIB,
            },
            1,
            None,
        );
        assert_eq!(low.pinned_budget_bytes, 0);
        assert_eq!(low.max_pipeline_slots, 0);
        assert_eq!(low.budget_source, "auto");

        // 8 GiB free, 1 GPU -> 15% = 1228.8 MiB -> clamped to 1 GiB per GPU, 2 slots.
        let mid = resolve_ram_budget(
            HostRamInfo {
                total_bytes: 16 * ONE_GIB,
                avail_bytes: 8 * ONE_GIB,
            },
            1,
            None,
        );
        assert_eq!(mid.pinned_budget_bytes, ONE_GIB as usize);
        assert_eq!(mid.max_pipeline_slots, 2);

        // 192 GiB free, 2 GPUs -> total cap 2 GiB -> 1 GiB per GPU.
        let big2 = resolve_ram_budget(
            HostRamInfo {
                total_bytes: 192 * ONE_GIB,
                avail_bytes: 185 * ONE_GIB,
            },
            2,
            None,
        );
        assert_eq!(big2.pinned_budget_bytes, ONE_GIB as usize);
        assert_eq!(big2.max_pipeline_slots, 2);

        // 192 GiB free, 4 GPUs -> total cap 2 GiB -> 512 MiB per GPU.
        let big4 = resolve_ram_budget(
            HostRamInfo {
                total_bytes: 192 * ONE_GIB,
                avail_bytes: 185 * ONE_GIB,
            },
            4,
            None,
        );
        assert_eq!(big4.pinned_budget_bytes, (512 * ONE_MIB) as usize);
        assert_eq!(big4.max_pipeline_slots, 2);
    }

    #[test]
    fn resolve_ram_budget_honors_env_overrides() {
        let ram = HostRamInfo {
            total_bytes: 64 * ONE_GIB,
            avail_bytes: 48 * ONE_GIB,
        };
        let zero = resolve_ram_budget(ram, 1, Some("0"));
        assert_eq!(zero.pinned_budget_bytes, 0);
        assert_eq!(zero.max_pipeline_slots, 0);
        assert_eq!(zero.budget_source, "env");

        let single = resolve_ram_budget(ram, 1, Some("32"));
        assert_eq!(single.pinned_budget_bytes, (32 * ONE_MIB) as usize);
        assert_eq!(single.max_pipeline_slots, 1);
        assert_eq!(single.budget_source, "env");

        let auto = resolve_ram_budget(ram, 2, Some("auto"));
        assert_eq!(auto.pinned_budget_bytes, ONE_GIB as usize);
        assert_eq!(auto.budget_source, "auto");

        let invalid = resolve_ram_budget(ram, 1, Some("invalid"));
        assert_eq!(invalid.pinned_budget_bytes, ONE_GIB as usize);
        assert_eq!(invalid.budget_source, "auto");
    }

    #[test]
    fn parse_meminfo_kib_parses_values() {
        assert_eq!(parse_meminfo_kib("   16384000 kB"), Some(16_384_000));
        assert_eq!(parse_meminfo_kib(""), None);
    }
}
