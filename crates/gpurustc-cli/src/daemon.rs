//! Warm persistent GPU compiler daemon (`gpurustc daemon start|status|stop`)
//! with an adaptive RAM LRU codegen cache (`hash(MIR + ABI) -> x86-64`) and
//! tiny-crate CPU routing (zero external crates).
//!
//! Eliminates repeated CUDA/HIP driver initialization and `.fatbin`/`.hsaco`
//! module loading across multi-crate `RUSTC_WRAPPER` builds (`cargo build`).

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
#[cfg(not(windows))]
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use gpurustc_codegen::codegen_module_cpu;
use gpurustc_cuda::ram_budget::{HostRamInfo, query_host_ram};
use gpurustc_cuda::{ActiveGpuBackend, GpuBackend, GpuCompilerContext, GpuCompilerPool};
use gpurustc_ir::{
    CodegenFuncMeta, CodegenResult, MirFuncHeader, MirInst, MirModule, MirOp, OptLevel, TargetAbi,
};

use crate::{find_cuda_kernel_binary, find_hip_kernel_binary, verify_gpu_vs_cpu_codegen, wrapper};

const WIRE_MAGIC: &[u8; 4] = b"GRCD";
const WIRE_VERSION: u8 = 1;
const OP_PING: u8 = 1;
const OP_SHUTDOWN: u8 = 2;
const OP_CODEGEN_MIR: u8 = 3;

const FLAG_VERIFY: u8 = 1 << 0;
const FLAG_FORCE_GPU: u8 = 1 << 1;
const FLAG_FORCE_CPU: u8 = 1 << 2;
const FLAG_OPT_LEVEL_SHIFT: u8 = 3;
const FLAG_OPT_LEVEL_MASK: u8 = 0b11 << FLAG_OPT_LEVEL_SHIFT;

pub const CACHE_MODE_MISS: u8 = 0;
pub const CACHE_MODE_FULL_HIT: u8 = 1;
pub const CACHE_MODE_PARTIAL_HIT: u8 = 2;

const ONE_MIB: u64 = 1024 * 1024;
const ONE_GIB: u64 = 1024 * 1024 * 1024;
const MAX_AUTO_CACHE_BYTES: u64 = 2 * ONE_GIB;
const MAX_PAYLOAD_BYTES: usize = 256 * 1024 * 1024;

/// Daemon integration mode from `GPURUSTC_DAEMON`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DaemonClientMode {
    /// Use daemon if already running; otherwise silently run in-process.
    Auto,
    /// Require daemon (auto-spawns background daemon if not running, still falls back on error).
    ForceOn,
    /// Never contact daemon.
    Off,
}

pub fn daemon_client_mode() -> DaemonClientMode {
    match std::env::var("GPURUSTC_DAEMON")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("0" | "false" | "no" | "off") => DaemonClientMode::Off,
        Some("1" | "true" | "yes" | "on") => DaemonClientMode::ForceOn,
        _ => DaemonClientMode::Auto,
    }
}

pub fn default_addr_file() -> PathBuf {
    if let Ok(raw) = std::env::var("GPURUSTC_DAEMON_ADDR_FILE") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    std::env::temp_dir().join("gpurustc_daemon.addr")
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct EndpointInfo {
    addr: String,
    pid: u32,
    token: u64,
}

fn read_endpoint(addr_file: &Path) -> Option<EndpointInfo> {
    let text = std::fs::read_to_string(addr_file).ok()?;
    let mut addr = None;
    let mut pid = 0u32;
    let mut token = None;
    for line in text.lines() {
        let line = line.trim();
        if let Some(v) = line.strip_prefix("addr=") {
            addr = Some(v.to_string());
        } else if let Some(v) = line.strip_prefix("pid=") {
            pid = v.parse().unwrap_or(0);
        } else if let Some(v) = line.strip_prefix("token=") {
            token = u64::from_str_radix(v, 16).ok();
        }
    }
    Some(EndpointInfo {
        addr: addr?,
        pid,
        token: token?,
    })
}

fn write_endpoint(addr_file: &Path, ep: &EndpointInfo) -> Result<(), String> {
    if let Some(parent) = addr_file.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    let body = format!("addr={}\npid={}\ntoken={:016x}\n", ep.addr, ep.pid, ep.token);
    std::fs::write(addr_file, body.as_bytes())
        .map_err(|e| format!("failed to write daemon addr file {}: {e}", addr_file.display()))
}

fn generate_auth_token() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x9e37_79b9_7f4a_7c15);
    let pid = std::process::id() as u64;
    let stack_anchor = &nanos as *const u64 as u64;
    splitmix64(nanos ^ pid.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ stack_anchor)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn fnv_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h
}

/// Deterministic 128-bit cache key for a single function or whole module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheKey(pub u64, pub u64);

fn hash_func_key(abi: TargetAbi, hdr: &MirFuncHeader, insts: &[MirInst]) -> CacheKey {
    let mut h1 = 0xcbf2_9ce4_8422_2325u64;
    let mut h2 = 0x517c_c1b7_2722_0a95u64;
    let tag = [
        (abi as u32).to_le_bytes(),
        (hdr.param_count as u32).to_le_bytes(),
        (hdr.reg_count as u32).to_le_bytes(),
        hdr.inst_count.to_le_bytes(),
        hdr.flags.to_le_bytes(),
    ];
    for chunk in &tag {
        h1 = fnv_update(h1, chunk);
        h2 = splitmix64(h2 ^ u32::from_le_bytes(*chunk) as u64);
    }
    let raw_insts = unsafe {
        core::slice::from_raw_parts(
            insts.as_ptr() as *const u8,
            insts.len() * core::mem::size_of::<MirInst>(),
        )
    };
    h1 = fnv_update(h1, raw_insts);
    for inst in insts {
        h2 = splitmix64(h2 ^ ((inst.op as u64) | ((inst.dst as u64) << 16) | ((inst.lhs as u64) << 32) | ((inst.rhs as u64) << 48)));
        h2 = splitmix64(h2 ^ (inst.imm as u64));
    }
    CacheKey(h1, h2)
}

fn hash_module_key(abi: TargetAbi, funcs: &[MirFuncHeader], insts: &[MirInst]) -> CacheKey {
    let mut h1 = 0x8422_2325_cbf2_9ce4u64;
    let mut h2 = 0xd6e8_feb8_6659_fd93u64;
    h1 = fnv_update(h1, &(abi as u32).to_le_bytes());
    h1 = fnv_update(h1, &(funcs.len() as u64).to_le_bytes());
    h2 = splitmix64(h2 ^ (abi as u64) ^ ((funcs.len() as u64) << 8));
    let raw_funcs = unsafe {
        core::slice::from_raw_parts(
            funcs.as_ptr() as *const u8,
            funcs.len() * core::mem::size_of::<MirFuncHeader>(),
        )
    };
    let raw_insts = unsafe {
        core::slice::from_raw_parts(
            insts.as_ptr() as *const u8,
            insts.len() * core::mem::size_of::<MirInst>(),
        )
    };
    h1 = fnv_update(h1, raw_funcs);
    h1 = fnv_update(h1, raw_insts);
    for f in funcs {
        h2 = splitmix64(h2 ^ (f.inst_offset as u64) ^ ((f.inst_count as u64) << 32));
        h2 = splitmix64(h2 ^ (f.param_count as u64) ^ ((f.reg_count as u64) << 16) ^ ((f.flags as u64) << 32));
    }
    for inst in insts {
        h2 = splitmix64(h2 ^ (inst.op as u64) ^ ((inst.dst as u64) << 16) ^ ((inst.lhs as u64) << 32) ^ ((inst.rhs as u64) << 48));
        h2 = splitmix64(h2 ^ (inst.imm as u64));
    }
    CacheKey(h1, h2)
}

#[inline]
fn module_has_calls(module: &MirModule) -> bool {
    module.insts.iter().any(|i| i.op == MirOp::Call as u16)
}

/// Compute adaptive RAM cache limit: `min(10% of avail_ram, 2 GiB)`, or `0` if `< 1 GiB` free.
pub fn resolve_cache_budget_bytes(ram: HostRamInfo, env_override_mb: Option<&str>) -> usize {
    if let Some(raw) = env_override_mb {
        let trimmed = raw.trim();
        if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("auto") {
            if let Ok(mb) = trimmed.parse::<u64>() {
                return mb.saturating_mul(ONE_MIB).min(usize::MAX as u64) as usize;
            }
        }
    }
    if ram.avail_bytes < ONE_GIB {
        return 0;
    }
    ram.avail_bytes
        .saturating_mul(10)
        .checked_div(100)
        .unwrap_or(0)
        .min(MAX_AUTO_CACHE_BYTES)
        .min(usize::MAX as u64) as usize
}

pub fn resolve_cpu_threshold_funcs(backend: Option<ActiveGpuBackend>, env_override: Option<&str>) -> usize {
    if let Some(raw) = env_override {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            if let Ok(n) = trimmed.parse::<usize>() {
                return n;
            }
        }
    }
    match backend {
        Some(ActiveGpuBackend::Cuda) => 8,
        Some(ActiveGpuBackend::Hip) => 16,
        None => usize::MAX,
    }
}

#[derive(Clone)]
struct CachedFunc {
    meta: CodegenFuncMeta, // normalized with code_offset = 0
    code: Vec<u8>,
    last_used: u64,
}

#[derive(Clone)]
struct CachedModule {
    metas: Vec<CodegenFuncMeta>,
    code: Vec<u8>,
    last_used: u64,
}

/// Adaptive LRU cache holding compiled x86-64 machine code indexed by MIR hash + ABI.
pub struct RamCodegenCache {
    funcs: HashMap<CacheKey, CachedFunc>,
    modules: HashMap<CacheKey, CachedModule>,
    used_bytes: usize,
    max_bytes: usize,
    seq: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    inserts_since_pressure: u64,
}

impl RamCodegenCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            funcs: HashMap::new(),
            modules: HashMap::new(),
            used_bytes: 0,
            max_bytes,
            seq: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            inserts_since_pressure: 0,
        }
    }

    #[inline]
    fn next_seq(&mut self) -> u64 {
        self.seq = self.seq.wrapping_add(1);
        self.seq
    }

    pub fn entry_count(&self) -> usize {
        self.funcs.len() + self.modules.len()
    }

    fn evict_one_lru(&mut self) -> bool {
        let oldest_fn = self
            .funcs
            .iter()
            .min_by_key(|(_, v)| v.last_used)
            .map(|(&k, v)| (k, v.last_used));
        let oldest_mod = self
            .modules
            .iter()
            .min_by_key(|(_, v)| v.last_used)
            .map(|(&k, v)| (k, v.last_used));

        match (oldest_fn, oldest_mod) {
            (Some((fk, fs)), Some((mk, ms))) => {
                if fs <= ms {
                    if let Some(v) = self.funcs.remove(&fk) {
                        self.used_bytes = self.used_bytes.saturating_sub(v.code.len() + 64);
                        self.evictions += 1;
                        return true;
                    }
                } else if let Some(v) = self.modules.remove(&mk) {
                    let b = v.code.len() + v.metas.len() * 16 + 64;
                    self.used_bytes = self.used_bytes.saturating_sub(b);
                    self.evictions += 1;
                    return true;
                }
                false
            }
            (Some((fk, _)), None) => {
                if let Some(v) = self.funcs.remove(&fk) {
                    self.used_bytes = self.used_bytes.saturating_sub(v.code.len() + 64);
                    self.evictions += 1;
                    true
                } else {
                    false
                }
            }
            (None, Some((mk, _))) => {
                if let Some(v) = self.modules.remove(&mk) {
                    let b = v.code.len() + v.metas.len() * 16 + 64;
                    self.used_bytes = self.used_bytes.saturating_sub(b);
                    self.evictions += 1;
                    true
                } else {
                    false
                }
            }
            (None, None) => false,
        }
    }

    fn ensure_capacity(&mut self, incoming_bytes: usize) {
        if self.max_bytes == 0 || incoming_bytes > self.max_bytes {
            return;
        }
        while self.used_bytes.saturating_add(incoming_bytes) > self.max_bytes {
            if !self.evict_one_lru() {
                break;
            }
        }
    }

    fn maybe_trim_for_pressure(&mut self) {
        self.inserts_since_pressure += 1;
        if self.inserts_since_pressure < 64 {
            return;
        }
        self.inserts_since_pressure = 0;
        let ram = query_host_ram();
        if ram.total_bytes > 0 && ram.avail_bytes < (ram.total_bytes * 15) / 100 {
            let target = self.used_bytes / 2;
            while self.used_bytes > target {
                if !self.evict_one_lru() {
                    break;
                }
            }
        }
    }

    pub fn get_func(&mut self, key: CacheKey) -> Option<(CodegenFuncMeta, Vec<u8>)> {
        if self.max_bytes == 0 {
            return None;
        }
        let seq = self.next_seq();
        if let Some(entry) = self.funcs.get_mut(&key) {
            entry.last_used = seq;
            self.hits += 1;
            return Some((entry.meta, entry.code.clone()));
        }
        self.misses += 1;
        None
    }

    pub fn insert_func(&mut self, key: CacheKey, mut meta: CodegenFuncMeta, code: Vec<u8>) {
        if self.max_bytes == 0 {
            return;
        }
        let entry_bytes = code.len() + 64;
        if entry_bytes > self.max_bytes {
            return;
        }
        self.ensure_capacity(entry_bytes);
        if let Some(old) = self.funcs.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(old.code.len() + 64);
        }
        meta.code_offset = 0;
        let seq = self.next_seq();
        self.used_bytes = self.used_bytes.saturating_add(entry_bytes);
        self.funcs.insert(
            key,
            CachedFunc {
                meta,
                code,
                last_used: seq,
            },
        );
        self.maybe_trim_for_pressure();
    }

    pub fn get_module(&mut self, key: CacheKey) -> Option<(Vec<CodegenFuncMeta>, Vec<u8>)> {
        if self.max_bytes == 0 {
            return None;
        }
        let seq = self.next_seq();
        if let Some(entry) = self.modules.get_mut(&key) {
            entry.last_used = seq;
            self.hits += 1;
            return Some((entry.metas.clone(), entry.code.clone()));
        }
        self.misses += 1;
        None
    }

    pub fn insert_module(&mut self, key: CacheKey, metas: Vec<CodegenFuncMeta>, code: Vec<u8>) {
        if self.max_bytes == 0 {
            return;
        }
        let entry_bytes = code.len() + metas.len() * 16 + 64;
        if entry_bytes > self.max_bytes {
            return;
        }
        self.ensure_capacity(entry_bytes);
        if let Some(old) = self.modules.remove(&key) {
            let old_b = old.code.len() + old.metas.len() * 16 + 64;
            self.used_bytes = self.used_bytes.saturating_sub(old_b);
        }
        let seq = self.next_seq();
        self.used_bytes = self.used_bytes.saturating_add(entry_bytes);
        self.modules.insert(
            key,
            CachedModule {
                metas,
                code,
                last_used: seq,
            },
        );
        self.maybe_trim_for_pressure();
    }
}

fn align_code_buf(code: &mut Vec<u8>, abi: TargetAbi) {
    let align = abi.code_alignment();
    if align == 16 {
        let pad = (16 - (code.len() & 15)) & 15;
        code.resize(code.len() + pad, 0xCC);
    } else if abi.is_riscv32() {
        while (code.len() & 3) != 0 {
            code.extend_from_slice(&0x0001u16.to_le_bytes()); // c.nop
        }
    } else {
        while (code.len() & 3) != 0 {
            code.extend_from_slice(&0xBF00u16.to_le_bytes()); // thumb nop
        }
    }
}

/// Core reusable codegen + adaptive LRU cache execution (used by daemon & unit tests).
#[cfg(test)]
pub fn compile_module_with_cache<F>(
    cache: &Mutex<RamCodegenCache>,
    module: &MirModule,
    abi: TargetAbi,
    mut compile_fn: F,
) -> Result<(CodegenResult, String, f64, u8), String>
where
    F: FnMut(&MirModule) -> Result<(CodegenResult, String, f64), String>,
{
    compile_module_with_cache_opt(cache, module, abi, OptLevel::O2, &mut compile_fn)
}

pub fn compile_module_with_cache_opt<F>(
    cache: &Mutex<RamCodegenCache>,
    module: &MirModule,
    abi: TargetAbi,
    opt_level: OptLevel,
    mut compile_fn: F,
) -> Result<(CodegenResult, String, f64, u8), String>
where
    F: FnMut(&MirModule) -> Result<(CodegenResult, String, f64), String>,
{
    let nf = module.funcs.len();
    if nf == 0 {
        return Ok((
            CodegenResult {
                abi,
                func_names: Vec::new(),
                metas: Vec::new(),
                code: Vec::new(),
            },
            "CACHE-EMPTY".to_string(),
            0.0,
            CACHE_MODE_FULL_HIT,
        ));
    }

    let opt_salt = (opt_level as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    if module_has_calls(module) {
        let mut key = hash_module_key(abi, &module.funcs, &module.insts);
        key.0 ^= opt_salt;
        key.1 = splitmix64(key.1 ^ opt_salt);
        let t0 = Instant::now();
        if let Some((metas, code)) = cache.lock().unwrap_or_else(|e| e.into_inner()).get_module(key)
        {
            return Ok((
                CodegenResult {
                    abi,
                    func_names: module.func_names.clone(),
                    metas,
                    code,
                },
                "RAM-CACHE".to_string(),
                t0.elapsed().as_secs_f64() * 1000.0,
                CACHE_MODE_FULL_HIT,
            ));
        }
        let (res, label, cg_ms) = compile_fn(module)?;
        if res.metas.iter().all(|m| m.status == 0) {
            cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert_module(key, res.metas.clone(), res.code.clone());
        }
        return Ok((res, label, cg_ms, CACHE_MODE_MISS));
    }

    // Per-function caching for call-free modules (exact byte-for-byte reassembly).
    let t0 = Instant::now();
    let mut keys = Vec::with_capacity(nf);
    let mut cached_slots: Vec<Option<(CodegenFuncMeta, Vec<u8>)>> = Vec::with_capacity(nf);
    let mut miss_indices = Vec::new();
    {
        let mut c = cache.lock().unwrap_or_else(|e| e.into_inner());
        for (i, hdr) in module.funcs.iter().enumerate() {
            let s = hdr.inst_offset as usize;
            let e = s.saturating_add(hdr.inst_count as usize).min(module.insts.len());
            let mut key = hash_func_key(abi, hdr, &module.insts[s..e]);
            key.0 ^= opt_salt;
            key.1 = splitmix64(key.1 ^ opt_salt);
            keys.push(key);
            if let Some(hit) = c.get_func(key) {
                cached_slots.push(Some(hit));
            } else {
                cached_slots.push(None);
                miss_indices.push(i);
            }
        }
    }

    if miss_indices.is_empty() {
        let mut metas = Vec::with_capacity(nf);
        let mut code = Vec::new();
        for (idx, slot) in cached_slots.into_iter().flatten().enumerate() {
            if idx > 0 {
                align_code_buf(&mut code, abi);
            }
            let mut m = slot.0;
            m.code_offset = code.len() as u32;
            code.extend_from_slice(&slot.1);
            metas.push(m);
        }
        return Ok((
            CodegenResult {
                abi,
                func_names: module.func_names.clone(),
                metas,
                code,
            },
            "RAM-CACHE".to_string(),
            t0.elapsed().as_secs_f64() * 1000.0,
            CACHE_MODE_FULL_HIT,
        ));
    }

    let cache_mode = if miss_indices.len() == nf {
        CACHE_MODE_MISS
    } else {
        CACHE_MODE_PARTIAL_HIT
    };

    // Build compact sub-module with only cache-miss functions.
    let mut sub = MirModule::default();
    sub.func_names.reserve(miss_indices.len());
    sub.funcs.reserve(miss_indices.len());
    for &idx in &miss_indices {
        let mut hdr = module.funcs[idx];
        let s = hdr.inst_offset as usize;
        let e = s.saturating_add(hdr.inst_count as usize).min(module.insts.len());
        hdr.inst_offset = sub.insts.len() as u32;
        sub.insts.extend_from_slice(&module.insts[s..e]);
        sub.funcs.push(hdr);
        sub.func_names.push(
            module
                .func_names
                .get(idx)
                .cloned()
                .unwrap_or_else(|| format!("fn_{idx}")),
        );
    }

    let (sub_res, label, cg_ms) = compile_fn(&sub)?;
    {
        let mut c = cache.lock().unwrap_or_else(|e| e.into_inner());
        for (pos, &orig_idx) in miss_indices.iter().enumerate() {
            let meta = sub_res.metas[pos];
            let s = meta.code_offset as usize;
            let e = s.saturating_add(meta.code_len as usize).min(sub_res.code.len());
            let bytes = sub_res.code[s..e].to_vec();
            if meta.status == 0 {
                c.insert_func(keys[orig_idx], meta, bytes.clone());
            }
            cached_slots[orig_idx] = Some((meta, bytes));
        }
    }

    let mut metas = Vec::with_capacity(nf);
    let mut code = Vec::new();
    for (idx, slot) in cached_slots.into_iter().flatten().enumerate() {
        if idx > 0 {
            align_code_buf(&mut code, abi);
        }
        let mut m = slot.0;
        m.code_offset = code.len() as u32;
        code.extend_from_slice(&slot.1);
        metas.push(m);
    }
    Ok((
        CodegenResult {
            abi,
            func_names: module.func_names.clone(),
            metas,
            code,
        },
        label,
        cg_ms,
        cache_mode,
    ))
}

// --- Binary Wire Helpers ---

fn write_u8(out: &mut Vec<u8>, v: u8) {
    out.push(v);
}

fn write_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_f64(out: &mut Vec<u8>, v: f64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    write_u32(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

fn write_pod_slice<T: Copy>(out: &mut Vec<u8>, slice: &[T]) {
    write_u32(out, slice.len() as u32);
    if !slice.is_empty() {
        let raw = unsafe {
            core::slice::from_raw_parts(
                slice.as_ptr() as *const u8,
                slice.len() * core::mem::size_of::<T>(),
            )
        };
        out.extend_from_slice(raw);
    }
}

struct WireReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "wire overflow".to_string())?;
        if end > self.bytes.len() {
            return Err("truncated wire payload".into());
        }
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f64(&mut self) -> Result<f64, String> {
        let b = self.take(8)?;
        Ok(f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    fn read_str(&mut self) -> Result<String, String> {
        let len = self.read_u32()? as usize;
        let b = self.take(len)?;
        String::from_utf8(b.to_vec()).map_err(|_| "invalid UTF-8 in wire string".into())
    }

    fn read_pod_vec<T: Copy>(&mut self) -> Result<Vec<T>, String> {
        let count = self.read_u32()? as usize;
        let byte_len = count
            .checked_mul(core::mem::size_of::<T>())
            .ok_or_else(|| "wire pod count overflow".to_string())?;
        let raw = self.take(byte_len)?;
        let mut out = Vec::with_capacity(count);
        if count > 0 {
            unsafe {
                core::ptr::copy_nonoverlapping(raw.as_ptr(), out.as_mut_ptr() as *mut u8, byte_len);
                out.set_len(count);
            }
        }
        Ok(out)
    }
}

fn encode_codegen_req(
    crate_name: &str,
    module: &MirModule,
    abi: TargetAbi,
    flags: u8,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(
        64 + crate_name.len()
            + module.funcs.len() * 16
            + module.insts.len() * 16
            + module.func_names.len() * 16,
    );
    write_u8(&mut out, abi as u8);
    write_u8(&mut out, flags);
    write_str(&mut out, crate_name);
    write_pod_slice(&mut out, &module.funcs);
    write_pod_slice(&mut out, &module.insts);
    write_u32(&mut out, module.func_names.len() as u32);
    for name in &module.func_names {
        write_str(&mut out, name);
    }
    out
}

fn decode_codegen_req(payload: &[u8]) -> Result<(String, MirModule, TargetAbi, u8), String> {
    let mut r = WireReader::new(payload);
    let abi_byte = r.read_u8()?;
    let abi = TargetAbi::from_u32(abi_byte as u32)
        .ok_or_else(|| format!("invalid TargetAbi byte {abi_byte}"))?;
    let flags = r.read_u8()?;
    let crate_name = r.read_str()?;
    let funcs: Vec<MirFuncHeader> = r.read_pod_vec()?;
    let insts: Vec<MirInst> = r.read_pod_vec()?;
    let name_count = r.read_u32()? as usize;
    let mut func_names = Vec::with_capacity(name_count);
    for _ in 0..name_count {
        func_names.push(r.read_str()?);
    }
    Ok((
        crate_name,
        MirModule {
            func_names,
            funcs,
            insts,
        },
        abi,
        flags,
    ))
}

fn encode_codegen_resp_ok(
    res: &CodegenResult,
    cache_mode: u8,
    cg_ms: f64,
    backend_label: &str,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(64 + backend_label.len() + res.metas.len() * 16 + res.code.len());
    write_u8(&mut out, 0); // status = OK
    write_u8(&mut out, cache_mode);
    write_f64(&mut out, cg_ms);
    write_str(&mut out, backend_label);
    write_pod_slice(&mut out, &res.metas);
    write_u32(&mut out, res.code.len() as u32);
    out.extend_from_slice(&res.code);
    out
}

fn encode_codegen_resp_err(msg: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + msg.len());
    write_u8(&mut out, 1); // status = ERR
    write_str(&mut out, msg);
    out
}

fn decode_codegen_resp(
    payload: &[u8],
    abi: TargetAbi,
    func_names: &[String],
) -> Result<(CodegenResult, String, f64, u8), String> {
    let mut r = WireReader::new(payload);
    let status = r.read_u8()?;
    if status != 0 {
        let msg = r.read_str().unwrap_or_else(|_| "unknown daemon error".into());
        return Err(msg);
    }
    let cache_mode = r.read_u8()?;
    let cg_ms = r.read_f64()?;
    let backend_label = r.read_str()?;
    let metas: Vec<CodegenFuncMeta> = r.read_pod_vec()?;
    let code_len = r.read_u32()? as usize;
    let code = r.take(code_len)?.to_vec();
    Ok((
        CodegenResult {
            abi,
            func_names: func_names.to_vec(),
            metas,
            code,
        },
        backend_label,
        cg_ms,
        cache_mode,
    ))
}

fn send_frame(stream: &mut TcpStream, token: u64, op: u8, payload: &[u8]) -> Result<(), String> {
    let mut hdr = [0u8; 18];
    hdr[0..4].copy_from_slice(WIRE_MAGIC);
    hdr[4] = WIRE_VERSION;
    hdr[5..13].copy_from_slice(&token.to_le_bytes());
    hdr[13] = op;
    hdr[14..18].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    stream
        .write_all(&hdr)
        .map_err(|e| format!("wire write header: {e}"))?;
    if !payload.is_empty() {
        stream
            .write_all(payload)
            .map_err(|e| format!("wire write payload: {e}"))?;
    }
    stream.flush().map_err(|e| format!("wire flush: {e}"))
}

fn recv_frame(stream: &mut TcpStream) -> Result<(u64, u8, Vec<u8>), String> {
    let mut hdr = [0u8; 18];
    stream
        .read_exact(&mut hdr)
        .map_err(|e| format!("wire read header: {e}"))?;
    if &hdr[0..4] != WIRE_MAGIC || hdr[4] != WIRE_VERSION {
        return Err("invalid wire magic/version".into());
    }
    let token = u64::from_le_bytes(hdr[5..13].try_into().unwrap());
    let op = hdr[13];
    let len = u32::from_le_bytes(hdr[14..18].try_into().unwrap()) as usize;
    if len > MAX_PAYLOAD_BYTES {
        return Err(format!("wire payload too large: {len} B"));
    }
    let mut payload = vec![0u8; len];
    if len > 0 {
        stream
            .read_exact(&mut payload)
            .map_err(|e| format!("wire read payload: {e}"))?;
    }
    Ok((token, op, payload))
}

struct DaemonState {
    token: u64,
    gpus: Vec<Mutex<GpuCompilerContext>>,
    backend_label: String,
    cache: Mutex<RamCodegenCache>,
    started_at: Instant,
    gpu_jobs: AtomicU64,
    cpu_jobs: AtomicU64,
    total_funcs: AtomicU64,
    shutdown: AtomicBool,
    last_activity_ms: AtomicU64,
    cpu_threshold_funcs: usize,
}

impl DaemonState {
    fn touch(&self) {
        let elapsed = self.started_at.elapsed().as_millis() as u64;
        self.last_activity_ms.store(elapsed, Ordering::Relaxed);
    }

    fn status_json(&self) -> String {
        let c = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let uptime_s = self.started_at.elapsed().as_secs_f64();
        format!(
            "{{\"pid\":{},\"backend\":\"{}\",\"gpus\":{},\"uptime_s\":{:.2},\"cache_entries\":{},\"cache_bytes\":{},\"cache_budget_bytes\":{},\"cache_hits\":{},\"cache_misses\":{},\"cache_evictions\":{},\"gpu_jobs\":{},\"cpu_jobs\":{},\"total_funcs\":{},\"cpu_threshold_funcs\":{}}}",
            std::process::id(),
            wrapper::json_escape(&self.backend_label),
            self.gpus.len(),
            uptime_s,
            c.entry_count(),
            c.used_bytes,
            c.max_bytes,
            c.hits,
            c.misses,
            c.evictions,
            self.gpu_jobs.load(Ordering::Relaxed),
            self.cpu_jobs.load(Ordering::Relaxed),
            self.total_funcs.load(Ordering::Relaxed),
            self.cpu_threshold_funcs,
        )
    }

    fn handle_codegen(&self, payload: &[u8]) -> Vec<u8> {
        let (crate_name, module, abi, flags) = match decode_codegen_req(payload) {
            Ok(v) => v,
            Err(e) => return encode_codegen_resp_err(&e),
        };
        let verify = (flags & FLAG_VERIFY) != 0;
        let force_gpu = (flags & FLAG_FORCE_GPU) != 0;
        let force_cpu = (flags & FLAG_FORCE_CPU) != 0;
        let opt_level = OptLevel::from_u8((flags & FLAG_OPT_LEVEL_MASK) >> FLAG_OPT_LEVEL_SHIFT);
        self.total_funcs
            .fetch_add(module.funcs.len() as u64, Ordering::Relaxed);

        let res = compile_module_with_cache_opt(&self.cache, &module, abi, opt_level, |sub| {
            let use_cpu = force_cpu
                || self.gpus.is_empty()
                || (!force_gpu && !verify && sub.funcs.len() < self.cpu_threshold_funcs);
            let t0 = Instant::now();
            if use_cpu {
                if force_gpu && self.gpus.is_empty() {
                    return Err("GPU requested on CPU-only daemon".into());
                }
                let out = codegen_module_cpu(sub, abi)?;
                self.cpu_jobs.fetch_add(1, Ordering::Relaxed);
                return Ok((out, "CPU (daemon)".to_string(), t0.elapsed().as_secs_f64() * 1000.0));
            }
            let idx = wrapper::select_gpu_for_crate(&crate_name, self.gpus.len() as i32) as usize;
            let gpu_guard = self.gpus[idx].lock().unwrap_or_else(|e| e.into_inner());
            let gres = gpu_guard.codegen_module_gpu(sub, abi)?;
            if verify {
                verify_gpu_vs_cpu_codegen(sub, &gres, abi)?;
            }
            let cg_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let label = match gpu_guard.backend {
                ActiveGpuBackend::Cuda => format!(
                    "GPU ({} [GPU {}, daemon])",
                    gpu_guard.device_name, gpu_guard.device_index
                ),
                ActiveGpuBackend::Hip => format!(
                    "GPU [AMD HIP] ({} [GPU {}, daemon])",
                    gpu_guard.device_name, gpu_guard.device_index
                ),
            };
            self.gpu_jobs.fetch_add(1, Ordering::Relaxed);
            Ok((gres, label, cg_ms))
        });

        match res {
            Ok((cr, label, cg_ms, cache_mode)) => {
                encode_codegen_resp_ok(&cr, cache_mode, cg_ms, &label)
            }
            Err(e) => encode_codegen_resp_err(&e),
        }
    }
}

fn handle_client(mut stream: TcpStream, state: Arc<DaemonState>) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));
    let (token, op, payload) = match recv_frame(&mut stream) {
        Ok(v) => v,
        Err(_) => return,
    };
    if token != state.token {
        let _ = send_frame(&mut stream, state.token, op, &encode_codegen_resp_err("unauthorized"));
        return;
    }
    state.touch();
    match op {
        OP_PING => {
            let body = state.status_json();
            let _ = send_frame(&mut stream, state.token, OP_PING, body.as_bytes());
        }
        OP_SHUTDOWN => {
            let _ = send_frame(&mut stream, state.token, OP_SHUTDOWN, b"OK");
            state.shutdown.store(true, Ordering::SeqCst);
        }
        OP_CODEGEN_MIR => {
            let resp = state.handle_codegen(&payload);
            let _ = send_frame(&mut stream, state.token, OP_CODEGEN_MIR, &resp);
        }
        _ => {
            let _ = send_frame(
                &mut stream,
                state.token,
                op,
                &encode_codegen_resp_err("unknown daemon op"),
            );
        }
    }
}

pub struct DaemonConfig {
    pub gpu_spec: String,
    pub gpu_backend: String,
    pub cache_mb_override: Option<String>,
    pub idle_secs: u64,
    pub cpu_only: bool,
    pub addr_file: PathBuf,
}

fn init_daemon_gpus(cfg: &DaemonConfig) -> (Vec<Mutex<GpuCompilerContext>>, Option<ActiveGpuBackend>, String) {
    if cfg.cpu_only {
        return (Vec::new(), None, "CPU-only".to_string());
    }
    let backend_pref = GpuBackend::parse(&cfg.gpu_backend).unwrap_or(GpuBackend::Auto);
    let cuda_k = find_cuda_kernel_binary();
    let hip_k = find_hip_kernel_binary();
    match GpuCompilerPool::try_new_auto(
        cuda_k.as_deref(),
        hip_k.as_deref(),
        &cfg.gpu_spec,
        backend_pref,
    ) {
        Ok(pool) => {
            let kind = pool.backend();
            let label = pool.label();
            let wrapped = pool
                .into_contexts()
                .into_iter()
                .map(Mutex::new)
                .collect::<Vec<_>>();
            (wrapped, Some(kind), label)
        }
        Err(e) => {
            eprintln!("[gpurustc-daemon] GPU init unavailable ({e}); running CPU-only fallback");
            (Vec::new(), None, "CPU-fallback".to_string())
        }
    }
}

pub fn run_daemon_server(cfg: DaemonConfig) -> Result<(), String> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| format!("failed to bind daemon loopback port: {e}"))?;
    let local_addr = listener
        .local_addr()
        .map_err(|e| format!("failed to query daemon addr: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("failed to set daemon nonblocking: {e}"))?;

    let (gpus, backend_kind, backend_label) = init_daemon_gpus(&cfg);
    let ram = query_host_ram();
    let cache_budget = resolve_cache_budget_bytes(ram, cfg.cache_mb_override.as_deref());
    let thr_env = std::env::var("GPURUSTC_CPU_THRESHOLD_FUNCS").ok();
    let cpu_threshold_funcs = resolve_cpu_threshold_funcs(backend_kind, thr_env.as_deref());
    let token = generate_auth_token();

    let ep = EndpointInfo {
        addr: local_addr.to_string(),
        pid: std::process::id(),
        token,
    };
    write_endpoint(&cfg.addr_file, &ep)?;

    let state = Arc::new(DaemonState {
        token,
        gpus,
        backend_label: backend_label.clone(),
        cache: Mutex::new(RamCodegenCache::new(cache_budget)),
        started_at: Instant::now(),
        gpu_jobs: AtomicU64::new(0),
        cpu_jobs: AtomicU64::new(0),
        total_funcs: AtomicU64::new(0),
        shutdown: AtomicBool::new(false),
        last_activity_ms: AtomicU64::new(0),
        cpu_threshold_funcs,
    });

    eprintln!(
        "[gpurustc-daemon] listening on {} (pid={}, backend={}, gpus={}, cache_budget={} MiB, cpu_thr={}, idle={}s)",
        ep.addr,
        ep.pid,
        backend_label,
        state.gpus.len(),
        cache_budget / (ONE_MIB as usize),
        cpu_threshold_funcs,
        cfg.idle_secs
    );

    let idle_limit_ms = cfg.idle_secs.saturating_mul(1000);
    while !state.shutdown.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((stream, _)) => {
                let st = Arc::clone(&state);
                std::thread::spawn(move || handle_client(stream, st));
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                if idle_limit_ms > 0 {
                    let now_ms = state.started_at.elapsed().as_millis() as u64;
                    let last = state.last_activity_ms.load(Ordering::Relaxed);
                    if now_ms.saturating_sub(last) >= idle_limit_ms {
                        break;
                    }
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(_) => {
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    }

    let _ = std::fs::remove_file(&cfg.addr_file);
    Ok(())
}

fn connect_endpoint(addr_file: &Path, timeout_ms: u64) -> Result<(TcpStream, EndpointInfo), String> {
    let ep = read_endpoint(addr_file)
        .ok_or_else(|| format!("daemon addr file not found: {}", addr_file.display()))?;
    let addr = ep
        .addr
        .parse()
        .map_err(|e| format!("invalid daemon addr {}: {e}", ep.addr))?;
    let stream = TcpStream::connect_timeout(&addr, Duration::from_millis(timeout_ms))
        .map_err(|e| format!("daemon connect failed ({}): {e}", ep.addr))?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));
    Ok((stream, ep))
}

pub fn ping_daemon(addr_file: &Path) -> Result<String, String> {
    let (mut stream, ep) = connect_endpoint(addr_file, 400)?;
    send_frame(&mut stream, ep.token, OP_PING, &[])?;
    let (_, _, payload) = recv_frame(&mut stream)?;
    String::from_utf8(payload).map_err(|_| "invalid UTF-8 ping response".into())
}

pub fn stop_daemon(addr_file: &Path) -> Result<bool, String> {
    let Ok((mut stream, ep)) = connect_endpoint(addr_file, 400) else {
        let _ = std::fs::remove_file(addr_file);
        return Ok(false);
    };
    send_frame(&mut stream, ep.token, OP_SHUTDOWN, &[])?;
    let _ = recv_frame(&mut stream);
    for _ in 0..40 {
        if !addr_file.exists() {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let _ = std::fs::remove_file(addr_file);
    Ok(true)
}

pub fn spawn_daemon_background(
    gpu_spec: &str,
    gpu_backend: &str,
    cache_mb: Option<&str>,
    idle_secs: u64,
    cpu_only: bool,
    addr_file: &Path,
) -> Result<String, String> {
    if let Ok(status) = ping_daemon(addr_file) {
        return Ok(status);
    }
    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let mut child_args = vec![
        "daemon".to_string(),
        "run".to_string(),
        "--gpus".to_string(),
        gpu_spec.to_string(),
        "--gpu-backend".to_string(),
        gpu_backend.to_string(),
        "--idle-secs".to_string(),
        idle_secs.to_string(),
        "--addr-file".to_string(),
        addr_file.to_string_lossy().into_owned(),
    ];
    if let Some(mb) = cache_mb {
        child_args.push("--cache-mb".to_string());
        child_args.push(mb.to_string());
    }
    if cpu_only {
        child_args.push("--cpu-only".to_string());
    }

    #[cfg(windows)]
    {
        spawn_detached_no_inherit_win(&exe, &child_args)?;
    }

    #[cfg(not(windows))]
    {
        Command::new(&exe)
            .args(&child_args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("failed to spawn background daemon: {e}"))?;
    }

    for _ in 0..100 {
        if let Ok(status) = ping_daemon(addr_file) {
            return Ok(status);
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    Err("timed out waiting for background gpurustc daemon startup".into())
}

#[cfg(windows)]
fn quote_win_arg(arg: &str) -> String {
    if !arg.is_empty() && !arg.contains([' ', '\t', '"']) {
        return arg.to_string();
    }
    let mut out = String::from("\"");
    let mut bs = 0usize;
    for ch in arg.chars() {
        if ch == '\\' {
            bs += 1;
        } else if ch == '"' {
            for _ in 0..(bs * 2 + 1) {
                out.push('\\');
            }
            out.push('"');
            bs = 0;
        } else {
            for _ in 0..bs {
                out.push('\\');
            }
            bs = 0;
            out.push(ch);
        }
    }
    for _ in 0..(bs * 2) {
        out.push('\\');
    }
    out.push('"');
    out
}

#[cfg(windows)]
fn spawn_detached_no_inherit_win(exe: &Path, args: &[String]) -> Result<(), String> {
    use core::ffi::c_void;
    use core::mem::{size_of, zeroed};

    #[repr(C)]
    struct StartupInfoW {
        cb: u32,
        lp_reserved: *mut u16,
        lp_desktop: *mut u16,
        lp_title: *mut u16,
        dw_x: u32,
        dw_y: u32,
        dw_x_size: u32,
        dw_y_size: u32,
        dw_x_count_chars: u32,
        dw_y_count_chars: u32,
        dw_fill_attribute: u32,
        dw_flags: u32,
        w_show_window: u16,
        cb_reserved2: u16,
        lp_reserved2: *mut u8,
        h_std_input: *mut c_void,
        h_std_output: *mut c_void,
        h_std_error: *mut c_void,
    }

    #[repr(C)]
    struct ProcessInformation {
        h_process: *mut c_void,
        h_thread: *mut c_void,
        dw_process_id: u32,
        dw_thread_id: u32,
    }

    unsafe extern "system" {
        fn CreateProcessW(
            lp_application_name: *const u16,
            lp_command_line: *mut u16,
            lp_process_attributes: *mut c_void,
            lp_thread_attributes: *mut c_void,
            b_inherit_handles: i32,
            dw_creation_flags: u32,
            lp_environment: *mut c_void,
            lp_current_directory: *const u16,
            lp_startup_info: *const StartupInfoW,
            lp_process_information: *mut ProcessInformation,
        ) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
        fn GetLastError() -> u32;
    }

    const DETACHED_PROCESS: u32 = 0x0000_0008;
    const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;

    let mut cmd_line = quote_win_arg(&exe.to_string_lossy());
    for a in args {
        cmd_line.push(' ');
        cmd_line.push_str(&quote_win_arg(a));
    }
    let mut app_w: Vec<u16> = exe.to_string_lossy().encode_utf16().chain(Some(0)).collect();
    let mut cmd_w: Vec<u16> = cmd_line.encode_utf16().chain(Some(0)).collect();
    let mut si: StartupInfoW = unsafe { zeroed() };
    si.cb = size_of::<StartupInfoW>() as u32;
    let mut pi: ProcessInformation = unsafe { zeroed() };

    let ok = unsafe {
        CreateProcessW(
            app_w.as_mut_ptr(),
            cmd_w.as_mut_ptr(),
            core::ptr::null_mut(),
            core::ptr::null_mut(),
            0, // bInheritHandles = FALSE (never inherit caller stdout/stderr pipes!)
            DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW,
            core::ptr::null_mut(),
            core::ptr::null(),
            &si,
            &mut pi,
        )
    };
    if ok == 0 {
        let err = unsafe { GetLastError() };
        return Err(format!("CreateProcessW failed (win32 error={err})"));
    }
    unsafe {
        let _ = CloseHandle(pi.h_thread);
        let _ = CloseHandle(pi.h_process);
    }
    Ok(())
}

/// Send a `MirModule` to the warm daemon if enabled/available.
/// Returns `Some(Ok((res, label, cg_ms, cache_mode)))` on success, or `None` to fall back in-process.
pub fn try_codegen_via_daemon(
    crate_name: &str,
    module: &MirModule,
    abi: TargetAbi,
    verify: bool,
    force_gpu: bool,
    force_cpu: bool,
    opt_level: OptLevel,
) -> Option<(CodegenResult, String, f64, u8)> {
    let mode = daemon_client_mode();
    if mode == DaemonClientMode::Off {
        return None;
    }
    let addr_file = default_addr_file();
    if mode == DaemonClientMode::ForceOn && !addr_file.exists() {
        let gpu_spec = std::env::var("GPURUSTC_GPUS").unwrap_or_else(|_| "auto".into());
        let gpu_backend = std::env::var("GPURUSTC_GPU_BACKEND").unwrap_or_else(|_| "auto".into());
        let cache_mb = std::env::var("GPURUSTC_CACHE_RAM_MB").ok();
        let _ = spawn_daemon_background(
            &gpu_spec,
            &gpu_backend,
            cache_mb.as_deref(),
            600,
            false,
            &addr_file,
        );
    }
    let (mut stream, ep) = connect_endpoint(&addr_file, 250).ok()?;
    let mut flags = 0u8;
    if verify {
        flags |= FLAG_VERIFY;
    }
    if force_gpu {
        flags |= FLAG_FORCE_GPU;
    }
    if force_cpu {
        flags |= FLAG_FORCE_CPU;
    }
    flags |= ((opt_level as u8) << FLAG_OPT_LEVEL_SHIFT) & FLAG_OPT_LEVEL_MASK;
    let req = encode_codegen_req(crate_name, module, abi, flags);
    send_frame(&mut stream, ep.token, OP_CODEGEN_MIR, &req).ok()?;
    let (_, op, resp) = recv_frame(&mut stream).ok()?;
    if op != OP_CODEGEN_MIR {
        return None;
    }
    decode_codegen_resp(&resp, abi, &module.func_names).ok()
}

pub fn run_daemon_cli(args: &[String]) -> i32 {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("status");
    let mut gpu_spec = std::env::var("GPURUSTC_GPUS")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "auto".into());
    let mut gpu_backend = std::env::var("GPURUSTC_GPU_BACKEND")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "auto".into());
    let mut cache_mb = std::env::var("GPURUSTC_CACHE_RAM_MB").ok();
    let mut idle_secs = 600u64;
    let mut background = false;
    let mut cpu_only = false;
    let mut addr_file = default_addr_file();

    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--background" {
            background = true;
            i += 1;
        } else if a == "--cpu-only" {
            cpu_only = true;
            i += 1;
        } else if a == "--gpus" && i + 1 < args.len() {
            gpu_spec = args[i + 1].clone();
            i += 2;
        } else if let Some(v) = a.strip_prefix("--gpus=") {
            gpu_spec = v.to_string();
            i += 1;
        } else if a == "--gpu-backend" && i + 1 < args.len() {
            gpu_backend = args[i + 1].clone();
            i += 2;
        } else if let Some(v) = a.strip_prefix("--gpu-backend=") {
            gpu_backend = v.to_string();
            i += 1;
        } else if a == "--cache-mb" && i + 1 < args.len() {
            cache_mb = Some(args[i + 1].clone());
            i += 2;
        } else if let Some(v) = a.strip_prefix("--cache-mb=") {
            cache_mb = Some(v.to_string());
            i += 1;
        } else if a == "--idle-secs" && i + 1 < args.len() {
            idle_secs = args[i + 1].parse().unwrap_or(600);
            i += 2;
        } else if let Some(v) = a.strip_prefix("--idle-secs=") {
            idle_secs = v.parse().unwrap_or(600);
            i += 1;
        } else if a == "--addr-file" && i + 1 < args.len() {
            addr_file = PathBuf::from(&args[i + 1]);
            i += 2;
        } else if let Some(v) = a.strip_prefix("--addr-file=") {
            addr_file = PathBuf::from(v);
            i += 1;
        } else {
            i += 1;
        }
    }

    match sub {
        "start" => {
            if background {
                match spawn_daemon_background(
                    &gpu_spec,
                    &gpu_backend,
                    cache_mb.as_deref(),
                    idle_secs,
                    cpu_only,
                    &addr_file,
                ) {
                    Ok(status) => {
                        println!("[gpurustc-daemon] READY {status}");
                        0
                    }
                    Err(e) => {
                        eprintln!("ERROR: {e}");
                        1
                    }
                }
            } else {
                let cfg = DaemonConfig {
                    gpu_spec,
                    gpu_backend,
                    cache_mb_override: cache_mb,
                    idle_secs,
                    cpu_only,
                    addr_file,
                };
                match run_daemon_server(cfg) {
                    Ok(()) => 0,
                    Err(e) => {
                        eprintln!("ERROR: {e}");
                        1
                    }
                }
            }
        }
        "run" => {
            let cfg = DaemonConfig {
                gpu_spec,
                gpu_backend,
                cache_mb_override: cache_mb,
                idle_secs,
                cpu_only,
                addr_file,
            };
            match run_daemon_server(cfg) {
                Ok(()) => 0,
                Err(e) => {
                    eprintln!("ERROR: {e}");
                    1
                }
            }
        }
        "status" => match ping_daemon(&addr_file) {
            Ok(status) => {
                println!("[gpurustc-daemon] RUNNING {status}");
                0
            }
            Err(_) => {
                println!("[gpurustc-daemon] STOPPED ({})", addr_file.display());
                0
            }
        },
        "stop" => match stop_daemon(&addr_file) {
            Ok(true) => {
                println!("[gpurustc-daemon] STOPPED");
                0
            }
            Ok(false) => {
                println!("[gpurustc-daemon] NOT RUNNING");
                0
            }
            Err(e) => {
                eprintln!("ERROR: {e}");
                1
            }
        },
        other => {
            eprintln!("ERROR: unknown daemon subcommand '{other}' (expected start|run|status|stop)");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_add_fn_module(consts: &[i64]) -> MirModule {
        let mut m = MirModule::default();
        for (i, &c) in consts.iter().enumerate() {
            let off = m.insts.len() as u32;
            m.insts.push(MirInst::new(MirOp::Param, 0, 0, 0, 0));
            m.insts.push(MirInst::new(MirOp::ConstI64, 1, 0, 0, c));
            m.insts.push(MirInst::new(MirOp::Add, 2, 0, 1, 0));
            m.insts.push(MirInst::new(MirOp::Ret, 0, 2, 0, 0));
            m.funcs.push(MirFuncHeader {
                inst_offset: off,
                inst_count: 4,
                param_count: 1,
                reg_count: 3,
                flags: 0,
            });
            m.func_names.push(format!("add_{i}"));
        }
        m
    }

    #[test]
    fn ram_cache_budget_scales_and_honors_override() {
        let low = resolve_cache_budget_bytes(
            HostRamInfo {
                total_bytes: 2 * ONE_GIB,
                avail_bytes: 512 * ONE_MIB,
            },
            None,
        );
        assert_eq!(low, 0);

        let mid = resolve_cache_budget_bytes(
            HostRamInfo {
                total_bytes: 16 * ONE_GIB,
                avail_bytes: 8 * ONE_GIB,
            },
            None,
        );
        assert_eq!(mid, (8 * ONE_GIB / 10) as usize);

        let big = resolve_cache_budget_bytes(
            HostRamInfo {
                total_bytes: 192 * ONE_GIB,
                avail_bytes: 180 * ONE_GIB,
            },
            None,
        );
        assert_eq!(big, MAX_AUTO_CACHE_BYTES as usize);

        let ov = resolve_cache_budget_bytes(
            HostRamInfo {
                total_bytes: 16 * ONE_GIB,
                avail_bytes: 8 * ONE_GIB,
            },
            Some("64"),
        );
        assert_eq!(ov, (64 * ONE_MIB) as usize);
    }

    #[test]
    fn ram_cache_lru_insert_hit_eviction_and_partial_hit() {
        let abi = TargetAbi::host_default();
        let m1 = make_add_fn_module(&[1, 2, 3]);
        let fresh = codegen_module_cpu(&m1, abi).unwrap();

        let cache = Mutex::new(RamCodegenCache::new(64 * 1024));
        let mut compiles = 0usize;

        let (r1, _, _, mode1) = compile_module_with_cache(&cache, &m1, abi, |sub| {
            compiles += 1;
            Ok((codegen_module_cpu(sub, abi)?, "CPU".into(), 0.1))
        })
        .unwrap();
        assert_eq!(mode1, CACHE_MODE_MISS);
        assert_eq!(compiles, 1);
        assert_eq!(r1.code, fresh.code);
        assert_eq!(r1.metas, fresh.metas);

        // Partial hit: add_0 & add_1 already cached, only const=99 is new.
        let m2 = make_add_fn_module(&[1, 99, 3]);
        let fresh2 = codegen_module_cpu(&m2, abi).unwrap();
        let (r2, _, _, mode2) = compile_module_with_cache(&cache, &m2, abi, |sub| {
            compiles += 1;
            assert_eq!(sub.funcs.len(), 1);
            Ok((codegen_module_cpu(sub, abi)?, "CPU".into(), 0.1))
        })
        .unwrap();
        assert_eq!(mode2, CACHE_MODE_PARTIAL_HIT);
        assert_eq!(compiles, 2);
        assert_eq!(r2.code, fresh2.code);
        assert_eq!(r2.metas, fresh2.metas);

        // Tiny budget forces LRU eviction cleanly.
        let mut small = RamCodegenCache::new(160);
        let k1 = CacheKey(1, 1);
        let k2 = CacheKey(2, 2);
        let k3 = CacheKey(3, 3);
        small.insert_func(k1, CodegenFuncMeta::default(), vec![1u8; 20]); // 84 B
        small.insert_func(k2, CodegenFuncMeta::default(), vec![2u8; 20]); // 168 B > 160 -> evicts k1
        small.insert_func(k3, CodegenFuncMeta::default(), vec![3u8; 20]); // evicts k2
        assert!(small.evictions >= 2);
        assert!(small.used_bytes <= 160);
    }

    #[test]
    fn wire_codec_roundtrip_mir_module_and_codegen_result() {
        let abi = TargetAbi::host_default();
        let m = make_add_fn_module(&[7, 42]);
        let req = encode_codegen_req("demo_crate", &m, abi, FLAG_FORCE_CPU | FLAG_VERIFY);
        let (cn, dec_m, dec_abi, dec_flags) = decode_codegen_req(&req).unwrap();
        assert_eq!(cn, "demo_crate");
        assert_eq!(dec_abi, abi);
        assert_eq!(dec_flags, FLAG_FORCE_CPU | FLAG_VERIFY);
        assert_eq!(dec_m.funcs, m.funcs);
        assert_eq!(dec_m.insts, m.insts);
        assert_eq!(dec_m.func_names, m.func_names);

        let cr = codegen_module_cpu(&m, abi).unwrap();
        let resp = encode_codegen_resp_ok(&cr, CACHE_MODE_FULL_HIT, 1.25, "RAM-CACHE");
        let (dec_cr, label, ms, mode) = decode_codegen_resp(&resp, abi, &m.func_names).unwrap();
        assert_eq!(label, "RAM-CACHE");
        assert_eq!(mode, CACHE_MODE_FULL_HIT);
        assert!((ms - 1.25).abs() < 1e-9);
        assert_eq!(dec_cr.metas, cr.metas);
        assert_eq!(dec_cr.code, cr.code);
    }

    #[test]
    fn daemon_tcp_roundtrip_ping_codegen_cache_hit_and_shutdown() {
        let addr_file = std::env::temp_dir().join(format!(
            "gpurustc_daemon_test_{}.addr",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&addr_file);

        let cfg = DaemonConfig {
            gpu_spec: "auto".into(),
            gpu_backend: "auto".into(),
            cache_mb_override: Some("16".into()),
            idle_secs: 30,
            cpu_only: true,
            addr_file: addr_file.clone(),
        };
        let srv = std::thread::spawn(move || run_daemon_server(cfg));

        let mut ready = false;
        for _ in 0..100 {
            if let Ok(st) = ping_daemon(&addr_file) {
                assert!(st.contains("\"backend\":\"CPU-only\""));
                ready = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(ready, "daemon did not start in time");

        let abi = TargetAbi::host_default();
        let m = make_add_fn_module(&[10, 20, 30]);
        let expected = codegen_module_cpu(&m, abi).unwrap();

        let (mut s1, ep) = connect_endpoint(&addr_file, 500).unwrap();
        let req = encode_codegen_req("tc", &m, abi, FLAG_FORCE_CPU);
        send_frame(&mut s1, ep.token, OP_CODEGEN_MIR, &req).unwrap();
        let (_, _, p1) = recv_frame(&mut s1).unwrap();
        let (r1, _, _, mode1) = decode_codegen_resp(&p1, abi, &m.func_names).unwrap();
        assert_eq!(mode1, CACHE_MODE_MISS);
        assert_eq!(r1.code, expected.code);
        assert_eq!(r1.metas, expected.metas);

        let (mut s2, _) = connect_endpoint(&addr_file, 500).unwrap();
        send_frame(&mut s2, ep.token, OP_CODEGEN_MIR, &req).unwrap();
        let (_, _, p2) = recv_frame(&mut s2).unwrap();
        let (r2, label2, _, mode2) = decode_codegen_resp(&p2, abi, &m.func_names).unwrap();
        assert_eq!(mode2, CACHE_MODE_FULL_HIT);
        assert_eq!(label2, "RAM-CACHE");
        assert_eq!(r2.code, expected.code);

        assert!(stop_daemon(&addr_file).unwrap());
        srv.join().unwrap().unwrap();
        assert!(!addr_file.exists());
    }
}
