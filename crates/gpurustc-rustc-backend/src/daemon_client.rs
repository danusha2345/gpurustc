//! Lightweight zero-dependency TCP IPC client for the warm `gpurustc daemon`
//! (`GRCD` v1 `OP_CODEGEN_MIR` protocol from `gpurustc-cli/src/daemon.rs`).
//!
//! Keeps CUDA/HIP contexts and `.fatbin`/`.hsaco` loaded across separate
//! `rustc +nightly -Z codegen-backend` invocations during `cargo build`.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::time::Duration;

use gpurustc_ir::{
    CodegenFuncMeta, CodegenResult, MirFuncHeader, MirInst, MirModule, OptLevel, TargetAbi,
};

const WIRE_MAGIC: &[u8; 4] = b"GRCD";
const WIRE_VERSION: u8 = 1;
const OP_CODEGEN_MIR: u8 = 3;

const FLAG_VERIFY: u8 = 1 << 0;
const FLAG_FORCE_GPU: u8 = 1 << 1;
const FLAG_FORCE_CPU: u8 = 1 << 2;
const FLAG_OPT_LEVEL_SHIFT: u8 = 3;
const FLAG_OPT_LEVEL_MASK: u8 = 0b11 << FLAG_OPT_LEVEL_SHIFT;

const MAX_PAYLOAD_BYTES: usize = 256 * 1024 * 1024;

struct EndpointInfo {
    addr: String,
    token: u64,
}

fn daemon_disabled() -> bool {
    matches!(
        std::env::var("GPURUSTC_DAEMON")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("0" | "false" | "no" | "off")
    )
}

fn addr_file_path() -> PathBuf {
    if let Ok(raw) = std::env::var("GPURUSTC_DAEMON_ADDR_FILE") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    std::env::temp_dir().join("gpurustc_daemon.addr")
}

fn read_endpoint() -> Option<EndpointInfo> {
    let text = std::fs::read_to_string(addr_file_path()).ok()?;
    let mut addr = None;
    let mut token = None;
    for line in text.lines() {
        let line = line.trim();
        if let Some(v) = line.strip_prefix("addr=") {
            addr = Some(v.to_string());
        } else if let Some(v) = line.strip_prefix("token=") {
            token = u64::from_str_radix(v, 16).ok();
        }
    }
    Some(EndpointInfo {
        addr: addr?,
        token: token?,
    })
}

fn connect_endpoint(ep: &EndpointInfo, timeout_ms: u64) -> Option<TcpStream> {
    let sock_addr: SocketAddr = ep.addr.parse().ok()?;
    let stream = TcpStream::connect_timeout(&sock_addr, Duration::from_millis(timeout_ms)).ok()?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));
    Some(stream)
}

#[inline]
fn write_u8(out: &mut Vec<u8>, v: u8) {
    out.push(v);
}

#[inline]
fn write_u32(out: &mut Vec<u8>, v: u32) {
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

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        if end > self.bytes.len() {
            return None;
        }
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Some(s)
    }

    fn read_u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    fn read_u32(&mut self) -> Option<u32> {
        let b = self.take(4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f64(&mut self) -> Option<f64> {
        let b = self.take(8)?;
        Some(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_str(&mut self) -> Option<String> {
        let len = self.read_u32()? as usize;
        let b = self.take(len)?;
        String::from_utf8(b.to_vec()).ok()
    }

    fn read_pod_vec<T: Copy>(&mut self) -> Option<Vec<T>> {
        let count = self.read_u32()? as usize;
        let byte_len = count.checked_mul(core::mem::size_of::<T>())?;
        let raw = self.take(byte_len)?;
        let mut out = Vec::with_capacity(count);
        if count > 0 {
            unsafe {
                core::ptr::copy_nonoverlapping(raw.as_ptr(), out.as_mut_ptr() as *mut u8, byte_len);
                out.set_len(count);
            }
        }
        Some(out)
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
    write_pod_slice::<MirFuncHeader>(&mut out, &module.funcs);
    write_pod_slice::<MirInst>(&mut out, &module.insts);
    write_u32(&mut out, module.func_names.len() as u32);
    for name in &module.func_names {
        write_str(&mut out, name);
    }
    out
}

fn decode_codegen_resp(
    payload: &[u8],
    abi: TargetAbi,
    func_names: &[String],
) -> Option<(CodegenResult, String, f64, u8)> {
    let mut r = WireReader::new(payload);
    let status = r.read_u8()?;
    if status != 0 {
        return None;
    }
    let cache_mode = r.read_u8()?;
    let cg_ms = r.read_f64()?;
    let backend_label = r.read_str()?;
    let metas: Vec<CodegenFuncMeta> = r.read_pod_vec()?;
    let code_len = r.read_u32()? as usize;
    let code = r.take(code_len)?.to_vec();
    Some((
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

fn send_frame(stream: &mut TcpStream, token: u64, op: u8, payload: &[u8]) -> Option<()> {
    let mut hdr = [0u8; 18];
    hdr[0..4].copy_from_slice(WIRE_MAGIC);
    hdr[4] = WIRE_VERSION;
    hdr[5..13].copy_from_slice(&token.to_le_bytes());
    hdr[13] = op;
    hdr[14..18].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    stream.write_all(&hdr).ok()?;
    if !payload.is_empty() {
        stream.write_all(payload).ok()?;
    }
    stream.flush().ok()
}

fn recv_frame(stream: &mut TcpStream) -> Option<(u8, Vec<u8>)> {
    let mut hdr = [0u8; 18];
    stream.read_exact(&mut hdr).ok()?;
    if &hdr[0..4] != WIRE_MAGIC || hdr[4] != WIRE_VERSION {
        return None;
    }
    let op = hdr[13];
    let len = u32::from_le_bytes(hdr[14..18].try_into().ok()?) as usize;
    if len > MAX_PAYLOAD_BYTES {
        return None;
    }
    let mut payload = vec![0u8; len];
    if len > 0 {
        stream.read_exact(&mut payload).ok()?;
    }
    Some((op, payload))
}

/// Attempt to compile `module` via a running warm `gpurustc daemon`.
/// Silently returns `None` if disabled, unreachable, or if the daemon returns an error.
pub fn try_codegen_via_daemon(
    crate_name: &str,
    module: &MirModule,
    abi: TargetAbi,
    opt_level: OptLevel,
    verify: bool,
    force_gpu: bool,
    force_cpu: bool,
) -> Option<(CodegenResult, String, f64, u8)> {
    if daemon_disabled() {
        return None;
    }
    let ep = read_endpoint()?;
    let mut stream = connect_endpoint(&ep, 200)?;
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
    send_frame(&mut stream, ep.token, OP_CODEGEN_MIR, &req)?;
    let (op, resp) = recv_frame(&mut stream)?;
    if op != OP_CODEGEN_MIR {
        return None;
    }
    decode_codegen_resp(&resp, abi, &module.func_names)
}
