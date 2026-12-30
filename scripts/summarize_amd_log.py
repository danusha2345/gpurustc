#!/usr/bin/env python3
"""Compact <=42-line summary parser for scripts/vast_amd_test.sh output logs.

Fits all hardware info, AMDGPU register/scratch reports, test counts, live SysV
JIT checks, RUSTC_WRAPPER offload totals, 20K/100K/500K benchmarks + profiles,
and the complete 9-repo + Mega 9x table inside SaladCloud's ~56-line log buffer.
"""
import re
import sys


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: summarize_amd_log.py <log_path> <rc>", file=sys.stderr)
        return 2

    log_path = sys.argv[1]
    rc = int(sys.argv[2])
    lines = open(log_path, encoding="utf-8", errors="replace").read().splitlines()

    print(f"=== SUMMARY RC={rc} LINES={len(lines)} ===")
    if rc != 0:
        hdrs = [l.strip() for l in lines if l.startswith("=== [")]
        if hdrs:
            print(hdrs[-1])
        for l in lines[-42:]:
            print(l[:220])
        return 0

    def first(pat: str) -> str:
        for l in lines:
            if re.search(pat, l):
                return l.strip()
        return ""

    hw_parts = [
        first(r"Model name:"),
        first(r"^CPU\(s\):"),
        first(r"^gfx[0-9a-f]+$"),
        first(r"HIP version:"),
        first(r"CUDA.*release|nvidia-smi.*Driver|RTX \d+|GeForce|Quadro|Tesla"),
        first(r"^rustc [0-9]"),
    ]
    print("HW:", " | ".join(p for p in hw_parts if p))
    hsaco = first(r"==> OK:.*(hsaco|fatbin|ptx)")
    if hsaco:
        print("HSACO:", hsaco)

    # Exact AMDGPU kernel resource usage remarks (SGPRs / VGPRs / ScratchSize / LDS / Spill)
    knames = [
        "k_dfa_block_scan",
        "k_dfa_apply_and_brace_scan",
        "k_dfa_apply_and_token_stats",
        "k_token_stats_gpu",
        "k_parse_fns_gpu",
        "k_optimize_mir_gpu",
        "k_mir_to_x86_64_small",
    ]
    seen_k = set()
    for i, l in enumerate(lines):
        m = re.search(r"Function Name:\s*(\S+)", l)
        if m and m.group(1) in knames and m.group(1) not in seen_k:
            k = m.group(1)
            seen_k.add(k)
            blk = " ".join(lines[i + 1 : i + 12])
            def grab(pat: str) -> str:
                mm = re.search(pat, blk)
                return mm.group(1) if mm else "?"
            sg = grab(r"SGPRs:\s*(\d+)")
            vg = grab(r"VGPRs:\s*(\d+)")
            sc = grab(r"ScratchSize[^:]*:\s*(\d+)")
            ld = grab(r"LDS[^:]*:\s*(\d+)")
            sp = grab(r"Spill[^:]*:\s*(\d+)")
            print(f"REG {k}: SGPR={sg} VGPR={vg} Scratch={sc} LDS={ld} Spill={sp}")

    tests = [
        re.sub(r"test result:\s*", "", l.strip()).split("; finished")[0]
        for l in lines
        if l.startswith("test result:") and "0 passed" not in l
    ]
    if tests:
        print("TESTS:", " | ".join(tests))

    chk1 = [
        first(p)[:110]
        for p in [r"(AMD HIP/ROCm:|NVIDIA CUDA:)", r"SysV x86-64 JIT exec:", r"x86-64 codegen: bit-exact"]
    ]
    chk2 = [
        first(p)[:110]
        for p in [r"bench_hash\(", r"bench_video_kernel\(", r"VERIFIED byte-for-byte"]
    ]
    print("CHK1:", " || ".join(x for x in chk1 if x))
    print("CHK2:", " || ".join(x for x in chk2 if x))

    wraps = [
        l.strip()
        for l in lines
        if "[gpurustc-wrapper]" in l and "offloaded=0 " not in l
    ]
    if wraps:
        short = [
            re.sub(
                r".*crate=(\S+).*offloaded=(\d+ funcs \([^)]+\)).*",
                r"\1:\2",
                w,
            )
            for w in wraps
        ]
        total_f = sum(int(m.group(1)) for w in wraps if (m := re.search(r"offloaded=(\d+) funcs", w)))
        total_b = sum(int(m.group(1)) for w in wraps if (m := re.search(r"\((\d+) B", w)))
        print(f"WRAP({len(wraps)} crates, {total_f} funcs, {total_b} B): " + " | ".join(short))

    # Compact per-benchmark lines + summed chunked profiles
    cur = ""
    tot = ""
    brk = ""
    ver = ""
    cmp_lines = []
    prof = []

    def flush() -> None:
        nonlocal tot, brk, ver, cmp_lines, prof
        if tot or prof:
            parts = [cur]
            if tot:
                parts.append(tot)
            if brk:
                parts.append(brk)
            if ver:
                parts.append(ver)
            if prof:
                vals = [sum(p[j] for p in prof) for j in range(5)]
                parts.append(
                    f"PROF({len(prof)}ch: a={vals[0]:.1f} h2d={vals[1]:.1f} lk={vals[2]:.1f} ck={vals[3]:.1f} d2h={vals[4]:.1f})"
                )
            print("B:", " | ".join(parts))
            if cmp_lines:
                print("  CMP:", " || ".join(cmp_lines))
        tot = ""
        brk = ""
        ver = ""
        cmp_lines = []
        prof = []

    for l in lines:
        s = l.strip()
        if s.startswith("--- ") and ("funcs" in s or "Verify" in s or "RUSTC_WRAPPER" in s):
            flush()
            cur = s.strip("- ").strip()
        elif s.startswith("[gpurustc PROFILE]") and "op=e2e" in s:
            m = re.search(
                r"alloc=([0-9.]+)ms h2d=([0-9.]+)ms lex_k=([0-9.]+)ms cg_k=([0-9.]+)ms d2h=([0-9.]+)ms",
                s,
            )
            if m:
                prof.append([float(m.group(j)) for j in range(1, 6)])
        elif "[gpurustc BENCH]" in s:
            if tot:
                flush()
            if not cur:
                cur = s.replace("[gpurustc BENCH] ", "")[:48]
        elif s.startswith("total="):
            m = re.search(r"total=([0-9.]+ ms) \| throughput=([0-9.]+ kLOC/s)", s)
            tot = f"{m.group(1)} ({m.group(2)})" if m else s[:70]
        elif s.startswith("breakdown:"):
            lx = re.search(r"lex=([0-9.]+ ms)", s)
            cg = re.search(r"codegen=([0-9.]+ ms[^)]*)", s)
            brk = f"lex={lx.group(1) if lx else '?'} cg={cg.group(1) if cg else '?'}"
        elif s.startswith("[VERIFY-EXEC]"):
            ver = "8/8 PASS" if "PASS: 8/8" in s else s.replace("[VERIFY-EXEC] ", "")[:40]
        elif s.startswith("| rustc -O"):
            cmp_lines.append(s.strip("| ").replace("  ", " "))
    flush()

    # Complete 9-repo + Mega 9x table (safe 7-line window scan, zero off-by-one!)
    repo_cur = None
    rmap = {}
    for i, l in enumerate(lines):
        m = re.match(r">>> REPO=(\S+) \((.+?)\)", l.strip())
        if m:
            repo_cur = (m.group(1), m.group(2))
            continue
        if repo_cur and l.strip().startswith("files="):
            win = "\n".join(lines[i : i + 7])
            fm = re.search(
                r"files=(\d+) \| lines=(\d+) \| bytes=\d+ \(([^)]+)\) \| tokens=(\d+)",
                win,
            )
            tm = re.search(r"total=([0-9.]+) ms", win)
            pm = re.search(r"throughput \(total\): ([0-9.]+) MLOC/s \| ([0-9.]+) MB/s", win)
            if fm and tm and pm:
                rmap.setdefault(repo_cur[0], {})[repo_cur[1]] = (
                    fm.group(1),
                    fm.group(2),
                    fm.group(3),
                    fm.group(4),
                    float(tm.group(1)),
                    pm.group(1),
                    pm.group(2),
                )
                repo_cur = None

    print("=== 9-REPO + MEGA TABLE ===")
    for r in [
        "ruff",
        "bevy",
        "rust-analyzer",
        "nushell",
        "tokio",
        "ripgrep",
        "regex",
        "hashbrown",
        "serde",
        "mega_9x",
    ]:
        d = rmap.get(r, {})
        g, c = d.get("1x GPU"), d.get("CPU")
        if g and c:
            sp = (c[4] / g[4]) if g[4] > 0 else 0.0
            print(
                f"{r:13s} {g[0]:>4s}f {g[1]:>7s}L {g[2]:>8s} | "
                f"GPU {g[4]:7.2f}ms {g[5]:>6s}ML/s {g[3]}t | "
                f"CPU {c[4]:7.2f}ms {c[5]:>5s}ML/s {c[3]}t | {sp:5.2f}x"
            )
        elif g or c:
            print(f"{r:13s} GPU={g} CPU={c}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
