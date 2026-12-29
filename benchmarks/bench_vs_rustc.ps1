<#
.SYNOPSIS
    Head-to-head benchmark suite comparing `gpurustc` (GPU / CPU) against `rustc` (-O0 and -O3)
    on both compile throughput (kLOC/s, MB/s) and real-world x86-64 runtime correctness/speed.

.EXAMPLE
    .\benchmarks\bench_vs_rustc.ps1 -Funcs 2000
    .\benchmarks\bench_vs_rustc.ps1 -Funcs 2000,10000 -ExecIters 1000
#>
param(
    [int[]]$Funcs = @(2000),
    [int]$ExecIters = 1000,
    [string]$Backend = "auto"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
[System.Threading.Thread]::CurrentThread.CurrentCulture = [System.Globalization.CultureInfo]::InvariantCulture

# Ensure local cargo / rustc are in PATH
$cargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
if ((Test-Path $cargoBin) -and ($env:PATH -notlike "*$cargoBin*")) {
    $env:PATH = "$cargoBin;$env:PATH"
}

$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot

try {
    $rustcVer = (& rustc --version).Trim()
    Write-Host "=== gpurustc vs rustc Benchmark Suite ===" -ForegroundColor Cyan
    Write-Host "rustc: $rustcVer"
    Write-Host "Building gpurustc (--release)..."
    & cargo build --release -p gpurustc-cli --quiet
    if ($LASTEXITCODE -ne 0) { throw "cargo build --release failed" }

    $gpurustc = Join-Path $repoRoot "target\release\gpurustc.exe"
    if (-not (Test-Path $gpurustc)) {
        throw "gpurustc binary not found at $gpurustc"
    }

    $tmpDir = Join-Path $env:TEMP ("gpurustc_bench_" + [System.Guid]::NewGuid().ToString("N").Substring(0, 8))
    New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null

    try {
        # =====================================================================
        # PART 1: COMPILE-SPEED BENCHMARK (N-function Rust crate)
        # =====================================================================
        Write-Host ""
        Write-Host "## 1. Compile Speed Comparison (gpurustc vs rustc)" -ForegroundColor Green
        Write-Host ""
        Write-Host "| Funcs | LOC | Size (MB) | Compiler / Mode | Compile (ms) | kLOC/s | MB/s | vs rustc -O0 | vs rustc -O3 |"
        Write-Host "|------:|----:|----------:|-----------------|-------------:|-------:|-----:|-------------:|-------------:|"

        foreach ($n in $Funcs) {
            $crateFile = Join-Path $tmpDir "bench_${n}.rs"
            $rlibO0 = Join-Path $tmpDir "libbench_${n}_o0.rlib"
            $rlibO3 = Join-Path $tmpDir "libbench_${n}_o3.rlib"

            # Run gpurustc (--backend $Backend) and dump the exact crate source for rustc
            $autoOut = (& $gpurustc bench --funcs $n --backend $Backend --dump-src $crateFile) -join "`n"
            if ($LASTEXITCODE -ne 0) { throw "gpurustc bench ($Backend) failed: $autoOut" }

            $autoLabel = if ($autoOut -match '\[gpurustc BENCH\] ([^|]+)\|') { $Matches[1].Trim() } else { $Backend }
            $loc = if ($autoOut -match '\((\d+) LOC,') { [int]$Matches[1] } else { $n * 9 }
            $sizeMb = if ($autoOut -match 'LOC, ([0-9.]+) MB\)') { [double]$Matches[1] } else { (Get-Item $crateFile).Length / 1MB }
            $autoMs = if ($autoOut -match 'total=([0-9.]+) ms') { [double]$Matches[1] } else { 0.0 }
            $autoKloc = if ($autoOut -match 'throughput=([0-9.]+) kLOC/s') { [double]$Matches[1] } else { 0.0 }
            $autoMbs = if ($autoOut -match '\(([0-9.]+) MB/s\)') { [double]$Matches[1] } else { 0.0 }

            # Also run gpurustc CPU-oracle explicitly if auto picked GPU
            $hasSeparateCpu = $false
            $cpuMs = 0.0; $cpuKloc = 0.0; $cpuMbs = 0.0
            if ($Backend -ne "cpu" -and $autoLabel -notlike "CPU*") {
                $cpuOut = (& $gpurustc bench --funcs $n --backend cpu) -join "`n"
                if ($LASTEXITCODE -eq 0) {
                    $hasSeparateCpu = $true
                    $cpuMs = if ($cpuOut -match 'total=([0-9.]+) ms') { [double]$Matches[1] } else { 0.0 }
                    $cpuKloc = if ($cpuOut -match 'throughput=([0-9.]+) kLOC/s') { [double]$Matches[1] } else { 0.0 }
                    $cpuMbs = if ($cpuOut -match '\(([0-9.]+) MB/s\)') { [double]$Matches[1] } else { 0.0 }
                }
            }

            # Time rustc -O0
            $sw = [System.Diagnostics.Stopwatch]::StartNew()
            & rustc --crate-type lib -C opt-level=0 $crateFile -o $rlibO0 2>$null
            $sw.Stop()
            if ($LASTEXITCODE -ne 0) { throw "rustc -O0 failed on $crateFile" }
            $o0Ms = $sw.Elapsed.TotalMilliseconds
            $o0Kloc = ($loc / 1000.0) / ($o0Ms / 1000.0)
            $o0Mbs = $sizeMb / ($o0Ms / 1000.0)

            # Time rustc -O3
            $sw = [System.Diagnostics.Stopwatch]::StartNew()
            & rustc --crate-type lib -C opt-level=3 $crateFile -o $rlibO3 2>$null
            $sw.Stop()
            if ($LASTEXITCODE -ne 0) { throw "rustc -O3 failed on $crateFile" }
            $o3Ms = $sw.Elapsed.TotalMilliseconds
            $o3Kloc = ($loc / 1000.0) / ($o3Ms / 1000.0)
            $o3Mbs = $sizeMb / ($o3Ms / 1000.0)

            $autoVsO0 = if ($autoMs -gt 0) { "{0:F1}x" -f ($o0Ms / $autoMs) } else { "-" }
            $autoVsO3 = if ($autoMs -gt 0) { "{0:F1}x" -f ($o3Ms / $autoMs) } else { "-" }

            Write-Host ("| {0} | {1} | {2:F2} | gpurustc ({3}) | {4:F2} | {5:F1} | {6:F2} | {7} | {8} |" -f `
                $n, $loc, $sizeMb, $autoLabel, $autoMs, $autoKloc, $autoMbs, $autoVsO0, $autoVsO3)

            if ($hasSeparateCpu) {
                $cpuVsO0 = if ($cpuMs -gt 0) { "{0:F1}x" -f ($o0Ms / $cpuMs) } else { "-" }
                $cpuVsO3 = if ($cpuMs -gt 0) { "{0:F1}x" -f ($o3Ms / $cpuMs) } else { "-" }
                Write-Host ("| {0} | {1} | {2:F2} | gpurustc (CPU-oracle) | {3:F2} | {4:F1} | {5:F2} | {6} | {7} |" -f `
                    $n, $loc, $sizeMb, $cpuMs, $cpuKloc, $cpuMbs, $cpuVsO0, $cpuVsO3)
            }

            Write-Host ("| {0} | {1} | {2:F2} | rustc -O0 | {3:F2} | {4:F1} | {5:F2} | 1.0x | {6:F2}x |" -f `
                $n, $loc, $sizeMb, $o0Ms, $o0Kloc, $o0Mbs, ($o3Ms / $o0Ms))
            Write-Host ("| {0} | {1} | {2:F2} | rustc -O3 | {3:F2} | {4:F1} | {5:F2} | {6:F2}x | 1.0x |" -f `
                $n, $loc, $sizeMb, $o3Ms, $o3Kloc, $o3Mbs, ($o0Ms / $o3Ms))
        }

        # =====================================================================
        # PART 2: REAL-WORLD KERNEL RUNTIME & BIT-EXACT CORRECTNESS
        # =====================================================================
        Write-Host ""
        Write-Host "## 2. Real-World Kernel Correctness & x86-64 Runtime Speed ($ExecIters iters)" -ForegroundColor Green
        Write-Host ""
        Write-Host "| Benchmark | Compiler | Compile (ms) | Exec (ms) | us/iter | Return Value (i64) | Match |"
        Write-Host "|-----------|----------|-------------:|----------:|--------:|-------------------:|:-----:|"

        $cases = @(
            @{
                Name = "sha256_mix::bench_hash(16, 42)"
                File = Join-Path $PSScriptRoot "sha256_mix.rs"
                Fn   = "bench_hash"
                Args = @(16, 42)
            },
            @{
                Name = "sha256_mix::sha256_compress_block(42,100,200,300)"
                File = Join-Path $PSScriptRoot "sha256_mix.rs"
                Fn   = "sha256_compress_block"
                Args = @(42, 100, 200, 300)
            },
            @{
                Name = "dct_sad_4x4::bench_video_kernel(64, 1337)"
                File = Join-Path $PSScriptRoot "dct_sad_4x4.rs"
                Fn   = "bench_video_kernel"
                Args = @(64, 1337)
            },
            @{
                Name = "dct_sad_4x4::dct_energy_4x4(128,9,5,4)"
                File = Join-Path $PSScriptRoot "dct_sad_4x4.rs"
                Fn   = "dct_energy_4x4"
                Args = @(128, 9, 5, 4)
            },
            @{
                Name = "dct_sad_4x4::sad_4x4(123,456,16,7)"
                File = Join-Path $PSScriptRoot "dct_sad_4x4.rs"
                Fn   = "sad_4x4"
                Args = @(123, 456, 16, 7)
            }
        )

        $allMatched = $true

        foreach ($tc in $cases) {
            $cliArgs = @("bench-exec", $tc.File, "--fn", $tc.Fn, "--iters", $ExecIters, "--backend", $Backend)
            foreach ($a in $tc.Args) {
                $cliArgs += "--arg"
                $cliArgs += "$a"
            }

            $gpuOut = (& $gpurustc @cliArgs) -join "`n"
            if ($LASTEXITCODE -ne 0) { throw "gpurustc bench-exec failed on $($tc.Name): $gpuOut" }

            $gpuCompMs = if ($gpuOut -match 'compile=([0-9.]+) ms') { [double]$Matches[1] } else { 0.0 }
            $gpuExecMs = if ($gpuOut -match 'exec=([0-9.]+) ms') { [double]$Matches[1] } else { 0.0 }
            $gpuUsIter = if ($gpuOut -match '\(([0-9.]+) us/iter\)') { [double]$Matches[1] } else { 0.0 }
            $gpuRes    = if ($gpuOut -match 'result=(-?\d+)') { [Int64]$Matches[1] } else { throw "Failed to parse result from: $gpuOut" }
            $gpuLbl    = if ($gpuOut -match '\[gpurustc BENCH-EXEC\] ([^|]+)\|') { $Matches[1].Trim() } else { $Backend }

            # Build native rustc driver wrapping the exact same source file
            $srcContent = Get-Content -Raw -Path $tc.File
            $callArgs = ($tc.Args | ForEach-Object { "std::hint::black_box(${_}i64)" }) -join ", "
            $driverSrc = @"
$srcContent

fn main() {
    let expected = std::hint::black_box($($tc.Fn)($callArgs));
    let t0 = std::time::Instant::now();
    let mut last = expected;
    for _ in 0..$ExecIters {
        last = std::hint::black_box($($tc.Fn)($callArgs));
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("EXEC_MS={ms:.6}");
    println!("RESULT={last}");
}
"@
            $safeName = ($tc.Fn + "_" + ($tc.Args -join "_"))
            $driverRs = Join-Path $tmpDir "driver_${safeName}.rs"
            $exeO0 = Join-Path $tmpDir "driver_${safeName}_o0.exe"
            $exeO3 = Join-Path $tmpDir "driver_${safeName}_o3.exe"
            Set-Content -Path $driverRs -Value $driverSrc -Encoding UTF8

            # rustc -O0
            $sw = [System.Diagnostics.Stopwatch]::StartNew()
            & rustc -C opt-level=0 $driverRs -o $exeO0 2>$null
            $sw.Stop()
            if ($LASTEXITCODE -ne 0) { throw "rustc -O0 failed on $($tc.Name)" }
            $o0CompMs = $sw.Elapsed.TotalMilliseconds
            $o0RunOut = (& $exeO0) -join "`n"
            $o0ExecMs = if ($o0RunOut -match 'EXEC_MS=([0-9.]+)') { [double]$Matches[1] } else { 0.0 }
            $o0Res    = if ($o0RunOut -match 'RESULT=(-?\d+)') { [Int64]$Matches[1] } else { throw "Failed to parse rustc -O0 result" }
            $o0UsIter = ($o0ExecMs * 1000.0) / $ExecIters

            # rustc -O3
            $sw = [System.Diagnostics.Stopwatch]::StartNew()
            & rustc -C opt-level=3 $driverRs -o $exeO3 2>$null
            $sw.Stop()
            if ($LASTEXITCODE -ne 0) { throw "rustc -O3 failed on $($tc.Name)" }
            $o3CompMs = $sw.Elapsed.TotalMilliseconds
            $o3RunOut = (& $exeO3) -join "`n"
            $o3ExecMs = if ($o3RunOut -match 'EXEC_MS=([0-9.]+)') { [double]$Matches[1] } else { 0.0 }
            $o3Res    = if ($o3RunOut -match 'RESULT=(-?\d+)') { [Int64]$Matches[1] } else { throw "Failed to parse rustc -O3 result" }
            $o3UsIter = ($o3ExecMs * 1000.0) / $ExecIters

            $matchOk = ($gpuRes -eq $o0Res) -and ($gpuRes -eq $o3Res)
            if (-not $matchOk) { $allMatched = $false }
            $tag = if ($matchOk) { "PASS" } else { "FAIL" }

            Write-Host ("| {0} | gpurustc ({1}) | {2:F3} | {3:F3} | {4:F3} | ``{5}`` | {6} |" -f `
                $tc.Name, $gpuLbl, $gpuCompMs, $gpuExecMs, $gpuUsIter, $gpuRes, $tag)
            Write-Host ("| {0} | rustc -O0 | {1:F1} | {2:F3} | {3:F3} | ``{4}`` | {5} |" -f `
                $tc.Name, $o0CompMs, $o0ExecMs, $o0UsIter, $o0Res, $tag)
            Write-Host ("| {0} | rustc -O3 | {1:F1} | {2:F3} | {3:F3} | ``{4}`` | {5} |" -f `
                $tc.Name, $o3CompMs, $o3ExecMs, $o3UsIter, $o3Res, $tag)
        }

        Write-Host ""
        if (-not $allMatched) {
            throw "CORRECTNESS FAILURE: One or more benchmark return values did not match between gpurustc and rustc!"
        }
        Write-Host "ALL BENCHMARKS PASSED WITH 100% BIT-EXACT OUTPUT MATCH!" -ForegroundColor Green
    }
    finally {
        if (Test-Path $tmpDir) {
            Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue
        }
    }
}
finally {
    Pop-Location
}
