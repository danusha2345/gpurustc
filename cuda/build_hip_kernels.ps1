param(
    [string]$Arch = "",
    [string]$Out = ""
)
$ErrorActionPreference = 'Stop'
$cu = Join-Path $PSScriptRoot "gpurustc_kernels.cu"
if (-not $Out) {
    $Out = Join-Path $PSScriptRoot "gpurustc_kernels.hsaco"
}

$hipcc = Get-Command hipcc.exe -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
if (-not $hipcc -and $env:HIP_PATH) {
    $cand = Join-Path $env:HIP_PATH "bin\hipcc.exe"
    if (Test-Path $cand) { $hipcc = $cand }
}
if (-not $hipcc) {
    throw "hipcc.exe not found. Install AMD HIP SDK for Windows or set `$env:HIP_PATH."
}

$archList = @()
if ($Arch) {
    $archList = $Arch -split '[,\s]+' | Where-Object { $_ }
} elseif ($env:HIP_ARCHS) {
    $archList = $env:HIP_ARCHS -split '[,\s]+' | Where-Object { $_ }
} else {
    $archList = @("gfx1030", "gfx1031", "gfx1032", "gfx1100", "gfx1101", "gfx1102", "gfx1200", "gfx1201")
}

$flags = @("--genco", "-O3", "-x", "hip", "-D__HIP_PLATFORM_AMD__")
foreach ($a in $archList) {
    $flags += "--offload-arch=$a"
}
$flags += @($cu, "-o", $Out)

Write-Host "[HIPCC] $hipcc $($flags -join ' ')" -ForegroundColor DarkGray
& $hipcc @flags
if ($LASTEXITCODE -ne 0) {
    throw "hipcc failed with exit code $LASTEXITCODE"
}

$sz = (Get-Item $Out).Length
Write-Host "[HIPCC] OK: $Out ($sz bytes)" -ForegroundColor Green
