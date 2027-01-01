$ErrorActionPreference = 'Stop'
$cu = Join-Path $PSScriptRoot "gpurustc_kernels.cu"
$ptx = Join-Path $PSScriptRoot "gpurustc_kernels.ptx"
$fatbin = Join-Path $PSScriptRoot "gpurustc_kernels.fatbin"

$fatbinFlags = "-fatbin -O3 --threads 0 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_100,code=sm_100 -gencode arch=compute_120,code=sm_120 -gencode arch=compute_75,code=compute_75"

if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    $vcvars = $null
    if (Test-Path $vswhere) {
        $inst = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($inst) {
            $cand = Join-Path $inst "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $cand) { $vcvars = $cand }
        }
    }
    if (-not $vcvars) {
        $vcvars = Get-ChildItem "C:\Program Files\Microsoft Visual Studio", "C:\Program Files (x86)\Microsoft Visual Studio" -Recurse -Filter "vcvars64.bat" -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
    }
    if (-not $vcvars) { throw "Could not locate vcvars64.bat for cl.exe" }
    Write-Host "[NVCC] Loading MSVC environment via $vcvars..." -ForegroundColor DarkGray
    cmd /c "`"$vcvars`" >nul && nvcc -ptx -O3 -arch=sm_75 `"$cu`" -o `"$ptx`" && nvcc $fatbinFlags `"$cu`" -o `"$fatbin`""
    if ($LASTEXITCODE -ne 0) { throw "nvcc failed with exit code $LASTEXITCODE" }
} else {
    & nvcc -ptx -O3 -arch=sm_75 $cu -o $ptx
    if ($LASTEXITCODE -ne 0) { throw "nvcc (ptx) failed with exit code $LASTEXITCODE" }
    & nvcc -fatbin -O3 --threads 0 `
        -gencode arch=compute_75,code=sm_75 `
        -gencode arch=compute_80,code=sm_80 `
        -gencode arch=compute_86,code=sm_86 `
        -gencode arch=compute_89,code=sm_89 `
        -gencode arch=compute_90,code=sm_90 `
        -gencode arch=compute_100,code=sm_100 `
        -gencode arch=compute_120,code=sm_120 `
        -gencode arch=compute_75,code=compute_75 `
        $cu -o $fatbin
    if ($LASTEXITCODE -ne 0) { throw "nvcc (fatbin) failed with exit code $LASTEXITCODE" }
}

$ptxSz = (Get-Item $ptx).Length
$fatbinSz = (Get-Item $fatbin).Length
Write-Host "[NVCC] OK: $ptx ($ptxSz bytes)" -ForegroundColor Green
Write-Host "[NVCC] OK: $fatbin ($fatbinSz bytes)" -ForegroundColor Green
