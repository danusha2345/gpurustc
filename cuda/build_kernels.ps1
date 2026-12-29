$ErrorActionPreference = 'Stop'
$cu = Join-Path $PSScriptRoot "gpurustc_kernels.cu"
$ptx = Join-Path $PSScriptRoot "gpurustc_kernels.ptx"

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
    cmd /c "`"$vcvars`" >nul && nvcc -ptx -O3 -arch=sm_75 `"$cu`" -o `"$ptx`""
} else {
    & nvcc -ptx -O3 -arch=sm_75 $cu -o $ptx
}

if ($LASTEXITCODE -ne 0) { throw "nvcc failed with exit code $LASTEXITCODE" }
$sz = (Get-Item $ptx).Length
Write-Host "[NVCC] OK: $ptx ($sz bytes)" -ForegroundColor Green
