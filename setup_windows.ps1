# vidmaster setup for Windows 10/11
# Run from the vidmaster folder in PowerShell:
#   powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1            # base + web UI
#   powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1 -Stems     # + Demucs (CUDA)
param(
    [switch]$Stems,
    [switch]$SkipTools
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # makes Invoke-WebRequest much faster
Set-Location -Path $PSScriptRoot
$Tools = Join-Path $PSScriptRoot "tools"
New-Item -ItemType Directory -Force -Path $Tools | Out-Null

function Get-Download($Url, $Out) {
    Write-Host "  downloading $Url"
    Invoke-WebRequest -Uri $Url -OutFile $Out -UseBasicParsing
}

# ---------------------------------------------------------------- Python
Write-Host "== Python"
$pyExe = $null; $pyArgs = @()
foreach ($cand in @(@("py", "-3.12"), @("py", "-3.11"), @("py", "-3.13"), @("python"))) {
    $exe = $cand[0]; $extra = @($cand | Select-Object -Skip 1)
    try {
        $v = & $exe @extra -c "import sys;print('%d.%d'%sys.version_info[:2])" 2>$null
        if ($v -and [version]$v -ge [version]"3.11") { $pyExe = $exe; $pyArgs = $extra; break }
    } catch {}
}
if (-not $pyExe) {
    Write-Host "Python 3.11+ not found. Install it with:" -ForegroundColor Yellow
    Write-Host "  winget install -e --id Python.Python.3.12"
    Write-Host "then open a new PowerShell window and run this script again."
    exit 1
}
Write-Host "  using $pyExe $pyArgs"
if (-not (Test-Path ".venv")) {
    & $pyExe @pyArgs -m venv .venv
}
$vpy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
& $vpy -m pip install --upgrade pip | Out-Null
& $vpy -m pip install -e ".[ui]"

if ($Stems) {
    Write-Host "== Demucs + PyTorch (CUDA 12.8 build for RTX GPUs, ~2.5 GB)"
    & $vpy -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
    & $vpy -m pip install -e ".[stems]"
}

if (-not $SkipTools) {
    # ------------------------------------------------------------ ffmpeg
    if (-not (Get-ChildItem -Path (Join-Path $Tools "ffmpeg") -Recurse -Filter ffmpeg.exe -ErrorAction SilentlyContinue)) {
        Write-Host "== ffmpeg (BtbN GPL build: x265, NVENC, vid.stab, RNNoise filter)"
        $zip = Join-Path $env:TEMP "ffmpeg-win64-gpl.zip"
        Get-Download "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip" $zip
        Expand-Archive -Path $zip -DestinationPath (Join-Path $Tools "ffmpeg") -Force
        Remove-Item $zip
    } else { Write-Host "== ffmpeg already in tools\ffmpeg" }

    # ------------------------------------------------------------ Real-ESRGAN
    if (-not (Get-ChildItem -Path (Join-Path $Tools "realesrgan") -Recurse -Filter realesrgan-ncnn-vulkan.exe -ErrorAction SilentlyContinue)) {
        Write-Host "== Real-ESRGAN ncnn-vulkan v0.2.5.0"
        $zip = Join-Path $env:TEMP "realesrgan.zip"
        Get-Download "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip" $zip
        Expand-Archive -Path $zip -DestinationPath (Join-Path $Tools "realesrgan") -Force
        Remove-Item $zip
    } else { Write-Host "== Real-ESRGAN already in tools\realesrgan" }

    # ------------------------------------------------------------ RNNoise model
    $models = Join-Path $Tools "models"
    New-Item -ItemType Directory -Force -Path $models | Out-Null
    if (-not (Test-Path (Join-Path $models "std.rnnn"))) {
        Write-Host "== RNNoise speech model"
        Get-Download "https://raw.githubusercontent.com/richardpl/arnndn-models/master/std.rnnn" (Join-Path $models "std.rnnn")
    }
}

# ---------------------------------------------------------------- launchers
# (Start UI.bat and vidmaster.bat ship with the project and call .venv directly)

Write-Host ""
Write-Host "== Checking everything"
& (Join-Path $PSScriptRoot ".venv\Scripts\vidmaster.exe") doctor
Write-Host ""
Write-Host "Done. Double-click 'Start UI.bat', or use .\vidmaster.bat from this folder." -ForegroundColor Green
