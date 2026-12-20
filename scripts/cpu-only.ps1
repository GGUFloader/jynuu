# Runs the whole app on CPU and RAM only: no GPU, no VRAM, no CUDA context.
#
#   .\scripts\cpu-only.ps1                  # browser on :8731
#   .\scripts\cpu-only.ps1 -Desktop         # the Tauri window
#   .\scripts\cpu-only.ps1 -Threads 8       # a fixed core count
#   .\scripts\cpu-only.ps1 -Mock            # no model at all
#
# Two things make a run CPU-only, and this sets up both:
#
#   1. A CPU build of llama-server in .\bin-cpu. The CUDA build in .\bin still
#      works under JYNUU_CPU_ONLY - `--device none` stops it offloading - but a
#      build with no GPU backend cannot reach a card even if a flag is ignored.
#      The GPU build in .\bin is left alone, so the normal launcher is unaffected.
#   2. JYNUU_CPU_ONLY=1, which the backend reads to pass -ngl 0, --device none,
#      --no-kv-offload and --no-op-offload, and to hide every accelerator from
#      the child process. Without it the engine's -ngl default is `auto`, which
#      offloads whatever llama.cpp decides fits.
#
# Everything else is scripts\dev.ps1: it builds the UI and starts the backend.

[CmdletBinding()]
param(
    [switch]$Desktop,
    [switch]$Mock,
    [switch]$Watch,
    [int]$Port = 8731,
    [int]$Threads = 0,
    [switch]$NoFetch
)

$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")
$cpuBin = Join-Path $root "bin-cpu"

$env:JYNUU_CPU_ONLY = "1"
if ($Threads -gt 0) { $env:JYNUU_THREADS = "$Threads" }

# A CPU-only runtime is a preference, not a requirement: the flags alone are
# enough to keep the model in RAM. So a failed or declined download falls back
# to whatever llama-server is already installed rather than stopping the run.
$cpuServer = Join-Path $cpuBin "llama-server.exe"
if (-not $NoFetch -and -not (Test-Path $cpuServer)) {
    Write-Host "Fetching a CPU-only llama-server build into .\bin-cpu ..." -ForegroundColor Cyan
    try {
        & (Join-Path $PSScriptRoot "fetch-llama-server.ps1") -Cpu -Dest $cpuBin
    } catch {
        Write-Host "Could not fetch a CPU-only build: $($_.Exception.Message)" -ForegroundColor Yellow
    }
}

if (Test-Path $cpuServer) {
    $env:JYNUU_LLAMA_SERVER = $cpuServer
    Write-Host "CPU-only runtime: $cpuServer" -ForegroundColor Green
} else {
    Write-Host "No CPU-only build in .\bin-cpu; using the installed llama-server with the CPU-only flags." -ForegroundColor Yellow
    Write-Host "Its GPU backend is disabled for this run, but the binary still contains one." -ForegroundColor Yellow
}

Write-Host "CPU and RAM only: no layer, KV cache or host operation is sent to a device." -ForegroundColor Cyan

$dev = Join-Path $PSScriptRoot "dev.ps1"
$devArgs = @("-Port", "$Port")
if ($Desktop) { $devArgs += "-Desktop" }
if ($Mock) { $devArgs += "-Mock" }
if ($Watch) { $devArgs += "-Watch" }

& $dev @devArgs
exit $LASTEXITCODE
