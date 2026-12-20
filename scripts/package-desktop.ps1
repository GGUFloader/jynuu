# Builds the two full Windows desktop installers (NSIS .exe setups):
#
#   CPU   Jynuu CPU:  compiled with --features cpu-only (CPU-only mode built
#         in). The complete CPU llama-server runtime (llama-server.exe, the
#         ggml/llama DLLs and the CPU variants) is bundled in bin-cpu\.
#
#   CUDA  Jynuu CUDA: compiled with --features gpu-cuda, for NVIDIA cards.
#         The complete CUDA llama-server runtime is bundled in bin-cuda\:
#         llama-server.exe, ggml-cuda.dll, cudart64_12.dll, cublas64_12.dll
#         and cublasLt64_12.dll, so the app runs a model with no extra
#         downloads or installs beyond the installer itself.
#
# Each variant has its own product name and identifier
# (src-tauri/tauri.{cpu,cuda}.conf.json), so the two installers sit side by
# side instead of replacing each other. The model is not bundled; the window
# downloads it (Qwen4 35B A3B, about 33 GB) or finds it in models\ beside the
# executable.
#
# Usage:
#   .\scripts\package-desktop.ps1                 # both installers
#   .\scripts\package-desktop.ps1 -Variant cpu    # CPU setup only
#   .\scripts\package-desktop.ps1 -Variant cuda   # CUDA setup only
#   .\scripts\package-desktop.ps1 -SkipRuntime    # reuse .\bin-* runtimes
#   .\scripts\package-desktop.ps1 -Force          # re-fetch runtimes
#
# Output: dist\Jynuu-<version>-<CPU|CUDA>-<arch>-setup.exe plus
# SHA256SUMS.txt. Needs the Tauri CLI (`cargo install tauri-cli --version "^2" --locked`)
# and trunk.

[CmdletBinding()]
param(
    [ValidateSet("all", "cpu", "cuda")]
    [string]$Variant = "all",
    [string]$OutDir = "",
    [string]$Version = "",
    [switch]$SkipRuntime,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")

if (-not $OutDir) { $OutDir = Join-Path $root "dist" }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$OutDir = (Resolve-Path $OutDir).Path

if (-not $Version) {
    $cargoToml = Get-Content (Join-Path $root "Cargo.toml") -Raw
    if ($cargoToml -match '(?m)^version\s*=\s*"([^"]+)"') {
        $Version = $Matches[1]
    } else {
        throw "could not read the workspace version from Cargo.toml"
    }
}

$arch = if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") { "arm64" } else { "x64" }
$targetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $root "target" }
$uiDist = Join-Path $root "ui\dist"

if (-not (Get-Command cargo-tauri -ErrorAction SilentlyContinue)) {
    throw "tauri-cli is required to build the installers: cargo install tauri-cli --version `"^2`" --locked"
}

function Ensure-Ui {
    if (-not (Get-Command trunk -ErrorAction SilentlyContinue)) {
        throw "trunk is required to build the UI: cargo install trunk --locked"
    }
    $wasmOpt = Join-Path $PSScriptRoot "fetch-wasm-opt.ps1"
    if (Test-Path $wasmOpt) { & $wasmOpt }
    Push-Location (Join-Path $root "ui")
    # cargo and trunk write progress to stderr; Windows PowerShell 5.1 turns
    # native stderr into an error record, which Stop would make fatal.
    $ErrorActionPreference = "Continue"
    try {
        & trunk build --release
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = "Stop"
        Pop-Location
    }
    if ($code -ne 0) { throw "trunk build --release failed" }
    # trunk leaves an empty .trunk-lock in dist; Tauri embeds every file under
    # frontendDist and that one fails to read with "Access is denied".
    Remove-Item (Join-Path $uiDist ".trunk-lock") -ErrorAction SilentlyContinue
}

function Test-CudaRuntime([string]$Dir) {
    if (-not (Test-Path (Join-Path $Dir "llama-server.exe"))) { return $false }
    if (-not (Test-Path (Join-Path $Dir "ggml-cuda.dll"))) { return $false }
    if (-not (Get-ChildItem -Path $Dir -Filter "cudart*.dll" -ErrorAction SilentlyContinue)) { return $false }
    if (-not (Get-ChildItem -Path $Dir -Filter "cublas64*.dll" -ErrorAction SilentlyContinue)) { return $false }
    if (-not (Get-ChildItem -Path $Dir -Filter "cublasLt64*.dll" -ErrorAction SilentlyContinue)) { return $false }
    return $true
}

function Ensure-Runtime([string]$Backend, [string]$CacheDir) {
    $server = Join-Path $CacheDir "llama-server.exe"
    $forceFetch = $Force
    $complete = if ($Backend -eq "Cuda") { Test-CudaRuntime $CacheDir } else { Test-Path $server }
    if ($SkipRuntime) {
        if (-not $complete) {
            throw "incomplete runtime in $CacheDir; run without -SkipRuntime or fetch it with scripts\fetch-llama-server.ps1 -$Backend -Dest `"$CacheDir`""
        }
        return
    }
    if (-not $complete) { $forceFetch = $true }
    if ($forceFetch) {
        $fetch = Join-Path $PSScriptRoot "fetch-llama-server.ps1"
        $fetchArgs = @{ Dest = $CacheDir }
        $fetchArgs[$Backend] = $true
        if ($Force) { $fetchArgs["Force"] = $true }
        Write-Host "Runtime $Backend -> $CacheDir" -ForegroundColor Cyan
        & $fetch @fetchArgs
        if ($LASTEXITCODE -ne 0) { throw "fetching the $Backend runtime failed" }
        $complete = if ($Backend -eq "Cuda") { Test-CudaRuntime $CacheDir } else { Test-Path $server }
        if (-not $complete) { throw "incomplete $Backend runtime after fetching into $CacheDir" }
    } else {
        Write-Host "Runtime $Backend already cached in $CacheDir" -ForegroundColor Cyan
    }
}

function Build-Installer([string]$Flavor, [string]$Label) {
    $feature = switch ($Flavor) {
        "cpu" { "cpu-only" }
        "cuda" { "gpu-cuda" }
    }
    $config = Join-Path $root "src-tauri\tauri.$Flavor.conf.json"
    if (-not (Test-Path $config)) { throw "missing Tauri config $config" }

    # Make sure the resources the config names exist before Tauri globs them.
    switch ($Flavor) {
        "cpu" { Ensure-Runtime "Cpu" (Join-Path $root "bin-cpu") }
        "cuda" { Ensure-Runtime "Cuda" (Join-Path $root "bin-cuda") }
    }

    $cargoArgs = @("tauri", "build", "--features", $feature, "--config", $config, "--bundles", "nsis")
    Write-Host "Building $Label installer..." -ForegroundColor Cyan
    Push-Location $root
    $ErrorActionPreference = "Continue"
    try {
        & cargo @cargoArgs
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = "Stop"
        Pop-Location
    }
    if ($code -ne 0) { throw "cargo tauri build ($Label) failed" }

    $bundleDir = Join-Path $targetDir "release\bundle\nsis"
    $setup = Get-ChildItem -Path $bundleDir -Filter "*setup.exe" -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1
    if (-not $setup) { throw "no NSIS setup.exe under $bundleDir" }

    $final = Join-Path $OutDir "Jynuu-$Version-$Label-$arch-setup.exe"
    Copy-Item -Path $setup.FullName -Destination $final -Force
    Write-Host "Installer: $final ($([math]::Round($setup.Length / 1MB, 1)) MB)" -ForegroundColor Green
}

function Write-Readme {
    $text = @"
Jynuu $Version - Windows installers ($arch)

  Jynuu-$Version-CPU-$arch-setup.exe    CPU and RAM only. CPU-only mode is
                                        compiled in; the complete CPU
                                        llama-server runtime is bundled in
                                        bin-cpu\.
  Jynuu-$Version-CUDA-$arch-setup.exe   NVIDIA GPUs. The complete CUDA 12
                                        llama-server runtime is bundled in
                                        bin-cuda\: ggml-cuda.dll, cudart,
                                        cuBLAS and cuBLASLt. No separate
                                        CUDA or runtime install is needed.

Run the setup for the machine's hardware. Each installs under its own name
(Jynuu CPU, Jynuu CUDA) so the two can sit side by side. Everything needed to
run the model is inside the installer; the model itself is not bundled: on
first launch the window downloads Qwen4 35B A3B (about 33 GB) or finds it in
models\ beside the executable.
"@
    Set-Content -Path (Join-Path $OutDir "README.txt") -Value $text -Encoding ASCII
}

Ensure-Ui
if ($Variant -eq "all" -or $Variant -eq "cpu") { Build-Installer "cpu" "CPU" }
if ($Variant -eq "all" -or $Variant -eq "cuda") { Build-Installer "cuda" "CUDA" }

Write-Readme
Write-Host ""
Write-Host "Packaged into $OutDir" -ForegroundColor Green
Get-ChildItem -Path $OutDir -Filter "*-setup.exe" | ForEach-Object {
    Write-Host ("  {0} ({1:N1} MB)" -f $_.Name, ($_.Length / 1MB))
}
$sums = Join-Path $OutDir "SHA256SUMS.txt"
$lines = Get-ChildItem -Path $OutDir -Filter "*-setup.exe" | Sort-Object Name | ForEach-Object {
    $hash = (Get-FileHash -Path $_.FullName -Algorithm SHA256).Hash.ToLower()
    "$hash  $($_.Name)"
}
if ($lines) { Set-Content -Path $sums -Value $lines -Encoding ASCII }
