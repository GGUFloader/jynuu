# One-shot setup: everything the app needs that is not built from source.
#
# Running this leaves a tree that `.\scripts\dev.ps1` can start with no further
# downloads: the Rust tools (trunk, plus cargo-tauri for packaging with
# -Desktop), the
# wasm-opt trunk needs, a stock llama-server that can read the catalogue model, and
# that model in .\models. Each piece is owned by its own fetch script; this
# file only checks prerequisites and calls them in order, so a version or URL
# lives in one place.
#
# It is safe to re-run: every step is a no-op when its artifact is already in
# place. Pass -Force to re-download, or the -Skip* switches to do part of it.
#
# Usage:
#   .\scripts\setup.ps1                       # tools + wasm-opt + GPU llama-server + model
#   .\scripts\setup.ps1 -Desktop              # also install cargo-tauri (packaging)
#   .\scripts\setup.ps1 -Cpu                  # CPU llama-server build (GPU build is the default)
#   .\scripts\setup.ps1 -SkipModel            # everything but the model
#   .\scripts\setup.ps1 -Force                # re-download what is already present

[CmdletBinding()]
param(
    [switch]$Desktop,
    [switch]$Cpu,
    [switch]$SkipModel,
    [switch]$SkipLlama,
    [switch]$SkipWasmOpt,
    [switch]$SkipTools,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$root = Resolve-Path (Join-Path $PSScriptRoot "..")
$scripts = $PSScriptRoot

function Step([string]$name) {
    Write-Host ""
    Write-Host "==> $name" -ForegroundColor Cyan
}

# A tool is "present" when it is on PATH. cargo is the one hard requirement:
# without it nothing else can be installed, so the script stops here rather than
# failing in the middle of a long download.
Step "Checking prerequisites"
if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    Write-Host "cargo (Rust) was not found. Install it from https://rustup.rs, then re-run." -ForegroundColor Yellow
    Write-Host "The wasm target is also required:  rustup target add wasm32-unknown-unknown"
    exit 1
}
Write-Host "cargo: $((Get-Command cargo).Source)"

if (-not (Get-Command rustup -ErrorAction SilentlyContinue)) {
    Write-Warning "rustup not found; cannot ensure the wasm32 target. Install rustup if the UI build fails."
} else {
    $targets = & rustup target list --installed 2>$null
    if ($targets -notcontains "wasm32-unknown-unknown") {
        Write-Host "Adding the wasm32-unknown-unknown target (the UI compiles to it)."
        & rustup target add wasm32-unknown-unknown
        if ($LASTEXITCODE -ne 0) { throw "rustup target add failed with exit code $LASTEXITCODE" }
    } else {
        Write-Host "wasm32-unknown-unknown target already installed."
    }
}

if (-not $SkipTools) {
    Step "Installing trunk"
    if (Get-Command trunk -ErrorAction SilentlyContinue) {
        Write-Host "trunk already present: $((Get-Command trunk).Source)"
    } else {
        Write-Host "Installing trunk (cargo install trunk --locked). This compiles it; it takes a while."
        & cargo install trunk --locked
        if ($LASTEXITCODE -ne 0) { throw "cargo install trunk failed with exit code $LASTEXITCODE" }
    }

    if ($Desktop) {
        Step "Installing cargo-tauri"
        if (Get-Command cargo-tauri -ErrorAction SilentlyContinue) {
            Write-Host "cargo-tauri already present: $((Get-Command cargo-tauri).Source)"
        } else {
            Write-Host "Installing cargo-tauri (cargo install tauri-cli --version '^2' --locked)."
            & cargo install tauri-cli --version "^2" --locked
            if ($LASTEXITCODE -ne 0) { throw "cargo install tauri-cli failed with exit code $LASTEXITCODE" }
        }
    }
} else {
    Step "Skipping Rust tool install (-SkipTools)"
}

if (-not $SkipWasmOpt) {
    Step "Fetching wasm-opt for trunk"
    & (Join-Path $scripts "fetch-wasm-opt.ps1") -Force:$Force
    if ($LASTEXITCODE -ne 0) { throw "fetch-wasm-opt.ps1 failed with exit code $LASTEXITCODE" }
} else {
    Step "Skipping wasm-opt (-SkipWasmOpt)"
}

if (-not $SkipLlama) {
    Step "Fetching llama-server"
    & (Join-Path $scripts "fetch-llama-server.ps1") -Cpu:$Cpu -Force:$Force
    if ($LASTEXITCODE -ne 0) { throw "fetch-llama-server.ps1 failed with exit code $LASTEXITCODE" }
} else {
    Step "Skipping llama-server (-SkipLlama)"
}

if (-not $SkipModel) {
    Step "Fetching the model"
    & (Join-Path $scripts "fetch-model.ps1") -Force:$Force
    if ($LASTEXITCODE -ne 0) { throw "fetch-model.ps1 failed with exit code $LASTEXITCODE" }
} else {
    Step "Skipping the model (-SkipModel)"
}

Write-Host ""
Write-Host "Setup complete. Start the app with:" -ForegroundColor Green
Write-Host "  .\scripts\dev.ps1            # browser tab"
Write-Host "  .\scripts\dev.ps1 -Desktop   # desktop window"
Write-Host "  .\scripts\dev.ps1 -Mock      # no model, canned answers"