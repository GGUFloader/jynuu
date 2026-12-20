# Builds the UI and starts the backend, which serves that UI.
#
#   .\scripts\dev.ps1              # release UI, then serve
#   .\scripts\dev.ps1 -Watch       # trunk serve on :5174, backend on :8731
#   .\scripts\dev.ps1 -Mock        # no model, canned answers
#   .\scripts\dev.ps1 -Desktop     # build and run the Tauri window (no Tauri CLI)
#
# In -Watch mode, trunk serves the UI on :5174 for styles and markup work and
# the backend runs on :8731. The UI talks to the origin that served it, so to
# exercise the app end to end build the UI and open the server's own port.

[CmdletBinding()]
param(
    [switch]$Watch,
    [switch]$Mock,
    [switch]$Desktop,
    [int]$Port = 8731
)

$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")
$ui = Join-Path $root "ui"

if (-not (Get-Command trunk -ErrorAction SilentlyContinue)) {
    Write-Host "trunk is not installed. Install it with:" -ForegroundColor Yellow
    Write-Host "  cargo install trunk --locked"
    Write-Host ""
    Write-Host "Without trunk the backend still runs, but it has no UI to serve."
}

# trunk fetches wasm-opt itself on the first release build, under a hard 30 s
# timeout; binaryen's archive is about 104 MB, so on a slow link that download
# always times out and the build stops with the old ui/dist still in place.
# fetch-wasm-opt.ps1 seeds trunk's cache first, and it owns both the path and the
# binaryen version trunk expects — this file does not repeat either, so a trunk
# upgrade is one edit there rather than two that can disagree. It exits in a
# moment when the binary is already cached, so calling it every build is cheap.
function Ensure-WasmOpt {
    if (-not (Get-Command trunk -ErrorAction SilentlyContinue)) { return }
    & (Join-Path $PSScriptRoot "fetch-wasm-opt.ps1")
}

if ($Mock) { $env:JYNUU_MOCK_MODEL = "1" }
$env:JYNUU_PORT = "$Port"

if ($Desktop) {
    Ensure-WasmOpt
    Push-Location $ui
    try { trunk build --release } finally { Pop-Location }
    $uiBuild = $LASTEXITCODE
    if ($uiBuild -ne 0) { exit $uiBuild }
    # trunk leaves an empty `.trunk-lock` in dist and keeps it open. Tauri embeds
    # every file it finds under frontendDist, and that one fails to read with
    # "Access is denied" - an error that names the asset's hash rather than the
    # file, so it reads as a codegen bug instead of a leftover lock.
    Remove-Item (Join-Path $ui "dist\.trunk-lock") -ErrorAction SilentlyContinue
    Push-Location $root
    try { cargo build -p jynuu-desktop } finally { Pop-Location }
    $build = $LASTEXITCODE
    if ($build -ne 0) { exit $build }
    $exe = Join-Path $root "target\debug\jynuu-desktop.exe"
    Push-Location $root
    try { & $exe } finally { Pop-Location }
    exit $LASTEXITCODE
}

if ($Watch) {
    if (-not (Get-Command trunk -ErrorAction SilentlyContinue)) { exit 1 }
    # Backend in the background, UI dev server in front. Ctrl+C stops trunk;
    # the backend is a child of this shell and goes with it.
    $backend = Start-Process -PassThru -NoNewWindow -FilePath "cargo" `
        -ArgumentList @("run", "-p", "jynuu-api") -WorkingDirectory $root
    try {
        Push-Location $ui
        try { trunk serve } finally { Pop-Location }
    } finally {
        if ($backend -and -not $backend.HasExited) { Stop-Process -Id $backend.Id -Force }
    }
    exit 0
}

if (Get-Command trunk -ErrorAction SilentlyContinue) {
    Ensure-WasmOpt
    Push-Location $ui
    try { trunk build --release } finally { Pop-Location }
}

Push-Location $root
try { cargo run -p jynuu-api } finally { Pop-Location }
