# Downloads the `wasm-opt` that trunk wants, into trunk's own tool cache.
#
# trunk downloads wasm-opt itself on the first release build, but it caps that
# download at 30 seconds. Binaryen's Windows archive is ~104 MB, so on a link
# slower than ~3.5 MB/s the build dies with "operation timed out" and leaves the
# previous ui/dist in place. This script fills trunk's cache first, with a
# resumable download and no timeout; trunk then finds the binary and never asks.
#
# Usage:
#   .\scripts\fetch-wasm-opt.ps1
#   .\scripts\fetch-wasm-opt.ps1 -Version version_131
#   .\scripts\fetch-wasm-opt.ps1 -Dest D:\cache\wasm-opt-version_131 -Force

[CmdletBinding()]
param(
    [string]$Version = "version_131",
    [string]$Dest = "",
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

# trunk's cache directory: ProjectDirs("dev", "trunkrs", "trunk") -> cache_dir()
# on Windows, which is %LOCALAPPDATA%\trunkrs\trunk\cache. It looks for
# <cache>\wasm-opt-<version>\bin\wasm-opt.exe and only downloads when that is
# missing. $PSScriptRoot is still empty while param() defaults are evaluated, so
# the default destination is resolved here.
if (-not $Dest) {
    if (-not $env:LOCALAPPDATA) {
        throw "LOCALAPPDATA is not set; pass -Dest to choose where wasm-opt goes."
    }
    $Dest = Join-Path $env:LOCALAPPDATA "trunkrs\trunk\cache\wasm-opt-$Version"
}

$exe = Join-Path $Dest "bin\wasm-opt.exe"

if ((Test-Path $exe) -and -not $Force) {
    $existing = & $exe --version 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "wasm-opt already present: $exe ($existing). Use -Force to replace it."
        exit 0
    }
    Write-Warning "$exe does not run; fetching it again."
}

$url = "https://github.com/WebAssembly/binaryen/releases/download/$Version/binaryen-$Version-x86_64-windows.tar.gz"
$temp = Join-Path ([System.IO.Path]::GetTempPath()) ("binaryen-" + [guid]::NewGuid().ToString("n") + ".tar.gz")

Write-Host "Downloading wasm-opt $Version"
Write-Host "  from $url"
Write-Host "  to   $exe"
Write-Host ""
Write-Host "About 104 MB. This resumes if the connection drops; it has no timeout,"
Write-Host "unlike trunk's own downloader."
Write-Host ""

# curl.exe resumes with -C -; Invoke-WebRequest cannot. The retry flags matter
# more than usual here because the archive comes from a redirecting CDN.
$curl = Get-Command curl.exe -ErrorAction SilentlyContinue
if ($curl) {
    & $curl.Source -L -C - --fail --retry 5 --retry-delay 5 --retry-all-errors -o $temp $url
    if ($LASTEXITCODE -ne 0) { throw "curl failed with exit code $LASTEXITCODE" }
} else {
    Invoke-WebRequest -Uri $url -OutFile $temp
}

$stage = Join-Path ([System.IO.Path]::GetTempPath()) ("binaryen-" + [guid]::NewGuid().ToString("n"))
New-Item -ItemType Directory -Force -Path $stage | Out-Null
try {
    Write-Host ""
    Write-Host "Extracting wasm-opt.exe"
    # Windows 10+ ships bsdtar as %SystemRoot%\System32\tar.exe, which reads
    # .tar.gz without help. It has to be that one: Git for Windows puts a GNU
    # tar on PATH, and given a "C:\..." path it treats the drive letter as a
    # remote host and fails with "Cannot connect to C: resolve failed".
    $tarPath = Join-Path $env:SystemRoot "System32\tar.exe"
    if (-not (Test-Path $tarPath)) {
        throw "$tarPath was not found; bsdtar ships with Windows 10 and later."
    }
    & $tarPath -xzf $temp -C $stage
    if ($LASTEXITCODE -ne 0) { throw "tar failed with exit code $LASTEXITCODE" }

    $found = Get-ChildItem -Path $stage -Recurse -Filter "wasm-opt.exe" | Select-Object -First 1
    if (-not $found) { throw "wasm-opt.exe was not inside binaryen-$Version-x86_64-windows.tar.gz." }

    New-Item -ItemType Directory -Force -Path (Split-Path $exe) | Out-Null
    Copy-Item -Path $found.FullName -Destination $exe -Force
} finally {
    Remove-Item -Path $stage -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item -Path $temp -Force -ErrorAction SilentlyContinue
}

# Say the version out loud: trunk accepts whatever sits at that path, so a
# truncated or wrong-architecture copy would only fail later, inside cargo's
# build, where it is far harder to read.
$check = & $exe --version 2>&1
if ($LASTEXITCODE -ne 0) { throw "$exe does not run: $check" }

Write-Host ""
Write-Host "Done: $exe ($check)" -ForegroundColor Green
Write-Host "trunk now finds it and stops trying to download its own copy."
