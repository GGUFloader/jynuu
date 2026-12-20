# Downloads a model this build supports.
#
# The app can fetch any of them from its own model menu; this is the script for
# a machine that wants the weights on disk before the app ever starts.
#
# A model can be more than one file: the 35B Qwen is published split in two
# shards, and llama.cpp opens the first one and looks for the rest. Each file
# is written as `.part` and moved into place only when the transfer finished,
# because the app's load gate reads a file's *name* - a truncated `.gguf` would
# look like a model that is ready to run.
#
# Usage:
#   .\scripts\fetch-model.ps1
#   .\scripts\fetch-model.ps1 -Dest D:\models

[CmdletBinding()]
param(
    [ValidateSet("qwen4-35b-a3b")]
    [string]$Model = "qwen4-35b-a3b",
    [string]$Dest = "",
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

# $PSScriptRoot is still empty while PowerShell evaluates param() defaults, so
# the default destination is resolved here, once the script is running.
if (-not $Dest) { $Dest = Join-Path $PSScriptRoot "..\models" }

$qwenRepo = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_M"

# Every file of the model, first shard first, as "url" and "filename" pairs.
$files = @(
    @{ url = "$qwenRepo/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"; name = "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" },
    @{ url = "$qwenRepo/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"; name = "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf" }
)

New-Item -ItemType Directory -Force -Path $Dest | Out-Null

foreach ($file in $files) {
    $target = Join-Path $Dest $file.name
    if ((Test-Path $target) -and -not $Force) {
        $size = (Get-Item $target).Length / 1GB
        Write-Host ("{0} already present ({1:N2} GB). Use -Force to download again." -f $file.name, $size)
        continue
    }

    Write-Host "Downloading $($file.name)"
    Write-Host "  from $($file.url)"
    Write-Host "  to   $target"
    Write-Host ""

    # The `.part` name is what keeps a half-written shard from looking like a
    # model: the gate refuses it, and the next run resumes the same part.
    $part = "$target.part"
    $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($curl) {
        # curl.exe resumes with -C - and shows progress; Invoke-WebRequest cannot resume.
        & $curl.Source -L -C - --fail --retry 3 --retry-delay 5 -o $part $file.url
        if ($LASTEXITCODE -ne 0) { throw "curl failed with exit code $LASTEXITCODE" }
    } else {
        Invoke-WebRequest -Uri $file.url -OutFile $part
    }
    Move-Item -Force -Path $part -Destination $target

    $size = (Get-Item $target).Length / 1GB
    if ($size -lt 0.1) {
        throw ("{0} is only {1:N2} GB, which is not a complete model." -f $file.name, $size)
    }
    Write-Host ("Done: {0} ({1:N2} GB)" -f $target, $size) -ForegroundColor Green
}

Write-Host ""
Write-Host "The app scans .\models at startup, so no path needs to be set."
