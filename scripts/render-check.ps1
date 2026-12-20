# Convert every Office file in a folder with LibreOffice and fail if one comes
# out empty.
#
# Package validation proves a file is self-consistent, not that a viewer draws
# it: a duplicated line, a lost style or a broken table all pass validation and
# only show up when the file is opened. This is the smallest honest rendering
# signal a machine can give without Microsoft Office. It is optional on
# purpose - a machine without LibreOffice prints that it skipped and exits 0,
# because a check that cannot run must not look like a failure.
#
#   .\scripts\render-check.ps1 -Path .\agent_workspace
#
# Where soffice lives is not assumed. A LibreOffice that was fetched for this
# check is not on PATH and not in Program Files, so looking only there made the
# check report "skipped" on a machine that had one. -Soffice names it for one
# run; JYNUU_SOFFICE names it for every run.
#
# Python is not involved: this is PowerShell calling soffice, nothing else.

param(
    [string]$Path = ".\agent_workspace",
    [string]$OutDir = "",
    [string]$Soffice = ""
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $Path)) {
    Write-Host "no folder at $Path, so there is nothing to render"
    exit 0
}

# A named path is an instruction, not a hint: if it is wrong, say so rather than
# quietly skipping a check the caller asked for.
#
# The working variable is `$sofficeExe`, not `$soffice`, because PowerShell
# variable names are case-insensitive: `$soffice = $null` would clear the
# `-Soffice` parameter of the same name and the check would skip every time.
$sofficeExe = $null
if ($Soffice) {
    if (-not (Test-Path -LiteralPath $Soffice)) {
        Write-Host "no soffice at $Soffice, as -Soffice said"
        exit 1
    }
    $sofficeExe = $Soffice
}

if (-not $sofficeExe -and $env:JYNUU_SOFFICE) {
    if (Test-Path -LiteralPath $env:JYNUU_SOFFICE) {
        $sofficeExe = $env:JYNUU_SOFFICE
    }
}

if (-not $sofficeExe) {
    $sofficeExe = Get-Command soffice -ErrorAction SilentlyContinue
}
if (-not $sofficeExe) {
    $candidates = @(
        "$env:ProgramFiles\LibreOffice\program\soffice.exe",
        "${env:ProgramFiles(x86)}\LibreOffice\program\soffice.exe"
    )
    $found = $candidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if ($found) { $sofficeExe = $found }
}

if (-not $sofficeExe) {
    Write-Host "no LibreOffice installed, so the render check is skipped"
    exit 0
}

$files = Get-ChildItem -LiteralPath $Path -File -Recurse |
    Where-Object { $_.Extension -in ".docx", ".xlsx", ".pptx" }
if (-not $files) {
    Write-Host "no Office files under $Path"
    exit 0
}

if (-not $OutDir) {
    $OutDir = Join-Path ([System.IO.Path]::GetTempPath()) ("jynuu-render-" + [guid]::NewGuid())
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$failed = 0
foreach ($file in $files) {
    & $sofficeExe --headless --convert-to pdf --outdir $OutDir $file.FullName | Out-Null
    $pdf = Join-Path $OutDir ($file.BaseName + ".pdf")
    if ((Test-Path -LiteralPath $pdf) -and ((Get-Item -LiteralPath $pdf).Length -gt 0)) {
        Write-Host "rendered $($file.Name)"
    } else {
        Write-Host "FAILED to render $($file.Name)"
        $failed++
    }
}

if ($failed -gt 0) {
    Write-Host "$failed of $($files.Count) file(s) did not render"
    exit 1
}
Write-Host "$($files.Count) file(s) rendered to $OutDir"
exit 0
