# Downloads a stock `llama-server` build that can load the catalogue model.
#
# The model this build ships needs a recent llama.cpp, because its
# architecture and quant types are new. A stock build that is too old loads
# the file without a warning and produces garbage, so this script refuses
# anything older than the minimum.
#
# Usage:
#   .\scripts\fetch-llama-server.ps1                      # latest, CUDA if present
#   .\scripts\fetch-llama-server.ps1 -Version b12000
#   .\scripts\fetch-llama-server.ps1 -Asset "llama-b12000-bin-win-vulkan-x64.zip"
#   .\scripts\fetch-llama-server.ps1 -Cpu                 # no CUDA/Vulkan
#   .\scripts\fetch-llama-server.ps1 -Cuda -Dest .\bin-cuda   # NVIDIA CUDA + cudart
#   .\scripts\fetch-llama-server.ps1 -Vulkan -Dest .\bin-vulkan # AMD/Intel/any GPU
#   .\scripts\fetch-llama-server.ps1 -Rocm -Dest .\bin-rocm   # AMD ROCm/HIP

[CmdletBinding()]
param(
    [string]$Version = "latest",
    [string]$Dest = "",
    [string]$Asset = "",
    [switch]$Cpu,
    [switch]$Cuda,
    [switch]$Vulkan,
    [switch]$Rocm,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$minimumBuild = 12000

$chosenBackend = @($Cpu, $Cuda, $Vulkan, $Rocm) | Where-Object { $_ }
if ($chosenBackend.Count -gt 1) {
    throw "Pick one backend: -Cpu, -Cuda, -Vulkan or -Rocm."
}

# $PSScriptRoot is still empty while PowerShell evaluates param() defaults, so
# the default destination is resolved here, once the script is running.
if (-not $Dest) { $Dest = Join-Path $PSScriptRoot "..\bin" }

function Get-Release([string]$tag) {
    $uri = if ($tag -eq "latest") {
        "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
    } else {
        "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/$tag"
    }
    Invoke-RestMethod -Uri $uri -Headers @{ "User-Agent" = "jynuu-desktop" }
}

function Get-ReleaseFromWeb {
    # The REST API rate-limits anonymous callers per address, and a shared
    # connection exhausts that allowance in a handful of calls. The releases
    # feed and the asset-list fragment are ordinary pages, so they keep
    # answering when the API returns 403. Not every tag ships binaries, so this
    # walks back from the newest tag until one publishes a Windows build.
    $page = "https://github.com/ggml-org/llama.cpp"
    $headers = @{ "User-Agent" = "jynuu-desktop" }
    $feed = (Invoke-WebRequest -Uri "$page/releases.atom" -Headers $headers -UseBasicParsing).Content
    $tags = [regex]::Matches($feed, 'releases/tag/(b\d+)') |
        ForEach-Object { $_.Groups[1].Value } |
        Select-Object -Unique |
        Select-Object -First 8
    foreach ($tag in $tags) {
        if ([int]($tag -replace '\D', '') -lt $minimumBuild) { continue }
        $list = (Invoke-WebRequest -Uri "$page/releases/expanded_assets/$tag" -Headers $headers -UseBasicParsing).Content
        $found = [regex]::Matches($list, 'href="(/ggml-org/llama\.cpp/releases/download/' + $tag + '/([^"]+\.zip))"') |
            ForEach-Object {
                [pscustomobject]@{
                    name = $_.Groups[2].Value
                    browser_download_url = "https://github.com$($_.Groups[1].Value)"
                }
            } |
            Where-Object { $_.name -match '^(llama-.*-bin-win-.*|cudart-llama-bin-win-.*)\.zip$' }
        $main = $found | Where-Object { $_.name -match '^llama-.*-bin-win-.*\.zip$' }
        # A release can be mid-upload: cudart assets appear before the
        # llama-*-bin-win archives, and a tag with only cudart cannot install.
        if ($main) {
            return [pscustomobject]@{ tag_name = $tag; assets = @($found) }
        }
    }
    throw "No llama.cpp release newer than b$minimumBuild publishes Windows builds."
}

$release = $null
try {
    $release = Get-Release $Version
} catch {
    if ($Version -ne "latest") { throw }
    Write-Host "The GitHub API refused the lookup from this address; reading the public release pages instead."
    $release = Get-ReleaseFromWeb
}
if ($Version -eq "latest") {
    $published = $release.assets | Where-Object { $_.name -match '^llama-.*-bin-win-.*\.zip$' }
    if (-not $published) {
        # `/releases/latest` can point at a version tag (v1.2.0) that carries
        # no binaries; the public release pages still list the build tags.
        Write-Host "Release $($release.tag_name) publishes no Windows builds; reading the public release pages instead."
        $release = Get-ReleaseFromWeb
    }
}
Write-Host "Release: $($release.tag_name)"

$build = 0
if ($release.tag_name -match 'b(\d+)') { $build = [int]$Matches[1] }
if ($build -gt 0 -and $build -lt $minimumBuild) {
    throw "llama.cpp $($release.tag_name) is older than b$minimumBuild, the first build this app accepts. Pick a newer tag with -Version."
}

$candidates = $release.assets | Where-Object { $_.name -match '^llama-.*-bin-win-.*\.zip$' }
if (-not $candidates) { throw "No Windows zip asset in $($release.tag_name)." }

$extra = $null
if ($Asset) {
    $chosen = $candidates | Where-Object { $_.name -eq $Asset } | Select-Object -First 1
    if (-not $chosen) {
        throw "Asset '$Asset' is not in $($release.tag_name). Available: $($candidates.name -join ', ')"
    }
} else {
    # Every release lists arm64 builds beside the x64 ones, so the architecture
    # has to be part of the match: an arm64 llama-server.exe here dies with
    # "Exec format error" and the app then has a runtime it cannot start.
    $windowsArch = if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") { "arm64" } else { "x64" }
    $preference = if ($Cpu) {
        @("cpu-$windowsArch", "avx2-$windowsArch")
    } elseif ($Cuda) {
        # CUDA 12.x first: it runs on the widest range of NVIDIA drivers and
        # cards, while 13.x needs a newer driver and drops older GPUs.
        @("cuda-12\.\d+-$windowsArch", "cuda-.*-$windowsArch")
    } elseif ($Vulkan) {
        @("vulkan-$windowsArch")
    } elseif ($Rocm) {
        @("rocm-.*-$windowsArch")
    } else {
        @("cuda-12\.\d+-$windowsArch", "cuda-.*-$windowsArch", "vulkan-$windowsArch", "cpu-$windowsArch", "avx2-$windowsArch")
    }
    $chosen = $null
    foreach ($needle in $preference) {
        # Newest CUDA/ROCm flavour wins when a release publishes several.
        $chosen = $candidates | Where-Object { $_.name -match $needle } |
            Sort-Object -Property @{
                Expression = {
                    $m = [regex]::Match($_.name, '(?:cuda|rocm)-([0-9.]+)-')
                    if ($m.Success) { [version]$m.Groups[1].Value } else { [version]"0.0" }
                }
            } -Descending |
            Select-Object -First 1
        if ($chosen) { break }
    }
    if (-not $chosen) {
        $chosen = $candidates | Where-Object { $_.name -match "-$windowsArch\.zip$" } | Select-Object -First 1
    }
    if (-not $chosen) { throw "$($release.tag_name) has no $windowsArch Windows build. Pick one with -Asset." }

    # The CUDA build dynamically links the CUDA runtime, which ships as a
    # separate cudart package in the same release.
    if ($chosen.name -match '^llama-.*-bin-win-cuda-([0-9.]+)-') {
        $cudaVersion = $Matches[1]
        $needle = "^cudart-llama-bin-win-cuda-$([regex]::Escape($cudaVersion))-$windowsArch\.zip$"
        $extra = $release.assets | Where-Object { $_.name -match $needle } | Select-Object -First 1
        if (-not $extra) {
            Write-Host "Note: $($release.tag_name) has no cudart package for CUDA $cudaVersion; the build needs the CUDA runtime installed." -ForegroundColor Yellow
        }
    }
}

Write-Host "Asset:   $($chosen.name)"
if ($extra) { Write-Host "Runtime: $($extra.name)" }

New-Item -ItemType Directory -Force -Path $Dest | Out-Null
$existing = Join-Path $Dest "llama-server.exe"
if ((Test-Path $existing) -and -not $Force) {
    $versionFile = Join-Path $Dest "llama-build.txt"
    if (Test-Path $versionFile) {
        Write-Host "llama-server.exe already present ($(Get-Content $versionFile)). Use -Force to replace it."
        exit 0
    }
}

$temp = Join-Path ([System.IO.Path]::GetTempPath()) ("llama-" + [guid]::NewGuid().ToString("n") + ".zip")

# Extract one archive into a staging folder, then lift the folder that holds
# the anchor files into the destination. Some archives nest everything one
# folder deep; the cudart package nests its own folder and has no
# llama-server, so its DLLs are the anchor.
function Expand-LlamaArchive([string]$Archive, [string]$Target, [string]$Anchor) {
    $stage = Join-Path ([System.IO.Path]::GetTempPath()) ("llama-x-" + [guid]::NewGuid().ToString("n"))
    New-Item -ItemType Directory -Force -Path $stage | Out-Null
    Expand-Archive -Path $Archive -DestinationPath $stage -Force
    $found = Get-ChildItem -Path $stage -Recurse -Filter $Anchor | Select-Object -First 1
    $dir = if ($found) { $found.Directory.FullName } else { $stage }
    if ($dir -ne (Resolve-Path $Target).Path) {
        Write-Host "Lifting $dir into $Target"
        Get-ChildItem -Path $dir -Force | Move-Item -Destination $Target -Force
    }
    Remove-Item $stage -Recurse -Force
}

function Get-Download([string]$Url, [string]$OutFile) {
    for ($attempt = 1; $attempt -le 3; $attempt++) {
        try {
            Invoke-WebRequest -Uri $Url -OutFile $OutFile
            return
        } catch {
            if ($attempt -eq 3) { throw }
            Write-Host "Download interrupted ($($_.Exception.Message)); retrying ($attempt/3)..."
            Start-Sleep -Seconds 3
        }
    }
}

Write-Host "Downloading $($chosen.name)"
Get-Download $chosen.browser_download_url $temp
Write-Host "Extracting to $Dest"
Expand-LlamaArchive -Archive $temp -Target $Dest -Anchor "llama-server.exe"
Remove-Item $temp -Force

if ($extra) {
    Write-Host "Downloading $($extra.name)"
    Get-Download $extra.browser_download_url $temp
    Write-Host "Extracting to $Dest"
    Expand-LlamaArchive -Archive $temp -Target $Dest -Anchor "cudart*.dll"
    Remove-Item $temp -Force
}

Set-Content -Path (Join-Path $Dest "llama-build.txt") -Value $release.tag_name -NoNewline

if (-not (Test-Path $existing)) {
    throw "llama-server.exe was not found after extracting $($chosen.name)."
}

Write-Host ""
Write-Host "Done: $existing ($($release.tag_name))" -ForegroundColor Green
if ($chosen.name -match 'cuda') {
    Write-Host "Runtime: CUDA (NVIDIA). Point the app at it with -Dest or JYNUU_LLAMA_SERVER."
} elseif ($chosen.name -match 'rocm') {
    Write-Host "Runtime: ROCm/HIP (AMD). Point the app at it with -Dest or JYNUU_LLAMA_SERVER."
} elseif ($chosen.name -match 'vulkan') {
    Write-Host "Runtime: Vulkan (AMD, Intel and NVIDIA GPUs)."
} else {
    Write-Host "Runtime: CPU only."
}
Write-Host "Point the app at it with:"
Write-Host "  `$env:JYNUU_LLAMA_SERVER = `"$existing`""
Write-Host "or put the folder on PATH (the app also looks in .\bin and the variant bin-* folders)."
