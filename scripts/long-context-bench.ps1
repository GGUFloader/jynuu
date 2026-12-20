<#
.SYNOPSIS
  Long-context MoE inference speed benchmark: CPU-only vs GPU+CPU on the same
  GGUF, same deterministic token corpus, exact token counts, 128 generated
  tokens per run, median of 3 runs.

.DESCRIPTION
  One fresh llama-server process per (configuration, context).

  Two profiles:

  * `-Profile best` (default) runs each side at its measured best MoE
    configuration, because a benchmark of an MoE that leaves the expert
    placement at a layer split is not a measurement of the machine:

      CPU  -ngl 0 --device none --no-kv-offload --no-op-offload
           -t/-tb CpuThreads, plus the MTP head as its own draft
      GPU  -ngl 99 --n-cpu-moe 40 --moe-cache-mib <all the VRAM left>
           --load-mode mmap --lazy-mode on -t/-tb GpuThreads, plus the MTP head

    The KV cache type is chosen per context (-KvType auto): f16 to 64K, q8_0 at
    128K, q4_0 from 200K up, which is the only type that keeps a 500K KV cache
    on an 8 GiB card. Both sides use the same type at the same context, so the
    comparison is placement, not quantization.

  * `-Profile legacy` reproduces the original sweep: plain `-ngl 0` on the CPU
    side (which is *not* CPU-only - see CONFIGURATION.md) and a fixed `-ngl 8`
    layer split on the GPU side, everything else llama.cpp defaults.

  Prompts are sent to /completion as token-id arrays, so the prompt token
  count is exact by construction: prompt_tokens = context - 128. The ids are
  the Qwen tokenizer's output for the fixed seed text below (obtained with
  bin\llama-tokenize.exe), cycled to length. cache_prompt=false on every
  request, and each response's timings.cache_n is checked to be 0, so no
  prompt-prefix caching happens between runs.

  With -DocumentsDir <dir>, each context is instead filled from
  <dir>\context-<ctx>.txt (documents built to exact input-token counts by
  scripts\prepare-context-documents.ps1: 7872/31872/63872/127872/199872/
  499872 for contexts 8000/32000/64000/128000/200000/500000). The document
  is tokenized with the model's tokenizer and the count asserted exact
  before any server starts.

  GPU+CPU in the legacy profile uses ONE fixed -ngl for every context (default
  8, selected once from a probe load: 4655 MiB of 8188 MiB VRAM at 8K, leaving
  headroom for KV growth). The best profile sizes the expert cache instead.

  Peak RAM (process working set and private bytes) and peak VRAM
  (nvidia-smi memory.used) are sampled every second for the whole server
  lifetime, including all repetitions.

  Results are saved after every (configuration, context) unit, so an
  interrupted run resumes where it stopped: already-recorded units are
  skipped unless -Force is given. Resume keys carry the profile, the KV type
  and whether the MTP draft was on, so a best-profile row never overwrites a
  legacy row and vice versa.

.EXAMPLE
  .\scripts\long-context-bench.ps1
  .\scripts\long-context-bench.ps1 -Contexts 8000 -Configs gpu -Reps 2
  .\scripts\long-context-bench.ps1 -Profile legacy -Contexts 8192,32768
#>
[CmdletBinding()]
param(
    [int[]]$Contexts = @(8000, 32000, 64000, 128000, 200000, 500000),
    [ValidateSet('cpu', 'gpu')][string[]]$Configs = @('cpu', 'gpu'),
    [int]$Reps = 3,
    [int]$GenTokens = 128,
    # 'best' = measured best MoE placement per side; 'legacy' = the original
    # sweep (-ngl 0 / fixed -ngl 8, llama.cpp defaults everywhere else).
    [ValidateSet('best', 'legacy')][string]$Profile = 'best',
    # Threads for each side. 10 physical cores for a true CPU run, 8 for the
    # split run: -t 10 measured 24.5 / 31.9 / 27.5 tok/s against 8's 36-40.
    [int]$CpuThreads = 10,
    [int]$GpuThreads = 8,
    # 'auto' picks f16 to 64K, q8_0 at 128K, q4_0 from 200K up. An explicit
    # value (f16 / q8_0 / q4_0) is used at every context instead.
    [string]$KvType = 'auto',
    # The largest expert cache worth asking for; the real figure is what the
    # VRAM left after the dense tensors, the MTP draft and the KV cache allows.
    [int]$MoeCacheCapMiB = 4096,
    # The card the cache is sized against, and what must stay free on it.
    [int]$VramTotalMiB = 8188,
    [int]$VramHeadroomMiB = 512,
    # The MTP head as its own draft is part of the best configuration (37.9 ->
    # 53.5 tok/s at 8K on the GPU side, 13.0 -> 17.0 on the CPU side). -NoMtp
    # turns it off for both sides.
    [switch]$NoMtp,
    [int]$GpuLayers = 8,
    [int]$Port = 18731,
    [string]$OutDir = "benchmarks\long-context",
    [string]$Model = "models\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
    # When set, each context is filled from documents\context-<ctx>.txt
    # (built by scripts\prepare-context-documents.ps1) instead of the seed ids.
    [string]$DocumentsDir = "",
    # Legacy profile only: when set, the GPU configuration uses -ngl 0 plus this
    # tensor override (e.g. 'blk\.[0-9]+\.attn_.*=CUDA0' keeps attention weights
    # on the GPU and everything else in CPU RAM) instead of -ngl $GpuLayers.
    [string]$GpuOverride = "",
    [int]$LoadTimeoutSec = 900,
    [int]$RequestTimeoutSec = 21600,
    [switch]$Force
)

$ErrorActionPreference = 'Continue'
# Start-Process refuses to run when the environment holds both HTTPS_PROXY and
# https_proxy ("Item has already been added. Key in dictionary"). Windows
# treats them as the same variable; the dictionary Start-Process builds does
# not. Drop the lowercase duplicates rather than fail the sweep.
foreach ($pair in @(@('HTTPS_PROXY', 'https_proxy'), @('HTTP_PROXY', 'http_proxy'))) {
    if ((Test-Path "Env:$($pair[0])") -and (Test-Path "Env:$($pair[1])")) {
        Remove-Item "Env:$($pair[1])" -ErrorAction SilentlyContinue
    }
}
$RepoRoot = (Get-Location).Path
if (-not [System.IO.Path]::IsPathRooted($OutDir)) { $OutDir = Join-Path $RepoRoot $OutDir }
if (-not [System.IO.Path]::IsPathRooted($Model)) { $Model = Join-Path $RepoRoot $Model }
$ServerExe = Join-Path $RepoRoot "bin\llama-server.exe"
$ResultsJson = Join-Path $OutDir "results.json"
$ResultsCsv = Join-Path $OutDir "results.csv"
$EnvJson = Join-Path $OutDir "environment.json"
$LogDir = Join-Path $OutDir "logs"
$ReqDir = Join-Path $OutDir "requests"

# Fixed corpus: token ids for the seed text below, produced by
# bin\llama-tokenize.exe -m <model> -p $CorpusText (83 tokens).
$CorpusText = "The history of the town began many years ago when traders first settled beside the river. Markets were held every week, farmers brought grain and wool, and craftsmen opened workshops along the narrow streets. Over time a council was formed, roads were paved, and a library was built so that children could read books and learn their letters. Visitors still say the old bell tower can be heard across the valley on quiet evenings."
$SeedIds = @(760,3712,314,279,6092,5820,1599,1578,3998,948,33442,1118,21681,28428,279,14367,13,45245,998,5467,1396,1936,11,19719,6895,23177,321,37260,11,321,62589,268,8660,33681,3055,279,14590,13959,13,5875,854,264,14403,557,13717,11,18660,998,60466,11,321,264,6522,557,5617,748,421,2748,1362,1301,6265,321,3827,836,11592,13,66511,1990,1910,279,2235,27491,20618,628,381,6408,3808,279,32469,383,11012,56848,13)

function Get-VramUsedMiB {
    try {
        $v = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null
        if ($v) { return [int]($v | Select-Object -First 1) }
    } catch { }
    return $null
}

function Get-FreeRamMiB {
    $os = Get-CimInstance Win32_OperatingSystem
    return [math]::Round($os.FreePhysicalMemory / 1024)
}

function Get-Median([double[]]$Values) {
    if (-not $Values -or $Values.Count -eq 0) { return $null }
    $s = @($Values | Sort-Object)
    $mid = [int]([math]::Floor($s.Count / 2))
    if ($s.Count % 2 -eq 1) { return $s[$mid] }
    return ($s[$mid - 1] + $s[$mid]) / 2.0
}

# ---- MoE sizing, measured on this machine and model ---------------------------

# KV cache bytes per token at f16, read from llama.cpp's own load log:
# 640 MiB at 32k = 20,480 bytes/token (n_head_kv = 2, head dim 256, KV on 10 of
# 41 layers - this is a hybrid attention/SSM model), plus a fixed 68 MiB of
# recurrent state. Quantized types are charged their real block overhead rather
# than the ideal ratio, so the cache is never sized past what the card holds.
$KV_BYTES_PER_TOKEN_F16 = 20480
$KV_FIXED_MIB = 68
$KV_TYPE_FACTOR = @{ 'f16' = 1.0; 'q8_0' = 0.53; 'q4_0' = 0.28 }

# What sits on the card whatever the context: the dense tensors every token
# touches (attention 1242 + other 1503 + MTP head 8 MiB) plus blk.40's experts,
# which `--n-cpu-moe 40` deliberately leaves there because every draft needs
# them. Measured: 7205 MiB after load at 8K with a 4096 MiB cache and no draft
# = 2881 MiB of fixed tensors, and the MTP draft context adds ~686 MiB.
$GPU_FIXED_MIB = 2881
$GPU_MTP_MIB = 686

# The KV cache type a context should use when -KvType auto is in force.
# Measured (warm best): f16 at 8K costs 2.5 tok/s against q8_0, so it stays to
# 64K; q8_0 wins at 100K-128K (30.2 against 24.8) because it returns ~1 GiB to
# the expert cache; q4_0 wins from 200K (29.3 against 4.7) and is the only type
# that keeps a 500K KV cache on an 8 GiB card at all (16.1 against 3.1 tok/s
# with the cache in RAM).
function Get-KvType([int]$Ctx, [string]$Requested) {
    if ($Requested -and $Requested -ne 'auto') { return $Requested }
    if ($Ctx -ge 200000) { return 'q4_0' }
    if ($Ctx -ge 100000) { return 'q8_0' }
    return 'f16'
}

function Get-KvMiB([int]$Ctx, [string]$KvType) {
    $factor = $KV_TYPE_FACTOR[$KvType]; if (-not $factor) { $factor = 1.0 }
    return [math]::Ceiling(($Ctx * $KV_BYTES_PER_TOKEN_F16 * $factor) / 1MB) + $KV_FIXED_MIB
}

# The expert cache: whatever VRAM is left after the fixed tensors, the draft
# context and the KV cache of this context, capped, and rounded down to a whole
# 128 MiB so the number in the log is the number that was asked for.
function Get-MoeCacheMiB([int]$Ctx, [string]$KvType, [bool]$Mtp) {
    $usable = $VramTotalMiB - $VramHeadroomMiB - $GPU_FIXED_MIB - $GPU_MTP_MIB - (Get-KvMiB $Ctx $KvType)
    $cache = [math]::Min($usable, $MoeCacheCapMiB)
    if ($cache -le 0) { return 0 }
    return [int]([math]::Floor($cache / 128) * 128)
}

# The server arguments for one (profile, configuration, context) cell.
function Get-ServerArgs {
    param([string]$Config, [int]$Ctx, [string]$KvType, [bool]$Mtp, [int]$CacheMiB, [string]$Override)
    # Not `$args`: that is an automatic variable and a function parameter of
    # that name silently shadows it.
    $serverArgs = @('-m', $Model, '-c', "$Ctx", '-np', '1', '--port', "$Port", '--host', '127.0.0.1')
    if ($Profile -eq 'legacy') {
        $ngl = if ($Config -eq 'gpu' -and $Override -eq "") { $GpuLayers } else { 0 }
        $serverArgs += @('-ngl', "$ngl")
        if ($Override -ne "") { $serverArgs += @('-ot', $Override) }
        return $serverArgs
    }
    if ($Config -eq 'cpu') {
        # A true CPU run: no device at all, KV in RAM, host ops on the host.
        # Plain `-ngl 0` is *not* this - it still initialises CUDA and offloads
        # host ops to the card, which measured 263 tok/s prefill against 55.
        $serverArgs += @('-ngl', '0', '--device', 'none', '--no-kv-offload', '--no-op-offload')
        $serverArgs += @('-t', "$CpuThreads", '-tb', "$CpuThreads")
    } else {
        # Every layer's weights to the card except the routed experts, which
        # stay in RAM and are cached on the card as they are touched.
        $serverArgs += @('-ngl', '99', '--n-cpu-moe', '40')
        if ($CacheMiB -gt 0) { $serverArgs += @('--moe-cache-mib', "$CacheMiB") }
        $serverArgs += @('--load-mode', 'mmap', '--lazy-mode', 'on')
        $serverArgs += @('-t', "$GpuThreads", '-tb', "$GpuThreads")
    }
    if ($KvType -and $KvType -ne 'f16') { $serverArgs += @('-ctk', $KvType, '-ctv', $KvType) }
    if ($Mtp) { $serverArgs += @('--spec-type', 'draft-mtp', '--spec-draft-n-max', '2') }
    return $serverArgs
}

function Save-Results {
    param($All)
    $All | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $ResultsJson -Encoding UTF8
    $rows = foreach ($r in $All) {
        [pscustomobject]@{
            profile            = $r.profile
            configuration      = $r.config
            gpu_override       = $r.gpu_override
            context            = $r.context
            prompt_tokens      = $r.prompt_tokens
            gen_tokens         = $r.gen_tokens
            kv_type            = $r.kv_type
            moe_cache_mib      = $r.moe_cache_mib
            mtp_draft          = $r.mtp
            threads            = $r.threads
            median_prompt_tps  = $r.median_prompt_tps
            median_gen_tps     = $r.median_gen_tps
            peak_ram_ws_mib    = $r.peak_ram_workingset_mib
            peak_ram_priv_mib  = $r.peak_ram_private_mib
            peak_vram_mib      = $r.peak_vram_mib
            status             = $r.status
            error              = if ($r.error -and $r.error.Length -gt 600) { $r.error.Substring(0, 600) } else { $r.error }
        }
    }
    $rows | Export-Csv -LiteralPath $ResultsCsv -NoTypeInformation -Encoding UTF8
}

function Write-Environment {
    $cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
    $cs = Get-CimInstance Win32_ComputerSystem
    $gpuLine = & nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>$null | Select-Object -First 1
    $ver = (& cmd.exe /c "`"$ServerExe`" --version 2>&1" | Select-Object -First 1).Trim()
    $envObj = [ordered]@{
        captured_at       = (Get-Date).ToString('o')
        cpu               = $cpu.Name.Trim()
        physical_cores    = $cpu.NumberOfCores
        logical_processors = $cpu.NumberOfLogicalProcessors
        ram_total_mib     = [math]::Round($cs.TotalPhysicalMemory / 1MB)
        gpu_csv           = $gpuLine
        llama_version     = $ver
        model             = $Model
        gpu_layers_fixed  = $GpuLayers
        profile           = $Profile
        kv_type           = $KvType
        cpu_threads       = $CpuThreads
        gpu_threads       = $GpuThreads
        moe_cache_cap_mib = $MoeCacheCapMiB
        vram_total_mib    = $VramTotalMiB
        vram_headroom_mib = $VramHeadroomMiB
        mtp_draft         = (-not $NoMtp)
        gen_tokens        = $GenTokens
        reps              = $Reps
        corpus_text       = $CorpusText
        corpus_seed_ids   = $SeedIds
        contexts          = $Contexts
        note              = "best profile: CPU = -ngl 0 --device none --no-kv-offload --no-op-offload -t/-tb CpuThreads; GPU = -ngl 99 --n-cpu-moe 40 --moe-cache-mib <sized> --load-mode mmap --lazy-mode on -t/-tb GpuThreads; -ctk/-ctv per context (f16 to 64K, q8_0 at 128K, q4_0 from 200K); MTP draft on unless -NoMtp. legacy profile: -ngl 0 / -ngl GpuLayers with llama.cpp defaults. No rope/yarn flags."
    }
    $envObj | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $EnvJson -Encoding UTF8
}

function Stop-ServerTree([int]$ServerPid) {
    if ($ServerPid -le 0) { return }
    & taskkill /PID $ServerPid /T /F 2>$null | Out-Null
    for ($i = 0; $i -lt 30; $i++) {
        if (-not (Get-Process -Id $ServerPid -ErrorAction SilentlyContinue)) { break }
        Start-Sleep -Seconds 1
    }
}

New-Item -ItemType Directory -Force -Path $OutDir, $LogDir, $ReqDir | Out-Null

# Load existing results for resume.
$allResults = @()
# Always load existing results (even with -Force): -Force re-runs cells and
# replaces their rows, it must never discard other cells' measurements.
if (Test-Path -LiteralPath $ResultsJson) {
    try {
        # Pipeline the parsed array so its elements unroll into $allResults;
        # @(... | ConvertFrom-Json) would keep the whole array as one element.
        $parsed = Get-Content -LiteralPath $ResultsJson -Raw | ConvertFrom-Json
        $allResults = @($parsed | ForEach-Object { $_ })
        # Repair one level of nesting from the pre-fix loader, if present.
        if ($allResults.Count -eq 1 -and $allResults[0] -is [System.Array]) {
            $allResults = @($allResults[0] | ForEach-Object { $_ })
        }
    } catch { $allResults = @() }
}
function Get-ResultKey($Row) {
    # Rows written before the best profile existed carry no profile, KV type or
    # draft flag; they are the legacy sweep and must keep their own keys.
    $rowProfile = if ($Row.profile) { $Row.profile } else { 'legacy' }
    $rowKv = if ($Row.kv_type) { $Row.kv_type } else { '' }
    $rowMtp = if ($Row.mtp) { 'mtp' } else { 'nomtp' }
    if ($Row.gpu_override) { return "$rowProfile|$($Row.config)|$($Row.context)|ot=$($Row.gpu_override)" }
    return "$rowProfile|$($Row.config)|$($Row.context)|ngl=$($Row.ngl)|kv=$rowKv|$rowMtp"
}
$doneKeys = @{}
foreach ($r in $allResults) {
    if (-not $r) { continue }
    # A row counts as done only at the requested repetition count (a 1-rep
    # smoke row must not satisfy a 3-rep sweep), or when it recorded a
    # terminal failure status.
    $repCount = @($r.reps).Count
    if ($repCount -ge $Reps -or $r.status -ne 'ok') { $doneKeys[(Get-ResultKey $r)] = $true }
}

if (-not (Test-Path -LiteralPath $EnvJson) -or $Force) { Write-Environment }

Write-Output "[$(Get-Date -Format 'HH:mm:ss')] long-context bench: profile=$Profile contexts=$($Contexts -join ',') configs=$($Configs -join ',') reps=$Reps gen=$GenTokens kv=$KvType mtp=$(-not $NoMtp)"

foreach ($config in $Configs) {
    # A tensor override is a legacy-profile experiment only; the best profile
    # decides placement itself.
    $useOverride = ($Profile -eq 'legacy' -and $config -eq 'gpu' -and $GpuOverride -ne "")
    $ngl = if ($Profile -eq 'legacy' -and $config -eq 'gpu' -and -not $useOverride) { $GpuLayers } elseif ($Profile -eq 'best' -and $config -eq 'gpu') { 99 } else { 0 }
    $gpuOverrideForConfig = if ($useOverride) { $GpuOverride } else { $null }
    foreach ($ctx in $Contexts) {
        $cellKv = if ($Profile -eq 'best') { Get-KvType $ctx $KvType } else { '' }
        $cellMtp = ($Profile -eq 'best' -and -not $NoMtp)
        $cellCache = if ($Profile -eq 'best' -and $config -eq 'gpu') { Get-MoeCacheMiB $ctx $cellKv $cellMtp } else { 0 }
        $cellThreads = if ($config -eq 'cpu') { $CpuThreads } else { $GpuThreads }
        if ($Profile -eq 'legacy') { $cellThreads = 0 }
        $key = if ($useOverride) {
            "$Profile|$config|$ctx|ot=$GpuOverride"
        } else {
            "$Profile|$config|$ctx|ngl=$ngl|kv=$cellKv|$(if ($cellMtp) { 'mtp' } else { 'nomtp' })"
        }
        if ($doneKeys.ContainsKey($key) -and -not $Force) {
            Write-Output "[$(Get-Date -Format 'HH:mm:ss')] SKIP $config ctx=$ctx (already recorded)"
            continue
        }
        $promptTokens = $ctx - $GenTokens
        if ($promptTokens -le 0) { Write-Output "ctx $ctx too small for $GenTokens gen tokens; skipping"; continue }

        # Request body for this context (built once, reused for every rep/config).
        # Prompt ids come from the document file when -DocumentsDir is set
        # (tokenized with the model's own tokenizer, count asserted exact),
        # otherwise from the fixed seed ids cycled to length.
        $bodyPath = Join-Path $ReqDir "prompt_$ctx.json"
        if ($DocumentsDir -ne "") {
            $bodyPath = Join-Path $ReqDir "prompt-doc_$ctx.json"
            if (-not (Test-Path -LiteralPath $bodyPath)) {
                $docPath = Join-Path $DocumentsDir "context-$ctx.txt"
                if (-not (Test-Path -LiteralPath $docPath)) { throw "document not found: $docPath (run scripts\prepare-context-documents.ps1)" }
                $tokExe = Join-Path $RepoRoot "bin\llama-tokenize.exe"
                $docIds = @(& $tokExe -m $Model -f $docPath 2>$null | ForEach-Object { if ($_ -match '^\s*(\d+)\s+->') { $matches[1] } })
                if ($docIds.Count -ne $promptTokens) { throw "document $docPath tokenized to $($docIds.Count) tokens, expected exactly $promptTokens" }
                $sb = [System.Text.StringBuilder]::new()
                [void]$sb.Append('{"prompt":[')
                [void]$sb.Append(($docIds -join ','))
                [void]$sb.Append("],`"n_predict`":$GenTokens,`"cache_prompt`":false,`"temperature`":0,`"seed`":42,`"ignore_eos`":true}")
                [System.IO.File]::WriteAllText($bodyPath, $sb.ToString())
                Write-Output "[$(Get-Date -Format 'HH:mm:ss')] document fill ctx=$ctx tokens=$($docIds.Count) file=$docPath"
            }
        } elseif (-not (Test-Path -LiteralPath $bodyPath)) {
            $sb = [System.Text.StringBuilder]::new()
            [void]$sb.Append('{"prompt":[')
            $parts = New-Object string[] $promptTokens
            for ($i = 0; $i -lt $promptTokens; $i++) { $parts[$i] = [string]$SeedIds[$i % $SeedIds.Count] }
            [void]$sb.Append(($parts -join ','))
            [void]$sb.Append("],`"n_predict`":$GenTokens,`"cache_prompt`":false,`"temperature`":0,`"seed`":42,`"ignore_eos`":true}")
            [System.IO.File]::WriteAllText($bodyPath, $sb.ToString())
        }

        $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
        $outLog = Join-Path $LogDir "server-$config-$ctx-$stamp.out.log"
        $errLog = Join-Path $LogDir "server-$config-$ctx-$stamp.err.log"
        $startArgs = Get-ServerArgs -Config $config -Ctx $ctx -KvType $cellKv -Mtp $cellMtp -CacheMiB $cellCache -Override $(if ($useOverride) { $GpuOverride } else { "" })

        $result = [ordered]@{
            profile = $Profile
            config = $config; ngl = $ngl; gpu_override = $gpuOverrideForConfig; context = $ctx
            kv_type = $cellKv; moe_cache_mib = $cellCache; mtp = $cellMtp; threads = $cellThreads
            prompt_tokens = $promptTokens; gen_tokens = $GenTokens
            status = 'ok'; error = $null
            reps = @()
            median_prompt_tps = $null; median_gen_tps = $null
            peak_ram_workingset_mib = $null; peak_ram_private_mib = $null
            peak_vram_mib = $null; vram_baseline_mib = $null
            free_ram_at_start_mib = Get-FreeRamMiB
            started_at = (Get-Date).ToString('o'); finished_at = $null
            server_log = $errLog
            command = "llama-server $($startArgs -join ' ')"
        }

        $result.vram_baseline_mib = Get-VramUsedMiB
        Write-Output "[$(Get-Date -Format 'HH:mm:ss')] START $config ngl=$ngl ctx=$ctx prompt=$promptTokens kv=$cellKv cache=${cellCache}MiB mtp=$cellMtp threads=$cellThreads freeRAM=$($result.free_ram_at_start_mib)MiB vramBase=$($result.vram_baseline_mib)MiB"

        $proc = Start-Process -FilePath $ServerExe -ArgumentList $startArgs -RedirectStandardOutput $outLog -RedirectStandardError $errLog -NoNewWindow -PassThru
        $serverPid = $proc.Id

        # Poll /health until loaded, process exit, or timeout.
        $healthy = $false
        $deadline = (Get-Date).AddSeconds($LoadTimeoutSec)
        while ((Get-Date) -lt $deadline) {
            if ($proc.HasExited) { break }
            try {
                $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 10
                if ($h.status -eq 'ok') { $healthy = $true; break }
            } catch { }
            Start-Sleep -Seconds 2
        }

        if (-not $healthy) {
            $tail = (Get-Content -LiteralPath $errLog -Tail 15 -ErrorAction SilentlyContinue) -join "`n"
            $result.status = 'load-failed'
            $result.error = "server did not become healthy within ${LoadTimeoutSec}s (exited=$($proc.HasExited)). Log tail: $tail"
            Write-Output "[$(Get-Date -Format 'HH:mm:ss')] LOAD-FAILED $config ctx=$ctx"
            Stop-ServerTree $serverPid
            $result.finished_at = (Get-Date).ToString('o')
            $allResults = @($allResults | Where-Object { $_ -and (Get-ResultKey $_) -ne $key })
            $allResults += [pscustomobject]$result
            Save-Results $allResults
            continue
        }
        Write-Output "[$(Get-Date -Format 'HH:mm:ss')] healthy $config ctx=$ctx pid=$serverPid"

        # Memory sampling happens in this thread while each curl request runs:
        # start curl, then poll server-process WS/private + device VRAM (1s).
        $samplePath = Join-Path $LogDir "samples-$config-$ctx-$stamp.csv"
        $sampleLines = New-Object System.Collections.Generic.List[string]
        $sampleLines.Add("ts,ws_mib,priv_mib,vram_mib")
        $peakWs = 0; $peakPriv = 0; $peakVram = 0
        function Sample-Now {
            $p = Get-Process -Id $serverPid -ErrorAction SilentlyContinue
            if (-not $p) { return }
            $v = Get-VramUsedMiB
            $ws = [math]::Round($p.WorkingSet64 / 1MB); $priv = [math]::Round($p.PrivateMemorySize64 / 1MB)
            if ($ws -gt $script:peakWs) { $script:peakWs = $ws }
            if ($priv -gt $script:peakPriv) { $script:peakPriv = $priv }
            if ($v -ne $null -and $v -gt $script:peakVram) { $script:peakVram = $v }
            $ts = [DateTimeOffset]::Now.ToUnixTimeSeconds()
            $sampleLines.Add("$ts,$ws,$priv,$v")
        }

        $repResults = @()
        $failed = $false
        for ($rep = 1; $rep -le $Reps; $rep++) {
            $respPath = Join-Path $LogDir "resp-$config-$ctx-$stamp-rep$rep.json"
            $codePath = Join-Path $LogDir "resp-$config-$ctx-$stamp-rep$rep.code"
            $curlArgs = @('-s', '-o', $respPath, '-w', '%{http_code}', '--max-time', "$RequestTimeoutSec", '-H', '"Content-Type: application/json"', '-d', "@$bodyPath", "http://127.0.0.1:$Port/completion")
            $sw = [System.Diagnostics.Stopwatch]::StartNew()
            Sample-Now
            $curl = Start-Process -FilePath "curl.exe" -ArgumentList $curlArgs -RedirectStandardOutput $codePath -NoNewWindow -PassThru
            while (-not $curl.HasExited) { Sample-Now; Start-Sleep -Seconds 1 }
            $curl.Refresh()
            $curlExit = $curl.ExitCode
            $httpCode = (Get-Content -LiteralPath $codePath -Raw -ErrorAction SilentlyContinue).Trim()
            $sw.Stop()
            $wall = [math]::Round($sw.Elapsed.TotalSeconds, 2)
            if (($null -ne $curlExit -and $curlExit -ne 0) -or $httpCode -ne '200') {
                $result.status = 'request-failed'
                $result.error = "rep $rep curl exit=$curlExit http=$httpCode wall=${wall}s"
                $failed = $true
                Write-Output "[$(Get-Date -Format 'HH:mm:ss')] REP-FAILED $config ctx=$ctx rep=$rep curl=$curlExit http=$httpCode wall=${wall}s"
                break
            }
            $resp = Get-Content -LiteralPath $respPath -Raw | ConvertFrom-Json
            $t = $resp.timings
            $repObj = [ordered]@{
                rep = $rep; wall_s = $wall
                prompt_n = $t.prompt_n; cache_n = $t.cache_n
                prompt_ms = $t.prompt_ms; prompt_per_second = $t.prompt_per_second
                predicted_n = $t.predicted_n; predicted_ms = $t.predicted_ms
                predicted_per_second = $t.predicted_per_second
                # Empty on a run without the MTP draft. Recorded because the
                # draft's gain depends on the text: this corpus cycles, so
                # acceptance here is far above what prose would give.
                draft_n = $t.draft_n; draft_n_accepted = $t.draft_n_accepted
            }
            if ($t.prompt_n -ne $promptTokens -or $t.predicted_n -ne $GenTokens -or $t.cache_n -ne 0) {
                $result.status = 'invalid'
                $result.error = "rep $rep timings mismatch: prompt_n=$($t.prompt_n) expected=$promptTokens predicted_n=$($t.predicted_n) cache_n=$($t.cache_n)"
                $failed = $true
                Write-Output "[$(Get-Date -Format 'HH:mm:ss')] REP-INVALID $config ctx=$ctx rep=$rep $($result.error)"
                break
            }
            $repResults += [pscustomobject]$repObj
            $draftNote = if ($t.draft_n) { " draft=$($t.draft_n_accepted)/$($t.draft_n)" } else { "" }
            Write-Output "[$(Get-Date -Format 'HH:mm:ss')] $config ctx=$ctx rep=$rep prompt=$([math]::Round($t.prompt_per_second,2)) tok/s gen=$([math]::Round($t.predicted_per_second,2)) tok/s wall=${wall}s$draftNote"
        }

        # Persist samples and peaks (peaks tracked live in Sample-Now).
        [System.IO.File]::WriteAllLines($samplePath, $sampleLines)
        if ($peakWs -gt 0) { $result.peak_ram_workingset_mib = $peakWs }
        if ($peakPriv -gt 0) { $result.peak_ram_private_mib = $peakPriv }
        if ($peakVram -gt 0) { $result.peak_vram_mib = $peakVram }

        Stop-ServerTree $serverPid

        $result.reps = $repResults
        if (-not $failed -and $repResults.Count -gt 0) {
            $result.median_prompt_tps = [math]::Round((Get-Median ([double[]]($repResults | ForEach-Object { $_.prompt_per_second }))), 3)
            $result.median_gen_tps = [math]::Round((Get-Median ([double[]]($repResults | ForEach-Object { $_.predicted_per_second }))), 3)
        }
        $result.finished_at = (Get-Date).ToString('o')
        $allResults = @($allResults | Where-Object { $_ -and (Get-ResultKey $_) -ne $key })
        $allResults += [pscustomobject]$result
        Save-Results $allResults
        Write-Output "[$(Get-Date -Format 'HH:mm:ss')] DONE $config ctx=$ctx status=$($result.status) prompt_med=$($result.median_prompt_tps) gen_med=$($result.median_gen_tps) peakRAMws=$($result.peak_ram_workingset_mib)MiB peakVRAM=$($result.peak_vram_mib)MiB"
    }
}

Write-Output "[$(Get-Date -Format 'HH:mm:ss')] ALL DONE -> $ResultsJson / $ResultsCsv"
