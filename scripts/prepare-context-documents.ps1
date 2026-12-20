<#
.SYNOPSIS
  Prepare document files that fill each benchmark context to an exact input
  token count, for use as long-context benchmark prompts.

.DESCRIPTION
  For every (context, input-token) pair below, writes
  documents\context-<context>.txt whose tokenization under the model's own
  tokenizer is exactly <argc>input tokens. The remaining 128 tokens of each
  context are the benchmark's generated tokens.

  Documents are built from source-corpus.txt: its sentences are cycled in
  order until the token count reaches the target, then a short filler
  sentence of verified single-token words closes the exact gap. Every file
  is verified by re-tokenizing it with bin\llama-tokenize.exe; the run
  refuses to finish a file whose count is not exact. A manifest.json with
  counts, byte sizes and SHA-256 hashes is written beside the documents.

  Contexts (total, including 128 generated): 8000, 32000, 64000, 128000,
  200000, 500000. Input tokens: 7872, 31872, 63872, 127872, 199872, 499872.

.EXAMPLE
  .\scripts\prepare-context-documents.ps1
#>
[CmdletBinding()]
param(
    [string]$Model = "models\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
    [string]$SourceCorpus = "benchmarks\long-context\documents\source-corpus.txt",
    [string]$OutDir = "benchmarks\long-context\documents",
    [int]$GenTokens = 128,
    [int[]]$Contexts = @(8000, 32000, 64000, 128000, 200000, 500000)
)

# Continue, not Stop: llama-tokenize writes warnings to stderr, which Stop
# would turn into terminating errors. Exactness is enforced by throws below.
$ErrorActionPreference = 'Continue'
$RepoRoot = (Get-Location).Path
if (-not [System.IO.Path]::IsPathRooted($Model)) { $Model = Join-Path $RepoRoot $Model }
if (-not [System.IO.Path]::IsPathRooted($SourceCorpus)) { $SourceCorpus = Join-Path $RepoRoot $SourceCorpus }
if (-not [System.IO.Path]::IsPathRooted($OutDir)) { $OutDir = Join-Path $RepoRoot $OutDir }
$TokenizerExe = Join-Path $RepoRoot "bin\llama-tokenize.exe"
$TmpFile = Join-Path $OutDir ".tmp-tokenize.txt"

function Get-TokenCountFromFile([string]$Path) {
    $lines = & $TokenizerExe -m $Model -f $Path 2>$null
    return (@($lines | Where-Object { $_ -match '^\s*\d+\s+->' })).Count
}

function Get-TokenCountFromText([string]$Text) {
    [System.IO.File]::WriteAllText($TmpFile, $Text)
    return Get-TokenCountFromFile $TmpFile
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

# Sentence pool from the source corpus (sentences keep their final period).
$sourceText = Get-Content -LiteralPath $SourceCorpus -Raw
$pool = @([regex]::Matches($sourceText, '[^.]+\.') | ForEach-Object { $_.Value.Trim() } | Where-Object { $_.Length -gt 0 })
if ($pool.Count -lt 5) { throw "sentence pool too small: $($pool.Count)" }
$sourceTokens = Get-TokenCountFromFile $SourceCorpus
$avgTokPerSentence = $sourceTokens / $pool.Count
Write-Output "source: $($pool.Count) sentences, $sourceTokens tokens, $([math]::Round($avgTokPerSentence,1)) tok/sentence"

# Verified single-token filler words: each must tokenize to exactly 1 token
# with a leading space, so a filler tail has an exactly known token count.
$fillerWords = @()
foreach ($w in @('river','town','road','market','field','bridge','tower','valley','garden','harbor','forest','meadow','village','castle','window','letter','summer','winter','morning','evening','willow','harvest','council','library')) {
    if ((Get-TokenCountFromText " $w") -eq 1) { $fillerWords += $w }
    if ($fillerWords.Count -ge 12) { break }
}
if ($fillerWords.Count -lt 4) { throw "only $($fillerWords.Count) verified single-token filler words" }
Write-Output "filler words verified: $($fillerWords -join ', ')"

function Make-FillerTail([int]$DeltaTokens) {
    # Exactly $DeltaTokens tokens: (DeltaTokens-1) single-token words + final period,
    # or a single bare word when DeltaTokens is 1.
    if ($DeltaTokens -le 0) { return "" }
    if ($DeltaTokens -eq 1) { return " " + $fillerWords[0] }
    $words = for ($i = 0; $i -lt ($DeltaTokens - 1); $i++) { $fillerWords[$i % $fillerWords.Count] }
    return " " + ($words -join ' ') + "."
}

$manifest = @()
foreach ($ctx in $Contexts) {
    $target = $ctx - $GenTokens
    $outPath = Join-Path $OutDir "context-$ctx.txt"
    Write-Output "[$(Get-Date -Format 'HH:mm:ss')] building context-$ctx.txt target=$target input tokens"

    $k = [int][math]::Ceiling($target / $avgTokPerSentence)
    $tail = ""
    $count = -1
    for ($iter = 0; $iter -lt 100; $iter++) {
        $sentences = for ($i = 0; $i -lt $k; $i++) { $pool[$i % $pool.Count] }
        $text = (($sentences -join ' ') + $tail + "`n")
        [System.IO.File]::WriteAllText($outPath, $text)
        $count = Get-TokenCountFromFile $outPath
        if ($count -eq $target) { break }
        if ($count -gt $target) {
            if ($tail -ne "") {
                # Filler overshot (boundary effect): drop filler and one sentence;
                # the shortfall is re-closed exactly next round.
                $tail = ""
                $k--
            } else {
                $k--
            }
            if ($k -lt 1) { throw "ran out of sentences for ctx=$ctx" }
            continue
        }
        # count < target
        $delta = $target - $count
        if ($delta -gt 2 * $avgTokPerSentence -and $tail -eq "") {
            $k += [int][math]::Floor($delta / $avgTokPerSentence)
            continue
        }
        $tail = Make-FillerTail $delta
    }
    if ($count -ne $target) { throw "context-$ctx.txt: verified count $count != target $target after 100 iterations" }

    $hash = (Get-FileHash -LiteralPath $outPath -Algorithm SHA256).Hash
    $bytes = (Get-Item -LiteralPath $outPath).Length
    $manifest += [ordered]@{
        context_total        = $ctx
        generated_tokens     = $GenTokens
        input_tokens_target  = $target
        input_tokens_verified = $count
        file                 = "context-$ctx.txt"
        bytes                = $bytes
        sha256               = $hash
    }
    Write-Output "[$(Get-Date -Format 'HH:mm:ss')] DONE context-$ctx.txt verified=$count tokens bytes=$bytes sha256=$hash"
}

$manifest | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $OutDir "manifest.json") -Encoding UTF8
Remove-Item -LiteralPath $TmpFile -ErrorAction SilentlyContinue
Write-Output "manifest written: $(Join-Path $OutDir 'manifest.json')"
