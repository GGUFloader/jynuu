# Long-context MoE inference speed benchmark

CPU-only vs GPU+CPU inference speed on one MoE model
(Qwen4 35B A3B, UD-Q4_K_M, two shards, 32.77 GiB), contexts 8K–500K,
128 generated tokens per run. Harness: `scripts/long-context-bench.ps1`.
Exact CPU/GPU split: see `CONFIGURATION.md`. Raw data: `results.json` /
`results.csv`; machine snapshot: `environment.json`; per-run server logs
and memory samples under `logs/`.

## Method (and a correction to an early misunderstanding)

The context is **filled from a document corpus, never generated**. The
prompt is a fixed text ("The history of the town began…", stored in
`environment.json`) tokenized once with `bin\llama-tokenize.exe`; the
resulting 83 token ids are cycled to the exact prompt length
(`context − 128`) and sent to `llama-server` `/completion` as a token-id
array. The model then generates exactly 128 tokens (`ignore_eos=true`,
temperature 0, seed 42). `cache_prompt=false` on every request and each
response's `timings.cache_n` is asserted to be 0, so no prompt-prefix
caching occurs between repetitions. Each cell is one fresh server process
and 3 repetitions; the median is reported. Peak RAM (process working set
and private bytes) and peak VRAM (`nvidia-smi memory.used`, baseline 0)
are sampled every second during every request.

One fresh server per (configuration × context); server arguments are only
`-m -c -ngl -np 1 --host --port` (see `CONFIGURATION.md` for the fixed
`-ngl 8` GPU split). Context labels: 8K = 8,192; 32K = 32,768; 64K =
65,536; 128K = 131,072; 200K = 204,800; 500K = 512,000 tokens, each
including the 128 generated tokens.

## Why the full sweep takes hours (measured arithmetic)

Prefill must run every prompt token through all 40 blocks. Measured prompt
rates are 280–433 tok/s, so a single 128K rep costs ~410–500 s and a single
500K rep would cost ~30–40 min. Six contexts × two configurations × three
reps at those rates is a multi-hour sweep by construction; generating the
filler tokens is not involved at any point. The run was stopped by request
after the 128K CPU cell and 2 of 3 GPU 128K reps (see status below) rather
than continued into the 200K/500K cells.

## Results (medians of 3, except where noted)

| Configuration | Context | Prompt tok/s | Gen tok/s | Peak RAM WS | Peak VRAM | Status |
|---|---|---:|---:|---:|---:|---|
| CPU | 8192 (8K) | 369.28 | 11.87 | 15,893 MiB | 471 MiB | ok |
| GPU + CPU (ngl 8) | 8192 (8K) | 432.97 | 14.76 | 17,241 MiB | 4,695 MiB | ok |
| CPU | 32768 (32K) | 345.10 | 12.08 | 17,678 MiB | 473 MiB | ok |
| GPU + CPU (ngl 8) | 32768 (32K) | 409.84 | 13.74 | 19,067 MiB | 4,817 MiB | ok |
| CPU | 65536 (64K) | 314.41 | 8.43 | 18,740 MiB | 501 MiB | ok |
| GPU + CPU (ngl 8) | 65536 (64K) | 370.27 | 13.01 | 20,342 MiB | 5,005 MiB | ok |
| CPU | 131072 (128K) | 280.42 | 9.53 | 21,510 MiB | 791 MiB | ok |
| GPU + CPU (ngl 8) | 131072 (128K) | 327.38 / 328.88 (2 reps) | 11.86 / 11.82 (2 reps) | — | — | incomplete: 3rd rep aborted when the sweep was stopped; the two completed reps agree closely |
| CPU | 204800 (200K) | — | — | — | — | not run (sweep stopped) |
| GPU + CPU (ngl 8) | 204800 (200K) | — | — | — | — | not run (sweep stopped) |
| CPU | 512000 (500K) | — | — | — | — | not run (sweep stopped) |
| GPU + CPU (ngl 8) | 512000 (500K) | — | — | — | — | not run (sweep stopped) |

Repetition variance is dominated by first-touch mmap page-in of expert
weights: rep 1 is consistently slowest on prompt (e.g. CPU 8K: 153 → 378 →
369 tok/s), reps 2–3 are steady; the median therefore reflects warm-cache
steady state. Generation variance is larger at 64K CPU (7.4 / 8.4 / 11.3
tok/s), so that cell's median carries the widest uncertainty.

## Observations (measured) vs explanations (unmeasured)

Measured:

- GPU+CPU (fixed ngl 8) is faster than CPU-only at every completed context,
  on both prompt (+17% to +32%) and generation (+14% to +54%). No crossover
  occurs through 128K.
- Prompt speed falls slowly with context in both configurations
  (CPU: 369 → 280 tok/s from 8K to 128K; GPU: 433 → ~328 tok/s).
- Generation speed is roughly flat-to-declining (CPU: 11.9 → 9.5 tok/s with
  a noisy 8.4 median at 64K; GPU: 14.8 → ~11.8 tok/s).
- VRAM barely grows with context under ngl 8 (4,695 → 5,005 MiB, 8K→64K)
  while CPU private RAM grows ~27–31 KiB/token — most KV cache lives in RAM
  (see CONFIGURATION.md buffer sizes).

Possible explanations (not measured here): the modest GPU advantage matches
only 7 of 40 blocks plus the output layer being on CUDA (`CONFIGURATION.md`);
the slow prompt decline matches per-token attention cost growing with
context while MoE feed-forward cost per token stays constant; rep-to-rep
generation variance at 64K CPU matches expert page-in/eviction churn as the
working set (18.7 GiB) approaches free RAM. The 200K/500K behaviour —
whether long-context RAM pressure (KV extrapolation: ~5 GiB private at
200K, ~13 GiB at 500K, plus paged weights against 31.7 GiB RAM) erases
either configuration's advantage — remains unmeasured.

## Documents: exact-fill series (decimal contexts)

`documents/` holds one document per context, built by
`scripts/prepare-context-documents.ps1` from `documents/source-corpus.txt`
(30 sentences, 799 tokens, cycled in order plus a verified single-token-word
filler tail). Each file was verified by re-tokenizing it with
`bin\llama-tokenize.exe`; counts below were also re-verified independently
after generation. `documents/manifest.json` carries SHA-256 hashes.

| Context (total) | Input tokens (verified) | File | Bytes |
|---:|---:|---|---:|
| 8000 | 7,872 | `documents/context-8000.txt` | 37,706 |
| 32000 | 31,872 | `documents/context-32000.txt` | 152,713 |
| 64000 | 63,872 | `documents/context-64000.txt` | 305,961 |
| 128000 | 127,872 | `documents/context-128000.txt` | 612,532 |
| 200000 | 199,872 | `documents/context-200000.txt` | 957,416 |
| 500000 | 499,872 | `documents/context-500000.txt` | 2,394,342 |

The harness fills context from these files with `-DocumentsDir
benchmarks\long-context\documents` (token count asserted exact before any
server starts). Smoke-verified end-to-end at 8000 tokens, 1 rep each
(cold page-cache single reps, not comparable to the medians above):
CPU prompt 212.24 tok/s, gen 12.85 tok/s; GPU+CPU prompt 183.14 tok/s,
gen 13.74 tok/s (`results.csv` rows for context 8000). The full
document-fill sweep at these decimal contexts has not been run.
Note: the results table above is the earlier binary-context series
(8192–131072, seed-id fill, stopped before 200K/500K); its rows were
reconstructed from preserved run logs after a harness resume-loader bug
nested the JSON — values are identical to the pre-bug CSV, and rows carry
`reconstructed_from_logs: true` in `results.json`.

## Reproducing

```powershell
.\scripts\prepare-context-documents.ps1                          # rebuild exact-fill documents + manifest
.\scripts\long-context-bench.ps1 -DocumentsDir benchmarks\long-context\documents   # best MoE profile, decimal contexts, resumes
.\scripts\long-context-bench.ps1 -Profile legacy -DocumentsDir benchmarks\long-context\documents   # the original -ngl 0 / -ngl 8 sweep
.\scripts\long-context-bench.ps1 -Profile legacy                  # legacy seed-fill sweep
```

The default profile is now **best** (see `CONFIGURATION.md`): `-ngl 99
--n-cpu-moe 40` with a sized expert cache and the MTP draft on the GPU side,
and a true CPU run (`--device none`) on the other, both with the same KV type
per context. Measured at 8K it is **53.5 tok/s generation against 14.8** for
the legacy `-ngl 8` split, and it exposes that the legacy "cpu" rows were not
CPU-only: `-ngl 0` still offloads host ops to CUDA, which is why their prefill
read 263–320 tok/s against a true CPU run's 50–55. Rows carry `profile`,
`kv_type`, `moe_cache_mib`, `mtp_draft` and `threads`, and resume keys include
them, so best and legacy rows never overwrite each other.
