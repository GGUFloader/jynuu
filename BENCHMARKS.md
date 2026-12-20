# Context benchmarks: Qwen4 35B A3B UD-Q4_K_M

Two tables, one machine. Every number below was measured, not estimated.

## Machine

| | |
|---|---|
| GPU | RTX 4060, 8188 MiB VRAM |
| RAM | 31.7 GiB, 2 × 16 GB DDR5-5600 (~89 GB/s peak) |
| CPU | i5-13400, 10 physical cores (6P + 4E), 16 threads |
| Engine | llama.cpp b12977 (win-cuda-12.4-x64) |
| Model | `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` (32.77 GiB over two shards) |
| Model context | `n_ctx_train = 1048576` (1M) |

The weights are 32.77 GiB and the machine has 31.7 GiB. **The model does not fit
in RAM**, on either path. That is not an accident of this test; it is the
situation the second table describes.

## Method

Shared by both tables, so the only variables are **context** and **KV type**:

```
--load-mode mmap --lazy-mode on -fa on -np 1 --jinja --no-webui
--spec-type draft-mtp --spec-draft-n-max 2
```

- Each row is 3–4 generations of one fixed prompt, started after the model
  reports loaded. The first generation of a fresh load is always slowest (cold
  page cache), so the range reported is the **warm** runs.
- Decode rate is `predicted_per_second` from the engine's own timings.
- **All rows in the two main tables are at position ~30** — one short prompt,
  `cache_prompt: false`. They price what the context *allocation* costs, not what
  a deep-context attention costs. That distinction turned out to matter more than
  expected; see "What the two tables say". The one exception is "CPU-only at
  depth", which prefills 31,201 tokens before measuring.

KV footprint for f16 is **20,480 bytes/token** — `n_head_kv = 2`,
`n_embd_head_k/v = 256`, KV on 10 of 41 layers — plus a fixed 68 MiB recurrent
state. q8_0 and q4_0 are derived from that block size (34 and 18 bytes per 32
elements against f16's 64).

### GPU flags

```
-ngl 99 -t 8 -tb 8 --n-cpu-moe 40
```

- `--moe-cache-mib` is set per row to whatever the card has left after the
  weights and the KV cache; `0` where the KV cache itself consumes the budget.
- `--no-kv-offload` is added only where the row says **RAM**. Without it the
  engine over-commits VRAM and never finishes loading — measured at 200k f16:
  7907 of 8188 MiB used, load never completed.

### CPU-only flags

```
--device none -ngl 0 --no-kv-offload --no-op-offload -t 10 -tb 10
```

- `--n-cpu-moe` and `--moe-cache-mib` are omitted: with `-ngl 0` there is no
  device to keep experts out of and no device to cache them into.
- `-t 10` is the physical core count. The E-cores are slower per core and the
  engine does not distinguish them, so all 10 are used.

## GPU results

| Context | KV type | KV size | KV location | Expert cache | tok/s (warm runs) | Best of column |
|---|---|---|---|---|---|---|
| 4k | f16 | 80 MiB | GPU | 4096 MiB | 36.1 / 38.9 / 38.4 / 40.5 | **40.5** |
| 32k | f16 | 640 MiB | GPU | 2859 MiB | 28.9 / 30.7 / 30.4 | **30.7** |
| 100k | f16 | 1.95 GiB | GPU | 2048 MiB | 17.0 / 23.6 / 24.8 | 24.8 |
| 100k | q8_0 | 1.04 GiB | GPU | 3072 MiB | 25.8 / 30.0 / 28.6 / 30.2 | **30.2** |
| 100k | q4_0 | 0.55 GiB | GPU | 3584 MiB | 24.4 / 21.5 / 26.3 / 29.3 | 29.3 |
| 200k | f16 | 3.91 GiB | GPU | 256 MiB | — load never finished (VRAM exhausted) | — |
| 200k | f16 | 3.91 GiB | RAM | 256 MiB | 3.9 / 4.4 / 4.7 | 4.7 |
| 200k | q8_0 | 2.08 GiB | GPU | 2048 MiB | 20.0 / 24.1 / 24.9 / 26.3 | 26.3 |
| 200k | q4_0 | 1.10 GiB | GPU | 2816 MiB | 24.2 / 29.3 / 28.7 / 27.4 | **29.3** |
| 500k | f16 | 9.77 GiB | RAM | 0 | 2.9 / 3.0 / 3.1 | 3.1 |
| 500k | q8_0 | 5.19 GiB | RAM | 0 | 3.9 / 4.2 / 4.4 | 4.4 |
| 500k | q4_0 | 2.75 GiB | **GPU** | 1280 MiB | 13.6 / 13.9 / 16.1 | **16.1** |
| 1M | f16 | 20.0 GiB | RAM | 0 | 1.46 / 1.47 | 1.47 |
| 1M | q8_0 | 10.6 GiB | RAM | 0 | 2.10 / 2.50 / 2.24 | 2.50 |
| 1M | q4_0 | 5.62 GiB | RAM | 0 | 2.87 / 3.28 / 3.04 | **3.28** |

## CPU-only results

No device at all. Same prompt, same engine build, same 32.77 GiB of weights
paged from the same SSD.

| Context | KV type | KV size | tok/s (warm runs) | Best | GPU best, same config | GPU ÷ CPU |
|---|---|---|---|---|---|---|
| 4k | f16 | 80 MiB | 12.0 / 14.1 / 15.4 | **15.4** | 40.5 | 2.6× |
| 4k | q8_0 | 42 MiB | 15.2 / 15.3 / 14.3 | 15.3 | — | — |
| 4k | q4_0 | 22 MiB | 14.9 / 14.7 / 14.8 | 14.9 | — | — |
| 32k | f16 | 640 MiB | 12.7 / 14.2 / 14.4 | 14.4 | 30.7 | 2.1× |
| 32k | q8_0 | 340 MiB | 15.1 / 15.1 / 15.1 | **15.1** | — | — |
| 32k | q4_0 | 180 MiB | 14.6 / 14.2 / 14.1 | 14.6 | — | — |
| 100k | f16 | 1.95 GiB | 14.8 / 14.7 / 14.8 | 14.8 | 24.8 | 1.7× |
| 100k | q8_0 | 1.04 GiB | 15.2 / 15.2 / 15.3 | **15.3** | 30.2 | 2.0× |
| 100k | q4_0 | 0.55 GiB | 14.8 / 15.0 / 15.0 | 15.0 | 29.3 | 2.0× |
| 200k | f16 | 3.91 GiB | 14.9 / 15.0 / 15.0 | **15.0** | 4.7 | **0.31×** |
| 200k | q8_0 | 2.08 GiB | 14.8 / 14.6 / 14.8 | 14.8 | 26.3 | 1.8× |
| 200k | q4_0 | 1.10 GiB | 15.0 / 14.9 / 14.8 | 15.0 | 29.3 | 2.0× |
| 500k | f16 | 9.77 GiB | 15.4 / 15.4 | **15.4** | 3.1 | **0.20×** |
| 500k | q8_0 | 5.19 GiB | 15.1 / 15.3 | 15.3 | 4.4 | **0.29×** |
| 500k | q4_0 | 2.75 GiB | 16.1 / 16.1 | **16.1** | 16.1 | 1.0× |
| 1M | f16 | 20.0 GiB | 14.6 / 14.8 | 14.8 | 1.47 | **0.10×** |
| 1M | q8_0 | 10.6 GiB | 14.9 / 14.8 | 14.9 | 2.50 | **0.17×** |
| 1M | q4_0 | 5.62 GiB | 14.0 / 15.0 | 15.0 | 3.28 | **0.22×** |

`GPU ÷ CPU` below 1.0 means the CPU-only run was faster. It is below 1.0 in
seven of the fifteen comparable rows.

### CPU-only at depth

The table above decodes from position ~30, where the KV cache is allocated but
never read — so it cannot say whether q8_0 or q4_0 *hurt* on the CPU. This one
can. A 31,201-token prompt is prefilled once, then re-sent with
`cache_prompt: true`, so every measured token is generated with the whole cache
filled and attention reading all of it.

| KV type | Depth | Prefill | tok/s (warm runs) | Median | Depth 0, same type |
|---|---|---|---|---|---|
| f16 | 31,201 | 38.3 tok/s | 12.8 / 14.5 / 14.4 / 15.6 | **14.46** | 15.4 |
| q8_0 | 31,201 | 41.4 tok/s | 12.7 / 14.4 / 14.4 / 14.4 | 14.41 | 15.3 |
| q4_0 | 31,201 | 39.2 tok/s | 12.8 / 14.6 / 14.8 / 14.8 | **14.70** | 14.9 |

Prefill is the expensive half of this test — 13 minutes per KV type at 38–41
tok/s, which is also the honest price of filling a 31k conversation on this CPU.

**Filling the cache changed nothing.** f16 drops 6% from depth 0 to depth 31k
(15.4 → 14.46) and the three types land within 2% of each other. A bandwidth-bound
path would have had to move 36% more bytes per token — 620 MiB of KV on top of
~1.7 GiB of active experts — and so would have lost about a quarter of its speed.
It lost 6%, so the CPU path is **not** bandwidth-saturated — 1.7 GiB in 65 ms is
26 GB/s against an 89 GB/s peak — and the extra KV traffic hides in the headroom.
CPU decode here is bound by per-token overhead and by gathering 8 of 256 experts,
not by bytes moved.

That is the one place the GPU and CPU paths disagree in kind, not just degree:
on the card the KV cache is a bandwidth cost, and on the CPU it is not a cost at
all.

## What the two tables say

**On the CPU, context is free.** 4k to 1M is 15.4 down to 14.8 tok/s — a 4%
difference across a 256× change in context, with 20 GiB of KV cache allocated on
a 31.7 GiB machine. The KV type does not matter either: the best row in each
context is whichever KV type won by noise, and filling 31,201 tokens for real
moved the same three types by 6%, 6% and 1%. Nothing on the CPU path pays for
context, and nothing pays for the precision it is stored in.

**On the card, context is expensive, and not for the reason the first version of
this file claimed.** The earlier text said speed fell because attention reads
`N × 20 KiB` per token, and that grows linearly. At position ~30 no row is
reading anything close to that, and the CPU table proves it: 20 GiB per token
would take 225 ms at DDR5's 89 GB/s peak, and the 1M f16 CPU row takes 67 ms in
total. It is not reading the allocation.

Three probes at a fixed 4k context, run back to back, separate the real causes.
Absolute values here run ~14% above the table's 4k row because this machine
drifts between sessions; only the ratios are meaningful.

| Configuration | tok/s | What changed |
|---|---|---|
| KV on GPU, cache 4096 MiB | 46.3 | baseline |
| KV on GPU, cache 0 | 36.6 | the expert cache is worth **26%** |
| KV in RAM, cache 4096 MiB | 27.3 | the KV location is worth **41%** |
| KV in RAM, cache 0 | 23.9 | both together, **48%** |
| 32k, KV in RAM, cache 2859 MiB | 17.5 | a 640 MiB allocation instead of 80 MiB: another **36%** |

So on the card a larger context costs twice:

1. **It takes VRAM the expert cache needed.** Every MiB of KV is a MiB of
   experts that now comes from RAM. Worth 26% at 4k, and by 500k it is the whole
   budget.
2. **It moves the cache to the compute unit once per token.** With
   `--no-kv-offload` the engine shuttles the allocation over PCIe. The implied
   bandwidth is 30 GB/s at 1M f16 (680 ms for 20 GiB), 30 GB/s at 500k (322 ms
   for 9.77 GiB), 18 GB/s at 200k. Those are PCIe numbers, not DRAM numbers.

Cause 2 is why the big rows collapse and the CPU rows do not. On the CPU the
cache is already where the compute is, so there is no transfer to pay for. On
the card, `--no-kv-offload` turns "free the VRAM" into "stream the cache every
token" — a trap above about 32k. Quantizing the KV is the fix, not offloading it.

**CPU-only wins whenever the experts stop fitting on the card.** The crossover
is where the expert cache reaches zero: at 200k f16 the CPU is 3.2× faster, at
500k f16 it is 5.0× faster, at 1M f16 it is 10.1× faster. A 35B MoE on an 8 GB
card is, past roughly 300k, better off with no GPU at all.

**Below that the card still wins by 1.7–2.6×.** At 4k and 32k the GPU is 2.1–2.6×
ahead, because the ~4 GB of expert cache it can hold is worth more than the
bandwidth the CPU saves. The two paths are never close in the middle.

## Recommended settings for this machine

| Want | Use | Expect |
|---|---|---|
| Fastest, agent history fits | GPU, 32k, f16 | ~30 tok/s |
| Long document, still fast | GPU, 100k, q8_0 | ~30 tok/s |
| Very long document | GPU, 200k, q4_0 | ~29 tok/s |
| 500k | **CPU only**, q4_0 | ~16 tok/s |
| Maximum context (1M) | **CPU only**, q4_0 | ~15 tok/s |
| No usable GPU | CPU, 32k, q8_0 | ~15 tok/s |

On the CPU path the KV type is a RAM decision, not a speed decision: q4_0 at 1M
saves 14.9 GiB and costs 1% of throughput, measured both at position 0 and with
31,201 tokens of real context behind it.

## What the app does not do yet

1. **It cannot request above 256k.** `config::MAX_CONTEXT = 262_144` clamps every
   request, though the model reports 1M. 500k and 1M silently become 256k.
2. **It never sends `-ctk`/`-ctv`.** KV quantization is not selectable, so every
   one of these wins is unreachable through the app.
3. **Its KV constant is 2.4× too high.** `hardware::KV_BYTES_PER_TOKEN = 49_152`
   is a dense-model figure; this model costs 20,480, so `fit_context` narrows
   contexts far more than the machine requires.
4. **It has no RAM fallback.** The planner checks the dense part against VRAM but
   not the chosen KV, so a 200k request produces a plan that over-commits the
   card and the engine never finishes loading.
5. **It always prefers the card.** `plan()` returns a GPU plan whenever one
   exists, but above ~300k the CPU-only plan is 3–10× faster. It needs a floor on
   the expert cache: below it, no offload at all.
6. **Its CPU-only plan disables drafting.** `ExecutionPlan::cpu_only` sets
   `draft_mtp: false`, measured to cost 13% at 4k (15.4 with the MTP head
   against 13.6 without) and 6% at 100k (14.8 against 13.9). The head is in the
   file either way.
