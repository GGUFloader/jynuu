# Benchmarks

Every number in this directory was measured on the machine below, with the
engine's own timings, on the model this app ships. Nothing is estimated.

| File | What it answers |
|---|---|
| [01-gpu-context.md](01-gpu-context.md) | How fast does the card decode at 4k → 1M, and what does the KV type buy? |
| [02-cpu-context.md](02-cpu-context.md) | The same sweep with no device at all. |
| [03-cpu-kv-depth.md](03-cpu-kv-depth.md) | Does q8_0 or q4_0 KV *hurt* on a CPU once the cache is actually full? |
| [04-long-context-100k.md](04-long-context-100k.md) | 100,000 real tokens behind the cursor: does the speed hold? |
| [05-gpu-mechanism.md](05-gpu-mechanism.md) | Three probes that separate the expert cache from the KV location. |

`raw/` holds the unedited tables the write-ups are derived from.

## Machine

| | |
|---|---|
| GPU | RTX 4060, 8188 MiB VRAM |
| RAM | 31.7 GiB, 2 × 16 GB DDR5-5600 (~89 GB/s peak) |
| CPU | i5-13400, 10 physical cores (6P + 4E), 16 threads |
| Engine | llama.cpp b12977 (win-cuda-12.4-x64) |
| Model | `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` |
| Weights | 32.76 GiB, 56.38 B params, ~3 B active per token |
| Model context | `n_ctx_train = 1048576` (1M) |
| KV layout | `n_head_kv = 2`, `n_embd_head_k/v = 256`, KV on 10 of 41 layers |

The weights are 32.76 GiB and the machine has 31.7 GiB. **The model does not fit
in RAM**, on either path. That is not an accident of these tests; it is the
situation several of them describe.

## Shared flags

Held constant so the only variables are **context** and **KV type**:

```
--load-mode mmap --lazy-mode on -fa on -np 1 --jinja --no-webui
--spec-type draft-mtp --spec-draft-n-max 2
```

GPU runs add `-ngl 99 -t 8 -tb 8 --n-cpu-moe 40`; CPU runs replace that with
`--device none -ngl 0 --no-kv-offload --no-op-offload -t 10 -tb 10`.

## Measurement rules

- Decode rate is `predicted_per_second` from the engine's own timings, never a
  wall clock around the HTTP call.
- The first generation after a load is always slowest — cold page cache — so it
  is discarded and the reported range is the warm runs.
- Each row is a fresh load. Rows are not chained, so a slow row cannot be blamed
  on the row before it.
- **This machine drifts.** Decode rate on identical flags has varied by up to 40%
  between sessions. Only ratios measured back to back are trustworthy; absolute
  numbers across sessions are not. Where a file compares against another file's
  numbers, it says so.
- Rows marked "at position ~30" decode from a short prompt with
  `cache_prompt: false`: the cache is allocated but not read. That measures what
  the *allocation* costs, which is what a fresh agent turn pays. Rows marked "at
  depth" prefilled the cache for real first.

## Derived quantities

**KV footprint per token (f16)** is 20,480 bytes — 2 heads × 2 (K and V) × 256
elements × 2 bytes × 10 layers, plus a fixed 68 MiB recurrent state. q8_0 is
34/64 of that (10,880 B) and q4_0 is 18/64 (5,760 B), from the block sizes in
`ggml`. The walk that reads these numbers out of a real file is
`crates/jynuu-core/src/gguf.rs`, asserted against the model by the ignored test
in `crates/jynuu-core/src/tensors.rs`.

**Active weights per token** are taken as ~1.7 GiB: 3 B of 56 B parameters at
4.5 bits per weight. It is an estimate used only for arithmetic in the
write-ups; every tok/s figure it appears beside is measured.

## Sources

- Engine: llama.cpp `b12977`, commit `1579b0254`, the `win-cuda-12.4-x64`
  release in `bin/`. `llama-server --version` prints both.
- Model: the two-shard `Qwen4-35B-A3B-UD-Q4_K_M` release in `models/`. Shard 1
  is the file passed as `-m`; the engine opens the rest.
- Harnesses, in `scripts/` once they are promoted out of `/tmp`:
  `cpu-bench.sh` (context sweep), `cpu-kv-deep.sh` (depth at 31k),
  `long-context.sh` (depth at 100k), `gpu-probe.sh` (mechanism probes).
- Raw output: `raw/*.tsv`. Engine logs are not kept — they are 100+ MB of mmap
  traces; the timings they produced are in the tables.
- No third-party benchmarks or published numbers are cited anywhere. Every
  comparison is against a run from this repository.
