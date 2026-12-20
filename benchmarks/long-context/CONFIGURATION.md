# Configuration: exact CPU/GPU split used in every GPU+CPU run

> **Two profiles exist.** The sections below describe the **legacy** profile
> (`-Profile legacy`): a fixed `-ngl 8` layer split with llama.cpp defaults
> everywhere else. It is what the existing `results.csv` rows were measured
> with. The default profile is now **`best`**, described in
> "Best MoE profile (default, measured 2026-12-15)" at the end of this file;
> it is 3.5× faster at generation and is the configuration a fair benchmark of
> this MoE has to use.

This file records precisely how work was divided between CPU and GPU. It is
not a tuning log: the GPU configuration below was selected **once**, before
the context sweep, and used unchanged for every context length.

## Commands (the only server arguments ever passed)

```
CPU-only:   llama-server -m <model.gguf> -c <ctx> -ngl 0 -np 1 --host 127.0.0.1 --port 18731
GPU + CPU:  llama-server -m <model.gguf> -c <ctx> -ngl 8 -np 1 --host 127.0.0.1 --port 18731
```

Everything not listed is the llama.cpp default (build 12977): batch sizes
(2048 / 512), threads (10 = physical cores), f16 KV cache, mmap weights,
default KV placement. No `--rope-scaling`, `--yarn-*`, `-ot` (tensor
overrides / expert placement), `--tensor-split`, `-ctk/-ctv` (KV
quantization), or `--spec-*` flags were passed in any run.

## What `-ngl 8` places on the GPU (measured, not assumed)

A verification load of the exact GPU command at `-c 8192 -lv 4` printed:

```
I load_tensors: offloading output layer to GPU
I load_tensors: offloading 7 repeating layers to GPU
I load_tensors: offloaded 8/42 layers to GPU
I load_tensors:        CUDA0 model buffer size =  4171.83 MiB
I load_tensors:        CPU_Mapped model buffer size = ... (28.6 GiB total across buffers)
I add: tensor per_layer_token_embd.weight (size = 10986 MiB) lazy read enabled   (CPU)
```

Reading of that log, in llama.cpp layer-split order:

| Component | Device | Notes |
|---|---|---|
| Output layer (`output.weight`, lm head) | **CUDA0 (RTX 4060)** | Counted as 1 of the 8 |
| Transformer blocks `blk.0` – `blk.6` (first 7 of 40) | **CUDA0** | Attention **and** all 256-expert MoE tensors of those blocks; no per-tensor overrides exist to move experts separately |
| Transformer blocks `blk.7` – `blk.39` (33 blocks) | CPU (ggml-cpu-alderlake) | Includes all MoE experts of those blocks; weights mmap'd from the two GGUF shards |
| `blk.40` (nextn/MTP block) | — | Present in file, reported "unused tensor" by this build, not executed |
| Token embedding (`per_layer_token_embd.weight`, 10,986 MiB) | CPU | Lazy-read mmap buffer |
| KV cache for GPU blocks | CUDA0 | 32 + 8 MiB at ctx 8192 |
| KV cache for CPU blocks | CPU RAM | 128 + 32 MiB at ctx 8192 |
| Recurrent (SSM) state | GPU blocks: CUDA0 8.38 MiB; CPU blocks: CPU 54.72 MiB | This is a hybrid attention/SSM architecture (`qwen4exp`), so only attention blocks allocate KV |

**Compute split:** the GPU does **not** do all compute. For every token (and
every prefill micro-batch), the compute graph runs blocks 0–6 on CUDA0,
copies activations to the CPU, runs blocks 7–39 on the CPU, then runs the
output layer back on CUDA0 for logits. Roughly 33 of 40 blocks — including
the large majority of expert FLOPs — execute on the CPU. That is why
GPU+CPU generation (11.9–14.8 tok/s at 8K) is only ~25% faster than
CPU-only, not multiples faster.

**KV cache:** placement is the runtime default with no flags changing it:
each block's KV cache lives on the same device as the block. Total KV at
8192 tokens is 200 MiB ≈ 25 KiB/token (only attention blocks have KV;
measured private-RAM slope across the sweep was 27–31 KiB/token, matching).
At 512,000 tokens the CUDA0 KV share extrapolates to ~2.4 GiB, so weights
(4,172 MiB) + CUDA KV (~2.4 GiB) + compute buffer (311 MiB) ≈ 7.0 GiB of the
8,188 MiB VRAM — the GPU configuration is not VRAM-blocked at 500K by this
extrapolation (labelled estimate; the 500K cell was not run, see README).

## How the value 8 was chosen (once, before the sweep)

1. `llama-fit-params -c 8192` was run first. It proposed `-ngl 42` **plus**
   `-ot ...=CPU` expert demotion for blocks 6–40. Expert demotion was
   rejected: this benchmark's protocol forbids expert-placement experiments.
   The fit nonetheless shows ~6 full blocks is what this VRAM holds with
   headroom.
2. A probe load with plain `-ngl 8` at 8K context succeeded with 4,655 MiB
   VRAM used of 8,188 MiB (CUDA0 model buffer 4,171.83 MiB), leaving ~3.4 GiB
   headroom for KV growth at larger contexts.
3. `-ngl 8` was then frozen for all GPU+CPU cells. It was never adjusted per
   context, and no batch, thread, KV-type, or placement setting was changed
   between cells.

Peak VRAM measured during the sweep confirms the headroom logic: 4,695 MiB
(8K) → 4,817 MiB (32K) → 5,005 MiB (64K), i.e. VRAM growth is KV-only and
slow because most KV sits in CPU RAM.

## Attention-on-GPU mode (second GPU configuration, added 2026-12-15)

At the user's direction the document-fill sweep uses a different GPU
placement: **attention tensors on the GPU, everything else in CPU RAM**.
Server arguments for the GPU configuration become:

```
llama-server -m <model.gguf> -c <ctx> -ngl 0 -ot "blk\.[0-9]+\.attn_.*=CUDA0" -np 1 --host 127.0.0.1 --port 18731
```

Verified by a `-lv 4` probe load of that exact command at `-c 8192`:

```
I load_tensors: offloading 0 repeating layers to GPU
I load_tensors: offloaded 0/42 layers to GPU
I load_tensors:        CUDA0 model buffer size =  1041.27 MiB
I llama_kv_cache:        CPU KV buffer size =   160.00 MiB
I llama_kv_cache:        CPU KV buffer size =    40.00 MiB
I sched_reserve:      CUDA0 compute buffer size =   369.13 MiB
```

So: every block keeps its `attn_q / attn_k / attn_v / attn_output /
attn_q_norm / attn_k_norm` tensors on CUDA0 (1,041 MiB total); all MoE
expert tensors, SSM tensors, embeddings, and the output layer stay in
CPU-mapped RAM; and the **entire KV cache is CPU-resident** (200 MiB at
8K — placement did not follow the attention tensors to the GPU in this
build). Measured peak VRAM in the 8K smoke cell: 1,671 MiB. Compute still
crosses the PCIe boundary inside every block (attention on GPU, experts
on CPU), rather than once per sequence as in the `-ngl 8` layer split.

In the harness this mode is `-GpuOverride 'blk\.[0-9]+\.attn_.*=CUDA0'`;
result rows record it in `gpu_override` and resume keys include it, so
`-ngl 8` rows and attention-mode rows never overwrite each other.

## Model facts used above (GGUF header + probe log)

- `qwen4exp.context_length = 1048576` — trained context covers 200K/500K
  natively; no RoPE scaling/YaRN flags were passed (log: `rope scaling = linear`, the model's own setting).
- 40 transformer blocks (+1 unused nextn block), 256 experts, 8 used per
  token, hidden 2048, 16 query heads / 2 KV heads, head_dim 256.
- Quantization `Q4_K - Medium` (UD-Q4_K_M), two shards, 32.77 GiB total.

## Best MoE profile (default, measured 2026-12-15)

`-Profile best` is the default of `scripts\long-context-bench.ps1`. Each side
runs the placement that measured fastest on this machine (RTX 4060, 8,188 MiB
VRAM; i5-13400, 10 physical cores; 31.7 GiB RAM), and both sides use the same
KV cache type at the same context so the comparison is placement, not
quantization.

```
CPU:  -ngl 0 --device none --no-kv-offload --no-op-offload -t 10 -tb 10
      [--spec-type draft-mtp --spec-draft-n-max 2]
GPU:  -ngl 99 --n-cpu-moe 40 --moe-cache-mib <sized> --load-mode mmap --lazy-mode on
      -t 8 -tb 8 [--spec-type draft-mtp --spec-draft-n-max 2]
both: -ctk/-ctv f16 to 64K, q8_0 at 128K, q4_0 from 200K  (-KvType auto)
```

Why each piece, with the measurement that earned it (8K document fill, warm
repetition, 128 generated tokens):

| configuration | prompt tok/s | gen tok/s | peak VRAM |
|---|---:|---:|---:|
| legacy GPU `-ngl 8` | 433 | 14.8 | 4,695 MiB |
| **best GPU** (cache 4096, MTP) | 544 | **53.5** | 7,949 MiB |
| best GPU, no MTP | 569 | 37.9 | 7,263 MiB |
| legacy "cpu" `-ngl 0` | 263–320 | 11.6–12.9 | 471 MiB |
| **best CPU** (`--device none`, MTP) | 50 | **17.0** | 0 MiB |
| best CPU, no MTP | 55 | 13.0 | 0 MiB |

- **`--n-cpu-moe 40` is the whole trick.** All 40 layers' routed experts stay
  in RAM (they are 87.7% of the weights and only 8 of 256 fire per token);
  attention and every other dense tensor go to the card. `blk.40` is the MTP
  head and keeps its experts on the card — demoting 41 blocks instead of 40
  measured 5 tok/s slower.
- **`--moe-cache-mib`** holds the hot demoted experts in VRAM. The harness
  sizes it from what is left after the dense tensors (2,881 MiB measured), the
  MTP draft context (~686 MiB) and the KV cache of that context, capped at
  4,096 MiB: 3,840 MiB at 8K, 3,392 at 32K, 2,752 at 64K and 128K, 2,944 at
  200K, 1,280 at 500K.
- **MTP drafting** (`--spec-type draft-mtp --spec-draft-n-max 2`) is the
  model's own head as its draft: 37.9 → 53.5 tok/s on the GPU side and
  13.0 → 17.0 on the CPU side. **Caveat:** this benchmark's corpus is cycled
  text, so acceptance is 84/86 = 98%; prose accepts far fewer drafts and the
  gain there is smaller.
- **KV type per context** follows the earlier long-context measurements: f16
  to 64K, q8_0 at 128K (30.2 against 24.8 tok/s at 100K), q4_0 from 200K
  (29.3 against 4.7) — q4_0 is the only type that keeps a 500K KV cache on an
  8 GiB card at all (16.1 against 3.1 tok/s with the cache in RAM).
- **Threads:** `-t 10` for a true CPU run (physical cores), `-t 8` for the
  split run; `-t 10` on the split run measured 24.5 / 31.9 / 27.5 tok/s.

### The legacy "cpu" rows were not CPU-only

`-ngl 0` alone still initialises CUDA (471 MiB of VRAM, measured) and
offloads host tensor operations to the card. That is why those rows show
263–320 tok/s of prefill: a true CPU run does **50–55 tok/s**. The difference
is entirely the GPU doing prefill arithmetic, not the layer count.

### What this costs in sweep time

A true CPU run prefills at ~50 tok/s, so one 500K repetition is ~2.8 hours and
the 200K/500K CPU cells are not worth running at three repetitions. The GPU
side at ~540 tok/s needs ~16 minutes per 500K repetition.
