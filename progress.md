# Session Progress Log

## Current State

**Last Updated:** 2026-12-21
**Active Feature:** none.

Shipped state:

- Product `Jynuu` 0.1.0: crates `jynuu-*`, binaries `jynuu-server` /
  `jynuu-desktop`, env `JYNUU_*`, data dir `%APPDATA%/jynuu`
  (`~/.local/share/jynuu` on Linux).
- UI: the blue Jynuu redesign (commit `96a3588`); thoughts labelled "Thinking"
  and rendered as markdown with code panels (commit `766e5b0`); tool rows as
  disclosures (2026-12-20).
- Linux version: `launch.sh`, `scripts/{setup,open-ui,fetch-wasm-opt,render-check}.sh`,
  `dev.sh --desktop`, `cpu-only.sh --desktop`, rewritten
  `fetch-llama-server.sh`.
- Docs: `docs/` set written; outdated root documents deleted.
- Linux packages: `.github/workflows/release.yml` builds `.deb`/`.rpm`/`.AppImage`
  on `ubuntu-22.04` and attaches them to the GitHub Release; `ui/dist` is a
  Tauri resource and the shell adopts resource dir then exe-dir
  (`AppConfig::adopt_ui_dist`).
- Launch assets: `website/` (GitHub Pages site); `reel/` has the 60 s reel
  (`jynuu-reel.mp4`, `poster.jpg`, `src/`) and the pain-point short
  (`jynuu-pain-short.mp4`, `pain-cover.jpg`, `short/`).

### Visible progress while a file body is written (2026-12-21)

- Reported: a long CPU task "stopped" with no proof of work - the panel froze
  for 5 min while `draft_body` wrote `index.html` at ~14 tok/s and the user
  pressed Stop. Log (`%APPDATA%/jynuu/llama-server.log`) showed steady
  generation; the draft body's `Token` chunks were collected and never shown.
- `transport::output(target, token)` counts hidden output tokens/chars per call
  and emits `ServerEvent::AgentOutputProgress { call_id, step, target, tokens,
  chars, tail }`, throttled to `OUTPUT_PROGRESS_INTERVAL_MS` (300 ms) with the
  last `OUTPUT_PROGRESS_TAIL_CHARS` (1,200) as a preview. Wired into
  `planner::{draft_body, complete_step_parameters, repair_after_failure,
  repair_edit}` and `turn::ask_action_once`; target is the step's `path` or a
  fallback ("the call", "the file", "the action").
- UI: `Live.output` + `WritingProgress` panel (header: "Writing index.html",
  tokens + tok/s, elapsed clock, moving bar; open disclosure shows the latest
  lines, auto-scrolled). Cleared on `AgentCallEnded` / new call.
- Tests: `hidden_output_reports_progress_without_streaming_the_body`,
  `the_progress_preview_keeps_only_the_latest_characters`,
  `progress_belongs_to_the_call_that_is_open`,
  `a_draft_reports_its_progress_instead_of_staying_silent`,
  `a_silent_write_reports_progress_until_its_call_ends`,
  `progress_from_the_previous_call_does_not_leak_into_the_next`
  (agent 1108 passed; UI 84 passed; `trunk build --release`).

### CPU load fix, readable errors, silent launch (2026-12-20)

- CPU-only build refused every MoE load: `launch` skipped the planner when
  `cpu_only` was set, so the dense gate sized the 35B by its 33 GiB file and
  rejected it on a 21 GiB machine. Planner now runs for MoE in CPU-only builds
  with no GPU reading (`plan_launch`); `a_cpu_only_build_plans_the_moe_instead_of_refusing_it_by_file_size`.
  Verified with a CPU-only probe server: load logged the execution plan and
  started `llama-server`.
- Error display: `ui/src/api.rs::error_message` returns the server's `{"error"}`
  sentence instead of `400 Bad Request` + clipped JSON; header chip shows a
  one-line gist and opens a "What went wrong" panel; model menu shows the reason
  inline (`.model-error`). Tests: `a_refusal_keeps_the_servers_own_sentence`,
  `a_body_that_is_not_json_is_kept_as_it_came` (UI 79 passed).
- No console windows: release build is GUI-subsystem (`#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]`),
  `llama-server`, `nvidia-smi`, `taskkill` and agent shell children spawn with
  `CREATE_NO_WINDOW`.
- Installers rebuilt with `scripts/package-desktop.ps1 -SkipRuntime`:
  `dist/Jynuu-0.1.0-CPU-x64-setup.exe` (28.86 MB) and
  `dist/Jynuu-0.1.0-CUDA-x64-setup.exe` (434.8 MB), SHA256SUMS.txt updated.
  Release exe verified GUI subsystem (2).

### Tool rows as disclosures (2026-12-20)

- Rows are one disclosure: per-kind icon, plain label, target, state, caret;
  click shows raw tool, args, output. Running labels shimmer, icons breathe
  (`prefers-reduced-motion` honoured); `process.rs` drops repeated Notices/Notes;
  settings `.tool-row` scoped to `.tool-list`. Verified: `cd ui && cargo test`
  77 passed; `trunk build --release`; debug desktop rebuilt; mock probe OK.
  Installers not rebuilt.

### Launch reel

- 60 s 1080×1920 30 fps H.264/AAC; logo merge + eight scenes; TTS + synth
  music. `ffprobe` 1800 frames/60.000 s, -14.3 LUFS/-1.0 dBFS, sheets reviewed.

### Pain-point short (2026-12-20)

- `reel/short/` → `reel/jynuu-pain-short.mp4` (39.85 s, 1080×1920, 30 fps,
  1196 frames, H.264/AAC, 13.1 MB, -14.0 LUFS/-1.0 dBFS) + `reel/pain-cover.jpg`.
  S1 hook: "I WAS TIRED." → 2 GB Ollama + 1 GB agent = 3 GB → flash cut → "So I
  built Jynuu." (Ollama work + agent work, ~30 MB). Then 35 GB model C: → F:,
  model menu (chip, Models folder, picker, selected/running row), <500 MB vs
  ~3 GB (≈6× less), quiet CPU cores, CPU-only card, jynuu.github.io CTA.
  Stills/sheets reviewed; audio not heard. Setup file is 28.85 MB, so "~30 MB".

### Linux version (previous session)

- `launch.sh` mirrors `launch.bat`: desktop (default), browser/web, mock, cpu,
  port N, noopen; checks cargo, Tauri libs, wasm target, trunk, runtime, model.
- `dev.sh` builds release UI, seeds wasm-opt, runs `jynuu-desktop`; watch trap
  kills backend. `cpu-only.sh --desktop` uses `fetch-llama-server.sh --cpu
  --dest bin-cpu`. Fetch tags from atom feed + `expanded_assets`; `.tar.gz`
  (`.zip` fallback), x64/arm64, Vulkan if ICDs else CPU; flags
  `--cpu/--cuda/--asset/--dest/--version`. `setup.sh`, `open-ui.sh`,
  `fetch-wasm-opt.sh`, `render-check.sh`; `fetch-model.sh` `--force/--dest`.
- Rust: SIGTERM unloads engine (Unix); `reap_orphan` treats pid 1 as gone; Unix
  stub-kill test; `tauri.conf.json` Linux icons; CI runs `bash -n`.
- Verified Windows: `bash -n` OK; fetch harness OK; `cargo check --workspace
  --all-targets` exit 0; `cargo test -p jynuu-llm --lib` 83 passed (stub test
  skipped), `jynuu-api` 66 passed; full workspace test not run.

### Linux verification in WSL2 (Ubuntu 24.04)

- Real fetch picked `llama-b13523-bin-ubuntu-vulkan-x64` (symlinks/exec bits
  intact, `llama-server --version` 1.2.0-dev b13523); `jynuu-llm --lib` on Linux
  84 passed incl. Unix stub-kill. Fixed `jynuu-api` `wayland-sys` dlopen.
  `./launch.sh browser mock noopen`: UI built, :8731 health OK, `/`/wasm/js 200,
  SIGTERM exit 0, no leftovers. Not verified: Tauri desktop build, real load.

### Windows desktop installers: CPU and CUDA (2026-12-20)

- `scripts/package-desktop.ps1` builds NSIS setups with bundled runtimes
  (model still in-app): `dist/Jynuu-0.1.0-CPU-x64-setup.exe` (27.5 MiB,
  `--features cpu-only`, `bin-cpu/`) and CUDA setup (414.6 MB, `--features
  gpu-cuda`, `bin-cuda/` with ggml-cuda/cudart/cuBLAS/cuBLASLt); AMD dropped,
  universal `Gpu` build still detects AMD. Verified: silent installs exit 0 —
  CPU 65 files/99.8 MB, CUDA 69 files/1444.9 MB, all CUDA DLLs,
  `ui/dist/index.html` present, `/S` uninstall clean; build-variant and
  runtime-dir tests pass.

### Models folder load fix (2026-12-20)

- Folder on another drive (e.g. `F:\AIDeployMasterModels\qwen`) listed the
  model but Load failed: `canonicalize` stored `\\?\F:\...`, llama.cpp rewrote
  it to `\\?\F:/...` (gguf_init_from_file ENOENT). `config::plain_path` strips
  `\\?\`/`UNC\`; live folder, rows, default load, download target, remembered
  paths and engine launch/`-m`/`--spec-draft-model` use the readable form.
  Tests: core 123, llm 85 (hanging test skipped), api 72 passed; debug desktop
  rebuilt. `launch.bat`/`launch.sh` no longer check/fetch `models\` or fall back
  to mock implicitly; mock is explicit dev only and `/api/model/load` refuses
  in mock mode.

### Model menu: cancel/resume + models folder (2026-12-20)

- Cancel/resume: `/api/model/download/cancel` trips `download_cancel`; transfer
  stops at next chunk, flushes `.part`, reports `cancelled`; Resume re-POSTs
  and Range-resumes. UI shows Cancel/Resume; trigger says "Download paused".
- Models folder: `GET/POST /api/models/folder`, `POST /api/models/pick-folder`
  (rfd dialog); live `AppState::models_dir` drives list/downloads/default load;
  saved in `models_dir.txt`, restored at launch (`apply_saved_models_dir`,
  `JYNUU_MODELS_DIR` wins). Menu shows folder + Select folder…; Download asks
  for the folder first. Tests: config restore, routes adoption/refusal/download
  pin; UI 70 passed; trunk release OK; installers rebuilt (CPU 27.5 MB, CUDA
  414.5 MB), silent install/uninstall OK.

### Old-brand audit (2026-12-20)

- Source, `ui/dist`, docs, website, installers clean of `ggufloader`/`GGUF
  Loader`. Left: git history, `.git/config` remote `GGUFloader/gguf-loader`,
  `agent_workspace/` logs, `.cloud-attachments/`, `.workbuddy-ai/` scratch,
  folder `E:/ggufloader_rust`.

### Verification (docs + comment changes, 2026-12-19)

- `cargo check --workspace --all-targets` exit 0; `cd ui && cargo test` 61
  passed; last full `cargo test --workspace` (previous session): 1464 passed.

### Earlier

- Thinking panel redesign (`766e5b0`); jump-to-latest pill (`9f88f5c`); summary
  compaction from OpenCode 2.6.4 (`context/compaction.rs`); GGUF Loader → Jynuu
  rebrand + OpenCode tools port (`7d4570f`).

## What's Next

- Real Linux desktop with Tauri deps: run `./launch.sh desktop` and load the real
  model; WSL verified scripts, fetch, Unix tests, server and browser flow only.
- `Linux packages` workflow has not run on GitHub: push or run it from Actions
  to build `.deb`/`.rpm`/`.AppImage` and confirm resource bundling.
- Run `./init.sh` (`cargo test --workspace`) outside the sandbox; CI is the
  first place the new Unix test runs.
- Retired tool modules `crates/jynuu-agent/src/tools/{files,shell,code,replace}.rs`
  still compile but are unregistered; delete when nothing references
  `replace::apply_edit` / `normalize_command_args`.
- Real-model run on an `invoice-desk`-shaped workspace asking "test this app"
  not done (gate for `feat-test-run-loop`): expect `run_tests` counts, at least
  one edit, a re-run, and an answer.
- `run_tests` has no `filter`; UI paused/resumable wording from WS7 missing
  (only reply prefix). Background jobs live in process memory (lost on restart;
  output files remain).
- Folder rename `E:/ggufloader_rust` → `E:/jynuu` and remote update when the
  GitHub repo is renamed; `%APPDATA%/jynuu/workspace.txt` points at the old
  folder until then.
- Test notes: if a model test hangs on `a_recorded_llama_server_is_stopped`, run
  per crate and skip it; if `E:` is full use `CARGO_TARGET_DIR=C:/jynuu_target`.
