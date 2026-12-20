# Development

How to get Jynuu running from a checkout, what to run before calling a change
done, and how the benchmark and evaluation tools work.

## Requirements

| | |
|---|---|
| Rust | 1.85 or newer (`rust-toolchain.toml` pins the channel) |
| wasm target | `rustup target add wasm32-unknown-unknown` |
| trunk | `cargo install trunk --locked` |
| Tauri CLI | `cargo install tauri-cli --version "^2" --locked` — packaging only; `scripts/dev.ps1 -Desktop` builds the window without it |
| Model | Qwen4 35B A3B `UD-Q4_K_M`, two shards (~33 GB); `scripts/fetch-model` downloads it resumably |
| Runtime | stock `llama-server` from a recent llama.cpp build; `scripts/fetch-llama-server` fetches one |
| Desktop on Linux | `libwebkit2gtk-4.1-dev`, `libgtk-3-dev`, `libxdo-dev`, `libayatana-appindicator3-dev`, `librsvg2-dev` (Tauri's Linux prerequisites; the browser version needs none) |

There is no Python anywhere in the build: no interpreter, no `pip` package, no
`llama-cpp-python`. The backend, the agent, the document writers and the UI are
all Rust, and the model runs in a native `llama-server` child. A test
(`registry::tests::nothing_shipped_needs_a_python_interpreter`) keeps a tool
from quietly reintroducing one.

## Quick start

On Windows, `launch.bat` does the whole first run in one double-click: it
installs a missing wasm target or `trunk`, fetches `llama-server`, asks before
downloading the model, builds the UI, and opens the app.

```bat
launch.bat                :: the Jynuu desktop window
launch.bat browser        :: the UI in the default browser
launch.bat mock           :: canned answers; no model or runtime needed
launch.bat cpu            :: CPU and RAM only (fetches a CPU-only llama-server into .\bin-cpu)
launch.bat port 8742      :: browser port (the desktop window picks its own)
launch.bat noopen         :: with browser, start without opening a page
```

Modes combine: `launch.bat cpu browser`.

On Linux, `launch.sh` is the same first run:

```sh
./launch.sh               # the Jynuu desktop window
./launch.sh browser       # the UI in the default browser
./launch.sh mock          # canned answers; no model or runtime needed
./launch.sh cpu           # CPU and RAM only (fetches a CPU-only llama-server into ./bin-cpu)
./launch.sh port 8742     # browser port (the desktop window picks its own)
./launch.sh noopen        # with browser, start without opening a page
```

Modes combine: `./launch.sh cpu browser`. Before the desktop window builds, the
launcher checks `pkg-config` for `webkit2gtk-4.1` and `gtk+-3.0` and prints the
apt/dnf/pacman install line when they are missing; `./launch.sh browser` needs
none of them.

The long way:

```powershell
# 1. Runtime: stock llama-server into .\bin (pass -Cpu for a CPU-only build)
.\scripts\fetch-llama-server.ps1

# 2. Model: resumable download into .\models
.\scripts\fetch-model.ps1

# 3. Build the UI and serve it from the backend on :8731
.\scripts\dev.ps1

# Desktop window (builds the binary; no Tauri CLI needed)
.\scripts\dev.ps1 -Desktop

# No model on this machine: canned answers, real UI
.\scripts\dev.ps1 -Mock

# CPU only
.\scripts\cpu-only.ps1
```

`scripts/setup.ps1` runs the fetch steps in order and is safe to re-run. On
macOS and Linux the same scripts exist as `.sh`:

```sh
# 1. Runtime: stock llama-server into ./bin. Linux picks the Vulkan build when
#    the machine has a Vulkan loader + ICD, otherwise the CPU build.
./scripts/fetch-llama-server.sh            # --cpu, --cuda, --asset NAME, --dest DIR

# 2. Model: resumable download into ./models
./scripts/fetch-model.sh                   # --force re-downloads a present shard

# 3. Build the UI and serve it from the backend on :8731
./scripts/dev.sh

# Desktop window (builds the binary; no Tauri CLI needed)
./scripts/dev.sh --desktop

# No model on this machine: canned answers, real UI
./scripts/dev.sh --mock

# CPU only
./scripts/cpu-only.sh

# Everything in one go (tools, wasm-opt, runtime, model)
./scripts/setup.sh
```

Linux tarballs for llama.cpp ship `llama-server` beside its shared libraries;
`fetch-llama-server.sh` keeps the folder together in `./bin` (the binary finds
the libraries through its `$ORIGIN` runpath). `--cuda` also fetches the matching
`cudart` package. The build tags (`bNNNNN`) come from the public release feed
because GitHub's `/releases/latest` now points at a version release with no
binaries.

To run an isolated instance without touching your real data directory:

```bash
JYNUU_MOCK_MODEL=1 JYNUU_PORT=8751 JYNUU_DATA_DIR=/tmp/jynuu-check cargo run -p jynuu-api
```

## Checks

`./init.sh` is the one command: it runs `cargo test --workspace`,
`cargo check --workspace`, the wasm check and release UI build when the tools
are installed, and the native UI tests. A skipped UI step exits 0 by default;
set `JYNUU_REQUIRE_UI=1` to make a skip a failure.

```bash
./init.sh
```

The individual commands:

```powershell
cargo test --workspace
cargo check --workspace
cargo check --workspace --all-targets
cd ui; cargo check --target wasm32-unknown-unknown
cd ui; cargo test                         # native: reducer and markdown rules
cd ui; trunk build --release
.\scripts\render-check.ps1 -Path .\agent_workspace   # optional: needs LibreOffice
./scripts/render-check.sh agent_workspace            # same check on Linux/macOS
```

- **Tests are headless**: no model, no network, no UI. `JYNUU_MOCK_MODEL=1`
  exercises the real loop and tools without a GGUF.
- **`render-check.ps1`** converts every Office file in a folder with
  LibreOffice and fails on an empty one; without LibreOffice it prints a skip
  and exits 0. Package validation proves a file is self-consistent, not that a
  viewer draws it.
- **UI**: `cargo test` in `ui/` runs natively because the reducer and markdown
  rules are plain functions; it needs neither a browser nor a wasm runtime.

## Linux packages (GitHub Actions)

`.github/workflows/release.yml` builds the Linux desktop bundles on GitHub's
runners, so no local machine with WebKitGTK is needed. It runs on
`workflow_dispatch` (Actions -> Linux packages -> Run workflow) and on `v*`
tags:

1. Installs Tauri's Linux prerequisites plus `patchelf` and `libfuse2` (the
   AppImage tools).
2. Installs `trunk` (pinned 0.22.2) and `tauri-cli` (`^2`), both cached in
   `~/.cargo/bin`, then builds the release UI.
3. Runs `cargo tauri build`, which uses `"targets": "all"` from
   `src-tauri/tauri.conf.json` to produce `.deb`, `.rpm` and `.AppImage` under
   `target/release/bundle/`.
4. Uploads them as the `jynuu-linux-x64` artifact; a `v*` tag also creates the
   GitHub Release when missing and attaches the files with `gh`.

The bundles carry `ui/dist` as a Tauri resource (`bundle.resources` maps
`../ui/dist/` to `ui/dist/`). The desktop shell falls back to the resource
directory, then to `ui/dist` next to its own executable, when the working
directory has no `ui/dist`, so an installed window serves the app instead of
the missing-UI page; `JYNUU_UI_DIST` stays the explicit override. Weights and
`llama-server` are not bundled: the window downloads the model, and
`llama-server` must be on `PATH` or in `bin/` beside the installed binary
(`launch.sh` fetches it for a checkout).

## Desktop installers: CPU and CUDA

`scripts/package-desktop.ps1` builds two full Windows installers (NSIS
`.exe` setups) into `dist/`:

| Variant | Cargo feature | Product / identifier | Bundled runtime | Runtime folder lookup |
|---|---|---|---|---|
| CPU | `cpu-only` | Jynuu CPU / `com.jynuu.desktop.cpu` | `bin-cpu/` (complete CPU `llama-server` runtime) | `bin-cpu` only; CPU-only mode compiled in (`CPU_ONLY_BUILD`) |
| CUDA | `gpu-cuda` | Jynuu CUDA / `com.jynuu.desktop.cuda` | `bin-cuda/` (complete CUDA 12 `llama-server` runtime: `ggml-cuda.dll`, cudart, cuBLAS, cuBLASLt) | `bin-cuda` only |

Each variant has its own Tauri config (`src-tauri/tauri.{cpu,cuda}.conf.json`)
with its own product name and identifier, so the two installers sit side by
side instead of replacing each other. `BUILD_VARIANT` in
`crates/jynuu-core/src/config.rs` compiles the runtime choice and window title
in; `runtime_dirs` in `crates/jynuu-llm/src/llama_server.rs` is the one place
that decides which bundled folder is tried. The default (no feature) build is
the universal GPU build used from a checkout: NVIDIA -> `bin-cuda` then
`bin-vulkan`, AMD -> `bin-rocm` then `bin-vulkan`, anything else ->
`bin-vulkan`, with the checkout's `bin/` as the fallback.

Both installers carry everything the engine needs to run a model; there is no
runtime download or separate CUDA toolkit install after setup. The model is not
bundled: on first launch the window downloads Qwen4 35B A3B (about 33 GB) or
finds it in `models/` beside the executable. Output is
`dist/Jynuu-<version>-<CPU|CUDA>-<arch>-setup.exe` plus `SHA256SUMS.txt`.
The script needs the Tauri CLI (`cargo install tauri-cli --version "^2" --locked`)
and `trunk`; `bin-*` runtimes are cached in the checkout and reused unless
`-Force` is passed.

```powershell
.\scripts\package-desktop.ps1                 # both installers
.\scripts\package-desktop.ps1 -Variant cpu    # CPU setup only
.\scripts\package-desktop.ps1 -Variant cuda   # CUDA setup only
.\scripts\package-desktop.ps1 -SkipRuntime    # reuse cached bin-* runtimes
```

`scripts/package-desktop.sh` builds the same two variants as portable
folders (and zips) on Linux without the Tauri CLI:

```sh
./scripts/package-desktop.sh                  # both variants
./scripts/package-desktop.sh --variant cpu    # CPU-only only
./scripts/package-desktop.sh --variant cuda   # CUDA only
```

The runtime fetch scripts take an explicit backend:
`fetch-llama-server.ps1 -Cpu|-Cuda|-Vulkan|-Rocm` and
`fetch-llama-server.sh --cpu|--cuda|--vulkan|--rocm` (plus `--asset NAME`,
`--dest DIR`). The CUDA build also downloads its matching `cudart` package.

## Benchmarks and evaluation binaries

All live under `crates/jynuu-agent/src/bin/` (plus one in `jynuu-llm`). Run
them with `cargo run -p jynuu-agent --bin <name> -- <args>`.

| Binary | What it measures |
|---|---|
| `eval` | Full agent evaluation: each task runs against a fresh fixture workspace through the real agent (mock or real engine), then checks the answer, the plan steps and the files on disk. Office outputs must also pass the package validator. `--engine mock\|real`, `--set ability\|regression`, `--effort low\|…`, `--only <id>`, `--out <file>`, `--list`, `--lint` (check the checkers, run nothing), `--lint-derived` |
| `bench` | A turn benchmark: how many model calls a turn makes and how much each thinks. `--engine mock\|real`, `--only s1,s2`, `--out <file>` |
| `suite` | Runs real benchmark cases against a local model and scores them from outside the agent; `--cases benchmarks`, `--engine mock\|real`, `--model <id>`, `--repeat N`, `--baseline a.json --candidate b.json`. Results go to `bench-results/<run>.json` and `.csv`, never overwriting an earlier run |
| `task-bench` | Sequential vs bounded-concurrent execution over real tool calls (`workers: 1` vs `4`, after warm-up, median). Reports no speed-up where work is sequential |
| `task-crash` | A process that aborts mid-job on purpose, driven by `tests/crash.rs`, to test what the task store recovers |
| `plan_probe` (in `jynuu-llm`) | Reads this machine and a GGUF, prints what the resource planner decides (`plan_probe -- <model.gguf> [resident-GiB]`) |

A benchmark number is worth what produced it: `eval` refuses a stale binary
(`--allow-stale`) or an impossible checker (`--allow-impossible`), and a result
carries the commit, dirty files, model and build time. Measured context and
throughput numbers for the reference machine are in
[BENCHMARKS.md](../BENCHMARKS.md) and [benchmarks/](../benchmarks/README.md).

## Scripts

| Script | Purpose |
|---|---|
| `../launch.bat` / `../launch.sh` | One-command first run on Windows / Linux: prerequisites, wasm target, trunk, runtime, model prompt, UI build, window or browser |
| `dev.ps1` / `dev.sh` | Build the UI and serve; `-Watch` / `--watch` runs trunk beside the backend; `-Mock`, `-Desktop`, `-Port` / `--port` |
| `cpu-only.ps1` / `cpu-only.sh` | CPU and RAM only: a CPU `llama-server` in `bin-cpu`, `JYNUU_CPU_ONLY=1`, `--device none`; `-Threads`, `-Mock`, `-Desktop` / `--watch` |
| `package-desktop.ps1` | Builds the two Windows NSIS setup executables into `dist/`: CPU (`--features cpu-only`, complete `bin-cpu` runtime) and CUDA (`gpu-cuda`, complete `bin-cuda` runtime with CUDA libs); `-Variant`, `-SkipRuntime`, `-Force` |
| `package-desktop.sh` | Same two variants as portable folders/zips on Linux (no Tauri CLI); `--variant`, `--skip-runtime`, `--no-zip`, `--force` |
| `fetch-llama-server.ps1` / `.sh` | Download a stock `llama-server`; refuses builds too old to load the catalogue model; `-Cpu` / `-Cuda` / `-Vulkan` / `-Rocm` (Linux: `--cpu`, `--cuda`, `--vulkan`, `--rocm`), `--asset`, `-Version` / `--version`, `--dest` |
| `fetch-model.ps1` / `.sh` | Resumable model download into `models/`; each file written as `.part` and renamed when complete; `--force` |
| `fetch-wasm-opt.ps1` / `.sh` | Seed trunk's `wasm-opt` cache with a resumable download (trunk's own download times out on slow links) |
| `setup.ps1` / `setup.sh` | Run every fetch step in order; `-Force` / `--force` re-downloads |
| `render-check.ps1` / `.sh` | Render Office files with LibreOffice and fail on an empty one |
| `open-ui.ps1` / `open-ui.sh` | Open the browser once `/api/health` answers (used by the launchers) |
| `long-context-bench.ps1`, `prepare-context-documents.ps1` | Long-context benchmark fixtures and runs |
| `../init.sh` | The verification script |

## State files a session keeps

| File | Owns | Rule |
|---|---|---|
| `AGENTS.md` | The map: context budget caps and the symbol enforcing each, routing by task, rules that are tested | Under 20,000 characters; change it in the same commit as a cap |
| `progress.md` | What the last session did and decided, and what is next | Under 8,000 characters; keep it current |
| `feature_list.json` | One feature per entry with `status` and a one-line `evidence` | One `in-progress` entry at a time |
| `docs/` | The documentation set | Update the page that describes what you changed |

The workflow `AGENTS.md` defines: pick the single `in-progress` entry, make the
change and its test, run the checks, write the evidence into
`feature_list.json`, and rewrite the current state and next steps in
`progress.md`.

## Conventions

- **No Python** in any tool, script, build step or document.
- **The caps live in code**: `crates/jynuu-core/src/config.rs` owns every
  budget; `AGENTS.md` carries the table. A cap that exists only in a document is
  a comment.
- **Prefer a test that states the rule** over a comment that describes it.
- **Write in the project's voice**: plain declarative comments that say why the
  code is shaped this way, not what each line does.
- **The protocol is stable**: add variants, do not rename or repurpose them.
- **Tools are gated four ways** (defaults, presets, the UI's `active_tools`,
  approvals); the registry tests are the reference.
- **A deletion is undoable**: `delete_file` backs the file into `_backups`
  first.
- **Keep dependencies as they are**; add a crate only when the feature needs
  it.

## Known snags

- **`trunk build --release` times out downloading `wasm-opt`** on a slow link.
  Run `scripts/fetch-wasm-opt.ps1` (Windows) or `scripts/fetch-wasm-opt.sh`
  (Linux/macOS) first; `dev.ps1` and `dev.sh` do this on every build.
- **Tauri build fails with `Access is denied` naming an asset hash.** trunk
  leaves `.trunk-lock` in `ui/dist`; remove `ui/dist/.trunk-lock` and rebuild.
  `dev.ps1 -Desktop` and `dev.sh --desktop` remove it automatically.
- **Desktop build on Linux fails in `webkit2gtk-sys` / `pkg-config`.** Install
  Tauri's Linux prerequisites (`libwebkit2gtk-4.1-dev libgtk-3-dev libxdo-dev
  libayatana-appindicator3-dev librsvg2-dev`); `launch.sh` and `dev.sh
  --desktop` print the distro command when they are missing.
- **`llama-server` on Linux starts then dies with a missing `.so`.** Keep the
  whole folder `fetch-llama-server.sh` extracted (`llama-server` plus its
  `lib*.so*` and symlinks) together in `./bin`; the binary resolves them from
  its own directory, so copying only the executable is not enough.
- **`cargo check --workspace --all-targets` fails in a `jynuu-desktop` test**
  with `Access is denied` writing a generated asset: delete
  `target/debug/build/jynuu-desktop*` and check again.
- **`trunk serve` on `:5174` has no API behind it.** The UI talks to the origin
  that served it, so use the server's own port (`scripts/dev.ps1`) to exercise
  the app; watch mode is for styles and markup.
- **A release build with a placeholder UI**: the Tauri build script refuses to
  package while `ui/dist` still holds the placeholder — run
  `cd ui && trunk build --release` first.

## Where to read next

- [ARCHITECTURE.md](ARCHITECTURE.md) — crates, processes, storage, HTTP API, environment
- [AGENT.md](AGENT.md) — how a turn runs
- [UI.md](UI.md) — the window and its styles
- [PROTOCOL.md](PROTOCOL.md) — the wire contract
