# Jynuu

<img src="assets/brand/jynuu-logo.png" alt="Jynuu" width="420" />

A local-first desktop agent, built for exactly one model: **Qwen4 35B A3B**
(`UD-Q4_K_M`, two shards). It works inside one folder you choose: it reads,
edits, refactors, builds and tests source code, runs git, and builds `.pptx`,
`.docx` and `.xlsx` documents — in a sandboxed workspace, with commands behind
approval, and streams every step it took beside the answer.

This repository is the whole app: a Rust workspace, a Leptos UI, a Tauri shell
and the agent that drives them — one implementation, written in Rust.

![The Jynuu window](docs/images/window.png)

## What it is

- **One binary serves everything.** The backend is an axum server
  (`jynuu-server`); the UI is a Leptos (Rust → WebAssembly) app that the same
  server serves at `/`. The Tauri window is a thin frame that starts the server
  on a free port and navigates to it. One origin means the browser tab and the
  desktop window run the identical code against the identical API.
- **One model, one runtime.** Qwen4 35B A3B runs on **stock** llama.cpp.
  `llama-server` runs as a managed child process and is spoken to over
  HTTP/SSE — the upstream runtime, unmodified.
- **A turn is a model-led tool loop.** One constrained model call chooses one
  tool call or a finish; the tool runs through the orchestrator and its result
  is appended as an observation. The model picks each next action directly.
  The planned path (`planner → (agent ⇄ tools) → answer`) still handles direct
  questions, deterministic fan-out, rollback and the tests.
- **Done means the environment agrees.** A step's acceptance check is derived
  from the tool and its parameters and probed against the workspace; a run ends
  with a report and a task contract computed from its own steps, not from the
  model's sentence about them.
- **Tools stay sandboxed.** Every path is resolved against the workspace root
  and escapes are rejected. All 46 tools sit behind four approval gates
  (defaults, preset, the UI's active tools, approvals). Reads and edits run.
  `shell`, mutating `git` calls and deletions require approval, and the card
  carries the exact diff the call would apply. One per-message exception,
  `full_access`, lets commands in this folder run unasked and is shown in red
  while on.
- **Coding is first-class.** A folder holding source files or a manifest
  (`Cargo.toml`, `package.json`, `go.mod`, `pyproject.toml`) resolves to the
  `code` preset, never to an office preset guessed from its files. The code
  surface includes `code_outline` (symbols with line numbers, without reading
  the body), `edit` (exact single match unless `replaceAll`), `patch`,
  `run_tests` (detects Cargo, pytest/unittest, npm or go; returns exit code,
  pass/fail counts and failure lines; no approval card), read-only `git`,
  and a `shell` with a plain test/build allowlist. `code`, `refactor`,
  `debug`, `quick_fix`, `full_stack` and read-only `code_review` presets cover
  the usual shapes of code work; every write keeps a backup under `_backups/`
  and rollback restores from it after three regressions in a row.
- **Documents too.** `jynuu-office` writes `.pptx`, `.docx` and `.xlsx`
  directly as OOXML, and prints a `.docx` or `.xlsx` to PDF. Each writer
  validates its output the way a viewer does.

## Requirements

| | |
|---|---|
| Rust | 1.85+ (`rust-toolchain.toml` pins the channel) |
| wasm target | `rustup target add wasm32-unknown-unknown` |
| trunk | `cargo install trunk --locked` |
| Tauri CLI | `cargo install tauri-cli --version "^2" --locked` (packaging only) |
| Model | `Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` + `-00002-` (~33 GB) |
| Runtime | stock `llama-server` (recent build; see `scripts/fetch-llama-server`) |
| Desktop on Linux | `libwebkit2gtk-4.1-dev`, `libgtk-3-dev`, `libxdo-dev`, `libayatana-appindicator3-dev`, `librsvg2-dev` — only for the desktop window; browser mode needs none of them |

**One toolchain.** The backend, the agent, the code tools, the document
writers and the UI are all Rust, and the model runs in a native `llama-server`
child.

## Quick start

On Windows, `launch.bat` does the whole first run in one double-click. It
installs a missing wasm target or `trunk`, fetches `llama-server`, asks before
downloading the model, builds the UI, and opens the desktop app window.

```bat
launch.bat            :: the Jynuu desktop window
launch.bat browser    :: the UI in the default browser instead
launch.bat mock       :: canned answers, no model or runtime needed
launch.bat cpu        :: CPU and RAM only (fetches a CPU-only llama-server)
launch.bat port 8742  :: browser port (the desktop window picks its own)
launch.bat noopen     :: with browser, start without opening a page
```

On Linux, `launch.sh` does the same first run: it checks the Tauri system
libraries for the desktop window (and prints the apt/dnf/pacman line when they
are missing), installs a missing wasm target or `trunk`, fetches a stock
`llama-server` (the Vulkan build when the machine has a Vulkan driver, the CPU
build otherwise), asks before downloading the model, builds the UI and opens
the window or the browser.

```sh
./launch.sh            # the Jynuu desktop window
./launch.sh browser    # the UI in the default browser instead
./launch.sh mock       # canned answers, no model or runtime needed
./launch.sh cpu        # CPU and RAM only (fetches a CPU-only llama-server into ./bin-cpu)
./launch.sh port 8742  # browser port (the desktop window picks its own)
./launch.sh noopen     # with browser, start without opening a page
```

The long way, step by step, on Linux:

```sh
# 1. The runtime. Picks the Vulkan build when Vulkan is present, else CPU.
#    --cpu, --cuda (build + cudart) or --asset NAME choose explicitly.
./scripts/fetch-llama-server.sh

# 2. The model. Resumable; lands in ./models, which the app scans at startup.
./scripts/fetch-model.sh

# 3. Run. Builds the UI, then serves it from the backend on :8731.
./scripts/dev.sh

# Or the desktop window (builds the binary; no Tauri CLI needed):
./scripts/dev.sh --desktop

# No model on this machine? Canned answers, real UI:
./scripts/dev.sh --mock

# Everything in one go: tools, wasm-opt, runtime and model.
./scripts/setup.sh
```

On Linux, install the desktop libraries once before `./launch.sh` (the script
prints this line itself if they are missing):

```sh
sudo apt-get install -y libwebkit2gtk-4.1-dev build-essential curl wget file \
  libxdo-dev libssl-dev libayatana-appindicator3-dev librsvg2-dev
```

The long way on Windows:

```powershell
# 1. The runtime. Fetches a stock Windows build and lifts llama-server.exe
#    into .\bin. Pass -Cpu on a machine with no CUDA/Vulkan.
.\scripts\fetch-llama-server.ps1

# 2. The model. Resumable; lands in .\models, which the app scans at startup.
.\scripts\fetch-model.ps1

# 3. Run. Builds the UI, then serves it from the backend on :8731.
.\scripts\dev.ps1

# Or the desktop window (builds the binary; no Tauri CLI needed):
.\scripts\dev.ps1 -Desktop

# No model on this machine? Canned answers, real UI:
.\scripts\dev.ps1 -Mock
```

In browser mode, open <http://127.0.0.1:8731>. The window shows the loaded model
chip, the conversation with its live steps, the context strip, and the
workspace panel.

The same shell scripts exist for macOS; `fetch-llama-server.sh` picks the macOS
arm64 build there.

## Documentation

| Document | What it answers |
|---|---|
| [docs/README.md](docs/README.md) | The documentation index and reading order |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Crates, processes, how a request travels, storage, the HTTP API, environment variables, engine sizing |
| [docs/AGENT.md](docs/AGENT.md) | The turn loop, tools and presets, acceptance and verification, context, loop guard, rollback, durable tasks, workspace memory |
| [docs/UI.md](docs/UI.md) | The Leptos app: layout, design tokens, components, responsive rules, assets, building and testing |
| [docs/PROTOCOL.md](docs/PROTOCOL.md) | The WebSocket contract: `ClientEvent`, `ServerEvent`, plan types, task views, context types |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | Requirements, checks, benchmark binaries, scripts, state files, known snags |
| [AGENTS.md](AGENTS.md) | The map for an agent working in this repository: caps, routing by task, rules that are tested |
| [BENCHMARKS.md](BENCHMARKS.md), [benchmarks/](benchmarks/README.md) | Measured context and throughput numbers on the reference machine |
| [SECURITY.md](SECURITY.md) | How to report a vulnerability |

## Layout

```
Cargo.toml                 workspace: seven crates + src-tauri (ui/ is separate)
crates/
  jynuu-protocol/          the wire contract: ServerEvent, ClientEvent, Plan,
                           ToolInfo, DocumentRef, ... (one enum, both sides)
  jynuu-core/              config and caps, model catalogue, presets, mode
                           resolution, prompt, GGUF profile, triage, fan-out
  jynuu-llm/               InferenceEngine, llama-server child + SSE, mock
                           engine, ModelManager (one engine, one lock), hardware
  jynuu-store/             SQLite sessions/messages/plans/activity (rusqlite)
  jynuu-agent/             the agent: turn loop, planned path, planner,
                           orchestrator, registry, tools (OpenCode ports + app
                           tools), context packing, verification, rollback,
                           durable tasks (task/), workspace memory
  jynuu-office/            .pptx, .docx, .xlsx writers and readers, PDF, and
                           the OOXML validator they all share
  jynuu-api/               the jynuu-server binary: axum /api/*, /ws, static
                           UI + SPA fallback, run recorder, context controls
ui/                        Leptos CSR app (own workspace, built by trunk)
src-tauri/                 the desktop shell (jynuu-desktop)
docs/                      the documentation set and its screenshot
scripts/                   fetch-llama-server, fetch-model, dev, setup, cpu-only,
                           render-check, ... (.ps1 and .sh where both apply)
assets/brand/              source logo, icon and .ico
```

## What is in the repository

The tree is the app and its tests. Everything it produces stays out of git:

| Path | Why it is not tracked |
|---|---|
| `models/` | the GGUF weights; `fetch-model` fills it |
| `bin/`, `bin-cpu/`, `bin-cuda/`, `bin-rocm/`, `bin-vulkan/` | the `llama-server` builds; `fetch-llama-server` fills them |
| `dist/` | packaged desktop builds; `package-desktop` writes them |
| `agent_workspace/` | the sandbox the agent writes into at runtime |
| `ui/dist/`, `ui/target/`, `target/` | build output |
| `.jynuu/`, `_backups/` in a workspace | runtime scratch and file backups |

A clean checkout therefore builds and tests with `cargo test --workspace`; it
only needs the runtime and the weights to answer with a real model.

## Ports and environment

| Variable | Default | Meaning |
|---|---|---|
| `JYNUU_PORT` | `8731` | HTTP + WebSocket port |
| `JYNUU_HOST` | `127.0.0.1` | bind address |
| `JYNUU_WORKSPACE` | `./agent_workspace` | the sandbox root |
| `JYNUU_MODELS_DIR` | `./models`, else the data dir | where GGUFs live |
| `JYNUU_DATA_DIR` | OS data dir `/jynuu` | sessions, runs, tasks, workspace memory |
| `JYNUU_UI_DIST` | `./ui/dist` | the built UI to serve |
| `JYNUU_LLAMA_SERVER` | found in `./bin`, then `PATH` | `llama-server` binary |
| `JYNUU_MODEL` | discovered | an explicit GGUF path |
| `JYNUU_CONTEXT` | `32768` | context window (max 262144) |
| `JYNUU_GPU_LAYERS` | `99` | layers offloaded |
| `JYNUU_CPU_ONLY` | off | CPU and RAM only; no layer, KV cache or host op reaches a device |
| `JYNUU_THREADS` | engine decides | engine thread count (capped at 8) |
| `JYNUU_MOCK_MODEL` | off | canned engine, no model needed |
| `JYNUU_ALLOW_ANY_MODEL` | off | skip the pinned-model gate (dev only) |
| `JYNUU_REASONING_EFFORT` | `xhigh` | default thinking level: `off`, `low`, `medium` or `xhigh`; the composer overrides it per message |
| `JYNUU_DRAFT_MODEL` | unset | smaller same-architecture GGUF for speculative decoding |
| `JYNUU_MAX_CALLS_PER_TURN` | unlimited | optional call ceiling for a turn |
| `JYNUU_TURN_WALL_CLOCK_SECS` | unlimited | optional wall-clock ceiling for a turn |
| `JYNUU_AGENT_STEP_NOTES` | on | `0` disables the planned path's step notes |
| `JYNUU_FEEDBACK_REPO` | `GGUFloader/jynuu` | repository GitHub-issue feedback goes to |
| `JYNUU_FEEDBACK_TOKEN` | unset | when set, feedback is filed as a GitHub issue |
| `JYNUU_SERVER_LISTENING` | printed | set by the server once listening |
| `JYNUU_SOFFICE` | found on `PATH` / Program Files | `soffice` for `scripts/render-check.sh` / `.ps1` |
| `JYNUU_REQUIRE_UI` | `0` | `init.sh`: make a skipped UI check or build a failure |

The full table with the engine-level details is in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#configuration).

## Why `llama-server` instead of in-process bindings

The model runs on stock llama.cpp, so the runtime is a process boundary — one
child, HTTP and SSE — which builds anywhere with just the Rust toolchain and
crashes independently of the UI.

`jynuu-llm::InferenceEngine` is the seam. An in-process backend can be added
later without touching the agent.

## Sampling

The model card's values:

| Path | temp | top_p | top_k | min_p | presence | repeat |
|---|---|---|---|---|---|---|
| thinking / answer | 1.0 | 0.95 | 20 | 0 | 0 | 1.0 |
| instruct | 0.7 | 0.80 | 20 | 0 | 1.5 | 1.0 |
| agent (JSON) | 0.6 | 0.95 | 20 | 0 | 0 | 1.05 |

`--min-p 0` is passed explicitly: llama.cpp defaults to 0.05, which would
silently truncate the distribution the card specifies.

## Checks

```powershell
cargo check --workspace
cargo test --workspace
cd ui; cargo check --target wasm32-unknown-unknown
cd ui; cargo test
cd ui; trunk build --release
```

`./init.sh` runs all of these and skips the optional UI steps with a named
reason; `JYNUU_REQUIRE_UI=1` turns a skip into a failure. More in
[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## Packaging

`cargo tauri build` packages the desktop window, and its build script refuses a
release build while `ui/dist` still holds the placeholder — run
`cd ui && trunk build --release` first. The bundles carry `ui/dist` as a
resource, and the shell serves it from there when the working directory has
none. On Linux the same command produces the `.deb`, `.rpm` and AppImage
bundles, and the **Linux packages** workflow
(`.github/workflows/release.yml`) builds them on GitHub: run it by hand for
downloadable artifacts, or push a `v*` tag to attach them to a GitHub Release.
The bundle ships the server and the UI; the weights are downloaded from the
window, and `llama-server` is fetched into `models/` and `bin/` on the machine
that runs it (`launch.sh` does both for a checkout), which is what keeps the
installer small. On a manual run, fill in the optional `tag` input to attach
the packages to that GitHub Release; leave it empty to only build the workflow
artifacts.

For ready-to-run Windows desktop installers, run
`scripts/package-desktop.ps1`: it writes a **CPU** setup (compiled with
`--features cpu-only`, the complete CPU `llama-server` runtime bundled in
`bin-cpu/`) and a **CUDA** setup for NVIDIA cards (the complete CUDA 12
`llama-server` runtime bundled in `bin-cuda/`: `ggml-cuda.dll`, cudart,
cuBLAS and cuBLASLt) into `dist/` as
`Jynuu-<version>-<CPU|CUDA>-x64-setup.exe`. Everything needed to run a model
is inside each installer; only the model itself is downloaded from the window.
Each installs under its own name and identifier so the two sit side by side.
On Linux, `scripts/package-desktop.sh` builds the same two variants as
portable folders.

## License

MIT — see [LICENSE](LICENSE).
