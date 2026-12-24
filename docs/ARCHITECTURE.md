# Architecture

Jynuu is one process tree: a server that also serves the UI, a desktop shell
that frames it, and — when a real model is loaded — one `llama-server` child.
This document describes the pieces, how a request moves through them, where
state lives, and how the app is configured.

## Workspace

The repository is a Cargo workspace of seven crates plus the Tauri shell. The UI
is a separate wasm workspace (`ui/`, excluded from the root workspace) built by
`trunk`.

| Crate | Owns | Key files |
|---|---|---|
| `jynuu-protocol` | The wire contract shared by both sides: `ClientEvent`, `ServerEvent`, `Plan`, `PlanStep`, `ToolInfo`, `DocumentRef`, `TaskAction`, `MemoryAction` | `src/lib.rs` |
| `jynuu-core` | Runtime configuration and caps, the model catalogue, presets, mode resolution, prompt rendering, the GGUF reader and model profile, triage, fan-out planning, the token cleaner, GPU probe, errors | `config.rs`, `catalog.rs`, `presets.rs`, `modes.rs`, `profile.rs`, `prompt.rs`, `triage.rs`, `gguf.rs`, `fanout.rs` |
| `jynuu-llm` | `InferenceEngine` and its two implementations (`LlamaServerEngine`, `MockEngine`), the engine child and its pid-file recovery, `ModelManager`, hardware sizing, thinking budgets, request recording | `engine.rs`, `llama_server.rs`, `manager.rs`, `hardware.rs`, `mock.rs`, `budget.rs`, `recorder.rs`, `types.rs` |
| `jynuu-store` | SQLite persistence for sessions, messages, plans and activity rows | `src/lib.rs` |
| `jynuu-agent` | The agent: the model-led loop and the planned path, tools, registry, orchestrator, context packing, verification, rollback, durable tasks, workspace memory, benchmarks | `turn.rs`, `agent.rs`, `planner.rs`, `orchestrator.rs`, `registry.rs`, `tools/`, `context/`, `task/`, `workspace_memory/` |
| `jynuu-office` | The document writers and readers: `.pptx`, `.docx`, `.xlsx`, PDF, and the OOXML package validator they share | `deck.rs`, `deck_read.rs`, `document.rs`, `docx_edit.rs`, `docx_read.rs`, `workbook.rs`, `workbook_read.rs`, `pdf.rs`, `ooxml.rs`, `props.rs`, `text.rs` |
| `jynuu-api` | The `jynuu-server` binary: axum routes, the `/ws` socket, the run recorder, context controls, model download, feedback, static UI and SPA fallback | `main.rs`, `lib.rs`, `routes.rs`, `ws.rs`, `state.rs`, `recorder.rs`, `download.rs`, `feedback.rs`, `context_control.rs`, `guard.rs` |
| `src-tauri` | The desktop shell `jynuu-desktop`: starts the server on a free port and opens a window on it | `src/main.rs`, `tauri.conf.json` |
| `ui/` | The Leptos CSR frontend (`jynuu-ui`), its stylesheet and assets | `src/`, `style.css`, `index.html`, `assets/` |

`jynuu-core/src/config.rs` is the single home of caps and budgets. `AGENTS.md`
carries the table of every cap with the constant and module that enforce it.

## Processes

```
┌──────────────────────────────────────────────────────────────┐
│ jynuu-desktop (Tauri, optional)                              │
│   starts the server task on a free port, opens a webview on  │
│   http://127.0.0.1:<port>; kills the recorded engine on exit │
└───────────────┬──────────────────────────────────────────────┘
                │ (or a browser tab on JYNUU_PORT)
┌───────────────▼──────────────────────────────────────────────┐
│ jynuu-server (crates/jynuu-api)                              │
│   axum: /api/*, /ws, static ui/dist at / with SPA fallback   │
│   AppState: config, store, ModelManager, tasks, hub, ...     │
│   ModelManager ── one lock, one Arc<dyn InferenceEngine>     │
└───────────────┬──────────────────────────────────────────────┘
                │ HTTP/SSE  /v1/chat/completions
┌───────────────▼──────────────────────────────────────────────┐
│ llama-server (stock llama.cpp, managed child)                │
│   pid file under the data dir; reaped on unload and on exit  │
└──────────────────────────────────────────────────────────────┘
```

- **The server is the app.** `jynuu-server` binds `JYNUU_HOST:JYNUU_PORT`
  (default `127.0.0.1:8731`) and prints `JYNUU_SERVER_LISTENING=http://<addr>`
  once listening, which is what the launchers and the desktop shell read.
  `POST /api/shutdown` unloads the engine and closes the listener gracefully.
- **The desktop shell is a frame.** `src-tauri/src/main.rs` spawns the axum
  router in-process on an ephemeral port (falling back to `8731` after a 10 s
  wait), opens a window titled `Jynuu - <catalogue label>` at 1440×940 (minimum
  960×640), and on exit stops the engine by the pid file under the data dir.
  The frontend is built into `ui/dist` and embedded by Tauri.
- **The engine is a child, never an in-process library.** The boundary keeps
  the build free of `libclang`/CUDA toolchains, lets an engine crash be observed
  and recovered, and matches the runtime the model card documents. Requests go
  to its OpenAI-compatible `/v1/chat/completions` endpoint with streaming.
- **`MockEngine` replaces the child** when `JYNUU_MOCK_MODEL=1`: canned,
  deterministic replies that exercise the real loop, tools and UI without a
  model or `llama-server` on the machine.

`ModelManager` enforces the one-engine rule: loads are serialized behind a
lock, an unload waits for an in-flight load, and every call goes through the
same `Arc<dyn InferenceEngine>`. The pid file is the recovery path on Windows
and Unix, where the child is not tied to the server's lifetime: `reap_orphan`
kills only a `llama-server` whose parent is gone (on Unix that includes a
process reparented to init), and the exit hook stops the recorded pid without
waiting on a manager lock a load may still hold. `jynuu-server` unloads on
`POST /api/shutdown`, Ctrl+C and, on Unix, SIGTERM.

## How a request travels

A chat message is a `ClientEvent::AgentStart` on `/ws`
(`crates/jynuu-api/src/ws.rs`). The handler resolves the mode and preset,
merges the workspace's remembered tool activation with the client's
`active_tools` (the preset may only narrow it), builds an `AgentRun`, mints or
loads the run state, and calls `Agent::run_loop` (`crates/jynuu-agent/src/turn.rs`).
The loop drives the model and the tools and reports through a `Transport` that
emits `ServerEvent`s on the socket; the same events are recorded so a replayed
session redraws the turn. `AgentComplete` / `MessageComplete` ends the turn and
the reply, plan and activity rows are written to SQLite.

The planned path (`Agent::run`, `crates/jynuu-agent/src/agent.rs`) is still
used for direct questions, deterministic fan-out, rollback and the tests. Both
paths share the orchestrator, approvals, sandbox, backups, acceptance probes,
verification, the report and run-state persistence. See
[AGENT.md](AGENT.md) for the loop itself.

The REST side is for state rather than live events: listing and editing
sessions, reading a stored turn, switching workspace, loading or downloading a
model, toggling tools, steering tasks, reading context usage.

## Storage

### Data directory (`JYNUU_DATA_DIR`, default `dirs::data_dir()/jynuu`)

On Windows that is `%APPDATA%/jynuu`; on Linux `~/.local/share/jynuu`; on macOS
`~/Library/Application Support/jynuu`.

| Path | Owner | What it holds |
|---|---|---|
| `sessions.db` | `jynuu-store` | Conversations: sessions, messages, the plan as it ended, activity rows |
| `last_model.txt` | `config.rs` | The last model the user loaded; a missing file reads as "no choice" |
| `workspace.txt`, `recent_workspaces.txt` | `config.rs` | The remembered workspace and up to 8 recent folders |
| `background/jobs.json` | `background.rs` | Background command records: command, status, exit code, output path, delivery flags; replaced atomically via `jobs.json.tmp` + rename; 50 settled records kept |
| `runs/<run_id>/state.json` | `run_state.rs` | A turn's resume point: message, goal, steps, stop reason; replaced atomically via `state.json.tmp` + rename |
| `runs/<run_id>/events.jsonl` | `run_state.rs` | Append-only job log, rotated to `events.1.jsonl` at 1 MiB; 20 finished runs kept, unfinished runs never pruned |
| `tasks/<id>/task.json` | `task/store.rs` | A durable task: requirements, budget, jobs, status; atomic replace |
| `tasks/<id>/events.jsonl` | `task/store.rs` | Task job log, rotated at 1 MiB; 40 finished tasks kept; up to 8 checkpoints per task |
| `workspace-memory/<workspace-id>/index.json` | `workspace_memory/index.rs` | The derived index for one folder: file inventory, chunks, knowledge items. A corrupt index is moved aside and rebuilt |
| `llama-server.pid` | `jynuu-llm` | The `llama-server` child this app owns, for exit and orphan recovery |

A run is what one turn did; a task is what the user is owed. They are kept
apart on purpose: a resume reads the task, a report reads the run, and neither
reconstructs the other.

### The workspace (the user's folder)

| Path | What it is |
|---|---|
| user files | Everything the agent reads and writes |
| `.jynuu-tools.json` | The per-workspace tool activation and its defaults version |
| `.jynuu/shell-output/sh_<id>.out` | Full output of long or background commands; 20 files, 64 MiB each, referenced from clipped tool results |
| `_backups/` | Copies kept before overwriting or deleting a file, used by `restore_file` and rollback |

Nothing else of the app's lives in the workspace: runs, tasks and memory are
under the data directory, so a user's folder never collects the app's
bookkeeping.

## HTTP API

All routes are mounted by `crates/jynuu-api/src/lib.rs` and implemented in
`routes.rs` (tasks, files, workspace, sessions, model, tools, context) and the
supporting modules. Anything not under `/api` or `/ws` is served from
`JYNUU_UI_DIST` (default `cwd/ui/dist`; the desktop shell falls back to the
bundle's resource directory, then `ui/dist` next to its executable, when the
working directory has none) with an SPA fallback to `index.html`.

| Method & path | Purpose |
|---|---|
| `GET /api/health` | Liveness probe |
| `GET /api/version` | App name and version |
| `GET /api/model/status` | Loaded model, load state, last tok/s, last error |
| `POST /api/model/load` | Load a model from the catalogue or an explicit path |
| `POST /api/model/unload` | Unload the engine |
| `GET /api/model/download` | Download progress for the catalogue model |
| `POST /api/model/download` | Start a download (resumes a `.part` from its current offset) |
| `POST /api/model/download/cancel` | Stop the running download, keeping its `.part` file |
| `GET /api/models` | Catalogue entries with presence and shard status |
| `GET /api/models/folder` | The live models folder (chosen in the menu, else default) |
| `POST /api/models/folder` | Choose the models folder by path; remembered in `models_dir.txt` |
| `POST /api/models/pick-folder` | Open the native folder dialog for the models folder or a download destination |
| `GET /api/tools` | Every known tool with `default_active`, `available`, `requires_approval` |
| `POST /api/tools/toggle` | Turn one tool on or off for the workspace |
| `GET /api/presets` | Shipped presets and their tool policy |
| `GET /api/thinking` | Thinking levels this model can distinguish, with descriptions |
| `GET /api/agent/mode` | Resolved preset and where it came from (`pinned`, `message`, `remembered`, `workspace`, `default`) |
| `GET /api/system/resources` | CPU, RAM and GPU readings |
| `GET /api/sessions` | List sessions |
| `POST /api/sessions` | Create a session |
| `GET /api/sessions/{id}` | One session with its stored turns |
| `DELETE /api/sessions/{id}` | Delete a session |
| `GET /api/sessions/{id}/messages` | Messages of a session, newest first within the history budget |
| `POST /api/sessions/{id}/messages` | Append a message |
| `GET /api/sessions/{id}/run` | The newest run state for the session |
| `GET /api/sessions/{id}/context` | Derived session memory and checkpoint |
| `GET /api/context/usage` | Context usage by layer and headroom |
| `GET /api/files` | List a workspace folder |
| `GET /api/files/raw` | Serve a workspace file (for the reading pane) |
| `GET /api/workspace` | Current workspace and its summary |
| `POST /api/workspace` | Switch workspace |
| `GET /api/workspace/recent` | Recent folders, newest first, existing only |
| `POST /api/workspace/pick` | Open the native folder picker |
| `GET /api/tasks` | Durable tasks snapshot |
| `GET /api/tasks/{id}` | One task view |
| `POST /api/tasks/{id}/control` | Pause, resume, cancel or reload a task |
| `POST /api/feedback` | Send feedback (local file or GitHub issue; see `feedback.rs`) |
| `POST /api/shutdown` | Unload the engine and stop the server |
| `GET /ws` | WebSocket upgrade — the live channel |

The WebSocket vocabulary is documented in [PROTOCOL.md](PROTOCOL.md).

## Configuration

Read once at startup by `AppConfig::from_env` (`crates/jynuu-core/src/config.rs`);
the handful of turn and feedback settings are read when used.

| Variable | Default | Meaning |
|---|---|---|
| `JYNUU_PORT` | `8731` | HTTP and WebSocket port |
| `JYNUU_HOST` | `127.0.0.1` | Bind address |
| `JYNUU_WORKSPACE` | `./agent_workspace` | Workspace root; an explicit value is not overridden by the remembered folder |
| `JYNUU_MODELS_DIR` | `./models` if it exists, else `<data_dir>/models` | Where GGUFs live |
| `JYNUU_DATA_DIR` | OS data dir + `/jynuu` | Sessions, runs, tasks, workspace memory |
| `JYNUU_UI_DIST` | `./ui/dist` | Built UI to serve |
| `JYNUU_LLAMA_SERVER` | vendor runtime folder (`bin-cuda` / `bin-rocm` / `bin-vulkan`, or `bin-cpu` in the CPU build), then `bin/`, then `PATH` | The `llama-server` executable |
| `JYNUU_MODEL` | discovered | Explicit GGUF path; else `last_model.txt`; else the catalogue's preferred file in the models dir |
| `JYNUU_CONTEXT` | `32768` | Context window requested; clamped to `MAX_CONTEXT` (262144) and to what RAM can hold |
| `JYNUU_GPU_LAYERS` | `99` | `-ngl` for the engine |
| `JYNUU_CPU_ONLY` | off (always on in the `cpu-only` build) | CPU and RAM only: no layer, KV cache or host op goes to a device, and the child cannot see one |
| `JYNUU_THREADS` | engine decides | `-t` for the engine; `0` or unset counts physical cores, capped at `MAX_THREADS` (8) |
| `JYNUU_MOCK_MODEL` | off | Use the canned mock engine |
| `JYNUU_ALLOW_ANY_MODEL` | off | Skip the pinned-model gate (development only) |
| `JYNUU_REASONING_EFFORT` | `xhigh` | Default thinking level: `off`, `low`, `medium` or `xhigh`; the composer overrides per message |
| `JYNUU_DRAFT_MODEL` | unset | A smaller same-architecture GGUF to speculate with; must be an existing file |
| `JYNUU_MAX_CALLS_PER_TURN` | unlimited | Optional call ceiling for a turn; zero is ignored |
| `JYNUU_TURN_WALL_CLOCK_SECS` | unlimited | Optional wall-clock ceiling for a turn; zero is ignored |
| `JYNUU_AGENT_STEP_NOTES` | on | `0` disables the short step notes the planned path asks the model for |
| `JYNUU_FEEDBACK_REPO` | `GGUFloader/jynuu` | Repository a GitHub-issue feedback goes to |
| `JYNUU_FEEDBACK_TOKEN` (or `GITHUB_TOKEN`) | unset | When set, feedback is filed as a GitHub issue instead of written locally |
| `JYNUU_SERVER_LISTENING` | printed | Set by the server on stdout once listening; read by launchers |
| `JYNUU_SOFFICE` | found on `PATH` / usual install folders | `soffice` for `scripts/render-check.sh` and `scripts/render-check.ps1` |
| `JYNUU_REQUIRE_UI` | `0` | `init.sh`: treat a skipped UI check or build as a failure |

Boolean variables accept `1`, `true`, `yes` or `on` (case-insensitive).

## The model, the catalogue and the engine

- **Catalogue.** `jynuu-core/src/catalog.rs` owns which models exist, which
  files each one is, the download URLs and the preference order. A model is a
  *set of files* — a 35B GGUF ships in shards and llama.cpp opens only the
  first — so the gate accepts only the first shard, the picker shows one row per
  model, and a model is present only when every file is. The shipped model is
  Qwen4 35B A3B `UD-Q4_K_M` in two shards.
- **Identity.** `profile::profile_for` reads the GGUF header and the chat
  template. A template that never mentions `reasoning_effort` ignores the
  setting, so `/api/thinking` offers only the levels the model can tell apart
  and the engine sends no switch the template does not read. The profile also
  carries the size tier that bounds plan steps and replayed history.
- **Sizing before launch.** `hardware::fit_context` gives the KV cache a share
  of the RAM left after the weights; the smaller of that and `JYNUU_CONTEXT`
  becomes `-c`. Weights that do not fit are refused with the shortfall instead
  of being paged in. An MoE model is planned rather than merely sized
  (`resource_planner.rs`): where the experts live is the question, and a dense
  model falls through to the simpler gate. Threads default to the physical core
  count capped at 8; a typed count wins.
- **Engine flags.** `llama_server.rs` passes `--host`, `--port`, `-c`, `-fa`,
  `--jinja`, `-ngl`, `-t` (and the thinking ceiling). Sampling is the model
  card's: thinking/answer at temperature 1.0, agent JSON at 0.6 with a small
  repetition penalty, instruct at 0.7; `min_p` is passed explicitly because
  llama.cpp's own default would truncate the distribution the card specifies.
- **Thinking.** `ReasoningEffort` has four levels with fixed budgets (`off` 0,
  `low` 256, `medium` 768, `xhigh` 2048 tokens). `off` travels as
  `enable_thinking: false` because the template validates `reasoning_effort`
  against three values only. `budget_for` adds the level's thinking budget on
  top of each call's purpose budget; the engine is started with the ceiling, so
  no call can think past it.
- **Warm prefix.** After a model reports ready, `warm.rs` reads the shared
  system prefix into the engine's prompt cache while the window still says
  "loading", so the first message does not wait for a cold prefill.

## Build, checks and packaging

```powershell
cargo check --workspace
cargo test --workspace
cd ui; cargo check --target wasm32-unknown-unknown
cd ui; cargo test
cd ui; trunk build --release
```

`./init.sh` runs the Rust checks, the native UI tests and, when the tools are
installed, the wasm check and the release UI build; `JYNUU_REQUIRE_UI=1` makes a
skip a failure. `cargo tauri build` packages the desktop app and refuses a
release build while `ui/dist` still holds the placeholder — build the UI first.
The installer ships the server and the UI (`ui/dist` as a Tauri resource; see
`docs/DEVELOPMENT.md` for the GitHub Linux packages workflow); the weights and
`llama-server` are fetched on the target machine into `models/` and `bin/`,
which keeps the Linux bundle small. `scripts/package-desktop.ps1` builds two
full Windows installers instead: CPU (`--features cpu-only`, complete
`bin-cpu/` runtime) and CUDA (`gpu-cuda`, complete `bin-cuda/` runtime with
`ggml-cuda.dll`, cudart, cuBLAS and cuBLASLt), each compiled with its own
product name and bundled runtime.

See [DEVELOPMENT.md](DEVELOPMENT.md) for the full command set and the
benchmark binaries.
