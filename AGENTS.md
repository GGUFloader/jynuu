# AGENTS.md

Jynuu is a local-first desktop agent that runs one model at a time from a
catalogue: Qwen4 35B A3B — the only shipped model. The whole app: an axum
backend, a Leptos UI, a Tauri shell and the agent. No second implementation, no Python.

## Startup Workflow

Read in this order and stop as soon as the task is answerable:

1. This file — the map, not the manual.
2. `progress.md` — what the last session actually ran, and what it left open.
3. `feature_list.json` — the one `in-progress` entry. That is the work.
4. `docs/README.md` — only when the task is about how a subsystem works; it
   indexes the architecture, agent, UI, protocol and development documents.

Before writing code: the file you are about to change and the test that states
its rule. A 200-line window beats a whole-file read; read whole only to edit.

## Context budget

The model has a 32k context; same discipline applies to reading the
repository.

| Block | Cap | Enforced by |
|---|---|---|
| This file | < 20,000 chars | `wc -c AGENTS.md` |
| State files | `progress.md` < 8,000 chars; `feature_list.json` one evidence line per feature | `wc -c progress.md` |
| Conversation replayed/fetched | 24,000 chars, then 4x in bytes | `HISTORY_BUDGET_CHARS`, `SessionStore::list_history` |
| Stored result / thinking | 8,000 / 12,000 chars | `STEP_RESULT_STORE_CHARS`, `THINKING_STORE_CHARS` |
| Command output | 2,000 lines / 50 KiB head+tail; 64,000 observation; full in `.jynuu/shell-output` (20 files, 64 MiB); 120 s / 600 s max, then background; `wait` 270 s | `shell::MAX_*`, `SHELL_OBSERVATION_CHARS`, `background.rs` |
| Evidence page | 1,500-token target / 3,000 max; 240 index; 2.5k/1.5k/400-char blocks, pointer per file | `EVIDENCE_PAGE_*`, `EVIDENCE_INDEX_TOKENS`, `context::pack` |
| Clipped artifacts | 256 KiB/result, 4 MiB/run, 64 MiB global, 16 KiB slice; handles stale on revision change | `ARTIFACT_*`, `context::artifact` |
| Session checkpoint | 600 tokens, 64 entries, 200-char line; coverage cursor; revision-checked commit | `CHECKPOINT_*`, `context::checkpoint` |
| Drafted file body | 12,000 tokens + thinking, 6 a turn | `MAX_TOKENS_DRAFT`, `MAX_DRAFTS_PER_TURN` |
| Draft file shown | 12,000 chars | `DRAFT_CONTEXT_CHARS` |
| Hidden output progress | 300 ms throttle / 1,200-char tail | `OUTPUT_PROGRESS_INTERVAL_MS`, `OUTPUT_PROGRESS_TAIL_CHARS`, `transport::output` |
| Plan workspace listing | 1,200 chars | `WORKSPACE_NOTE_CHARS` |
| `read` | 2,000 lines / 50 KiB per page; 64,000 observation; folded page restored verbatim; working set window-scaled, 96,000 cap | `read::MAX_READ_LINES`, `read::MAX_READ_BYTES`, `READ_OBSERVATION_CHARS`, `CONTEXT_FILE_CONTEXT_CHARS`, `CONTEXT_FILE_EXCERPT_MIN_CHARS`, `MAX_EXTRACT_CHARS` |
| Acceptance probe on a step | 240 chars | `ACCEPTANCE_EVIDENCE_CHARS`, `acceptance::apply` |
| Fan-out items per turn | 256 | `FANOUT_MAX_ITEMS`, `Fanout::split` |
| Tasks per request / task plans | 8 / 2 | `MAX_TASKS`, `planner::task_goals`; `BRANCH_DRAFTS`, `agent::draft_branch` |
| Steps one task may plan | its share of the turn | `branch::share` |
| Calls per turn / wall clock | unlimited; env or `run.call_ceiling` sets a cap | `MAX_MODEL_CALLS_PER_TURN`, `TURN_WALL_CLOCK_SECS`, `meter::Meter` |
| Events log rotate / runs kept | 1 MiB / 20 | `EVENTS_MAX_BYTES`, `RUN_STATE_KEEP`, `run_state::prune` |
| Job attempts | 3 | `RETRIES_PER_JOB`, the ladder in `agent::run` |
| Size-refusal retries | 2 | `MAX_SIZE_REFUSAL_RETRIES`, `agent::draft_plan` |
| Identical failures / repeated successes: speak / refuse | 2 / 3 | `LOOP_ADVISE_AT`, `LOOP_REFUSE_AT`, `REPEAT_ADVISE_AT`, `REPEAT_REFUSE_AT`, `loopguard::{before_call,repeat_verdict}` |
| Look-only streak | 5; read-only shell lines count | `LOOK_ONLY_STREAK`, `loopguard::is_look`, `shell::reads_only` |
| Stalled rounds / progress review | 2; review 300 tokens, 12 rows | `STALL_ROUNDS`, `PROGRESS_REVIEW_TOKENS`, `REVIEW_ROWS`, `loopguard::after_review`, `progress::review` |
| Truncated action reply | 2 continuations, then stop | `TRUNCATION_CONTINUATIONS`, `turn::ask_action` |
| Plan batch growth | 3x preset step budget | `REPLAN_MAX_GROWTH`, `replan::check_batch` |
| Regressions before rollback | 3 | `ROLLBACK_AFTER_REGRESSIONS`, `rollback::after_job` |
| Re-probes / backups per job | 4 | `REGRESSION_REPROBE_CAP`, `rollback` |
| Masking epoch: steps / early-end share | 10 / 60% | `MASK_WINDOW_TURNS`, `MASK_EPOCH_TOKEN_FRACTION`, `context::Epoch` |
| Recitation at call end | 400 chars | `RECITATION_CHARS`, `context::recitation` |
| Task jobs / workers / segment clock | 500 / 4 / 1 h | `TASK_MAX_JOBS`, `TASK_WORKERS`, `TASK_SEGMENT_WALL_CLOCK_SECS` |
| Job result / evidence inline | 4,000 / 400 chars | `TASK_RESULT_INLINE_CHARS`, `TASK_EVIDENCE_CHARS` |
| Checkpoints/tasks/events/cancel | 8 / 40 / 1 MiB / 2 s | `TASK_CHECKPOINTS_KEEP`, `TASK_STORE_KEEP`, `TASK_EVENTS_MAX_BYTES`, `TASK_CANCEL_GRACE_MS` |
| Workspace memory | 4k files / 2 MiB / 30k chunks / 400 knowledge / 800-char / 96 sync / 64 rehash / 8 hits / 2.4k evidence | `MEMORY_*`, `workspace_memory/` |
| Context pressure | margin ceil(W/16) in 512..2048; target 65%, trigger 85%, recent min(3072,I/6), stub 240, pinned <= history/3 | `CONTEXT_*`, `HISTORY_PINNED_SHARE`, `context::{budget,compress}` |
| Summary compaction (OpenCode 2.6.4) | ceiling W - max(15%, 16k); keep min(15k, 40% ceiling); clip 2,000; tool output 1,250; retry 0.85/0.7/0.5/0.35 | `context::compaction` |
| Context recovery | one retry <=75% previous, no streamed output, answer reserved | `meter::retry_allowed`, `AdmittingEngine::with_retry` |
| Context controls | usage/headroom; compact/pin/unpin/forget; notes off (512/6x400) | `ContextPolicy`, `context_control`, `checkpoint` |

- **Select, do not dump.** Narrow search, then a line window.
- **Compress on write.** A finding read again goes into `progress.md` as one line with its command.
- **Name, do not paste.** Reference `path:line`; a paste spends the context twice.
- **Caps live in code.** Raising one means changing `jynuu-core/src/config.rs`
  and this table in the same change; a cap that exists only here is a comment.
- **One fact, one owner.** `feature_list.json` owns status/evidence,
  `progress.md` owns what a session did/decided and what is next, `docs/` owns
  how the system works. The others name the id; two copies will disagree.
- **Route by task, not by curiosity:**

| Task | Read first | Leave alone |
|---|---|---|
| Model lifecycle, RAM, GPU | `crates/jynuu-llm/src/{llama_server,manager}.rs` | `ui/`, `crates/jynuu-office` |
| A turn's behaviour | `crates/jynuu-api/src/ws.rs`, `crates/jynuu-agent/src/{turn,agent}.rs` | `src-tauri/`, `bin/` |
| Planner or tools | `crates/jynuu-agent/src/{planner,orchestrator}.rs` | `crates/jynuu-store` |
| Fan-out, acceptance, report | `crates/jynuu-agent/src/{fanout,acceptance,report}.rs`, `crates/jynuu-core/src/fanout.rs` | `crates/jynuu-office` |
| A run's state, resume, the events log | `crates/jynuu-agent/src/run_state.rs` | `crates/jynuu-store` (a run is not a conversation) |
| A durable task, its jobs, the scheduler, a crash | `crates/jynuu-agent/src/task/`, `tests/crash.rs` | `crates/jynuu-llm` |
| Pause, resume, cancel from the window | `task/service.rs`, `jynuu-api/src/{ws,recorder}.rs` | `agent.rs` |
| Documents | `crates/jynuu-office/src/{deck,docx,workbook}.rs` | `models/`, `target/` |
| UI | `ui/src/components/app.rs`, `crates/jynuu-protocol/src/lib.rs` | `crates/jynuu-office` |
| Launcher, ports, env | `crates/jynuu-core/src/config.rs` | `ui/` |
| Thinking control, model tier | `crates/jynuu-core/src/{profile,gguf}.rs` | `crates/jynuu-office` |
| Which models exist, download, shards | `crates/jynuu-core/src/catalog.rs` | `crates/jynuu-office` |
| Engine flags, RAM, threads | `crates/jynuu-llm/src/{hardware,llama_server}.rs` | `ui/` |
| Code work, mode routing, triage | `crates/jynuu-agent/src/tools/code.rs`, `jynuu-core/src/{modes,triage,presets}.rs` | `crates/jynuu-office` |
| What a folder is, and what was learned about it | `crates/jynuu-agent/src/workspace_memory/` | `crates/jynuu-store` |

## Layout

| Path | What lives there |
|---|---|
| `crates/jynuu-protocol` | the wire contract: `ServerEvent`, `ClientEvent`, `Plan`, `ToolInfo` — one enum, both sides |
| `crates/jynuu-core` | config, the model catalogue (`catalog.rs`: families, shards, download URLs), presets, mode resolution, token cleaner, GPU probe |
| `crates/jynuu-llm` | `InferenceEngine`, the `llama-server` child, mock engine, `ModelManager` |
| `crates/jynuu-store` | SQLite sessions, messages, plans, activity |
| `crates/jynuu-agent` | planner → (agent ⇄ tools) → answer, registry, transport, tools, durable tasks (`task/`), workspace memory |
| `crates/jynuu-office` | `.pptx` / `.docx` / `.xlsx` / PDF writers and the package validator |
| `crates/jynuu-api` | axum routes, `/ws`, static UI, SPA fallback |
| `docs/` | the documentation set (`README.md` is the index) and its screenshot |
| `ui/` | Leptos CSR app, its own workspace, built by `trunk` |
| `src-tauri/` | desktop shell that starts the server and points a window at it |
| `scripts/` | `fetch-llama-server`, `fetch-model`, `dev`, `setup`, `render-check` (`.ps1` / `.sh`) |
| `assets/brand/` | the Jynuu logo (`jynuu-logo.png`), square icon (`jynuu-icon.png`) and `.ico` |
| `ui/assets/` | web-sized brand files copied into `ui/dist` by trunk: `jynuu-icon.png`, `jynuu-logo.png`, `jynuu-mark.png` (rail brand head), `jynuu-hero.png` (empty-state art, the full transparent logo), `waves.svg` / `waves-rail.svg` (workspace and rail background ribbons) |

The product is **Jynuu**: `APP_NAME` in `crates/jynuu-core/src/config.rs`, the
Tauri `productName`/`identifier` (`com.jynuu.desktop`), and the UI title. Every
env var is `JYNUU_*`, the data dir is `%APPDATA%/jynuu`, the per-workspace tool
config is `.jynuu-tools.json`, and workspace scratch is `.jynuu/`. **GGUF stays
where it names the model file format** (`crates/jynuu-core/src/gguf.rs`, `.gguf`
paths, `llama-gguf-split.exe`); it is not a brand token.

## How the app works

- One binary serves everything; the Tauri window and the browser tab run the
  same UI against the same API.
- A normal turn is a model-led tool loop (`Agent::run_loop` in `turn.rs`): one
  constrained action call chooses one tool call or a finish, and the result is
  appended as an observation. No plan is written before the work. Direct
  questions and deterministic fan-out keep the planned path (`Agent::run`), and
  the planned path stays for rollback and its tests.
- A plan is a tree; the unit of late planning is the branch. Later tasks are
  `Branch` nodes drafted when the run reaches them, with that task alone in
  view. `branch::graft` inserts children *immediately after* their branch, so no
  earlier step is renumbered and a `STEP_<n>.result` binding keeps its meaning.
- **A turn runs one node at a time; a task does not.** The scheduler in `task/`
  runs independent *tool* jobs concurrently (`TASK_WORKERS`), with claims that
  keep two writes of one file apart and one `Inference` claim that serializes
  every decode. The model is still called on one path: a job never starts a
  second engine, and a job the controller has not decided yet is not a job the
  scheduler may run.
- A step may name `STEP_<n>.result` as a parameter's value: the whole result of
  an earlier finished step, substituted when the step runs (`bindings`). It is
  how a plan names text an earlier step produced before the anchor exists.
- Evidence is scoped to the node: a call inside a task sees that task's results,
  the results its parameters name, every failure from any task, and one digest
  line per other task (`context::scope_of`). The masking window moves only at a
  node boundary (`Epoch::at_boundary`), so the engine's prefix cache survives.
- A turn is bounded by calls and the clock, not by steps. `meter::Meter` counts
  through `MeteredEngine`, which only counts - a refusal would arrive as an
  error inside a retry ladder that does not understand it. One call is reserved
  for the answer (`work_room`). A ceiling ends the turn as `RunStatus::Stopped`:
  not done, not failed, resumable. A *task* has its own cumulative budget
  (`TaskBudget`) that a resume never resets.
- Reads run, edits run, `shell` and mutating `git` calls wait for
  approval, and the card carries the diff the call would apply. One exception,
  chosen per message: `full_access` lets commands and deletions in *this* folder
  run unasked, is shown in red while on, and resets on a folder change.
- Every path is resolved against the workspace root; escapes are refused.
- Two kinds of work share one agent. A workspace holding source code resolves to
  `code` rather than an Office preset, because every Office preset blocks the
  shell and "make a deck from this repo" is one turn of a session that also
  compiles. `presets::blocked_for` lifts that block when an Office mode is named
  in a code workspace.
- `llama-server` is a managed child spoken to over HTTP/SSE. Never start a
  second engine: `ModelManager` owns the one lock.
- That child is not tied to this process on Windows or Unix: the pid file is
  the recovery path. `reap_orphan` kills only a `llama-server` whose parent is
  gone, and the exit hook stops it by pid without waiting on a manager lock.
- `catalog.rs` owns what may be loaded, downloaded and sized. A file belongs to
  a *family*, which is what the gate accepts; a model is a *set of files*,
  because a 35B GGUF ships in shards and llama.cpp opens only the first. The gate
  refuses any shard but the first, the picker shows one row per model, and a
  model is present only when every file is.
- The engine is sized before it starts: `hardware::fit_context` gives the KV
  cache a share of the RAM left after the weights; the smaller of that and
  `JYNUU_CONTEXT` is what `-c` gets. Weights that do not fit are refused with
  the shortfall, not paged. Threads are the physical core count capped at
  `MAX_THREADS`; a typed count wins. Weights are `catalog::model_bytes`, which
  adds the shards up.
- The model says what it can be asked for. `profile::profile_for` walks the GGUF
  header (`gguf::read_header`) and reads the chat template: one that never
  mentions `reasoning_effort` ignores the setting, so `/api/thinking` offers only
  the rungs the model can tell apart. The profile also carries the size tier.

## Rules that are tested

- **No Python.** No tool, script, build step or doc may need an interpreter or a
  `pip` package. `registry::tests::nothing_shipped_needs_a_python_interpreter`
  enforces it, and `run_python` must not come back.
- **Documents are the point.** The writers emit real OOXML/PDF with no
  third-party library, and each validates its output the way a viewer does
  (`jynuu_office::ooxml::problems`), deleting what a viewer would repair.
- **The WebSocket vocabulary is stable.** `jynuu-protocol` is a contract with
  the UI; add variants, do not rename or repurpose them.
- **Tools are listed even when missing.** Unported tools appear in `/api/tools`
  with `available: false` so Settings can explain the gap.
- The tool surface is gated four ways (defaults, presets, UI `active_tools`,
  approvals) — `registry::tests::*_reach_the_model_through_all_four_gates` are
  the reference.
- **The tool surface is the ported OpenCode set.** `opencode::tools()` ships
  read, write, edit, patch, grep, glob, shell and the rest; `RETIRED_TOOLS`
  names the legacy tools it replaces, skipped in `ToolRegistry::new`.
- **A deletion is undoable.** `delete_file` backs the file into `_backups`
  first, so `restore_file` can undo it; it is also the one write that asks,
  because a deletion has no diff to read.
- **Memory is spent on purpose.** Tests cover the history budget and the file
  read cap, so an uncapped path is a failing build, not a slow afternoon.
- **A plan carries intent; a body is written when the step runs.** A tool naming
  `Tool::drafted_parameter` may be planned without it, and `agent::draft_step`
  writes it against `MAX_TOKENS_DRAFT`. `planner::validate_call` reads the tool's
  schema for what is required and exempts only that.
- **A failed step is evidence.** `collect_evidence` reports it with its error,
  so the answer cannot describe work that did not happen; a failed call is
  rewritten once by `planner::repair_after_failure`, never re-run with the
  arguments that just failed.
- **A model is all of its files.** A download writes `.part` and renames when
  the body is whole; a model with a file missing is refused by name.
  `catalog::tests`, `download::tests`.

## Checks

`./init.sh` runs the Rust half and skips optional UI steps with a named reason,
so a missing `trunk` never hides a test failure. Setting `JYNUU_REQUIRE_UI=1`
makes a skip a failure: exit 0 has to mean "checked", not "not installed".

```bash
./init.sh
```

```powershell
cargo test --workspace
cargo check --workspace
cd ui; cargo check --target wasm32-unknown-unknown
cd ui; trunk build --release
.\scripts\render-check.ps1 -Path .\agent_workspace
```

The last line is optional: with LibreOffice it renders every Office file to PDF
and fails on an empty one; without it, it reports a skip. Validation proves a
package is self-consistent, not that a viewer draws it.

Tests are headless: no model, no network, no UI. A machine without the GGUF can
run everything with `JYNUU_MOCK_MODEL=1`. The server runs on `127.0.0.1:8731`
(`JYNUU_PORT`), the workspace defaults to `./agent_workspace`
(`JYNUU_WORKSPACE`), and models are looked for in `./models`.

A benchmark number is worth what produced it, so `eval` refuses a stale binary
(`--allow-stale`) or an impossible checker (`--allow-impossible`). The result carries commit, dirty files, model and
build time; a failing task dumps its steps whole. `task-bench` compares
`workers: 1` against `4` over real tools, after warm-up and by median, and
reports no speed-up where work is sequential.

## Definition of Done

A change is done only when all four hold; evidence goes in `progress.md`:

- [ ] The most specific check covering it ran after the last edit, and its exit
      status is quoted rather than summarised.
- [ ] `cargo test --workspace` and `cargo check --workspace` pass, or the one
      failure is named with its output.
- [ ] The rule it encodes is a test; where it cannot be, the reason sits next to
      the code.
- [ ] Any cap, budget or resource invariant it touches is updated in code and in
      the table above, together.

## Stay in scope

- **One feature at a time.** Work on the single `in-progress` entry in
  `feature_list.json`. Anything else you notice becomes a `not-started` entry
  with a `dependencies` edge, not part of this change.
- Scope is the entry's description and its done criteria, not the surrounding
  code: no renames, refactors, dependency bumps or "while I am here" polish.
- A defect found outside the feature is reported with `path:line` and left for
  its own turn.

## End of Session

Before ending, so the next session starts clean and restartable:

1. Set the feature's `status` to `done` and put the command with its result in
   `evidence`.
2. Rewrite the `Current State` and `What's Next` block of `progress.md`. That
   block is the next session's first read.
3. Put what is unfinished in the `What's Next` section of `progress.md`:
   blockers, files, the recommended next step.
4. Stop what you started: no `jynuu-server` or `llama-server` left running, no
   temp files in the tree.

## Conventions

- Keep the existing dependencies and configuration; add a crate or dependency
  only when the feature needs it.
- Prefer a test that states the rule over a comment that describes it.
- Write in the project's voice: plain declarative comments that say why the code
  is shaped this way, not what each line does.
- `docs/` is the documentation set: `ARCHITECTURE.md`, `AGENT.md`, `UI.md`,
  `PROTOCOL.md`, `DEVELOPMENT.md`, indexed by `docs/README.md`. When behaviour
  changes, update the page that describes it in the same change.
