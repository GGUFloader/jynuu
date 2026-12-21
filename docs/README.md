# Jynuu documentation

![The Jynuu window](images/window.png)

Jynuu is a local-first desktop agent that runs one model at a time from a
catalogue — Qwen4 35B A3B — and works inside one folder the user chooses. It
reads, edits, refactors, builds and tests source code, runs git, builds
`.pptx`, `.docx` and `.xlsx` documents, and streams every step it took beside
the answer.

The whole app is in this repository: a Rust workspace, a Leptos UI compiled to
WebAssembly, a Tauri desktop shell and the agent that drives them — one
implementation, written in Rust.

## Where to read what

| Document | What it answers |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | What the pieces are, how a request travels through them, where state lives, the HTTP API and the environment variables |
| [AGENT.md](AGENT.md) | How a turn runs: the tool loop, the planned path, presets, the tool registry, verification, context, loop guard, rollback, durable tasks, workspace memory |
| [UI.md](UI.md) | The Leptos app: components, the window layout and its design tokens, responsive behaviour, assets, building and testing |
| [PROTOCOL.md](PROTOCOL.md) | The wire contract: `ClientEvent`, `ServerEvent`, plan and step types, the HTTP routes |
| [DEVELOPMENT.md](DEVELOPMENT.md) | Requirements, quick start, checks, the benchmark binaries, scripts, and the state files a session keeps |

At the repository root:

| File | What it is |
|---|---|
| [README.md](../README.md) | The landing page: what Jynuu is, requirements, quick start |
| [AGENTS.md](../AGENTS.md) | The map for an agent working in this repository: context budget caps, routing by task, rules that are tested |
| [BENCHMARKS.md](../BENCHMARKS.md), [benchmarks/](../benchmarks/README.md) | Measured context and throughput numbers on the reference machine |
| [SECURITY.md](../SECURITY.md) | How to report a vulnerability |
| [progress.md](../progress.md), [feature_list.json](../feature_list.json) | What the last session did, and what state each feature is in |

## The short version

- **One binary serves everything.** `jynuu-server` (crate `jynuu-api`) is an
  axum server that serves the built UI at `/` and the API under `/api/*` and
  `/ws`. The Tauri window starts the same server on a free port and navigates
  to it, so the browser tab and the desktop window run identical code.
- **One model, one runtime.** `llama-server` from stock llama.cpp runs as a
  managed child process, spoken to over HTTP/SSE. `ModelManager` holds the one
  lock; a second engine is never started.
- **A turn is a model-led tool loop.** One constrained model call chooses one
  tool call or a finish; the tool runs through the same orchestrator as the
  planned path (approvals, sandbox, acceptance probes, backups); the result is
  appended as an observation. The planned path still exists for direct
  questions, deterministic fan-out, rollback and the tests.
- **Verification is derived from code, not written by the model.** A step is
  `Done` when a probe of the environment says so, and the run ends with a
  report computed from its own steps.
- **Code and documents are both first-class.** A workspace with source files
  or a project manifest resolves to the `code` preset; `run_tests`, `git`,
  `code_outline` and the code/refactor/debug/quick_fix/full_stack/code_review
  presets sit beside the `jynuu-office` writers. In a code workspace an office
  preset keeps the shell instead of losing it.
- **State is split by owner.** Conversations live in SQLite under the data
  directory; a run's resume point lives in `runs/<id>/`; a durable task lives in
  `tasks/<id>/`; what was learned about a folder lives in `workspace-memory/`.
  The workspace holds only the user's files, `.jynuu-tools.json` and
  `.jynuu/shell-output/`.

## Reading order by task

| If you are about to… | Read first |
|---|---|
| Change how a turn behaves | [AGENT.md](AGENT.md), `crates/jynuu-agent/src/turn.rs` |
| Change the planner, tools or presets | [AGENT.md](AGENT.md), `crates/jynuu-agent/src/planner.rs`, `crates/jynuu-core/src/presets.rs` |
| Change the window or its styles | [UI.md](UI.md), `ui/src/components/app.rs`, `ui/style.css` |
| Add or change a message on the socket | [PROTOCOL.md](PROTOCOL.md), `crates/jynuu-protocol/src/lib.rs` |
| Add or change an HTTP route | [ARCHITECTURE.md](ARCHITECTURE.md), `crates/jynuu-api/src/routes.rs` |
| Change the model lifecycle or engine flags | [ARCHITECTURE.md](ARCHITECTURE.md), `crates/jynuu-llm/src/{manager,llama_server,hardware}.rs` |
| Build, test or benchmark | [DEVELOPMENT.md](DEVELOPMENT.md) |

## Keeping these documents true

The caps and budgets described here are the constants in
`crates/jynuu-core/src/config.rs`, and `AGENTS.md` carries the full table with
the symbol that enforces each one. When a number changes in code, change it in
`AGENTS.md` and in the document that explains it in the same commit. A sentence
that names a file or a function is meant to be checked against the file; if it
no longer matches, the sentence is the bug.
