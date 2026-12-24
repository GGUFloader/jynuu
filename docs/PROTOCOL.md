# Protocol

`jynuu-protocol` is the contract between the server and the UI. Both sides
depend on the same crate, so a field cannot be renamed on one side without the
other failing to compile.

Two channels exist:

- **WebSocket `/ws`** — the live channel: tokens, reasoning, steps, approvals,
  task updates, context usage, background commands, the terminal
  `message_complete`.
- **HTTP `/api/*`** — state reads and commands. The route table is in
  [ARCHITECTURE.md](ARCHITECTURE.md#http-api); the bodies are the same types
  listed here where they overlap.

The WebSocket is JSON text frames. Both directions are internally tagged enums:
every message is an object with `"type": "<snake_case variant name>"` plus its
fields. `Option` fields that are empty are omitted on the wire.

**Stability rule.** The vocabulary is a contract with the UI: add variants and
optional fields, do not rename or repurpose existing ones. `ServerEvent` and
`ClientEvent` are tested to keep their snake_case wire names. Old client names
are accepted as serde aliases: `chat` and `chat_message` for `agent_start`,
`agent_stop` for `stop`, `approve` for `approval_response`.

## Client → server (`ClientEvent`)

| `type` | Fields | Meaning |
|---|---|---|
| `agent_start` | `message`, `workspace?`, `session_id?`, `preset?`, `active_tools?`, `tools_defaults_version?`, `deck_type?`, `doc_type?`, `system_prompt?`, `temperature` (1.0), `max_tokens` (16384), `reasoning_effort?`, `model_path?`, `full_access` (false), `resume` (false) | Start a turn. `full_access` grants this turn unasked access to the workspace folder (commands and mutating git run without a card); it rides the message and is never a standing grant. `resume: true` continues the newest unfinished run of the session instead of planning afresh |
| `stop` | — | Cancel the running turn |
| `approval_response` | `id`, `allowed` | Answer an approval card |
| `document_focus` | `path`, `anchor?` | Point the reading pane at a document |
| `task_control` | `task_id`, `action` | `pause` / `resume` / `cancel` / `reload` a durable task |
| `compact_context` | `session_id?`, `reason?` | Rebuild and record the derived session memory now (or at the next safe boundary while decoding); no model call |
| `memory_action` | `action`, `session_id?`, `entry_id`, `text?` | `pin` / `unpin` / `forget` / `supersede` one derived memory entry |
| `annotate_context` | `session_id?` | Ask for one bounded, source-linked optional note |
| `ping` | — | Liveness check; answered with `pong` |

Example:

```json
{ "type": "agent_start", "message": "Summarise NOTES.md", "session_id": "s_…", "preset": "general", "reasoning_effort": "low" }
```

## Server → client (`ServerEvent`)

### Streaming and steps

| `type` | Fields | Meaning |
|---|---|---|
| `token` | `token`, `message_id?`, `call_id?`, `step?` | One answer token |
| `reasoning` | `content`, `message_id?`, `call_id?`, `step?` | Thinking content |
| `tool_call` | `call_id`, `name`, `args` | A tool call started |
| `tool_result` | `call_id`, `tool`, `success`, `result?`, `error?`, `preview?`, `document?` | A tool call settled |
| `progress_announce` | `content` | Live wait status; never a transcript row |
| `progress_note_delta` | `step`, `content` | Incremental step note |
| `progress_note` | `step`, `content` | Completed step note (the model narrating) |
| `progress_tool_call` | `content`, `name`, `args`, `step?` | A timeline row for a tool call |
| `progress_tool_result` | `content`, `tool`, `success`, `result?`, `error?`, `document?`, `step?` | A timeline row for a result |
| `progress_notice` | `content`, `step?` | The process describing itself |
| `progress_step_complete` | `content`, `step?` | A step finished |
| `agent_phase` | `phase?`, `status?`, `plan_step?`, `preset?`, `thinking_budget?`, `effort?` | Phase and thinking status |
| `agent_call_started` | `call_id`, `phase`, `step?`, `status?`, `thinking_budget?`, `effort?` | One model call opened |
| `agent_call_ended` | `call_id` | One model call closed |
| `agent_plan_draft` | `content` | Streaming draft of a plan (planned path) |
| `agent_started` | `preset`, `workspace`, `mode_source`, `message_id` | The turn began |
| `agent_plan_update` | `phase?`, `plan`, `goal` | The plan changed |
| `agent_stopped` | `reason?` | The turn was stopped |
| `agent_complete` | `plan`, `phase_log` | The run ended with its plan |
| `message_complete` | `message_id`, `content`, `tokens_used`, `duration_ms`, `cancelled`, `paused`, `plan?`, `plan_goal?` | Terminal event of a turn; `paused` means it stopped at a limit with work left and the run can be resumed |
| `error` | `message` | An error to show |
| `done` | — | End of a stream |
| `heartbeat` | `ts` | Keep-alive |
| `pong` | `ts` | Answer to `ping` |

### Approvals and documents

| `type` | Fields | Meaning |
|---|---|---|
| `tool_approval` | `id`, `call_id`, `tool`, `args`, `preview?`, `description?` | Ask the user to allow a call; `preview` is a `DiffPreview` |
| `approval_response` | `id`, `allowed` | Echo of the answer |
| `document_screen` | `path`, `anchor?`, `anchor_name`, `quote` | Show a document location in the reading pane |
| `document_focused` | `path`, `anchor?` | The reading pane moved |

### Model, workspace and tasks

| `type` | Fields | Meaning |
|---|---|---|
| `model_status` | `status` (`ModelStatus`) | Loaded model, context, backend, error, thinking support |
| `model_download` | `state`, `downloaded`, `total?`, `message?`, `model?`, `file?` | Download progress; `state` is `started` / `progress` / `done` / `error` / `cancelled` |
| `workspace_changed` | `path` | The workspace root changed |
| `tasks_snapshot` | `tasks` | Every durable task, newest first (sent on connect) |
| `task_updated` | `task` | One task view changed |
| `background_command` | `id`, `command`, `session_id?`, `status`, `exit_code?`, `output_preview?`, `output_path?`, `message` | A background command started or settled; `status` is `running` / `completed` / `failed` / `cancelled`, or `interrupted` when the app stopped while it ran (loaded from the job file on restart) |

### Context and memory

| `type` | Fields | Meaning |
|---|---|---|
| `context_usage` | `usage` (`ContextUsage`) | Measured use of the latest admitted call |
| `context_compacted` | `session_id`, `reason`, `message`, `changed`, `usage` | The derived memory was rebuilt |
| `memory_updated` | `session_id`, `entries`, `message` | Memory entries after a manual action |
| `context_note` | `session_id`, `note?`, `message` | Outcome of an optional-note request; `note` is present only when it passed validation |

## Core types

### `Plan` and `PlanStep`

```rust
pub struct Plan {
    pub goal: String,
    pub steps: Vec<PlanStep>,
    pub deliverables: Vec<Deliverable>, // default empty
    pub remaining: Vec<String>,         // default empty
    pub scope: Vec<String>,             // default empty
}
```

- `deliverables` — files the request requires (`path`, `note`). A run that did
  not produce them fails instead of answering.
- `remaining` — work that did not fit in this batch, one short line each.
- `scope` — the paths a run is allowed to touch when it declared any (a
  fan-out). A step naming anything else is refused before it runs.

```rust
pub struct PlanStep {
    pub number: usize,                 // 1-based, renumbered after a drop
    pub description: String,
    pub tool: Option<String>,          // None on the answer step
    pub parameters: Value,
    pub status: StepStatus,
    pub result: Option<String>,
    pub error: Option<String>,
    pub added_in_replan: Option<u32>,
    pub replan_reason: Option<String>,
    pub superseded_in_replan: bool,
    pub acceptance: Option<Acceptance>,
    pub verification: Option<String>,  // "l1" or "none"
    pub evidence: Option<String>,      // one line the report quotes
    pub attempts: u32,                 // omitted when <= 1
    pub parent: Option<usize>,         // owning node, by number
    pub depth: u8,                     // 0 at top level
    pub kind: NodeKind,
}
```

`StepStatus`: `pending`, `running`, `done`, `failed`, `skipped` (dropped as
unrunnable before it ran), `superseded` (replaced by a re-plan). `skipped` and
`superseded` are retired, not unfinished.

`NodeKind`: `call` (one tool call), `branch` (a task whose children are drafted
when the run reaches it), `loop` (a loop code expands over a resolved list).

`Acceptance` is an internally tagged enum of environment checks derived from
`(tool, parameters)` — for example `file_ends_with { path, value }`,
`file_contains { path, value }`, `file_replaced { path, value, removed }`,
`file_missing { path }`, `file_produced { path, min_bytes }`. It is never
authored by the model.

### Tools, presets, modes

```rust
pub struct ToolInfo {
    pub name: String,
    pub description: String,
    pub category: String,
    pub default_active: bool,   // active in a fresh workspace, or forced on
    pub available: bool,        // implemented by this build
    pub requires_approval: bool,
}

pub struct PresetInfo {
    pub id: String,
    pub name: String,
    pub description: String,
    pub max_steps: usize,
    pub allowed_tools: Vec<String>,
    pub blocked_tools: Vec<String>,
}

pub struct ModeInfo {
    pub preset: String,
    pub source: String,              // "pinned" | "message" | "remembered" | "workspace" | "default"
    pub counts: BTreeMap<String, usize>,
}

pub struct ThinkingLevel {
    pub id: String,                  // "off" | "low" | "medium" | "xhigh"
    pub name: String,
    pub description: String,
    pub default: bool,
}
```

### Model, documents, sessions

```rust
pub struct ModelStatus {
    pub loaded: bool,
    pub path: Option<String>,
    pub label: Option<String>,
    pub quant: Option<String>,
    pub context: Option<u32>,
    pub gpu_layers: Option<i32>,
    pub backend: Option<String>,
    pub vram_used_gb: Option<f64>,
    pub error: Option<String>,
    pub thinking_supported: Option<bool>, // None: nothing loaded; Some(false): model has no switch
}

pub struct DocumentRef {
    pub path: String,
    pub anchor: Option<u32>,         // page/paragraph number, never a guess
    pub anchor_name: String,         // "page" | "paragraph" | ""
    pub quote: String,               // a substring of the file's own text
}

pub struct DiffPreview {
    pub path: String,
    pub diff: String,
    pub added: usize,
    pub removed: usize,
}

pub struct SessionSummary {
    pub id: String,
    pub title: String,
    pub workspace: String,
    pub mode: String,
    pub created_at: String,
    pub updated_at: String,
}

pub struct StoredMessage {
    pub id: String,
    pub session_id: String,
    pub role: String,
    pub content: String,
    pub plan: Option<Plan>,
    pub plan_goal: Option<String>,
    pub paused: bool, // the reply is a turn that paused at a limit
    pub steps: Value,
    pub created_at: String,
}

pub struct ActivityRow {
    pub kind: String,                // "tool_call" | "tool_result" | "note" | "notice" | "step" | "thinking"
    pub content: String,
    pub tool_name: Option<String>,
    pub success: Option<bool>,
    pub step_number: Option<usize>,
    pub document: Option<DocumentRef>,
}
```

### Context and memory

```rust
pub struct ContextUsage {
    pub engine_revision: u64,
    pub window: u32,                 // fitted per-sequence capacity
    pub input: usize,                // measured size of the latest admitted request
    pub generation_reserved: usize,  // kept for the reply
    pub margin: usize,               // safety reserve
    pub target: usize,               // repack target
    pub headroom: usize,             // live input room left
    pub tokens_by_layer: Vec<ContextLayer>, // { name, tokens }
    pub count_method: String,
    pub checkpoint_revision: u64,
    pub recovered: bool,
    pub reason: String,
    pub stale: bool,                 // describes the last admitted call, not one in progress
    pub pending: Option<String>,
}

pub struct MemoryEntry {
    pub entry_id: String,
    pub text: String,
    pub kind: String,
    pub pinned: bool,
    pub forgotten: bool,
}

pub struct OptionalContextNote {
    pub checkpoint_revision: u64,
    pub text: String,
    pub sources: Vec<String>,        // default empty
}
```

`MemoryAction`: `pin`, `unpin`, `forget`, `supersede`. A manual action never
edits the transcript: pin gives a fact priority, unpin removes it, forget
removes the fact from the current view and invalidates what depended on it, and
supersede replaces it with the user's correction.

### Durable tasks

```rust
pub struct TaskView {
    pub id: String,
    pub session_id: String,
    pub request: String,
    pub objective: String,           // may be narrower than request once evidence arrives
    pub status: String,              // created | running | waiting_for_approval | waiting_for_user |
                                     // paused | verifying | completed | failed | cancelled
    pub jobs: Vec<JobView>,
    pub requirements: Vec<RequirementView>,
    pub counts: TaskCounts,          // total, succeeded, failed, running, waiting, blocked, skipped
    pub budget: TaskBudgetView,      // limits and spent: wall, calls, tool ops, verifications, segments
    pub blocked_on: String,
    pub created_at: u64,
    pub updated_at: u64,
}
```

`JobView`: `id`, `description`, `tool?`, `status`, `depends_on`, `priority`,
`attempts`, `max_attempts`, `evidence?`, `error?`, `ms`, `approval_preview?`.
`RequirementView`: `id`, `text`, `met`, `evidence?`.

A `TaskView` is a view, not the task: the stored task also carries each job's
arguments and approved signature, none of which crosses the socket. It has no
method that mutates anything, which is why the scheduler cannot be driven from
the window — the window sends `task_control` and the server decides.

`TaskAction`: `pause`, `resume`, `cancel`, `reload`.

## A turn on the socket

```
client → agent_start
server → agent_started
server → agent_phase / agent_call_started
server → reasoning*, token*                (thinking and the action call)
server → agent_call_ended
server → progress_tool_call
server → tool_approval                     (only when the call needs approval)
client → approval_response
server → tool_result / progress_tool_result
server → progress_step_complete
        … one action per iteration …
server → agent_plan_update                 (the step log changed)
server → agent_complete
server → message_complete                  (terminal; content is the reply)
```

While a turn runs the server may also emit `context_usage`,
`context_compacted`, `memory_updated`, `context_note`, `background_command`,
`task_updated`, `tasks_snapshot` and `heartbeat`. `stop` from the client ends
the turn with `message_complete { cancelled: true }`. A turn that pauses at a
limit (model calls, wall clock or context) ends with
`message_complete { paused: true, cancelled: false }`; the work stands and the
run stays resumable.

## Tests that pin the contract

`crates/jynuu-protocol/src/lib.rs` holds the wire tests: snake_case names are
stable (`wire_names_are_snake_case_and_stable`), a `PlanStep` round-trips with
its re-plan and acceptance fields (`plan_step_round_trips_with_replan_fields`),
a step written before a field existed still loads
(`a_step_written_before_the_check_existed_still_loads`), and legacy client
names still parse (`legacy_client_names_still_parse`). When you add a variant,
add its wire name to the test rather than trusting the derive.
