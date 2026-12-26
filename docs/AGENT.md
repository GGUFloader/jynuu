# The agent

The agent is the crate `jynuu-agent`. It turns one user message into tool
calls, checks what those calls changed, and reports what happened. This
document explains how a turn runs, what governs the tool surface, and what
keeps a long job bounded and honest.

Every cap named here is a constant in `crates/jynuu-core/src/config.rs`; the
full table with the symbol that enforces each cap is in `AGENTS.md`.

## Two paths, one safety net

- **The model-led loop** — `Agent::run_loop` (`crates/jynuu-agent/src/turn.rs`)
  — is the live path for a turn. One model call chooses one action: a tool call
  or a finish. The action becomes a real step, runs through the orchestrator,
  and its result is appended to the conversation as an observation. No plan is
  written before the work and no plan JSON is shown to the user.
- **The planned path** — `Agent::run` (`crates/jynuu-agent/src/agent.rs`) —
  keeps `planner → (agent ⇄ tools) → answer`: the planner writes a plan, the
  orchestrator runs it step by step, and the answer comes from the plan's
  answer step. It is what `run_loop` delegates to for a `TurnClass::Direct`
  request (no tool can serve it) and for a deterministic fan-out, and it is the
  path the tests, the benchmark harness and rollback exercise.

Both paths share approvals, the sandbox, backups, acceptance probes,
verification, the report and run-state persistence. The loop records its steps
in a `Plan` too, so the report and verification read one shape.

`class_of` decides the turn class before any model call: `Direct`, `Tool` or
`Complex`. Fan-out detection (`jynuu_core::fanout::detect`) is deliberately
narrow — an append verb, a quoted literal, and a scope resolving to at least
two existing text files — and runs only when `append_line` is active. A miss
falls back to an ordinary turn; a false positive would edit files the user did
not mean, so the detector prefers to miss.

## A turn, step by step

1. **Tool surface.** `ToolRegistry::resolve_active_tools` merges the workspace's
   activation, the client's `requested_tools` and the preset's policy. A preset
   may only narrow activation, never widen it, and the reading tools are
   always in.
2. **Start.** `AgentStarted` is emitted with the preset, workspace and mode
   source. If the run state has resumable jobs, finished steps are restored
   and **re-probed** before they count as done: the state file says what the run
   believed, the environment says what is true.
3. **Engine wrappers.** Calls go through `MeteredEngine` (counts calls and wall
   clock), `AdmittingEngine` (admits a call against the context envelope and
   retries once on an over-size refusal when allowed), and a usage sink that
   reports `ContextUsage` to the UI.
4. **Loop.**
   - At the top of an iteration, context pressure is handled: summary
     compaction (`context::compaction`) when the transcript is near the ceiling,
     and `fold_in_place` (`context::compress`) to fold optional history to its
     stub without moving indices.
   - The action call (`turn::ask_action`) asks for one JSON action under the
     `Purpose::Act` budget. A reply truncated at the output ceiling is continued
     with its partial text up to `TRUNCATION_CONTINUATIONS` (2) times, then the
     turn ends with `OutputTruncated`.
   - `loopguard` checks the call before it runs: the same call failing the same
     way is advised at `LOOP_ADVISE_AT` (2) and refused at `LOOP_REFUSE_AT` (3);
     repeated successful calls are advised at `REPEAT_ADVISE_AT` (2) and refused
     at `REPEAT_REFUSE_AT` (3).
   - The tool runs through the `Orchestrator`: sandbox resolution, approval
     gate, backups before a write, dedupe by call signature, the tool call
     itself.
   - **Acceptance.** `acceptance::apply` derives the check from `(tool,
     parameters)`, probes the environment (never the tool's output or the
     model's reasoning), and only then moves the step to `Done`. A tool with no
     derived check leaves the step unverified rather than done.
   - `rollback.after_job` re-reads checks that passed earlier: a later write
     that breaks one is a regression, and `ROLLBACK_AFTER_REGRESSIONS` (3) in a
     row restores the affected paths from backups.
   - The result is clipped to `STEP_RESULT_STORE_CHARS` (8,000) for the step
     record and the observation budget for the model (`READ_OBSERVATION_CHARS`
     and `SHELL_OBSERVATION_CHARS` are 64,000 so a ported tool's 50 KiB page is
     not clipped twice).
5. **Finish.** The model chooses the finish action; the answer is written from
   the evidence the run actually collected. Before it ends, the run builds:
   - `report::render` — what ran, what failed, from the plan's own steps;
   - `report::missing_deliverables` — declared deliverables the workspace does
     not hold;
   - `contract::Contract::from_plan` and `verification::verify_task` — each
     requirement against the findings of the steps and deliverables that serve
     it;
   - `finish_run` — the run state is committed with a `RunStatus`.

`RunStatus` is `Running`, `Done`, `Failed`, `Cancelled` or `Stopped`. `Stopped`
means a ceiling was reached with work left: not failed, not cancelled, and
resumable. A resume continues the request the run was started for, not the
word "continue".

## Tools

`ToolRegistry::new` (`crates/jynuu-agent/src/registry.rs`) chains
`opencode::tools()` first, then the app's own tool modules, skipping any name
in `RETIRED_TOOLS` (`read_file`, `write_file`, `edit_file`, `edit_files`,
`search_files`, `run_command`) or already registered. `TOOLS_DEFAULTS_VERSION`
is 18; `load_active` adds tools introduced since the workspace's activation
file was written and drops retired names.

### Activation

- **`DEFAULT_ACTIVE_TOOLS`** — forced on in every workspace, because they only
  read: `read`, `list_directory`, `grep`, `glob`, `find_in_document`,
  `find_file`, `open_document`.
- **`ON_BY_DEFAULT_TOOLS`** — on in a fresh workspace and switchable off per
  workspace (`.jynuu-tools.json`): `write`, `edit`, `append_line`, `move_file`,
  `organize_files`, `shell`, `run_tests`, `git`, `wait`, `cancel`,
  `delete_file`, `patch`,
  `code_outline`, `todowrite`, `webfetch`, `websearch`, `skill`, `question`,
  `subagent`, `cd`, `classify`, `folder_read`, `folder_replace`, `merge_folder`,
  `daily_report`, `file_inventory`, `reveal_file`, `save_a_copy`, `export_pdf`,
  `restore_file`, `list_backups`, `create_presentation`,
  `revise_presentation`, `create_document`, `read_document`, `read_workbook`,
  `revise_document`, `create_spreadsheet`, `edit_workbook`, `save_style_guide`.

`UNPORTED_TOOLS` is empty: every tool the catalogue lists is implemented. A
tool that is not implemented would be reported with `available: false` rather
than handed to the model.

### The four gates

The tool surface is gated four ways, and the tests in `registry.rs` check that
each gate is reached through all four:

1. **Defaults** — the activation file and its version.
2. **Presets** — `allowed_tools` / `blocked_tools`, with the code-workspace
   shell floor described below.
3. **The UI's `active_tools`** — what the user switched on in Settings; a preset
   can narrow it, never widen it.
4. **Approvals** — a call that needs approval waits for `ApprovalResponse`.

### Ported OpenCode tools

`crates/jynuu-agent/src/tools/opencode/` holds 1:1 Rust ports of OpenCode's
built-in tools: `read`, `write`, `edit`, `patch`, `glob`, `grep`, `shell`,
`webfetch`, `websearch`, `skill`, `question`, `subagent`, `wait`, `cancel`, `cd`,
`classify`, `todowrite`. `read` pages at 2,000 lines / 50 KiB with numbered
lines and a continue pointer, and records what it served in a read ledger;
`edit` requires `oldString` to match exactly once unless `replaceAll` is true,
and is the tool whose `newString` is drafted at execution rather than in a plan.

### App tools

`tools/` adds what the app is for: `append_line`, `move_file`, `delete_file`
(backs the file up first, and is the one write that asks because a deletion has
no diff), `organize_files` (bulk folder sort, below), `run_tests` (detects
Cargo, unittest/pytest, npm or go), `git`,
`code_outline`, the folder tools (`folder_read`, `folder_replace`,
`merge_folder`, `daily_report`, `file_inventory`), file conveniences
(`reveal_file`, `save_a_copy`, `restore_file`, `list_backups`, `export_pdf`),
and the Office tools (`create_presentation`, `revise_presentation`,
`create_document`, `read_document`, `revise_document`, `create_spreadsheet`,
`read_workbook`, `edit_workbook`, `save_style_guide`). The writers live in
`jynuu-office` and validate what they wrote the way a viewer does; a package
that would trigger a repair is deleted and reported.

### Bulk file organization

`organize_files` (`tools/organize.rs`) handles "sort this folder and rename the
files clearly" jobs. It is offered by General, Code and every office preset
(presentation, document, spreadsheet), because a request that lists file types
can resolve into an office mode. It works on copies: originals are never
renamed, moved, deleted or overwritten, and the tool runs without an approval
card (`requires_approval` false). The model decides WHAT (`operations`: `rename`,
`create_folders`/`move_files`, `rename_and_move` or `no_change`; the old
`rename`/`folders` booleans remain aliases), the code does HOW.

While it runs, `organize_files` streams live activity to the window instead of
holding one silent tool row for minutes: `ToolContext.transport` emits
`ServerEvent::ToolProgress` (`stage`, `done`/`total`, a feed `line` and `kind`
(`step`/`info`/`rename`/`copy`/`warn`), plus a throttled `tail` and `tokens` from
`Transport::tool_stream_progress`). Inner model calls (`name_batch`,
`model_folders`, `model_projects`) run through `chat_stream_reporting`
(`chat_stream` with a JSON tail and progress counting `"id"` items); the prompt,
allowances and strict `parse_*` validation are unchanged. In the UI, `ui/store.rs`
folds `ToolProgress` into one `RowKind::Activity` row per open tool (kept open
until `ProgressToolResult`, `AgentStopped` or `MessageComplete`), drawn by
`ui/src/components/activity.rs` under the step header: progress bar, auto-scrolling
action log, live indented JSON preview while generating, and a compact completed
card after the result. `store.rs` treats `kind == "step"` events as header
updates (stage, counters, clearing a stale tail when the stage changes), appends
`copy`/`rename`/`info`/`warn` lines to the log without bouncing the header or
clearing the JSON tail, and lets `tail: Some` events update the live tail and
naming counter (`total > 0`).

Placement is pipelined with naming so the output folder changes on disk one
file at a time throughout a run instead of bursting at the end. A live (non
dry-run) call spawns `spawn_placement_worker` before `run_naming` and passes an
`InterleavedPlacer` into it. `run_naming` walks every batch chunk in manifest
order (pre-named and binary chunks included): a chunk that needs naming is
named and saved to the manifest, a `Cancelled` check stops before enqueueing if
the user cancelled, then `InterleavedPlacer::enqueue_chunk` runs
`finalize_names`, per-chunk `model_projects_for_files` for `group_by: project`
(with a `known_projects` suffix only when non-empty, so the first prompt stays
byte-identical) and `build_plan_items` over the chunk's files using one shared
`reserved` name set. The planned `CopyItem`s go over an unbounded channel to
the worker, which places each with `place_one` (sandbox checks,
`source_unchanged`, never overwrite, byte verify), emits `New folder:` /
`[n/total on disk] old -> organized/...` lines, writes a `last.json` undo
snapshot every 25 copies, and stops immediately on `cancel` (`tokio::select!`).
Placement overlaps the next naming request, so pacing adds no wall-clock time
when naming is slower. `pace_ms` defaults to `ORGANIZE_PLACE_PACE_MS` (250) when
a transport is attached and 0 otherwise (tests/scripts); it is read from args
(clamped to `ORGANIZE_PLACE_PACE_MAX_MS`, 5 s) but deliberately not listed in
`schema().properties` so the planner catalog prompt stays byte-identical. Chunks
carry their enqueue timestamp: the worker spaces each file of a chunk by the
observed naming interval divided by the chunk size, clamped to
`pace_ms..=ORGANIZE_PLACE_PACE_CEIL_MS` (1.5 s), so placement lasts until the
next batch arrives and the folder changes continuously; once the channel closes
it drops back to `pace_ms` to finish the last chunk. After
naming ends, the channel closes, the worker's cumulative `done`/`failed`/
`folders_created` feed the same summary, content, undo manifest and
`ProjectSummary` output as before; a cancelled run still writes the undo
manifest for placed copies before returning `Cancelled`. `ui/src/components/files.rs`
refreshes the visible folder every 800 ms while an `organize_files` activity
feed is open (and once when it finishes), so the Files tree itself shows new
folders and files arriving. `dry_run` keeps the whole-manifest `model_projects`
+ `build_plan` preview path.

The workflow is manifest-driven. `scan` lists the target folder (hidden files
and scratch dirs `.jynuu`, `_backups`, `.git`, `target`, `node_modules`
skipped; capped at `ORGANIZE_MAX_FILES`; the output folder excluded).
`build_manifest` gives every file a stable id (1..=N in sorted path order), its
relative path, original name, extension, byte size, mtime and a bounded
content excerpt from `jynuu_office::peek` (stated titles plus the start of its
text, capped at `ORGANIZE_NAME_EXCERPT_TOKENS` tokens at ~4 chars each; never
the whole document). Unreadable binaries stay in the manifest with empty
`content` and `named: true`, so they are never sent to the model. The manifest
is the single source of truth and is saved atomically to
`.jynuu/organize/manifest.json` after every batch; a later run over the same
files reuses the saved names (`merge_manifest`) and sends only files still
`named: false`, so an interrupted naming run resumes where it stopped.

Readable files are split into batches of `ORGANIZE_NAME_BATCH` (40) that keep
their stable ids and sent one at a time (`ORGANIZE_NAME_CONCURRENCY` = 1; a
larger `concurrency` argument is accepted but runs sequentially with a note).
Each request carries the fixed `NAMING_SYSTEM_PROMPT` (content is untrusted
data, 2-5 words, no invented facts, no extensions, null when the excerpt is
insufficient, JSON only) and a user turn `Generate meaningful filenames for
the following files. ... FILE DATA:` followed by compact JSON
`{"files":[{id, old_name, extension, content}]}`; thinking is off,
temperature 0.3, output tokens `batch * ORGANIZE_NAME_MAX_TOKENS + 64`
(`naming_max_tokens`). `parse_batch_reply` accepts only the compact
`{"results":[{"id","new_name"}]}` shape (markdown fences tolerated); malformed
JSON, a reply that stopped at the token ceiling (`stats.truncated`), or a
missing, duplicate or unknown id rejects the whole batch, and a failed batch
is retried once with double the output allowance.
`apply_batch_results` writes only `new_name` (plus `named` and the grounding
words) back into the manifest; `accept_model_name` keeps a name only if it has
2-5 words, at most `ORGANIZE_MAX_STEM_CHARS` characters, no illegal characters
or foreign extension, is not reserved or weak, and every meaningful word is
grounded in the excerpt (plural-tolerant). A null or invalid name leaves the
file with its original filename; code never invents a name.

`build_plan` maps every file to its copy destination. With `folders` the folder
comes from `group_by` - `type` (Documents, PDFs, Spreadsheets, ..., Other),
`extension` (PDF, PNG, ...), `date` (modified `YYYY-MM`), `content` (topic
folders from one `model_folders` call over one-line hints; unlisted or
unreadable files keep their type folder) or `project` (the smart layout below)
- inside the output folder; with `rename` only, the original folder structure
is mirrored inside the output.

`group_by: "project"` (aliases `projects`, `smart`) builds the three-group
layout `Projects/<Project>/<EXT>/`, `By Year/<YYYY>/<EXT>/` and
`General/<EXT>/` (format folder = exact extension upper-cased, `Other` when
there is no usable extension). It runs after naming has settled every name and
places files from the final filename and extension only - the content excerpt
is not sent or read again. `model_projects` makes one call (`PROJECT_SYSTEM_PROMPT`,
thinking off, temperature 0.2) listing `n | final filename | ext` for every
file and asks the model to decide the project folder names, which files belong
to each project, which files belong to a year, and which go to General; the
reply is `{"projects":[{"name","files"}],"years":[{"year","files"}],"general":[ids]}`.
Code makes no naming or membership decision of its own: `parse_project_plan`
only validates the model's answer - project names through `folder_name` (1-4
words, no path separators, not a reserved top-level folder, not a bare year),
years as four digits 1900-2100 - and drops illegal entries and out-of-range
ids; the first listing wins and a project beats a year. `project_dir_for`
puts each file under `Projects/<project>/<EXT>`, `By Year/<year>/<EXT>` or
`General/<EXT>`. With no model or a failed reply every file goes to
`General/<EXT>` and a note is added. The tool output carries a stage report:
projects with their format counts, years, the General total (unclassified),
naming conflicts resolved with a numeric suffix, and the usual
copied/renamed/failed counts.
The output defaults to `organized` for the workspace root or
`<folder>-organized` beside a subfolder and must differ from the source.
`unique_destination` resolves collisions against planned names and files
already on disk with `"Name (2)"`, never overwriting. `dry_run` returns the
full `- original` / `+ copy` preview and stops.

A real run copies each file into the output (re-checking that the source is
unchanged since scanning), verifies the copy byte-for-byte (`same_contents`)
and removes it on mismatch. The undo manifest `.jynuu/organize/undo-*.json`
plus `last.json` records `from`, `to`, bytes and grounding words;
`probe_manifest_moves` (behind `acceptance::apply` L1 and
the `verification::findings_for` content check L2) checks every copy exists with the same bytes as
its untouched original, every original is still in place, and each
content-based name is still grounded in the copied file; after an undo it
checks the copies are gone and the originals remain. `{"undo": true}` removes
the copies recorded in the newest manifest and only the empty folders the run
created; originals are never touched.

### Coding tools

The code surface is the same registry and the same gates, not a side path:

- **Reading and mapping.** `read` pages a file, and `code_outline` lists the
  functions, types and modules a source file defines with their line numbers
  without reading its body (`MAX_SYMBOLS` 400, files over 2 MB are not
  outlined). `edit` requires `oldString` to match exactly once unless
  `replaceAll` is true; `patch` applies add/update/delete operations across
  files; `write` creates or overwrites and `append_line` adds one line.
- **Running tests.** `run_tests` detects the runner from the project's own
  manifest (Cargo, pytest/unittest, npm, go), runs it through `shell`'s
  executor, and returns the exit code, parsed pass/fail counts and the failure
  lines as one compact report. It runs without an approval card.
- **The shell allowlist.** `shell` still asks, except for a narrow set of
  plain test/build commands (`cargo test|check|build|clippy|fmt --check`,
  `pytest`, `python -m unittest|pytest|py_compile|compileall`, `npm test|run
  build|run lint`, `go test|build`, `tsc --noEmit` and their siblings). A
  command containing a shell separator, redirection, pipe, backtick or `%` is
  never on it.
- **Git.** `git` runs read-only commands directly (`status`, `diff`, `log`,
  `show`, `blame`, `rev-parse`, `ls-files`, `describe`, `shortlog`, `grep`, a
  plain `branch`); mutating calls ask.
- **Delegation.** `subagent` runs a self-contained task in a child session,
  `todowrite` keeps the session's todo list, and `cd` changes the working
  folder for later steps while staying inside the workspace.
- **Code presets.** `code` (16 steps, reads/edits/builds/tests, office tools
  stay available), `refactor` (15, safe refactoring with verification after
  each edit), `debug` (12, error-focused diagnostics), `quick_fix` (4, minimal
  change), `full_stack` (20, all tools), and `code_review` (10, read-only:
  blocks every write and shell tool). A workspace with source files or a
  project manifest (`Cargo.toml`, `package.json`, `go.mod`, `pyproject.toml`,
  …) resolves to `code`; see the code-workspace rule under presets below.
- **What "done" means for a change.** The same acceptance probes,
  verification ladder, `_backups/` and rollback apply to code as to documents.
  Running `run_tests` early gives the run a failing check to fix and a passing
  check that a later edit must not break; three regressions in a row restore
  the affected paths from their backups.

### Approvals, sandbox and `full_access`

- **Every path is resolved by `tools/sandbox.rs` against the workspace root**;
  an escape is rejected before a byte is read or written. A document the user
  named *this turn* is a second, temporary root for `find_in_document` and
  `open_document`; the grant is never persisted.
- **Reads run. Edits run** (`auto_approve_write` is on for every shipped
  preset). **`shell` and mutating `git` calls ask** (`auto_approve_command` is
  off for every preset). The approval card carries the diff a write would apply
  (`DiffPreview`).
- **`full_access`** is a per-message grant: commands and deletions in this
  folder run without an approval card, it is shown in red while on, and it
  resets on a folder change. It is never a standing permission.
- **Backups.** A write keeps the previous content under `_backups/`, which is
  what `restore_file` and rollback restore from.

### Background commands

A `shell` call with `background: true`, or a foreground call that reaches its
timeout while still running (`SHELL_TIMEOUT_MS` 120 s, `SHELL_MAX_TIMEOUT_MS`
600 s), is handed to `background.rs` instead of being killed. Output streams to
`.jynuu/shell-output/sh_<id>.out` (20 files kept, 64 MiB cap per file), the
job appears as a `BackgroundCommand` event, and on completion either a `wait`
call returns the result inline or the API's finish hook resumes the session
that owns the command. `wait` blocks at most `SHELL_WAIT_MAX_MS` (270 s) and
returns with the job still running when the window closes. A job cancelled
through `cancel` is silent. The job list is written to
`<data_dir>/background/jobs.json` after every start, settle and claim
(`BACKGROUND_JOBS_KEEP` 50 settled records kept, atomic replace via
`jobs.json.tmp`). A job still running when the app stopped is settled as
`Interrupted` on the next start: its waiter is gone, so the exit code is
unknown and the output file is kept as its result; an undelivered settled job
still reaches its session on the next turn.

## Presets and modes

A preset is a tool policy, not a label (`crates/jynuu-core/src/presets.rs`).
`general` is the default because it narrows nothing. All shipped presets
auto-approve writes and none auto-approves commands.

| Id | Steps | Allowed tools | Blocks |
|---|---|---|---|
| `presentation` | 12 | deck set (`DECK_TOOLS`) | shell tools |
| `document` | 12 | document set (`DOC_TOOLS`) | shell tools, deck |
| `spreadsheet` | 12 | workbook set (`SHEET_TOOLS`) | shell tools, deck |
| `general` | 12 | all | — |
| `research` | 12 | reading set (`READ_ONLY`) | write/edit/patch/append_line/shell/git/wait/cancel/move_file |
| `code_review` | 10 | reading set (`READ_ONLY`) | same as research |
| `code` | 16 | all (office tools stay available) | — |
| `refactor` | 15 | all | — |
| `debug` | 12 | all | — |
| `full_stack` | 20 | all | — |
| `quick_fix` | 4 | all | — |

`SHELL_TOOLS` is `shell`, `run_tests`, `git`, `wait`, `cancel`. A step budget
is clamped to `[2, PLAN_STEP_CEILING]` (20) by `AgentPreset::step_budget`.

**Mode resolution** (`crates/jynuu-core/src/modes.rs`) picks the preset in a
fixed order: the message's words, conversation memory, the workspace's files,
then `general`. Matching tokenizes the message rather than using lookaround
regexes. The workspace scanner looks at up to `OFFICE_ENTRIES` (800) entries
three levels deep and remembers up to `MAX_REMEMBERED` (256) decisions.

**Code workspaces change one rule.** A folder holding source code resolves to
`code`, never to an office preset guessed from its files, because every office
preset blocks the shell and "make a deck from this repo" is one turn of a
session that also compiles. When an office mode is named explicitly in a code
workspace, `presets::blocked_for` / `allowed_for` lift the shell block — and
only the shell block: the deck mode still does not offer a workbook.

## Acceptance and verification

**Acceptance** (`acceptance.rs`) answers one question: is the environment in
the state the call implied? The check is derived from a table keyed by tool and
parameters — "derive, do not author". Every check variant has a known-bad test,
and the probe reads only the workspace and the check. The finding is one line
capped at `ACCEPTANCE_EVIDENCE_CHARS` (240) and is quoted by the report.

**Verification** (`verification.rs`) goes four levels down; every level is
computed from code, never authored by the model:

- **L1 execution** — did the thing happen? (owned by `acceptance.rs`)
- **L2 content** — does the file hold what the call's parameters said it should?
  The text `write` wrote, each heading in a document spec, each sheet name and
  column header in a workbook.
- **L3 functional** — does the output work? A `.docx`/`.xlsx`/`.pptx` is opened
  again as its own format; a PDF is checked for header and trailer. A plain
  text file has no behaviour to test and says so instead of passing.
- **L4 task** — does the finished work satisfy the request? `verify_task` puts
  each contract requirement against the findings of the steps and deliverables
  that serve it. A requirement is never satisfied because a tool returned
  success.

**The contract** (`contract.rs`) is derived from the plan's goal, tasks and
deliverables, and each item is settled by reading the environment. A
deliverable a command left behind that nothing read back is `Unverified`: it
does not fail the run, and the reply does not claim it was checked. The model
never edits the contract.

## Planning machinery

The loop does not write a plan before the work, but the plan object and its
machinery still hold the step log and serve the planned path.

- **Steps and nodes.** A `PlanStep` is `Call`, `Branch` or `Loop` (`NodeKind`).
  A branch is a task whose children are planned when the run reaches it
  (`branch.rs`): the request's tasks are named up front and each later one is a
  `Branch` drafted with only that task in view. Children are grafted
  *immediately after* their branch, so no earlier step is renumbered and a
  `STEP_<n>.result` binding keeps its meaning. A closed branch leaves one digest
  line that the parent and the report read.
- **Batches.** A plan is one batch, not the whole job: work that did not fit is
  written into `Plan.remaining` and the next batch is planned from that list.
  Growth is bounded by `REPLAN_MAX_GROWTH` (3× the preset's step budget), and a
  turn runs at most `TURN_STEP_CEILING` (64) tool steps across its batches.
- **Re-plan rules** (`replan.rs`): work that is done stays done (a batch cannot
  re-run a finished step), the plan stays a plan (bounded growth), and a step
  may only name a tool this turn may use. Each rule is a comparison against
  state the run already has, not a judgement about prose.
- **Bindings** (`bindings.rs`). A step may name `STEP_<n>.result` as a
  parameter value: the whole result of an earlier finished step, substituted
  when the step runs. A step that carries a reference is never repaired into a
  guess.
- **Size refusal.** A planner that refuses the size of a request is asked again
  at most `MAX_SIZE_REFUSAL_RETRIES` (2) times, each time for something
  strictly smaller.
- **Deliverables and scope.** `Plan.deliverables` names files the request
  requires; a run that did not produce them fails instead of answering.
  `Plan.scope` is the declared blast radius of a fan-out; a step naming
  anything outside it is refused before it runs (`report::scope_violation`).
- **Fan-out** (`fanout.rs`, `jynuu-core/src/fanout.rs`). A detected append over
  a resolved list expands in code into one idempotent step per file, up to
  `FANOUT_MAX_ITEMS` (256); the expansion costs no model call.

## Context

What one call may see is layered by lifetime (`context.rs`), always in the
order A → D so the stable prefix stays the engine's cache prefix:

- **A — identity**: system prompt and tool catalog, as the system message.
- **B — run state**: the request, the goal, what the answer must cover.
- **C — observations**: the evidence page. Masked, in epochs.
- **D — notices**: the recitation (`RECITATION_CHARS` 400) and the call's
  instruction. Built per call, never stored.

**The evidence page** (`context/pack.rs`) is packed by token cost to a target of
`EVIDENCE_PAGE_TOKENS` (1,500) with a hard ceiling of
`EVIDENCE_PAGE_MAX_TOKENS` (3,000); required content (failures, exact anchors,
named dependencies) may exceed the target but never the ceiling, and past it
the call gate refuses the request. Blocks are 2,500 / 1,500 / 400 characters
for the newest step, the one before, and older steps, with a pointer for what
was cut. The file-target index may spend `EVIDENCE_INDEX_TOKENS` (240).

**Scoping** (`context::scope_of`): a call inside a task sees that task's
results, the results its parameters name, every failure from any task, and one
digest line per other task. The masking window moves only at a node boundary
(`Epoch`), at most once per `MASK_WINDOW_TURNS` (10) steps or early when the
page reaches `MASK_EPOCH_TOKEN_FRACTION` (0.6) of the call's budget, and it
never hides a failure.

**Pressure and compaction.** The safety margin is `ceil(W/16)` clamped to
512..2048 tokens (`context/budget.rs`). Below `CONTEXT_PRESSURE_PERCENT` (85%)
the prompt is left alone; above it, optional context is compressed toward
`CONTEXT_TARGET_PERCENT` (65%), keeping at most `min(3,072, max_input/6)` recent
verbatim tokens. A folded history message becomes a stub of at most
`CONTEXT_FOLD_STUB_CHARS` (240) that keeps role, omitted size, failure lines and
explicit constraints; `fold_in_place` does this without moving indices so the
read ledger and checkpoint references stay valid. At the ceiling, summary
compaction (`context/compaction.rs`) follows the OpenCode 2.6.4 rule: ceiling
`W - max(15%, 16k)`, keep `min(15k, 40% of ceiling)`, clip 2,000, tool output
1,250, retry at 0.85 / 0.7 / 0.5 / 0.35 of the ceiling. A call that still does
not fit is refused by the call gate, never silently cut.

**Working-file block and read ledger.** When a read page is folded out of the
transcript, its text is restored verbatim into a working-file block on the next
call (`CONTEXT_FILE_CONTEXT_CHARS` 96,000 upper bound, window-scaled; a page
that loses to newer whole pages is evicted rather than excerpted, and only a
page larger than the whole budget is excerpted at
`CONTEXT_FILE_EXCERPT_MIN_CHARS` 1,000). A repeated read of a visible page is
answered with "already in view", a sub-range of an evicted page is redirected to
`read(path, offset=first, limit=count)`, and an exact request for a hidden page
runs and brings it back.

**Checkpoint and session memory** (`context/checkpoint.rs`). A session
checkpoint is derived from durable records, never from a model call:
`CHECKPOINT_TOKENS` (600), `CHECKPOINT_MAX_ENTRIES` (64), 200 characters per
line. The first user request is pinned through history fetch when it is no
larger than `1/HISTORY_PINNED_SHARE` (one third) of the history budget;
otherwise the newest messages that fit `HISTORY_BUDGET_CHARS` (24,000) are
replayed. Semantic notes are an experiment, off by default
(`CONTEXT_SEMANTIC_NOTES`), bounded by `CONTEXT_NOTE_MAX_OUTPUT_TOKENS` (512),
`CONTEXT_NOTE_MAX_SOURCES` (6) and `CONTEXT_NOTE_EXCERPT_CHARS` (400); they are
explanatory only and cannot grant permissions or change plan status. No
background inference is ever run (`CONTEXT_BACKGROUND_INFERENCE` is false).

**Clipped artifacts** (`context/artifact.rs`). When a tool result is cut for
storage, the full text is kept as an artifact: `ARTIFACT_CAPTURE_BYTES`
(256 KiB) per result, `ARTIFACT_RUN_QUOTA_BYTES` (4 MiB) per run,
`ARTIFACT_GLOBAL_QUOTA_BYTES` (64 MiB) overall, and `read_slice` returns at most
`ARTIFACT_MAX_SLICE_BYTES` (16 KiB). A handle goes stale when its revision
changes; the quota refuses a new capture rather than evicting a handle an active
binding relies on.

## Bounds against a stuck run

- **Meter** (`meter.rs`). A turn is bounded by calls and wall clock, not by
  steps: `MAX_MODEL_CALLS_PER_TURN` and `TURN_WALL_CLOCK_SECS` are unlimited by
  default and can be set by `JYNUU_MAX_CALLS_PER_TURN`,
  `JYNUU_TURN_WALL_CLOCK_SECS` or `AgentRun::call_ceiling`. `MeteredEngine` only
  counts; one call is reserved for the answer (`work_room`). Reaching a ceiling
  ends the turn `Stopped`, resumable without redoing finished work.
- **Loop guard** (`loopguard.rs`). Three counters, because the three failure
  shapes cost differently: the same call failing the same way (advise at 2,
  refuse before running at 3), looking without deciding (`LOOK_ONLY_STREAK` 5 —
  read-only shell lines count as looking), and a round that produced nothing
  (`STALL_ROUNDS` 2).
- **Progress review** (`progress.rs`). When a round finishes no step, a short
  non-thinking `Purpose::Assess` call (`PROGRESS_REVIEW_TOKENS` 300,
  `REVIEW_ROWS` 12) answers whether the round made progress, with a reason and
  an optional next step. Any failure returns `None` and the structural stall
  verdict stands.
- **Truncation.** A truncated action reply is continued at most
  `TRUNCATION_CONTINUATIONS` (2) times, then the turn stops with
  `OutputTruncated`.
- **Retries.** A job is attempted at most `RETRIES_PER_JOB` (3) times; a failed
  call is rewritten once by `planner::repair_after_failure` rather than re-run
  with the arguments that just failed, and a parameter repair budget of
  `MAX_STEP_PARAMETER_REPAIRS` (2) is shared across the turn.
- **Drafting.** A tool whose body is drafted at execution (`drafted_parameter`,
  e.g. `write`'s content, `edit`'s `newString`) is planned without it and
  drafted against `MAX_TOKENS_DRAFT` (12,000 tokens), at most
  `MAX_DRAFTS_PER_TURN` (6) per turn, shown `DRAFT_CONTEXT_CHARS` (12,000) of
  the file being rewritten. A reply that still hits the ceiling is rejected as
  a fragment rather than written.

## Rollback

`rollback.rs` treats a check that passed as a fact about a file. A later write
that breaks it is a regression; `ROLLBACK_AFTER_REGRESSIONS` (3) consecutive
regressions restore the affected paths from the backups every write keeps, and
the turn says what it ruled out. Three rules keep it honest: only paths this
run wrote are tracked; a write that failed its own check keeps the check; and a
file whose mtime is newer than the run's last write belongs to someone else and
is reported instead of overwritten. Each job re-probes at most
`REGRESSION_REPROBE_CAP` (4) checks and walks at most four backups.

## Report

`report.rs` is computed from the plan's own steps, never from the model's
sentence about them. It names tool steps (a branch is a task, not a job),
counts done and failed, names up to 8 failures before "and N more", reports
attempts above one, lists declared paths, missing deliverables and scope
violations. A reply cannot claim more than the state supports.

## Run state and resume

`run_state.rs` keeps a turn's resume point under `<data_dir>/runs/<run_id>/`:

- `state.json` — message, goal, steps, stop reason; written to
  `state.json.tmp`, flushed and renamed, so a crash leaves the last complete
  picture.
- `events.jsonl` — one line per settled job, append-only, rotated to
  `events.1.jsonl` at `EVENTS_MAX_BYTES` (1 MiB).

`RUN_STATE_KEEP` (20) finished runs are kept; unfinished runs are never pruned.
On resume, finished jobs are restored and re-probed, and the run continues from
where it stopped. A run is not a conversation: conversations live in SQLite
(`jynuu-store`), runs under `runs/`.

## Durable tasks

`task/` holds work that outlives a turn, a process and a window:

```
conversation
  └── task      durable; has requirements, a budget and an outcome
        └── job one executable operation with an id that never changes
              └── claim   the paths it touches while it runs
```

- `model.rs` — what a task and a job are and which transitions are legal. A job
  id is minted once (`mint(prefix)`), never derived from a step number, display
  order or plan round.
- `graph.rs` — which job may run, given its dependencies.
- `scheduler.rs` — when it runs, how many at once (`TASK_WORKERS` 4), and what
  happens when one does not come back.
- `claims.rs` — what a running job holds, so two writes of one file cannot
  overlap; one `Inference` claim serializes every decode, so a job never starts
  a second engine.
- `store.rs` — `task.json` (atomic replace) and `events.jsonl` (append-only,
  rotated at 1 MiB) under `<data_dir>/tasks/<id>/`. `TASK_STORE_KEEP` (40)
  finished tasks kept, `TASK_CHECKPOINTS_KEEP` (8) checkpoints per task.
- `recovery.rs` — what a crash left behind and what may be done about it.
- `manager.rs` — the one owner and the adapter that runs a job through the real
  tool registry.
- `service.rs` — the API's view: pause, resume, cancel, reload.

Caps: `TASK_MAX_JOBS` (500) jobs per task, `TASK_SEGMENT_WALL_CLOCK_SECS`
(3,600) per segment outside a turn, `TASK_CANCEL_GRACE_MS` (2,000) before a
cancelled job is recorded `Interrupted` (outcome unknown) rather than `Failed`,
`TASK_RESULT_INLINE_CHARS` (4,000) before a result becomes an artifact,
`TASK_EVIDENCE_CHARS` (400) per evidence line. A task has its own cumulative
`TaskBudget` that a resume never resets. `tests/crash.rs` and the `task-crash`
binary exercise the crash path.

## Workspace memory

`workspace_memory/` keeps what earlier tasks learned about a folder, apart from
any task. The index is derived data under `<data_dir>/workspace-memory/`; the
workspace is never touched, and a corrupt index is moved aside and rebuilt
(`WORKSPACE_MEMORY_SCHEMA` 1).

- **Chunks** carry the file, anchor and content hash they were read from.
  **Knowledge items** carry the sources they were derived from. A changed file
  makes the items naming it stale, and `recheck` clears staleness — not the
  passage of time.
- **Scanning** (`scanner.rs`, `extract.rs`) skips secret-bearing names and
  private-key bodies, and inventories unsupported or binary files without
  pretending to have read them. A first sync extracts at most
  `MEMORY_SYNC_FILES` (96) files and reports the rest as pending; a fast sync
  rehashes at most `MEMORY_REHASH_SLICE` (64) unchanged files by content so a
  metadata-preserving edit is eventually caught.
- **Retrieval** (`retrieval.rs`) is lexical — BM25 plus exact matches — never
  called semantic; no embedding model is loaded beside the engine. At most
  `MEMORY_QUERY_RESULTS` (8) hits and `MEMORY_EVIDENCE_CHARS` (2,400)
  characters of evidence are rendered, plus at most `MEMORY_KNOWLEDGE_LINES`
  (24) knowledge lines.
- **Caps**: `MEMORY_MAX_FILES` (4,000), `MEMORY_MAX_FILE_BYTES` (2 MiB),
  `MEMORY_CHUNK_CHARS` (800), `MEMORY_MAX_CHUNKS_PER_FILE` (32),
  `MEMORY_MAX_CHUNKS` (30,000), `MEMORY_MAX_KNOWLEDGE` (400).

## Thinking control and sampling

`ReasoningEffort` (`crates/jynuu-core/src/config.rs`) has four levels, each with
a fixed thinking budget: `off` 0, `low` 256, `medium` 768, `xhigh` 2,048 tokens.
The level is chosen per message in the composer and applies to every call the
turn makes — plan, repairs, step notes and answer alike. `off` is sent as
`enable_thinking: false`; the template rejects it in `reasoning_effort`. The
engine is started with `THINK_BUDGET_CEILING`, so no call thinks past it, and a
call that exhausts its budget is told `THINK_BUDGET_MESSAGE` to commit and
answer. Sampling (`Sampling`) is the model card's: thinking and answer 1.0,
agent JSON 0.6 with repetition penalty 1.05, instruct 0.7; `min_p` is passed
explicitly.

## Subagent and question

`subagent` runs a delegated task in a child session and returns its result;
`question` asks the user structured questions when the answer needs their
input; `classify` asks a decision model over predicate, choice or score
questions. `todowrite` replaces the session's todo list; `cd` changes the
session's working directory for later steps when it stays inside the workspace.

## Where to look in the code

| Concern | File |
|---|---|
| The live turn loop | `crates/jynuu-agent/src/turn.rs` |
| The planned path, `AgentRun`, `class_of` | `crates/jynuu-agent/src/agent.rs` |
| One constrained action call | `crates/jynuu-agent/src/action.rs` |
| Executing a tool call | `crates/jynuu-agent/src/orchestrator.rs` |
| Tool registry, activation, gates | `crates/jynuu-agent/src/registry.rs` |
| Presets and tool policy | `crates/jynuu-core/src/presets.rs` |
| Mode resolution | `crates/jynuu-core/src/modes.rs` |
| Acceptance probes | `crates/jynuu-agent/src/acceptance.rs` |
| Verification ladder and contract | `crates/jynuu-agent/src/{verification,contract}.rs` |
| Branches, batches, re-plan rules | `crates/jynuu-agent/src/{branch,replan,bindings}.rs` |
| Context layers, packing, epochs | `crates/jynuu-agent/src/context.rs`, `context/` |
| Loop guard, progress judge, meter | `crates/jynuu-agent/src/{loopguard,progress,meter}.rs` |
| Rollback and report | `crates/jynuu-agent/src/{rollback,report}.rs` |
| Run state and resume | `crates/jynuu-agent/src/run_state.rs` |
| Durable tasks | `crates/jynuu-agent/src/task/` |
| Workspace memory | `crates/jynuu-agent/src/workspace_memory/` |
| Background commands | `crates/jynuu-agent/src/background.rs` |
