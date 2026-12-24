# Session Progress Log

## Current State

**Last Updated:** 2026-12-24
**Active Feature:** none (feat-bulk-organize, feat-project-organize done).

Shipped state:

- Product `Jynuu` 0.1.0: crates `jynuu-*`, binaries `jynuu-server` /
  `jynuu-desktop`, env `JYNUU_*`, data dir `%APPDATA%/jynuu`
  (`~/.local/share/jynuu` on Linux).
- UI: blue Jynuu redesign (`96a3588`); thoughts labelled "Thinking"
  (`766e5b0`); tool rows as disclosures; approval card says "Approve this
  action?" for non-shell calls.
- Linux: `launch.sh`, `scripts/*.sh`, `dev.sh --desktop`, `cpu-only.sh`,
  `fetch-llama-server.sh`; `.github/workflows/release.yml` builds
  `.deb`/`.rpm`/`.AppImage`; `ui/dist` is a Tauri resource
  (`AppConfig::adopt_ui_dist`).
- Launch assets: `website/` (GitHub Pages); `reel/` 60 s reel + pain short.

### Bulk file organization for messy folders (2026-12-24, copy-based)

- `crates/jynuu-agent/src/tools/organize.rs` `organize_files` (Folder,
  ON_BY_DEFAULT_TOOLS, `requires_approval` false): copy-based, manifest-driven;
  originals are never renamed, moved, deleted or modified; writes go to an
  output folder (`organized` or `<folder>-organized`, or `output` arg).
  `scan`/`build_manifest` keeps ids 1..=N, relative path, old_name, extension,
  bytes, mtime and a ~100-token `jynuu_office::peek` excerpt; unreadable
  binaries stay `named: true` and are never sent. Manifest is saved atomically
  to `.jynuu/organize/manifest.json` after each batch and `merge_manifest`
  resumes pending files. Naming batches of 40 (`ORGANIZE_NAME_BATCH`), fixed
  `NAMING_SYSTEM_PROMPT`, thinking off, temp 0.3; `parse_batch_reply` is
  all-or-nothing, one retry per failed batch; `accept_model_name` requires 2-5
  grounded words, else the original name is kept. Execution re-checks sources,
  copies, verifies bytes, writes `.jynuu/organize/undo-*.json` + `last.json`;
  `{"undo": true}` removes copies and empty created folders; `dry_run` previews.
  `probe_manifest_moves` backs L1/L2 checks. Config: `ORGANIZE_NAME_EXCERPT_TOKENS`
  100, `ORGANIZE_NAME_BATCH` 40, `ORGANIZE_NAME_MAX_TOKENS` 24,
  `ORGANIZE_NAME_CONCURRENCY` 1. Harness `crates/jynuu-api/examples/messy500.rs`
  (`gen`/`snapshot`/`verify`). Superseded in-place approval design stays in
  protocol/UI only.

### Project-aware layout (2026-12-24)

- `group_by: "project"` (aliases `projects`, `smart`): after naming settles,
  one `model_projects` call lists `n | final filename | ext` only (no content)
  and returns `{"projects":[{"name","files"}],"years":[{"year","files"}],"general":[ids]}`.
  The model decides project folder names, project membership and year
  membership; code only validates names (`folder_name`: 1-4 words, not
  reserved, not a bare year; year = 4 digits 1900-2100) and drops illegal or
  out-of-range entries (project beats year). `project_dir_for` only adds the
  layout: `Projects/<Project>/<EXT>/`, `By Year/<YYYY>/<EXT>/`, else
  `General/<EXT>/`; format folder is the upper-cased extension or `Other`.
  No static project/year detection. Output reports projects/years/General
  (unclassified) and naming conflicts. `organize_files` description kept at
  its old length for the warm-prompt and restore-budget tests. Tests: organize
  29 passed (project/year parse, layout, no-model fallback to General, undo);
  `jynuu-agent --lib` 1142 passed.
- Manual run on `C:/jynuu-test-messy500/manual-500` (user's Desktop copy):
  earlier prompt with two-level project/type layout failed without calling
  `organize_files` (13 shell steps, stopped at 25,210 > 24,576 token ceiling);
  corpus has no explicit project field (binaries are 57-byte stubs), and
  compaction did not rescue the run.

### Writing panel code preview (2026-12-24)

- `ui/src/markdown.rs`: `code_panel_html(info, code)` renders the labelled
  `.code-panel` for non-Markdown text; `pretty_json_lenient` indents JSON
  (including partial streams) keeping key order and string contents; fenced
  ```json blocks in replies/thoughts are indented too. `writing.rs` and
  `plan.rs` render the live "Writing" / "Drafting plan" previews through the
  code panel (language from the target extension, JSON for `the call`/`the
  plan`); CSS gives `.code-panel pre` shared styles and wraps long lines.
  Tests: `cd ui && cargo test` 92 passed; `trunk build --release` success.

### Answer-only transcript (2026-12-24)

- The run report (`Done: N/M (verified ...)`, task digests, contract,
  verification, `Final status`) is no longer appended to the reply or emitted
  as a notice: `RunResult.report` keeps it for the run state and diagnostics,
  `RunResult.text` is the model's answer. `turn.rs` / `agent.rs` updated.
- `ui/src/store.rs`: `is_run_report` / `strip_run_report` hide report notices
  and strip a stored report tail from old assistant messages, so existing
  transcripts read cleanly too. Tests: UI 95 passed, `jynuu-agent --lib` 1142
  passed; desktop rebuilt and restarted.

### Tool rows like an editor's timeline (2026-12-24)

- Protocol `FileChange { path, added, removed, diff }`; `ProgressToolResult`
  carries it when a call wrote/edited a file (orchestrator + task manager).
  `ui/src/store.rs` `Row.change` keeps it live; stored `change` rows
  (`path (+N -M)`) fold into the edit row via `parse_change_row`.
- `process.rs` merges the first tool call of a step into its head: the plan
  description is the row title, the icon is the tool's (pen for edits,
  terminal for commands), and the command/diff/output is the body. A shell
  step's `Ran \`...\`` evidence is no longer repeated under the header.
- `timeline.rs` renders edit paths with green `+N` / red `-M`, a `bash` /
  `diff` labelled code panel (diff lines coloured), and keeps the summary
  instead of dumping the whole edited file. Standalone change rows get the
  same pen + path + counts. Tests: UI 99 passed, agent 1142 passed.

### Earlier sessions (condensed)

- 2026-12-22: background jobs persisted (`<data_dir>/background/jobs.json`,
  Running -> Interrupted on restart); paused run status (`RunResult.paused`,
  `messages.paused` migration v4, amber `paused` tag); UI 87 passed.
- 2026-12-21: hidden output progress (`AgentOutputProgress`, 300 ms throttle,
  `WritingProgress` panel); agent 1108 passed.
- 2026-12-20: CPU-only MoE planning fix; readable server errors
  (`api.rs::error_message`, "What went wrong" panel); GUI-subsystem release +
  `CREATE_NO_WINDOW`; installers rebuilt; tool rows as disclosures; reel and
  pain short rendered.
- 2026-12-19 and before: Linux scripts + WSL2 verification (fetch, mock
  browser flow, SIGTERM exit 0); models-folder `\\?\` path fix; model menu
  cancel/resume; summary compaction port; GGUF Loader -> Jynuu rebrand.

## What's Next

- Real-model 500-file run done (`C:/jynuu-test-messy500/copy-v4`, Qwen4 35B,
  full_access false, effort off): wall 306.6 s, 3 model calls, 0 approvals, 1
  `organize_files` call, `completed: true`, `Final status: COMPLETE`; 254/254
  readable files named in 13 batches, 246 binaries kept original names in 9
  type folders; `verify` `ok: true` (500/500 originals intact, 500/500 copies
  verified, 0 extras). Fixes from copy-v2 (timed out): `naming_max_tokens =
  batch*24+64`, truncated replies retried with double allowance; organize
  output + action prompt say not to list/read output or manifest after
  success; `guard_undone_write` counts a real `organize_files` run as a write;
  warm prefix test uses a dedicated empty workspace.
- Real Linux desktop with Tauri deps: `./launch.sh desktop` and load the real
  model; WSL verified scripts, fetch, Unix tests, server and browser only.
- `Linux packages` workflow has not run on GitHub.
- Retired tool modules `tools/{files,shell,code,replace}.rs` still compile but
  are unregistered; delete when nothing references `replace::apply_edit` /
  `normalize_command_args`.
- `run_tests` has no `filter`.
- Folder rename `E:/ggufloader_rust` -> `E:/jynuu` and remote update when the
  GitHub repo is renamed; `%APPDATA%/jynuu/workspace.txt` points at the old
  folder until then.
- Test notes: `E:` is small (108 GB); `rm -rf target/debug/incremental` frees
  ~11 GB. Test corpora live in `C:/jynuu-test-messy500/`.
