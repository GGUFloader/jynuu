# Session Progress Log

## Current State

**Last Updated:** 2026-12-24
**Active Feature:** none (feat-bulk-organize done).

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

### Bulk file organization for messy folders (2026-12-24, copy-based rewrite)

- Benchmark scenario "500 messy files -> sort into folders by type and rename
  clearly". Baseline (unmodified app, real Qwen4 35B, full_access, 240 s cap):
  wall 243.4 s, timed out, wrote and ran `sort_files.py`, left it loose in
  root, swept `.jynuu-tools.json` into `Code/`.
- Current system: `crates/jynuu-agent/src/tools/organize.rs` `organize_files`
  (category Folder, ON_BY_DEFAULT_TOOLS, `TOOLS_DEFAULTS_VERSION` 18,
  `requires_approval` false: no approval card). Copy-based and
  manifest-driven: originals are never renamed, moved, deleted or modified;
  all writes go to an output folder (`organized` for the workspace root,
  `<folder>-organized` beside a subfolder, or `output` arg; must differ from
  the source).
  - `scan` -> `build_manifest`: stable ids 1..=N in sorted path order, relative
    path, old_name, extension, bytes, mtime, and a bounded excerpt from
    `jynuu_office::peek` (titles + text capped at
    `ORGANIZE_NAME_EXCERPT_TOKENS` x 4 = 400 chars). Unreadable binaries stay
    in the manifest with empty content and `named: true` (never sent to the
    model). Manifest saved atomically to `.jynuu/organize/manifest.json` after
    every batch; `merge_manifest` reuses saved names when the same files are
    scanned again, so an interrupted naming run resumes only pending files.
  - Naming: `split_batches` of `ORGANIZE_NAME_BATCH` (40) keeping ids;
    `run_naming` sends one request at a time (`ORGANIZE_NAME_CONCURRENCY` = 1;
    a larger `concurrency` arg runs sequentially and adds a note). Fixed
    `NAMING_SYSTEM_PROMPT` (untrusted content, 2-5 words, no invented facts,
    no extensions, null if unsure, JSON only) + user prompt `Generate
    meaningful filenames... FILE DATA:\n\n{"files":[{id,old_name,extension,
    content}]}`; thinking off (`ReasoningEffort::Off`, budget 0), temperature
    0.3, `max_tokens = batch * ORGANIZE_NAME_MAX_TOKENS (24) + 16`.
    `parse_batch_reply` accepts only `{"results":[{"id","new_name"}]}` (fences
    tolerated); malformed JSON or missing/duplicate/unknown ids reject the
    whole batch; a failed batch is retried once, then its files keep original
    names. `apply_batch_results` writes only `new_name` + `named` + `ground`;
    `accept_model_name` requires 2-5 words, <= 100 chars, no illegal chars or
    foreign extension, not reserved/weak, every meaningful word grounded in
    the excerpt (plural-tolerant); invalid/null -> original filename.
  - `build_plan`: destination folder from `group_by` (`type`, `extension`,
    `date`, `content` via one `model_folders` call) inside the output; with
    rename only, the original folder structure is mirrored. Collisions
    against planned names and existing disk files get `"Name (2)"`; never
    overwrites. `dry_run` returns the full `- original` / `+ copy` preview
    without copying.
  - Execution: re-checks each source is unchanged since scanning, copies,
    verifies bytes with `same_contents` (removes the copy on mismatch), records
    `.jynuu/organize/undo-*.json` + `last.json` (`from`, `to`, bytes, ground,
    `folders_created`). `probe_manifest_moves` (L1 `acceptance::apply`, L2
    `verification::findings_for`) checks copies exist with the same bytes as
    their untouched originals, originals still present, and names still
    grounded; after undo: copies gone, originals present. `{"undo": true}`
    removes only copies and empty created folders.
- Config: `ORGANIZE_NAME_EXCERPT_TOKENS` 100, `ORGANIZE_NAME_BATCH` 40,
  `ORGANIZE_NAME_MAX_TOKENS` 24, `ORGANIZE_NAME_CONCURRENCY` 1; AGENTS.md cap
  row updated.
- Tests: `cargo test -p jynuu-agent --lib organize` 23 passed; full
  `jynuu-agent --lib` 1136 passed; `jynuu-core` 72, `jynuu-protocol` 20,
  `jynuu-office` 124, `jynuu-api` 46 + 15, `--test crash` 4 passed;
  `cargo check --workspace --all-targets` clean. Test fixtures live under
  `%TEMP%/.jynuu-organize-tests/` (hidden, out of the temp-dir code sweep).
  `organize_files` description trimmed to keep the warm prompt and the
  `a_folded_read_page_is_restored...` restore budget above their floor.
- Harness `crates/jynuu-api/examples/messy500.rs`: `gen` writes real readable
  docx/xlsx/pptx/pdf + md/txt/csv/json/rs/toml/html with topic titles and
  markers (synthetic bytes only where peek cannot read); `snapshot` finds
  markers via peek + raw bytes; `verify` checks originals intact and exactly
  one byte-identical copy per file in the output folder.
- Superseded earlier design: in-place approval-based `organize_files` with an
  editable approval table (`DiffPreview.rows`, `ApprovalResponse.edits`,
  `Tool::prepare`, `ApprovalGate::request_with`); the protocol/UI plumbing
  stays in the tree but organize no longer requests approval.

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
