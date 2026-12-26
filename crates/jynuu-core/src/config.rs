//! Core configuration: sampling, budgets, and the paths.
//!
//! Which models may be loaded, downloaded and sized is the catalogue's job
//! (`catalog.rs`); this module owns the run-time limits and sampling that
//! apply to whichever model is loaded.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const APP_NAME: &str = "Jynuu";
pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Which packaged desktop build this binary is.
///
/// The CPU and CUDA installers each compile their choice in: the CPU one
/// cannot offload even by accident, and the CUDA one looks only at its own
/// runtime folder. The default (`Gpu`) is the checkout/development build that
/// picks a runtime by the vendor it finds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuildVariant {
    Cpu,
    Cuda,
    Gpu,
}

pub const BUILD_VARIANT: BuildVariant = if cfg!(feature = "cpu-only") {
    BuildVariant::Cpu
} else if cfg!(feature = "gpu-cuda") {
    BuildVariant::Cuda
} else {
    BuildVariant::Gpu
};

/// True when this binary was compiled as the CPU-only desktop variant.
///
/// The CPU build ships a CPU `llama-server` and no accelerator backend, so
/// the mode is compiled in rather than left to the environment: launching the
/// window by double-click must not offload to a card that is present.
pub const CPU_ONLY_BUILD: bool = matches!(BUILD_VARIANT, BuildVariant::Cpu);

/// The product name this build shows: `Jynuu CPU`, `Jynuu CUDA`, or plain
/// `Jynuu` for the universal GPU build.
pub fn product_name() -> String {
    match BUILD_VARIANT {
        BuildVariant::Cpu => format!("{APP_NAME} CPU"),
        BuildVariant::Cuda => format!("{APP_NAME} CUDA"),
        BuildVariant::Gpu => APP_NAME.to_string(),
    }
}

/// The effective CPU-only mode for a build: the variant wins over the
/// environment, and the environment can only turn it on for a GPU build.
pub fn cpu_only_for_build(env_flag: bool) -> bool {
    CPU_ONLY_BUILD || env_flag
}

pub const DEFAULT_CONTEXT: u32 = 32_768;
pub const MAX_CONTEXT: u32 = 262_144;
/// The safety margin kept free at the end of a call's context window. It is
/// `ceil(W / 16)`, clamped so tiny windows still keep enough room to format a
/// final request and huge windows do not waste a large share of it.
pub const CONTEXT_MARGIN_DIVISOR: usize = 16;
pub const CONTEXT_MARGIN_MIN: usize = 512;
pub const CONTEXT_MARGIN_MAX: usize = 2_048;
/// Optional material aims for at most this share of the call's maximum input.
/// Mandatory content may exceed the target, but never the hard input ceiling.
pub const CONTEXT_TARGET_PERCENT: usize = 65;
/// The pressure line: once a call's working set reaches this share of its hard
/// input ceiling, optional context is compressed back toward the target.
/// Below it the prompt is left byte-for-byte alone, so the engine's prefix
/// cache is not broken for no reason.
pub const CONTEXT_PRESSURE_PERCENT: usize = 85;
/// How many recent verbatim tokens pressure compression keeps by default. It
/// is a ceiling, never a reservation: `min(3,072, max_input / 6)`.
pub const CONTEXT_RECENT_VERBATIM_TOKENS: usize = 3_072;
/// A folded history message is replaced by a stub no larger than this. The
/// stub keeps the role, the omitted size, failure lines and explicit
/// constraints so the model still knows what happened and what was required.
pub const CONTEXT_FOLD_STUB_CHARS: usize = 240;
/// The first user request is pinned through history fetch when it is no larger
/// than this share of the history budget. A larger request falls back to the
/// newest-first cut rather than squeezing out the latest exchange.
pub const HISTORY_PINNED_SHARE: usize = 3;
/// Automatic checkpoint derivation is on: it is deterministic, costs no model
/// call, and is what makes a long session fit.
pub const CONTEXT_AUTOMATIC_CHECKPOINTS: bool = true;
/// Semantic notes are an experiment, off by default. Automatic passes never
/// call a model for them; only an explicit request may, when there is room.
pub const CONTEXT_SEMANTIC_NOTES: bool = false;
/// No background inference: every call is either the turn's own work or an
/// explicit user request at a safe boundary.
pub const CONTEXT_BACKGROUND_INFERENCE: bool = false;
/// Optional note experiment bounds: one explicit request at a safe boundary
/// gets at most 512 visible output tokens plus the chosen reasoning budget, a
/// handful of bounded cited excerpts, and no near-full-window prompt.
pub const CONTEXT_NOTE_MAX_OUTPUT_TOKENS: usize = 512;
pub const CONTEXT_NOTE_MAX_SOURCES: usize = 6;
pub const CONTEXT_NOTE_EXCERPT_CHARS: usize = 400;

/// The context policy the release runs with. Only policy is exposed here:
/// mandatory admission, the hard input ceiling and the safety margin are never
/// configurable off, because a call that does not fit must be refused rather
/// than silently cut.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextPolicy {
    /// Derive and commit the session checkpoint after turns and on request.
    pub automatic_checkpoints: bool,
    /// Ceiling for recent verbatim history; clamped to `max_input / 6`.
    pub recent_tokens: usize,
    /// Pressure line as a percentage of the hard input ceiling.
    pub pressure_percent: usize,
    /// Repack target as a percentage of the hard input ceiling.
    pub repack_percent: usize,
    /// Optional source-linked notes (experiment, off by default).
    pub semantic_notes: bool,
    /// Background inference is never used by the release.
    pub background_inference: bool,
}

impl Default for ContextPolicy {
    fn default() -> Self {
        Self {
            automatic_checkpoints: CONTEXT_AUTOMATIC_CHECKPOINTS,
            recent_tokens: CONTEXT_RECENT_VERBATIM_TOKENS,
            pressure_percent: CONTEXT_PRESSURE_PERCENT,
            repack_percent: CONTEXT_TARGET_PERCENT,
            semantic_notes: CONTEXT_SEMANTIC_NOTES,
            background_inference: CONTEXT_BACKGROUND_INFERENCE,
        }
    }
}

impl ContextPolicy {
    /// Validate the ordering the compressor relies on: the repack target must
    /// sit strictly below the pressure line, and both must be real shares of
    /// the input ceiling. Background inference cannot be enabled here.
    pub fn validate(&self) -> Result<(), String> {
        if self.repack_percent == 0 || self.repack_percent >= self.pressure_percent {
            return Err(format!(
                "repack target must be greater than 0 and below the pressure line \
                 (repack {}%, pressure {}%)",
                self.repack_percent, self.pressure_percent
            ));
        }
        if self.pressure_percent >= 100 {
            return Err(format!(
                "pressure line must be below 100% (got {}%)",
                self.pressure_percent
            ));
        }
        if self.background_inference {
            return Err("background inference is not part of the context policy".to_string());
        }
        Ok(())
    }

    /// Clamp allocations to the live input envelope: a recent-history ceiling
    /// larger than `max_input / 6` would squeeze out the current request, so it
    /// is reduced the same way `Policy::for_input` reduces it.
    pub fn clamp_to_input(&self, max_input: usize) -> Self {
        Self {
            recent_tokens: self.recent_tokens.min(max_input / 6),
            ..*self
        }
    }

    /// The recent-token ceiling for one input envelope.
    pub fn recent_for_input(&self, max_input: usize) -> usize {
        self.recent_tokens.min(max_input / 6)
    }
}
pub const MAX_TOKENS: usize = 16_384;
pub const PLAN_STEP_CEILING: usize = 20;
/// How many rewrites one turn may buy. Each is a model call, and the failure it
/// answers is usually the same failure for every step of a fan-out.
///
/// This is a per-turn cost bound, not a per-job one: the first job that fails
/// can spend the whole budget climbing `RETRIES_PER_JOB`, and a later job gets
/// fewer rungs. Each job's own `attempts` is recorded on its step and named in
/// the report, so a shortened ladder is visible rather than assumed.
pub const MAX_STEP_PARAMETER_REPAIRS: usize = 2;
pub const MAX_REPLANS_PER_TURN: u32 = 2;
pub const REPLAN_STEPS_PER_ROUND: u32 = 4;

/// How many batches' worth of steps one plan may grow to.
///
/// A plan holds one batch and grows by one batch at a time, so the plan's own
/// length is the only thing that says when a run has planned enough: a model
/// asked for "the next batch" answers happily forever, and every answer is a
/// plan call. Three batches of the preset's budget is the ceiling - the first
/// plan plus two continuations, which is `MAX_REPLANS_PER_TURN` seen from the
/// other side. A batch that would take the plan past it is refused and the turn
/// answers with what ran.
pub const REPLAN_MAX_GROWTH: usize = 3;

pub const STEP_NOTE_RESULT_CHARS: usize = 700;
pub const MAX_TOKENS_AGENT_NOTE: usize = 44;
/// What a step-parameter repair may generate, besides thinking.
///
/// `budget_for` adds the chosen effort's thinking budget on top of this, so the
/// call can deliberate and still return its JSON. The old 400-token *total* was
/// too small to hold both, and a repair that returned nothing dropped the step.
pub const MAX_TOKENS_REPAIR: usize = 800;
/// What `find_file`'s own model call may generate, besides thinking.
pub const MAX_TOKENS_FIND_FILE: usize = 120;
/// What one plan call may generate, besides thinking.
///
/// A plan is JSON bounded by `PLAN_STEP_CEILING`, so the *plan* is a few hundred
/// tokens. It used to inherit `MAX_TOKENS`, the *answer* budget of 16,384 - a
/// long time at the speed a CPU-bound model decodes at, doubled by the one
/// retry, which is how "Planning..." became an hour of nothing. 4,096 bounds
/// the plan JSON with room to spare; `budget_for` adds thinking on top.
pub const MAX_TOKENS_PLAN: usize = 4_096;

/// What one file body may generate when it is drafted at execution, besides
/// thinking.
///
/// A write step's body used to travel inside the plan, which is capped at
/// `MAX_TOKENS_PLAN`. A 40-line file fit; "rewrite the stylesheet and add six
/// project cards" did not, so the planner wrote the step with a `path` and no
/// `content`, nothing validated it, and the call failed at execution with
/// `write requires a content argument`. The body is now written when the step runs,
/// against this budget, so a plan stays a plan and a file is a file.
///
/// 6,000 was a long wait at the speed this model decodes at on CPU, but a
/// 617-line test module came back cut off mid-identifier at that ceiling and
/// was written to disk as if it were a file. The ceiling now leaves room for a
/// whole module, and a reply that still stops at the ceiling is rejected as a
/// fragment rather than written (`ChatStats::truncated`).
pub const MAX_TOKENS_DRAFT: usize = 12_000;
/// How many bodies one turn may draft.
///
/// Every draft is a full model call. Without a bound, a plan that names six
/// files twice - once to read, once to write - would draft the same body
/// twice and pay for it twice.
pub const MAX_DRAFTS_PER_TURN: usize = 6;
/// How much of the file being rewritten the draft call is shown.
///
/// Enough to rewrite a stylesheet or a component without re-reading it, and
/// to copy an `oldString` out of a module when an edit is repaired, and far
/// less than a `read` answer, which is capped at 200,000 chars.
pub const DRAFT_CONTEXT_CHARS: usize = 12_000;
/// How often a call whose text is not typed into the reply - a drafted file
/// body or a call's JSON - reports what it has written, and how much of the
/// latest text that report carries.
///
/// A whole file at CPU decode speed is minutes of tokens that never reach the
/// transcript, and a panel that does not move for minutes is indistinguishable
/// from a hung app. The throttle is what keeps the report a proof of progress
/// rather than a second stream: a few updates a second, each carrying only the
/// tail a reader could be watching.
pub const OUTPUT_PROGRESS_INTERVAL_MS: u64 = 300;
pub const OUTPUT_PROGRESS_TAIL_CHARS: usize = 1_200;
/// The workspace listing handed to the planner, in characters.
///
/// The planner used to plan against a catalog and nothing else, so it guessed
/// paths. A short listing of what is actually in the folder is the cheapest
/// way to stop a plan that reads a file which does not exist.
pub const WORKSPACE_NOTE_CHARS: usize = 1_200;

/// How many tokens each effort level may spend thinking.
///
/// A level has to be predictable to be a setting. The template's instruction
/// ("think carefully", "keep it brief") is advice the model is free to ignore,
/// and it does: a plan-shaped prompt was measured spending 900 tokens
/// deliberating before it wrote a brace, at *every* level. So the instruction
/// decides how it thinks and this decides how long.
///
/// The numbers are a ladder, not a ranking of intelligence: a direct answer
/// rarely needs more than a couple of hundred tokens, a plan needs room to
/// clear the 900 it spends before the first brace, and nothing in this app
/// needs more than two thousand. At CPU speed,
/// that ladder is the difference between a short wait and a long one.
pub const THINK_BUDGET_OFF: usize = 0;
pub const THINK_BUDGET_LOW: usize = 256;
pub const THINK_BUDGET_MEDIUM: usize = 768;
pub const THINK_BUDGET_XHIGH: usize = 2_048;

/// The most any call may think, whatever it asked for.
///
/// This is what the engine is started with, so it holds even for a call that
/// forgot to ask for a budget of its own. Unrestricted is the engine's default,
/// and an unbounded think block is how one turn became an hour.
pub const THINK_BUDGET_CEILING: usize = THINK_BUDGET_XHIGH;

/// The message the engine injects when a call runs out of thinking budget.
///
/// Without one the model is cut off mid-thought and the tokens are simply
/// lost. With one it is told to stop and produce the output, which is the
/// difference between a short answer and no answer.
pub const THINK_BUDGET_MESSAGE: &str =
    "Stop deliberating. Commit to the most likely answer and produce the output now.";
pub const STEP_NOTES_PER_TURN: usize = 12;
pub const MAX_EXTRACT_CHARS: usize = 200_000;
pub const SEARCH_CHARS: usize = 4_000_000;

/// How many lines the legacy `read_file` page showed. The shipped `read` tool
/// has its own cap (`MAX_READ_LINES` = 2,000 lines in `opencode/read.rs`).
pub const READ_PAGE_LINES: usize = 2_000;

/// The character budget of the legacy `read_file` page. The shipped `read`
/// tool caps a page at `MAX_READ_BYTES` = 50 KiB in `opencode/read.rs`.
pub const READ_PAGE_CHARS: usize = 32_000;

/// The observation cap for a `read` result: one page of the ported read tool
/// (50 KiB of file plus numbered-line prefixes, the header and the continue
/// pointer), so the page is not clipped a second time by the loop.
pub const READ_OBSERVATION_CHARS: usize = 64_000;

/// The upper bound on exact text from reads whose observations were compacted
/// and kept in the action loop's working-file block. The block's real budget
/// scales with the window: `file_context_budget` fills the room between the
/// folded transcript and 80% of the call's input ceiling, so a 32k window gets
/// roughly 40,000-60,000 characters and a larger window more, up to this cap.
/// A page that cannot fit is not excerpted unless it cannot fit even alone;
/// the read ledger redirects a repeat read to its exact `offset`/`limit`.
pub const CONTEXT_FILE_CONTEXT_CHARS: usize = 96_000;

/// The smallest excerpt worth showing when a hidden read page no longer fits
/// the working-file block whole. A smaller remainder is left to the read
/// ledger, which forgets the page so the model can read that range again.
pub const CONTEXT_FILE_EXCERPT_MIN_CHARS: usize = 1_000;

/// How much conversation text is replayed into one call. Every turn resends the
/// history, so an unbounded session grows the prompt, the prefill the user waits
/// through, and the KV cache the engine holds until the request no longer fits
/// the context. Only the newest messages that fit inside this budget are sent.
///
/// This is characters, not tokens, and deliberately loose: the model card's
/// 32k context has to hold this, the system prompts, the evidence and the
/// answer, and the answer alone may run to 16k tokens.
pub const HISTORY_BUDGET_CHARS: usize = 24_000;

/// How much of the session checkpoint one call may carry, in tokens. The
/// checkpoint is rendered from durable records, never from a model call, and
/// only the newest tail of the transcript rides beside it.
pub const CHECKPOINT_TOKENS: usize = 600;
/// How many entries a checkpoint keeps; older entries beyond this are dropped
/// from the rendered view, never from the authoritative sources.
pub const CHECKPOINT_MAX_ENTRIES: usize = 64;
/// The longest one grounded constraint or outcome line a checkpoint quotes.
pub const CHECKPOINT_ENTRY_CHARS: usize = 200;

/// What a finished step's result keeps once the step is done. The plan is
/// broadcast over the socket and stored in SQLite, and the evidence builder
/// reads at most 2.5k characters per step; holding a whole 200k-character file
/// read per step only makes every later copy of the turn bigger.
pub const STEP_RESULT_STORE_CHARS: usize = 8_000;

/// How long the legacy `run_command` call waits in the foreground before it is stopped.
pub const SHELL_TIMEOUT_MS: u64 = 120_000;
/// The largest foreground wait a command may ask for. A model that wants a
/// ten-minute build gets ten minutes, not an unbounded wait.
pub const SHELL_MAX_TIMEOUT_MS: u64 = 600_000;
/// One command's inline preview keeps this many lines (half at the start, half
/// at the end) when the output is longer.
pub const SHELL_PREVIEW_LINES: usize = 2_000;
/// The inline preview's character budget. It stays under
/// `STEP_RESULT_STORE_CHARS` so the loop does not cut the cut-note and tail off
/// again before the model reads it.
pub const SHELL_PREVIEW_CHARS: usize = STEP_RESULT_STORE_CHARS - 1_000;
/// The observation cap for a `shell` result: one page of the ported shell tool
/// (50 KiB of output plus its cut note and exit line), so the loop does not
/// cut the cut-note and tail off again before the model reads it.
pub const SHELL_OBSERVATION_CHARS: usize = 64_000;

/// How many full command-output files are kept under `.jynuu/shell-output`.
pub const SHELL_OUTPUT_KEEP: usize = 20;
/// The most a command may print into its saved output file. A runaway command
/// (`yes`, a loop printing a trace) is stopped rather than filling the disk.
pub const SHELL_OUTPUT_MAX_BYTES: u64 = 64 * 1024 * 1024;
/// How long a `wait` call blocks for a background command to finish (~4.5
/// minutes, just under the prompt-cache TTL). It returns with the jobs still
/// running when the window closes; the model calls it again to keep waiting.
pub const SHELL_WAIT_MAX_MS: u64 = 270_000;
/// Where background command records live, under `data_dir`.
///
/// Never the workspace: like runs and tasks, the job list is the app's
/// bookkeeping. The record beside the workspace keeps a command's id, status
/// and output pointer after a restart; its output stays in `.jynuu/shell-output`.
pub const BACKGROUND_DIR: &str = "background";
/// How many settled background command records are kept on disk across restarts.
///
/// Oldest settled records are dropped first; a running job is never dropped,
/// because its record is what lets a restart settle it as interrupted.
pub const BACKGROUND_JOBS_KEEP: usize = 50;

/// The evidence page handed to an answer call.
///
/// One page, newest step first, with a pointer past whatever it could not show.
/// The old builder spent this budget from the *first* step forward, so a long
/// plan showed its oldest results and cut the ones the answer was about. The
/// page is a cache, not an archive: the point is that the model can walk back
/// to what it did not get.
pub const EVIDENCE_BUDGET_CHARS: usize = 6_000;
/// The newest step's share of the page. It is the result the answer is about.
pub const EVIDENCE_NEWEST_CHARS: usize = 2_500;
/// The step before it, which usually supplies the context the newest lacks.
pub const EVIDENCE_SECOND_CHARS: usize = 1_500;
/// What any older step may show. Enough to recognise the result, not to quote
/// it; the pointer carries the rest.
pub const EVIDENCE_STUB_CHARS: usize = 400;
/// The evidence page's optional allowance, in tokens. `EVIDENCE_BUDGET_CHARS`
/// stays the sourcing guard for a single block; the page itself is packed by
/// token cost so headers, pointers, the file index and separators are charged
/// to the same budget. 1,500 tokens is the old 6,000-character page.
pub const EVIDENCE_PAGE_TOKENS: usize = 1_500;
/// The hard ceiling for required evidence on the page (failures, exact anchors,
/// named dependencies). Required content may exceed the optional target but
/// never this ceiling; past it `context::pack::pack` returns a typed stop and
/// the call gate refuses the request.
pub const EVIDENCE_PAGE_MAX_TOKENS: usize = 3_000;
/// How much of the page the file-target index may spend. Beyond this the index
/// is cut with an explicit count of the targets it did not list.
pub const EVIDENCE_INDEX_TOKENS: usize = 240;

/// How much of an acceptance probe's finding is kept on the step.
///
/// The probe writes one line - what it checked and what it saw - and that line
/// is quoted by the reporter. A cap keeps a file body that failed a
/// `contains` check from becoming the report.
pub const ACCEPTANCE_EVIDENCE_CHARS: usize = 240;

/// How many tool steps one turn may run, across every batch it plans.
///
/// `PLAN_STEP_CEILING` is a property of a *plan* - what a model can hold in one
/// JSON object - not of a request. A 24-file job is 48 steps, and the turn used
/// to stop at the end of its first plan and report the rest as undone, which is
/// why a long single message wrote nothing while eight short messages wrote
/// fifteen files. The batch loop is what makes the two the same job; this is
/// the ceiling that keeps it finite.
///
/// 64 is three full batches at the 20-step ceiling: enough for a job a person
/// would actually hand over in one message, and bounded so a planner that keeps
/// inventing work cannot run a machine all afternoon.
pub const TURN_STEP_CEILING: usize = 64;

/// How many items one fan-out turn runs.
///
/// Not `TURN_STEP_CEILING`. That ceiling exists because a model writing a plan
/// loses the thread around six steps; a plan written by a `for` loop has no
/// thread to lose, and a fan-out step costs no model call. What bounds this
/// number is the plan being broadcast on every step, which is quadratic in the
/// step count - so it is a transport bound, not a reasoning one.
pub const FANOUT_MAX_ITEMS: usize = 256;

/// How many files one `organize_files` call may sweep, rename and move in code.
///
/// Bulk organization is deterministic once the user names the rule: one tool
/// call handles a whole folder with no per-file model call and no per-file
/// decode. Five thousand covers a messy Downloads or Desktop folder while
/// bounding the walk and the undo manifest a single call writes.
pub const ORGANIZE_MAX_FILES: usize = 5_000;
/// Longest cleaned file stem before the extension (characters, not bytes).
pub const ORGANIZE_MAX_STEM_CHARS: usize = 100;
/// How many `- old` / `+ new` pairs an approval preview or tool reply lists.
pub const ORGANIZE_PREVIEW_ROWS: usize = 40;
/// Content tokens of one file kept in the master manifest and shown to the
/// model when it names the file: about 100 tokens (~400 chars), never the
/// whole document.
pub const ORGANIZE_NAME_EXCERPT_TOKENS: usize = 100;
/// Files one naming call names at once (the default; a call may ask for
/// another batch size). A batch is cheaper than one call per file and small
/// enough that a truncated reply loses few names.
pub const ORGANIZE_NAME_BATCH: usize = 40;
/// Generation budget for one compact JSON result the model writes (no thinking
/// spent: naming runs with reasoning off).
pub const ORGANIZE_NAME_MAX_TOKENS: usize = 24;
/// Model requests one naming run sends at a time. The local engine serves one
/// sequence, so competing requests queue instead of speeding anything up.
pub const ORGANIZE_NAME_CONCURRENCY: usize = 1;
/// Minimum pause between files the placement worker copies during a live run
/// with a transport attached (0 in tests and scripts), so the output folder
/// fills one file at a time.
pub const ORGANIZE_PLACE_PACE_MS: u64 = 250;
/// Upper bound a `pace_ms` argument may ask for (5 s).
pub const ORGANIZE_PLACE_PACE_MAX_MS: u64 = 5_000;
/// Cap on the adaptive per-file pause, so a slow naming batch cannot stall
/// placement (1.5 s).
pub const ORGANIZE_PLACE_PACE_CEIL_MS: u64 = 1_500;

/// How many separate tasks one request may name.
///
/// A task is not a step: it is a branch the run plans when it reaches it, so
/// each one costs a plan call of its own. Eight is what a person hands over in
/// one message without it being a list of unrelated jobs, and the cap is a
/// budget, not a tidiness rule - a request that names forty things is a request
/// to ask about, not to spend forty plans on.
pub const MAX_TASKS: usize = 8;

/// How many times one task may be planned before the run stops asking.
///
/// Two: the first draft plans the task, the second is the continuation the
/// first said it could not fit. A third would be a task the model cannot size,
/// and asking again is how a turn spends an hour learning nothing.
pub const BRANCH_DRAFTS: u32 = 2;

/// How many model calls one turn may make.
///
/// There is no call ceiling by default. A task that needs thirty tool calls is
/// a task that needs thirty tool calls; a fixed cap stopped it at fifteen
/// (sixteen less the answer's reserved call) with the work half done and asked
/// the user to say "continue". A turn now keeps going until the model answers,
/// the user cancels, the context window refuses the input, or a call fails.
///
/// `usize::MAX` means unbounded. A benchmark, a test or a machine that wants a
/// bounded turn sets `run.call_ceiling` or `JYNUU_MAX_CALLS_PER_TURN`; the
/// meter still enforces an explicit number.
pub const MAX_MODEL_CALLS_PER_TURN: usize = usize::MAX;

/// How long one turn may run before it stops and reports.
///
/// Unlimited by default for the same reason as the call ceiling: on a
/// CPU-bound 35B model fifteen calls can take an hour, so a wall-clock stop is
/// a call ceiling by another name. `u64::MAX` seconds means unbounded;
/// `JYNUU_TURN_WALL_CLOCK_SECS` restores an explicit bound. A stalled request
/// is bounded by the engine's own per-call timeout, not by this.
pub const TURN_WALL_CLOCK_SECS: u64 = u64::MAX;

/// The turn's two ceilings, with the environment able to move them.
///
/// A benchmark that legitimately needs a four-hour run and a laptop that does
/// not should not need two builds. Zero and nonsense are ignored rather than
/// obeyed: a ceiling of zero is a turn that can do nothing, which is never what
/// someone meant to type.
pub fn turn_ceilings() -> (usize, std::time::Duration) {
    let calls = std::env::var("JYNUU_MAX_CALLS_PER_TURN")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|calls| *calls > 0)
        .unwrap_or(MAX_MODEL_CALLS_PER_TURN);
    let secs = std::env::var("JYNUU_TURN_WALL_CLOCK_SECS")
        .ok()
        .and_then(|value| value.parse::<u64>().ok())
        .filter(|secs| *secs > 0)
        .unwrap_or(TURN_WALL_CLOCK_SECS);
    (calls, std::time::Duration::from_secs(secs))
}

/// Where a run's own state lives, under `data_dir`.
///
/// Never the workspace. A user's folder is theirs: a `runs/` directory beside
/// their files would be the app's bookkeeping arriving as their clutter, and it
/// would be indistinguishable from a folder they made.
pub const RUNS_DIR: &str = "runs";

/// The size at which `events.jsonl` is rotated to `events.1.jsonl`.
///
/// One line per finished job is a few hundred bytes, so a megabyte holds
/// thousands of jobs - more than `FANOUT_MAX_ITEMS` by an order of magnitude.
/// The bound exists so a long-lived run cannot grow without one, not to keep the
/// log short.
pub const EVENTS_MAX_BYTES: u64 = 1_048_576;

/// How many finished runs are kept on disk.
///
/// A run directory is a resume point, and a resume point that is never reached
/// is dead weight. Twenty is more than the number of runs a person returns to
/// and few enough that the whole directory stays small. Unfinished runs are
/// never pruned: they are the only thing a resume exists for.
pub const RUN_STATE_KEEP: usize = 20;

/// How much of one clipped tool result is kept as a recoverable artifact.
///
/// A 120 KiB log or a long command result is cut to `STEP_RESULT_STORE_CHARS`
/// before it reaches the plan, so the rest is gone unless something kept it.
/// 256 KiB covers a real build or test log while keeping one captured result
/// cheap beside the model; anything larger records the missing range instead of
/// promising output that is not there.
pub const ARTIFACT_CAPTURE_BYTES: usize = 262_144;

/// How many artifact bytes one run may keep.
///
/// Four full captures per run, shared across all its steps. The cap is a
/// storage bound, not a cache: reaching it refuses a new capture with an
/// explicit reason and never evicts a handle an active binding already relies
/// on.
pub const ARTIFACT_RUN_QUOTA_BYTES: u64 = 4 * 1024 * 1024;

/// How many artifact bytes every run together may keep.
///
/// 64 MiB across the data directory. Pruning runs removes their artifacts with
/// the run directory; this is the ceiling that keeps a long-lived install from
/// growing without one.
pub const ARTIFACT_GLOBAL_QUOTA_BYTES: u64 = 64 * 1024 * 1024;

/// The largest slice one `read_slice` call returns.
///
/// A read is bounded so a caller cannot pull a whole artifact back into the
/// context it was spilled out of. 16 KiB is a few thousand tokens, enough to
/// inspect a failure region and small enough to stay inside one call.
pub const ARTIFACT_MAX_SLICE_BYTES: usize = 16 * 1024;

/// Where a task's own state lives, under `data_dir`.
///
/// Beside `runs/`, and separate from it on purpose. A run is what one turn did;
/// a task is what the user is owed, and it outlives every turn that serves it.
/// Two owners of one fact is the defect this split avoids: a resume reads the
/// task, a report reads the run, and neither reconstructs the other.
pub const TASKS_DIR: &str = "tasks";

/// The size at which a task's `events.jsonl` is rotated.
///
/// The same bound as a run's log and for the same reason: one line per settled
/// job is a few hundred bytes, so a megabyte is thousands of jobs - more than a
/// task of hundreds will ever write in one segment.
pub const TASK_EVENTS_MAX_BYTES: u64 = 1_048_576;

/// How many checkpoints one task keeps.
///
/// A checkpoint is a full copy of the task, so one per job of a five-hundred-job
/// task would be five hundred copies of the same file. Eight is enough to walk
/// back over the last few boundaries - before a destructive write, after a
/// verification, before a shutdown - and small enough that a task directory
/// stays a few hundred kilobytes.
pub const TASK_CHECKPOINTS_KEEP: usize = 8;

/// How many finished tasks are kept on disk.
///
/// The same rule as runs: a finished task is a record, not a resume point, and
/// an unfinished one is never pruned because it is the only thing a resume
/// exists for.
pub const TASK_STORE_KEEP: usize = 40;

/// The size at which a job's output is stored as an artifact instead of inline.
///
/// `task.json` is read on every start, so it is a context budget as much as a
/// storage one. A 200,000-character read kept inline would make every later load
/// pay for it; the same read behind a reference costs one line.
pub const TASK_RESULT_INLINE_CHARS: usize = 4_000;

/// How much of a job's output is kept as its evidence line.
///
/// The evidence is what a report quotes and what a resumed segment reads, so it
/// has to be enough to be actionable and short enough to survive being copied
/// into a prompt beside seven others.
pub const TASK_EVIDENCE_CHARS: usize = 400;

/// How many jobs one task segment may run at the same time.
///
/// Four, and the number is a property of the machine rather than of the
/// scheduler. The work a tool does here is disk-bound and short: a read, a
/// write, a package build. Four overlaps the waits without four copies of a
/// file's bytes in flight, and the claim table is what makes the bound safe
/// rather than merely small. It is not a target - a task whose jobs depend on
/// each other runs one at a time whatever this says.
pub const TASK_WORKERS: usize = 4;

/// How many jobs one task may hold.
///
/// A task of hundreds is the point of the feature, so this is not a plan
/// ceiling; it is the bound that stops a malformed fan-out from turning one
/// request into a million-line state file. Five hundred is ten times the largest
/// real task measured and still a file a person could open.
pub const TASK_MAX_JOBS: usize = 500;

/// How long one task segment may run before it commits and stops.
///
/// The turn itself has no wall-clock ceiling by default (`TURN_WALL_CLOCK_SECS`);
/// this bounds the *segment* of a task that is being worked on outside a turn -
/// a resumed task, or one started from the task panel. An hour, for the same
/// reason a turn used to be an hour: it is what a person will wait for, and past
/// it the task commits what it has and stays resumable.
pub const TASK_SEGMENT_WALL_CLOCK_SECS: u64 = 3_600;

/// How long a cancelled segment waits for its running jobs before taking them
/// away.
///
/// A tool that checks the cancellation token stops immediately; a shell command
/// that has already spawned a child may not stop at all, and this app cannot
/// promise that an arbitrary process dies when asked. Two seconds is long enough
/// for every tool here to notice and short enough that closing the window is
/// never waiting on a build. A job still running at the end of it is recorded
/// `Interrupted` - its outcome is unknown, which is the truth - rather than
/// `Failed`.
pub const TASK_CANCEL_GRACE_MS: u64 = 2_000;

/// How many times a planner that refused the size of a request may be asked
/// again before the turn reports instead.
///
/// A refusal is not a failure to parse - the model understood the request and
/// answered that the job was too large to plan - so repeating the same question
/// cannot help. Each retry therefore asks something strictly smaller: the first
/// names the step budget the model is allowed, the second asks for a single
/// step. Two rungs, because the third would be the same sentence as the second
/// and costs a full plan call to be told so again.
pub const MAX_SIZE_REFUSAL_RETRIES: u32 = 2;

/// How many times one job may be attempted before the turn stops trying.
///
/// An attempt is a real call. The first is the plan's, the second is the
/// rewrite's, the third exists because a rewrite that changed one parameter is
/// usually right about the rest - and a fourth would be a job to re-plan, not a
/// call to repeat.
pub const RETRIES_PER_JOB: u32 = 3;

/// The identical-failure count at which the turn says what it is doing.
///
/// A reader who sees the same red row three times with no explanation assumes
/// the app is broken. One sentence before the last attempt is the difference
/// between a retry and a loop.
pub const LOOP_ADVISE_AT: u32 = 2;

/// The identical-failure count at which the call is refused before it runs.
///
/// Three is `RETRIES_PER_JOB` seen from the other side: the job has already
/// spent its attempts, so a *later* step that repeats the exact call is refused
/// before the environment is asked a fourth time. Refusing before the call is
/// the whole point - a refusal after it would be a report, not a saving.
pub const LOOP_REFUSE_AT: u32 = 3;

/// How many steps in a row may only look at the workspace before a nudge.
///
/// Five reads is a plausible plan; the sixth is a run that has stopped deciding.
/// The nudge is one line in the timeline, not a refusal - looking is not a
/// failure, and a run may legitimately need six files.
pub const LOOK_ONLY_STREAK: usize = 5;

/// How many re-plan rounds may add a step without finishing one.
///
/// A round costs a model call and buys a step. Two rounds that moved nothing
/// from `Pending` to `Done` are not going to move the third, so the run ends
/// with a report instead.
pub const STALL_ROUNDS: u32 = 2;

/// Output ceiling for one progress review call, in tokens.
///
/// The reviewer answers with a small JSON object: a bool, a reason under 30
/// words and an optional next step. 300 tokens is enough for the object and
/// not enough for an essay; the call also runs with thinking off.
pub const PROGRESS_REVIEW_TOKENS: usize = 300;

/// How many of the round's activity rows the progress reviewer reads.
///
/// The last twelve rows are the round's tail: the plan call, the step calls
/// and their results. Older rows are already in the plan state the reviewer
/// is shown.
pub const REVIEW_ROWS: usize = 12;

/// How many times a truncated action reply may be continued before the turn stops.
///
/// A reply cut off at the output ceiling is continued once with the partial
/// text and a line saying where to resume; a second cut-off is continued once
/// more; the third ends the turn with `OutputTruncated` instead of paying for
/// another truncated call. OpenCode's rule (`session/runner/llm.ts`): fail
/// after two output-limit continuations.
pub const TRUNCATION_CONTINUATIONS: u32 = 2;

/// How many prior identical successful calls earn one sentence before the next.
///
/// `LOOP_ADVISE_AT` seen from the success side: two identical successes with
/// nothing changed in between is a repeat rather than a retry, so the third ask
/// runs with one sentence saying so. A notice, not a refusal.
pub const REPEAT_ADVISE_AT: u32 = 2;

/// How many prior identical successful calls refuse the next one before it runs.
///
/// A call that has already succeeded three times with no state change in
/// between has answered its question; a fourth ask costs the same as the first
/// three. The guard refuses it before the environment is touched.
pub const REPEAT_REFUSE_AT: u32 = 3;

/// How many consecutive regressions buy a rollback.
///
/// One is a mistake a later step may still fix. Two is a plan that is drifting.
/// Three is a run whose writes are making the workspace worse, and undoing the
/// last of them is cheaper than watching a fourth.
pub const ROLLBACK_AFTER_REGRESSIONS: u32 = 3;

/// How many checks one job re-probes, and how many backups one path may walk
/// back through.
///
/// One number because it is one question - how far back is worth looking. A
/// path whose fourth backup still fails its check is not a path this run should
/// be guessing about.
pub const REGRESSION_REPROBE_CAP: usize = 4;

/// How many steps one masking epoch lasts.
///
/// The window does not move one step at a time: a boundary that moves on every
/// call invalidates the engine's cached prefix on every call, which costs more
/// prefill than the tokens it saves. Ten steps is one epoch - about the length
/// of a batch in this app - and the boundary moves once when it ends.
pub const MASK_WINDOW_TURNS: usize = 10;

/// The share of a call's evidence budget at which an epoch ends early.
///
/// A run whose outputs are long does not get to wait for ten steps: once the
/// page is at 60% of what the call may spend, the next build masks instead.
pub const MASK_EPOCH_TOKEN_FRACTION: f32 = 0.6;

/// How much of the recitation survives, in chars.
///
/// It is one sentence of goal, one line of progress and the attempt number.
/// Capped because it is repeated on every call, and a reminder that costs more
/// than the thing it reminds you of is a cost, not a control.
pub const RECITATION_CHARS: usize = 400;

/// How many continuation lines a plan may carry into the next batch.
///
/// The list is the batch's memory of what it did not do. A list longer than
/// this is a request that needs a conversation, not a turn.
pub const REMAINING_MAX: usize = 40;

/// How much of one continuation line is kept.
///
/// A line is a pointer to work, not a specification of it: the next batch reads
/// the file it needs, so the line only has to say which file.
pub const REMAINING_ITEM_CHARS: usize = 160;

/// How much of a call's thinking is kept with the turn.
///
/// A thought is persisted so a reloaded session still shows why the model
/// answered as it did, and it is clipped for the same reason a step's result
/// is: the transcript stores the turn, the model is never asked to read it
/// back, and a large model at extra high can think for tens of thousands of characters
/// per call. The clip keeps the start, which is where the model says what it
/// understood the request to be.
pub const THINKING_STORE_CHARS: usize = 12_000;
pub const SMALL_VRAM_GB: f64 = 8.0;

/// The sampling the model card recommends for a reasoning model: thinking
/// mode wants temperature 1.0 and no repetition penalty, and a small
/// `max_tokens` cuts generation off mid-thought before the answer exists.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Sampling {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: i32,
    pub min_p: f64,
    pub presence_penalty: f64,
    pub repetition_penalty: f64,
    pub max_tokens: usize,
}

impl Sampling {
    /// Thinking mode, exactly as the model card recommends.
    pub fn thinking() -> Self {
        Self {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            presence_penalty: 0.0,
            repetition_penalty: 1.0,
            max_tokens: MAX_TOKENS,
        }
    }

    /// Instruct (non-thinking) mode, from the same card.
    pub fn instruct() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.80,
            top_k: 20,
            min_p: 0.0,
            presence_penalty: 1.5,
            repetition_penalty: 1.0,
            max_tokens: MAX_TOKENS,
        }
    }

    /// The agent path. Structured JSON is the one place the card's thinking
    /// defaults are too loose: the planner is the only gate to tool execution,
    /// so a plan that drifts into prose costs the whole turn. Temperature is
    /// held down and repetition is nudged up; the rest follows the card.
    pub fn agent() -> Self {
        Self {
            temperature: 0.6,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            presence_penalty: 0.0,
            repetition_penalty: 1.05,
            max_tokens: MAX_TOKENS,
        }
    }

    /// The final answer path. Prose, not JSON, so the card's thinking values
    /// apply unchanged.
    pub fn answer() -> Self {
        Self::thinking()
    }
}

impl Default for Sampling {
    fn default() -> Self {
        Self::agent()
    }
}

/// How hard the model thinks before it answers.
///
/// The four values are the model's own, read out of the `tokenizer.chat_template`
/// in the model's file rather than assumed:
///
/// * `xhigh` (the template's default) is told to "think carefully through the
///   task, validate key assumptions, consider plausible alternatives";
/// * `medium` is *accepted* but given no instruction: the template tests for
///   `xhigh` and `low` and has no branch for `medium`, so it adds nothing;
/// * `low` is told to "keep your thinking brief and focused, moving directly to
///   the conclusion";
/// * `off` is not an effort level. It sets `enable_thinking: false`, which makes
///   the template emit a *closed* `<think>\n\n</think>` block, so the model
///   starts answering immediately.
///
/// The template raises on any other value, so `from_wire` refuses an unknown
/// one instead of passing it through: a bad string in a UI would otherwise fail
/// inside llama-server, where the error names a Jinja variable and no setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    /// No thinking at all: `enable_thinking: false`.
    Off,
    Low,
    Medium,
    #[default]
    Xhigh,
}

impl ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::Xhigh => "xhigh",
        }
    }

    /// The value to put in `chat_template_kwargs.reasoning_effort`, or `None`
    /// when thinking is off.
    ///
    /// `off` is deliberately not a string here: the template validates this
    /// field against `('xhigh', 'medium', 'low')` and raises on anything else,
    /// so `off` has to travel as `enable_thinking` instead.
    pub fn template_effort(self) -> Option<&'static str> {
        match self {
            Self::Off => None,
            other => Some(other.as_str()),
        }
    }

    /// Whether the model's `<think>` block is left open for it to fill.
    pub fn thinking_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Parse a value off the wire or out of the environment. `None` for
    /// anything the template would reject.
    pub fn from_wire(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Some(Self::Off),
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "xhigh" => Some(Self::Xhigh),
            _ => None,
        }
    }

    /// Every level, slowest-thinking last, for a UI that offers the choice.
    pub fn all() -> [Self; 4] {
        [Self::Off, Self::Low, Self::Medium, Self::Xhigh]
    }

    /// What to call it in a menu.
    pub fn name(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Low => "Low",
            Self::Medium => "Medium",
            Self::Xhigh => "Extra high",
        }
    }

    /// What it does, in the words the reader needs to choose.
    pub fn description(self) -> &'static str {
        match self {
            Self::Off => "No thinking at all. Fastest, and the weakest on anything \
                          that needs several steps worked out.",
            Self::Low => "Brief thinking. The model is told to move straight to the \
                          conclusion.",
            Self::Medium => "The model thinks, but the template adds no instruction \
                            about how hard. The middle of the range.",
            Self::Xhigh => "The most careful setting: the model is told to validate \
                           its assumptions and consider alternatives. Slowest.",
        }
    }

    /// How many tokens this level may spend thinking.
    ///
    /// The template's instruction is a *request*, not a limit: told to "think
    /// carefully", the model can deliberate for thousands of tokens on a
    /// one-line question. A budget is what makes a level mean something a user
    /// can predict, and it is the only part of this setting that shows up in a
    /// stopwatch. At ~5 tok/s on CPU, 2,048 thinking tokens is seven minutes.
    pub fn thinking_budget(self) -> usize {
        match self {
            Self::Off => THINK_BUDGET_OFF,
            Self::Low => THINK_BUDGET_LOW,
            Self::Medium => THINK_BUDGET_MEDIUM,
            Self::Xhigh => THINK_BUDGET_XHIGH,
        }
    }

    /// Position on the ladder, lowest first.
    pub fn rank(self) -> u8 {
        match self {
            Self::Off => 0,
            Self::Low => 1,
            Self::Medium => 2,
            Self::Xhigh => 3,
        }
    }
}

/// What kind of turn this is, decided before any model call is made.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TurnClass {
    /// No tool can serve it: one answer call, no plan.
    Direct,
    /// One or two tool calls, then an answer.
    Tool,
    /// Several tools whose results the answer depends on.
    Complex,
}

/// What kind of model a file is. The catalogue owns this: a second model made
/// a single identity the wrong shape, and `catalog::identify_model` is
/// the one place that answers it.
pub use crate::catalog::{identify_model, ModelIdentity};

/// Runtime configuration, read from the environment with sensible defaults.
#[derive(Debug, Clone)]
pub struct AppConfig {
    pub workspace: PathBuf,
    pub models_dir: PathBuf,
    pub data_dir: PathBuf,
    pub ui_dist: PathBuf,
    pub llama_server: Option<PathBuf>,
    pub model_path: Option<PathBuf>,
    pub host: String,
    pub port: u16,
    pub context: u32,
    pub gpu_layers: i32,
    /// CPU and RAM only: no layer, no KV cache and no host operation is handed
    /// to a device, and the child cannot see one. See `JYNUU_CPU_ONLY`.
    pub cpu_only: bool,
    /// `-t` for the engine, when the user wants a specific core count.
    pub threads: Option<u32>,
    pub mock_model: bool,
    pub allow_any_model: bool,
    pub reasoning_effort: ReasoningEffort,
    /// A smaller model of the *same architecture* to draft for the target, so
    /// the engine can speculate instead of decoding every token itself. `None`
    /// is the default and the normal case: it is the only tok/s lever there is,
    /// and it costs a second model resident in RAM.
    pub draft_model: Option<PathBuf>,
}

impl AppConfig {
    pub fn from_env() -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let data_dir = env_path("JYNUU_DATA_DIR").unwrap_or_else(|| {
            dirs::data_dir()
                .unwrap_or_else(|| cwd.clone())
                .join("jynuu")
        });
        let models_dir = env_path("JYNUU_MODELS_DIR").unwrap_or_else(|| {
            let local = cwd.join("models");
            if local.is_dir() {
                local
            } else {
                data_dir.join("models")
            }
        });
        let workspace = env_path("JYNUU_WORKSPACE").unwrap_or_else(|| cwd.join("agent_workspace"));
        let ui_dist = env_path("JYNUU_UI_DIST").unwrap_or_else(|| cwd.join("ui").join("dist"));
        let llama_server = env_path("JYNUU_LLAMA_SERVER");
        let model_path = env_path("JYNUU_MODEL").or_else(|| saved_model(&data_dir));
        let host = std::env::var("JYNUU_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
        let port = std::env::var("JYNUU_PORT")
            .ok()
            .and_then(|p| p.parse().ok())
            .unwrap_or(8731);
        let context = std::env::var("JYNUU_CONTEXT")
            .ok()
            .and_then(|p| p.parse().ok())
            .unwrap_or(DEFAULT_CONTEXT)
            .min(MAX_CONTEXT);
        let gpu_layers = std::env::var("JYNUU_GPU_LAYERS")
            .ok()
            .and_then(|p| p.parse().ok())
            .unwrap_or(99);
        // CPU-only is a mode, not a layer count. `JYNUU_GPU_LAYERS=0` is not
        // enough on its own: this build's `-ngl` default is `auto`, so omitting
        // the flag lets llama.cpp offload whatever it decides fits, and the KV
        // cache and host operations follow it onto the card.
        let cpu_only = cpu_only_for_build(env_flag("JYNUU_CPU_ONLY"));
        // 0 means "let the engine decide"; it counts physical cores itself.
        let threads = std::env::var("JYNUU_THREADS")
            .ok()
            .and_then(|p| p.parse().ok())
            .filter(|threads| *threads > 0);
        let mock_model = env_flag("JYNUU_MOCK_MODEL");
        let allow_any_model = env_flag("JYNUU_ALLOW_ANY_MODEL");
        let reasoning_effort = std::env::var("JYNUU_REASONING_EFFORT")
            .ok()
            .and_then(|value| ReasoningEffort::from_wire(&value))
            .unwrap_or_default();
        // Off unless a file is named, because the flag is not "make it faster":
        // it is "hold a second model in RAM", and on the 16 GiB machines this app
        // targets that is most of what is left after the target's own weights.
        let draft_model = env_path("JYNUU_DRAFT_MODEL").filter(|path| path.is_file());
        Self {
            workspace,
            models_dir,
            data_dir,
            ui_dist,
            llama_server,
            model_path,
            host,
            port,
            context,
            gpu_layers,
            cpu_only,
            threads,
            mock_model,
            allow_any_model,
            reasoning_effort,
            draft_model,
        }
    }

    /// The model this build will load at startup, if one is present.
    pub fn discover_model(&self) -> Option<PathBuf> {
        if let Some(path) = &self.model_path {
            let path = plain_path(path);
            if path.is_file() {
                return Some(path);
            }
        }
        let mut candidates: Vec<PathBuf> = std::fs::read_dir(plain_path(&self.models_dir))
            .ok()?
            .filter_map(|entry| entry.ok().map(|e| plain_path(&e.path())))
            .filter(|path| identify_model(path).is_some())
            .collect();
        // Catalogue order, then quant order: the model this build was tuned
        // for leads, and within a family the packing stock llama.cpp can read
        // leads. The order is the catalogue's, so a folder holding two models
        // starts the same way on every launch.
        candidates.sort_by_key(|path| crate::catalog::preference_key(path));
        candidates.into_iter().next()
    }

    /// The last model the user loaded, remembered across restarts.
    pub fn remember_model(&self, path: &Path) {
        let _ = std::fs::create_dir_all(&self.data_dir);
        let path = plain_path(path);
        let _ = std::fs::write(self.data_dir.join("last_model.txt"), path.display().to_string());
    }

    /// The model a previous session chose, if that file is still on disk.
    ///
    /// This is the same answer `from_env` reaches at startup, so a load can ask
    /// what it is about to overwrite.
    pub fn remembered_model(&self) -> Option<PathBuf> {
        saved_model(&self.data_dir)
    }

    /// Forget the remembered model. A choice that could not be loaded must not
    /// become the model the next launch tries first.
    pub fn forget_model(&self) {
        let _ = std::fs::remove_file(self.data_dir.join("last_model.txt"));
    }

    /// Remember the folder the user chose to keep models in. The default sits
    /// under `%APPDATA%` on the C: drive, which is often the fullest disk; a
    /// folder on another drive keeps 35 GB of weights off it.
    pub fn remember_models_dir(&self, path: &Path) {
        let _ = std::fs::create_dir_all(&self.data_dir);
        let path = plain_path(path);
        let _ = std::fs::write(
            self.data_dir.join("models_dir.txt"),
            path.display().to_string(),
        );
    }

    /// The models folder chosen last session, when it still exists.
    pub fn saved_models_dir(&self) -> Option<PathBuf> {
        std::fs::read_to_string(self.data_dir.join("models_dir.txt"))
            .ok()
            .map(|saved| plain_path(Path::new(saved.trim())))
            .filter(|path| path.is_dir())
    }

    /// Restore the remembered models folder. Like `apply_saved_workspace`, the
    /// caller decides whether `JYNUU_MODELS_DIR` pins one and must win.
    pub fn apply_saved_models_dir(&mut self) {
        if let Some(saved) = self.saved_models_dir() {
            self.models_dir = saved;
        }
    }

    /// The workspace a previous session chose, if that folder still exists.
    /// A folder that moved or was deleted reads as "no choice" instead of
    /// becoming a root nothing can list.
    pub fn saved_workspace(&self) -> Option<PathBuf> {
        std::fs::read_to_string(self.data_dir.join("workspace.txt"))
            .ok()
            .map(|saved| PathBuf::from(saved.trim()))
            .filter(|path| path.is_dir())
    }

    /// Restore the remembered workspace. The caller decides whether
    /// `JYNUU_WORKSPACE` pins one: an explicit environment path is an
    /// instruction, and a remembered choice must not overrule it.
    pub fn apply_saved_workspace(&mut self) {
        if let Some(saved) = self.saved_workspace() {
            self.workspace = saved;
        }
    }

    /// Point `ui_dist` at the first candidate that holds an `index.html`.
    ///
    /// A checkout serves the UI from `cwd/ui/dist`; an installed bundle keeps
    /// it in the resource directory instead, where `from_env` does not look.
    /// Returns whether the path moved; a `ui_dist` that already has an
    /// `index.html` (including one pinned by `JYNUU_UI_DIST`) is left alone.
    pub fn adopt_ui_dist(&mut self, candidates: &[PathBuf]) -> bool {
        if self.ui_dist.join("index.html").is_file() {
            return false;
        }
        let found = candidates
            .iter()
            .find(|dir| dir.join("index.html").is_file());
        match found {
            Some(dir) => {
                self.ui_dist = dir.clone();
                true
            }
            None => false,
        }
    }

    /// Remember the chosen workspace across restarts, and keep it at the top
    /// of the folders the picker offers next time.
    pub fn remember_workspace(&self, path: &Path) {
        let _ = std::fs::create_dir_all(&self.data_dir);
        let _ = std::fs::write(self.data_dir.join("workspace.txt"), path.display().to_string());
        let mut recent = self.recent_workspaces();
        let key = folder_key(path);
        recent.retain(|existing| folder_key(existing) != key);
        recent.insert(0, path.to_path_buf());
        recent.truncate(RECENT_WORKSPACES);
        let text = recent
            .iter()
            .map(|folder| folder.display().to_string())
            .collect::<Vec<_>>()
            .join("\n");
        let _ = std::fs::write(self.data_dir.join("recent_workspaces.txt"), text);
    }

    /// The folders chosen most recently, newest first. A folder that has moved
    /// or been deleted is left out: the picker offers only what it can open.
    pub fn recent_workspaces(&self) -> Vec<PathBuf> {
        let Ok(text) = std::fs::read_to_string(self.data_dir.join("recent_workspaces.txt")) else {
            return Vec::new();
        };
        let mut seen = std::collections::HashSet::new();
        text.lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .map(PathBuf::from)
            .filter(|path| path.is_dir())
            .filter(|path| seen.insert(folder_key(path)))
            .take(RECENT_WORKSPACES)
            .collect()
    }
}

/// How many folders the picker keeps under "Recent".
pub const RECENT_WORKSPACES: usize = 8;

/// The shape of a workspace index this build can read.
///
/// The index is derived data, so a number this build does not know is not an
/// error to recover from - it is an old cache to move aside and rebuild. Bump
/// this whenever a field changes meaning, never to force a rebuild by hand.
pub const WORKSPACE_MEMORY_SCHEMA: u32 = 1;

/// How many files one workspace index may hold.
///
/// A workspace memory is a summary of a project, not a mirror of it. Past this
/// the walk stops and says so (`Scan::capped`), which is a true statement about
/// a large folder; reading all of it anyway would be the slow failure this
/// subsystem exists to remove.
pub const MEMORY_MAX_FILES: usize = 4_000;

/// The largest file whose text is extracted.
///
/// Above this a file is inventoried by name and size with a note saying its
/// text was not read. A model beside the loaded engine cannot afford the other
/// answer: one 200 MB log would decide the app's peak memory.
pub const MEMORY_MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;

/// How much text one chunk holds before it is cut.
///
/// Large enough that a paragraph stays a paragraph - a chunk that is half a
/// sentence retrieves badly and anchors to a line range nobody can check - and
/// small enough that eight hits fit inside the evidence budget with room left
/// for the request.
pub const MEMORY_CHUNK_CHARS: usize = 800;

/// How many chunks one file may contribute.
///
/// A generated file or a data dump can produce thousands of segments from one
/// path. Capping per file keeps one file from crowding every other file out of
/// the ranking, which is a retrieval failure that looks like a ranking bug.
pub const MEMORY_MAX_CHUNKS_PER_FILE: usize = 32;

/// How many chunks one workspace may hold in total.
///
/// The per-file cap alone does not bound the index: four thousand files at the
/// per-file maximum is hundreds of megabytes of JSON held in memory beside a
/// model that already wants most of the machine. This is the cap that makes the
/// footprint a number rather than a hope, and a sync that reaches it says so
/// instead of quietly indexing what it could.
pub const MEMORY_MAX_CHUNKS: usize = 30_000;

/// How many hits one retrieval may return.
///
/// A planner reads a short list. Returning more does not make it better
/// informed, it makes the prompt longer and the answer slower.
pub const MEMORY_QUERY_RESULTS: usize = 8;

/// How many files one sync may extract.
///
/// The first sync of a folder is the only expensive one, and a budget is what
/// keeps it from reading four thousand files in a single turn. What the budget
/// did not reach is reported as `pending`, which is a true statement about
/// work still to do - unlike a sync that quietly indexed half the folder and
/// then answered questions as though it had seen all of it.
pub const MEMORY_SYNC_FILES: usize = 96;

/// How many unchanged files a fast sync still rehashes.
///
/// Size and modification time are the cheap signals and they both lie: an edit
/// that preserves both is invisible to metadata. One bounded slice per sync
/// means every file is eventually checked against its content, without reading
/// the whole folder on any single turn.
pub const MEMORY_REHASH_SLICE: usize = 64;

/// How much retrieved text is rendered into a prompt.
///
/// Hits are evidence, and evidence is capped everywhere else in this app for
/// the same reason: the context is 32k and shared with the request.
pub const MEMORY_EVIDENCE_CHARS: usize = 2_400;

/// How many knowledge lines a prompt may carry.
///
/// Knowledge is the smallest and most valuable part of the memory, so it gets
/// its own cap rather than competing with chunk text for the evidence budget.
pub const MEMORY_KNOWLEDGE_LINES: usize = 24;

/// How many knowledge items one workspace may keep.
///
/// Unbounded growth is how a memory becomes a liability: every item is a claim
/// that has to be re-checked when its sources change. Past this the oldest
/// non-live items are dropped first, so what is dropped is what was already
/// wrong.
pub const MEMORY_MAX_KNOWLEDGE: usize = 400;

/// Windows compares folder names without case; a path typed in a different
/// case is the same folder, not a second recent entry.
fn folder_key(path: &Path) -> String {
    let text = path.display().to_string();
    if cfg!(windows) {
        text.to_ascii_lowercase()
    } else {
        text
    }
}

/// The readable form of a path: Windows `canonicalize` (and some dialog
/// backends) return a verbatim path (`\\?\C:\...`). Rust's own file APIs take
/// that form, but llama.cpp does not - it turns the separators into `/` and
/// then cannot open `\\?\C:/...`, which reads as a model that will not load.
/// Anything that leaves this process (an engine argument, a saved choice, a
/// path sent to the UI) is this form instead.
pub fn plain_path(path: &Path) -> PathBuf {
    let text = path.display().to_string();
    #[cfg(windows)]
    {
        if let Some(rest) = text.strip_prefix(r"\\?\") {
            if let Some(network) = rest.strip_prefix(r"UNC\") {
                return PathBuf::from(format!(r"\\{network}"));
            }
            return PathBuf::from(rest);
        }
    }
    PathBuf::from(text)
}

fn env_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .map(|value| plain_path(Path::new(&value)))
        .filter(|p| !p.as_os_str().is_empty())
}

/// The file `remember_model` wrote, when it still exists. A model the user
/// deleted is not a choice: it reads as "none", and the picker offers a
/// download instead of a path that cannot load.
fn saved_model(data_dir: &Path) -> Option<PathBuf> {
    let saved = std::fs::read_to_string(data_dir.join("last_model.txt")).ok()?;
    let path = plain_path(Path::new(saved.trim()));
    path.is_file().then_some(path)
}

fn env_flag(key: &str) -> bool {
    matches!(
        std::env::var(key).unwrap_or_default().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(prefix: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("jynuu-{prefix}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    #[test]
    fn a_cpu_only_build_is_cpu_only_whatever_the_environment_says() {
        // The variant is compiled in; the environment can only switch the GPU
        // build into the same mode, never out of it.
        assert!(cpu_only_for_build(true));
        assert_eq!(cpu_only_for_build(false), CPU_ONLY_BUILD);
    }

    #[test]
    fn the_build_variant_names_the_product_and_the_runtime() {
        match BUILD_VARIANT {
            BuildVariant::Cpu => {
                assert!(CPU_ONLY_BUILD);
                assert_eq!(product_name(), "Jynuu CPU");
            }
            BuildVariant::Cuda => {
                assert!(!CPU_ONLY_BUILD);
                assert_eq!(product_name(), "Jynuu CUDA");
            }
            BuildVariant::Gpu => {
                assert!(!CPU_ONLY_BUILD);
                assert_eq!(product_name(), "Jynuu");
            }
        }
    }

    #[test]
    fn a_bundle_ui_is_adopted_only_when_the_configured_one_is_missing() {
        let mut config = AppConfig::from_env();
        let cwd_dist = scratch("ui-cwd");
        let resource_dist = scratch("ui-resource");
        std::fs::write(resource_dist.join("index.html"), "<html>app</html>").unwrap();
        config.ui_dist = cwd_dist.clone();

        // A candidate without index.html is not a UI.
        let empty = scratch("ui-empty");
        assert!(!config.adopt_ui_dist(&[empty.clone()]));
        assert_eq!(config.ui_dist, cwd_dist, "no index means no move");

        assert!(config.adopt_ui_dist(&[empty.clone(), resource_dist.clone()]));
        assert_eq!(config.ui_dist, resource_dist, "the bundled UI is adopted");

        // A checkout that already has its UI keeps it, even if a bundle exists.
        let mut config = AppConfig::from_env();
        let checkout = scratch("ui-checkout");
        std::fs::write(checkout.join("index.html"), "<html>checkout</html>").unwrap();
        config.ui_dist = checkout.clone();
        assert!(!config.adopt_ui_dist(&[resource_dist.clone()]));
        assert_eq!(config.ui_dist, checkout);

        let _ = std::fs::remove_dir_all(&cwd_dist);
        let _ = std::fs::remove_dir_all(&empty);
        let _ = std::fs::remove_dir_all(&resource_dist);
        let _ = std::fs::remove_dir_all(&checkout);
    }

    #[test]
    fn a_chosen_workspace_is_restored_and_a_missing_one_is_ignored() {
        let data = scratch("workspace-data");
        let chosen = scratch("workspace-chosen");
        let mut config = AppConfig::from_env();
        config.data_dir = data.clone();
        config.workspace = scratch("workspace-default");

        config.remember_workspace(&chosen);
        config.workspace = scratch("workspace-default");
        config.apply_saved_workspace();
        assert_eq!(config.workspace, chosen, "the remembered folder wins");

        std::fs::remove_dir_all(&chosen).unwrap();
        config.workspace = scratch("workspace-default-2");
        let fallback = config.workspace.clone();
        config.apply_saved_workspace();
        assert_eq!(
            config.workspace, fallback,
            "a folder that is gone does not become the root"
        );

        let _ = std::fs::remove_dir_all(&data);
        let _ = std::fs::remove_dir_all(&config.workspace);
    }

    /// The models folder is chosen in the model menu and restored on the next
    /// launch; a folder that disappeared is ignored so the default comes back.
    #[test]
    fn a_chosen_models_folder_is_restored_and_a_missing_one_is_ignored() {
        let data = scratch("models-dir-data");
        let chosen = scratch("models-dir-chosen");
        let mut config = AppConfig::from_env();
        config.data_dir = data.clone();
        let fallback = scratch("models-dir-default");
        config.models_dir = fallback.clone();

        config.remember_models_dir(&chosen);
        assert_eq!(config.saved_models_dir().as_ref(), Some(&chosen));
        config.models_dir = fallback.clone();
        config.apply_saved_models_dir();
        assert_eq!(config.models_dir, chosen, "the remembered folder wins");

        std::fs::remove_dir_all(&chosen).unwrap();
        config.models_dir = fallback.clone();
        config.apply_saved_models_dir();
        assert_eq!(config.models_dir, fallback, "a folder that is gone is ignored");

        let _ = std::fs::remove_dir_all(&data);
        let _ = std::fs::remove_dir_all(&fallback);
    }

    /// A path that reaches llama.cpp must not carry the Windows verbatim
    /// prefix: llama.cpp rewrites its separators and then cannot open the
    /// file, so a model picked from another drive failed to load.
    #[test]
    fn a_verbatim_windows_path_is_handed_on_in_its_readable_form() {
        #[cfg(windows)]
        {
            assert_eq!(
                plain_path(Path::new(r"\\?\C:\models\m.gguf")),
                PathBuf::from(r"C:\models\m.gguf")
            );
            assert_eq!(
                plain_path(Path::new(r"\\?\UNC\server\share\m.gguf")),
                PathBuf::from(r"\\server\share\m.gguf")
            );
        }
        assert_eq!(
            plain_path(Path::new(r"C:\models\m.gguf")),
            PathBuf::from(r"C:\models\m.gguf")
        );
    }

    #[test]
    fn a_remembered_model_is_saved_without_a_verbatim_prefix() {
        let data = scratch("plain-model-data");
        let folder = scratch("plain-model-folder");
        let model = folder.join("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf");
        std::fs::write(&model, b"gguf").unwrap();
        let verbatim = if cfg!(windows) {
            PathBuf::from(format!(r"\\?\{}", model.display()))
        } else {
            model.clone()
        };
        let mut config = AppConfig::from_env();
        config.data_dir = data.clone();
        config.remember_model(&verbatim);
        let saved = std::fs::read_to_string(data.join("last_model.txt")).unwrap();
        assert_eq!(saved, model.display().to_string(), "the readable path is what is saved");
        assert_eq!(saved_model(&data), Some(model), "and what the next launch reads back");
        let _ = std::fs::remove_dir_all(&data);
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn recent_workspaces_are_newest_first_distinct_and_only_existing() {
        let data = scratch("recent-data");
        let mut config = AppConfig::from_env();
        config.data_dir = data.clone();
        let folders: Vec<PathBuf> = (0..RECENT_WORKSPACES + 2)
            .map(|index| scratch(&format!("recent-{index}")))
            .collect();
        for folder in &folders {
            config.remember_workspace(folder);
        }

        let recent = config.recent_workspaces();
        assert_eq!(recent.len(), RECENT_WORKSPACES, "the list is capped");
        assert_eq!(recent[0], folders[folders.len() - 1], "newest first");
        assert_eq!(recent[1], folders[folders.len() - 2]);

        config.remember_workspace(&folders[1]);
        let recent = config.recent_workspaces();
        assert_eq!(recent[0], folders[1], "choosing again moves it to the front");
        assert_eq!(
            recent.iter().filter(|path| *path == &folders[1]).count(),
            1,
            "a folder appears once"
        );

        std::fs::remove_dir_all(&folders[1]).unwrap();
        assert!(
            !config.recent_workspaces().iter().any(|path| path == &folders[1]),
            "a missing folder is not offered"
        );

        for folder in &folders {
            let _ = std::fs::remove_dir_all(folder);
        }
        let _ = std::fs::remove_dir_all(&data);
    }

    /// The model the user chose last time is the model this launch starts
    /// with - but only while the file is still there. A deleted model reads as
    /// no choice, so the app offers a download instead of a path that cannot
    /// load, and forgetting is how a refused choice stops being tried first.
    #[test]
    fn a_chosen_model_is_remembered_and_a_missing_one_is_forgotten() {
        let data = scratch("model-memory-data");
        let mut config = AppConfig::from_env();
        config.data_dir = data.clone();
        let model = data.join("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf");
        std::fs::write(&model, b"gguf").unwrap();

        assert_eq!(config.remembered_model(), None, "nothing chosen yet");
        config.remember_model(&model);
        assert_eq!(config.remembered_model().as_ref(), Some(&model));
        assert_eq!(
            saved_model(&data).as_ref(),
            Some(&model),
            "the next launch reads the same file back"
        );

        config.forget_model();
        assert_eq!(config.remembered_model(), None);

        config.remember_model(&model);
        std::fs::remove_file(&model).unwrap();
        assert_eq!(
            config.remembered_model(),
            None,
            "a file the user deleted is not a choice"
        );

        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn the_model_card_sampling_is_preserved() {
        let thinking = Sampling::thinking();
        assert_eq!(thinking.temperature, 1.0);
        assert_eq!(thinking.top_p, 0.95);
        assert_eq!(thinking.top_k, 20);
        assert_eq!(thinking.min_p, 0.0);
        assert_eq!(thinking.repetition_penalty, 1.0);
    }

    /// The wire names are the template's own. `off` is the one that is not an
    /// effort level, so it must never reach `reasoning_effort` - the template
    /// validates that field against three values and raises on a fourth.
    #[test]
    fn only_the_levels_the_template_accepts_reach_it() {
        for effort in ReasoningEffort::all() {
            match effort.template_effort() {
                Some(value) => assert!(
                    matches!(value, "low" | "medium" | "xhigh"),
                    "{value} is not a value the template accepts"
                ),
                None => assert_eq!(effort, ReasoningEffort::Off),
            }
        }
        assert_eq!(ReasoningEffort::Off.template_effort(), None);
        assert!(!ReasoningEffort::Off.thinking_enabled());
        for effort in [ReasoningEffort::Low, ReasoningEffort::Medium, ReasoningEffort::Xhigh] {
            assert!(effort.thinking_enabled(), "{effort:?} keeps the think block open");
        }
    }

    /// A value the template would reject is refused here rather than becoming a
    /// Jinja error inside llama-server, which names a template variable and no
    /// setting the user could change.
    #[test]
    fn an_unknown_effort_is_refused_rather_than_passed_through() {
        assert_eq!(ReasoningEffort::from_wire("low"), Some(ReasoningEffort::Low));
        assert_eq!(ReasoningEffort::from_wire("  XHIGH "), Some(ReasoningEffort::Xhigh));
        assert_eq!(ReasoningEffort::from_wire("Medium"), Some(ReasoningEffort::Medium));
        assert_eq!(ReasoningEffort::from_wire("off"), Some(ReasoningEffort::Off));
        assert_eq!(ReasoningEffort::from_wire("none"), Some(ReasoningEffort::Off));

        for bad in ["", "high", "max", "ultra", "0", "true"] {
            assert_eq!(ReasoningEffort::from_wire(bad), None, "{bad:?} must not parse");
        }
    }

    /// The default is the template's own default, so a client that sends
    /// nothing gets the behaviour the model was tuned for.
    #[test]
    fn the_default_is_the_templates_default() {
        assert_eq!(ReasoningEffort::default(), ReasoningEffort::Xhigh);
        assert_eq!(ReasoningEffort::default().as_str(), "xhigh");
    }

    /// Every level can be named and described, because the UI offers them from
    /// this list rather than from a second copy of it.
    #[test]
    fn every_level_is_offered_with_words() {
        let all = ReasoningEffort::all();
        assert_eq!(all.len(), 4);
        for effort in all {
            assert!(!effort.name().is_empty());
            assert!(
                effort.description().len() > 20,
                "{effort:?} needs a description a reader can choose from"
            );
        }
        assert_eq!(all[0], ReasoningEffort::Off, "cheapest first");
        assert_eq!(all[3], ReasoningEffort::Xhigh, "most careful last");
    }

    /// A level that cannot say how long it may think is not a setting a user
    /// can predict, so every level carries a budget and the ladder only ever
    /// goes up. `off` must be zero, or "no thinking" would still cost tokens.
    #[test]
    fn every_level_has_a_budget_and_the_ladder_only_climbs() {
        assert_eq!(ReasoningEffort::Off.thinking_budget(), 0);
        let all = ReasoningEffort::all();
        for pair in all.windows(2) {
            assert!(
                pair[0].thinking_budget() < pair[1].thinking_budget(),
                "{:?} must think less than {:?}",
                pair[0],
                pair[1]
            );
            assert!(pair[0].rank() < pair[1].rank());
        }
    }

    /// No call may think past the ceiling the engine is started with, whatever
    /// level it asked for. An unbounded think block is what turned one turn
    /// into an hour.
    #[test]
    fn no_level_thinks_past_the_engine_ceiling() {
        for effort in ReasoningEffort::all() {
            assert!(
                effort.thinking_budget() <= THINK_BUDGET_CEILING,
                "{effort:?} exceeds the ceiling the engine enforces"
            );
        }
        assert!(THINK_BUDGET_CEILING > 0, "a ceiling of zero would forbid thinking entirely");
        assert!(
            THINK_BUDGET_CEILING < MAX_TOKENS_PLAN,
            "a plan's thinking has to leave room for the JSON inside the plan budget"
        );
    }

    #[test]
    fn context_controls_policy_defaults_validate_and_clamp_to_the_envelope() {
        let policy = ContextPolicy::default();
        assert!(policy.validate().is_ok());
        assert!(policy.automatic_checkpoints);
        assert!(!policy.semantic_notes);
        assert!(!policy.background_inference);
        assert_eq!(policy.pressure_percent, 85);
        assert_eq!(policy.repack_percent, 65);

        // Ordering is enforced: repack must be below pressure, pressure below 100.
        let bad_repack = ContextPolicy { repack_percent: 85, ..policy };
        assert!(bad_repack.validate().is_err());
        let zero_repack = ContextPolicy { repack_percent: 0, ..policy };
        assert!(zero_repack.validate().is_err());
        let bad_pressure = ContextPolicy { pressure_percent: 100, ..policy };
        assert!(bad_pressure.validate().is_err());
        let background = ContextPolicy { background_inference: true, ..policy };
        assert!(background.validate().is_err());

        // The recent ceiling is a ceiling, never a reservation: a tiny envelope
        // clamps it to max_input / 6, a large one leaves it at 3,072.
        assert_eq!(policy.recent_for_input(1_000), 166);
        assert_eq!(policy.clamp_to_input(1_000).recent_tokens, 166);
        assert_eq!(policy.recent_for_input(32_000), CONTEXT_RECENT_VERBATIM_TOKENS);
    }
}
