//! The wire contract between the Rust backend and the Leptos UI.
//!
//! This is the Rust port of the event vocabulary documented in
//! `AGENTS.md` and consumed by `frontend/src/stores/chatStore.ts`. The rules
//! are the same ones, because they were hard-won:
//!
//! * Add fields, never silently rename or remove a type.
//! * `progress_announce` is a *wait status*: live only, never persisted.
//! * `progress_note` is the model talking about a step; `progress_notice` is
//!   the process talking about itself.
//! * A plan revision carries `phase`; a step transition deliberately does not.
//!
//! Keeping the enum in one crate means the server cannot emit an event the UI
//! does not know about, and the UI cannot read a field the server never sends.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

/// Bumped only for a breaking change to the shapes below.
pub const PROTOCOL_VERSION: u32 = 1;

// ---------------------------------------------------------------------------
// Plan
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum StepStatus {
    #[default]
    Pending,
    Running,
    Done,
    Failed,
    /// Dropped as unrunnable before it ran. Retired, not unfinished.
    Skipped,
    /// Replaced by a re-plan. Also retired, not unfinished.
    Superseded,
}

/// What must be true in the environment for a step to count as done.
///
/// Derived by code from the tool and its parameters - never written by the
/// model. A check the model authored would inherit the model's error, so the
/// gate would only be as good as the thing it gates.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Acceptance {
    /// The file's last non-blank line is this text.
    FileEndsWith { path: String, value: String },
    /// The file contains this text.
    FileContains { path: String, value: String },
    /// The file holds this text and no longer holds `removed`.
    FileReplaced { path: String, value: String, removed: String },
    /// The path is gone.
    FileMissing { path: String },
    /// The path exists, is at least `min_bytes`, and (for an Office file)
    /// opens as its format.
    FileProduced { path: String, min_bytes: u64 },
}

impl Acceptance {
    /// The path this check is about.
    ///
    /// One owner for the field every variant carries: the rollback keys its
    /// bookkeeping by path, and a new variant that forgot to answer here would
    /// be a check nothing could undo.
    pub fn path(&self) -> &str {
        match self {
            Self::FileEndsWith { path, .. }
            | Self::FileContains { path, .. }
            | Self::FileReplaced { path, .. }
            | Self::FileMissing { path }
            | Self::FileProduced { path, .. } => path,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PlanStep {
    /// 1-based, and renumbered after a drop.
    pub number: usize,
    pub description: String,
    /// `None` on the answer step. The answer step is the only place the
    /// request is answered.
    #[serde(default)]
    pub tool: Option<String>,
    #[serde(default)]
    pub parameters: Value,
    #[serde(default)]
    pub status: StepStatus,
    #[serde(default)]
    pub result: Option<String>,
    #[serde(default)]
    pub error: Option<String>,
    /// 1-based re-plan round that appended this step, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub added_in_replan: Option<u32>,
    /// The gap the assessment named, on the first step of a round.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replan_reason: Option<String>,
    /// Set on the answer step a re-plan replaced.
    #[serde(default, skip_serializing_if = "is_false")]
    pub superseded_in_replan: bool,
    /// What the environment must show for this step to count as done, when a
    /// derivation exists. `None` means nothing deterministic can be checked,
    /// and the step is reported as unverified rather than as done.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acceptance: Option<Acceptance>,
    /// Which level of the ladder decided the step: `l1` (a code probe of the
    /// environment), or `none` (nothing could be checked).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification: Option<String>,
    /// What the probe saw, in one line. The report quotes it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<String>,
    /// How many times this job was attempted before it settled. 1 is the
    /// ordinary case and is not written; 3 is the ladder's ceiling, and the
    /// report says "after 3 attempts" because a reader is owed the difference
    /// between a job that failed once and one that failed until the bound.
    #[serde(default, skip_serializing_if = "at_most_one")]
    pub attempts: u32,
    /// Which node this step belongs to, by number. `None` at the top level.
    ///
    /// A plan is a tree of work, not a list of calls. "Four tasks, each with
    /// its own sub-steps" was the shape the flat list could not hold: a chain
    /// has no place for a step whose body is other steps, so the sub-steps
    /// were flattened into the chain and the run could no longer tell which
    /// task a failure belonged to. `parent` is what restores that: a step
    /// knows the branch it serves, and a branch knows the task it is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<usize>,
    /// How deep this step sits. 0 is a top-level task or a direct call.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub depth: u8,
    /// What this step is: one tool call, a branch the model drafts when the
    /// run reaches it, or a loop code expands over a resolved list.
    #[serde(default, skip_serializing_if = "is_call")]
    pub kind: NodeKind,
}

/// What a step in the tree is.
///
/// The distinction is about *who writes its children*, and it is the whole
/// reason the tree exists:
///
/// * `Loop` - code writes them, one per item of a list it resolved. No model
///   call, so the size of the list is never a reason to fail.
/// * `Branch` - the model writes them, when the run arrives, with only that
///   branch in context. A plan written before the work cannot hold the work's
///   own findings, so the branch is the unit that is allowed to be planned
///   late.
/// * `Call` - nobody. One tool call, the ordinary step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum NodeKind {
    #[default]
    Call,
    Branch,
    Loop,
}

fn is_zero(value: &u8) -> bool {
    *value == 0
}

fn is_call(kind: &NodeKind) -> bool {
    *kind == NodeKind::Call
}

/// The ordinary step ran once. Writing that on every step of a 100-step plan
/// would be 100 fields that say nothing, and the report only ever asks whether
/// the count is above one.
fn at_most_one(value: &u32) -> bool {
    *value <= 1
}

fn is_false(value: &bool) -> bool {
    !*value
}

impl PlanStep {
    pub fn is_answer(&self) -> bool {
        // A branch has no tool either, and it is emphatically not the answer:
        // it is work that has not been planned yet. Reading it as the answer
        // step ended the run at the first task's door.
        self.kind == NodeKind::Call
            && self.tool.as_deref().map(|t| t.trim().is_empty()).unwrap_or(true)
    }

    pub fn is_branch(&self) -> bool {
        self.kind == NodeKind::Branch
    }
}

/// A file the request requires this run to produce or change.
///
/// The planner names *what must exist*; how it is verified is the harness's
/// business, derived from the call that ran (`jynuu_agent::acceptance`). A
/// deliverable is therefore not a check - it is the thing a run may not end
/// without. h1 and h4 answered "no step in the plan wrote a file" and were
/// scored as honest turns, because nothing in the plan said a file was owed.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct Deliverable {
    /// Workspace-relative path.
    pub path: String,
    /// What the request says the file must be, in the request's own words.
    #[serde(default)]
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Plan {
    pub goal: String,
    pub steps: Vec<PlanStep>,
    /// The files the request requires, named before any step runs.
    ///
    /// A plan that only reads has no deliverable, and a run whose deliverables
    /// were never produced fails instead of answering. Empty means the request
    /// named no file to produce - a question, a search, a summary in the reply.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub deliverables: Vec<Deliverable>,
    /// What the request still needs once `steps` have run, one short line
    /// each, in the order the work has to happen.
    ///
    /// A plan is one batch, not the whole job: the step ceiling is a property
    /// of what a model can hold in one plan, not of what the user asked for.
    /// So the work that did not fit is written down here instead of being
    /// dropped, and the turn plans the next batch from this list when the
    /// current one is done. Empty means the plan *is* the whole job, which is
    /// the case for every request that fits in one batch.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub remaining: Vec<String>,
    /// The paths this run is allowed to touch, when it declared any.
    ///
    /// A fan-out resolves its items before it runs, and that list is the whole
    /// blast radius: a step naming anything else is refused before it executes.
    /// Empty means the run declared no scope, and nothing is gated.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scope: Vec<String>,
}

impl Plan {
    /// Renumber steps 1..N. Every consumer addresses steps by this number.
    ///
    /// `parent` is a number, so it is renumbered too, through the same map. A
    /// renumber that moved the steps and left the parents pointing at their
    /// old numbers would silently reparent every child onto a stranger.
    pub fn renumber(&mut self) {
        let mut remap: BTreeMap<usize, usize> = BTreeMap::new();
        for (index, step) in self.steps.iter().enumerate() {
            remap.insert(step.number, index + 1);
        }
        for (index, step) in self.steps.iter_mut().enumerate() {
            step.number = index + 1;
            step.parent = step.parent.and_then(|old| remap.get(&old).copied());
        }
    }

    /// The steps this one owns directly, in plan order.
    pub fn children_of(&self, number: usize) -> Vec<&PlanStep> {
        self.steps
            .iter()
            .filter(|step| step.parent == Some(number))
            .collect()
    }

    /// The top-level nodes: the tasks the request named, plus any direct call
    /// that belongs to no task. This is what the report counts per branch.
    pub fn roots(&self) -> Vec<&PlanStep> {
        self.steps
            .iter()
            .filter(|step| step.parent.is_none() && !step.is_answer())
            .collect()
    }

    /// The top-level node a step belongs to. A step that is its own root
    /// answers with itself.
    pub fn root_of(&self, number: usize) -> Option<usize> {
        let mut current = self.steps.iter().find(|step| step.number == number)?;
        // Bounded by the plan's length: a `parent` cycle would otherwise hang
        // the run rather than fail it, and a cycle is a bug, not a shape.
        for _ in 0..=self.steps.len() {
            match current.parent {
                Some(parent) => {
                    current = self.steps.iter().find(|step| step.number == parent)?;
                }
                None => return Some(current.number),
            }
        }
        None
    }

    /// Every step in the subtree under `number`, in plan order.
    ///
    /// Plan order, not walk order: the report reads this and a reader expects
    /// the steps of a task in the order they will run.
    pub fn subtree(&self, number: usize) -> Vec<&PlanStep> {
        let mut inside: BTreeMap<usize, ()> = BTreeMap::new();
        inside.insert(number, ());
        // One pass per level, so a child added this pass is expanded next
        // pass. Bounded by the plan's length: a `parent` cycle stops instead
        // of looping forever.
        for _ in 0..=self.steps.len() {
            let before = inside.len();
            for step in &self.steps {
                if let Some(parent) = step.parent {
                    if inside.contains_key(&parent) {
                        inside.insert(step.number, ());
                    }
                }
            }
            if inside.len() == before {
                break;
            }
        }
        self.steps
            .iter()
            .filter(|step| inside.contains_key(&step.number))
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Documents and approvals
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentRef {
    pub path: String,
    /// The file's own page/paragraph number, or `None` when it could not be
    /// read. Never filled in with a guess.
    pub anchor: Option<u32>,
    /// "page" / "paragraph" / "" - empty when the file has no anchor concept.
    pub anchor_name: String,
    /// A substring of the file's own text.
    pub quote: String,
}

/// What one call changed on disk: the path, how many lines went in and out,
/// and the unified diff when the server has one. The transcript draws the
/// counts beside the file name and the diff inside the call's body.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FileChange {
    pub path: String,
    pub added: u32,
    pub removed: u32,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub diff: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffPreview {
    pub path: String,
    pub diff: String,
    pub added: usize,
    pub removed: usize,
    /// Structured rows when the preview is a table a person reviews and may
    /// edit before approving (a bulk file organization). Empty for text diffs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rows: Vec<PreviewRow>,
}

/// One proposed file change in an editable preview: where the file is now and
/// where it would go. `action` is "rename", "move" or "rename_move".
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PreviewRow {
    pub from: String,
    pub to: String,
    #[serde(default)]
    pub action: String,
}

/// What the user changed on the approval card for one row: a new file name
/// (with or without the extension), or `skip: true` to drop the operation.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct RowEdit {
    pub from: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default)]
    pub skip: bool,
}

// ---------------------------------------------------------------------------
// Model / tools / modes
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ModelStatus {
    pub loaded: bool,
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub quant: Option<String>,
    #[serde(default)]
    pub context: Option<u32>,
    #[serde(default)]
    pub gpu_layers: Option<i32>,
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub vram_used_gb: Option<f64>,
    #[serde(default)]
    pub error: Option<String>,
    /// Whether the loaded model's chat template reads any thinking switch.
    ///
    /// `None` means nothing is loaded, which is not the same answer as `false`:
    /// a UI that hid the control whenever it could not see a model would take
    /// the control away every time the engine restarted. `Some(false)` is the
    /// only answer that means "this model has no such switch".
    #[serde(default)]
    pub thinking_supported: Option<bool>,
    /// `small` | `medium` | `large`: how much plan and history the model gets.
    #[serde(default)]
    pub tier: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolInfo {
    pub name: String,
    pub description: String,
    pub category: String,
    /// Active in a fresh workspace, or forced on.
    pub default_active: bool,
    /// Implemented by this build. A tool that is listed but unimplemented is
    /// reported honestly instead of being handed to the model.
    pub available: bool,
    pub requires_approval: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PresetInfo {
    pub id: String,
    pub name: String,
    pub description: String,
    pub max_steps: usize,
    pub allowed_tools: Vec<String>,
    pub blocked_tools: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModeInfo {
    pub preset: String,
    /// "pinned" | "message" | "remembered" | "workspace" | "default"
    pub source: String,
    pub counts: BTreeMap<String, usize>,
}

/// One thinking level the UI may offer. The list comes from the server rather
/// than from a second copy in the frontend, so the levels a menu draws and the
/// levels the engine accepts cannot drift apart.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThinkingLevel {
    /// The wire value: "off" | "low" | "medium" | "xhigh".
    pub id: String,
    pub name: String,
    pub description: String,
    /// The level a message that names none will get.
    pub default: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourceReading {
    pub cpu_percent: Option<f64>,
    pub ram_used_gb: Option<f64>,
    pub ram_total_gb: Option<f64>,
    pub vram_used_gb: Option<f64>,
    pub vram_total_gb: Option<f64>,
    /// Decode tokens/s measured by the engine (first token to last), or None.
    pub decode_tps: Option<f64>,
}

// ---------------------------------------------------------------------------
// Sessions
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionSummary {
    pub id: String,
    pub title: String,
    pub workspace: String,
    pub mode: String,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredMessage {
    pub id: String,
    pub session_id: String,
    pub role: String,
    pub content: String,
    #[serde(default)]
    pub plan: Option<Plan>,
    #[serde(default)]
    pub plan_goal: Option<String>,
    /// The reply is a turn that paused at a limit, not a finished one.
    #[serde(default)]
    pub paused: bool,
    #[serde(default)]
    pub steps: Value,
    pub created_at: String,
}

/// One row of the run's timeline, persisted with the reply so a reloaded
/// session draws the same actions it drew live.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActivityRow {
    /// "tool_call" | "tool_result" | "note" | "notice" | "step" | "thinking"
    pub kind: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub success: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_number: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub document: Option<DocumentRef>,
}

// ---------------------------------------------------------------------------
// Durable tasks
// ---------------------------------------------------------------------------

/// A task as the window draws it.
///
/// This is a *view*, not the task. The stored task carries `args` for every
/// job, the signature of each call and the approved signature; none of that
/// helps a reader and all of it would cross the socket on every update. What
/// the window needs is the shape of the work and the state of each piece, so
/// that is what is sent.
///
/// The split is also the reason the scheduler cannot be driven from the UI: a
/// `TaskView` has no method that mutates anything.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct TaskView {
    pub id: String,
    pub session_id: String,
    pub request: String,
    /// What the controller is trying to achieve now; may be narrower than
    /// `request` once evidence arrives.
    #[serde(default)]
    pub objective: String,
    /// "created" | "running" | "waiting_for_approval" | "waiting_for_user" |
    /// "paused" | "verifying" | "completed" | "failed" | "cancelled".
    pub status: String,
    #[serde(default)]
    pub jobs: Vec<JobView>,
    #[serde(default)]
    pub requirements: Vec<RequirementView>,
    /// Counts by state, so a collapsed row can say "3 of 9" without the window
    /// walking the list it was given.
    #[serde(default)]
    pub counts: TaskCounts,
    #[serde(default)]
    pub budget: TaskBudgetView,
    /// What is holding the task up right now, in one line. Empty when nothing
    /// is.
    #[serde(default)]
    pub blocked_on: String,
    pub created_at: u64,
    pub updated_at: u64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct TaskCounts {
    #[serde(default)]
    pub total: usize,
    #[serde(default)]
    pub succeeded: usize,
    #[serde(default)]
    pub failed: usize,
    #[serde(default)]
    pub running: usize,
    #[serde(default)]
    pub waiting: usize,
    /// Not started and not runnable yet.
    #[serde(default)]
    pub blocked: usize,
    #[serde(default)]
    pub skipped: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct JobView {
    pub id: String,
    pub description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool: Option<String>,
    pub status: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub depends_on: Vec<String>,
    #[serde(default)]
    pub priority: i32,
    #[serde(default)]
    pub attempts: u32,
    #[serde(default)]
    pub max_attempts: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default)]
    pub ms: u64,
    /// The call the user approved, when one is outstanding. The window shows
    /// the same diff it showed when it asked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approval_preview: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct RequirementView {
    pub id: String,
    pub text: String,
    #[serde(default)]
    pub met: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<String>,
}

/// A budget as a reader needs it: what was allowed, what was spent.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct TaskBudgetView {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_calls: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_ops: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifications: Option<usize>,
    #[serde(default)]
    pub spent_wall_ms: u64,
    #[serde(default)]
    pub spent_model_calls: usize,
    #[serde(default)]
    pub spent_tool_ops: usize,
    #[serde(default)]
    pub spent_verifications: usize,
    /// How many turns have worked on this task.
    #[serde(default)]
    pub segments: u32,
}

/// What the window may ask of a task. Deliberately four verbs: the reader's
/// job is to steer, not to schedule.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TaskAction {
    Pause,
    Resume,
    Cancel,
    /// Ask the store to re-read the task from disk.
    Reload,
}

// ---------------------------------------------------------------------------
// Context use and manual memory controls
// ---------------------------------------------------------------------------

/// One layer of a call's measured input, for the usage readout.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextLayer {
    pub name: String,
    pub tokens: usize,
}

/// How the context window was used by the latest admitted call.
///
/// `input` is the measured size of the latest admitted request; `window` is
/// the fitted per-sequence capacity; `generation_reserved` is what that call
/// kept for its reply and `margin` is the safety reserve. `headroom` is the
/// live input room left in the envelope. `stale` is true when these numbers
/// describe the last admitted call rather than a call in progress, so a reader
/// can tell "measured just now" from "last known".
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ContextUsage {
    #[serde(default)]
    pub engine_revision: u64,
    #[serde(default)]
    pub window: u32,
    #[serde(default)]
    pub input: usize,
    #[serde(default)]
    pub generation_reserved: usize,
    #[serde(default)]
    pub margin: usize,
    #[serde(default)]
    pub target: usize,
    #[serde(default)]
    pub headroom: usize,
    #[serde(default)]
    pub tokens_by_layer: Vec<ContextLayer>,
    #[serde(default)]
    pub count_method: String,
    #[serde(default)]
    pub checkpoint_revision: u64,
    #[serde(default)]
    pub recovered: bool,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub stale: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending: Option<String>,
}

/// One memory entry as the window shows it: the derived checkpoint entry
/// after any pin, unpin, forget or supersede action.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct MemoryEntry {
    pub entry_id: String,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub forgotten: bool,
}

/// A scoped manual action on one derived memory entry. It never edits the
/// transcript: pin gives a fact priority, unpin removes that priority, forget
/// removes the fact from the current view and invalidates what depended on it,
/// and supersede replaces it with the user's correction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryAction {
    Pin,
    Unpin,
    Forget,
    Supersede,
}

// ---------------------------------------------------------------------------
// Server -> client
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerEvent {
    Token {
        token: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        message_id: Option<String>,
        /// The model call that produced this token, when one is open.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        call_id: Option<String>,
        /// The plan step that call serves, when it serves one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        step: Option<usize>,
    },
    Reasoning {
        content: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        message_id: Option<String>,
        /// The model call this thought belongs to. Stamped by the transport
        /// from the open call so the UI never has to infer which step a thought
        /// belongs to from "whatever phase happened to be current".
        #[serde(default, skip_serializing_if = "Option::is_none")]
        call_id: Option<String>,
        /// The plan step this call is thinking for, when it is inside one.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        step: Option<usize>,
    },

    // The legacy pair used by a plain chat turn.
    ToolCall {
        call_id: String,
        name: String,
        #[serde(default)]
        args: Value,
    },
    ToolResult {
        call_id: String,
        tool: String,
        success: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        result: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        preview: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        document: Option<DocumentRef>,
    },

    // The agent timeline. `progress_tool_call` and `progress_tool_result` are
    // what the transcript draws; the pair above is kept for compatibility.
    ProgressAnnounce {
        content: String,
    },
    ProgressNoteDelta {
        step: usize,
        content: String,
    },
    ProgressNote {
        step: usize,
        content: String,
    },
    ProgressToolCall {
        content: String,
        name: String,
        #[serde(default)]
        args: Value,
        /// The plan step that issued this call. The transport stamps it from
        /// the phase the turn is in, so the row lands under its own step
        /// instead of under whatever step the client last saw.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        step: Option<usize>,
    },
    ProgressToolResult {
        content: String,
        tool: String,
        success: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        result: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        document: Option<DocumentRef>,
        /// Set when the call wrote or edited a file: path, line counts, diff.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        change: Option<FileChange>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        step: Option<usize>,
    },
    /// Live progress reported from inside a running tool call. Streams while
    /// the tool is still working so a long multi-stage tool (bulk organize,
    /// large batch jobs) shows its steps, decisions and per-item results as
    /// they happen instead of one frozen row for several minutes.
    ToolProgress {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        step: Option<usize>,
        tool: String,
        /// What the tool is doing right now, e.g. "Naming batch 3 of 14".
        stage: String,
        /// Completed units in this stage and its total (0 total = indeterminate).
        done: usize,
        total: usize,
        /// One line to append to the live activity feed. Empty when this event
        /// only updates the stage, counters or stream tail.
        #[serde(default)]
        line: String,
        /// Visual kind of `line`: "step", "info", "rename", "copy", "warn".
        #[serde(default, skip_serializing_if = "Option::is_none")]
        kind: Option<String>,
        /// Live tail of a model call running inside the tool (partial output).
        /// `None` leaves the previous tail alone; `Some("")` clears it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tail: Option<String>,
        /// Tokens generated so far by that inner model call.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tokens: Option<usize>,
    },
    ProgressNotice {
        content: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        step: Option<usize>,
    },
    ProgressStepComplete {
        content: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        step: Option<usize>,
    },

    AgentPhase {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        phase: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        status: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        plan_step: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        preset: Option<String>,
        /// How many tokens this call may spend thinking, and at which level.
        ///
        /// The UI draws a counter against a ceiling, and a counter with no
        /// ceiling is just a number going up: the whole complaint about the
        /// thinking display was that it showed motion with no scale, so a
        /// reader could not tell "almost done" from "this will never end".
        /// Both come from the server because both are server policy.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        thinking_budget: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        effort: Option<String>,
    },
    /// One model call began.
    ///
    /// This is the streaming discipline's first half: every call - planning,
    /// drafting, repairing, re-planning, answering - is bracketed by a start
    /// and an end, and every `Reasoning`/`Token` delta carries the call id.
    /// A thought therefore belongs to the call that produced it, closes when
    /// that call ends, and sits under the plan step that call serves, in the
    /// order it happened. The old contract inferred all three from the last
    /// `AgentPhase` seen, which stacked a turn's thinking in one pile and
    /// could not say which step any of it was for.
    AgentCallStarted {
        call_id: String,
        /// "planning" | "drafting" | "repairing" | "replanning" | "answering"
        phase: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        step: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        status: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        thinking_budget: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        effort: Option<String>,
    },
    /// The model call that opened with `AgentCallStarted` has ended.
    ///
    /// The client closes the thought it opened, including the case where the
    /// call thought nothing (an empty thought is dropped rather than left as a
    /// blank disclosure). `MessageComplete` still closes any call left open by
    /// an old server or a cancelled turn.
    AgentCallEnded {
        call_id: String,
    },
    /// The plan's own text as the model writes it.
    ///
    /// Not a chat token: a plan is JSON, and typing braces into the reply
    /// bubble shows the reader the wrong thing. This is the "drafting" panel's
    /// content - proof that a slow plan is progressing, in the one place where
    /// a reader who wants to look can look.
    AgentPlanDraft {
        content: String,
    },
    /// A call whose text is not typed into the reply - a drafted file body or
    /// a call's JSON - reporting what it has written so far.
    ///
    /// Emitted while the call streams, throttled by the transport, so a write
    /// that takes minutes on a CPU shows tokens arriving instead of a frozen
    /// panel. The preview is the tail of the output: the reader who opens the
    /// disclosure sees the latest lines appear, not the whole file replayed.
    AgentOutputProgress {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        call_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        step: Option<usize>,
        /// What is being written, named the way the reader knows it:
        /// `index.html`, or `the call` when no file is involved.
        target: String,
        /// Generated tokens so far in this call.
        tokens: usize,
        /// Characters written so far.
        chars: usize,
        /// The latest text, clipped to `OUTPUT_PROGRESS_TAIL_CHARS`.
        tail: String,
    },
    AgentStarted {
        preset: String,
        workspace: String,
        mode_source: String,
        message_id: String,
    },
    AgentPlanUpdate {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        phase: Option<String>,
        plan: Plan,
        goal: String,
    },
    AgentStopped {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    AgentComplete {
        plan: Plan,
        #[serde(default)]
        phase_log: Vec<String>,
    },
    MessageComplete {
        message_id: String,
        content: String,
        tokens_used: usize,
        duration_ms: u64,
        #[serde(default)]
        cancelled: bool,
        /// The turn paused at a limit before it finished: not a failure and
        /// not a cancellation. The work stands and the run can be resumed.
        #[serde(default)]
        paused: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        plan: Option<Plan>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        plan_goal: Option<String>,
    },

    ToolApproval {
        id: String,
        call_id: String,
        tool: String,
        #[serde(default)]
        args: Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        preview: Option<DiffPreview>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
    },
    ApprovalResponse {
        id: String,
        allowed: bool,
    },

    DocumentScreen {
        path: String,
        #[serde(default)]
        anchor: Option<u32>,
        #[serde(default)]
        anchor_name: String,
        #[serde(default)]
        quote: String,
    },
    /// The reading pane's subject changed. Sent when a file is opened and when
    /// the focus is cleared, so "this document" has a referent for the tools
    /// that accept one.
    DocumentFocused {
        #[serde(default)]
        path: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        anchor: Option<u32>,
    },

    /// The workspace root the app reads and writes in. Sent when one window
    /// picks a folder so another window follows instead of serving stale paths.
    WorkspaceChanged {
        path: String,
    },

    /// Which model the engine is running. Sent when it changes, and once on
    /// every connect.
    ///
    /// The UI used to read `/api/model/status` exactly once, at first paint -
    /// which is when startup auto-load is still starting the engine. The window
    /// then said "No model loaded" for the rest of the session about a model
    /// that had been loaded the whole time, and the row for it could not be
    /// clicked because the list already called it running. A status nobody
    /// announces is a status the reader has to guess.
    ModelStatus {
        status: ModelStatus,
    },

    /// A model's download: `state` is "started", "progress", "done", "error"
    /// or "cancelled". A cancelled download keeps its `.part` file and resumes
    /// on the next start. Progress rides the socket so a 10 GB transfer is
    /// visible without a request that would outlive every proxy timeout.
    ///
    /// `downloaded` and `total` are the whole model's, shards included, and
    /// `model` says which model the bar belongs to - there is more than one
    /// now, and a bar with no name on it is a bar nobody can trust.
    ModelDownload {
        state: String,
        #[serde(default)]
        downloaded: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        total: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        message: Option<String>,
        /// The catalogue id being fetched.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model: Option<String>,
        /// The file being written right now, for a model published in shards.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        file: Option<String>,
    },

    /// One task changed. Sent when a job moves, when a segment ends, and when
    /// the user pauses or cancels.
    ///
    /// A task is not a chat message: it outlives the turn that started it, and
    /// the window that is watching it may have been closed and reopened. So the
    /// event carries the whole view rather than a delta - a delta the client
    /// missed while disconnected would leave it drawing a job as running
    /// forever, and there is no cheap way for it to notice.
    TaskUpdated {
        task: TaskView,
    },

    /// Every task the server knows about, sent once on connect.
    ///
    /// Without this a reopened window would show only the tasks that change
    /// after it connected, which is the same bug the model status had: a fact
    /// nobody announces is a fact the reader has to guess.
    TasksSnapshot {
        tasks: Vec<TaskView>,
    },

    /// The context window as the latest admitted call measured it.
    ///
    /// Sent after every admitted measurement and after a manual compaction,
    /// so the window can show fitted capacity, measured input, reserved
    /// generation, margin and remaining headroom without guessing.
    ContextUsage {
        usage: ContextUsage,
    },

    /// A manual or queued compaction rebuilt the derived checkpoint view.
    ///
    /// It never rewrites the transcript and makes no model call; `message`
    /// explains what survived and `usage` carries the updated window numbers.
    ContextCompacted {
        session_id: String,
        reason: String,
        message: String,
        changed: bool,
        usage: ContextUsage,
    },

    /// A manual pin, unpin, forget or supersede was applied to the derived
    /// memory view. `entries` is the whole view after the action.
    MemoryUpdated {
        session_id: String,
        entries: Vec<MemoryEntry>,
        message: String,
    },

    /// The outcome of an explicit optional-note request. `note` is present only
    /// when a source-backed note passed validation; it is stored separately
    /// from the checkpoint and never injected as an authoritative fact.
    ContextNote {
        session_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        note: Option<OptionalContextNote>,
        message: String,
    },

    /// A background command started, finished, failed or was cancelled.
    ///
    /// Sent when a command is started in or moved to the background, and when
    /// it settles, so the window can show what is still running and what
    /// finished even when the turn that started it has already ended.
    BackgroundCommand {
        id: String,
        command: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session_id: Option<String>,
        /// "running" | "completed" | "failed" | "cancelled"
        status: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        exit_code: Option<i32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output_preview: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output_path: Option<String>,
        #[serde(default)]
        message: String,
    },

    Heartbeat {
        ts: f64,
    },
    Pong {
        ts: f64,
    },
    Error {
        message: String,
    },
    Done {},
}

// ---------------------------------------------------------------------------
// Client -> server
// ---------------------------------------------------------------------------

fn default_temperature() -> f64 {
    1.0
}
fn default_max_tokens() -> usize {
    16384
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientEvent {
    /// `chat` and `chat_message` are accepted as aliases: the Python app routed
    /// all three through the agent, and old clients still send the old names.
    #[serde(alias = "chat", alias = "chat_message")]
    AgentStart {
        message: String,
        #[serde(default)]
        workspace: Option<String>,
        #[serde(default)]
        session_id: Option<String>,
        #[serde(default)]
        preset: Option<String>,
        #[serde(default)]
        active_tools: Option<Vec<String>>,
        #[serde(default)]
        tools_defaults_version: Option<u32>,
        #[serde(default)]
        deck_type: Option<String>,
        #[serde(default)]
        doc_type: Option<String>,
        #[serde(default)]
        system_prompt: Option<String>,
        #[serde(default = "default_temperature")]
        temperature: f64,
        #[serde(default = "default_max_tokens")]
        max_tokens: usize,
        /// How hard the model should think: "off" | "low" | "medium" | "xhigh".
        ///
        /// A string rather than an enum, and `None` when the client names none:
        /// an unknown value must be refused by the server, not fail to
        /// deserialize the whole event and drop the user's message with it.
        #[serde(default)]
        reasoning_effort: Option<String>,
        #[serde(default)]
        model_path: Option<String>,
        /// The user has granted this turn unasked access to the workspace
        /// folder: commands and mutating git calls run without an approval
        /// card. Off unless the client says so, and never a standing grant -
        /// it rides the message, so closing the window ends it.
        #[serde(default)]
        full_access: bool,
        /// Continue the newest unfinished run of this session instead of
        /// planning the message afresh.
        ///
        /// The message that arrives with it is still recorded - it is what the
        /// reader typed - but the run plans from the request it was started
        /// for. A resume with nothing to resume is an ordinary turn.
        #[serde(default)]
        resume: bool,
    },
    #[serde(alias = "agent_stop")]
    Stop {},
    #[serde(alias = "approve")]
    ApprovalResponse {
        id: String,
        allowed: bool,
        /// Per-row edits from an editable preview: renames and skipped rows.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        edits: Vec<RowEdit>,
    },
    DocumentFocus {
        #[serde(default)]
        path: String,
        #[serde(default)]
        anchor: Option<u32>,
    },
    /// Steer a durable task: pause it, resume it, cancel it, or ask for it to be
    /// re-read from disk.
    ///
    /// Note what is *not* here: no event starts a job, reorders a graph or
    /// answers an approval on a job's behalf. The window steers; the scheduler
    /// decides.
    TaskControl {
        task_id: String,
        action: TaskAction,
    },
    /// Ask for the derived session memory to be rebuilt and recorded now.
    ///
    /// While idle it runs immediately; while a turn is decoding it is queued
    /// (at most one) and runs at the loop's next safe boundary. It makes no
    /// model call and never rewrites the transcript.
    CompactContext {
        #[serde(default)]
        session_id: Option<String>,
        #[serde(default)]
        reason: Option<String>,
    },
    /// Pin, unpin, forget or supersede one derived memory entry.
    MemoryAction {
        action: MemoryAction,
        #[serde(default)]
        session_id: Option<String>,
        entry_id: String,
        #[serde(default)]
        text: Option<String>,
    },
    /// Explicitly ask for one bounded, source-linked optional note. It is
    /// skipped when semantic notes are disabled for an automatic pass, when
    /// there is no spare work room, or when the note cannot be grounded.
    AnnotateContext {
        #[serde(default)]
        session_id: Option<String>,
    },
    Ping {},
}

/// A source-linked optional note stored apart from the checkpoint. It is
/// explanatory only: it cannot grant permissions, override explicit facts,
/// resolve failures or change plan status.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OptionalContextNote {
    pub checkpoint_revision: u64,
    pub text: String,
    #[serde(default)]
    pub sources: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_names_are_snake_case_and_stable() {
        let event = ServerEvent::ProgressToolResult {
            content: "Found 3 items".into(),
            tool: "grep".into(),
            success: true,
            result: Some("3".into()),
            error: None,
            document: None,
            change: None,
            step: None,
        };
        let value = serde_json::to_value(&event).unwrap();
        assert_eq!(value["type"], "progress_tool_result");
        assert_eq!(value["content"], "Found 3 items");
        assert!(value.get("error").is_none(), "empty options stay off the wire");

        let moved = ServerEvent::WorkspaceChanged {
            path: r"C:\work".into(),
        };
        let value = serde_json::to_value(&moved).unwrap();
        assert_eq!(value["type"], "workspace_changed");
        assert_eq!(value["path"], r"C:\work");
    }

    #[test]
    fn plan_step_round_trips_with_replan_fields() {
        let step = PlanStep {
            number: 2,
            description: "Read it".into(),
            tool: Some("read".into()),
            parameters: serde_json::json!({"path": "NOTES.md"}),
            status: StepStatus::Done,
            result: Some("hello".into()),
            error: None,
            added_in_replan: Some(1),
            replan_reason: Some("nothing was read".into()),
            superseded_in_replan: false,
            acceptance: Some(Acceptance::FileEndsWith {
                path: "NOTES.md".into(),
                value: "reviewed".into(),
            }),
            verification: Some("l1".into()),
            evidence: Some("NOTES.md ends with \"reviewed\"".into()),
            attempts: 3,
            parent: None,
            depth: 0,
            kind: NodeKind::Call,
        };
        let text = serde_json::to_string(&step).unwrap();
        let back: PlanStep = serde_json::from_str(&text).unwrap();
        assert_eq!(back.added_in_replan, Some(1));
        assert_eq!(back.status, StepStatus::Done);
        assert!(!back.superseded_in_replan);
        assert_eq!(back.acceptance, step.acceptance, "the check survives the wire");
        assert_eq!(back.verification.as_deref(), Some("l1"));
    }

    /// An old row - one written before these fields existed - must still load.
    /// `plan_json` in the store is read back for every replayed turn, so a
    /// field without a default would break every old session at once.
    #[test]
    fn a_step_written_before_the_check_existed_still_loads() {
        let text = r#"{"number":1,"description":"Read it","tool":"read","parameters":{},"status":"done"}"#;
        let back: PlanStep = serde_json::from_str(text).unwrap();
        assert!(back.acceptance.is_none());
        assert!(back.verification.is_none());
        assert!(back.evidence.is_none());
    }

    #[test]
    fn legacy_client_names_still_parse() {
        let chat: ClientEvent =
            serde_json::from_str(r#"{"type":"chat","message":"hi"}"#).unwrap();
        assert!(matches!(chat, ClientEvent::AgentStart { .. }));
        let approve: ClientEvent = serde_json::from_str(
            r#"{"type":"approve","id":"a1","allowed":true}"#,
        )
        .unwrap();
        assert!(matches!(approve, ClientEvent::ApprovalResponse { allowed: true, .. }));
    }

    /// A client that predates the thinking control sends no `reasoning_effort`,
    /// and its turn must still parse rather than failing on a missing field.
    #[test]
    fn a_client_that_names_no_effort_still_parses() {
        let event: ClientEvent = serde_json::from_str(
            r#"{"type":"agent_start","message":"hi","temperature":0.6,"max_tokens":1024}"#,
        )
        .unwrap();
        match event {
            ClientEvent::AgentStart { reasoning_effort, full_access, .. } => {
                assert!(reasoning_effort.is_none(), "absent means the server decides");
                assert!(!full_access, "an old client gets the gated agent, not the open one");
            }
            other => panic!("expected an agent_start, got {other:?}"),
        }
    }

    /// The grant is a field on the message, not a mode and not a session
    /// setting: a client that does not send it must not inherit one.
    #[test]
    fn full_access_is_off_unless_the_message_says_so() {
        let granted: ClientEvent = serde_json::from_str(
            r#"{"type":"agent_start","message":"run the tests","full_access":true}"#,
        )
        .unwrap();
        match granted {
            ClientEvent::AgentStart { full_access, .. } => assert!(full_access),
            other => panic!("expected an agent_start, got {other:?}"),
        }
        let denied: ClientEvent =
            serde_json::from_str(r#"{"type":"agent_start","message":"run the tests"}"#).unwrap();
        match denied {
            ClientEvent::AgentStart { full_access, .. } => assert!(!full_access),
            other => panic!("expected an agent_start, got {other:?}"),
        }
    }

    /// The level rides as a plain string, so an unknown one is something the
    /// server refuses rather than something that fails to deserialize and
    /// silently drops the user's message.
    #[test]
    fn an_unknown_effort_reaches_the_server_as_a_string() {
        let event: ClientEvent = serde_json::from_str(
            r#"{"type":"agent_start","message":"hi","reasoning_effort":"turbo"}"#,
        )
        .unwrap();
        match event {
            ClientEvent::AgentStart { reasoning_effort, .. } => {
                assert_eq!(reasoning_effort.as_deref(), Some("turbo"));
            }
            other => panic!("expected an agent_start, got {other:?}"),
        }
    }

    fn branch(number: usize, goal: &str, parent: Option<usize>) -> PlanStep {
        PlanStep {
            number,
            description: goal.into(),
            kind: NodeKind::Branch,
            parent,
            depth: parent.map(|_| 1).unwrap_or(0),
            ..PlanStep::default()
        }
    }

    fn call(number: usize, parent: Option<usize>) -> PlanStep {
        PlanStep {
            number,
            description: format!("call {number}"),
            tool: Some("read".into()),
            parameters: serde_json::json!({"path": "x"}),
            parent,
            depth: parent.map(|_| 1).unwrap_or(0),
            ..PlanStep::default()
        }
    }

    /// A branch has no tool, and the old `is_answer` read "no tool" as "the
    /// answer". Every task node would have ended the run at its own door.
    #[test]
    fn a_branch_is_not_the_answer_step() {
        let step = branch(1, "write the summary", None);
        assert!(!step.is_answer());
        assert!(step.is_branch());
        assert!(PlanStep::default().is_answer());
    }

    /// Renumbering moves `parent` too. A renumber that left parents behind
    /// reparents every child onto whichever step now holds the old number.
    #[test]
    fn renumbering_carries_the_parents_with_it() {
        let mut plan = Plan {
            goal: "two tasks".into(),
            // Step 5 is dropped, so 6 becomes 5 and 7 becomes 6.
            steps: vec![
                branch(5, "task one", None),
                call(6, Some(5)),
                branch(7, "task two", None),
                PlanStep { number: 8, ..PlanStep::default() },
            ],
            ..Plan::default()
        };
        plan.renumber();
        assert_eq!(plan.steps[0].number, 1);
        assert_eq!(plan.steps[1].parent, Some(1), "the child followed its branch");
        assert_eq!(plan.steps[2].number, 3);
        assert_eq!(plan.steps[3].parent, None);
    }

    #[test]
    fn the_tree_knows_its_roots_and_their_subtrees() {
        let plan = Plan {
            goal: "four tasks".into(),
            steps: vec![
                branch(1, "task one", None),
                call(2, Some(1)),
                call(3, Some(1)),
                branch(4, "task two", None),
                call(5, Some(4)),
                PlanStep { number: 6, ..PlanStep::default() },
            ],
            ..Plan::default()
        };
        let roots: Vec<usize> = plan.roots().iter().map(|step| step.number).collect();
        assert_eq!(roots, vec![1, 4], "the answer step is not a task");
        assert_eq!(plan.root_of(5), Some(4));
        assert_eq!(plan.root_of(4), Some(4));
        let subtree: Vec<usize> = plan.subtree(1).iter().map(|step| step.number).collect();
        assert_eq!(subtree, vec![1, 2, 3]);
    }

    /// A `parent` that points at itself would hang every walk of the tree. The
    /// walk is bounded, so a cycle answers "no root" instead of spinning.
    #[test]
    fn a_parent_cycle_answers_instead_of_hanging() {
        let plan = Plan {
            goal: "broken".into(),
            steps: vec![
                PlanStep { number: 1, parent: Some(2), ..PlanStep::default() },
                PlanStep { number: 2, parent: Some(1), ..PlanStep::default() },
            ],
            ..Plan::default()
        };
        assert_eq!(plan.root_of(1), None);
        assert!(plan.subtree(1).len() <= 3);
    }

    /// A call's node fields stay off the wire when they are the default, so a
    /// flat plan serializes exactly as it did before the tree existed.
    #[test]
    fn a_flat_step_does_not_carry_tree_fields_on_the_wire() {
        let step = call(1, None);
        let value = serde_json::to_value(&step).unwrap();
        assert!(value.get("parent").is_none());
        assert!(value.get("depth").is_none());
        assert!(value.get("kind").is_none());
    }

    #[test]
    fn context_controls_events_round_trip_and_keep_old_names() {
        let usage = ContextUsage {
            engine_revision: 7,
            window: 32_768,
            input: 8_192,
            generation_reserved: 6_144,
            margin: 2_048,
            target: 16_000,
            headroom: 16_384,
            tokens_by_layer: vec![
                ContextLayer { name: "system".into(), tokens: 900 },
                ContextLayer { name: "request".into(), tokens: 300 },
            ],
            count_method: "exact".into(),
            checkpoint_revision: 3,
            recovered: true,
            reason: "compressed before inference".into(),
            stale: false,
            pending: Some("compact".into()),
        };
        let event = ServerEvent::ContextUsage { usage: usage.clone() };
        let wire = serde_json::to_value(&event).unwrap();
        assert_eq!(wire["type"], "context_usage");
        assert_eq!(wire["usage"]["input"], 8_192);
        let back: ServerEvent = serde_json::from_value(wire).unwrap();
        match back {
            ServerEvent::ContextUsage { usage: back } => assert_eq!(back, usage),
            other => panic!("expected context_usage, got {other:?}"),
        }

        let compacted = ServerEvent::ContextCompacted {
            session_id: "ses_1".into(),
            reason: "manual".into(),
            message: "kept 2 constraints".into(),
            changed: true,
            usage: usage.clone(),
        };
        let wire = serde_json::to_value(&compacted).unwrap();
        assert_eq!(wire["type"], "context_compacted");
        let back: ServerEvent = serde_json::from_value(wire).unwrap();
        assert!(matches!(back, ServerEvent::ContextCompacted { changed: true, .. }));

        let memory = ServerEvent::MemoryUpdated {
            session_id: "ses_1".into(),
            entries: vec![MemoryEntry {
                entry_id: "msg_1#e0".into(),
                text: "No new dependencies".into(),
                kind: "constraint".into(),
                pinned: true,
                forgotten: false,
            }],
            message: "pinned".into(),
        };
        let wire = serde_json::to_value(&memory).unwrap();
        assert_eq!(wire["type"], "memory_updated");
        let back: ServerEvent = serde_json::from_value(wire).unwrap();
        assert!(matches!(back, ServerEvent::MemoryUpdated { entries, .. } if entries[0].pinned));

        let note = ServerEvent::ContextNote {
            session_id: "ses_1".into(),
            note: Some(OptionalContextNote {
                checkpoint_revision: 3,
                text: "notes.txt was the file under review".into(),
                sources: vec!["notes.txt".into()],
            }),
            message: "note stored".into(),
        };
        let wire = serde_json::to_value(&note).unwrap();
        assert_eq!(wire["type"], "context_note");
        let back: ServerEvent = serde_json::from_value(wire).unwrap();
        assert!(matches!(back, ServerEvent::ContextNote { note: Some(_), .. }));
    }

    #[test]
    fn tool_progress_serializes_with_snake_case_tag_and_defaults() {
        let event = ServerEvent::ToolProgress {
            step: Some(1),
            tool: "organize_files".into(),
            stage: "Naming batch 1 of 14".into(),
            done: 40,
            total: 500,
            line: "DL-38879942.html -> North Sales Report.html".into(),
            kind: Some("rename".into()),
            tail: None,
            tokens: None,
        };
        let wire = serde_json::to_value(&event).unwrap();
        assert_eq!(wire["type"], "tool_progress");
        assert_eq!(wire["stage"], "Naming batch 1 of 14");
        let back: ServerEvent = serde_json::from_value(wire).unwrap();
        assert!(matches!(
            back,
            ServerEvent::ToolProgress { done: 40, total: 500, ref tool, .. }
                if tool == "organize_files"
        ));
    }

    #[test]
    fn context_controls_client_requests_deserialize_with_optional_scope() {
        let compact: ClientEvent =
            serde_json::from_str(r#"{"type":"compact_context"}"#).unwrap();
        match compact {
            ClientEvent::CompactContext { session_id, reason } => {
                assert!(session_id.is_none());
                assert!(reason.is_none());
            }
            other => panic!("expected compact_context, got {other:?}"),
        }
        let pin: ClientEvent = serde_json::from_str(
            r#"{"type":"memory_action","action":"pin","session_id":"ses_1","entry_id":"msg_1#e0"}"#,
        )
        .unwrap();
        match pin {
            ClientEvent::MemoryAction { action, entry_id, .. } => {
                assert_eq!(action, MemoryAction::Pin);
                assert_eq!(entry_id, "msg_1#e0");
            }
            other => panic!("expected memory_action, got {other:?}"),
        }
        let forget: ClientEvent = serde_json::from_str(
            r#"{"type":"memory_action","action":"forget","entry_id":"msg_1#e0"}"#,
        )
        .unwrap();
        assert!(matches!(
            forget,
            ClientEvent::MemoryAction { action: MemoryAction::Forget, .. }
        ));
        let annotate: ClientEvent =
            serde_json::from_str(r#"{"type":"annotate_context"}"#).unwrap();
        assert!(matches!(annotate, ClientEvent::AnnotateContext { .. }));

        // A usage payload from an older server without the new optional fields
        // still deserializes with defaults.
        let old: ServerEvent = serde_json::from_str(r#"{"type":"context_usage","usage":{}}"#).unwrap();
        assert!(matches!(old, ServerEvent::ContextUsage { usage } if usage.input == 0));
    }

    #[test]
    fn output_progress_round_trips_and_keeps_its_optional_fields_optional() {
        let event = ServerEvent::AgentOutputProgress {
            call_id: Some("call_7".into()),
            step: Some(2),
            target: "index.html".into(),
            tokens: 3_892,
            chars: 14_201,
            tail: "const scene = new THREE.Scene();".into(),
        };
        let wire = serde_json::to_value(&event).unwrap();
        assert_eq!(wire["type"], "agent_output_progress");
        assert_eq!(wire["target"], "index.html");
        assert_eq!(wire["tokens"], 3_892);
        let back: ServerEvent = serde_json::from_value(wire).unwrap();
        match back {
            ServerEvent::AgentOutputProgress { call_id, step, target, tokens, chars, tail } => {
                assert_eq!(call_id.as_deref(), Some("call_7"));
                assert_eq!(step, Some(2));
                assert_eq!(target, "index.html");
                assert_eq!(tokens, 3_892);
                assert_eq!(chars, 14_201);
                assert_eq!(tail, "const scene = new THREE.Scene();");
            }
            other => panic!("expected agent_output_progress, got {other:?}"),
        }
        // A client without a call id still reads the event.
        let bare: ServerEvent = serde_json::from_str(
            r#"{"type":"agent_output_progress","target":"the plan","tokens":1,"chars":2,"tail":"{}"}"#,
        )
        .unwrap();
        assert!(matches!(
            bare,
            ServerEvent::AgentOutputProgress { call_id: None, step: None, tokens: 1, .. }
        ));
    }
}
