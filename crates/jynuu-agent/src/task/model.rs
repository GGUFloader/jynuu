//! What a durable task is, and what may happen to it.
//!
//! Three words, kept apart on purpose:
//!
//! * a **conversation** is the user's thread in the store;
//! * a **task** is the unit of work the request asked for, and it outlives the
//!   turn that started it, the process that ran it and the window that showed
//!   it;
//! * a **job** is one executable operation inside a task.
//!
//! The split exists because the run state (`run_state.rs`) answers a different
//! question. A run is "what one turn did", keyed by the plan that turn wrote,
//! and it is deliberately rebuilt by re-planning on resume. A task is "what the
//! user is owed", and it must survive a *re-plan* without losing the identity of
//! the work: the plan is a proposal, the job is a commitment. So a job has an id
//! minted once and never derived from a step number, a display order or a plan
//! round - all three of which change.
//!
//! Nothing here runs anything. The states and the transitions are the contract
//! the scheduler and the store both obey, and they are tested as such: a state
//! machine that two modules each interpret is two state machines.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The shape of the file on disk. Bumped only for a change a reader cannot
/// infer, and read by `store::load` before anything else touches a field.
pub const TASK_STATE_VERSION: u32 = 1;

pub fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis() as u64)
        .unwrap_or_default()
}

/// A new identifier. Minted once, never recomputed: the whole point of the id
/// is that a re-plan, a renumber or a restart cannot change it.
pub fn mint(prefix: &str) -> String {
    format!("{prefix}_{}", uuid::Uuid::new_v4().simple())
}

// ---------------------------------------------------------------------------
// Task lifecycle
// ---------------------------------------------------------------------------

/// Where a task stands.
///
/// The two waiting states are separate because they need different things from
/// the user: `WaitingForApproval` is answered by a card with a diff on it, and
/// `WaitingForUser` is answered by a decision about work whose outcome is
/// unknown. Collapsing them would put "may I write this file?" and "I cannot
/// tell whether the invoice was already filed" behind the same button.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    #[default]
    Created,
    Running,
    WaitingForApproval,
    WaitingForUser,
    Paused,
    Verifying,
    Completed,
    Failed,
    Cancelled,
}

impl TaskStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Created => "created",
            Self::Running => "running",
            Self::WaitingForApproval => "waiting_for_approval",
            Self::WaitingForUser => "waiting_for_user",
            Self::Paused => "paused",
            Self::Verifying => "verifying",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    /// Whether nothing further will happen without a person.
    ///
    /// `WaitingForApproval` and `WaitingForUser` are *not* terminal: the task
    /// is unfinished and a resume is exactly what they are waiting for. They
    /// are also not `Paused` - a pause is a user's choice, and a wait is the
    /// system asking a question.
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }

    /// Whether a later segment may pick this task up.
    ///
    /// `Failed` is resumable on purpose: a task that lost one job is not a
    /// request that can never be served, and the user's "try again" is a new
    /// segment rather than a new task.
    pub fn is_resumable(self) -> bool {
        matches!(
            self,
            Self::Created
                | Self::Running
                | Self::Paused
                | Self::WaitingForApproval
                | Self::WaitingForUser
                | Self::Verifying
                | Self::Failed
        )
    }

    /// The legal moves. One table, because a transition rule that lives in the
    /// caller is a rule the next caller does not have.
    pub fn can_transition_to(self, next: Self) -> bool {
        use TaskStatus::*;
        match self {
            // A task is created with no work in it. It becomes Running when the
            // first segment starts, and may be cancelled or failed before that.
            Created => matches!(next, Running | Paused | Cancelled | Failed),
            Running => matches!(
                next,
                Paused | WaitingForApproval | WaitingForUser | Verifying | Completed | Failed
                    | Cancelled | Running
            ),
            WaitingForApproval => matches!(next, Running | Paused | Failed | Cancelled),
            WaitingForUser => matches!(next, Running | Paused | Failed | Cancelled),
            Paused => matches!(next, Running | Verifying | Completed | Failed | Cancelled),
            // Verification is a step of its own: the jobs are done and the
            // answer is not yet earned. It can send work back to `Running`
            // when a check fails and the controller adds a job to fix it.
            Verifying => matches!(next, Completed | Failed | Running | Paused | Cancelled),
            // Terminal, except that a failure may be retried as a new segment.
            Completed => false,
            Failed => matches!(next, Running | Cancelled),
            Cancelled => false,
        }
    }
}

// ---------------------------------------------------------------------------
// Job lifecycle
// ---------------------------------------------------------------------------

/// Where one job stands.
///
/// Eleven states, and each one exists because a scheduler has to *do* something
/// different about it: `Blocked` waits for a dependency, `Queued` waits for a
/// worker, `WaitingForApproval` waits for a person and must not hold a worker,
/// `Retrying` is owed another attempt, and `Interrupted` is the state a crash
/// leaves behind - which is not `Failed`, because nothing is known to have gone
/// wrong, and not `Running`, because nothing is running.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    #[default]
    Blocked,
    Queued,
    Ready,
    Running,
    WaitingForApproval,
    Retrying,
    Succeeded,
    Failed,
    Skipped,
    Cancelled,
    Interrupted,
}

impl JobStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Blocked => "blocked",
            Self::Queued => "queued",
            Self::Ready => "ready",
            Self::Running => "running",
            Self::WaitingForApproval => "waiting_for_approval",
            Self::Retrying => "retrying",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::Skipped => "skipped",
            Self::Cancelled => "cancelled",
            Self::Interrupted => "interrupted",
        }
    }

    /// Whether the job will not run again in this segment without a decision.
    pub fn is_settled(self) -> bool {
        matches!(self, Self::Succeeded | Self::Failed | Self::Skipped | Self::Cancelled)
    }

    /// Whether the job counts as work that is done.
    ///
    /// `Skipped` is not success. It is a job that was retired - because its
    /// dependency failed, or because the user dropped it - and a task whose
    /// required job was skipped is not completed by that.
    pub fn is_success(self) -> bool {
        self == Self::Succeeded
    }

    pub fn can_transition_to(self, next: Self) -> bool {
        use JobStatus::*;
        match self {
            // A job is born Blocked when it has dependencies and Queued when it
            // has none; both are "not yet runnable", and the graph decides.
            Blocked => matches!(next, Queued | Ready | Skipped | Cancelled | Failed),
            Queued => matches!(
                next,
                Ready | Running | WaitingForApproval | Skipped | Cancelled | Blocked
            ),
            Ready => matches!(next, Running | WaitingForApproval | Queued | Skipped | Cancelled),
            Running => matches!(
                next,
                Succeeded | Failed | Retrying | Cancelled | Interrupted | Running
            ),
            // Approval is asked before the call, so a job leaves it for Queued
            // (approved or refused) and never straight for Running: the run
            // revalidates the call first.
            WaitingForApproval => matches!(next, Queued | Cancelled | Skipped | Failed),
            Retrying => matches!(next, Running | Failed | Cancelled | Interrupted),
            // A crash. It may be reconciled into success, or queued again when
            // the operation is proven safe to repeat - never into `Failed` by
            // assumption, because nothing failed.
            Interrupted => matches!(next, Queued | Succeeded | Failed | Skipped | Cancelled),
            // A failed job may be retried; the scheduler is what bounds it.
            Failed => matches!(next, Queued | Retrying | Skipped | Cancelled),
            Succeeded | Skipped | Cancelled => false,
        }
    }
}

/// How safe it is to run this operation a second time.
///
/// This is the classification the recovery path reads, and it is deliberately
/// three-valued rather than a boolean: "probably fine" is how a file gets
/// appended twice. There is no `ExactlyOnce` variant, because no local tool can
/// promise one - the honest maximum is a durable record plus a reconciliation
/// step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Idempotency {
    /// Repeating it converges: a read, a listing, a whole-file write.
    #[default]
    Idempotent,
    /// Inspect the environment before deciding: an append, a create-if-absent,
    /// a command whose effect is visible on disk.
    ReconcileBeforeRetry,
    /// Repeating it may duplicate a side effect: an external command, a move,
    /// a delete. Never re-run without evidence that it did not happen.
    NonIdempotent,
}

impl Idempotency {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Idempotent => "idempotent",
            Self::ReconcileBeforeRetry => "reconcile_before_retry",
            Self::NonIdempotent => "non_idempotent",
        }
    }
}

/// What kind of side effect a job has. Used for the default idempotency class
/// and for the resource claim a tool needs when its arguments name no path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Effect {
    #[default]
    Read,
    Write,
    Command,
    Inference,
}

// ---------------------------------------------------------------------------
// Requirements
// ---------------------------------------------------------------------------

/// One thing the request asked for, in the request's own terms.
///
/// A task is completed when its jobs succeeded *and* its requirements are met.
/// The two are not the same question: "build the report" can be a job that
/// returned `Ok` while the file it wrote is empty, which is the defect the
/// acceptance probes already exist for - a requirement is the level above them,
/// phrased so a reader can disagree with it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Requirement {
    pub id: String,
    pub text: String,
    #[serde(default)]
    pub met: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<String>,
}

impl Requirement {
    pub fn new(text: impl Into<String>) -> Self {
        Self { id: mint("req"), text: text.into(), met: false, evidence: None }
    }

    pub fn met(text: impl Into<String>, evidence: impl Into<String>) -> Self {
        Self {
            id: mint("req"),
            text: text.into(),
            met: true,
            evidence: Some(evidence.into()),
        }
    }
}

// ---------------------------------------------------------------------------
// Budgets
// ---------------------------------------------------------------------------

/// What a *task* may spend over its whole life, across every segment.
///
/// The turn budget (`meter::Meter`) is unchanged and still bounds one
/// interaction. This is the other axis: a task that is resumed ten times has
/// spent ten turns' worth of calls, and "continue" must not reset that. Every
/// field is `Option` because `None` means "no task-level bound" - which is what
/// a user who never configured one should get, rather than an invented ceiling
/// that silently fails their work.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct TaskBudget {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wall_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_calls: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_ops: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verifications: Option<usize>,
}

/// What a task has spent. Cumulative, and never reset by a resume.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct TaskSpend {
    #[serde(default)]
    pub wall_ms: u64,
    #[serde(default)]
    pub model_calls: usize,
    #[serde(default)]
    pub tool_ops: usize,
    #[serde(default)]
    pub verifications: usize,
    /// How many segments (turns) have worked on this task.
    #[serde(default)]
    pub segments: u32,
}

impl TaskSpend {
    pub fn add_wall(&mut self, ms: u64) {
        self.wall_ms = self.wall_ms.saturating_add(ms);
    }
}

/// Which bound ran out, when one did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskSpent {
    Wall(u64),
    Calls(usize),
    ToolOps(usize),
    Verifications(usize),
}

impl TaskSpent {
    pub fn describe(self) -> String {
        match self {
            Self::Wall(secs) => format!("the task's {secs} second budget"),
            Self::Calls(n) => format!("the task's budget of {n} model calls"),
            Self::ToolOps(n) => format!("the task's budget of {n} tool operations"),
            Self::Verifications(n) => format!("the task's budget of {n} verifications"),
        }
    }
}

impl TaskBudget {
    /// Why the task may not start another job, if it may not.
    pub fn exhausted(&self, spend: &TaskSpend) -> Option<TaskSpent> {
        if let Some(secs) = self.wall_secs {
            if spend.wall_ms >= secs.saturating_mul(1000) {
                return Some(TaskSpent::Wall(secs));
            }
        }
        if let Some(cap) = self.model_calls {
            if spend.model_calls >= cap {
                return Some(TaskSpent::Calls(cap));
            }
        }
        if let Some(cap) = self.tool_ops {
            if spend.tool_ops >= cap {
                return Some(TaskSpent::ToolOps(cap));
            }
        }
        if let Some(cap) = self.verifications {
            if spend.verifications >= cap {
                return Some(TaskSpent::Verifications(cap));
            }
        }
        None
    }

    /// One line for the UI and the report. A bound nobody set is not shown: a
    /// budget display that lists four limits when two exist teaches the reader
    /// to ignore it.
    pub fn describe(&self, spend: &TaskSpend) -> String {
        let mut parts: Vec<String> = Vec::new();
        if let Some(secs) = self.wall_secs {
            parts.push(format!("{}s/{}s", spend.wall_ms / 1000, secs));
        }
        if let Some(cap) = self.model_calls {
            parts.push(format!("{} of {} calls", spend.model_calls, cap));
        }
        if let Some(cap) = self.tool_ops {
            parts.push(format!("{} of {} operations", spend.tool_ops, cap));
        }
        if let Some(cap) = self.verifications {
            parts.push(format!("{} of {} verifications", spend.verifications, cap));
        }
        if parts.is_empty() {
            "no task budget".to_string()
        } else {
            parts.join(", ")
        }
    }
}

// ---------------------------------------------------------------------------
// Job
// ---------------------------------------------------------------------------

/// One executable operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Job {
    /// Stable for the life of the job. Never a plan step number.
    pub id: String,
    pub task_id: String,
    pub description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool: Option<String>,
    #[serde(default)]
    pub args: Value,
    /// Jobs that must have succeeded before this one may run.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub depends_on: Vec<String>,
    pub status: JobStatus,
    /// Higher runs first among the jobs that are ready. The default is 0.
    #[serde(default)]
    pub priority: i32,
    #[serde(default)]
    pub effect: Effect,
    #[serde(default)]
    pub idempotency: Idempotency,
    #[serde(default)]
    pub attempts: u32,
    #[serde(default = "default_max_attempts")]
    pub max_attempts: u32,
    /// The canonical `tool:{args}` of the call this job makes. A re-plan that
    /// proposes the same call finds this job instead of adding a second one.
    #[serde(default)]
    pub signature: String,
    /// The call the user approved, when one was approved. The executor compares
    /// it with the call it is about to run: an approval that no longer matches
    /// is not an approval for this call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approved_signature: Option<String>,
    /// A reference to the stored artifact holding this job's output, when the
    /// output was too large to keep in the task file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result_ref: Option<String>,
    /// One line of what the check saw. Never the model's sentence about it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Why a job was skipped, when it was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skipped_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<u64>,
    /// Wall time of the last attempt.
    #[serde(default)]
    pub ms: u64,
    /// The plan step this job came from, when it came from one.
    ///
    /// A hint, never an identity: `id` is what a job is, and a re-plan that
    /// moves the same call to a different step finds the job by its signature
    /// and leaves `id` alone. This is kept so a turn that completes step 4 can
    /// say *which* job that was without re-deriving the call - and it is
    /// `Option` because a job the controller added by hand has no step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from_step: Option<usize>,
}

fn default_max_attempts() -> u32 {
    jynuu_core::config::RETRIES_PER_JOB
}

impl Job {
    pub fn new(task_id: &str, description: impl Into<String>) -> Self {
        Self {
            id: mint("job"),
            task_id: task_id.to_string(),
            description: description.into(),
            tool: None,
            args: Value::Null,
            depends_on: Vec::new(),
            status: JobStatus::Queued,
            priority: 0,
            effect: Effect::Read,
            idempotency: Idempotency::Idempotent,
            attempts: 0,
            max_attempts: default_max_attempts(),
            signature: String::new(),
            approved_signature: None,
            result_ref: None,
            evidence: None,
            error: None,
            skipped_reason: None,
            started_at: None,
            finished_at: None,
            ms: 0,
            from_step: None,
        }
    }

    /// A job that makes one tool call.
    pub fn call(task_id: &str, tool: &str, args: Value, description: impl Into<String>) -> Self {
        let effect = effect_of(tool);
        let mut job = Self::new(task_id, description);
        job.signature = crate::orchestrator::call_signature(tool, &args);
        job.tool = Some(tool.to_string());
        job.args = args;
        job.effect = effect;
        job.idempotency = idempotency_of(tool);
        job
    }

    /// The same job, but run before the others it is ready with.
    pub fn with_priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }

    pub fn after(mut self, dependencies: impl IntoIterator<Item = String>) -> Self {
        self.depends_on = dependencies.into_iter().collect();
        self.status = JobStatus::Blocked;
        self
    }

    /// Whether the status may move to `next`, and it is not a no-op.
    pub fn advance(&mut self, next: JobStatus) -> Result<(), TransitionError> {
        if self.status == next {
            return Ok(());
        }
        if !self.status.can_transition_to(next) {
            return Err(TransitionError {
                what: "job",
                from: self.status.as_str(),
                to: next.as_str(),
            });
        }
        self.status = next;
        Ok(())
    }

    /// Whether the job has work left that a segment could do.
    pub fn is_open(&self) -> bool {
        !self.status.is_settled()
    }
}

/// The effect a tool has, by name. One table: a tool whose effect is guessed
/// differently in two places is a tool with two permission models.
pub fn effect_of(tool: &str) -> Effect {
    match tool {
        "shell" | "git" => Effect::Command,
        "write" | "edit" | "patch" | "append_line" | "move_file" | "delete_file"
        | "folder_replace" | "merge_folder" | "restore_file" | "save_a_copy"
        | "create_presentation" | "revise_presentation" | "create_document"
        | "revise_document" | "create_spreadsheet" | "edit_workbook" | "save_style_guide"
        | "export_pdf" | "daily_report" | "file_inventory" => Effect::Write,
        "find_file" => Effect::Inference,
        _ => Effect::Read,
    }
}

/// How safe a tool is to repeat.
///
/// The default is `Idempotent` because most of this catalog is a read or a
/// whole-file write, and both converge. The exceptions are named, and each is
/// named for a reason a reader can check: an append duplicates, a move and a
/// delete are not reversible by repeating, and a shell command can be anything
/// at all.
pub fn idempotency_of(tool: &str) -> Idempotency {
    match tool {
        "append_line" | "restore_file" | "save_a_copy" | "export_pdf" => {
            Idempotency::ReconcileBeforeRetry
        }
        "shell" | "git" | "move_file" | "delete_file" | "merge_folder" | "patch" => {
            Idempotency::NonIdempotent
        }
        _ => Idempotency::Idempotent,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransitionError {
    pub what: &'static str,
    pub from: &'static str,
    pub to: &'static str,
}

impl std::fmt::Display for TransitionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "a {} cannot go from {} to {}",
            self.what, self.from, self.to
        )
    }
}

impl std::error::Error for TransitionError {}

// ---------------------------------------------------------------------------
// Task
// ---------------------------------------------------------------------------

/// The unit of work the user asked for.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task {
    pub id: String,
    pub session_id: String,
    /// The user's words, verbatim. A resumed segment plans from this, not from
    /// "continue".
    pub original_request: String,
    #[serde(default)]
    pub requirements: Vec<Requirement>,
    #[serde(default)]
    pub jobs: Vec<Job>,
    pub status: TaskStatus,
    #[serde(default)]
    pub budget: TaskBudget,
    #[serde(default)]
    pub spend: TaskSpend,
    /// What the task is trying to achieve right now. The controller may narrow
    /// this as evidence arrives; the original request never changes.
    #[serde(default)]
    pub objective: String,
    /// The last thing the controller concluded, kept so a resumed segment does
    /// not have to rediscover it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_observation: Option<String>,
    /// A checkpoint counter, so a store can name its snapshots without
    /// re-reading the task.
    #[serde(default)]
    pub checkpoint: u32,
    pub created_at: u64,
    pub updated_at: u64,
}

impl Task {
    pub fn new(session_id: &str, request: &str) -> Self {
        let now = now_ms();
        Self {
            id: mint("task"),
            session_id: session_id.to_string(),
            original_request: request.to_string(),
            requirements: Vec::new(),
            jobs: Vec::new(),
            status: TaskStatus::Created,
            budget: TaskBudget::default(),
            spend: TaskSpend::default(),
            objective: String::new(),
            last_observation: None,
            checkpoint: 0,
            created_at: now,
            updated_at: now,
        }
    }

    pub fn with_budget(mut self, budget: TaskBudget) -> Self {
        self.budget = budget;
        self
    }

    pub fn with_requirements(mut self, requirements: Vec<Requirement>) -> Self {
        self.requirements = requirements;
        self
    }

    pub fn job(&self, id: &str) -> Option<&Job> {
        self.jobs.iter().find(|job| job.id == id)
    }

    pub fn job_mut(&mut self, id: &str) -> Option<&mut Job> {
        self.jobs.iter_mut().find(|job| job.id == id)
    }

    /// Add a job. Its status is derived from its dependencies, so a caller
    /// cannot add a job that claims to be ready while it is waiting.
    pub fn add(&mut self, mut job: Job) -> Result<String, String> {
        if self.jobs.iter().any(|existing| existing.id == job.id) {
            return Err(format!("job {} is already in task {}", job.id, self.id));
        }
        for dependency in &job.depends_on {
            if !self.jobs.iter().any(|existing| existing.id == *dependency) {
                return Err(format!(
                    "job {} depends on {}, which is not in this task",
                    job.id, dependency
                ));
            }
        }
        job.status = if job.depends_on.is_empty() {
            JobStatus::Queued
        } else {
            JobStatus::Blocked
        };
        let id = job.id.clone();
        self.jobs.push(job);
        self.updated_at = now_ms();
        Ok(id)
    }

    /// Add a job unless an identical call is already here.
    ///
    /// A re-plan proposes the same call again, and a second job for it would
    /// either run the work twice or be skipped as a duplicate - both worse than
    /// reusing the job that already exists.
    pub fn add_or_reuse(&mut self, job: Job) -> Result<(String, bool), String> {
        if !job.signature.is_empty() {
            if let Some(existing) = self
                .jobs
                .iter()
                .find(|existing| existing.signature == job.signature)
            {
                return Ok((existing.id.clone(), false));
            }
        }
        let id = self.add(job)?;
        Ok((id, true))
    }

    /// Take the jobs a plan proposes.
    ///
    /// Two jobs are linked by a dependency only when the later one *reads* the
    /// earlier one's result (`STEP_<n>.result`) or writes a path the earlier one
    /// writes. Display order is not a dependency: a plan lists its steps in the
    /// order the model imagined them, and treating that as a graph would make
    /// every task sequential for no reason.
    pub fn import_plan(&mut self, plan: &jynuu_protocol::Plan) -> Imported {
        let mut imported = Imported::default();
        // Step number -> job id, for the binding pass.
        let mut by_step: std::collections::HashMap<usize, String> = std::collections::HashMap::new();
        let mut writers: Vec<(String, Vec<String>)> = Vec::new();

        for step in plan.steps.iter() {
            let Some(tool) = step.tool.as_deref().filter(|tool| !tool.trim().is_empty()) else {
                continue;
            };
            let description = if step.description.trim().is_empty() {
                crate::orchestrator::describe_call(tool, &step.parameters)
            } else {
                step.description.clone()
            };
            let mut job = Job::call(&self.id, tool, step.parameters.clone(), description);
            job.from_step = Some(step.number);
            // A reference to an earlier step is a real dependency. Resolved
            // before the job is added so `add` can validate it.
            let referenced = referenced_steps(&step.parameters);
            let mut depends: Vec<String> = referenced
                .iter()
                .filter_map(|number| by_step.get(number).cloned())
                .collect();
            // A second writer of a path the first one writes has to follow it,
            // or the two race and the file's contents are whatever finished
            // last. The claim table would serialize them anyway, but in an
            // order nobody chose.
            let writes = write_paths(tool, &step.parameters);
            for (earlier, paths) in &writers {
                if paths.iter().any(|path| writes.iter().any(|own| overlaps(path, own))) {
                    depends.push(earlier.clone());
                }
            }
            depends.sort();
            depends.dedup();
            if !depends.is_empty() {
                job = job.after(depends);
            }
            match self.add_or_reuse(job) {
                Ok((id, fresh)) => {
                    if fresh {
                        imported.added.push(id.clone());
                    } else {
                        imported.reused.push(id.clone());
                    }
                    by_step.insert(step.number, id.clone());
                    if !writes.is_empty() {
                        writers.push((id, writes));
                    }
                }
                Err(error) => imported.refused.push(error),
            }
        }
        imported
    }

    /// Whether the jobs as they stand add up to a finished task.
    ///
    /// The one place that answers it. A `Completed` task with a job still open,
    /// or with a failed required job, is the contradiction this exists to make
    /// unrepresentable rather than to notice later.
    pub fn is_consistent(&self) -> bool {
        match self.status {
            // A completed task means the work is done, not that it was
            // attempted. A skipped job is allowed because a retired job is a
            // decision the user made, but an open one is work still owed.
            TaskStatus::Completed => {
                self.jobs.iter().all(|job| job.status.is_success() || job.status == JobStatus::Skipped)
                    && self.requirements.iter().all(|requirement| requirement.met)
            }
            _ => true,
        }
    }

    /// The status the jobs imply, before a human is asked anything.
    ///
    /// Read by the scheduler when a segment ends, so the task's status is a
    /// fact about the work rather than a sentence the controller wrote about it.
    pub fn derive_status(&self) -> TaskStatus {
        if self.jobs.is_empty() {
            return TaskStatus::Created;
        }
        let open = self.jobs.iter().filter(|job| job.is_open()).count();
        let waiting = self.jobs.iter().any(|job| job.status == JobStatus::WaitingForApproval);
        let uncertain = self.jobs.iter().any(|job| job.status == JobStatus::Interrupted);
        let failed = self.jobs.iter().any(|job| job.status == JobStatus::Failed);
        if waiting {
            return TaskStatus::WaitingForApproval;
        }
        if uncertain {
            return TaskStatus::WaitingForUser;
        }
        if open > 0 {
            // Work is left but nothing can run: the graph is blocked, which is
            // a pause, not a failure - a dependency may still be fixed.
            return TaskStatus::Paused;
        }
        if failed {
            return TaskStatus::Failed;
        }
        if self.requirements.iter().any(|requirement| !requirement.met) {
            return TaskStatus::Failed;
        }
        TaskStatus::Completed
    }

    /// Move to `next`, refusing an illegal move and a contradictory outcome.
    pub fn advance(&mut self, next: TaskStatus) -> Result<(), TransitionError> {
        if self.status == next {
            return Ok(());
        }
        if !self.status.can_transition_to(next) {
            return Err(TransitionError {
                what: "task",
                from: self.status.as_str(),
                to: next.as_str(),
            });
        }
        let previous = self.status;
        self.status = next;
        if !self.is_consistent() {
            self.status = previous;
            return Err(TransitionError {
                what: "task",
                from: previous.as_str(),
                to: next.as_str(),
            });
        }
        self.updated_at = now_ms();
        Ok(())
    }

    pub fn done(&self) -> usize {
        self.jobs.iter().filter(|job| job.status.is_success()).count()
    }

    pub fn failed(&self) -> usize {
        self.jobs.iter().filter(|job| job.status == JobStatus::Failed).count()
    }

    pub fn open(&self) -> usize {
        self.jobs.iter().filter(|job| job.is_open()).count()
    }

    /// One line for the UI: what is done, what is left, and what is owed.
    pub fn progress_line(&self) -> String {
        let mut line = format!("{}/{} jobs", self.done(), self.jobs.len());
        if self.failed() > 0 {
            line.push_str(&format!(", {} failed", self.failed()));
        }
        let waiting = self
            .jobs
            .iter()
            .filter(|job| job.status == JobStatus::WaitingForApproval)
            .count();
        if waiting > 0 {
            line.push_str(&format!(", {waiting} waiting for approval"));
        }
        let owed = self.requirements.iter().filter(|requirement| !requirement.met).count();
        if owed > 0 {
            line.push_str(&format!(", {owed} requirement(s) open"));
        }
        line
    }

    /// What a resumed segment is told before it decides anything.
    pub fn resume_brief(&self) -> String {
        let mut brief = format!(
            "Task: {}\nRequest: {}\nProgress: {}\n",
            if self.objective.trim().is_empty() {
                self.original_request.as_str()
            } else {
                self.objective.as_str()
            },
            jynuu_core::json::clip(&self.original_request, 400),
            self.progress_line()
        );
        let left: Vec<&Job> = self.jobs.iter().filter(|job| job.is_open()).take(8).collect();
        if !left.is_empty() {
            brief.push_str("Still to do:\n");
            for job in left {
                brief.push_str(&format!("- {} ({})\n", job.description, job.status.as_str()));
            }
        }
        let owed: Vec<&Requirement> =
            self.requirements.iter().filter(|requirement| !requirement.met).collect();
        if !owed.is_empty() {
            brief.push_str("Owed:\n");
            for requirement in owed {
                brief.push_str(&format!("- {}\n", requirement.text));
            }
        }
        if let Some(observation) = self.last_observation.as_deref() {
            brief.push_str(&format!("Last observation: {observation}\n"));
        }
        brief
    }
}

/// What `import_plan` did, so a caller can say it.
#[derive(Debug, Default, Clone)]
pub struct Imported {
    pub added: Vec<String>,
    pub reused: Vec<String>,
    pub refused: Vec<String>,
}

impl Imported {
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.reused.is_empty()
    }
}

/// The step numbers a parameter object binds to, via `STEP_<n>.result`.
fn referenced_steps(value: &Value) -> Vec<usize> {
    let text = value.to_string();
    let mut found = Vec::new();
    let bytes = text.as_bytes();
    let needle = b"STEP_";
    let mut index = 0usize;
    while index + needle.len() < bytes.len() {
        if &bytes[index..index + needle.len()] == needle {
            let start = index + needle.len();
            let mut end = start;
            while end < bytes.len() && bytes[end].is_ascii_digit() {
                end += 1;
            }
            if end > start {
                if let Ok(number) = text[start..end].parse::<usize>() {
                    if !found.contains(&number) {
                        found.push(number);
                    }
                }
            }
            index = end;
            continue;
        }
        index += 1;
    }
    found
}

/// The paths a tool call writes, as the sandbox will resolve them.
///
/// Read from the arguments rather than from the model's claim about them: the
/// claim table keys on what will actually be touched.
pub fn write_paths(tool: &str, args: &Value) -> Vec<String> {
    let mut out = Vec::new();
    let single = |key: &str| {
        args.get(key)
            .and_then(Value::as_str)
            .map(str::to_string)
            .filter(|value| !value.trim().is_empty())
    };
    match tool {
        "write" | "edit" | "append_line" | "delete_file" | "restore_file"
        | "create_presentation" | "revise_presentation" | "create_document"
        | "revise_document" | "create_spreadsheet" | "edit_workbook" | "export_pdf"
        | "save_style_guide" => {
            if let Some(path) = single("path") {
                out.push(path);
            }
        }
        "patch" => {
            if let Some(text) = args.get("patchText").and_then(Value::as_str) {
                for line in text.lines() {
                    let line = line.trim();
                    for prefix in [
                        "*** Add File: ",
                        "*** Update File: ",
                        "*** Delete File: ",
                        "*** Move to: ",
                    ] {
                        if let Some(path) = line.strip_prefix(prefix) {
                            let path = path.trim();
                            if !path.is_empty() {
                                out.push(path.to_string());
                            }
                        }
                    }
                }
            }
        }
        "move_file" => {
            if let Some(path) = single("source") {
                out.push(path);
            }
            if let Some(path) = single("destination") {
                out.push(path);
            }
        }
        "folder_replace" | "merge_folder" | "daily_report" | "file_inventory" => {
            for key in ["path", "destination", "source"] {
                if let Some(path) = single(key) {
                    out.push(path);
                }
            }
        }
        _ => {}
    }
    out
}

/// Whether two paths can touch the same file.
///
/// Compared after normalising separators, and by prefix as well as by equality:
/// a write to a folder is a write to everything under it, and a claim table
/// that only compared strings would let a folder operation race the file inside
/// it.
pub fn overlaps(left: &str, right: &str) -> bool {
    let left = normalise(left);
    let right = normalise(right);
    if left == right {
        return true;
    }
    let left_prefix = format!("{left}/");
    let right_prefix = format!("{right}/");
    left.starts_with(&right_prefix) || right.starts_with(&left_prefix)
}

fn normalise(path: &str) -> String {
    let mut text = path.replace('\\', "/");
    while text.ends_with('/') && text.len() > 1 {
        text.pop();
    }
    if text.starts_with("./") {
        text = text[2..].to_string();
    }
    text.to_ascii_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;
    use jynuu_protocol::{NodeKind, Plan, PlanStep};
    use serde_json::json;

    fn task() -> Task {
        Task::new("s1", "write three files")
    }

    #[test]
    fn a_job_id_is_minted_once_and_survives_a_renumber() {
        let mut plan = Plan {
            goal: "two writes".into(),
            steps: vec![
                PlanStep {
                    number: 1,
                    description: "write a".into(),
                    tool: Some("write".into()),
                    parameters: json!({"path": "a.txt", "content": "x"}),
                    ..PlanStep::default()
                },
                PlanStep {
                    number: 2,
                    description: "answer".into(),
                    ..PlanStep::default()
                },
            ],
            ..Plan::default()
        };
        let mut task = task();
        let first = task.import_plan(&plan);
        assert_eq!(first.added.len(), 1, "the answer step is not a job");
        let id = first.added[0].clone();

        // A re-plan writes the same call at a different position. The job is
        // found by its signature, not by its number, so the identity holds.
        plan.steps.insert(
            0,
            PlanStep {
                number: 1,
                description: "read first".into(),
                tool: Some("read".into()),
                parameters: json!({"path": "notes.md"}),
                ..PlanStep::default()
            },
        );
        plan.renumber();
        let second = task.import_plan(&plan);
        assert!(second.reused.contains(&id), "the same call is the same job: {second:?}");
        assert_eq!(task.jobs.len(), 2, "one new job, one reused");
    }

    #[test]
    fn a_step_that_reads_an_earlier_result_depends_on_it() {
        let plan = Plan {
            goal: "read then write".into(),
            steps: vec![
                PlanStep {
                    number: 1,
                    description: "read".into(),
                    tool: Some("read".into()),
                    parameters: json!({"path": "a.md"}),
                    ..PlanStep::default()
                },
                PlanStep {
                    number: 2,
                    description: "write".into(),
                    tool: Some("write".into()),
                    parameters: json!({"path": "b.md", "content": "STEP_1.result"}),
                    ..PlanStep::default()
                },
            ],
            ..Plan::default()
        };
        let mut task = task();
        task.import_plan(&plan);
        let second = &task.jobs[1];
        assert_eq!(second.depends_on, vec![task.jobs[0].id.clone()]);
        assert_eq!(second.status, JobStatus::Blocked, "a dependent job is not ready");
    }

    /// The rule that makes a scheduler possible: independent steps are not
    /// chained just because the plan listed them one after another.
    #[test]
    fn two_independent_reads_are_not_chained_by_display_order() {
        let plan = Plan {
            goal: "read two".into(),
            steps: vec![
                PlanStep {
                    number: 1,
                    description: "read a".into(),
                    tool: Some("read".into()),
                    parameters: json!({"path": "a.md"}),
                    ..PlanStep::default()
                },
                PlanStep {
                    number: 2,
                    description: "read b".into(),
                    tool: Some("read".into()),
                    parameters: json!({"path": "b.md"}),
                    ..PlanStep::default()
                },
            ],
            ..Plan::default()
        };
        let mut task = task();
        task.import_plan(&plan);
        assert!(task.jobs.iter().all(|job| job.depends_on.is_empty()));
        assert!(task.jobs.iter().all(|job| job.status == JobStatus::Queued));
    }

    #[test]
    fn two_writers_of_one_path_are_ordered() {
        let plan = Plan {
            goal: "write twice".into(),
            steps: vec![
                PlanStep {
                    number: 1,
                    description: "write".into(),
                    tool: Some("write".into()),
                    parameters: json!({"path": "a.txt", "content": "one"}),
                    ..PlanStep::default()
                },
                PlanStep {
                    number: 2,
                    description: "append".into(),
                    tool: Some("append_line".into()),
                    parameters: json!({"path": "a.txt", "line": "two"}),
                    ..PlanStep::default()
                },
            ],
            ..Plan::default()
        };
        let mut task = task();
        task.import_plan(&plan);
        assert_eq!(task.jobs[1].depends_on, vec![task.jobs[0].id.clone()]);
    }

    #[test]
    fn a_job_that_names_a_missing_dependency_is_refused() {
        let mut task = task();
        let job = Job::new(&task.id, "orphan").after(vec!["job_nope".to_string()]);
        assert!(task.add(job).is_err());
        assert!(task.jobs.is_empty());
    }

    #[test]
    fn a_completed_task_with_open_work_is_refused() {
        let mut task = task();
        task.add(Job::call(&task.id.clone(), "read", json!({"path": "a"}), "read")).unwrap();
        task.status = TaskStatus::Running;
        let mut open = task.clone();
        assert!(
            open.advance(TaskStatus::Completed).is_err(),
            "an open job contradicts completion"
        );
        assert_eq!(
            open.status,
            TaskStatus::Running,
            "a refused move leaves the task where it was rather than half-way"
        );
    }

    #[test]
    fn a_completed_task_with_a_failed_job_is_inconsistent() {
        let mut task = task();
        task.add(Job::call(&task.id.clone(), "read", json!({"path": "a"}), "read")).unwrap();
        task.jobs[0].status = JobStatus::Failed;
        task.status = TaskStatus::Completed;
        assert!(!task.is_consistent());
    }

    #[test]
    fn a_completed_task_with_an_unmet_requirement_is_inconsistent() {
        let mut task = task();
        task.requirements = vec![Requirement::new("produce the report")];
        task.status = TaskStatus::Completed;
        assert!(!task.is_consistent(), "a requirement nobody met cannot be completed over");
        task.requirements[0].met = true;
        assert!(task.is_consistent());
    }

    #[test]
    fn illegal_task_moves_are_refused() {
        let mut task = task();
        assert!(task.advance(TaskStatus::Completed).is_err(), "nothing ran yet");
        task.advance(TaskStatus::Running).unwrap();
        task.advance(TaskStatus::Cancelled).unwrap();
        assert!(task.advance(TaskStatus::Running).is_err(), "cancelled is final");
    }

    #[test]
    fn a_failed_task_may_be_retried_but_a_cancelled_one_may_not() {
        let mut task = task();
        task.advance(TaskStatus::Running).unwrap();
        task.advance(TaskStatus::Failed).unwrap();
        assert!(task.advance(TaskStatus::Running).is_ok(), "the user asked again");
    }

    #[test]
    fn illegal_job_moves_are_refused() {
        let mut job = Job::new("t", "read");
        assert!(job.advance(JobStatus::Succeeded).is_err(), "queued work is not done work");
        job.advance(JobStatus::Running).unwrap();
        job.advance(JobStatus::Interrupted).unwrap();
        assert!(
            job.advance(JobStatus::Succeeded).is_ok(),
            "an interrupted job may be reconciled into success"
        );
        assert!(job.advance(JobStatus::Running).is_err(), "settled is settled");
    }

    #[test]
    fn a_task_budget_accumulates_across_segments() {
        let budget = TaskBudget { model_calls: Some(4), ..TaskBudget::default() };
        let mut spend = TaskSpend::default();
        assert!(budget.exhausted(&spend).is_none());
        spend.model_calls = 2;
        spend.segments = 1;
        assert!(budget.exhausted(&spend).is_none(), "a resume does not reset the count");
        spend.model_calls = 4;
        assert_eq!(budget.exhausted(&spend), Some(TaskSpent::Calls(4)));
        assert!(budget.describe(&spend).contains("4 of 4 calls"));
    }

    #[test]
    fn a_task_with_no_budget_is_never_exhausted() {
        let budget = TaskBudget::default();
        let spend = TaskSpend { model_calls: 9_999, tool_ops: 9_999, ..TaskSpend::default() };
        assert!(budget.exhausted(&spend).is_none());
        assert_eq!(budget.describe(&spend), "no task budget");
    }

    #[test]
    fn the_wall_budget_is_counted_in_milliseconds() {
        let budget = TaskBudget { wall_secs: Some(2), ..TaskBudget::default() };
        let mut spend = TaskSpend::default();
        spend.add_wall(1_500);
        assert!(budget.exhausted(&spend).is_none());
        spend.add_wall(600);
        assert_eq!(budget.exhausted(&spend), Some(TaskSpent::Wall(2)));
    }

    #[test]
    fn a_tool_is_classified_by_what_repeating_it_would_do() {
        assert_eq!(idempotency_of("read"), Idempotency::Idempotent);
        assert_eq!(idempotency_of("append_line"), Idempotency::ReconcileBeforeRetry);
        assert_eq!(idempotency_of("shell"), Idempotency::NonIdempotent);
        assert_eq!(idempotency_of("move_file"), Idempotency::NonIdempotent);
        assert_eq!(effect_of("write"), Effect::Write);
        assert_eq!(effect_of("find_file"), Effect::Inference);
    }

    #[test]
    fn a_path_overlap_includes_the_folder_case() {
        assert!(overlaps("a.txt", "a.txt"));
        assert!(overlaps("notes", "notes/today.md"), "a folder claim covers its files");
        assert!(overlaps("notes\\today.md", "notes/today.md"), "separators do not matter");
        assert!(!overlaps("a.txt", "b.txt"));
        assert!(!overlaps("notes/a.txt", "notes/b.txt"));
    }

    #[test]
    fn the_derived_status_is_the_state_of_the_jobs() {
        let mut task = task();
        let first = task.add(Job::call(&task.id.clone(), "read", json!({"path": "a"}), "read")).unwrap();
        assert_eq!(task.derive_status(), TaskStatus::Paused, "queued work is work left");
        task.job_mut(&first).unwrap().status = JobStatus::Succeeded;
        assert_eq!(task.derive_status(), TaskStatus::Completed);
        task.jobs[0].status = JobStatus::Failed;
        assert_eq!(task.derive_status(), TaskStatus::Failed);
        task.jobs[0].status = JobStatus::WaitingForApproval;
        assert_eq!(task.derive_status(), TaskStatus::WaitingForApproval);
        task.jobs[0].status = JobStatus::Interrupted;
        assert_eq!(task.derive_status(), TaskStatus::WaitingForUser, "a crash asks a person");
    }

    #[test]
    fn a_branch_step_is_not_imported_as_a_job() {
        let plan = Plan {
            goal: "tasks".into(),
            steps: vec![
                PlanStep {
                    number: 1,
                    description: "task one".into(),
                    kind: NodeKind::Branch,
                    ..PlanStep::default()
                },
                PlanStep { number: 2, description: "answer".into(), ..PlanStep::default() },
            ],
            ..Plan::default()
        };
        let mut task = task();
        assert!(task.import_plan(&plan).is_empty());
        assert!(task.jobs.is_empty(), "a branch is planned later; it is not a call");
    }

    #[test]
    fn the_resume_brief_names_what_is_left() {
        let mut task = task();
        task.objective = "produce the invoices report".into();
        task.requirements = vec![Requirement::new("a workbook exists")];
        let id = task.add(Job::call(&task.id.clone(), "write", json!({"path": "a"}), "write")).unwrap();
        task.job_mut(&id).unwrap().status = JobStatus::Succeeded;
        let second = task.add(Job::call(&task.id.clone(), "write", json!({"path": "b"}), "write b")).unwrap();
        let brief = task.resume_brief();
        assert!(brief.contains("produce the invoices report"), "{brief}");
        assert!(brief.contains("1/2 jobs"), "{brief}");
        assert!(brief.contains("write b"), "{brief}");
        assert!(brief.contains("a workbook exists"), "{brief}");
        assert!(task.job(&second).is_some());
    }
}
