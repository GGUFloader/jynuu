//! A run survives the process.
//!
//! A conversation lives in SQLite; a *run* lives in its own directory under
//! `data_dir`. Two owners of one fact is the defect this module exists to
//! avoid, so nothing here is written back into the session store and nothing in
//! the session store is read to reconstruct a run.
//!
//! Three files, each with one job:
//!
//! - `state.json` — the current picture, replaced atomically. Small, complete,
//!   and the only thing a resume reads.
//! - `events.jsonl` — append-only, one line per event, rotated at
//!   `EVENTS_MAX_BYTES`. This is the history of how the state got here, and it
//!   is never rewritten: a log that is edited is a log that cannot be trusted
//!   about the thing it was kept for.
//! - the directory itself — the unit of `RUN_STATE_KEEP`, pruned oldest first.
//!
//! **Atomic means a rename.** `state.json.tmp` is written and flushed, then
//! renamed over `state.json`. A crash mid-write leaves a partial temp file and
//! the *previous* state intact, which is the only failure mode worth designing
//! for: the run can then be resumed from the last step it finished rather than
//! from nothing.
//!
//! **The state file is not trusted for the environment.** A resumed job whose
//! acceptance check is derivable is re-probed, because the only thing that can
//! say the work is still on disk is the disk. `Job.status` says what the run
//! believed; `resume_plan` asks the environment before acting on it.

use crate::acceptance;
use jynuu_core::config::{EVENTS_MAX_BYTES, RUN_STATE_KEEP, RUNS_DIR};
use jynuu_protocol::{Plan, PlanStep, StepStatus};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// How a run ended, or that it has not.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    Running,
    Done,
    Failed,
    Cancelled,
    /// The turn reached a ceiling - model calls or wall clock - with work left.
    ///
    /// Not `Failed`: nothing went wrong. Not `Done`: the request is not
    /// answered. Not `Cancelled`: the user did not stop it. It is the state a
    /// resume exists for, which is why `is_resumable` accepts it alongside
    /// `Running`.
    Stopped,
}

impl RunStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Done => "done",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::Stopped => "stopped",
        }
    }
}

/// One step, projected out of the plan.
///
/// `signature` is what makes a resume possible: the same tool called with the
/// same arguments is the same job, whatever number the new plan gave it. The
/// plan itself is not stored, because a resumed turn re-plans and only the
/// *finished work* has to survive - a stored plan would be a second gate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Job {
    pub number: usize,
    pub description: String,
    pub tool: Option<String>,
    pub status: StepStatus,
    pub signature: String,
    pub verification: Option<String>,
    pub error: Option<String>,
    /// The task this job served, by the plan's numbering of that task.
    ///
    /// Not the plan itself - a stored plan would be a second gate - but the
    /// task's *description* rides along with it in `task`, so a resumed run can
    /// say "task two of four was finished" from the log alone. The number is
    /// only meaningful inside the run that wrote it; the description is what a
    /// resumed turn, which re-plans and renumbers, can actually match on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task: Option<String>,
    /// The call's parameters, so a model-led loop can restore the step it ran
    /// without re-planning. Older state files have none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<serde_json::Value>,
    /// The clipped result, for the loop's restored observation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub result: Option<String>,
}

impl Job {
    fn of(step: &PlanStep, task: Option<String>) -> Self {
        Self {
            number: step.number,
            description: step.description.clone(),
            tool: step.tool.clone(),
            status: step.status,
            signature: step
                .tool
                .as_ref()
                .map(|tool| crate::orchestrator::call_signature(tool, &step.parameters))
                .unwrap_or_default(),
            verification: step.verification.clone(),
            error: step.error.clone(),
            task,
            parameters: Some(step.parameters.clone()),
            result: step.result.clone(),
        }
    }

    fn is_done(&self) -> bool {
        self.status == StepStatus::Done && !self.signature.is_empty()
    }
}

/// A path a rollback restored, and why. Recorded in the run state so a
/// checkpoint built later does not report the undone verification as current.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RolledBack {
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<usize>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub reason: String,
}

/// Why a run stopped before it could continue, kept with the engine revision
/// and window that were in force so a resume can say what did not fit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StopInfo {
    pub reason: String,
    pub engine_revision: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requested: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fitted: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub per_sequence: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_tokens: Option<usize>,
}

/// Everything a resumed turn needs, and nothing else.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunState {
    pub run_id: String,
    pub session_id: Option<String>,
    pub goal: String,
    /// The user's words, verbatim. A resumed turn plans from *this*, not from
    /// "continue": the plan that was half-finished was a plan for this request,
    /// and a detector that saw "continue" would see no list to fan out over.
    pub message: String,
    pub scope: Vec<String>,
    pub status: RunStatus,
    pub jobs: Vec<Job>,
    /// The request as items that settle on their own, written when a turn ends.
    ///
    /// The jobs say what ran; the contract says what was owed. A resumed turn
    /// reads it to name what the last one left open, and `Option` keeps a state
    /// file written before contracts existed loadable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contract: Option<crate::contract::Contract>,
    /// What the verification layer read, level by level, when the turn ended.
    ///
    /// The jobs say what ran and the contract says what was owed; this says what
    /// was checked and what could not be. A resumed turn reads it to see which
    /// claims were evidence and which were only belief.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification: Option<crate::verification::TaskVerification>,
    /// Unix milliseconds. Read to pick the newest unfinished run and to prune.
    pub updated_ms: u64,
    /// Paths a rollback restored during this run. A checkpoint derived from
    /// the run state treats their former verification as not current.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rolled_back: Vec<RolledBack>,
    /// Why the run stopped resumably, with the engine revision and window that
    /// were in force. `None` for an ordinary completion or an older state file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<StopInfo>,
}

impl RunState {
    /// A fresh run, before any plan exists.
    pub fn begin(run_id: impl Into<String>, session_id: Option<String>, message: &str) -> Self {
        Self {
            run_id: run_id.into(),
            session_id,
            goal: String::new(),
            message: message.to_string(),
            scope: Vec::new(),
            status: RunStatus::Running,
            jobs: Vec::new(),
            contract: None,
            verification: None,
            updated_ms: now_ms(),
            rolled_back: Vec::new(),
            stop: None,
        }
    }

    /// Record why the run stopped and the engine revision/window that could
    /// not hold the input. Saved with the state so a resume can report it.
    pub fn set_stop(
        &mut self,
        reason: impl Into<String>,
        window: &jynuu_llm::WindowInfo,
        required_tokens: Option<usize>,
    ) {
        self.stop = Some(StopInfo {
            reason: reason.into(),
            engine_revision: window.engine_revision,
            requested: Some(window.requested),
            fitted: Some(window.fitted),
            per_sequence: Some(window.per_sequence),
            required_tokens,
        });
    }

    /// Whether the run has not reached an outcome yet.
    ///
    /// `Stopped` is unfinished: the turn hit a ceiling rather than a decision,
    /// so the work stands and the rest can be continued. Only `Done` and
    /// `Cancelled` are finished - one because there is nothing left, the other
    /// because the user said so.
    ///
    /// This is the single owner of that question. Three callers used to spell
    /// it `status == Running` for themselves, and every one of them was wrong
    /// in the same way: a run that stopped at its ceiling was invisible to the
    /// resume lookup, and prunable as if it were garbage.
    pub fn is_unfinished(&self) -> bool {
        matches!(self.status, RunStatus::Running | RunStatus::Stopped)
    }

    /// Whether this state describes work a turn can continue.
    ///
    /// A run with no finished job is not resumable: there is nothing to skip,
    /// and treating it as a resume would only replace the new request with the
    /// old one for no gain.
    pub fn is_resumable(&self) -> bool {
        // `Stopped` is the case a resume is *for*: a run that hit its ceiling
        // has finished work worth keeping and work still to do. Leaving it out
        // made the one status that asks to be continued the one that could not
        // be.
        self.is_unfinished() && self.jobs.iter().any(Job::is_done)
    }

    pub fn done(&self) -> usize {
        self.jobs.iter().filter(|job| job.status == StepStatus::Done).count()
    }

    pub fn failed(&self) -> usize {
        self.jobs.iter().filter(|job| job.status == StepStatus::Failed).count()
    }

    /// Take the picture from the plan. Called after every job, so a kill leaves
    /// at most one job's worth of work unrecorded - and that job is idempotent.
    ///
    /// Only tool steps become jobs. The answer step is not work to resume: it is
    /// the synthesis of work already done, and a run that resumed by skipping
    /// its own answer would resume to silence.
    pub fn project(&mut self, plan: &Plan) {
        self.goal = plan.goal.clone();
        self.scope = plan.scope.clone();
        self.jobs = plan
            .steps
            .iter()
            .filter(|step| step.tool.is_some())
            .map(|step| Job::of(step, task_of(plan, step)))
            .collect();
        self.updated_ms = now_ms();
    }

    /// Record the contract the turn ended with.
    ///
    /// `project` leaves it alone: the job log is rewritten from the plan after
    /// every call, and the contract is a fact about the request, not about the
    /// plan that happened to serve it.
    pub fn set_contract(&mut self, contract: crate::contract::Contract) {
        self.contract = Some(contract);
    }

    /// Record what the verification layer read when the turn ended.
    pub fn set_verification(&mut self, verification: crate::verification::TaskVerification) {
        self.verification = Some(verification);
    }

    /// Record paths a rollback restored, so a later checkpoint does not present
    /// the verification they undid as current.
    pub fn record_rollback(&mut self, paths: &[String], reason: &str) {
        for path in paths {
            if self.rolled_back.iter().any(|item| &item.path == path) {
                continue;
            }
            self.rolled_back.push(RolledBack {
                path: path.clone(),
                step: None,
                reason: reason.to_string(),
            });
        }
    }

    /// Which tasks this run finished, by description, for a run that is about
    /// to be resumed or reported after a stop.
    ///
    /// Read from the job log rather than the plan, because a resumed turn
    /// re-plans: the numbers change, the descriptions are what survives.
    pub fn finished_tasks(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for job in self.jobs.iter().filter(|job| job.is_done()) {
            if let Some(task) = &job.task {
                if !out.contains(task) {
                    out.push(task.clone());
                }
            }
        }
        out
    }
}

/// The description of the task a step serves, when it serves one.
fn task_of(plan: &Plan, step: &PlanStep) -> Option<String> {
    let root = plan.root_of(step.number)?;
    if root == step.number {
        return None;
    }
    plan.steps
        .iter()
        .find(|node| node.number == root)
        .map(|node| node.description.clone())
}

/// One line of `events.jsonl`.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Event {
    RunStarted {
        goal: String,
    },
    /// A turn adopted an unfinished run and skipped what it had finished.
    RunResumed {
        skipped: usize,
    },
    JobFinished {
        number: usize,
        tool: Option<String>,
        status: StepStatus,
        verification: Option<String>,
        /// What the job cost in attempts. 1 is a first-try result, so
        /// "first-try pass" is `status == done && attempts == 1` and is not
        /// written a second time.
        attempts: u32,
        /// The failure's kind, from `error_kind`. A name rather than a
        /// sentence, because a log nobody can count by is a log read once.
        error_kind: Option<String>,
        /// Wall time for the job, from the first call it made to the commit
        /// that recorded it.
        ms: u64,
    },
    /// Consecutive regressions sent the run back to a state that passed.
    RolledBack {
        paths: Vec<String>,
        regressions: usize,
    },
    RunEnded {
        status: RunStatus,
        done: usize,
        failed: usize,
    },
}

#[derive(Serialize)]
struct Logged<'a> {
    ts_ms: u64,
    #[serde(flatten)]
    event: &'a Event,
}

/// A run that is being written, and where.
///
/// The path travels with the state rather than being recomputed at each call
/// site, because a run saved to the wrong directory is a run that cannot be
/// resumed and nothing would say so.
#[derive(Debug, Clone)]
pub struct Active {
    pub root: PathBuf,
    pub state: RunState,
}

impl Active {
    pub fn new(root: impl Into<PathBuf>, state: RunState) -> Self {
        Self { root: root.into(), state }
    }

    pub fn save(&mut self) -> std::io::Result<()> {
        save(&self.root, &mut self.state)
    }

    pub fn event(&self, event: &Event) -> std::io::Result<()> {
        append_event(&self.root, &self.state.run_id, event)
    }

    /// Take the picture from the plan and commit it. Returns the error rather
    /// than swallowing it so the caller can say what it did with it.
    pub fn project_and_save(&mut self, plan: &Plan) -> std::io::Result<()> {
        self.state.project(plan);
        self.save()
    }

    /// Commit the picture, and the event that explains it when there is one.
    pub fn commit(&mut self, plan: &Plan, event: Option<&Event>) -> std::io::Result<()> {
        self.project_and_save(plan)?;
        match event {
            Some(event) => self.event(event),
            None => Ok(()),
        }
    }
}

/// What kind of failure a job ended on, as a name a reader can count by.
///
/// The categories are the ones a reader acts on differently: a tool this turn
/// cannot use needs a different plan, a path outside the scope needs a different
/// list, a failed check means the tool ran and the environment disagreed, and a
/// missing input means the path was wrong. Classification happens once, here, so
/// the log and a report cannot spell the same failure two ways - and the
/// fallback is `tool_error` rather than a guess dressed up as a cause.
///
/// A check that failed is known from state, not prose: the step carries the
/// acceptance check the probe ran, so its presence is the fact.
pub fn error_kind(step: &PlanStep) -> Option<&'static str> {
    let error = step.error.as_deref()?;
    if step.status != StepStatus::Failed {
        return None;
    }
    if error.contains(crate::UNAVAILABLE_TOOL_MARKER) {
        return Some("unknown_tool");
    }
    if error.contains("outside the workspace") || error.contains("outside this run's scope") {
        return Some("out_of_scope");
    }
    if error.contains("did not approve") {
        return Some("denied");
    }
    if error.contains("timed out") || error.contains("timeout") {
        return Some("timeout");
    }
    if error.contains("cancelled") {
        return Some("cancelled");
    }
    if step.acceptance.is_some() {
        return Some("check_failed");
    }
    if error.contains("no such file")
        || error.contains("not found")
        || error.contains("does not exist")
    {
        return Some("missing_input");
    }
    Some("tool_error")
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis() as u64)
        .unwrap_or_default()
}

/// Where every run of this install lives. Never the workspace.
pub fn root(data_dir: &Path) -> PathBuf {
    data_dir.join(RUNS_DIR)
}

pub fn dir(root: &Path, run_id: &str) -> PathBuf {
    root.join(run_id)
}

fn state_path(root: &Path, run_id: &str) -> PathBuf {
    dir(root, run_id).join("state.json")
}

fn events_path(root: &Path, run_id: &str) -> PathBuf {
    dir(root, run_id).join("events.jsonl")
}

/// Write the state, atomically.
///
/// The temp file is written and flushed *before* the rename, so a process that
/// dies in the middle leaves `state.json` naming the last finished job. The
/// rename is the commit; nothing before it is visible.
pub fn save(root: &Path, state: &mut RunState) -> std::io::Result<()> {
    state.updated_ms = now_ms();
    let directory = dir(root, &state.run_id);
    std::fs::create_dir_all(&directory)?;
    let json = serde_json::to_vec_pretty(state).map_err(std::io::Error::other)?;
    let temp = directory.join("state.json.tmp");
    {
        use std::io::Write;
        let mut file = std::fs::File::create(&temp)?;
        file.write_all(&json)?;
        file.sync_all()?;
    }
    std::fs::rename(&temp, state_path(root, &state.run_id))
}

/// Read a run back. A missing or unreadable file is `None`: a corrupt state is
/// not a reason to refuse the turn, it is a reason to run it fresh.
pub fn load(root: &Path, run_id: &str) -> Option<RunState> {
    let bytes = std::fs::read(state_path(root, run_id)).ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// The newest run for this session that still says it can be continued.
///
/// The test is `is_resumable`, not `status == Running`, because a turn that hit
/// its ceiling is written `Stopped` - and that is the run a resume exists for.
/// Filtering on `Running` alone made the one status that asks to be continued
/// the one this lookup could not find: the ceiling stopped the run, the report
/// said "the run stays resumable", and the resume answered "there is no
/// unfinished run in this conversation".
pub fn newest_unfinished(root: &Path, session_id: Option<&str>) -> Option<RunState> {
    let mut found: Vec<RunState> = list(root)
        .into_iter()
        .filter(RunState::is_resumable)
        .filter(|state| match (session_id, state.session_id.as_deref()) {
            (Some(wanted), Some(had)) => wanted == had,
            // A session-less run belongs to no conversation, so it is nobody's
            // to resume.
            _ => false,
        })
        .collect();
    found.sort_by_key(|state| std::cmp::Reverse(state.updated_ms));
    found.into_iter().next()
}

/// Every run this install can still read, newest last.
pub fn list(root: &Path) -> Vec<RunState> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut states: Vec<RunState> = entries
        .flatten()
        .filter(|entry| entry.path().is_dir())
        .filter_map(|entry| {
            let name = entry.file_name().to_string_lossy().to_string();
            load(root, &name)
        })
        .collect();
    states.sort_by_key(|state| state.updated_ms);
    states
}

/// Append one event. Rotation happens *before* the write, so a line is never
/// split across two files.
pub fn append_event(root: &Path, run_id: &str, event: &Event) -> std::io::Result<()> {
    let path = events_path(root, run_id);
    if let Some(directory) = path.parent() {
        std::fs::create_dir_all(directory)?;
    }
    if std::fs::metadata(&path).map(|meta| meta.len()).unwrap_or(0) >= EVENTS_MAX_BYTES {
        let _ = std::fs::rename(&path, path.with_file_name("events.1.jsonl"));
    }
    let line = serde_json::to_string(&Logged { ts_ms: now_ms(), event })
        .map_err(std::io::Error::other)?;
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(&path)?;
    writeln!(file, "{line}")
}

/// Keep the newest `RUN_STATE_KEEP` runs, drop the rest.
///
/// Called when a run begins, never in the middle of one. A run directory is
/// only ever removed after its own `state.json` was read and it is older than
/// everything kept, so a crash here costs bookkeeping and never work in the
/// user's folder - which this module cannot touch.
pub fn prune(root: &Path, keep: usize) {
    let states = list(root);
    if states.len() > keep {
        let keep_from = states.len() - keep;
        for state in states.iter().take(keep_from) {
            if state.is_unfinished() {
                // An unfinished run is not garbage. It is the one thing a resume
                // exists for - and a stopped run is unfinished, so pruning it would
                // throw away exactly the work a ceiling left behind.
                continue;
            }
            let _ = std::fs::remove_dir_all(dir(root, &state.run_id));
        }
    }
    // Artifacts live inside each run directory, so removing the run removes
    // them. A sweep afterwards clears half-written pairs a crash left behind
    // without touching any handle a kept run can still read.
    crate::context::artifact::clean_abandoned(root);
}

/// Prune with the configured bound.
pub fn prune_default(root: &Path) {
    prune(root, RUN_STATE_KEEP);
}

/// Mark every job this run already finished, without running it again.
///
/// The state file says what the run believed. The environment says what is
/// true, and the environment wins: a job whose acceptance check is derivable is
/// re-probed, and only a passing probe lets the step count as done. A job with
/// no derivable check - a read, a listing, an answer - cannot be re-probed, so
/// it is taken from the state file and its evidence says `resumed`, which is
/// what keeps the report from claiming a verification that did not happen.
///
/// Returns how many steps were taken as done. A step whose probe *fails* is
/// left `Pending` on purpose: the tools are idempotent, so re-running it is
/// both safe and cheaper than trusting a state file against the disk.
pub fn resume_plan(plan: &mut Plan, state: &RunState, workspace: &Path) -> usize {
    let numbers: Vec<usize> = plan.steps.iter().map(|step| step.number).collect();
    resume_steps(plan, &state.jobs, &state.run_id, workspace, &numbers)
}

/// The same match, over the steps a caller names and the jobs it holds.
///
/// A resumed run re-plans the request, and a task's steps are drafted *when the
/// run reaches that task* - which is after the resume pass has already run over
/// the first plan. Without a way to apply the job log to steps that arrive
/// later, a resumed branch tree ran every finished task a second time: the tree
/// was redone, which is the cost this exists to avoid. `Job.parent` was the
/// proposal; matching by signature over a named range reaches the same place
/// without a second identifier on the wire, because a job already records the
/// call it made.
///
/// The jobs are passed rather than read from `RunState` because the state's log
/// is *projected from the plan* after every job: by the time the second task is
/// drafted, the previous run's jobs are gone from it. A caller that needs to
/// match work from before the turn therefore holds its own copy, taken before
/// the first commit.
pub fn resume_steps(
    plan: &mut Plan,
    jobs: &[Job],
    run_id: &str,
    workspace: &Path,
    numbers: &[usize],
) -> usize {
    let done: Vec<&Job> = jobs.iter().filter(|job| job.is_done()).collect();
    if done.is_empty() {
        return 0;
    }
    let mut skipped = 0usize;
    for step in plan.steps.iter_mut() {
        if !numbers.contains(&step.number) {
            continue;
        }
        // A step this pass already settled is not taken twice: the count is
        // "how many steps this call took from the job log", and a second pass
        // over the same range - which is what a graft after a graft does - must
        // not report work it did not do.
        if step.status == StepStatus::Done {
            continue;
        }
        let Some(tool) = step.tool.as_ref() else {
            continue;
        };
        let signature = crate::orchestrator::call_signature(tool, &step.parameters);
        if !done.iter().any(|job| job.signature == signature) {
            continue;
        }
        if acceptance::apply(step, workspace) {
            // `apply` sets `verification: "none"` when the call implies no
            // check. That is the only case where the state file is the
            // evidence, and it says so.
            let unprobed = step.verification.as_deref() == Some("none");
            step.status = StepStatus::Done;
            step.verification =
                Some(if unprobed { "resumed".to_string() } else { "l1".to_string() });
            if unprobed {
                step.evidence = Some(format!("done in run {run_id} (no check to re-probe)"));
            }
            skipped += 1;
        } else {
            // The probe failed: whatever the state file said, the work is not
            // on disk now. Clear the claim so nothing downstream reports it.
            step.status = StepStatus::Pending;
            step.verification = None;
            step.evidence = None;
            step.error = None;
        }
    }
    skipped
}

#[cfg(test)]
mod tests {
    use super::*;
    use jynuu_protocol::Acceptance;
    use serde_json::json;

    fn temp_root(tag: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "jynuu-run-{tag}-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    fn state_with(jobs: Vec<Job>) -> RunState {
        let mut state = RunState::begin("run_test", Some("s1".into()), "append to every file");
        state.jobs = jobs;
        state
    }

    fn append_job(number: usize, path: &str, line: &str) -> Job {
        Job {
            number,
            description: format!("Append to {path}"),
            tool: Some("append_line".into()),
            status: StepStatus::Done,
            signature: crate::orchestrator::call_signature(
                "append_line",
                &json!({"path": path, "line": line}),
            ),
            verification: Some("l1".into()),
            error: None,
            task: None,
            parameters: Some(json!({"path": path, "line": line})),
            result: None,
        }
    }

    fn plan_of(steps: Vec<PlanStep>) -> Plan {
        Plan { goal: "append to every file".into(), steps, ..Plan::default() }
    }

    fn append_step(number: usize, path: &str, line: &str) -> PlanStep {
        PlanStep {
            number,
            description: format!("Append to {path}"),
            tool: Some("append_line".into()),
            parameters: json!({"path": path, "line": line}),
            ..PlanStep::default()
        }
    }

    /// The property the whole module is built around: a half-written temp file
    /// is invisible, and the last committed state is the one that loads.
    #[test]
    fn state_is_written_atomically() {
        let root = temp_root("atomic");
        let mut state = state_with(vec![append_job(1, "a.txt", "reviewed")]);
        save(&root, &mut state).expect("the first save lands");
        let committed = load(&root, "run_test").expect("state.json is readable");

        // A crash between `File::create` and the rename: the temp file exists
        // and is truncated, and the committed state must be untouched.
        std::fs::write(dir(&root, "run_test").join("state.json.tmp"), b"{\"run_id\":")
            .expect("the partial temp file is written");

        let after = load(&root, "run_test").expect("the committed state is still there");
        assert_eq!(after.run_id, committed.run_id);
        assert_eq!(after.jobs.len(), 1);
        assert_eq!(after.jobs[0].status, StepStatus::Done);

        // And the next save replaces both, leaving no temp behind.
        save(&root, &mut state).expect("a save after a crash still works");
        assert!(!dir(&root, "run_test").join("state.json.tmp").exists());
        assert_eq!(load(&root, "run_test").unwrap().jobs.len(), 1);
    }

    /// A state file written before contracts existed has no `contract` key, and
    /// must still load: an upgrade may not cost a user the run they left.
    #[test]
    fn a_state_file_written_before_contracts_still_loads() {
        let root = temp_root("compat");
        let mut state = state_with(vec![append_job(1, "a.txt", "reviewed")]);
        save(&root, &mut state).expect("a save");
        let path = dir(&root, "run_test").join("state.json");
        let mut value: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        value.as_object_mut().unwrap().remove("contract");
        std::fs::write(&path, serde_json::to_string(&value).unwrap()).unwrap();

        let back = load(&root, "run_test").expect("an old state file still loads");
        assert!(back.contract.is_none(), "nothing is invented for an old run");
        assert_eq!(back.jobs.len(), 1, "and the job log is the one it was saved with");
    }

    /// The kill-and-resume case, without a process to kill: ten of twenty-four
    /// jobs are recorded as done and on disk, and a resume must finish the
    /// other fourteen without touching the ten.
    #[test]
    fn a_resumed_run_skips_what_is_done() {
        let workspace = temp_root("resume-ws");
        let line = "reviewed";
        let mut jobs = Vec::new();
        for index in 1..=24 {
            let path = format!("f{index:02}.txt");
            std::fs::write(workspace.join(&path), "seed\n").unwrap();
            if index <= 10 {
                // The work the previous run finished, and the file it left.
                std::fs::write(workspace.join(&path), format!("seed\n{line}\n")).unwrap();
                jobs.push(append_job(index, &path, line));
            }
        }
        let state = state_with(jobs);
        let mut plan = plan_of(
            (1..=24).map(|index| append_step(index, &format!("f{index:02}.txt"), line)).collect(),
        );

        let skipped = resume_plan(&mut plan, &state, &workspace);

        assert_eq!(skipped, 10, "the ten finished jobs are taken as done");
        for step in plan.steps.iter().take(10) {
            assert_eq!(step.status, StepStatus::Done);
            assert_eq!(
                step.verification.as_deref(),
                Some("l1"),
                "a derivable check was re-probed against the file, not trusted"
            );
        }
        for step in plan.steps.iter().skip(10) {
            assert_eq!(step.status, StepStatus::Pending, "unfinished work stays to be done");
        }
    }

    /// The range form, which is what a grafted branch needs: a task's steps are
    /// drafted after the resume pass has run, so they have to be matched against
    /// the job log when they arrive - and only they, because re-probing the
    /// whole plan at every graft would read every file again for each task.
    #[test]
    fn a_resume_can_be_applied_to_the_steps_that_arrived_late() {
        let workspace = temp_root("resume-range-ws");
        let line = "reviewed";
        for path in ["a.txt", "b.txt"] {
            std::fs::write(workspace.join(path), format!("seed\n{line}\n")).unwrap();
        }
        let state = state_with(vec![append_job(1, "a.txt", line), append_job(2, "b.txt", line)]);
        let mut plan = plan_of(vec![
            append_step(1, "a.txt", line),
            append_step(2, "b.txt", line),
        ]);

        // Only the second step is in the named range, so only it is settled.
        let skipped = resume_steps(&mut plan, &state.jobs, &state.run_id, &workspace, &[2]);
        assert_eq!(skipped, 1);
        assert_eq!(plan.steps[0].status, StepStatus::Pending, "outside the range, untouched");
        assert_eq!(plan.steps[1].status, StepStatus::Done);

        // The whole-plan form is the same rule over every number.
        let skipped = resume_plan(&mut plan, &state, &workspace);
        assert_eq!(skipped, 1, "the first step was pending and is now taken");
        assert_eq!(plan.steps[0].status, StepStatus::Done);
    }

    /// A state file that says done, and a file that says otherwise: the file
    /// wins. This is the reason `resume_plan` probes instead of trusting.
    #[test]
    fn a_resumed_job_whose_work_is_gone_runs_again() {
        let workspace = temp_root("resume-gone-ws");
        // The file exists but does not end with the line: the previous run's
        // claim is not true any more.
        std::fs::write(workspace.join("a.txt"), "seed\n").unwrap();
        let state = state_with(vec![append_job(1, "a.txt", "reviewed")]);
        let mut plan = plan_of(vec![append_step(1, "a.txt", "reviewed")]);

        assert_eq!(resume_plan(&mut plan, &state, &workspace), 0);
        assert_eq!(plan.steps[0].status, StepStatus::Pending);
        assert!(plan.steps[0].evidence.is_none(), "a failed probe leaves no claim behind");
    }

    /// A read has no check to probe, so the state file is the evidence and the
    /// step says `resumed` rather than claiming a verification.
    #[test]
    fn a_job_with_no_check_is_resumed_and_says_so() {
        let workspace = temp_root("resume-read");
        let signature =
            crate::orchestrator::call_signature("read_file", &json!({"path": "notes.md"}));
        let state = state_with(vec![Job {
            number: 1,
            description: "Read notes.md".into(),
            tool: Some("read_file".into()),
            status: StepStatus::Done,
            signature,
            verification: Some("none".into()),
            error: None,
            task: None,
            parameters: Some(json!({"path": "notes.md"})),
            result: None,
        }]);
        let mut plan = plan_of(vec![PlanStep {
            number: 1,
            description: "Read notes.md".into(),
            tool: Some("read_file".into()),
            parameters: json!({"path": "notes.md"}),
            ..PlanStep::default()
        }]);

        assert_eq!(resume_plan(&mut plan, &state, &workspace), 1);
        assert_eq!(plan.steps[0].status, StepStatus::Done);
        assert_eq!(plan.steps[0].verification.as_deref(), Some("resumed"));
        assert!(plan.steps[0]
            .evidence
            .as_deref()
            .unwrap_or_default()
            .contains("no check to re-probe"));
    }

    /// The log is append-only: the bytes already written are a prefix of the
    /// file after the next event, and every line is one event.
    #[test]
    fn the_event_log_is_append_only() {
        let root = temp_root("events");
        append_event(&root, "run_test", &Event::RunStarted { goal: "g".into() })
            .unwrap();
        let first = std::fs::read(events_path(&root, "run_test")).unwrap();
        append_event(
            &root,
            "run_test",
            &Event::JobFinished {
                number: 1,
                tool: Some("append_line".into()),
                status: StepStatus::Done,
                verification: Some("l1".into()),
                attempts: 1,
                error_kind: None,
                ms: 12,
            },
        )
        .unwrap();
        append_event(
            &root,
            "run_test",
            &Event::RunEnded { status: RunStatus::Done, done: 1, failed: 0 },
        )
        .unwrap();

        let all = std::fs::read(events_path(&root, "run_test")).unwrap();
        assert!(all.starts_with(&first), "the first event's bytes were not rewritten");
        let lines: Vec<&[u8]> = all.split(|byte| *byte == b'\n').filter(|l| !l.is_empty()).collect();
        assert_eq!(lines.len(), 3);
        let last: serde_json::Value = serde_json::from_slice(lines[2]).unwrap();
        assert_eq!(last["kind"], json!("run_ended"));
        assert_eq!(last["status"], json!("done"));
        assert!(last["ts_ms"].as_u64().unwrap() > 0);
    }

    /// A run directory lives under `data_dir`, never in the user's folder. The
    /// workspace is checked after the fact, because a `runs` directory appearing
    /// next to the user's files is the failure this guards.
    #[test]
    fn a_run_directory_is_under_the_data_dir_not_the_workspace() {
        let data_dir = temp_root("data");
        let workspace = temp_root("workspace");
        let root = root(&data_dir);
        let mut state = RunState::begin("run_x", Some("s1".into()), "append to every file");
        save(&root, &mut state).unwrap();
        append_event(&root, "run_x", &Event::RunStarted { goal: "g".into() })
            .unwrap();

        assert!(root.starts_with(&data_dir));
        assert!(!root.starts_with(&workspace));
        assert!(
            !workspace.join(RUNS_DIR).exists(),
            "the user's folder must not accumulate run state"
        );
        assert!(state_path(&root, "run_x").exists());
    }

    /// A run with nothing finished is not a resume: there is nothing to skip,
    /// and adopting it would only replace the new request with the old one.
    #[test]
    fn an_empty_run_is_not_resumable() {
        let state = RunState::begin("run_y", Some("s1".into()), "hi");
        assert!(!state.is_resumable());
    }

    /// The newest unfinished run of a session is the one a resume picks, and a
    /// run belonging to another session is not offered.
    #[test]
    fn the_newest_unfinished_run_of_a_session_is_the_one_resumed() {
        let root = temp_root("newest");
        let mut older = state_with(vec![append_job(1, "a.txt", "x")]);
        older.run_id = "run_old".into();
        older.updated_ms = 1;
        save(&root, &mut older).unwrap();

        let mut newer = state_with(vec![append_job(1, "a.txt", "x")]);
        newer.run_id = "run_new".into();
        newer.updated_ms = 2;
        save(&root, &mut newer).unwrap();

        let mut other = state_with(vec![append_job(1, "a.txt", "x")]);
        other.run_id = "run_other".into();
        other.session_id = Some("s2".into());
        other.updated_ms = 3;
        save(&root, &mut other).unwrap();

        let found = newest_unfinished(&root, Some("s1")).expect("a run to resume");
        assert_eq!(found.run_id, "run_new", "newest first, and only this session's");
        assert!(newest_unfinished(&root, Some("s3")).is_none());
        assert!(newest_unfinished(&root, None).is_none(), "a session-less run is nobody's");
    }

    /// A run that hit the turn's ceiling is written `Stopped`, and that is the
    /// run a resume is for. Looked up by `status == Running` it was invisible:
    /// the report promised the run could be resumed and the resume could not
    /// find it.
    #[test]
    fn a_stopped_run_is_found_by_the_resume_lookup() {
        let root = temp_root("stopped");
        let mut stopped = state_with(vec![append_job(1, "a.txt", "x")]);
        stopped.run_id = "run_stopped".into();
        stopped.status = RunStatus::Stopped;
        stopped.updated_ms = 5;
        save(&root, &mut stopped).unwrap();

        let found = newest_unfinished(&root, Some("s1")).expect("the stopped run is the resume");
        assert_eq!(found.run_id, "run_stopped");
        assert!(found.is_resumable());
    }

    /// A cancelled run is the user's decision, and a finished one has nothing
    /// left to do: neither is offered to a resume.
    #[test]
    fn a_cancelled_or_finished_run_is_not_offered_to_a_resume() {
        let root = temp_root("not-resumable");
        let mut cancelled = state_with(vec![append_job(1, "a.txt", "x")]);
        cancelled.run_id = "run_cancelled".into();
        cancelled.status = RunStatus::Cancelled;
        save(&root, &mut cancelled).unwrap();
        let mut finished = state_with(vec![append_job(1, "a.txt", "x")]);
        finished.run_id = "run_finished".into();
        finished.status = RunStatus::Done;
        save(&root, &mut finished).unwrap();

        assert!(newest_unfinished(&root, Some("s1")).is_none());
    }

    /// A stopped run is unfinished, so pruning keeps it however old it is.
    /// Deleting it would throw away the work the ceiling left behind, which is
    /// the only work a resume has.
    #[test]
    fn pruning_keeps_a_stopped_run() {
        let root = temp_root("prune-stopped");
        let mut stopped = state_with(vec![append_job(1, "a.txt", "x")]);
        stopped.run_id = "run_stopped".into();
        stopped.status = RunStatus::Stopped;
        stopped.updated_ms = 0;
        save(&root, &mut stopped).unwrap();
        for index in 1..5 {
            let mut state = state_with(Vec::new());
            state.run_id = format!("run_done_{index}");
            state.updated_ms = index;
            state.status = RunStatus::Done;
            save(&root, &mut state).unwrap();
        }

        prune(&root, 2);
        let left: Vec<String> = list(&root).into_iter().map(|state| state.run_id).collect();
        assert!(left.contains(&"run_stopped".to_string()), "kept: {left:?}");
        assert_eq!(left.len(), 3, "two finished runs plus the stopped one");
    }

    /// Pruning drops the oldest *finished* runs and keeps every unfinished one,
    /// however old: an unfinished run is the only thing a resume exists for.
    #[test]
    fn pruning_keeps_the_newest_and_every_unfinished_run() {
        let root = temp_root("prune");
        for index in 0..6 {
            let mut state = state_with(Vec::new());
            state.run_id = format!("run_{index}");
            state.updated_ms = index;
            state.status = if index == 0 { RunStatus::Running } else { RunStatus::Done };
            save(&root, &mut state).unwrap();
        }
        prune(&root, 2);

        let left: Vec<String> = list(&root).into_iter().map(|state| state.run_id).collect();
        assert_eq!(left, vec!["run_0", "run_4", "run_5"], "oldest finished run went; run_0 stayed");
    }

    /// The projection is the plan, and nothing is invented: a job carries the
    /// call it would make, which is what a resume matches on.
    #[test]
    fn a_job_is_the_step_it_came_from() {
        let plan = plan_of(vec![append_step(3, "a.txt", "reviewed")]);
        let mut state = RunState::begin("run_z", None, "hi");
        state.project(&plan);
        assert_eq!(state.jobs.len(), 1);
        assert_eq!(state.jobs[0].number, 3);
        assert_eq!(state.jobs[0].status, StepStatus::Pending);
        assert_eq!(
            state.jobs[0].signature,
            crate::orchestrator::call_signature(
                "append_line",
                &json!({"path": "a.txt", "line": "reviewed"})
            )
        );
        assert_eq!(state.goal, "append to every file");
    }

    /// The per-job metrics in the log: attempts, the kind of failure, and how
    /// long the job took. "First-try pass" is `done && attempts == 1` and is
    /// not written a second time; the rest are asserted here rather than
    /// described, because a line a log cannot be counted by is a line nobody
    /// reads.
    #[test]
    fn a_job_event_carries_its_cost() {
        let root = temp_root("job-cost");
        let mut step = append_step(1, "a.txt", "reviewed");
        step.status = StepStatus::Failed;
        step.error = Some("a.txt is outside this run's scope".into());
        assert_eq!(error_kind(&step), Some("out_of_scope"));

        append_event(
            &root,
            "run_test",
            &Event::JobFinished {
                number: 1,
                tool: Some("append_line".into()),
                status: step.status,
                verification: None,
                attempts: 3,
                error_kind: error_kind(&step).map(str::to_string),
                ms: 4210,
            },
        )
        .unwrap();
        let line = std::fs::read_to_string(events_path(&root, "run_test")).unwrap();
        let event: serde_json::Value = serde_json::from_str(line.trim()).unwrap();
        assert_eq!(event["kind"], json!("job_finished"));
        assert_eq!(event["attempts"], json!(3));
        assert_eq!(event["error_kind"], json!("out_of_scope"));
        assert_eq!(event["ms"], json!(4210));
    }

    /// Every failure the run can name has a kind, and the fallback is a
    /// `tool_error` rather than a guess. A failure with no category would be a
    /// failure a log cannot count.
    #[test]
    fn a_failure_is_classified_by_what_went_wrong() {
        let cases = [
            ("Unknown tool: frobnicate", "unknown_tool"),
            ("../secret.txt is outside the workspace", "out_of_scope"),
            ("The user did not approve this call, so it did not run.", "denied"),
            ("the request timed out after 900s", "timeout"),
            ("missing.txt: no such file or directory", "missing_input"),
            ("the tool returned 3 instead of 4", "tool_error"),
        ];
        for (error, wanted) in cases {
            let mut step = append_step(1, "a.txt", "reviewed");
            step.status = StepStatus::Failed;
            step.error = Some(error.into());
            assert_eq!(error_kind(&step), Some(wanted), "{error}");
        }

        // A check that ran and disagreed is its own kind, read from the step's
        // acceptance check rather than from the wording of the evidence.
        let mut step = append_step(1, "a.txt", "reviewed");
        step.status = StepStatus::Failed;
        step.error = Some("a.txt does not end with reviewed".into());
        step.acceptance = Some(Acceptance::FileEndsWith {
            path: "a.txt".into(),
            value: "reviewed".into(),
        });
        assert_eq!(error_kind(&step), Some("check_failed"));

        // A step that did not fail has no kind at all.
        let ok = append_step(2, "b.txt", "reviewed");
        assert_eq!(error_kind(&ok), None);
    }

    /// A step whose check is derivable is recorded as such, so a reader of the
    /// state file can tell a verified job from a believed one.
    #[test]
    fn a_derived_check_is_named_in_the_job() {
        let mut step = append_step(1, "a.txt", "reviewed");
        step.acceptance = Some(Acceptance::FileEndsWith {
            path: "a.txt".into(),
            value: "reviewed".into(),
        });
        step.verification = Some("l1".into());
        let job = Job::of(&step, None);
        assert_eq!(job.verification.as_deref(), Some("l1"));
        assert!(job.is_done() == false, "pending work is not done work");
    }

    /// A stopped run is the one a resume is for. Left out of `is_resumable`,
    /// the only status that asks to be continued could not be.
    #[test]
    fn a_stopped_run_is_resumable_and_a_cancelled_one_is_not() {
        let mut state = state_with(vec![append_job(1, "a.txt", "reviewed")]);
        state.status = RunStatus::Stopped;
        assert!(state.is_resumable());
        state.status = RunStatus::Cancelled;
        assert!(!state.is_resumable(), "a cancelled run is the user's decision");
        state.status = RunStatus::Done;
        assert!(!state.is_resumable(), "there is nothing left to do");
    }

    /// A job records the task it served, by description, so a resumed turn -
    /// which re-plans and renumbers - can still say which task was finished.
    #[test]
    fn a_job_remembers_the_task_it_served() {
        let branch = |number: usize, goal: &str| PlanStep {
            number,
            description: goal.into(),
            kind: jynuu_protocol::NodeKind::Branch,
            ..PlanStep::default()
        };
        let mut first = append_step(2, "a.txt", "reviewed");
        first.parent = Some(1);
        first.status = StepStatus::Done;
        let mut second = append_step(4, "b.txt", "reviewed");
        second.parent = Some(3);
        second.status = StepStatus::Pending;
        let mut plan = plan_of(vec![
            branch(1, "task one"),
            first,
            branch(3, "task two"),
            second,
            PlanStep { number: 5, description: "Answer".into(), ..PlanStep::default() },
        ]);
        plan.renumber();

        let mut state = RunState::begin("run_tasks", None, "append to both");
        state.project(&plan);

        assert_eq!(state.jobs.len(), 2, "the tasks themselves are not jobs");
        assert_eq!(state.jobs[0].task.as_deref(), Some("task one"));
        assert_eq!(state.jobs[1].task.as_deref(), Some("task two"));
        assert_eq!(
            state.finished_tasks(),
            vec!["task one".to_string()],
            "only the finished task is finished"
        );
    }
}
