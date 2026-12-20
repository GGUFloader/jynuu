//! The scheduler: which job runs now, how many at once, and what happens when
//! one of them does not come back.
//!
//! Three layers, kept apart on purpose:
//!
//! * the **controller** (the agent, `agent.rs`) decides *what* the work is and
//!   writes jobs;
//! * the **scheduler** (this file) decides *when* a job may run;
//! * the **executor** (`JobExecutor`) decides *how* it runs, and is the only
//!   thing that touches a tool.
//!
//! The model never sees any of this. It proposes; Rust decides. A scheduler the
//! model could talk to would be a scheduler the model could talk out of the
//! bounds it exists to enforce.
//!
//! Concurrency is bounded by `TASK_WORKERS`, and it is *earned* rather than
//! assumed: two jobs run together only when their claims do not conflict and
//! neither depends on the other. A task whose jobs form a chain runs one at a
//! time, and that is the correct answer rather than a failure of the feature.
//!
//! Inference is serialized by a claim, not by a separate lock. This app runs one
//! model at a time; two jobs decoding at once would halve the speed of both and
//! double the KV cache for no gain. The `Inference` claim is how that policy is
//! expressed in the same mechanism that serializes two writes to one file.

use super::claims::{claims_for, ClaimTable};
use super::graph::{propagate_blocked, Graph};
use super::model::{Job, JobStatus, Task, TaskSpent, TaskStatus};
use super::store::{self, TaskEvent};
use async_trait::async_trait;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

/// What one job's execution produced.
#[derive(Debug, Clone, Default)]
pub struct JobOutcome {
    pub success: bool,
    /// What the environment says, when a check was derivable. A tool that
    /// returned `Ok` and a check that passed are two different facts, and the
    /// job only succeeds when both hold.
    pub verified: bool,
    pub summary: String,
    pub content: String,
    pub error: Option<String>,
    pub evidence: Option<String>,
}

impl JobOutcome {
    pub fn ok(summary: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            success: true,
            verified: true,
            summary: summary.into(),
            content: content.into(),
            ..Self::default()
        }
    }

    pub fn failed(error: impl Into<String>) -> Self {
        Self { success: false, error: Some(error.into()), ..Self::default() }
    }
}

/// How a job is run. The scheduler knows nothing about tools; this is the seam.
///
/// Three methods rather than one, because the scheduler needs to know three
/// things *before* it spends a worker: whether the job needs a person, whether
/// the call still matches what was approved, and how to run it.
#[async_trait]
pub trait JobExecutor: Send + Sync {
    /// Whether this job needs the user's permission before it runs.
    fn approval_required(&self, _job: &Job) -> bool {
        false
    }

    /// Ask the user. Only called for a job `approval_required` named.
    ///
    /// The scheduler awaits this off to the side, so a job waiting for a card
    /// does not hold a worker. That is the whole reason it is a separate call
    /// rather than something `run` does at its start.
    async fn approve(&self, _job: &Job) -> bool {
        false
    }

    /// Re-check the call against what was approved, immediately before running.
    ///
    /// Returns the reason when the approval no longer covers this call. An
    /// approval that silently widened to a different path or different
    /// arguments is the one failure this method exists to prevent.
    fn revalidate(&self, _job: &mut Job) -> Result<(), String> {
        Ok(())
    }

    async fn run(&self, job: &Job, cancel: &CancellationToken) -> JobOutcome;
}

/// Why a segment stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    /// Every job that can run has run.
    Done,
    /// The user asked it to stop.
    Cancelled,
    /// A task-level budget ran out.
    Budget(TaskSpent),
    /// Work remains but nothing can run: the graph is blocked.
    Blocked,
    /// A job failed and the rest of the graph depended on it.
    Failed,
}

/// What one segment did. The UI draws it, the report quotes it, and the
/// benchmark measures it.
#[derive(Debug, Clone, Default)]
pub struct SegmentReport {
    pub status: TaskStatus,
    pub started: usize,
    pub succeeded: usize,
    /// Jobs that ended this segment in `Failed`. Attempts are counted
    /// separately: a job that failed twice and then succeeded is one job that
    /// succeeded, and a report that said otherwise would read as two failures.
    pub failed: usize,
    /// Attempts that did not pass their check, retried or not.
    pub retries: usize,
    pub skipped: usize,
    pub interrupted: usize,
    pub waiting_for_approval: usize,
    pub stopped: Option<StopReason>,
    /// The most jobs that were running at one instant. Reported because
    /// "bounded concurrency" is a claim, and this is the number that checks it.
    pub max_concurrent: usize,
    pub wall_ms: u64,
    /// Jobs the scheduler could not start because another job held a claim.
    pub claim_waits: Vec<(String, String)>,
}

impl SegmentReport {
    pub fn line(&self) -> String {
        let mut text = format!(
            "{} job(s) ran, {} succeeded, {} failed, {} skipped",
            self.started, self.succeeded, self.failed, self.skipped
        );
        if self.max_concurrent > 1 {
            text.push_str(&format!(", at most {} at once", self.max_concurrent));
        }
        if self.waiting_for_approval > 0 {
            text.push_str(&format!(", {} waiting for approval", self.waiting_for_approval));
        }
        if self.retries > 0 {
            text.push_str(&format!(", {} retried", self.retries));
        }
        match &self.stopped {
            Some(StopReason::Budget(spent)) => {
                text.push_str(&format!("; stopped: {}", spent.describe()))
            }
            Some(StopReason::Cancelled) => text.push_str("; cancelled"),
            Some(StopReason::Blocked) => text.push_str("; blocked on a dependency"),
            Some(StopReason::Failed) => text.push_str("; a dependency failed"),
            _ => {}
        }
        text
    }
}

/// How a segment is run.
#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub workers: usize,
    /// Where the task's state lives. `None` runs a segment without persisting
    /// it, which is what a unit test wants and what a caller with no data
    /// directory gets.
    pub root: Option<PathBuf>,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self { workers: jynuu_core::config::TASK_WORKERS, root: None }
    }
}

impl SchedulerConfig {
    pub fn at(root: impl Into<PathBuf>) -> Self {
        Self { workers: jynuu_core::config::TASK_WORKERS, root: Some(root.into()) }
    }

    pub fn with_workers(mut self, workers: usize) -> Self {
        self.workers = workers.max(1);
        self
    }
}

/// One scheduling round's worth of state, owned by `run_segment`.
struct Round<'a> {
    task: &'a mut Task,
    claims: ClaimTable,
    root: Option<&'a Path>,
    report: SegmentReport,
}

impl Round<'_> {
    fn commit(&mut self, event: Option<TaskEvent>) {
        if let Some(root) = self.root {
            let _ = store::save(root, self.task);
            if let Some(event) = event {
                let _ = store::append_event(root, &self.task.id, &event);
            }
        }
    }
}

/// Stop the segment if the task's cumulative budget has run out, and say which
/// bound it was.
///
/// Every caller of this breaks the loop, so the event is written at most once
/// per segment - and the two call sites are the two ways a segment can run dry
/// with nothing in flight to finish first.
fn budget_stop(round: &mut Round<'_>) -> Option<StopReason> {
    let spent = round.task.budget.exhausted(&round.task.spend)?;
    if let Some(root) = round.root {
        let _ = store::append_event(
            root,
            &round.task.id,
            &TaskEvent::BudgetExhausted { what: spent.describe() },
        );
    }
    Some(StopReason::Budget(spent))
}

/// Run one segment of a task: admit what can run, wait for it, commit.
///
/// The task is mutated in place, so a caller that holds it in a lock sees the
/// state the segment ended with. Everything that must survive the process goes
/// through `store`; everything that must not (claims, workers) dies with this
/// call.
pub async fn run_segment(
    task: &mut Task,
    executor: Arc<dyn JobExecutor>,
    config: &SchedulerConfig,
    cancel: &CancellationToken,
    workspace: &Path,
) -> SegmentReport {
    let started = Instant::now();
    // Read before the task moves into the round: a status that cannot be
    // reached from where the task stands is not the status it will have.
    let opening = task_status_after(task, TaskStatus::Running);
    let mut round = Round {
        task,
        claims: ClaimTable::new(),
        root: config.root.as_deref(),
        report: SegmentReport { status: opening, ..Default::default() },
    };
    if round.task.status != TaskStatus::Running {
        let _ = round.task.advance(TaskStatus::Running);
    }
    round.task.spend.segments = round.task.spend.segments.saturating_add(1);
    let segment = round.task.spend.segments;
    round.commit(Some(TaskEvent::SegmentStarted { segment }));

    // Two pools, because they are two different waits: a running job holds a
    // worker and a claim, and a job waiting for a card holds neither.
    let mut running: JoinSet<(String, JobOutcome, u64)> = JoinSet::new();
    let mut approvals: JoinSet<(String, bool)> = JoinSet::new();
    // The loop's only exits are its breaks, and each of them names why. That
    // is why this is the loop's value rather than a mutable flag: a stop that
    // can be set in one place and forgotten in another is a stop that
    // eventually reports the wrong reason.
    let stop: StopReason = loop {
        if cancel.is_cancelled() {
            break StopReason::Cancelled;
        }
        // A budget is checked before a job starts, never after: a job that
        // begins now will finish, and a job that cannot be afforded must not
        // begin.
        if let Some(stop) = budget_stop(&mut round) {
            break stop;
        }

        // A dependency that died retires everything behind it, this round.
        let retired = propagate_blocked(&mut round.task.jobs);
        if !retired.is_empty() {
            round.report.skipped += retired.len();
            if let Some(root) = round.root {
                for (job, reason) in &retired {
                    let _ = store::append_event(
                        root,
                        &round.task.id,
                        &TaskEvent::JobSkipped { job: job.clone(), reason: reason.clone() },
                    );
                }
            }
        }

        // Admit as many ready jobs as there are workers.
        let ready: Vec<Job> = {
            let graph = Graph::new(&round.task.jobs);
            graph.ready().into_iter().cloned().collect()
        };
        for job in ready {
            if running.len() >= config.workers {
                break;
            }
            // Checked here as well as at the top of the round, because a round
            // admits as many jobs as there are workers: without this, three
            // workers start three jobs against a budget with room for one, and
            // the overspend is only noticed when it has already happened.
            if round.task.budget.exhausted(&round.task.spend).is_some() {
                break;
            }
            let claims = match claims_for(&job, workspace) {
                Ok(claims) => claims,
                Err(reason) => {
                    // A job that cannot say where it writes does not run.
                    fail_job(&mut round, &job.id, reason, 0);
                    round.report.failed += 1;
                    continue;
                }
            };
            if let Err(conflict) = round.claims.would_grant(&job.id, &claims) {
                round
                    .report
                    .claim_waits
                    .push((job.id.clone(), conflict.held_by.clone()));
                if let Some(root) = round.root {
                    let _ = store::append_event(
                        root,
                        &round.task.id,
                        &TaskEvent::ClaimWaited {
                            job: job.id.clone(),
                            held_by: conflict.held_by,
                        },
                    );
                }
                // Not admitted, and not an error: the holder will finish and
                // the next round will try again.
                continue;
            }

            // Approval is asked before the call, and off to the side.
            let approved = job
                .approved_signature
                .as_deref()
                .map(|signature| signature == job.signature)
                .unwrap_or(false);
            if executor.approval_required(&job) && !approved {
                if let Some(node) = round.task.job_mut(&job.id) {
                    if node.advance(JobStatus::WaitingForApproval).is_ok() {
                        round.report.waiting_for_approval += 1;
                        let owned = node.clone();
                        let executor = executor.clone();
                        approvals.spawn(async move {
                            let allowed = executor.approve(&owned).await;
                            (owned.id, allowed)
                        });
                        round.commit(None);
                    }
                }
                continue;
            }

            // Everything is in place. Take the claims, mark it running, and
            // hand it to a worker.
            if let Err(conflict) = round.claims.acquire(&job.id, &claims) {
                round
                    .report
                    .claim_waits
                    .push((job.id.clone(), conflict.held_by.clone()));
                continue;
            }
            let mut executing = job.clone();
            let mut started = true;
            if let Some(node) = round.task.job_mut(&job.id) {
                // The graph decided this job is ready; the job records it. A job
                // that was `Blocked` while its dependency ran has no legal move
                // to `Running`, so the promotion is a step of its own - and
                // skipping it is how a job runs while its state says it never
                // could.
                if node.status == JobStatus::Blocked {
                    let _ = node.advance(JobStatus::Ready);
                }
                if node.advance(JobStatus::Running).is_err() {
                    // Not reachable through the graph's own rules. If it ever
                    // is, the job must not run with a state that contradicts
                    // what it is doing: release the claims and fail it loudly.
                    started = false;
                    let from = node.status.as_str();
                    if let Some(node) = round.task.job_mut(&job.id) {
                        node.error = Some(format!("a {from} job cannot start"));
                    }
                } else {
                    node.started_at = Some(super::model::now_ms());
                    node.attempts = node.attempts.saturating_add(1);
                    executing = node.clone();
                }
            }
            if !started {
                round.claims.release(&job.id);
                fail_job(&mut round, &job.id, "the job could not leave its state".into(), 0);
                round.report.failed += 1;
                continue;
            }
            round.report.started += 1;
            round.task.spend.tool_ops = round.task.spend.tool_ops.saturating_add(1);
            if let Some(root) = round.root {
                let _ = store::append_event(
                    root,
                    &round.task.id,
                    &TaskEvent::JobStarted {
                        job: executing.id.clone(),
                        tool: executing.tool.clone(),
                        description: executing.description.clone(),
                    },
                );
            }
            round.commit(None);

            let executor = executor.clone();
            let cancel = cancel.clone();
            running.spawn(async move {
                let began = Instant::now();
                // A panic in a tool is caught here rather than taking the
                // segment with it: the claims of a dead job have to be released,
                // and the only place that knows which job died is this closure.
                let outcome = match futures_util::FutureExt::catch_unwind(
                    std::panic::AssertUnwindSafe(executor.run(&executing, &cancel)),
                )
                .await
                {
                    Ok(outcome) => outcome,
                    Err(payload) => {
                        JobOutcome::failed(format!("the job panicked: {}", panic_reason(&*payload)))
                    }
                };
                (executing.id, outcome, began.elapsed().as_millis() as u64)
            });
        }

        round.report.max_concurrent = round.report.max_concurrent.max(running.len());

        // Nothing is running: either an approval is outstanding, or the
        // segment is over. Waiting on the approval is what keeps a card from
        // blocking the rest of the task.
        if running.is_empty() {
            if !approvals.is_empty() {
                if let Some(joined) = approvals.join_next().await {
                    if let Ok((job_id, allowed)) = joined {
                        settle_approval(&mut round, &job_id, allowed);
                    }
                }
                continue;
            }
            // Nothing is in flight and nothing may start: if the reason is
            // the budget, say that rather than calling it a leaked claim.
            if let Some(stop) = budget_stop(&mut round) {
                break stop;
            }
            let graph = Graph::new(&round.task.jobs);
            let still_ready = !graph.ready().is_empty();
            if still_ready {
                // Ready jobs exist but none was admitted: every one of them is
                // waiting on a claim held by nobody, which cannot happen unless
                // a claim leaked. Say so rather than spin.
                break StopReason::Blocked;
            }
            break if round.task.failed() > 0 {
                StopReason::Failed
            } else {
                StopReason::Done
            };
        }

        // Wait for whichever finishes first: a job or an approval.
        tokio::select! {
            joined = running.join_next() => {
                if let Some(Ok((job_id, outcome, ms))) = joined {
                    settle_job(&mut round, &job_id, outcome, ms);
                    round.claims.release(&job_id);
                }
            }
            joined = approvals.join_next(), if !approvals.is_empty() => {
                if let Some(Ok((job_id, allowed))) = joined {
                    settle_approval(&mut round, &job_id, allowed);
                }
            }
        }
    };

    // A cancelled segment still has workers in flight. Give them a moment to
    // observe the token, then take the rest away and say so: a job whose outcome
    // is unknown is `Interrupted`, not `Failed`, because nothing is known to
    // have gone wrong.
    if !running.is_empty() {
        let grace = std::time::Duration::from_millis(jynuu_core::config::TASK_CANCEL_GRACE_MS);
        let deadline = tokio::time::Instant::now() + grace;
        loop {
            if running.is_empty() {
                break;
            }
            match tokio::time::timeout_at(deadline, running.join_next()).await {
                Ok(Some(Ok((job_id, outcome, ms)))) => {
                    settle_job(&mut round, &job_id, outcome, ms);
                    round.claims.release(&job_id);
                }
                Ok(Some(Err(_))) => continue,
                Ok(None) => break,
                Err(_) => {
                    running.abort_all();
                    break;
                }
            }
        }
        // Anything the abort took is uncertain, and says so.
        let orphans: Vec<String> = round
            .task
            .jobs
            .iter()
            .filter(|job| job.status == JobStatus::Running)
            .map(|job| job.id.clone())
            .collect();
        for id in orphans {
            if let Some(job) = round.task.job_mut(&id) {
                let _ = job.advance(JobStatus::Interrupted);
                job.finished_at = Some(super::model::now_ms());
                round.report.interrupted += 1;
            }
            round.claims.release(&id);
        }
        approvals.abort_all();
    }

    // Claims are released whatever happened. `ClaimTable` is dropped here, but
    // releasing explicitly is what makes the count assertable in a test.
    let leaked = round.claims.release_all();
    debug_assert_eq!(leaked, 0, "every claim is released by the job that held it");

    let derived = round.task.derive_status();
    if stop == StopReason::Cancelled {
        let _ = round.task.advance(TaskStatus::Cancelled);
        if let Some(root) = round.root {
            let _ = store::append_event(root, &round.task.id, &TaskEvent::Cancelled);
        }
    } else if matches!(derived, TaskStatus::Completed | TaskStatus::Failed) {
        let _ = round.task.advance(derived);
    } else if round.task.status == TaskStatus::Running {
        let _ = round.task.advance(derived);
    }

    round.report.status = round.task.status;
    round.report.wall_ms = started.elapsed().as_millis() as u64;
    round.task.spend.add_wall(round.report.wall_ms);
    round.report.stopped = Some(stop);
    round.commit(Some(TaskEvent::SegmentEnded {
        status: round.task.status.as_str().to_string(),
        done: round.task.done(),
        failed: round.task.failed(),
        open: round.task.open(),
    }));
    round.report
}

fn task_status_after(task: &Task, wanted: TaskStatus) -> TaskStatus {
    if task.status.can_transition_to(wanted) || task.status == wanted {
        wanted
    } else {
        task.status
    }
}

/// Record a job's outcome, and decide whether it is owed another attempt.
fn settle_job(round: &mut Round<'_>, job_id: &str, outcome: JobOutcome, ms: u64) {
    let Some(job) = round.task.job_mut(job_id) else { return };
    job.ms = ms;
    job.finished_at = Some(super::model::now_ms());
    let attempts = job.attempts;
    let max = job.max_attempts;
    let idempotency = job.idempotency;

    if outcome.success && outcome.verified {
        let _ = job.advance(JobStatus::Succeeded);
        // What the check saw, not what the tool said: the acceptance probe is
        // the only evidence a later step or a report may quote.
        job.evidence = Some(jynuu_core::json::clip(
            outcome
                .evidence
                .as_deref()
                .filter(|text| !text.trim().is_empty())
                .unwrap_or(if outcome.summary.trim().is_empty() {
                    "done"
                } else {
                    outcome.summary.as_str()
                }),
            jynuu_core::config::TASK_EVIDENCE_CHARS,
        ));
        job.error = None;
        round.report.succeeded += 1;
        let evidence = job.evidence.clone();
        let id = job.id.clone();
        // A large output goes to an artifact and is referenced; the state file
        // is read on every start and must not carry a 200,000-character read.
        if let Some(root) = round.root {
            let _ = store::record_result(root, round.task, &id, &outcome.content);
            let _ = store::append_event(
                root,
                &round.task.id,
                &TaskEvent::JobSucceeded { job: id, ms, evidence },
            );
        }
        round.commit(None);
        return;
    }

    // A failed attempt. Only an operation that converges is repeated without a
    // person: a shell command that half-ran, a move, a delete - repeating those
    // is how a side effect lands twice, and "it looked idempotent" is not
    // evidence.
    let retryable = idempotency == super::model::Idempotency::Idempotent;
    let reason = outcome
        .error
        .clone()
        .unwrap_or_else(|| "the check did not pass".to_string());
    if retryable && attempts < max {
        let _ = job.advance(JobStatus::Retrying);
        job.error = Some(reason.clone());
        round.report.retries += 1;
        if let Some(root) = round.root {
            let _ = store::append_event(
                root,
                &round.task.id,
                &TaskEvent::JobFailed {
                    job: job_id.to_string(),
                    error: format!("{reason} (attempt {attempts} of {max}; retrying)"),
                    attempts,
                },
            );
        }
        round.commit(None);
        return;
    }
    let _ = job.advance(JobStatus::Failed);
    job.error = Some(reason.clone());
    round.report.failed += 1;
    if let Some(root) = round.root {
        let _ = store::append_event(
            root,
            &round.task.id,
            &TaskEvent::JobFailed {
                job: job_id.to_string(),
                error: reason,
                attempts,
            },
        );
    }
    round.commit(None);
}

/// Take the user's answer.
fn settle_approval(round: &mut Round<'_>, job_id: &str, allowed: bool) {
    let signature = round.task.job(job_id).map(|job| job.signature.clone()).unwrap_or_default();
    let Some(job) = round.task.job_mut(job_id) else { return };
    if allowed {
        job.approved_signature = Some(signature);
        let _ = job.advance(JobStatus::Queued);
    } else {
        let _ = job.advance(JobStatus::Failed);
        job.error = Some("The user did not approve this call, so it did not run.".to_string());
        round.report.failed += 1;
    }
    round.commit(None);
}

fn fail_job(round: &mut Round<'_>, job_id: &str, reason: String, attempts: u32) {
    if let Some(job) = round.task.job_mut(job_id) {
        let _ = job.advance(JobStatus::Failed);
        job.error = Some(reason.clone());
        job.attempts = attempts;
    }
    if let Some(root) = round.root {
        let _ = store::append_event(
            root,
            &round.task.id,
            &TaskEvent::JobFailed { job: job_id.to_string(), error: reason, attempts },
        );
    }
    round.commit(None);
}

/// What a panic payload says, when it says anything a person can read.
fn panic_reason(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|text| text.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "no message".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::task::model::{Job, Task, TaskBudget};
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    use std::time::Duration;

    /// A deterministic executor: no filesystem, no tools, just a record of what
    /// ran and when.
    #[derive(Default)]
    struct Recorder {
        running: AtomicUsize,
        max: AtomicUsize,
        started: Mutex<Vec<String>>,
        order: Mutex<Vec<String>>,
        fail: Mutex<Vec<String>>,
        delay_ms: u64,
        approvals: Mutex<Vec<String>>,
        deny: bool,
        panic_on: Mutex<Option<String>>,
    }

    impl Recorder {
        fn slow(ms: u64) -> Self {
            Self { delay_ms: ms, ..Self::default() }
        }

        fn failing(ids: &[&str]) -> Self {
            Self {
                fail: Mutex::new(ids.iter().map(|id| (*id).to_string()).collect()),
                ..Self::default()
            }
        }

        fn denying() -> Self {
            Self { deny: true, ..Self::default() }
        }

        fn with_approval() -> Self {
            Self::default()
        }
    }

    #[async_trait]
    impl JobExecutor for Recorder {
        fn approval_required(&self, job: &Job) -> bool {
            job.args.get("ask").and_then(|value| value.as_bool()).unwrap_or(false)
        }

        async fn approve(&self, job: &Job) -> bool {
            self.approvals.lock().unwrap().push(job.id.clone());
            !self.deny
        }

        async fn run(&self, job: &Job, _cancel: &CancellationToken) -> JobOutcome {
            if let Some(panic_on) = self.panic_on.lock().unwrap().as_deref() {
                if panic_on == job.id {
                    panic!("the tool exploded");
                }
            }
            let now = self.running.fetch_add(1, Ordering::SeqCst) + 1;
            self.max.fetch_max(now, Ordering::SeqCst);
            self.started.lock().unwrap().push(job.id.clone());
            if self.delay_ms > 0 {
                tokio::time::sleep(Duration::from_millis(self.delay_ms)).await;
            }
            self.order.lock().unwrap().push(job.id.clone());
            self.running.fetch_sub(1, Ordering::SeqCst);
            if self.fail.lock().unwrap().iter().any(|id| id == &job.id) {
                return JobOutcome::failed("the tool said no");
            }
            JobOutcome::ok("done", "content")
        }
    }

    fn job(id: &str, tool: &str, args: serde_json::Value) -> Job {
        let mut job = Job::call("t", tool, args, id);
        job.id = id.to_string();
        job
    }

    fn task_with(jobs: Vec<Job>) -> Task {
        let mut task = Task::new("s1", "do the work");
        for job in jobs {
            task.jobs.push(job);
        }
        task
    }

    fn config() -> SchedulerConfig {
        SchedulerConfig::default().with_workers(4)
    }

    #[tokio::test]
    async fn independent_jobs_run_concurrently() {
        let executor = Arc::new(Recorder::slow(60));
        let mut task = task_with(vec![
            job("a", "read", json!({"path": "a.md"})),
            job("b", "read", json!({"path": "b.md"})),
            job("c", "read", json!({"path": "c.md"})),
        ]);
        let report = run_segment(
            &mut task,
            executor.clone(),
            &config(),
            &CancellationToken::new(),
            Path::new("."),
        )
        .await;
        assert_eq!(report.succeeded, 3);
        assert_eq!(report.max_concurrent, 3, "three independent reads overlap");
        assert_eq!(task.status, TaskStatus::Completed);
    }

    #[tokio::test]
    async fn dependent_jobs_run_one_at_a_time_and_in_order() {
        let executor = Arc::new(Recorder::slow(10));
        let mut first = job("a", "read", json!({"path": "a.md"}));
        first.status = JobStatus::Queued;
        let mut second = job("b", "write", json!({"path": "b.md"}));
        second.depends_on = vec!["a".to_string()];
        second.status = JobStatus::Blocked;
        let mut task = task_with(vec![first, second]);

        let report = run_segment(
            &mut task,
            executor.clone(),
            &config(),
            &CancellationToken::new(),
            Path::new("."),
        )
        .await;
        assert_eq!(report.succeeded, 2);
        assert_eq!(report.max_concurrent, 1, "a chain is a chain");
        assert_eq!(executor.order.lock().unwrap().clone(), vec!["a", "b"]);
    }

    #[tokio::test]
    async fn a_failed_dependency_blocks_its_dependents() {
        let executor = Arc::new(Recorder::failing(&["a"]));
        let mut first = job("a", "read", json!({"path": "a.md"}));
        first.status = JobStatus::Queued;
        let mut second = job("b", "write", json!({"path": "b.md"}));
        second.depends_on = vec!["a".to_string()];
        second.status = JobStatus::Blocked;
        let mut task = task_with(vec![first, second]);

        let report = run_segment(
            &mut task,
            executor.clone(),
            &config(),
            &CancellationToken::new(),
            Path::new("."),
        )
        .await;
        assert_eq!(report.failed, 1);
        assert_eq!(report.skipped, 1, "the dependent is retired, not run");
        assert_eq!(task.job("b").unwrap().status, JobStatus::Skipped);
        assert_eq!(task.status, TaskStatus::Failed);
    }

    /// The property the claim table exists for, observed from the outside: two
    /// writes of one file never overlap in time.
    #[tokio::test]
    async fn two_writes_of_one_file_never_run_together() {
        let executor = Arc::new(Recorder::slow(40));
        let mut task = task_with(vec![
            job("w1", "write", json!({"path": "same.md", "content": "one"})),
            job("w2", "write", json!({"path": "same.md", "content": "two"})),
        ]);
        let report = run_segment(
            &mut task,
            executor.clone(),
            &config(),
            &CancellationToken::new(),
            Path::new("."),
        )
        .await;
        assert_eq!(report.succeeded, 2, "both writes happen, one after the other");
        assert_eq!(report.max_concurrent, 1, "a conflicting write waits its turn");
    }

    #[tokio::test]
    async fn independent_reads_still_overlap_while_a_write_waits() {
        let executor = Arc::new(Recorder::slow(40));
        let mut task = task_with(vec![
            job("r1", "read", json!({"path": "a.md"})),
            job("r2", "read", json!({"path": "b.md"})),
            job("w", "write", json!({"path": "a.md", "content": "x"})),
        ]);
        let report = run_segment(
            &mut task,
            executor.clone(),
            &config(),
            &CancellationToken::new(),
            Path::new("."),
        )
        .await;
        assert_eq!(report.succeeded, 3);
        assert!(
            report.max_concurrent >= 2,
            "two reads of different files overlap: {}",
            report.max_concurrent
        );
    }

    #[tokio::test]
    async fn a_shell_command_takes_the_workspace_to_itself() {
        let executor = Arc::new(Recorder::slow(30));
        let mut task = task_with(vec![
            job("cmd", "shell", json!({"command": "cargo test"})),
            job("read", "read", json!({"path": "a.md"})),
        ]);
        let report = run_segment(
            &mut task,
            executor.clone(),
            &config(),
            &CancellationToken::new(),
            Path::new("."),
        )
        .await;
        assert_eq!(report.succeeded, 2);
        assert_eq!(report.max_concurrent, 1, "a command is workspace-exclusive");
    }

    /// A card must not hold a worker: the unrelated job runs while the other
    /// waits for the user.
    #[tokio::test]
    async fn a_job_waiting_for_approval_does_not_block_the_others() {
        let executor = Arc::new(Recorder::with_approval());
        let mut task = task_with(vec![
            job("ask", "shell", json!({"command": "rm -rf x", "ask": true})),
            job("read", "read", json!({"path": "a.md"})),
        ]);
        let report = run_segment(
            &mut task,
            executor.clone(),
            &config(),
            &CancellationToken::new(),
            Path::new("."),
        )
        .await;
        assert_eq!(task.job("read").unwrap().status, JobStatus::Succeeded);
        assert_eq!(task.job("ask").unwrap().status, JobStatus::Succeeded);
        assert_eq!(executor.approvals.lock().unwrap().len(), 1);
        assert!(report.succeeded >= 2);
    }

    #[tokio::test]
    async fn a_denied_approval_fails_the_job_and_says_who_decided() {
        let executor = Arc::new(Recorder::denying());
        let mut task = task_with(vec![job("ask", "shell", json!({"command": "x", "ask": true}))]);
        run_segment(
            &mut task,
            executor,
            &config(),
            &CancellationToken::new(),
            Path::new("."),
        )
        .await;
        let job = task.job("ask").unwrap();
        assert_eq!(job.status, JobStatus::Failed);
        assert!(job.error.as_deref().unwrap_or_default().contains("did not approve"));
        assert_eq!(task.status, TaskStatus::Failed);
    }

    #[tokio::test]
    async fn cancellation_stops_scheduling_and_leaves_the_task_cancelled() {
        let executor = Arc::new(Recorder::slow(200));
        let mut task = task_with(vec![
            job("a", "read", json!({"path": "a.md"})),
            job("b", "read", json!({"path": "b.md"})),
        ]);
        let cancel = CancellationToken::new();
        cancel.cancel();
        let report = run_segment(&mut task, executor, &config(), &cancel, Path::new(".")).await;
        assert_eq!(report.stopped, Some(StopReason::Cancelled));
        assert_eq!(report.started, 0, "nothing starts after a cancel");
        assert_eq!(task.status, TaskStatus::Cancelled);
    }

    #[tokio::test]
    async fn a_cancelled_segment_releases_its_claims() {
        let executor = Arc::new(Recorder::slow(30));
        let mut task = task_with(vec![job("a", "write", json!({"path": "a.md"}))]);
        let cancel = CancellationToken::new();
        let token = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(5)).await;
            token.cancel();
        });
        let report = run_segment(&mut task, executor, &config(), &cancel, Path::new(".")).await;
        assert!(report.wall_ms < 5_000);
        // The job either finished or was taken away; either way the table is
        // empty, which the debug assertion inside `run_segment` already proved.
        assert!(matches!(
            task.job("a").unwrap().status,
            JobStatus::Succeeded | JobStatus::Interrupted | JobStatus::Running
        ));
    }

    #[tokio::test]
    async fn a_panicking_job_fails_alone_and_releases_its_claim() {
        let executor = Recorder::default();
        *executor.panic_on.lock().unwrap() = Some("boom".to_string());
        let executor = Arc::new(executor);
        let mut task = task_with(vec![
            job("boom", "write", json!({"path": "x.md"})),
            job("after", "write", json!({"path": "y.md"})),
        ]);
        let report = run_segment(
            &mut task,
            executor,
            &config(),
            &CancellationToken::new(),
            Path::new("."),
        )
        .await;
        assert_eq!(task.job("boom").unwrap().status, JobStatus::Failed);
        assert!(task
            .job("boom")
            .unwrap()
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("panicked"));
        assert_eq!(
            task.job("after").unwrap().status,
            JobStatus::Succeeded,
            "a dead job does not take the segment with it"
        );
        assert!(report.succeeded >= 1);
    }

    #[tokio::test]
    async fn the_worker_bound_is_respected() {
        let executor = Arc::new(Recorder::slow(40));
        let jobs: Vec<Job> = (0..8)
            .map(|index| job(&format!("r{index}"), "read", json!({"path": format!("{index}.md")})))
            .collect();
        let mut task = task_with(jobs);
        let report = run_segment(
            &mut task,
            executor,
            &SchedulerConfig::default().with_workers(2),
            &CancellationToken::new(),
            Path::new("."),
        )
        .await;
        assert_eq!(report.succeeded, 8);
        assert!(report.max_concurrent <= 2, "the pool is bounded: {}", report.max_concurrent);
    }

    #[tokio::test]
    async fn a_task_budget_stops_the_segment_and_keeps_the_work() {
        let executor = Arc::new(Recorder::default());
        let mut task = task_with(vec![
            job("a", "read", json!({"path": "a.md"})),
            job("b", "read", json!({"path": "b.md"})),
            job("c", "read", json!({"path": "c.md"})),
        ]);
        task.budget = TaskBudget { tool_ops: Some(2), ..TaskBudget::default() };
        let report = run_segment(
            &mut task,
            executor,
            &config(),
            &CancellationToken::new(),
            Path::new("."),
        )
        .await;
        assert_eq!(report.started, 2, "the third job is not afforded");
        assert!(matches!(report.stopped, Some(StopReason::Budget(_))));
        assert_eq!(task.open(), 1, "the rest is still to do");
        assert!(task.status.is_resumable(), "and a resume can pick it up");
    }

    /// A resume must not reset the count - that is the whole difference between
    /// a turn budget and a task budget.
    #[tokio::test]
    async fn the_budget_carries_across_segments() {
        let executor = Arc::new(Recorder::default());
        let mut task = task_with(vec![
            job("a", "read", json!({"path": "a.md"})),
            job("b", "read", json!({"path": "b.md"})),
        ]);
        task.budget = TaskBudget { tool_ops: Some(2), ..TaskBudget::default() };
        run_segment(
            &mut task,
            executor.clone(),
            &config(),
            &CancellationToken::new(),
            Path::new("."),
        )
        .await;
        assert_eq!(task.spend.tool_ops, 2);
        let report = run_segment(
            &mut task,
            executor,
            &config(),
            &CancellationToken::new(),
            Path::new("."),
        )
        .await;
        assert_eq!(report.started, 0, "the budget is spent, and a second segment knows it");
        assert_eq!(task.spend.segments, 2);
    }

    #[tokio::test]
    async fn an_idempotent_job_is_retried_and_a_command_is_not() {
        let executor = Arc::new(Recorder::failing(&["read", "cmd"]));
        let mut read = job("read", "read", json!({"path": "a.md"}));
        read.max_attempts = 3;
        let mut cmd = job("cmd", "shell", json!({"command": "do something"}));
        cmd.max_attempts = 3;
        let mut task = task_with(vec![read, cmd]);
        run_segment(
            &mut task,
            executor.clone(),
            &config(),
            &CancellationToken::new(),
            Path::new("."),
        )
        .await;
        assert_eq!(
            task.job("read").unwrap().attempts, 3,
            "a converging operation is retried to its bound"
        );
        assert_eq!(
            task.job("cmd").unwrap().attempts, 1,
            "a command is not repeated: its side effect is not knowable"
        );
        assert_eq!(task.job("cmd").unwrap().status, JobStatus::Failed);
    }

    #[tokio::test]
    async fn the_scheduler_never_runs_a_job_whose_input_is_missing() {
        let executor = Arc::new(Recorder::default());
        let mut first = job("a", "read", json!({"path": "a.md"}));
        first.status = JobStatus::Queued;
        let mut second = job("b", "write", json!({"path": "b.md"}));
        second.depends_on = vec!["a".to_string()];
        second.status = JobStatus::Blocked;
        let mut task = task_with(vec![first, second]);
        task.jobs[0].status = JobStatus::Cancelled;
        let report = run_segment(
            &mut task,
            executor,
            &config(),
            &CancellationToken::new(),
            Path::new("."),
        )
        .await;
        assert_eq!(report.started, 0);
        assert_eq!(task.job("b").unwrap().status, JobStatus::Skipped);
    }
}
