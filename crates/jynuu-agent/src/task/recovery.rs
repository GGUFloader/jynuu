//! Recovery: what a crash left behind, and what may be done about it.
//!
//! The state file says what the task believed at the moment it was last
//! written. A process that died between "started the job" and "recorded the
//! outcome" leaves a job that says `Running` with nothing running. That is not
//! a failure - nothing is known to have gone wrong - and it is not a success
//! either, because nothing is known to have been done.
//!
//! So the first thing recovery does is rename it: `Running` becomes
//! `Interrupted`. Then, and only then, it asks what the operation was, because
//! the answer decides everything:
//!
//! * **Idempotent** - queue it again. Running it twice converges, so the
//!   cheapest correct answer is the true one.
//! * **ReconcileBeforeRetry** - look. If the check the call implies now passes,
//!   the work happened and is `Succeeded`; if it plainly does not, the work did
//!   not happen and it is queued again. If nothing can be checked, it is not
//!   guessed at.
//! * **NonIdempotent** - look, and if looking cannot establish the outcome,
//!   *stop and ask*. Re-running a move, a delete or a shell command because its
//!   completion is unknown is how the same side effect lands twice.
//!
//! What is never done: marking an interrupted job `Succeeded` because the state
//! file said `Running`, or `Failed` because a worker died. Both are claims about
//! the world that nothing supports.
//!
//! There is no exactly-once here, and the module does not pretend otherwise.
//! The guarantee is narrower and honest: a durable record of what was attempted,
//! a probe before anything is repeated, and a person asked when the probe cannot
//! answer.

use super::model::{Idempotency, Job, JobStatus, Task, TaskStatus};
use super::store::{self, TaskEvent};
use std::path::Path;

/// What recovery decided about one job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// The operation is safe to repeat; the job is queued again.
    Requeued,
    /// The environment showed the work is done; the job is `Succeeded`.
    Reconciled,
    /// The environment showed the work is not done and it is safe to repeat.
    ReconciledAbsent,
    /// The outcome is unknown and repeating it is not safe. A person decides.
    NeedsUser,
    /// An approval was granted in a process that no longer exists.
    ApprovalCleared,
}

impl Action {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Requeued => "requeued",
            Self::Reconciled => "reconciled",
            Self::ReconciledAbsent => "reconciled_absent",
            Self::NeedsUser => "needs_user",
            Self::ApprovalCleared => "approval_cleared",
        }
    }
}

/// One job's recovery.
#[derive(Debug, Clone)]
pub struct Recovered {
    pub job: String,
    pub action: Action,
    pub detail: String,
}

/// What one task's recovery did.
#[derive(Debug, Clone, Default)]
pub struct RecoveryReport {
    pub task: String,
    pub jobs: Vec<Recovered>,
    pub status: Option<TaskStatus>,
}

impl RecoveryReport {
    pub fn changed(&self) -> bool {
        !self.jobs.is_empty()
    }

    /// The line the UI and the log carry. A recovery nobody is told about is a
    /// recovery the reader discovers as "the task went back to 0 of 9".
    pub fn line(&self) -> String {
        if self.jobs.is_empty() {
            return String::new();
        }
        let needs_user = self.jobs.iter().filter(|job| job.action == Action::NeedsUser).count();
        let requeued = self.jobs.iter().filter(|job| job.action == Action::Requeued).count();
        let reconciled = self
            .jobs
            .iter()
            .filter(|job| {
                matches!(job.action, Action::Reconciled | Action::ReconciledAbsent)
            })
            .count();
        let mut text = format!(
            "{} interrupted job(s): {requeued} queued again, {reconciled} reconciled against the files",
            self.jobs.len()
        );
        if needs_user > 0 {
            text.push_str(&format!(", {needs_user} need a decision"));
        }
        text
    }
}

/// How recovery asks the environment what happened.
///
/// `Some(true)` - the work is there. `Some(false)` - it plainly is not.
/// `None` - nothing deterministic can be checked, which is the common case for
/// a shell command and the reason `NeedsUser` exists.
pub type Prober<'a> = &'a dyn Fn(&Job) -> Option<bool>;

/// Reconcile one task's interrupted jobs.
///
/// Called at startup, and again when a segment is resumed after a stop. It is
/// idempotent: a second pass over an already-recovered task finds no
/// `Interrupted` job and changes nothing.
pub fn recover(task: &mut Task, prober: Prober<'_>, root: Option<&Path>) -> RecoveryReport {
    let mut report = RecoveryReport { task: task.id.clone(), ..Default::default() };

    for index in 0..task.jobs.len() {
        let (id, status, idempotency, signature) = {
            let job = &task.jobs[index];
            (job.id.clone(), job.status, job.idempotency, job.signature.clone())
        };

        // An approval granted in a dead process is not an approval for this
        // one. The card the user saw described a diff that may be stale, and
        // silently honouring it is the expansion the approval rules forbid.
        if status == JobStatus::WaitingForApproval {
            if let Some(job) = task.job_mut(&id) {
                job.approved_signature = None;
                if job.advance(JobStatus::Queued).is_ok() {
                    report.jobs.push(Recovered {
                        job: id,
                        action: Action::ApprovalCleared,
                        detail: "the approval was granted to a process that has ended; asking again"
                            .to_string(),
                    });
                }
            }
            continue;
        }

        if !matches!(status, JobStatus::Running | JobStatus::Retrying) {
            continue;
        }

        // The rename that has to happen first: no worker is behind this job.
        if let Some(job) = task.job_mut(&id) {
            let _ = job.advance(JobStatus::Interrupted);
        }
        if let Some(root) = root {
            let _ = store::append_event(
                root,
                &task.id,
                &TaskEvent::JobInterrupted { job: id.clone(), idempotency: idempotency.as_str().to_string() },
            );
        }

        let probe = if signature.is_empty() { None } else { prober(&task.jobs[index]) };
        let (action, detail, next) = decide(idempotency, probe);

        if let Some(job) = task.job_mut(&id) {
            if let Some(next) = next {
                let _ = job.advance(next);
            }
            if action == Action::Reconciled {
                job.evidence = Some("reconciled after a crash: the check already passed".to_string());
                job.error = None;
            }
            if action == Action::NeedsUser {
                job.error = Some(
                    "the process stopped while this ran, and repeating it is not safe. Decide \
                     whether to run it again."
                        .to_string(),
                );
            }
        }
        if let Some(root) = root {
            let _ = store::append_event(
                root,
                &task.id,
                &TaskEvent::JobReconciled {
                    job: id.clone(),
                    outcome: action.as_str().to_string(),
                    detail: detail.clone(),
                },
            );
        }
        report.jobs.push(Recovered { job: id, action, detail });
    }

    // A task left `Running` by a dead process is not running now. What it is
    // depends on what the jobs say, and `derive_status` is the one owner of
    // that question.
    if task.status == TaskStatus::Running {
        let derived = task.derive_status();
        let _ = task.advance(derived);
        report.status = Some(task.status);
    }
    report
}

/// The classification, in one place so a new idempotency class has one place to
/// be added rather than three.
fn decide(
    idempotency: Idempotency,
    probe: Option<bool>,
) -> (Action, String, Option<JobStatus>) {
    match (idempotency, probe) {
        // The environment is the authority when it can answer at all.
        (_, Some(true)) => (
            Action::Reconciled,
            "the check the call implies passes now, so the work is on disk".to_string(),
            Some(JobStatus::Succeeded),
        ),
        (Idempotency::Idempotent, _) => (
            Action::Requeued,
            "repeating this operation converges, so it is queued again".to_string(),
            Some(JobStatus::Queued),
        ),
        (Idempotency::ReconcileBeforeRetry, Some(false)) => (
            Action::ReconciledAbsent,
            "the check does not pass, so the work did not happen; queued again".to_string(),
            Some(JobStatus::Queued),
        ),
        (Idempotency::ReconcileBeforeRetry, None) => (
            Action::NeedsUser,
            "no check can establish whether this happened".to_string(),
            None,
        ),
        (Idempotency::NonIdempotent, Some(false)) => (
            Action::Requeued,
            "the environment shows the effect is absent; queued again".to_string(),
            Some(JobStatus::Queued),
        ),
        (Idempotency::NonIdempotent, None) => (
            Action::NeedsUser,
            "this operation has a side effect that cannot be checked, and it may already have \
             happened"
                .to_string(),
            None,
        ),
    }
}

/// Apply a person's decision about an interrupted job.
///
/// The two answers that are honest: run it again (they may know it did not
/// happen) or retire it. There is no "assume it worked" - that is the claim the
/// whole module refuses to make.
pub fn resolve(task: &mut Task, job_id: &str, run_again: bool) -> Result<JobStatus, String> {
    let job = task
        .job_mut(job_id)
        .ok_or_else(|| format!("job {job_id} is not in this task"))?;
    if job.status != JobStatus::Interrupted {
        return Err(format!(
            "job {job_id} is {}, not interrupted",
            job.status.as_str()
        ));
    }
    if run_again {
        job.advance(JobStatus::Queued).map_err(|error| error.to_string())?;
        job.error = None;
        job.attempts = 0;
        Ok(JobStatus::Queued)
    } else {
        job.advance(JobStatus::Skipped).map_err(|error| error.to_string())?;
        job.skipped_reason = Some("the user retired it after an interrupted run".to_string());
        Ok(JobStatus::Skipped)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::task::model::Job;
    use serde_json::json;

    fn task_with(jobs: Vec<Job>) -> Task {
        let mut task = Task::new("s1", "do it");
        for job in jobs {
            task.jobs.push(job);
        }
        task
    }

    fn job(id: &str, tool: &str) -> Job {
        let mut job = Job::call("t", tool, json!({"path": "a.md"}), id);
        job.id = id.to_string();
        job
    }

    fn no_probe(_job: &Job) -> Option<bool> {
        None
    }

    #[test]
    fn a_running_job_from_a_dead_process_is_renamed_before_anything_else() {
        let mut task = task_with(vec![job("a", "read")]);
        task.jobs[0].status = JobStatus::Running;
        task.status = TaskStatus::Running;
        let report = recover(&mut task, &no_probe, None);
        assert!(report.changed());
        assert_eq!(report.jobs[0].action, Action::Requeued, "a read converges");
        assert_eq!(task.job("a").unwrap().status, JobStatus::Queued);
        assert_eq!(task.status, TaskStatus::Paused, "the task is not running now");
    }

    #[test]
    fn an_idempotent_job_recovers_by_being_queued_again() {
        let mut task = task_with(vec![job("a", "write")]);
        task.jobs[0].status = JobStatus::Running;
        let report = recover(&mut task, &no_probe, None);
        assert_eq!(report.jobs[0].action, Action::Requeued);
        assert_eq!(task.job("a").unwrap().status, JobStatus::Queued);
    }

    /// The append case: repeating it duplicates a line, so the check decides.
    #[test]
    fn an_append_is_reconciled_by_its_check_rather_than_repeated() {
        let mut task = task_with(vec![job("a", "append_line")]);
        task.jobs[0].status = JobStatus::Running;

        let mut done = task.clone();
        let report = recover(&mut done, &|_job| Some(true), None);
        assert_eq!(report.jobs[0].action, Action::Reconciled);
        assert_eq!(done.job("a").unwrap().status, JobStatus::Succeeded);
        assert!(done.job("a").unwrap().evidence.as_deref().unwrap_or_default().contains("reconciled"));

        let mut absent = task.clone();
        let report = recover(&mut absent, &|_job| Some(false), None);
        assert_eq!(report.jobs[0].action, Action::ReconciledAbsent);
        assert_eq!(absent.job("a").unwrap().status, JobStatus::Queued);

        let mut unknown = task;
        let report = recover(&mut unknown, &no_probe, None);
        assert_eq!(report.jobs[0].action, Action::NeedsUser);
        assert_eq!(unknown.job("a").unwrap().status, JobStatus::Interrupted);
    }

    /// The one rule the mission is most explicit about: an uncertain
    /// non-idempotent operation is never repeated on its own.
    #[test]
    fn an_uncertain_command_is_not_repeated() {
        let mut task = task_with(vec![job("cmd", "shell")]);
        task.jobs[0].status = JobStatus::Running;
        let report = recover(&mut task, &no_probe, None);
        assert_eq!(report.jobs[0].action, Action::NeedsUser);
        assert_eq!(task.job("cmd").unwrap().status, JobStatus::Interrupted);
        assert_eq!(task.derive_status(), TaskStatus::WaitingForUser);
        assert!(report.line().contains("need a decision"), "{}", report.line());
    }

    #[test]
    fn a_command_the_environment_shows_never_ran_is_queued_again() {
        let mut task = task_with(vec![job("cmd", "move_file")]);
        task.jobs[0].status = JobStatus::Running;
        let report = recover(&mut task, &|_job| Some(false), None);
        assert_eq!(report.jobs[0].action, Action::Requeued);
        assert_eq!(task.job("cmd").unwrap().status, JobStatus::Queued);
    }

    #[test]
    fn an_approval_from_a_dead_process_is_asked_again() {
        let mut task = task_with(vec![job("cmd", "shell")]);
        task.jobs[0].status = JobStatus::WaitingForApproval;
        task.jobs[0].approved_signature = Some("shell:{command=\"x\"}".into());
        let report = recover(&mut task, &no_probe, None);
        assert_eq!(report.jobs[0].action, Action::ApprovalCleared);
        assert!(task.job("cmd").unwrap().approved_signature.is_none());
        assert_eq!(task.job("cmd").unwrap().status, JobStatus::Queued);
    }

    #[test]
    fn recovery_is_idempotent() {
        let mut task = task_with(vec![job("a", "read")]);
        task.jobs[0].status = JobStatus::Running;
        let first = recover(&mut task, &no_probe, None);
        assert!(first.changed());
        let second = recover(&mut task, &no_probe, None);
        assert!(!second.changed(), "a second pass finds nothing left to reconcile");
    }

    #[test]
    fn a_settled_job_is_left_alone() {
        let mut task = task_with(vec![job("a", "read")]);
        task.jobs[0].status = JobStatus::Succeeded;
        let report = recover(&mut task, &no_probe, None);
        assert!(!report.changed());
        assert_eq!(task.job("a").unwrap().status, JobStatus::Succeeded);
    }

    #[test]
    fn a_person_may_run_an_interrupted_job_again_or_retire_it() {
        let mut task = task_with(vec![job("cmd", "shell")]);
        task.jobs[0].status = JobStatus::Running;
        recover(&mut task, &no_probe, None);

        let mut again = task.clone();
        assert_eq!(resolve(&mut again, "cmd", true), Ok(JobStatus::Queued));
        assert_eq!(again.job("cmd").unwrap().attempts, 0, "a fresh set of attempts");

        let mut retire = task.clone();
        assert_eq!(resolve(&mut retire, "cmd", false), Ok(JobStatus::Skipped));
        assert!(retire.job("cmd").unwrap().skipped_reason.is_some());

        let mut settled = retire;
        assert!(resolve(&mut settled, "cmd", true).is_err(), "only an interrupted job");
    }

    #[test]
    fn the_recovery_line_counts_each_outcome() {
        let mut task = task_with(vec![
            job("a", "read"),
            job("b", "append_line"),
            job("cmd", "shell"),
        ]);
        for job in task.jobs.iter_mut() {
            job.status = JobStatus::Running;
        }
        let report = recover(
            &mut task,
            &|job: &Job| match job.id.as_str() {
                "b" => Some(true),
                _ => None,
            },
            None,
        );
        let line = report.line();
        assert!(line.contains("3 interrupted job(s)"), "{line}");
        assert!(line.contains("1 queued again"), "{line}");
        assert!(line.contains("1 reconciled"), "{line}");
        assert!(line.contains("1 need a decision"), "{line}");
    }
}
