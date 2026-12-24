//! The task manager: the one owner of the tasks this install knows about.
//!
//! Everything above the scheduler talks to this. It is deliberately small - it
//! creates, loads, pauses, resumes, cancels, recovers, and hands a segment to
//! the scheduler - because a manager that also decided *what* to run would be a
//! second controller, and the plan is the controller.
//!
//! `RegistryExecutor` is the other half of this file: the adapter that turns a
//! job into a real tool call, with the approval gate and the acceptance probe
//! the rest of the app already uses. It is the only place in this module that
//! touches a tool, and it never decides anything - the scheduler decided
//! already.
//!
//! **One engine, one model.** Nothing here starts a second inference. A job
//! whose tool decodes (`find_file`) takes the `Inference` claim, and the claim
//! table serializes it against every other such job. The model calls the agent
//! makes are outside this module entirely and stay on the turn's single path.

use super::claims::Claim;
use super::model::{now_ms, Job, JobStatus, Task, TaskStatus};
use super::recovery::{self, RecoveryReport};
use super::scheduler::{JobExecutor, JobOutcome, SchedulerConfig, SegmentReport};
use crate::acceptance;
use crate::registry::ToolRegistry;
use crate::transport::Transport;
use crate::ApprovalGate;
use async_trait::async_trait;
use jynuu_protocol::PlanStep;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

/// Every task this install can still read, and where they live.
pub struct TaskManager {
    root: PathBuf,
    tasks: BTreeMap<String, Task>,
}

impl TaskManager {
    /// Open the store, loading every task it can read.
    ///
    /// A task file this build cannot parse is skipped with a warning rather
    /// than refusing the whole store: one damaged task is not a reason to
    /// lose sight of the other nine.
    pub fn open(data_dir: &Path) -> Self {
        let root = super::store::root(data_dir);
        let mut tasks = BTreeMap::new();
        for task in super::store::list(&root) {
            tasks.insert(task.id.clone(), task);
        }
        Self { root, tasks }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn len(&self) -> usize {
        self.tasks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tasks.is_empty()
    }

    pub fn get(&self, id: &str) -> Option<&Task> {
        self.tasks.get(id)
    }

    pub fn get_mut(&mut self, id: &str) -> Option<&mut Task> {
        self.tasks.get_mut(id)
    }

    /// Every task, newest first - the order the panel draws.
    pub fn all(&self) -> Vec<&Task> {
        let mut tasks: Vec<&Task> = self.tasks.values().collect();
        tasks.sort_by_key(|task| std::cmp::Reverse(task.updated_at));
        tasks
    }

    /// The tasks a conversation may be continued from.
    pub fn unfinished(&self) -> Vec<&Task> {
        self.all()
            .into_iter()
            .filter(|task| task.status.is_resumable() && task.open() > 0)
            .collect()
    }

    /// The newest unfinished task of one conversation, which is what "continue"
    /// means.
    pub fn newest_unfinished(&self, session_id: &str) -> Option<&Task> {
        self.unfinished()
            .into_iter()
            .find(|task| task.session_id == session_id)
    }

    pub fn create(&mut self, session_id: &str, request: &str) -> &mut Task {
        let task = Task::new(session_id, request);
        let id = task.id.clone();
        self.tasks.insert(id.clone(), task);
        self.tasks.get_mut(&id).expect("just inserted")
    }

    pub fn insert(&mut self, task: Task) -> String {
        let id = task.id.clone();
        self.tasks.insert(id.clone(), task);
        id
    }

    /// Take a task out of the map for the duration of a segment.
    ///
    /// This is what lets a segment run without holding the manager: the
    /// scheduler needs `&mut Task` for as long as it runs, and a manager held
    /// across that would refuse the window's pause for the whole segment - the
    /// one request that must always be answered. While a task is out, its
    /// committed state is on disk (the scheduler commits after every job), so a
    /// reader falls back to the store rather than seeing nothing.
    pub fn take(&mut self, id: &str) -> Option<Task> {
        self.tasks.remove(id)
    }

    /// Put a task back after its segment, and write it.
    pub fn put(&mut self, mut task: Task) {
        let _ = super::store::save(&self.root, &mut task);
        self.tasks.insert(task.id.clone(), task);
    }

    pub fn save(&self, id: &str) -> std::io::Result<()> {
        match self.tasks.get(id).cloned() {
            Some(mut task) => super::store::save(&self.root, &mut task),
            None => Ok(()),
        }
    }

    pub fn save_all(&self) {
        for id in self.tasks.keys() {
            let _ = self.save(id);
        }
    }

    /// Add jobs, refusing a task that would exceed the bound.
    ///
    /// The bound is checked before any job is added, so a refused batch leaves
    /// the task exactly as it was - a half-added batch is a graph nobody
    /// planned.
    pub fn add_jobs(&mut self, id: &str, jobs: Vec<Job>) -> Result<usize, String> {
        let task = self
            .tasks
            .get_mut(id)
            .ok_or_else(|| format!("task {id} is not known"))?;
        let total = task.jobs.len() + jobs.len();
        if total > jynuu_core::config::TASK_MAX_JOBS {
            return Err(format!(
                "this task would hold {total} jobs; the bound is {}",
                jynuu_core::config::TASK_MAX_JOBS
            ));
        }
        if task.status.is_terminal() {
            return Err(format!(
                "task {id} is {}; a finished task does not take new work",
                task.status.as_str()
            ));
        }
        let mut added = 0usize;
        for job in jobs {
            if task.add(job).is_ok() {
                added += 1;
            }
        }
        let _ = super::store::save(&self.root, task);
        Ok(added)
    }

    /// Stop scheduling. A running job is not killed here - the caller's
    /// cancellation token is what reaches it - but nothing new is admitted.
    pub fn pause(&mut self, id: &str) -> Result<TaskStatus, String> {
        let task = self.tasks.get_mut(id).ok_or_else(|| format!("task {id} is not known"))?;
        if task.status.is_terminal() {
            return Err(format!("task {id} is already {}", task.status.as_str()));
        }
        task.advance(TaskStatus::Paused).map_err(|error| error.to_string())?;
        let _ = super::store::save(&self.root, task);
        let _ = super::store::append_event(&self.root, id, &super::store::TaskEvent::Paused);
        Ok(task.status)
    }

    pub fn resume(&mut self, id: &str) -> Result<TaskStatus, String> {
        let task = self.tasks.get_mut(id).ok_or_else(|| format!("task {id} is not known"))?;
        if !task.status.is_resumable() {
            return Err(format!("task {id} is {} and cannot be resumed", task.status.as_str()));
        }
        if task.status == TaskStatus::Cancelled {
            return Err("a cancelled task is the user's decision".to_string());
        }
        task.advance(TaskStatus::Running).map_err(|error| error.to_string())?;
        let _ = super::store::save(&self.root, task);
        let _ = super::store::append_event(&self.root, id, &super::store::TaskEvent::Resumed);
        Ok(task.status)
    }

    pub fn cancel(&mut self, id: &str) -> Result<TaskStatus, String> {
        let task = self.tasks.get_mut(id).ok_or_else(|| format!("task {id} is not known"))?;
        task.advance(TaskStatus::Cancelled).map_err(|error| error.to_string())?;
        for job in task.jobs.iter_mut() {
            if job.is_open() {
                let _ = job.advance(JobStatus::Cancelled);
            }
        }
        let _ = super::store::save(&self.root, task);
        let _ = super::store::append_event(&self.root, id, &super::store::TaskEvent::Cancelled);
        Ok(task.status)
    }

    /// Recover every task that a dead process left unfinished.
    ///
    /// Called once at startup, before any segment runs. `prober` is the
    /// environment's answer about one job, which the caller supplies because
    /// only it knows the workspace.
    pub fn recover_all(&mut self, prober: recovery::Prober<'_>) -> Vec<RecoveryReport> {
        let mut reports = Vec::new();
        for task in self.tasks.values_mut() {
            let report = recovery::recover(task, prober, Some(&self.root));
            if report.changed() {
                let _ = super::store::save(&self.root, task);
                reports.push(report);
            }
        }
        reports
    }

    /// Settle a task whose jobs are all done: verify the requirements, and
    /// record the outcome.
    ///
    /// Verification is a separate status because it is a separate question. A
    /// job that succeeded is a call that ran; a requirement that is met is a
    /// thing the request asked for. Between them sits the report the user
    /// reads, and a task that jumps from `Running` to `Completed` skips it.
    pub fn finalize(&mut self, id: &str) -> Result<TaskStatus, String> {
        let task = self.tasks.get_mut(id).ok_or_else(|| format!("task {id} is not known"))?;
        if task.jobs.is_empty() {
            return Err("a task with no jobs has nothing to verify".to_string());
        }
        if task.open() > 0 {
            return Err(format!(
                "{} job(s) are still open; a task is not finalized over unfinished work",
                task.open()
            ));
        }
        let _ = task.advance(TaskStatus::Verifying);
        let derived = task.derive_status();
        task.advance(derived).map_err(|error| error.to_string())?;
        let status = task.status;
        let _ = super::store::save(&self.root, task);
        if status == TaskStatus::Completed {
            let _ = super::store::append_event(
                &self.root,
                id,
                &super::store::TaskEvent::Completed,
            );
        }
        Ok(status)
    }

    /// Prune finished tasks, never an unfinished one.
    pub fn prune(&self) {
        super::store::prune_default(&self.root);
    }

    /// The probe recovery uses: what the environment says about a job.
    ///
    /// Only a call with a derivable check can answer. A read, a listing or a
    /// command has nothing to probe, and `None` is the honest answer - which is
    /// what sends a non-idempotent job to a person instead of repeating it.
    pub fn prober(workspace: PathBuf) -> impl Fn(&Job) -> Option<bool> {
        move |job: &Job| {
            let tool = job.tool.as_deref()?;
            let check = acceptance::derive(tool, &job.args)?;
            Some(acceptance::probe(&check, &workspace).is_ok())
        }
    }
}

/// Runs a job through the real tool registry.
///
/// It is an adapter, not a decision: the scheduler already decided the job may
/// run and holds its claims; this turns the job into the call the rest of the
/// app already knows how to make, and then asks the environment whether it
/// worked.
pub struct RegistryExecutor {
    pub registry: Arc<ToolRegistry>,
    pub transport: Arc<Transport>,
    pub gate: Arc<dyn ApprovalGate>,
    pub workspace: PathBuf,
    /// The user granted this run unasked access to the folder. It reaches the
    /// registry unchanged; nothing here widens it.
    pub auto_approve: bool,
}

impl RegistryExecutor {
    pub fn new(
        registry: Arc<ToolRegistry>,
        transport: Arc<Transport>,
        gate: Arc<dyn ApprovalGate>,
        workspace: PathBuf,
        auto_approve: bool,
    ) -> Self {
        Self { registry, transport, gate, workspace, auto_approve }
    }
}

#[async_trait]
impl JobExecutor for RegistryExecutor {
    fn approval_required(&self, job: &Job) -> bool {
        if self.auto_approve {
            return false;
        }
        job.tool
            .as_deref()
            .and_then(|tool| self.registry.get(tool))
            .map(|tool| tool.requires_approval(&job.args))
            .unwrap_or(false)
    }

    async fn approve(&self, job: &Job) -> bool {
        let Some(tool) = job.tool.as_deref() else { return true };
        let preview = self
            .registry
            .get(tool)
            .and_then(|tool| tool.approval_preview(&self.workspace, &job.args));
        self.gate
            .request(crate::ApprovalRequest {
                id: format!("apr_{}", uuid::Uuid::new_v4().simple()),
                call_id: job.id.clone(),
                tool: tool.to_string(),
                args: job.args.clone(),
                preview,
                description: Some(crate::orchestrator::describe_call(tool, &job.args)),
            })
            .await
    }

    /// The approval is a decision about *this call*, not about a job id.
    ///
    /// The signature is recomputed from the arguments that are about to run and
    /// compared with the one the user saw. A job whose arguments were repaired
    /// after the card was shown no longer matches, and running it would be the
    /// silent expansion the approval rules forbid.
    fn revalidate(&self, job: &mut Job) -> Result<(), String> {
        let Some(tool) = job.tool.as_deref() else { return Ok(()) };
        let current = crate::orchestrator::call_signature(tool, &job.args);
        if job.approved_signature.as_deref() != Some(current.as_str()) {
            return Err(
                "the call changed after it was approved, so the approval does not cover it"
                    .to_string(),
            );
        }
        // The paths are resolved again, not trusted from the claim: the
        // workspace may have moved, and a preview of a path that no longer
        // resolves is a preview of a different file.
        for claim in super::claims::claims_for(job, &self.workspace)? {
            if let Claim::WritePath(path) = claim {
                let resolved = crate::tools::sandbox::resolve_workspace(&self.workspace, &path)
                    .map_err(|error| format!("{path}: {error}"))?;
                if !resolved.starts_with(&self.workspace) {
                    return Err(format!("{path} is no longer inside the workspace"));
                }
            }
        }
        Ok(())
    }

    async fn run(&self, job: &Job, cancel: &CancellationToken) -> JobOutcome {
        let Some(tool) = job.tool.clone() else {
            return JobOutcome::failed("this job names no tool");
        };
        // The call is announced the same way a turn's call is, so a task that
        // runs from the task panel is as readable as one that runs in a turn.
        self.transport
            .tool_call(&crate::orchestrator::describe_call(&tool, &job.args), &tool, &job.args);
        let call_id = format!("call_{}", uuid::Uuid::new_v4().simple());
        let result = self
            .registry
            .execute(
                &tool,
                job.args.clone(),
                &call_id,
                self.auto_approve,
                self.gate.as_ref(),
                cancel,
            )
            .await;

        match result {
            Ok(output) => {
                // The tool's claim is not the result. The acceptance check
                // derived from the call that ran is probed against the
                // environment, and a probe that fails fails the job whatever
                // the tool said - the same rule the turn loop applies.
                let mut step = PlanStep {
                    number: 0,
                    description: job.description.clone(),
                    tool: Some(tool.clone()),
                    parameters: job.args.clone(),
                    ..PlanStep::default()
                };
                let verified = acceptance::apply(&mut step, &self.workspace);
                let change = output.changed.as_ref().map(|changed| {
                    jynuu_protocol::FileChange {
                        path: changed.path.clone(),
                        added: changed.added.min(u32::MAX as usize) as u32,
                        removed: changed.removed.min(u32::MAX as usize) as u32,
                        diff: jynuu_core::json::clip(&changed.diff, 12_000),
                    }
                });
                self.transport.tool_result(
                    &output.summary,
                    &tool,
                    verified,
                    Some(jynuu_core::json::clip(&output.content, 20_000)),
                    if verified { None } else { step.error.clone() },
                    output.document.clone(),
                    change,
                );
                JobOutcome {
                    success: verified,
                    verified,
                    summary: if output.summary.trim().is_empty() {
                        crate::orchestrator::summarize(&tool, &output.content)
                    } else {
                        output.summary
                    },
                    content: output.content,
                    error: if verified { None } else { step.error },
                    evidence: step.evidence,
                }
            }
            Err(crate::tools::ToolError::Cancelled) => {
                self.transport.tool_result("Cancelled", &tool, false, None, Some("cancelled".into()), None, None);
                JobOutcome::failed("cancelled")
            }
            Err(crate::tools::ToolError::Denied) => {
                let message = "The user did not approve this call, so it did not run.".to_string();
                self.transport
                    .tool_result(&message, &tool, false, None, Some(message.clone()), None, None);
                JobOutcome::failed(message)
            }
            Err(error) => {
                let message = error.to_string();
                self.transport
                    .tool_result(&message, &tool, false, None, Some(message.clone()), None, None);
                JobOutcome::failed(message)
            }
        }
    }
}

/// Run one segment of a task the manager holds, and commit what it did.
///
/// The task is taken out of the map while the segment runs so the borrow is
/// honest - a scheduler mutating a task while the manager hands out references
/// to it is the kind of aliasing a `Mutex` would hide and a `BTreeMap` makes
/// obvious.
pub async fn run_task_segment(
    manager: &mut TaskManager,
    id: &str,
    executor: Arc<dyn JobExecutor>,
    config: &SchedulerConfig,
    cancel: &CancellationToken,
    workspace: &Path,
) -> Result<SegmentReport, String> {
    let Some(mut task) = manager.tasks.remove(id) else {
        return Err(format!("task {id} is not known"));
    };
    if !task.status.is_resumable() {
        manager.tasks.insert(id.to_string(), task);
        return Err(format!("task {id} is {} and cannot run", manager.tasks[id].status.as_str()));
    }
    task.updated_at = now_ms();
    let report = super::scheduler::run_segment(&mut task, executor, config, cancel, workspace).await;
    let _ = super::store::save(&manager.root, &mut task);
    manager.tasks.insert(id.to_string(), task);
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn temp_data() -> PathBuf {
        let root = std::env::temp_dir().join(format!("jynuu-manager-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    fn job(id: &str, tool: &str, args: serde_json::Value) -> Job {
        let mut job = Job::call("t", tool, args, id);
        job.id = id.to_string();
        job
    }

    #[test]
    fn a_created_task_is_written_and_reloaded() {
        let data = temp_data();
        let id = {
            let mut manager = TaskManager::open(&data);
            let task = manager.create("s1", "write three files");
            let id = task.id.clone();
            manager.add_jobs(&id, vec![job("a", "write", json!({"path": "a.md"}))]).unwrap();
            manager.save(&id).unwrap();
            id
        };
        let reopened = TaskManager::open(&data);
        let task = reopened.get(&id).expect("the task survived the manager");
        assert_eq!(task.jobs.len(), 1);
        assert_eq!(task.original_request, "write three files");
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn the_job_bound_is_checked_before_anything_is_added() {
        let data = temp_data();
        let mut manager = TaskManager::open(&data);
        let id = manager.create("s1", "too much").id.clone();
        let batch: Vec<Job> = (0..jynuu_core::config::TASK_MAX_JOBS + 1)
            .map(|index| job(&format!("j{index}"), "read", json!({"path": "a.md"})))
            .collect();
        assert!(manager.add_jobs(&id, batch).is_err());
        assert!(manager.get(&id).unwrap().jobs.is_empty(), "nothing was added");
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn a_finished_task_takes_no_new_work() {
        let data = temp_data();
        let mut manager = TaskManager::open(&data);
        let id = manager.create("s1", "done").id.clone();
        manager.add_jobs(&id, vec![job("a", "read", json!({"path": "a.md"}))]).unwrap();
        manager.get_mut(&id).unwrap().status = TaskStatus::Completed;
        assert!(manager.add_jobs(&id, vec![job("b", "read", json!({"path": "b.md"}))]).is_err());
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn pause_and_resume_move_the_task_and_are_recorded() {
        let data = temp_data();
        let mut manager = TaskManager::open(&data);
        let id = manager.create("s1", "work").id.clone();
        manager.add_jobs(&id, vec![job("a", "read", json!({"path": "a.md"}))]).unwrap();
        manager.get_mut(&id).unwrap().status = TaskStatus::Running;

        assert_eq!(manager.pause(&id), Ok(TaskStatus::Paused));
        assert_eq!(manager.resume(&id), Ok(TaskStatus::Running));
        let log = super::super::store::events(manager.root(), &id);
        assert!(log.iter().any(|line| line["kind"] == json!("paused")));
        assert!(log.iter().any(|line| line["kind"] == json!("resumed")));
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn a_cancelled_task_cannot_be_resumed() {
        let data = temp_data();
        let mut manager = TaskManager::open(&data);
        let id = manager.create("s1", "work").id.clone();
        manager.add_jobs(&id, vec![job("a", "read", json!({"path": "a.md"}))]).unwrap();
        manager.get_mut(&id).unwrap().status = TaskStatus::Running;
        assert_eq!(manager.cancel(&id), Ok(TaskStatus::Cancelled));
        assert!(manager.resume(&id).is_err());
        assert_eq!(
            manager.get(&id).unwrap().jobs[0].status,
            JobStatus::Cancelled,
            "the jobs are cancelled with it, not left open"
        );
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn a_task_is_not_finalized_over_open_work() {
        let data = temp_data();
        let mut manager = TaskManager::open(&data);
        let id = manager.create("s1", "work").id.clone();
        manager.add_jobs(&id, vec![job("a", "read", json!({"path": "a.md"}))]).unwrap();
        manager.get_mut(&id).unwrap().status = TaskStatus::Running;
        assert!(manager.finalize(&id).is_err());
        manager.get_mut(&id).unwrap().jobs[0].status = JobStatus::Succeeded;
        assert_eq!(manager.finalize(&id), Ok(TaskStatus::Completed));
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn two_tasks_do_not_share_state() {
        let data = temp_data();
        let mut manager = TaskManager::open(&data);
        let first = manager.create("s1", "first").id.clone();
        let second = manager.create("s2", "second").id.clone();
        manager.add_jobs(&first, vec![job("a", "read", json!({"path": "a.md"}))]).unwrap();
        manager.add_jobs(&second, vec![
            job("b", "read", json!({"path": "b.md"})),
            job("c", "read", json!({"path": "c.md"})),
        ])
        .unwrap();
        assert_eq!(manager.get(&first).unwrap().jobs.len(), 1);
        assert_eq!(manager.get(&second).unwrap().jobs.len(), 2);
        assert_eq!(manager.newest_unfinished("s1").map(|task| task.id.clone()), Some(first));
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn recovery_at_startup_marks_a_dead_runs_job_interrupted() {
        let data = temp_data();
        let id = {
            let mut manager = TaskManager::open(&data);
            let id = manager.create("s1", "work").id.clone();
            manager
                .add_jobs(&id, vec![job("a", "shell", json!({"command": "build"}))])
                .unwrap();
            let task = manager.get_mut(&id).unwrap();
            task.status = TaskStatus::Running;
            task.jobs[0].status = JobStatus::Running;
            manager.save(&id).unwrap();
            id
        };
        let mut reopened = TaskManager::open(&data);
        let reports = reopened.recover_all(&|_job| None);
        assert_eq!(reports.len(), 1);
        assert!(reports[0].line().contains("need a decision"));
        let task = reopened.get(&id).unwrap();
        assert_eq!(task.jobs[0].status, JobStatus::Interrupted);
        assert_eq!(task.status, TaskStatus::WaitingForUser);
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn the_probe_answers_only_when_a_check_can_be_derived() {
        let workspace = temp_data();
        std::fs::write(workspace.join("a.md"), "hello\nreviewed\n").unwrap();
        let prober = TaskManager::prober(workspace.clone());
        let append = job("a", "append_line", json!({"path": "a.md", "line": "reviewed"}));
        assert_eq!(prober(&append), Some(true));
        let absent = job("b", "append_line", json!({"path": "a.md", "line": "missing"}));
        assert_eq!(prober(&absent), Some(false));
        let read = job("c", "read", json!({"path": "a.md"}));
        assert_eq!(prober(&read), None, "a read has nothing to probe");
        let _ = std::fs::remove_dir_all(&workspace);
    }
}
