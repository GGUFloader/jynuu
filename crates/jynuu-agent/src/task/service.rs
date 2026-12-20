//! The coordinator between a window and the scheduler.
//!
//! `TaskManager` owns the tasks; `run_segment` runs one. Neither of them knows
//! that a *second* request may arrive while a segment is in flight - a pause, a
//! cancel, a reload - and that the answer to that request must not wait for the
//! segment to end. This is the piece that knows.
//!
//! Two rules shape it:
//!
//! * **The manager lock is never held across a segment.** The task is taken out
//!   of the map, run, and put back. A window that asks for state mid-segment
//!   reads the committed file, which the scheduler updates after every job, so
//!   "paused" is answerable in milliseconds rather than in "however long this
//!   job takes".
//! * **Pause and cancel are intents, not edits.** Both are the same thing to a
//!   running segment - the cancellation token - and they differ only in the
//!   status the segment leaves behind. So the intent is recorded beside the
//!   token and read once, when the segment ends. Nothing here tries to change a
//!   task's status from outside while the scheduler is mutating it, which is
//!   how a status ends up contradicting the jobs it describes.

use super::manager::TaskManager;
use super::model::{Job, Task, TaskStatus};
use super::scheduler::{self, JobExecutor, SchedulerConfig, SegmentReport};
use super::store;
use jynuu_protocol::{
    JobView, RequirementView, TaskAction, TaskBudgetView, TaskCounts, TaskView,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use tokio_util::sync::CancellationToken;

/// What the window asked of a running segment. The token says "stop"; this says
/// what to call it afterwards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Intent {
    None = 0,
    Pause = 1,
    Cancel = 2,
}

impl Intent {
    fn read(value: u8) -> Self {
        match value {
            1 => Self::Pause,
            2 => Self::Cancel,
            _ => Self::None,
        }
    }
}

/// One segment in flight.
struct Flight {
    cancel: CancellationToken,
    intent: Arc<AtomicU8>,
}

/// How a caller hears about a change. `TaskView` rather than `Task` because the
/// listener is a socket, and a socket does not need every job's arguments.
pub type Notify = Arc<dyn Fn(TaskView) + Send + Sync>;

pub struct TaskService {
    manager: Mutex<TaskManager>,
    root: PathBuf,
    /// Tasks with a segment in flight, and what the window last asked of them.
    flights: Mutex<HashMap<String, Flight>>,
    notify: Notify,
}

impl TaskService {
    /// Open the store, recover what a previous process left behind, and say so.
    ///
    /// Recovery runs here, before any window can see the tasks, because the
    /// alternative is a window that draws a job as running when its process is
    /// long dead.
    pub fn open(data_dir: &Path, workspace: PathBuf, notify: Notify) -> Self {
        let mut manager = TaskManager::open(data_dir);
        let reports = manager.recover_all(&TaskManager::prober(workspace));
        for report in &reports {
            let line = report.line();
            if !line.is_empty() {
                tracing::warn!("recovered task {}: {line}", report.task);
            }
        }
        let root = manager.root().to_path_buf();
        let service = Self {
            manager: Mutex::new(manager),
            root,
            flights: Mutex::new(HashMap::new()),
            notify,
        };
        for task in service.snapshot() {
            (service.notify)(task);
        }
        service
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, TaskManager> {
        self.manager.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Every task, newest first.
    pub fn snapshot(&self) -> Vec<TaskView> {
        let manager = self.lock();
        let mut views: Vec<TaskView> = manager.all().into_iter().map(view).collect();
        drop(manager);
        // A task whose segment is in flight is not in the map. Its committed
        // file is, and it is the freshest thing there is.
        for id in self.in_flight() {
            if let Some(task) = store::load(&self.root, &id) {
                views.push(view(&task));
            }
        }
        views.sort_by_key(|task| std::cmp::Reverse(task.updated_at));
        views
    }

    /// One task, from the map or - when its segment holds it - from disk.
    pub fn view(&self, id: &str) -> Option<TaskView> {
        if let Some(task) = self.lock().get(id) {
            return Some(view(task));
        }
        store::load(&self.root, id).as_ref().map(view)
    }

    pub fn is_running(&self, id: &str) -> bool {
        self.flights
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .contains_key(id)
    }

    /// Whether every job still owed a run is a call this build can make without
    /// asking the model.
    ///
    /// A job with no tool is a step the *controller* has not decided yet: the
    /// plan says "validate the totals" and the model has not chosen the call.
    /// The scheduler cannot invent it, so a task holding one is resumed into
    /// `Running` and left for the next turn rather than started here - and the
    /// window is told which of the two happened.
    pub fn can_run_without_model(&self, id: &str) -> bool {
        let task = match self.lock().get(id).cloned() {
            Some(task) => task,
            None => match store::load(&self.root, id) {
                Some(task) => task,
                None => return false,
            },
        };
        let open: Vec<&Job> = task.jobs.iter().filter(|job| job.is_open()).collect();
        !open.is_empty() && open.iter().all(|job| job.tool.is_some())
    }

    fn in_flight(&self) -> Vec<String> {
        self.flights
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .keys()
            .cloned()
            .collect()
    }

    /// Start a task: create it, and hand it its jobs.
    pub fn create(&self, session_id: &str, request: &str) -> String {
        let id = {
            let mut manager = self.lock();
            let id = manager.create(session_id, request).id.clone();
            let _ = manager.save(&id);
            id
        };
        self.announce(&id);
        id
    }

    pub fn add_jobs(&self, id: &str, jobs: Vec<Job>) -> Result<usize, String> {
        let added = {
            let mut manager = self.lock();
            let added = manager.add_jobs(id, jobs)?;
            manager.save(id).map_err(|error| error.to_string())?;
            added
        };
        self.announce(id);
        Ok(added)
    }

    /// The four verbs a window has. Every one of them is safe to send twice.
    ///
    /// `Ok(None)` means the request was taken but the state has not changed yet,
    /// because a segment is in flight and will write the state as it stops. The
    /// window is not told a lie about a status that has not been reached.
    pub fn control(&self, id: &str, action: TaskAction) -> Result<Option<TaskView>, String> {
        let signalled = match action {
            TaskAction::Pause => self.pause(id)?,
            TaskAction::Resume => {
                self.resume(id)?;
                false
            }
            TaskAction::Cancel => self.cancel(id)?,
            TaskAction::Reload => {
                let loaded = store::load(&self.root, id);
                let mut manager = self.lock();
                match loaded {
                    Some(task) => {
                        manager.put(task);
                    }
                    None => return Err(format!("task {id} is not on disk")),
                }
                false
            }
        };
        // One place announces, so no verb can be added later that changes a
        // task silently.
        let view = self.view(id);
        if !signalled {
            if let Some(view) = &view {
                (self.notify)(view.clone());
            }
        }
        Ok(view)
    }

    /// Returns true when a segment was told to stop, in which case the segment
    /// owns the status and will announce it as it ends.
    fn pause(&self, id: &str) -> Result<bool, String> {
        if let Some(flight) = self.flights.lock().unwrap().get(id) {
            // Already running: say "stop, and call it a pause". The status is
            // written by the segment as it ends, not from here - the scheduler
            // owns the task while it runs.
            flight.intent.store(Intent::Pause as u8, Ordering::SeqCst);
            flight.cancel.cancel();
            return Ok(true);
        }
        let mut manager = self.lock();
        manager.pause(id)?;
        manager.save(id).map_err(|error| error.to_string())?;
        Ok(false)
    }

    fn cancel(&self, id: &str) -> Result<bool, String> {
        if let Some(flight) = self.flights.lock().unwrap().get(id) {
            flight.intent.store(Intent::Cancel as u8, Ordering::SeqCst);
            flight.cancel.cancel();
            return Ok(true);
        }
        let mut manager = self.lock();
        manager.cancel(id)?;
        manager.save(id).map_err(|error| error.to_string())?;
        Ok(false)
    }

    fn resume(&self, id: &str) -> Result<(), String> {
        if self.is_running(id) {
            return Err(format!("task {id} is already running"));
        }
        let mut manager = self.lock();
        manager.resume(id)?;
        manager.save(id).map_err(|error| error.to_string())
    }

    /// Run one segment on a task, off the caller's thread.
    ///
    /// The task is taken out of the map for the duration, so a pause or a cancel
    /// arriving mid-segment is answered by the token rather than blocked on a
    /// lock. When it ends, the intent decides what the task is called: a pause
    /// leaves it `Paused` and resumable, a cancel leaves it `Cancelled`.
    pub fn start(
        self: &Arc<Self>,
        id: &str,
        executor: Arc<dyn JobExecutor>,
        config: SchedulerConfig,
        workspace: PathBuf,
    ) -> Result<(), String> {
        let task = {
            let mut manager = self.lock();
            let Some(task) = manager.take(id) else {
                return Err(format!("task {id} is not known"));
            };
            if !task.status.is_resumable() {
                let status = task.status;
                manager.put(task);
                return Err(format!("task {id} is {} and cannot run", status.as_str()));
            }
            task
        };

        let cancel = CancellationToken::new();
        let intent = Arc::new(AtomicU8::new(Intent::None as u8));
        self.flights
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(
                id.to_string(),
                Flight { cancel: cancel.clone(), intent: intent.clone() },
            );

        let service = self.clone();
        let id = id.to_string();
        tokio::spawn(async move {
            let mut task = task;
            let report = scheduler::run_segment(&mut task, executor, &config, &cancel, &workspace).await;
            service.finish(task, report, intent, &id);
        });
        Ok(())
    }

    /// Put a finished segment's task back, apply the intent, and announce it.
    fn finish(&self, mut task: Task, report: SegmentReport, intent: Arc<AtomicU8>, id: &str) {
        let asked = Intent::read(intent.load(Ordering::SeqCst));
        match asked {
            Intent::Cancel => {
                // A cancelled segment keeps what it finished and says the rest
                // is not going to happen. It is not a failure: nothing went
                // wrong, the user changed their mind.
                let _ = task.advance(TaskStatus::Cancelled);
                for job in task.jobs.iter_mut() {
                    if job.is_open() {
                        job.status = super::model::JobStatus::Cancelled;
                    }
                }
            }
            Intent::Pause => {
                // The jobs that did not run are still owed a run, so they go
                // back to waiting rather than being settled.
                for job in task.jobs.iter_mut() {
                    if job.status == super::model::JobStatus::Running {
                        job.status = super::model::JobStatus::Queued;
                    }
                }
                let _ = task.advance(TaskStatus::Paused);
            }
            Intent::None => {
                let derived = task.derive_status();
                let _ = task.advance(derived);
            }
        }
        task.updated_at = super::model::now_ms();

        {
            let mut manager = self.lock();
            manager.put(task);
        }
        self.flights
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(id);

        let _ = report;
        self.announce(id);
    }

    fn announce(&self, id: &str) {
        if let Some(view) = self.view(id) {
            (self.notify)(view);
        }
    }

    /// Mark a task done, once its jobs and requirements are.
    pub fn finalize(&self, id: &str) -> Result<TaskStatus, String> {
        let status = {
            let mut manager = self.lock();
            let status = manager.finalize(id)?;
            let _ = manager.save(id);
            status
        };
        self.announce(id);
        Ok(status)
    }

    /// Record a turn's plan as a durable task, and return its id.
    ///
    /// Called when the planner has produced a plan and before its first step
    /// runs, which is the whole point: a task that is written after the work is
    /// a report, and a report cannot be resumed. A turn that dies on step three
    /// leaves a task that says steps one and two are done and three is not.
    ///
    /// A plan with no executable steps imports nothing, and no task is created -
    /// a task with no jobs is a row in the panel that can never be finished.
    pub fn record_plan(
        &self,
        session_id: &str,
        request: &str,
        plan: &jynuu_protocol::Plan,
    ) -> Option<String> {
        let id = {
            let mut manager = self.lock();
            let id = manager.create(session_id, request).id.clone();
            let task = manager.get_mut(&id)?;
            task.objective = plan.goal.clone();
            let imported = task.import_plan(plan);
            if imported.is_empty() {
                manager.take(&id);
                return None;
            }
            let _ = manager.save(&id);
            id
        };
        self.announce(&id);
        Some(id)
    }

    /// Take a revised plan into a task that already exists.
    ///
    /// A re-plan proposes the same calls in a different order, or new ones after
    /// new evidence. `import_plan` matches a job by its signature, so the work
    /// that is already done keeps its id and its state and only the new work is
    /// added. That is the property that makes a long task survive the controller
    /// changing its mind.
    pub fn adopt_plan(&self, id: &str, plan: &jynuu_protocol::Plan) {
        let changed = {
            let mut manager = self.lock();
            let Some(task) = manager.get_mut(id) else { return };
            let imported = task.import_plan(plan);
            if imported.is_empty() {
                return;
            }
            if !plan.goal.trim().is_empty() {
                task.objective = plan.goal.clone();
            }
            let _ = manager.save(id);
            true
        };
        if changed {
            self.announce(id);
        }
    }

    /// Record that one plan step finished, or failed.
    ///
    /// The job is found by the step it came from, and its state is set from what
    /// the turn actually observed - not from the plan's own `status`, which is
    /// what the model wrote about itself.
    pub fn record_step(&self, id: &str, step: usize, outcome: Option<bool>) {
        let changed = {
            let mut manager = self.lock();
            let Some(task) = manager.get_mut(id) else {
                // The task may be held by a segment, or not loaded at all.
                let Some(mut task) = store::load(&self.root, id) else { return };
                let changed = apply_step(&mut task, step, outcome);
                if changed {
                    let _ = store::save(&self.root, &mut task);
                }
                drop(manager);
                if changed {
                    self.announce(id);
                }
                return;
            };
            let changed = apply_step(task, step, outcome);
            if changed {
                let _ = manager.save(id);
            }
            changed
        };
        if changed {
            self.announce(id);
        }
    }

    /// Settle a task whose turn has ended: its jobs say what it is.
    pub fn settle(&self, id: &str) {
        let changed = {
            let mut manager = self.lock();
            let Some(task) = manager.get_mut(id) else { return };
            let derived = task.derive_status();
            let changed = task.advance(derived).is_ok();
            if changed {
                let _ = manager.save(id);
            }
            changed
        };
        if changed {
            self.announce(id);
        }
    }
}

/// Set one job's state from a step's outcome. Returns whether anything moved.
fn apply_step(task: &mut Task, step: usize, outcome: Option<bool>) -> bool {
    let Some(job) = task.jobs.iter_mut().find(|job| job.from_step == Some(step)) else {
        return false;
    };
    if job.status.is_settled() {
        return false;
    }
    let next = match outcome {
        Some(true) => super::model::JobStatus::Succeeded,
        Some(false) => super::model::JobStatus::Failed,
        // The step ran but the turn did not say how it went. `Queued` would
        // claim it is owed another run; leaving it as it was claims nothing.
        None => return false,
    };
    if job.status == super::model::JobStatus::Queued {
        let _ = job.advance(super::model::JobStatus::Ready);
    }
    if job.status == super::model::JobStatus::Blocked {
        let _ = job.advance(super::model::JobStatus::Ready);
    }
    job.advance(next).is_ok()
}

/// A task as the window draws it.
///
/// The counts are computed here rather than in the client so that a collapsed
/// row and an expanded one cannot disagree about how much is left.
pub fn view(task: &Task) -> TaskView {
    let mut counts = TaskCounts { total: task.jobs.len(), ..TaskCounts::default() };
    for job in &task.jobs {
        match job.status {
            super::model::JobStatus::Succeeded => counts.succeeded += 1,
            super::model::JobStatus::Failed => counts.failed += 1,
            super::model::JobStatus::Running => counts.running += 1,
            super::model::JobStatus::WaitingForApproval => counts.waiting += 1,
            super::model::JobStatus::Blocked => counts.blocked += 1,
            super::model::JobStatus::Skipped | super::model::JobStatus::Cancelled => {
                counts.skipped += 1
            }
            _ => {}
        }
    }

    let jobs: Vec<JobView> = task
        .jobs
        .iter()
        .map(|job| JobView {
            id: job.id.clone(),
            description: job.description.clone(),
            tool: job.tool.clone(),
            status: job.status.as_str().to_string(),
            depends_on: job.depends_on.clone(),
            priority: job.priority,
            attempts: job.attempts,
            max_attempts: job.max_attempts,
            evidence: job.evidence.clone(),
            error: job.error.clone(),
            ms: job.ms,
            approval_preview: job
                .approved_signature
                .as_ref()
                .map(|signature| signature.clone()),
        })
        .collect();

    TaskView {
        id: task.id.clone(),
        session_id: task.session_id.clone(),
        request: task.original_request.clone(),
        objective: task.objective.clone(),
        status: task.status.as_str().to_string(),
        jobs,
        requirements: task
            .requirements
            .iter()
            .map(|requirement| RequirementView {
                id: requirement.id.clone(),
                text: requirement.text.clone(),
                met: requirement.met,
                evidence: requirement.evidence.clone(),
            })
            .collect(),
        counts,
        budget: TaskBudgetView {
            wall_secs: task.budget.wall_secs,
            model_calls: task.budget.model_calls,
            tool_ops: task.budget.tool_ops,
            verifications: task.budget.verifications,
            spent_wall_ms: task.spend.wall_ms,
            spent_model_calls: task.spend.model_calls,
            spent_tool_ops: task.spend.tool_ops,
            spent_verifications: task.spend.verifications,
            segments: task.spend.segments,
        },
        blocked_on: blocked_on(task),
        created_at: task.created_at,
        updated_at: task.updated_at,
    }
}

/// Why nothing is happening, in the one line a collapsed row has room for.
fn blocked_on(task: &Task) -> String {
    let waiting: Vec<&Job> = task
        .jobs
        .iter()
        .filter(|job| job.status == super::model::JobStatus::WaitingForApproval)
        .collect();
    if let Some(job) = waiting.first() {
        return format!("waiting for approval: {}", job.description);
    }
    let uncertain: Vec<&Job> = task
        .jobs
        .iter()
        .filter(|job| job.status == super::model::JobStatus::Interrupted)
        .collect();
    if let Some(job) = uncertain.first() {
        return format!("outcome unknown: {}", job.description);
    }
    if let Some(job) = task.jobs.iter().find(|job| job.status == super::model::JobStatus::Failed) {
        return format!("failed: {}", job.description);
    }
    String::new()
}

#[cfg(test)]
mod tests {
    use super::*;
    use jynuu_protocol::TaskAction;
    use serde_json::json;
    use std::sync::mpsc;

    fn scratch() -> PathBuf {
        let root = std::env::temp_dir().join(format!("jynuu-svc-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    fn service(data: &Path) -> (Arc<TaskService>, mpsc::Receiver<TaskView>) {
        let (tx, rx) = mpsc::channel();
        let tx = Mutex::new(tx);
        let notify: Notify = Arc::new(move |view| {
            let _ = tx.lock().unwrap().send(view);
        });
        (Arc::new(TaskService::open(data, data.to_path_buf(), notify)), rx)
    }

    fn job(id: &str, tool: &str, args: serde_json::Value) -> Job {
        let mut job = Job::call("t", tool, args, id);
        job.id = id.to_string();
        job
    }

    #[test]
    fn a_view_counts_the_jobs_it_lists() {
        let data = scratch();
        let (service, _events) = service(&data);
        let id = service.create("s1", "three reads");
        service
            .add_jobs(
                &id,
                vec![
                    job("a", "read", json!({"path": "a.md"})),
                    job("b", "read", json!({"path": "b.md"})),
                    job("c", "read", json!({"path": "c.md"})),
                ],
            )
            .unwrap();
        let view = service.view(&id).expect("the task is there");
        assert_eq!(view.counts.total, 3);
        assert_eq!(view.jobs.len(), 3);
        assert_eq!(view.status, "created");
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn pause_and_resume_are_recorded_and_announced() {
        let data = scratch();
        let (service, events) = service(&data);
        let id = service.create("s1", "work");
        service.add_jobs(&id, vec![job("a", "read", json!({"path": "a.md"}))]).unwrap();
        while events.try_recv().is_ok() {}

        let paused = service.control(&id, TaskAction::Pause).unwrap().unwrap();
        assert_eq!(paused.status, "paused");
        let resumed = service.control(&id, TaskAction::Resume).unwrap().unwrap();
        assert_eq!(resumed.status, "running");

        let announced: Vec<String> =
            events.try_iter().map(|view| view.status).collect();
        assert!(announced.contains(&"paused".to_string()), "a pause is broadcast");
        assert!(announced.contains(&"running".to_string()), "a resume is broadcast");
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn reload_reads_the_file_rather_than_the_map() {
        let data = scratch();
        let (service, _events) = service(&data);
        let id = service.create("s1", "work");
        service.add_jobs(&id, vec![job("a", "read", json!({"path": "a.md"}))]).unwrap();

        // Change the file behind the service's back, the way a second process
        // or a hand-edit would.
        let mut task = store::load(service.root(), &id).unwrap();
        task.objective = "changed on disk".to_string();
        store::save(service.root(), &mut task).unwrap();

        let reloaded = service.control(&id, TaskAction::Reload).unwrap().unwrap();
        assert_eq!(reloaded.objective, "changed on disk");
        let _ = std::fs::remove_dir_all(&data);
    }

    #[test]
    fn a_cancelled_task_reports_cancelled_and_refuses_a_resume() {
        let data = scratch();
        let (service, _events) = service(&data);
        let id = service.create("s1", "work");
        service.add_jobs(&id, vec![job("a", "read", json!({"path": "a.md"}))]).unwrap();
        let view = service.control(&id, TaskAction::Cancel).unwrap().unwrap();
        assert_eq!(view.status, "cancelled");
        assert!(service.control(&id, TaskAction::Resume).is_err());
        let _ = std::fs::remove_dir_all(&data);
    }
}
