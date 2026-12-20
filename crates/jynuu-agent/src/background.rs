//! Background commands: a command that outlives the tool call that started it.
//!
//! A `shell` call that passes `background: true` - or a foreground call
//! that reaches its timeout while still running - is handed here instead of
//! being stopped. The child keeps running with its output streaming to
//! `.jynuu/shell-output/sh_<id>.out`, and when it settles the registry records
//! the exit code and the output preview, tells the window, and wakes whoever is
//! waiting:
//!
//! * a `wait` call inside a running turn returns the result inline and claims
//!   it, so no second copy arrives as a notification;
//! * otherwise the API layer's finish hook resumes the session the command
//!   belongs to (or leaves the result for the running turn's next action, or
//!   the end-of-turn drain).
//!
//! A job cancelled through the `cancel` tool is silent: its cancellation is the
//! last word and no notification or resumed turn follows.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

/// A hook told when a job starts or settles, for the protocol event.
pub type BackgroundChange = Arc<dyn Fn(&BackgroundJob) + Send + Sync>;
/// A hook told when a job settled and nobody is waiting for it inline.
pub type BackgroundFinishedHook = Arc<dyn Fn(BackgroundFinished) + Send + Sync>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackgroundStatus {
    Running,
    Completed,
    Failed,
    Cancelled,
}

impl BackgroundStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    pub fn is_finished(self) -> bool {
        !matches!(self, Self::Running)
    }
}

/// One background command as the registry holds it.
#[derive(Debug, Clone)]
pub struct BackgroundJob {
    pub id: String,
    pub command: String,
    pub workspace: PathBuf,
    pub session_id: Option<String>,
    /// Workspace-relative path of the saved output, e.g.
    /// `.jynuu/shell-output/sh_<id>.out`.
    pub output_path: String,
    pub status: BackgroundStatus,
    pub exit_code: Option<i32>,
    pub started_at: Instant,
    pub finished_at: Option<Instant>,
    /// Preview of the combined output once the job has settled.
    pub output: Option<String>,
    pub summary: String,
    /// The notification text a resumed turn receives, once settled.
    pub message: String,
    /// Set by a `wait` call that returned this job's result inline.
    pub claimed: bool,
    /// Set once a notification or resumed turn has delivered the result.
    pub delivered: bool,
    /// Cancelled through the `cancel` tool: no notification follows.
    pub silent: bool,
}

/// What the shell layer hands the registry when it starts a background job.
pub struct BackgroundStart {
    pub id: String,
    pub command: String,
    pub workspace: PathBuf,
    pub session_id: Option<String>,
    pub output_path: String,
    /// The job's own cancellation token. A background command is not cancelled
    /// by the turn's token: it outlives the turn.
    pub cancel: CancellationToken,
}

/// What the shell layer reports when the job settles.
#[derive(Debug, Clone)]
pub struct BackgroundOutcome {
    pub status: BackgroundStatus,
    pub exit_code: Option<i32>,
    pub output: String,
    pub summary: String,
}

/// A settled job, as delivered to a waiter or a resumed turn.
#[derive(Debug, Clone)]
pub struct BackgroundFinished {
    pub id: String,
    pub command: String,
    pub workspace: PathBuf,
    pub session_id: Option<String>,
    pub status: BackgroundStatus,
    pub exit_code: Option<i32>,
    pub output: String,
    pub output_path: String,
    pub duration_ms: u64,
    pub message: String,
}

/// A job still running when a wait window closes.
#[derive(Debug, Clone)]
pub struct RunningJob {
    pub id: String,
    pub command: String,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone)]
pub enum WaitOutcome {
    Finished(Vec<BackgroundFinished>),
    NothingRunning,
    TimedOut { running: Vec<RunningJob> },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CancelOutcome {
    Cancelled,
    AlreadyFinished,
    Missing,
}

struct Inner {
    jobs: Vec<BackgroundJob>,
    cancels: HashMap<String, CancellationToken>,
    /// Active `wait` calls per session scope (`None` is the scope of a job
    /// started without a session, as in unit tests).
    waiters: HashMap<Option<String>, usize>,
    change: Option<BackgroundChange>,
    finished: Option<BackgroundFinishedHook>,
}

pub struct BackgroundCommands {
    inner: Mutex<Inner>,
    notify: Notify,
}

impl Default for BackgroundCommands {
    fn default() -> Self {
        Self {
            inner: Mutex::new(Inner {
                jobs: Vec::new(),
                cancels: HashMap::new(),
                waiters: HashMap::new(),
                change: None,
                finished: None,
            }),
            notify: Notify::new(),
        }
    }
}

impl BackgroundCommands {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Install the listener that mirrors starts and completions onto the wire.
    pub fn set_change_listener(&self, listener: BackgroundChange) {
        self.lock().change = Some(listener);
    }

    /// Install the hook that resumes a session when a job settles unclaimed.
    pub fn set_finish_hook(&self, hook: BackgroundFinishedHook) {
        self.lock().finished = Some(hook);
    }

    /// Register a running job and announce it. The caller spawns the detached
    /// waiter that will call `finish`.
    pub fn start(&self, start: BackgroundStart) -> BackgroundJob {
        let summary = format!(
            "`{}` is running in the background ({})",
            jynuu_core::json::clip(&start.command, 120),
            start.id
        );
        let job = BackgroundJob {
            id: start.id,
            command: start.command,
            workspace: start.workspace,
            session_id: start.session_id,
            output_path: start.output_path,
            status: BackgroundStatus::Running,
            exit_code: None,
            started_at: Instant::now(),
            finished_at: None,
            output: None,
            summary,
            message: String::new(),
            claimed: false,
            delivered: false,
            silent: false,
        };
        let listener = {
            let mut inner = self.lock();
            inner.cancels.insert(job.id.clone(), start.cancel);
            inner.jobs.push(job.clone());
            inner.change.clone()
        };
        if let Some(listener) = listener {
            listener(&job);
        }
        job
    }

    /// Record that a job settled, announce it, and notify the finish hook when
    /// no waiter has claimed it and it was not cancelled silently.
    pub fn finish(&self, id: &str, outcome: BackgroundOutcome) -> Option<BackgroundFinished> {
        let (snapshot, finished, hook) = {
            let mut inner = self.lock();
            let index = inner.jobs.iter().position(|job| job.id == id)?;
            if inner.jobs[index].status.is_finished() {
                return None;
            }
            inner.cancels.remove(id);
            let now = Instant::now();
            // Read the scope and the waiter count before the job is borrowed,
            // so the two locks inside `inner` are not held at once.
            let scope = inner.jobs[index].session_id.clone();
            let waiting = inner.waiters.get(&scope).copied().unwrap_or(0) > 0;
            let job = &mut inner.jobs[index];
            job.status = outcome.status;
            job.exit_code = outcome.exit_code;
            job.output = Some(outcome.output);
            job.summary = outcome.summary;
            job.finished_at = Some(now);
            job.message = notification_text(job);
            let snapshot = job.clone();
            let finished = finished_from(job);
            let hook = if job.silent || job.claimed || waiting {
                None
            } else {
                inner.finished.clone()
            };
            (snapshot, finished, hook)
        };
        self.notify.notify_waiters();
        if let Some(listener) = self.lock().change.clone() {
            listener(&snapshot);
        }
        if let Some(hook) = hook {
            hook(finished.clone());
        }
        Some(finished)
    }

    /// Cancel a running job by id. Only the caller's own scope is visible; a
    /// job that already settled is reported as finished, and a running one is
    /// marked silent before its token fires so no notification follows.
    pub fn cancel(&self, scope: Option<&str>, id: &str) -> CancelOutcome {
        let token = {
            let mut inner = self.lock();
            let Some(index) = inner
                .jobs
                .iter()
                .position(|job| job.id == id && job.session_id.as_deref() == scope)
            else {
                return CancelOutcome::Missing;
            };
            let job = &mut inner.jobs[index];
            if job.status != BackgroundStatus::Running {
                return CancelOutcome::AlreadyFinished;
            }
            job.silent = true;
            inner.cancels.get(id).cloned()
        };
        if let Some(token) = token {
            token.cancel();
            CancelOutcome::Cancelled
        } else {
            CancelOutcome::Missing
        }
    }

    /// File names of the output files still being written, so pruning a new
    /// command's directory never deletes a running job's output.
    pub fn running_output_files(&self) -> Vec<String> {
        let inner = self.lock();
        inner
            .jobs
            .iter()
            .filter(|job| job.status == BackgroundStatus::Running)
            .filter_map(|job| job.output_path.rsplit('/').next().map(str::to_string))
            .collect()
    }

    /// Every job the registry knows about, oldest first.
    pub fn list(&self) -> Vec<BackgroundJob> {
        self.lock().jobs.clone()
    }

    /// Take the settled jobs of one session that no notification or wait has
    /// claimed yet, marking them delivered. Called by the running loop at its
    /// next action so a completion that lands mid-turn reaches the model
    /// without a second turn.
    pub fn take_finished_for(&self, session_id: Option<&str>) -> Vec<BackgroundFinished> {
        let mut inner = self.lock();
        let mut taken = Vec::new();
        for job in inner.jobs.iter_mut() {
            if job.session_id.as_deref() != session_id
                || !job.status.is_finished()
                || job.silent
                || job.claimed
                || job.delivered
            {
                continue;
            }
            job.claimed = true;
            job.delivered = true;
            taken.push(finished_from(job));
        }
        taken
    }

    /// The oldest settled job that is still owed a notification, without
    /// claiming it. `claim_delivery` is what settles the race between the
    /// finish hook and the end-of-turn drain.
    pub fn next_undelivered(&self) -> Option<BackgroundFinished> {
        let inner = self.lock();
        inner
            .jobs
            .iter()
            .find(|job| {
                job.status.is_finished() && !job.silent && !job.claimed && !job.delivered
            })
            .map(finished_from)
    }

    /// Claim a settled job for delivery. False when it was already claimed by
    /// a wait, delivered by another path, cancelled silently, or still running.
    pub fn claim_delivery(&self, id: &str) -> bool {
        let mut inner = self.lock();
        let Some(job) = inner.jobs.iter_mut().find(|job| job.id == id) else {
            return false;
        };
        if !job.status.is_finished() || job.silent || job.claimed || job.delivered {
            return false;
        }
        job.delivered = true;
        true
    }

    /// Block until a job in this scope settles or the window closes. Settled
    /// jobs are claimed here, so no notification is sent for a result this call
    /// returns inline.
    pub async fn wait(&self, scope: Option<&str>, timeout: Duration) -> WaitOutcome {
        let deadline = tokio::time::Instant::now() + timeout;
        let key = scope.map(str::to_string);
        {
            let mut inner = self.lock();
            *inner.waiters.entry(key.clone()).or_insert(0) += 1;
        }
        // Decrement on every exit, including a cancelled wait future: a
        // leaked waiter count would make every later finish think someone is
        // waiting and skip the notification.
        let _guard = WaiterGuard { registry: self, key };
        self.wait_inner(scope, deadline).await
    }

    async fn wait_inner(&self, scope: Option<&str>, deadline: tokio::time::Instant) -> WaitOutcome {
        loop {
            // Register for the next wake before checking state so a finish
            // between the check and the sleep cannot be missed.
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            {
                let mut inner = self.lock();
                let mut taken = Vec::new();
                let mut running = Vec::new();
                let now = Instant::now();
                for job in inner.jobs.iter_mut() {
                    if job.session_id.as_deref() != scope {
                        continue;
                    }
                    match job.status {
                        BackgroundStatus::Running => running.push(RunningJob {
                            id: job.id.clone(),
                            command: job.command.clone(),
                            elapsed_ms: now.duration_since(job.started_at).as_millis() as u64,
                        }),
                        _ => {
                            // A job cancelled through `cancel` is silent: that
                            // call's result was the last word on it, so a wait
                            // neither repeats it nor treats it as running.
                            if !job.claimed && !job.delivered && !job.silent {
                                job.claimed = true;
                                job.delivered = true;
                                taken.push(finished_from(job));
                            }
                        }
                    }
                }
                if !taken.is_empty() {
                    return WaitOutcome::Finished(taken);
                }
                if running.is_empty() {
                    return WaitOutcome::NothingRunning;
                }
                if tokio::time::Instant::now() >= deadline {
                    return WaitOutcome::TimedOut { running };
                }
            }

            if tokio::time::timeout_at(deadline, &mut notified).await.is_err() {
                // One last pass claims anything that settled as the window
                // closed; otherwise the timeout is reported.
                let mut inner = self.lock();
                let mut taken = Vec::new();
                let mut running = Vec::new();
                let now = Instant::now();
                for job in inner.jobs.iter_mut() {
                    if job.session_id.as_deref() != scope {
                        continue;
                    }
                    match job.status {
                        BackgroundStatus::Running => running.push(RunningJob {
                            id: job.id.clone(),
                            command: job.command.clone(),
                            elapsed_ms: now.duration_since(job.started_at).as_millis() as u64,
                        }),
                        _ => {
                            if !job.claimed && !job.delivered && !job.silent {
                                job.claimed = true;
                                job.delivered = true;
                                taken.push(finished_from(job));
                            }
                        }
                    }
                }
                if !taken.is_empty() {
                    return WaitOutcome::Finished(taken);
                }
                return WaitOutcome::TimedOut { running };
            }
        }
    }
}

struct WaiterGuard<'a> {
    registry: &'a BackgroundCommands,
    key: Option<String>,
}

impl Drop for WaiterGuard<'_> {
    fn drop(&mut self) {
        let mut inner = self.registry.lock();
        if let Some(count) = inner.waiters.get_mut(&self.key) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                inner.waiters.remove(&self.key);
            }
        }
    }
}

fn finished_from(job: &BackgroundJob) -> BackgroundFinished {
    let duration_ms = job
        .finished_at
        .unwrap_or_else(Instant::now)
        .saturating_duration_since(job.started_at)
        .as_millis() as u64;
    BackgroundFinished {
        id: job.id.clone(),
        command: job.command.clone(),
        workspace: job.workspace.clone(),
        session_id: job.session_id.clone(),
        status: job.status,
        exit_code: job.exit_code,
        output: job.output.clone().unwrap_or_default(),
        output_path: job.output_path.clone(),
        duration_ms,
        message: job.message.clone(),
    }
}

pub fn format_duration(ms: u64) -> String {
    if ms < 1_000 {
        format!("{ms}ms")
    } else if ms < 60_000 {
        format!("{:.1}s", ms as f64 / 1_000.0)
    } else {
        let total = ms / 1_000;
        format!("{}m {}s", total / 60, total % 60)
    }
}

fn status_phrase(status: BackgroundStatus, exit_code: Option<i32>) -> String {
    match status {
        BackgroundStatus::Completed => match exit_code {
            Some(0) | None => "completed".to_string(),
            Some(code) => format!("completed with exit code {code}"),
        },
        BackgroundStatus::Failed => match exit_code {
            Some(code) => format!("failed with exit code {code}"),
            None => "failed (terminated by a signal)".to_string(),
        },
        BackgroundStatus::Cancelled => "cancelled".to_string(),
        BackgroundStatus::Running => "running".to_string(),
    }
}

fn notification_text(job: &BackgroundJob) -> String {
    let took = format_duration(
        job.finished_at
            .unwrap_or_else(Instant::now)
            .saturating_duration_since(job.started_at)
            .as_millis() as u64,
    );
    let status = status_phrase(job.status, job.exit_code);
    let output = job.output.as_deref().unwrap_or("").trim_end();
    let body = if output.is_empty() { "(no output)" } else { output };
    format!(
        "Background command `{}` finished: {status} (shell ID: {}, took {took}).\n\
         Output saved to: {}\n\n\
         Output:\n{body}\n\n\
         This is an automatic notification that the background command you started has finished. \
         Continue the task: use this result to decide the next step, or answer the user's request.",
        jynuu_core::json::clip(&job.command, 160),
        job.id,
        job.output_path,
    )
}

/// How a `wait` call renders one settled job inline.
pub fn render_wait_result(job: &BackgroundFinished) -> String {
    let status = status_phrase(job.status, job.exit_code);
    let took = format_duration(job.duration_ms);
    let output = job.output.trim_end();
    let body = if output.is_empty() { "(no output)" } else { output };
    format!(
        "Job {} ({status}, took {took}): `{}`\nOutput saved to: {}\n\n{body}",
        job.id,
        jynuu_core::json::clip(&job.command, 120),
        job.output_path,
    )
}

/// How a `wait` call renders the jobs still running when its window closes.
pub fn render_running(running: &[RunningJob]) -> String {
    let mut out = String::from("Still running:");
    for job in running {
        out.push_str(&format!(
            "\n- {} (`{}`, running for {})",
            job.id,
            jynuu_core::json::clip(&job.command, 60),
            format_duration(job.elapsed_ms)
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn start(registry: &Arc<BackgroundCommands>, id: &str, scope: Option<&str>) -> CancellationToken {
        let cancel = CancellationToken::new();
        registry.start(BackgroundStart {
            id: id.to_string(),
            command: "sleep 1".to_string(),
            workspace: PathBuf::from("."),
            session_id: scope.map(str::to_string),
            output_path: format!(".jynuu/shell-output/{id}.out"),
            cancel: cancel.clone(),
        });
        cancel
    }

    #[tokio::test]
    async fn a_finished_job_notifies_once_and_a_waiter_claims_it_instead() {
        let registry = BackgroundCommands::new();
        let notified = Arc::new(Mutex::new(Vec::<String>::new()));
        let seen = notified.clone();
        registry.set_finish_hook(Arc::new(move |job| {
            seen.lock().unwrap().push(job.id.clone());
        }));
        start(&registry, "sh_a", Some("ses_1"));
        let finished = registry
            .finish(
                "sh_a",
                BackgroundOutcome {
                    status: BackgroundStatus::Completed,
                    exit_code: Some(0),
                    output: "done\n".to_string(),
                    summary: "ok".to_string(),
                },
            )
            .expect("the job settles");
        assert!(finished.message.contains("Background command"));
        assert_eq!(notified.lock().unwrap().as_slice(), ["sh_a"]);
        // The hook is told, but it is the resume path that claims the result:
        // a hook that finds the run slot busy leaves it undelivered for the
        // end-of-turn drain, so the registry cannot mark it delivered here.
        assert!(
            registry.claim_delivery("sh_a"),
            "a hooked result stays claimable until the resume takes it"
        );
        assert!(!registry.claim_delivery("sh_a"), "and only once");

        start(&registry, "sh_b", Some("ses_1"));
        let wait = registry.wait(Some("ses_1"), Duration::from_secs(1));
        let finisher = registry.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            finisher.finish(
                "sh_b",
                BackgroundOutcome {
                    status: BackgroundStatus::Completed,
                    exit_code: Some(0),
                    output: "waited\n".to_string(),
                    summary: "ok".to_string(),
                },
            );
        });
        match wait.await {
            WaitOutcome::Finished(jobs) => {
                assert_eq!(jobs.len(), 1);
                assert_eq!(jobs[0].id, "sh_b");
                assert_eq!(jobs[0].output, "waited\n");
            }
            other => panic!("expected the finished job, got {other:?}"),
        }
        assert_eq!(
            notified.lock().unwrap().as_slice(),
            ["sh_a"],
            "a waited result is not notified a second time"
        );
    }

    #[tokio::test]
    async fn a_cancelled_job_is_silent_and_a_wait_with_nothing_running_says_so() {
        let registry = BackgroundCommands::new();
        let notified = Arc::new(Mutex::new(0usize));
        let seen = notified.clone();
        registry.set_finish_hook(Arc::new(move |_| {
            *seen.lock().unwrap() += 1;
        }));
        let cancel = start(&registry, "sh_c", None);
        assert_eq!(registry.cancel(None, "sh_c"), CancelOutcome::Cancelled);
        assert!(cancel.is_cancelled());
        registry.finish(
            "sh_c",
            BackgroundOutcome {
                status: BackgroundStatus::Cancelled,
                exit_code: None,
                output: String::new(),
                summary: "cancelled".to_string(),
            },
        );
        assert_eq!(*notified.lock().unwrap(), 0, "cancel is the last word");
        assert_eq!(registry.cancel(None, "sh_c"), CancelOutcome::AlreadyFinished);
        assert_eq!(registry.cancel(None, "sh_missing"), CancelOutcome::Missing);
        assert!(matches!(
            registry.wait(None, Duration::from_millis(10)).await,
            WaitOutcome::NothingRunning
        ));
    }

    #[tokio::test]
    async fn a_wait_window_that_closes_reports_the_jobs_still_running() {
        let registry = BackgroundCommands::new();
        start(&registry, "sh_long", Some("ses_2"));
        match registry.wait(Some("ses_2"), Duration::from_millis(20)).await {
            WaitOutcome::TimedOut { running } => {
                assert_eq!(running.len(), 1);
                assert_eq!(running[0].id, "sh_long");
            }
            other => panic!("expected a timeout, got {other:?}"),
        }
    }
}
