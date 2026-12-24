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
//!
//! The job list is written to `<data_dir>/background/jobs.json` after every
//! change, so a restart does not forget a command the user started. A job
//! that was still running when the app stopped is settled as `Interrupted` on
//! the next start: the process that waited on it is gone, so its exit code can
//! never be read, and the output file it wrote is kept as its result. A
//! settled job that was never delivered still waits for its session, so the
//! conversation hears about it on the next turn.

use jynuu_core::config::{BACKGROUND_DIR, BACKGROUND_JOBS_KEEP, SHELL_PREVIEW_CHARS};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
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
    /// The app stopped while the command was running. The waiter that would
    /// have recorded its exit code died with the app; the output file remains.
    Interrupted,
}

impl BackgroundStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::Interrupted => "interrupted",
        }
    }

    /// Read a status back from the job file. An unknown word is `None`, so a
    /// record written by a newer build is not loaded as a guess.
    fn parse(value: &str) -> Option<Self> {
        match value {
            "running" => Some(Self::Running),
            "completed" => Some(Self::Completed),
            "failed" => Some(Self::Failed),
            "cancelled" => Some(Self::Cancelled),
            "interrupted" => Some(Self::Interrupted),
            _ => None,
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
    pub started_at: SystemTime,
    pub finished_at: Option<SystemTime>,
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
    /// Where the job list is persisted, when this registry must survive a
    /// restart. `None` is the in-memory registry of a test or a bare tool.
    store: Option<PathBuf>,
    /// Serialises saves, so an older snapshot can never land after a newer one.
    save: Mutex<()>,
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
            store: None,
            save: Mutex::new(()),
        }
    }
}

impl BackgroundCommands {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    /// Open the registry for a data directory and restore what the last
    /// process left there.
    ///
    /// A job still marked running has lost the waiter that would have recorded
    /// its exit code, so it is settled as `Interrupted` with the preview its
    /// output file holds. A corrupt file is moved aside rather than taking the
    /// registry - and with it the app - down.
    pub fn open(data_dir: &Path) -> Arc<Self> {
        let registry = Arc::new(Self {
            store: Some(data_dir.join(BACKGROUND_DIR).join("jobs.json")),
            ..Self::default()
        });
        registry.load();
        registry
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn load(&self) {
        let Some(path) = self.store.clone() else { return };
        let Ok(bytes) = std::fs::read(&path) else { return };
        let saved: Vec<SavedJob> = match serde_json::from_slice(&bytes) {
            Ok(saved) => saved,
            Err(error) => {
                tracing::warn!(
                    "could not read background jobs from {}: {error}",
                    path.display()
                );
                let _ = std::fs::rename(&path, path.with_extension("json.corrupt"));
                return;
            }
        };
        let mut jobs = Vec::new();
        let mut repaired = false;
        for entry in saved {
            let Some(status) = BackgroundStatus::parse(&entry.status) else {
                continue;
            };
            let mut job = entry.into_job(status);
            if job.status == BackgroundStatus::Running {
                job.status = BackgroundStatus::Interrupted;
                job.exit_code = None;
                job.finished_at = Some(SystemTime::now());
                job.output = Some(output_preview(&job));
                job.summary = format!(
                    "`{}` was interrupted when the app stopped; output is in {}",
                    jynuu_core::json::clip(&job.command, 120),
                    job.output_path
                );
                job.message = notification_text(&job);
                repaired = true;
            } else if job.message.is_empty() {
                job.message = notification_text(&job);
            }
            jobs.push(job);
        }
        prune(&mut jobs);
        self.lock().jobs = jobs;
        if repaired {
            self.persist();
        }
    }

    /// Write the job list to disk. A registry without a store does nothing; a
    /// failed write is a warning, not a failed command: the work is in the
    /// workspace and the file is bookkeeping.
    fn persist(&self) {
        let Some(path) = self.store.clone() else { return };
        let _guard = self.save.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let saved: Vec<SavedJob> = self.lock().jobs.iter().map(SavedJob::from_job).collect();
        let Ok(json) = serde_json::to_vec_pretty(&saved) else {
            return;
        };
        let write = (|| -> std::io::Result<()> {
            if let Some(dir) = path.parent() {
                std::fs::create_dir_all(dir)?;
            }
            let temp = path.with_extension("json.tmp");
            {
                use std::io::Write;
                let mut file = std::fs::File::create(&temp)?;
                file.write_all(&json)?;
                file.sync_all()?;
            }
            std::fs::rename(&temp, &path)
        })();
        if let Err(error) = write {
            tracing::warn!(
                "could not save background jobs to {}: {error}",
                path.display()
            );
            let _ = std::fs::remove_file(path.with_extension("json.tmp"));
        }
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
            started_at: SystemTime::now(),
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
            prune(&mut inner.jobs);
            inner.change.clone()
        };
        self.persist();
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
            let now = SystemTime::now();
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
        self.persist();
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
            self.persist();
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
        let taken = {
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
        };
        if !taken.is_empty() {
            self.persist();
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
        let claimed = {
            let mut inner = self.lock();
            let Some(job) = inner.jobs.iter_mut().find(|job| job.id == id) else {
                return false;
            };
            if !job.status.is_finished() || job.silent || job.claimed || job.delivered {
                return false;
            }
            job.delivered = true;
            true
        };
        if claimed {
            self.persist();
        }
        claimed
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

            let (taken, running) = {
                let mut inner = self.lock();
                take_waiting(&mut inner, scope)
            };
            if !taken.is_empty() {
                self.persist();
                return WaitOutcome::Finished(taken);
            }
            if running.is_empty() {
                return WaitOutcome::NothingRunning;
            }
            if tokio::time::Instant::now() >= deadline {
                return WaitOutcome::TimedOut { running };
            }

            if tokio::time::timeout_at(deadline, &mut notified).await.is_err() {
                // One last pass claims anything that settled as the window
                // closed; otherwise the timeout is reported.
                let (taken, running) = {
                    let mut inner = self.lock();
                    take_waiting(&mut inner, scope)
                };
                if !taken.is_empty() {
                    self.persist();
                    return WaitOutcome::Finished(taken);
                }
                return WaitOutcome::TimedOut { running };
            }
        }
    }
}

/// Take the settled jobs of `scope` that nobody has delivered, marking them
/// claimed and delivered, and list the jobs still running with their elapsed
/// time.
fn take_waiting(
    inner: &mut Inner,
    scope: Option<&str>,
) -> (Vec<BackgroundFinished>, Vec<RunningJob>) {
    let mut taken = Vec::new();
    let mut running = Vec::new();
    let now = SystemTime::now();
    for job in inner.jobs.iter_mut() {
        if job.session_id.as_deref() != scope {
            continue;
        }
        match job.status {
            BackgroundStatus::Running => running.push(RunningJob {
                id: job.id.clone(),
                command: job.command.clone(),
                elapsed_ms: now
                    .duration_since(job.started_at)
                    .unwrap_or_default()
                    .as_millis() as u64,
            }),
            _ => {
                // A job cancelled through `cancel` is silent: that call's
                // result was the last word on it, so a wait neither repeats it
                // nor treats it as running.
                if !job.claimed && !job.delivered && !job.silent {
                    job.claimed = true;
                    job.delivered = true;
                    taken.push(finished_from(job));
                }
            }
        }
    }
    (taken, running)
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
        .unwrap_or_else(SystemTime::now)
        .duration_since(job.started_at)
        .unwrap_or_default()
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
        BackgroundStatus::Interrupted => "interrupted when the app stopped".to_string(),
        BackgroundStatus::Running => "running".to_string(),
    }
}

fn notification_text(job: &BackgroundJob) -> String {
    let took = format_duration(
        job.finished_at
            .unwrap_or_else(SystemTime::now)
            .duration_since(job.started_at)
            .unwrap_or_default()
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

/// Keep the newest `BACKGROUND_JOBS_KEEP` settled records; a running job is
/// never dropped, because its record is what lets a restart settle it.
fn prune(jobs: &mut Vec<BackgroundJob>) {
    let settled = jobs.iter().filter(|job| job.status.is_finished()).count();
    let mut excess = settled.saturating_sub(BACKGROUND_JOBS_KEEP);
    if excess == 0 {
        return;
    }
    jobs.retain(|job| {
        if excess > 0 && job.status.is_finished() {
            excess -= 1;
            false
        } else {
            true
        }
    });
}

/// The output file a command wrote, clipped the way a preview is clipped, for
/// a job whose waiter is gone. A missing file is empty output, not an error.
fn output_preview(job: &BackgroundJob) -> String {
    let path = job.workspace.join(&job.output_path);
    let Ok(bytes) = std::fs::read(&path) else {
        return String::new();
    };
    let text = String::from_utf8_lossy(&bytes);
    jynuu_core::json::clip_ends(text.trim_end(), SHELL_PREVIEW_CHARS)
}

fn epoch_ms(time: SystemTime) -> u64 {
    time.duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis() as u64)
        .unwrap_or(0)
}

fn from_epoch_ms(ms: u64) -> SystemTime {
    UNIX_EPOCH + Duration::from_millis(ms)
}

/// One background job as `jobs.json` stores it.
///
/// Times are epoch milliseconds rather than `Instant`, which has no meaning
/// across processes. Everything a reopened registry needs to keep offering
/// the result is here; the cancellation token and the waiter are process
/// handles and are not persisted.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct SavedJob {
    id: String,
    command: String,
    workspace: String,
    #[serde(default)]
    session_id: Option<String>,
    output_path: String,
    status: String,
    #[serde(default)]
    exit_code: Option<i32>,
    started_ms: u64,
    #[serde(default)]
    finished_ms: Option<u64>,
    #[serde(default)]
    output: Option<String>,
    #[serde(default)]
    summary: String,
    #[serde(default)]
    message: String,
    #[serde(default)]
    claimed: bool,
    #[serde(default)]
    delivered: bool,
    #[serde(default)]
    silent: bool,
}

impl SavedJob {
    fn from_job(job: &BackgroundJob) -> Self {
        Self {
            id: job.id.clone(),
            command: job.command.clone(),
            workspace: job.workspace.display().to_string(),
            session_id: job.session_id.clone(),
            output_path: job.output_path.clone(),
            status: job.status.as_str().to_string(),
            exit_code: job.exit_code,
            started_ms: epoch_ms(job.started_at),
            finished_ms: job.finished_at.map(epoch_ms),
            output: job.output.clone(),
            summary: job.summary.clone(),
            message: job.message.clone(),
            claimed: job.claimed,
            delivered: job.delivered,
            silent: job.silent,
        }
    }

    fn into_job(self, status: BackgroundStatus) -> BackgroundJob {
        BackgroundJob {
            id: self.id,
            command: self.command,
            workspace: PathBuf::from(self.workspace),
            session_id: self.session_id,
            output_path: self.output_path,
            status,
            exit_code: self.exit_code,
            started_at: from_epoch_ms(self.started_ms),
            finished_at: self.finished_ms.map(from_epoch_ms),
            output: self.output,
            summary: self.summary,
            message: self.message,
            claimed: self.claimed,
            delivered: self.delivered,
            silent: self.silent,
        }
    }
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

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "jynuu-background-{name}-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn settle(registry: &BackgroundCommands, id: &str, status: BackgroundStatus, output: &str) {
        registry.finish(
            id,
            BackgroundOutcome {
                status,
                exit_code: matches!(status, BackgroundStatus::Completed).then_some(0),
                output: output.to_string(),
                summary: format!("`{id}` settled"),
            },
        );
    }

    /// The job list is a file under the data dir, not process memory: a new
    /// registry over the same folder still knows the command and its result.
    #[test]
    fn a_finished_job_survives_a_restart_with_its_output() {
        let dir = temp_dir("survive");
        let registry = BackgroundCommands::open(&dir);
        start(&registry, "sh_keep", Some("ses_1"));
        settle(
            &registry,
            "sh_keep",
            BackgroundStatus::Completed,
            "all tests passed\n",
        );
        drop(registry);

        let reopened = BackgroundCommands::open(&dir);
        let jobs = reopened.list();
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].id, "sh_keep");
        assert_eq!(jobs[0].status, BackgroundStatus::Completed);
        assert_eq!(jobs[0].exit_code, Some(0));
        assert_eq!(jobs[0].output.as_deref(), Some("all tests passed\n"));
        assert!(jobs[0].message.contains("all tests passed"));
        assert!(!jobs[0].delivered, "an undelivered result is still owed");
        assert_eq!(
            reopened.next_undelivered().map(|job| job.id),
            Some("sh_keep".to_string()),
            "the conversation still hears about it after the restart"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A job that was running when the app stopped has no waiter any more, so
    /// the next start settles it as interrupted and keeps what its output file
    /// holds. The status is not reset to running on a second restart.
    #[test]
    fn a_job_running_at_shutdown_is_interrupted_with_its_output_file() {
        let dir = temp_dir("interrupted");
        let registry = BackgroundCommands::open(&dir);
        let workspace = dir.join("workspace");
        std::fs::create_dir_all(workspace.join(".jynuu/shell-output")).unwrap();
        std::fs::write(
            workspace.join(".jynuu/shell-output/sh_long.out"),
            "compiling...\nerror: linker failed\n",
        )
        .unwrap();
        registry.start(BackgroundStart {
            id: "sh_long".to_string(),
            command: "cargo build".to_string(),
            workspace: workspace.clone(),
            session_id: Some("ses_1".to_string()),
            output_path: ".jynuu/shell-output/sh_long.out".to_string(),
            cancel: CancellationToken::new(),
        });
        drop(registry);

        let reopened = BackgroundCommands::open(&dir);
        let jobs = reopened.list();
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].status, BackgroundStatus::Interrupted);
        assert!(
            jobs[0].status.is_finished(),
            "nothing is waiting on a lost job"
        );
        assert_eq!(jobs[0].exit_code, None);
        assert!(
            jobs[0]
                .output
                .as_deref()
                .unwrap_or("")
                .contains("linker failed"),
            "the output file is the result: {:?}",
            jobs[0].output
        );
        assert!(
            jobs[0].message.contains("interrupted when the app stopped"),
            "{}",
            jobs[0].message
        );
        drop(reopened);

        let again = BackgroundCommands::open(&dir);
        assert_eq!(again.list()[0].status, BackgroundStatus::Interrupted);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A result already claimed or delivered is not offered again after a
    /// restart, and a wait finds a recovered result like any other.
    #[tokio::test]
    async fn delivery_flags_survive_a_restart() {
        let dir = temp_dir("delivered");
        let registry = BackgroundCommands::open(&dir);
        start(&registry, "sh_claim", Some("ses_1"));
        settle(&registry, "sh_claim", BackgroundStatus::Completed, "done\n");
        assert!(registry.claim_delivery("sh_claim"));
        drop(registry);

        let reopened = BackgroundCommands::open(&dir);
        assert!(reopened.next_undelivered().is_none(), "claimed once, never again");
        assert!(reopened.take_finished_for(Some("ses_1")).is_empty());

        start(&reopened, "sh_wait", Some("ses_2"));
        settle(&reopened, "sh_wait", BackgroundStatus::Completed, "waited\n");
        drop(reopened);
        let reopened = BackgroundCommands::open(&dir);
        match reopened.wait(Some("ses_2"), Duration::from_secs(1)).await {
            WaitOutcome::Finished(jobs) => {
                assert_eq!(jobs.len(), 1);
                assert_eq!(jobs[0].id, "sh_wait");
                assert_eq!(jobs[0].output, "waited\n");
            }
            other => panic!("expected the finished job, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The list keeps the newest records: a long-lived install does not grow
    /// without a bound, and a running job is never dropped.
    #[test]
    fn the_kept_job_records_are_bounded_and_the_running_one_stays() {
        let registry = BackgroundCommands::new();
        start(&registry, "sh_oldest", None);
        settle(&registry, "sh_oldest", BackgroundStatus::Completed, "old\n");
        for index in 0..BACKGROUND_JOBS_KEEP {
            let id = format!("sh_{index}");
            start(&registry, &id, None);
            settle(&registry, &id, BackgroundStatus::Completed, "ok\n");
        }
        start(&registry, "sh_running", None);
        let jobs = registry.list();
        assert_eq!(jobs.len(), BACKGROUND_JOBS_KEEP + 1, "capped plus the live one");
        assert!(
            jobs.iter().all(|job| job.id != "sh_oldest"),
            "the oldest settled job is gone"
        );
        assert_eq!(jobs.last().map(|job| job.id.as_str()), Some("sh_running"));
        assert!(jobs
            .iter()
            .any(|job| job.id == format!("sh_{}", BACKGROUND_JOBS_KEEP - 1)));
    }

    /// A damaged job file is moved aside and the registry still opens; it does
    /// not fail the app at startup.
    #[test]
    fn a_corrupt_job_file_is_moved_aside() {
        let dir = temp_dir("corrupt");
        let path = dir.join(BACKGROUND_DIR).join("jobs.json");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"{ not json").unwrap();
        let registry = BackgroundCommands::open(&dir);
        assert!(registry.list().is_empty());
        assert!(path.with_extension("json.corrupt").exists(), "kept for a look");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
