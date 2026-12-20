//! What survives a process that is killed mid-job.
//!
//! Every other test in this repository runs in one process, which means every
//! other test about recovery is really a test about a *state* rather than about
//! a *crash*. This one starts a child, lets it reach the moment where a job is
//! committed as `Running` and its tool is executing, and then lets it call
//! `abort()`. Nothing is flushed, no destructor runs, and the next process
//! finds whatever was on disk.
//!
//! The order of the assertions is the point:
//!
//! 1. the dead process left the job `Running` - proof that the scheduler
//!    commits *before* it executes, which is what makes recovery possible;
//! 2. recovery renames it `Interrupted` rather than guessing either way;
//! 3. the job that had already succeeded is untouched;
//! 4. a resume runs the interrupted job and does not repeat the finished one.
//!
//! A test that only asserted (4) would pass against a design that re-ran
//! everything from scratch.

use jynuu_agent::task::{
    run_task_segment, Job, JobExecutor, JobOutcome, JobStatus, SchedulerConfig, TaskManager,
    TaskStatus,
};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use tokio_util::sync::CancellationToken;

fn scratch(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "jynuu-crash-{name}-{}",
        uuid::Uuid::new_v4()
    ));
    std::fs::create_dir_all(&root).unwrap();
    root
}

/// Run the child until it dies, and return the task id it printed.
fn crash_a_process(data: &Path, workspace: &Path, tool: &str) -> String {
    let child = Command::new(env!("CARGO_BIN_EXE_task-crash"))
        .arg("--data")
        .arg(data)
        .arg("--workspace")
        .arg(workspace)
        .arg("--tool")
        .arg(tool)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("the crash helper starts");

    let id = String::from_utf8_lossy(&child.stdout).trim().to_string();
    assert!(
        !child.status.success(),
        "the helper must die, not exit cleanly: {:?}",
        child.status
    );
    assert!(
        !id.is_empty(),
        "the helper names its task before it dies; stderr: {}",
        String::from_utf8_lossy(&child.stderr)
    );
    id
}

#[test]
fn a_process_killed_mid_job_leaves_recoverable_state() {
    let data = scratch("data");
    let workspace = scratch("workspace");
    let id = crash_a_process(&data, &workspace, "command");

    // (1) What the dead process left behind, read without any recovery having
    // run. This is the assertion that proves the pre-execution commit exists.
    let as_left = TaskManager::open(&data);
    let task = as_left.get(&id).expect("the task survived the process");
    assert_eq!(task.status, TaskStatus::Running, "the task was mid-segment");
    let read = task.jobs.iter().find(|job| job.id == "read").unwrap();
    assert_eq!(read.status, JobStatus::Succeeded, "the finished job was committed");
    let write = task.jobs.iter().find(|job| job.id == "crash").unwrap();
    assert_eq!(
        write.status,
        JobStatus::Running,
        "the job that was executing is on disk as running, not as absent"
    );
    assert!(write.started_at.is_some(), "and it recorded when it began");

    // (2) Recovery. The job wrote nothing the environment can prove, so it is
    // not guessed either way: it becomes uncertain and a person is asked.
    let mut manager = TaskManager::open(&data);
    let reports = manager.recover_all(&TaskManager::prober(workspace.clone()));
    assert_eq!(reports.len(), 1, "one task had work in flight");
    let recovered = manager.get(&id).unwrap();
    let write = recovered.jobs.iter().find(|job| job.id == "crash").unwrap();
    assert_eq!(
        write.status,
        JobStatus::Interrupted,
        "an unknown outcome is interrupted, not failed and not succeeded"
    );
    assert_eq!(recovered.status, TaskStatus::WaitingForUser);
    assert!(
        reports[0].line().contains("decision") || reports[0].line().contains("need"),
        "the report says a person is needed: {}",
        reports[0].line()
    );

    // (3) The finished job was not disturbed by the crash or the recovery.
    let read = recovered.jobs.iter().find(|job| job.id == "read").unwrap();
    assert_eq!(read.status, JobStatus::Succeeded);
    assert!(read.evidence.is_some(), "its evidence is still there");

    // (4) A person decides the uncertain write may run again, and a resumed
    // segment finishes the task without repeating the read.
    let mut manager = TaskManager::open(&data);
    {
        let task = manager.get_mut(&id).unwrap();
        task.status = TaskStatus::Running;
        let write = task.jobs.iter_mut().find(|job| job.id == "crash").unwrap();
        write.advance(JobStatus::Queued).unwrap();
    }
    manager.save(&id).unwrap();

    let ran = Arc::new(Mutex::new(Vec::<String>::new()));
    let recorder = Arc::new(Recording(ran.clone()));
    let config = SchedulerConfig { workers: 2, root: Some(manager.root().to_path_buf()) };
    let report = tokio::runtime::Runtime::new().unwrap().block_on(run_task_segment(
        &mut manager,
        &id,
        recorder,
        &config,
        &CancellationToken::new(),
        &workspace,
    ))
    .expect("the resumed segment runs");

    assert_eq!(report.started, 1, "only the interrupted job is owed a run");
    assert_eq!(ran.lock().unwrap().clone(), vec!["crash".to_string()]);
    let done = manager.get(&id).unwrap();
    assert_eq!(done.jobs.iter().find(|j| j.id == "read").unwrap().status, JobStatus::Succeeded);
    assert_eq!(done.jobs.iter().find(|j| j.id == "crash").unwrap().status, JobStatus::Succeeded);
    assert_eq!(done.status, TaskStatus::Completed);

    let _ = std::fs::remove_dir_all(&data);
    let _ = std::fs::remove_dir_all(&workspace);
}

/// A whole-file write converges when it is repeated, so recovery queues it
/// again rather than asking.
///
/// The distinction matters: asking the user about every interrupted job would
/// make a crash feel like a failure even when the work is perfectly repeatable,
/// and a task that needs a person after every restart is not durable.
#[test]
fn an_idempotent_write_is_queued_again_without_asking() {
    let data = scratch("idem");
    let workspace = scratch("idem-workspace");
    let id = crash_a_process(&data, &workspace, "write");

    let mut manager = TaskManager::open(&data);
    let reports = manager.recover_all(&TaskManager::prober(workspace.clone()));
    assert_eq!(reports.len(), 1);
    let task = manager.get(&id).unwrap();
    let write = task.jobs.iter().find(|job| job.id == "crash").unwrap();
    assert_eq!(
        write.status,
        JobStatus::Queued,
        "a repeatable write is queued again, not left uncertain"
    );
    assert!(
        task.status.is_resumable(),
        "and the task can be resumed without a decision: {}",
        task.status.as_str()
    );
    assert!(
        reports[0].line().contains("queued") || reports[0].line().contains("again"),
        "the report says it was queued again: {}",
        reports[0].line()
    );

    let _ = std::fs::remove_dir_all(&data);
    let _ = std::fs::remove_dir_all(&workspace);
}

/// An append is neither repeatable nor unknowable: the file itself says whether
/// the line landed. Recovery asks the file, and queues the job because the line
/// is not there.
///
/// This is the `ReconcileBeforeRetry` case, and the assertion that proves the
/// probe ran is that the outcome is *neither* `Interrupted` (which is what an
/// unknown command gets) *nor* `Succeeded` (which is what a blind retry would
/// have produced if the line had already been there).
#[test]
fn an_append_is_reconciled_against_the_file_rather_than_guessed() {
    let data = scratch("append");
    let workspace = scratch("append-workspace");
    let id = crash_a_process(&data, &workspace, "append");

    let mut manager = TaskManager::open(&data);
    let reports = manager.recover_all(&TaskManager::prober(workspace.clone()));
    assert_eq!(reports.len(), 1);
    let task = manager.get(&id).unwrap();
    let append = task.jobs.iter().find(|job| job.id == "crash").unwrap();
    assert_eq!(
        append.status,
        JobStatus::Queued,
        "the probe found the line absent, so the append is owed a run"
    );
    assert!(
        !std::fs::read_to_string(workspace.join("a.md"))
            .unwrap()
            .contains("reviewed"),
        "and the file really does not have it"
    );

    let _ = std::fs::remove_dir_all(&data);
    let _ = std::fs::remove_dir_all(&workspace);
}

/// A second segment over a task whose jobs are all done starts nothing.
///
/// The duplicate-execution check the mission asks for, from the outside: a task
/// that was resumed by mistake must not redo its work.
#[test]
fn a_finished_task_is_not_run_again() {
    let data = scratch("twice");
    let workspace = scratch("twice-workspace");
    let id = crash_a_process(&data, &workspace, "write");
    let mut manager = TaskManager::open(&data);
    manager.recover_all(&TaskManager::prober(workspace.clone()));
    {
        let task = manager.get_mut(&id).unwrap();
        task.status = TaskStatus::Running;
        for job in task.jobs.iter_mut() {
            job.status = JobStatus::Succeeded;
        }
    }
    manager.save(&id).unwrap();
    assert_eq!(manager.finalize(&id), Ok(TaskStatus::Completed));

    let ran = Arc::new(Mutex::new(Vec::<String>::new()));
    let config = SchedulerConfig { workers: 2, root: Some(manager.root().to_path_buf()) };
    let result = tokio::runtime::Runtime::new().unwrap().block_on(run_task_segment(
        &mut manager,
        &id,
        Arc::new(Recording(ran.clone())),
        &config,
        &CancellationToken::new(),
        &workspace,
    ));
    assert!(result.is_err(), "a completed task is refused, not re-run");
    assert!(ran.lock().unwrap().is_empty(), "nothing executed");

    let _ = std::fs::remove_dir_all(&data);
    let _ = std::fs::remove_dir_all(&workspace);
}

/// Records which job ids ran, and writes the file a write job claims to.
struct Recording(Arc<Mutex<Vec<String>>>);

#[async_trait::async_trait]
impl JobExecutor for Recording {
    fn approval_required(&self, _job: &Job) -> bool {
        false
    }

    async fn approve(&self, _job: &Job) -> bool {
        true
    }

    async fn run(&self, job: &Job, _cancel: &CancellationToken) -> JobOutcome {
        self.0.lock().unwrap().push(job.id.clone());
        JobOutcome::ok("done", "written")
    }
}
