//! A task on disk: one file that is the truth, one log that says how it got
//! there, and artifacts too big to be either.
//!
//! `run_state.rs` already solved this for runs, and the shape is deliberately
//! the same, because two different durability idioms in one process is two
//! things to get wrong:
//!
//! ```text
//! data_dir/tasks/<task_id>/
//!   task.json              the current picture, replaced atomically
//!   events.jsonl           append-only, rotated, never rewritten
//!   checkpoints/<n>.json   a full snapshot at a boundary, kept bounded
//!   artifacts/<job>.txt    a tool output too large for the state file
//! ```
//!
//! **Why not SQLite.** Conversations live there and a task is not a
//! conversation. The run state already lives here for the same reason, and the
//! question a resume asks - "give me the whole task as it stood" - is a file
//! read, not a join. What SQLite would buy is a transaction across tasks, and
//! no operation in this design spans two tasks.
//!
//! **Atomic means a rename.** `task.json.tmp` is written and flushed, then
//! renamed over `task.json`. A kill mid-write leaves the previous picture
//! intact, which is the only failure worth designing for: the task can be
//! resumed from the last job it finished.
//!
//! **The state file is not trusted for the environment.** It says what the task
//! believed; `recovery` asks the disk before acting on it.

use super::model::{now_ms, JobStatus, Task, TaskStatus, TASK_STATE_VERSION};
use jynuu_core::config::TASKS_DIR;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// One line of `events.jsonl`.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TaskEvent {
    Created {
        request: String,
    },
    SegmentStarted {
        segment: u32,
    },
    JobStarted {
        job: String,
        tool: Option<String>,
        description: String,
    },
    JobSucceeded {
        job: String,
        ms: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        evidence: Option<String>,
    },
    JobFailed {
        job: String,
        error: String,
        attempts: u32,
    },
    JobSkipped {
        job: String,
        reason: String,
    },
    /// A job was found `Running` with no worker behind it, which is what a
    /// crash leaves. Recorded separately from a failure because nothing is
    /// known to have gone wrong.
    JobInterrupted {
        job: String,
        idempotency: String,
    },
    /// An interrupted job's outcome was established, one way or the other.
    JobReconciled {
        job: String,
        outcome: String,
        detail: String,
    },
    ClaimWaited {
        job: String,
        held_by: String,
    },
    BudgetExhausted {
        what: String,
    },
    SegmentEnded {
        status: String,
        done: usize,
        failed: usize,
        open: usize,
    },
    Checkpoint {
        number: u32,
    },
    Paused,
    Resumed,
    Cancelled,
    Completed,
}

#[derive(Serialize)]
struct Logged<'a> {
    ts_ms: u64,
    #[serde(flatten)]
    event: &'a TaskEvent,
}

/// Where every task of this install lives. Never the workspace.
pub fn root(data_dir: &Path) -> PathBuf {
    data_dir.join(TASKS_DIR)
}

pub fn dir(root: &Path, task_id: &str) -> PathBuf {
    root.join(task_id)
}

pub fn task_path(root: &Path, task_id: &str) -> PathBuf {
    dir(root, task_id).join("task.json")
}

fn events_path(root: &Path, task_id: &str) -> PathBuf {
    dir(root, task_id).join("events.jsonl")
}

fn checkpoints_dir(root: &Path, task_id: &str) -> PathBuf {
    dir(root, task_id).join("checkpoints")
}

fn artifacts_dir(root: &Path, task_id: &str) -> PathBuf {
    dir(root, task_id).join("artifacts")
}

/// The wrapper the file carries, so a reader can tell which rules wrote it.
#[derive(Serialize, Deserialize)]
struct OnDisk {
    version: u32,
    #[serde(flatten)]
    task: Task,
}

/// Write the task, atomically.
pub fn save(root: &Path, task: &mut Task) -> std::io::Result<()> {
    task.updated_at = now_ms();
    let directory = dir(root, &task.id);
    std::fs::create_dir_all(&directory)?;
    let on_disk = OnDisk { version: TASK_STATE_VERSION, task: task.clone() };
    let json = serde_json::to_vec_pretty(&on_disk).map_err(std::io::Error::other)?;
    let temp = directory.join("task.json.tmp");
    {
        use std::io::Write;
        let mut file = std::fs::File::create(&temp)?;
        file.write_all(&json)?;
        file.sync_all()?;
    }
    std::fs::rename(&temp, task_path(root, &task.id))
}

/// Read a task back, migrating an older file.
///
/// A file this build does not understand is `None` rather than a guess: a
/// newer writer may have changed what a status *means*, and loading it with
/// this build's rules would corrupt work rather than lose it. A file from an
/// older version is migrated, because the only difference so far is a field
/// that did not exist, and `serde(default)` is the migration.
pub fn load(root: &Path, task_id: &str) -> Option<Task> {
    let bytes = std::fs::read(task_path(root, task_id)).ok()?;
    let value: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    let version = value
        .get("version")
        .and_then(|version| version.as_u64())
        .unwrap_or(0) as u32;
    if version > TASK_STATE_VERSION {
        tracing::warn!(
            "task {task_id} was written by a newer build (version {version}); not loading it"
        );
        return None;
    }
    let mut task: Task = serde_json::from_value(value).ok()?;
    if version < TASK_STATE_VERSION {
        migrate(&mut task, version);
    }
    Some(task)
}

/// Bring an older task forward.
///
/// Version 0 is "a file written before the version key existed", which in
/// practice means before `checkpoint` and `objective` did. `serde(default)`
/// already filled them; what this adds is the one thing a default cannot infer -
/// a job left `Running` in a file from a dead process is `Interrupted`, because
/// no worker is behind it any more.
fn migrate(task: &mut Task, from: u32) {
    if from < 1 {
        for job in task.jobs.iter_mut() {
            if job.status == JobStatus::Running {
                job.status = JobStatus::Interrupted;
            }
        }
        if task.status == TaskStatus::Running {
            task.status = TaskStatus::Paused;
        }
    }
}

/// Every task this install can still read, oldest first.
pub fn list(root: &Path) -> Vec<Task> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut tasks: Vec<Task> = entries
        .flatten()
        .filter(|entry| entry.path().is_dir())
        .filter_map(|entry| load(root, &entry.file_name().to_string_lossy()))
        .collect();
    tasks.sort_by_key(|task| task.updated_at);
    tasks
}

/// Append one event. Rotation happens before the write, so a line is never
/// split across two files.
pub fn append_event(root: &Path, task_id: &str, event: &TaskEvent) -> std::io::Result<()> {
    let path = events_path(root, task_id);
    if let Some(directory) = path.parent() {
        std::fs::create_dir_all(directory)?;
    }
    if std::fs::metadata(&path).map(|meta| meta.len()).unwrap_or(0)
        >= jynuu_core::config::TASK_EVENTS_MAX_BYTES
    {
        let _ = std::fs::rename(&path, path.with_file_name("events.1.jsonl"));
    }
    let line =
        serde_json::to_string(&Logged { ts_ms: now_ms(), event }).map_err(std::io::Error::other)?;
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(&path)?;
    writeln!(file, "{line}")
}

/// Read the event log back, oldest first. Used by the tests and by a report
/// that wants to say what happened rather than what the state ended as.
pub fn events(root: &Path, task_id: &str) -> Vec<serde_json::Value> {
    let path = events_path(root, task_id);
    std::fs::read_to_string(path)
        .map(|text| {
            text.lines()
                .filter(|line| !line.trim().is_empty())
                .filter_map(|line| serde_json::from_str(line).ok())
                .collect()
        })
        .unwrap_or_default()
}

/// Take a checkpoint: a full snapshot at a boundary.
///
/// Written at the moments where "what the task looked like" is worth keeping
/// separately from "what it looks like now": before a destructive operation,
/// after a job settles, and before the process is asked to stop. Kept bounded -
/// a checkpoint per job of a five-hundred-job task is five hundred copies of
/// the same file.
pub fn checkpoint(root: &Path, task: &mut Task) -> std::io::Result<PathBuf> {
    let directory = checkpoints_dir(root, &task.id);
    std::fs::create_dir_all(&directory)?;
    task.checkpoint = task.checkpoint.saturating_add(1);
    let path = directory.join(format!("{:06}.json", task.checkpoint));
    let on_disk = OnDisk { version: TASK_STATE_VERSION, task: task.clone() };
    let json = serde_json::to_vec(&on_disk).map_err(std::io::Error::other)?;
    let temp = path.with_extension("json.tmp");
    {
        use std::io::Write;
        let mut file = std::fs::File::create(&temp)?;
        file.write_all(&json)?;
        file.sync_all()?;
    }
    std::fs::rename(&temp, &path)?;
    prune_checkpoints(root, &task.id, jynuu_core::config::TASK_CHECKPOINTS_KEEP);
    let _ = append_event(root, &task.id, &TaskEvent::Checkpoint { number: task.checkpoint });
    Ok(path)
}

/// Keep the newest `keep` checkpoints, drop the rest, oldest first.
pub fn prune_checkpoints(root: &Path, task_id: &str, keep: usize) {
    let directory = checkpoints_dir(root, task_id);
    let Ok(entries) = std::fs::read_dir(&directory) else {
        return;
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().map(|ext| ext == "json").unwrap_or(false))
        .collect();
    if files.len() <= keep {
        return;
    }
    files.sort();
    let drop_from = files.len() - keep;
    for path in files.into_iter().take(drop_from) {
        let _ = std::fs::remove_file(path);
    }
}

/// The newest checkpoint, when a reader wants the last known safe state.
pub fn newest_checkpoint(root: &Path, task_id: &str) -> Option<Task> {
    let directory = checkpoints_dir(root, task_id);
    let mut files: Vec<PathBuf> = std::fs::read_dir(directory)
        .ok()?
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().map(|ext| ext == "json").unwrap_or(false))
        .collect();
    files.sort();
    let path = files.pop()?;
    let bytes = std::fs::read(path).ok()?;
    let on_disk: OnDisk = serde_json::from_slice(&bytes).ok()?;
    Some(on_disk.task)
}

/// Keep a tool output that is too large for the state file.
///
/// Returns the reference the job stores. The artifact is named by the job, so
/// a second attempt of the same job replaces its own output rather than
/// accumulating copies.
pub fn write_artifact(
    root: &Path,
    task_id: &str,
    job_id: &str,
    content: &str,
) -> std::io::Result<String> {
    let directory = artifacts_dir(root, task_id);
    std::fs::create_dir_all(&directory)?;
    let name = format!("{job_id}.txt");
    let path = directory.join(&name);
    let temp = directory.join(format!("{job_id}.txt.tmp"));
    {
        use std::io::Write;
        let mut file = std::fs::File::create(&temp)?;
        file.write_all(content.as_bytes())?;
        file.sync_all()?;
    }
    std::fs::rename(&temp, &path)?;
    Ok(format!("artifacts/{name}"))
}

pub fn read_artifact(root: &Path, task_id: &str, reference: &str) -> Option<String> {
    // The reference is a relative path this module wrote. Resolving it against
    // the task directory is enough, and a reference that climbs out is refused
    // rather than followed.
    if reference.contains("..") || reference.starts_with('/') || reference.contains(':') {
        return None;
    }
    let path = dir(root, task_id).join(reference);
    std::fs::read_to_string(path).ok()
}

/// Keep a job's output out of the state file when it is too large to belong
/// there.
///
/// The state file is read on every start, so it is a context budget as much as
/// a storage one. A 200,000-character read kept inline would make every later
/// load pay for it; the same read behind a reference costs one line.
///
/// The *evidence* is not touched. It is the acceptance probe's verdict - what
/// the environment said - and replacing it with the tool's own output is how a
/// report starts quoting a claim instead of a check.
pub fn record_result(
    root: &Path,
    task: &mut Task,
    job_id: &str,
    content: &str,
) -> std::io::Result<()> {
    let cap = jynuu_core::config::TASK_RESULT_INLINE_CHARS;
    if content.chars().count() <= cap {
        return Ok(());
    }
    let reference = write_artifact(root, &task.id, job_id, content)?;
    if let Some(job) = task.job_mut(job_id) {
        job.result_ref = Some(reference);
    }
    Ok(())
}

/// Prune finished tasks to `keep`, never removing one that can still be
/// resumed.
pub fn prune(root: &Path, keep: usize) {
    let tasks = list(root);
    if tasks.len() <= keep {
        return;
    }
    let keep_from = tasks.len() - keep;
    for task in tasks.iter().take(keep_from) {
        if task.status.is_resumable() {
            continue;
        }
        let _ = std::fs::remove_dir_all(dir(root, &task.id));
    }
}

pub fn prune_default(root: &Path) {
    prune(root, jynuu_core::config::TASK_STORE_KEEP);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::task::model::Job;
    use serde_json::json;

    fn temp_root(tag: &str) -> PathBuf {
        let root = std::env::temp_dir()
            .join(format!("jynuu-tasks-{tag}-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    fn task() -> Task {
        let mut task = Task::new("s1", "build the report");
        task.add(Job::call(&task.id.clone(), "write", json!({"path": "r.md"}), "write")).unwrap();
        task
    }

    #[test]
    fn a_task_round_trips() {
        let root = temp_root("roundtrip");
        let mut original = task();
        let id = original.id.clone();
        save(&root, &mut original).unwrap();
        let back = load(&root, &id).expect("the task is readable");
        assert_eq!(back.id, id);
        assert_eq!(back.jobs.len(), 1);
        assert_eq!(back.status, TaskStatus::Created);
        assert_eq!(back.original_request, "build the report");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A crash between the temp write and the rename must leave the previous
    /// picture intact - the same property `run_state` is built on.
    #[test]
    fn a_half_written_temp_file_is_invisible() {
        let root = temp_root("atomic");
        let mut original = task();
        let id = original.id.clone();
        save(&root, &mut original).unwrap();
        std::fs::write(dir(&root, &id).join("task.json.tmp"), b"{\"version\":1,").unwrap();

        let back = load(&root, &id).expect("the committed file still loads");
        assert_eq!(back.jobs.len(), 1);

        save(&root, &mut original).unwrap();
        assert!(!dir(&root, &id).join("task.json.tmp").exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// An upgrade may not cost a user the task they left: a file with no
    /// version, a running job and no newer fields still loads, and the job is
    /// recognised as interrupted rather than believed to be running.
    #[test]
    fn a_file_from_before_the_version_key_still_loads() {
        let root = temp_root("legacy");
        let id = "task_legacy";
        std::fs::create_dir_all(dir(&root, id)).unwrap();
        let text = json!({
            "id": id,
            "session_id": "s1",
            "original_request": "old work",
            "status": "running",
            "jobs": [{
                "id": "job_1",
                "task_id": id,
                "description": "write it",
                "tool": "write",
                "status": "running",
                "created_at": 1,
                "updated_at": 1
            }],
            "created_at": 1,
            "updated_at": 1
        });
        std::fs::write(dir(&root, id).join("task.json"), serde_json::to_vec(&text).unwrap())
            .unwrap();

        let back = load(&root, id).expect("an old file still loads");
        assert_eq!(back.jobs[0].status, JobStatus::Interrupted, "no worker is behind it");
        assert_eq!(back.status, TaskStatus::Paused);
        assert_eq!(back.checkpoint, 0, "a field that did not exist is its default");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_file_from_a_newer_build_is_not_loaded() {
        let root = temp_root("newer");
        let id = "task_future";
        std::fs::create_dir_all(dir(&root, id)).unwrap();
        let text = json!({
            "version": TASK_STATE_VERSION + 1,
            "id": id,
            "session_id": "s1",
            "original_request": "future",
            "status": "created",
            "jobs": [],
            "created_at": 1,
            "updated_at": 1
        });
        std::fs::write(dir(&root, id).join("task.json"), serde_json::to_vec(&text).unwrap())
            .unwrap();
        assert!(load(&root, id).is_none(), "a newer file is refused, not guessed at");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_event_log_is_append_only_and_ordered() {
        let root = temp_root("events");
        let task = task();
        let id = task.id.clone();
        append_event(&root, &id, &TaskEvent::Created { request: "r".into() }).unwrap();
        let first = std::fs::read_to_string(events_path(&root, &id)).unwrap();
        append_event(&root, &id, &TaskEvent::SegmentStarted { segment: 1 }).unwrap();
        let all = std::fs::read_to_string(events_path(&root, &id)).unwrap();
        assert!(all.starts_with(&first), "the first line's bytes were not rewritten");
        let lines = events(&root, &id);
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["kind"], json!("created"));
        assert_eq!(lines[1]["kind"], json!("segment_started"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_large_output_is_stored_as_an_artifact_and_referenced() {
        let root = temp_root("artifact");
        let mut task = task();
        let id = task.jobs[0].id.clone();
        task.jobs[0].evidence = Some("wrote r.md".into());
        let big = "x".repeat(jynuu_core::config::TASK_RESULT_INLINE_CHARS + 50);
        record_result(&root, &mut task, &id, &big).unwrap();

        let job = task.job(&id).unwrap();
        let reference = job.result_ref.clone().expect("a large output is referenced");
        assert!(reference.starts_with("artifacts/"));
        assert_eq!(
            job.evidence.as_deref(),
            Some("wrote r.md"),
            "the probe's evidence is not replaced by the tool's own output"
        );
        assert_eq!(read_artifact(&root, &task.id, &reference).unwrap().len(), big.len());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_small_output_stays_inline() {
        let root = temp_root("small");
        let mut task = task();
        let id = task.jobs[0].id.clone();
        record_result(&root, &mut task, &id, "written").unwrap();
        assert!(task.job(&id).unwrap().result_ref.is_none());
        assert!(!artifacts_dir(&root, &task.id).exists(), "nothing was written for a small output");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_artifact_reference_cannot_climb_out_of_the_task() {
        let root = temp_root("escape");
        let task = task();
        assert!(read_artifact(&root, &task.id, "../../secrets.txt").is_none());
        assert!(read_artifact(&root, &task.id, "C:/windows/win.ini").is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn checkpoints_are_written_and_bounded() {
        let root = temp_root("checkpoints");
        let mut task = task();
        for _ in 0..(jynuu_core::config::TASK_CHECKPOINTS_KEEP + 4) {
            checkpoint(&root, &mut task).unwrap();
        }
        let kept = std::fs::read_dir(checkpoints_dir(&root, &task.id))
            .unwrap()
            .flatten()
            .filter(|entry| entry.path().extension().map(|ext| ext == "json").unwrap_or(false))
            .count();
        assert_eq!(kept, jynuu_core::config::TASK_CHECKPOINTS_KEEP);
        let newest = newest_checkpoint(&root, &task.id).expect("a checkpoint");
        assert_eq!(newest.id, task.id);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn pruning_keeps_an_unfinished_task_and_drops_old_finished_ones() {
        let root = temp_root("prune");
        let mut paused = task();
        paused.status = TaskStatus::Paused;
        paused.updated_at = 0;
        save(&root, &mut paused).unwrap();
        for index in 1..5 {
            let mut done = task();
            done.status = TaskStatus::Completed;
            done.updated_at = index;
            save(&root, &mut done).unwrap();
        }
        prune(&root, 2);
        let left = list(&root);
        assert!(
            left.iter().any(|task| task.id == paused.id),
            "an unfinished task is not garbage"
        );
        assert_eq!(left.len(), 3);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_task_directory_is_under_the_data_dir_not_the_workspace() {
        let data_dir = temp_root("data");
        let workspace = temp_root("workspace");
        let root = root(&data_dir);
        let mut task = task();
        save(&root, &mut task).unwrap();
        assert!(root.starts_with(&data_dir));
        assert!(!root.starts_with(&workspace));
        assert!(!workspace.join(TASKS_DIR).exists());
        let _ = std::fs::remove_dir_all(&data_dir);
        let _ = std::fs::remove_dir_all(&workspace);
    }
}
