//! A process that dies in the middle of a job, on purpose.
//!
//! ```text
//! cargo run -p jynuu-agent --bin task-crash -- --data <dir> --workspace <dir> [--tool write|command|append]
//! ```
//!
//! `tests/crash.rs` starts this, waits for it to be killed, and then asks the
//! store what survived. The point is that nothing here is graceful: the process
//! calls `abort()`, so there is no destructor, no flush, no shutdown hook, and
//! no chance for the scheduler to tidy up. What the next process finds is
//! exactly what was on disk at the instant of death - which is the only honest
//! way to test a crash.
//!
//! The job that dies is committed as `Running` by the scheduler *before* the
//! worker is spawned, so the abort lands after that commit. That ordering is
//! what makes recovery possible at all: a crash that leaves no trace of the
//! job having started would be indistinguishable from one where it never ran,
//! and the two need different answers.
//!
//! `--tool` picks what the dying job was doing, because that decides what may be
//! done about it afterwards:
//!
//! * `write` - a whole-file write, which converges when repeated, so recovery
//!   queues it again without asking;
//! * `command` - a shell command, which does not converge, so recovery refuses
//!   to guess and asks;
//! * `append` - an append, which needs the environment checked before it is
//!   repeated.

use async_trait::async_trait;
use jynuu_agent::task::{
    run_task_segment, Job, JobExecutor, JobOutcome, SchedulerConfig, TaskManager,
};
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

/// The job whose execution kills the process.
const CRASH_JOB: &str = "crash";

struct Dying;

#[async_trait]
impl JobExecutor for Dying {
    fn approval_required(&self, _job: &Job) -> bool {
        false
    }

    async fn approve(&self, _job: &Job) -> bool {
        true
    }

    async fn run(&self, job: &Job, _cancel: &CancellationToken) -> JobOutcome {
        if job.id == CRASH_JOB {
            // Not `std::process::exit`: that runs destructors and flushes
            // buffers, and a test that died politely is a test that never
            // reached the interesting state.
            std::process::abort();
        }
        JobOutcome::ok("read", "the content of a.md")
    }
}

fn flag(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|arg| arg == name)
        .and_then(|index| args.get(index + 1).cloned())
}

/// The dying job's tool, and the arguments that make it a real call.
fn dying_job(task_id: &str, tool: &str) -> Job {
    let (name, args) = match tool {
        "command" => ("shell", json!({"command": "build the report"})),
        "append" => ("append_line", json!({"path": "a.md", "line": "reviewed"})),
        _ => ("write", json!({"path": "b.md", "content": "the report"})),
    };
    let mut job = Job::call(task_id, name, args, "the job that dies");
    job.id = CRASH_JOB.to_string();
    job
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let data = PathBuf::from(flag("--data").ok_or("--data is required")?);
    let workspace = PathBuf::from(flag("--workspace").ok_or("--workspace is required")?);
    let tool = flag("--tool").unwrap_or_else(|| "write".to_string());
    std::fs::create_dir_all(&data)?;
    std::fs::create_dir_all(&workspace)?;
    std::fs::write(workspace.join("a.md"), "the content of a.md\n")?;

    let mut manager = TaskManager::open(&data);
    let task = manager.create("session-crash", "read a file and then write a report");
    let id = task.id.clone();

    let mut read = Job::call(&id, "read", json!({"path": "a.md"}), "read");
    read.id = "read".to_string();
    let mut write = dying_job(&id, &tool);
    write.depends_on = vec!["read".to_string()];

    manager.add_jobs(&id, vec![read, write])?;
    manager.save(&id)?;
    // The id goes to the parent on stdout so it can look the task up by name
    // rather than guessing which directory the newest one is.
    println!("{id}");

    let config = SchedulerConfig { workers: 2, root: Some(manager.root().to_path_buf()) };
    let _ = run_task_segment(
        &mut manager,
        &id,
        Arc::new(Dying),
        &config,
        &CancellationToken::new(),
        &workspace,
    )
    .await;

    // Unreachable: the job aborts the process. If it is reached, the executor
    // did not do its job and the test must fail rather than pass quietly.
    eprintln!("the crash job never ran");
    std::process::exit(3);
}
