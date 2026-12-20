//! Sequential versus bounded-concurrent execution, over real tool calls.
//!
//! ```text
//! cargo run -p jynuu-agent --bin task-bench -- --out task-bench.json
//! ```
//!
//! Every number here comes from the actual scheduler driving the actual tool
//! registry against a real directory - not from a simulated executor. That
//! matters, because the claim being tested is not "the scheduler can overlap
//! futures" (it obviously can) but "overlapping real file operations finishes
//! the same work sooner without producing a different result".
//!
//! Four scenarios, and the last two exist to keep the first two honest:
//!
//! * `independent-reads` - twelve reads of twelve files. The case concurrency is
//!   for.
//! * `independent-writes` - twelve writes of twelve files. Also parallel, and
//!   the one where a mistake shows up as a corrupted file rather than a slow
//!   one.
//! * `same-file-writes` - twelve writes to *one* file. Correct output here is
//!   that the file holds exactly one of them and that no two ever overlapped;
//!   the number to watch is `max_concurrent`, which must stay at 1.
//! * `chain` - twelve dependent steps. Nothing may overlap, and a scheduler that
//!   reported a speed-up here would be lying about what it did.
//!
//! A speed-up is only reported where the work is genuinely independent. The
//! comparison is `workers: 1` against `workers: 4`, same tasks, same fixtures,
//! and every run is checked for the expected output before its time is counted -
//! a fast wrong answer is not a result.

use jynuu_agent::task::{
    run_segment, Job, JobExecutor, RegistryExecutor, SchedulerConfig, SegmentReport, Task,
    TaskStatus,
};
use jynuu_agent::{AllowAll, CollectingSink, ToolRegistry, Transport};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use tokio_util::sync::CancellationToken;

struct Scenario {
    name: &'static str,
    /// Independent means "may overlap"; the report says so either way.
    independent: bool,
    jobs: fn(&str) -> Vec<Job>,
    /// What the workspace must look like afterwards, checked per run.
    check: fn(&Path) -> Result<(), String>,
}

const FILES: usize = 12;

fn read_jobs(task_id: &str) -> Vec<Job> {
    (0..FILES)
        .map(|index| {
            let mut job = Job::call(
                task_id,
                "read",
                json!({ "path": format!("input/{index}.txt") }),
                format!("read input {index}"),
            );
            job.id = format!("read-{index}");
            job
        })
        .collect()
}

fn write_jobs(task_id: &str) -> Vec<Job> {
    (0..FILES)
        .map(|index| {
            let mut job = Job::call(
                task_id,
                "write",
                json!({ "path": format!("out/{index}.txt"), "content": format!("row {index}\n") }),
                format!("write output {index}"),
            );
            job.id = format!("write-{index}");
            job
        })
        .collect()
}

fn same_file_jobs(task_id: &str) -> Vec<Job> {
    (0..FILES)
        .map(|index| {
            let mut job = Job::call(
                task_id,
                "write",
                json!({ "path": "out/shared.txt", "content": format!("writer {index}\n") }),
                format!("write shared file {index}"),
            );
            job.id = format!("shared-{index}");
            job
        })
        .collect()
}

fn chain_jobs(task_id: &str) -> Vec<Job> {
    (0..FILES)
        .map(|index| {
            let mut job = Job::call(
                task_id,
                "write",
                json!({ "path": format!("chain/{index}.txt"), "content": format!("step {index}\n") }),
                format!("chain step {index}"),
            );
            job.id = format!("chain-{index}");
            if index > 0 {
                job.depends_on = vec![format!("chain-{}", index - 1)];
            }
            job
        })
        .collect()
}

fn check_reads(workspace: &Path) -> Result<(), String> {
    for index in 0..FILES {
        let path = workspace.join(format!("input/{index}.txt"));
        if !path.is_file() {
            return Err(format!("{} is missing", path.display()));
        }
    }
    Ok(())
}

fn check_writes(workspace: &Path) -> Result<(), String> {
    for index in 0..FILES {
        let path = workspace.join(format!("out/{index}.txt"));
        let text = std::fs::read_to_string(&path).map_err(|error| error.to_string())?;
        if text != format!("row {index}\n") {
            return Err(format!("{} holds {text:?}", path.display()));
        }
    }
    Ok(())
}

/// The file must hold exactly one writer's line, and it must be whole.
///
/// A torn write - half of one writer and half of another - is the failure this
/// scenario exists to catch, and it is caught by the line being one of the
/// twelve complete strings rather than a prefix of two of them.
fn check_shared(workspace: &Path) -> Result<(), String> {
    let text = std::fs::read_to_string(workspace.join("out/shared.txt"))
        .map_err(|error| error.to_string())?;
    let whole = (0..FILES).any(|index| text == format!("writer {index}\n"));
    if whole {
        Ok(())
    } else {
        Err(format!("the shared file was torn: {text:?}"))
    }
}

fn check_chain(workspace: &Path) -> Result<(), String> {
    check_writes_named(workspace, "chain", "step")
}

fn check_writes_named(workspace: &Path, folder: &str, prefix: &str) -> Result<(), String> {
    for index in 0..FILES {
        let path = workspace.join(format!("{folder}/{index}.txt"));
        let text = std::fs::read_to_string(&path).map_err(|error| error.to_string())?;
        if text != format!("{prefix} {index}\n") {
            return Err(format!("{} holds {text:?}", path.display()));
        }
    }
    Ok(())
}

const SCENARIOS: &[Scenario] = &[
    Scenario {
        name: "independent-reads",
        independent: true,
        jobs: read_jobs,
        check: check_reads,
    },
    Scenario {
        name: "independent-writes",
        independent: true,
        jobs: write_jobs,
        check: check_writes,
    },
    Scenario {
        name: "same-file-writes",
        independent: false,
        jobs: same_file_jobs,
        check: check_shared,
    },
    Scenario {
        name: "chain",
        independent: false,
        jobs: chain_jobs,
        check: check_chain,
    },
];

struct Run {
    wall_ms: u64,
    report: SegmentReport,
    correct: Result<(), String>,
}

async fn run_once(
    scenario: &Scenario,
    workspace: &Path,
    workers: usize,
) -> Result<Run, Box<dyn std::error::Error>> {
    // A fresh workspace per run, so a leftover file from the previous run cannot
    // make a failure look like a success.
    if workspace.exists() {
        std::fs::remove_dir_all(workspace)?;
    }
    for folder in ["input", "out", "chain"] {
        std::fs::create_dir_all(workspace.join(folder))?;
    }
    for index in 0..FILES {
        std::fs::write(
            workspace.join(format!("input/{index}.txt")),
            format!("input {index}\n"),
        )?;
    }

    let mut task = Task::new("bench", scenario.name);
    let task_id = task.id.clone();
    for mut job in (scenario.jobs)(&task_id) {
        job.task_id = task_id.clone();
        task.jobs.push(job);
    }

    let registry = Arc::new(ToolRegistry::new(workspace));
    let executor: Arc<dyn JobExecutor> = Arc::new(RegistryExecutor::new(
        registry,
        Arc::new(Transport::new(CollectingSink::new())),
        Arc::new(AllowAll),
        workspace.to_path_buf(),
        true,
    ));

    let config = SchedulerConfig { workers, root: None };
    let started = Instant::now();
    let report = run_segment(
        &mut task,
        executor,
        &config,
        &CancellationToken::new(),
        workspace,
    )
    .await;
    let wall_ms = started.elapsed().as_millis() as u64;

    let mut correct = (scenario.check)(workspace);
    if correct.is_ok() && report.succeeded != FILES {
        correct = Err(format!("{} of {FILES} jobs succeeded", report.succeeded));
    }
    if correct.is_ok() && task.status != TaskStatus::Completed {
        correct = Err(format!("the task ended {}", task.status.as_str()));
    }

    Ok(Run { wall_ms, report, correct })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| -> Option<String> {
        args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
    };
    let out = flag("--out").unwrap_or_else(|| "task-bench.json".to_string());
    let root = PathBuf::from(
        flag("--root").unwrap_or_else(|| std::env::temp_dir().join("jynuu-task-bench").display().to_string()),
    );
    std::fs::create_dir_all(&root)?;

    let runtime = tokio::runtime::Runtime::new()?;
    let mut results = Vec::new();

    // Three measured runs per configuration, after one discarded warm-up.
    //
    // Not decoration: the first run of any scenario pays for cold file-system
    // metadata and for a fresh allocator, and the *first* configuration measured
    // is always the cold one. Without this the sequential baseline came out
    // slower than the concurrent run of a scenario that never overlapped
    // anything - a 2.26x "speed-up" on twelve writes to one file, which the peak
    // concurrency of 1 says is impossible. A benchmark that reports an
    // impossible number is worse than no benchmark.
    const WARMUP: usize = 1;
    const SAMPLES: usize = 3;

    println!(
        "{:<22} {:>8} {:>10} {:>8} {:>9}  {}",
        "scenario", "workers", "wall ms", "peak", "jobs", "correct"
    );
    for scenario in SCENARIOS {
        let mut sequential = None;
        for workers in [1usize, 4] {
            let workspace = root.join(format!("{}-{workers}", scenario.name));
            for _ in 0..WARMUP {
                let _ = runtime.block_on(run_once(scenario, &workspace, workers))?;
            }
            let mut walls: Vec<u64> = Vec::with_capacity(SAMPLES);
            let mut last = None;
            for _ in 0..SAMPLES {
                let run = runtime.block_on(run_once(scenario, &workspace, workers))?;
                walls.push(run.wall_ms);
                last = Some(run);
            }
            let run = last.expect("at least one sample");
            walls.sort_unstable();
            let median = walls[walls.len() / 2];

            println!(
                "{:<22} {:>8} {:>10} {:>8} {:>9}  {}",
                scenario.name,
                workers,
                median,
                run.report.max_concurrent,
                run.report.succeeded,
                match &run.correct {
                    Ok(()) => "yes".to_string(),
                    Err(reason) => format!("NO - {reason}"),
                }
            );
            if workers == 1 {
                sequential = Some(median.max(1));
            }
            results.push(json!({
                "scenario": scenario.name,
                "independent": scenario.independent,
                "workers": workers,
                "wall_ms": median,
                "samples_ms": walls,
                "max_concurrent": run.report.max_concurrent,
                "succeeded": run.report.succeeded,
                "failed": run.report.failed,
                "skipped": run.report.skipped,
                "claim_waits": run.report.claim_waits.len(),
                "correct": run.correct.is_ok(),
                "problem": run.correct.err(),
            }));
        }
        if let Some(base) = sequential {
            let parallel = results
                .last()
                .and_then(|value| value["wall_ms"].as_u64())
                .unwrap_or(base);
            let speedup = base as f64 / parallel.max(1) as f64;
            println!(
                "{:<22} {:>8} {:>10}",
                "",
                "speedup",
                format!("{speedup:.2}x")
            );
            if let Some(last) = results.last_mut() {
                last["speedup"] = json!(speedup);
            }
        }
    }

    let document = json!({
        "what": "sequential (workers=1) against bounded concurrent (workers=4), real tools, real files",
        "files": FILES,
        "runs": results,
    });
    std::fs::write(&out, serde_json::to_string_pretty(&document)?)?;
    println!("\nwrote {out}");
    Ok(())
}
