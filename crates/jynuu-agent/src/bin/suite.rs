//! Run real benchmark cases against a local model, and score them from outside.
//!
//! ```text
//! cargo run -p jynuu-agent --bin suite -- --cases benchmarks --engine mock
//! cargo run -p jynuu-agent --bin suite -- --engine real --model qwen --repeat 3
//! cargo run -p jynuu-agent --bin suite -- --baseline bench-results/a.json --candidate bench-results/b.json
//! ```
//!
//! The cases are data (`benchmarks/*.json`), the fixture is rebuilt for every
//! run, and the checks read the workspace afterwards - they never ask the agent
//! what it thinks it did. A result is written to `bench-results/<run>.json` and
//! `.csv`, and an earlier run is never overwritten.

use jynuu_agent::benchmark::{self, CaseResult, RunFile, RunHeader};
use jynuu_agent::agent::{Agent, AgentRun};
use jynuu_agent::registry::{AllowAll, ToolRegistry};
use jynuu_agent::transport::{CollectingSink, Transport};
use jynuu_core::config::ReasoningEffort;
use jynuu_llm::{ChatMessage, InferenceEngine, MockEngine, RecordingEngine};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use tokio_util::sync::CancellationToken;

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|arg| arg == name).and_then(|at| args.get(at + 1).cloned())
}

/// The commit and the files that are not committed, so a number carries the
/// code that produced it.
fn provenance() -> (String, Vec<String>) {
    let commit = std::process::Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".into());
    let dirty = std::process::Command::new("git")
        .args(["status", "--porcelain"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| {
            String::from_utf8_lossy(&out.stdout)
                .lines()
                .map(|line| line.trim().to_string())
                .collect()
        })
        .unwrap_or_default();
    (commit, dirty)
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis() as u64)
        .unwrap_or(0)
}

/// Compare two stored runs, if asked.
fn compare(paths: (String, String)) -> Result<(), Box<dyn std::error::Error>> {
    let read = |path: &str| -> Result<RunFile, Box<dyn std::error::Error>> {
        Ok(serde_json::from_str(&std::fs::read_to_string(path)?)?)
    };
    let baseline = read(&paths.0)?;
    let candidate = read(&paths.1)?;
    let comparison = benchmark::compare(&baseline, &candidate);
    println!(
        "{} -> {}: {} improved, {} regressed, {} unchanged, {} only in one run",
        comparison.baseline,
        comparison.candidate,
        comparison.improved.len(),
        comparison.regressed.len(),
        comparison.unchanged_passed.len() + comparison.unchanged_failed.len(),
        comparison.only_in_one.len()
    );
    for id in &comparison.improved {
        println!("  improved: {id}");
    }
    for id in &comparison.regressed {
        println!("  regressed: {id}");
    }
    for id in &comparison.unchanged_failed {
        println!("  still failing: {id}");
    }
    for id in &comparison.only_in_one {
        println!("  not in both runs: {id}");
    }
    println!("  calls {} , time {} ms", comparison.calls_delta, comparison.ms_delta);
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let (Some(baseline), Some(candidate)) = (flag(&args, "--baseline"), flag(&args, "--candidate")) {
        return compare((baseline, candidate));
    }

    let cases_dir = PathBuf::from(flag(&args, "--cases").unwrap_or_else(|| "benchmarks".into()));
    let results_dir = PathBuf::from(flag(&args, "--results").unwrap_or_else(|| "bench-results".into()));
    let engine_kind = flag(&args, "--engine").unwrap_or_else(|| "mock".into());
    let repetitions: usize = flag(&args, "--repeat").and_then(|value| value.parse().ok()).unwrap_or(1);
    let only: Option<Vec<String>> =
        flag(&args, "--only").map(|value| value.split(',').map(|id| id.trim().to_string()).filter(|id| !id.is_empty()).collect());
    let effort = ReasoningEffort::from_wire(&flag(&args, "--effort").unwrap_or_else(|| "low".into()))
        .ok_or("--effort must be off|low|medium|xhigh")?;

    let mut cases = benchmark::load_cases(&cases_dir)?;
    if let Some(only) = &only {
        cases.retain(|case| only.contains(&case.id));
        if cases.is_empty() {
            return Err("--only named no case in the directory".into());
        }
    }
    println!("{} case(s) from {}", cases.len(), cases_dir.display());

    let model_label;
    let inner: Arc<dyn InferenceEngine> = if engine_kind == "real" {
        let config = jynuu_core::config::AppConfig::from_env();
        let model: PathBuf = match flag(&args, "--model").as_deref() {
            Some(path) if Path::new(path).is_file() => PathBuf::from(path),
            Some("qwen") => config.models_dir.join("Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"),
            _ => jynuu_llm::preferred_model_path(&config),
        };
        if !model.is_file() {
            return Err(format!("model file not found: {}", model.display()).into());
        }
        println!("launching llama-server for {}", model.display());
        model_label = model.display().to_string();
        Arc::new(jynuu_llm::LlamaServerEngine::launch(&config, &model).await?)
    } else {
        model_label = "mock".to_string();
        Arc::new(MockEngine::new())
    };
    let recorder = Arc::new(RecordingEngine::new(inner));

    let (commit, dirty) = provenance();
    let started_ms = now_ms();
    let run_id = format!("run-{started_ms}-{}", std::process::id());
    let mut results: Vec<CaseResult> = Vec::new();

    for repetition in 1..=repetitions {
        for case in &cases {
            recorder.clear();
            let root = std::env::temp_dir().join(format!("jynuu-suite-{}-{}-{repetition}", std::process::id(), case.id));
            benchmark::build_fixture(case, &root)?;
            let sink = CollectingSink::new();
            let agent = Agent {
                engine: recorder.clone(),
                registry: Arc::new(ToolRegistry::new(&root)),
                transport: Arc::new(Transport::new(sink)),
                gate: Arc::new(AllowAll),
                cancel: CancellationToken::new(),
            };
            let preset = jynuu_core::presets::get(&case.preset).unwrap_or_else(jynuu_core::presets::default_preset);
            let mut history: Vec<ChatMessage> = Vec::new();
            let mut answer = String::new();
            let mut plan = None;
            let mut error_note: Option<String> = None;
            let mut stopped = false;
            let started = Instant::now();
            let mut messages: Vec<String> = vec![case.request.clone()];
            messages.extend(case.follow_ups.iter().cloned());
            for message in &messages {
                let run = AgentRun {
                    message: message.clone(),
                    history: history.clone(),
                    preset: preset.clone(),
                    mode: case.preset.clone(),
                    mode_source: "suite".into(),
                    workspace: root.clone(),
                    data_dir: None,
                    session_id: None,
                    max_tokens: jynuu_core::config::MAX_TOKENS,
                    temperature: Some(preset.temperature),
                    reasoning_effort: effort,
                    system_prompt: None,
                    documents: Vec::new(),
                    deck_type: None,
                    doc_type: None,
                    requested_tools: case.tools.clone(),
                    code_workspace: matches!(case.preset.as_str(), "code" | "fix"),
                    full_access: true,
                    run: None,
                    call_ceiling: Some(case.limits.max_calls),
                };
                match tokio::time::timeout(
                    std::time::Duration::from_secs(case.limits.max_case_seconds),
                    agent.run(run),
                )
                .await
                {
                    Ok(Ok(result)) => {
                        answer = result.text.clone();
                        if let Some(planned) = result.plan {
                            stopped = !planned.remaining.is_empty();
                            plan = Some(planned);
                        }
                        history.push(ChatMessage::user(message.clone()));
                        history.push(ChatMessage::assistant(result.text));
                    }
                    Ok(Err(error)) => {
                        error_note = Some(format!("agent error: {error}"));
                        break;
                    }
                    Err(_) => {
                        agent.cancel.cancel();
                        error_note = Some(format!("timeout after {}s", case.limits.max_case_seconds));
                        break;
                    }
                }
            }
            let ms = started.elapsed().as_millis() as u64;
            let calls = recorder.calls().len();
            let (score, checks) = benchmark::evaluate(case, &root, &answer, plan.as_ref());
            let cause = benchmark::classify(error_note.as_deref(), &score, plan.as_ref(), stopped);
            let failures: Vec<String> = checks
                .iter()
                .filter(|outcome| !outcome.passed)
                .map(|outcome| format!("{}: {}", outcome.rule, outcome.detail))
                .collect();
            println!(
                "{:<6} {:<22} {:<4} {:?}  {} call(s) {} ms  {}",
                case.id,
                case.category,
                if score.success { "PASS" } else { "FAIL" },
                cause,
                calls,
                ms,
                if score.success { String::new() } else { failures.first().cloned().unwrap_or_default() }
            );
            if let Some(note) = &error_note {
                println!("       {note}");
            }
            results.push(CaseResult {
                case_id: case.id.clone(),
                category: case.category.clone(),
                difficulty: case.difficulty,
                repetition,
                score,
                checks,
                cause,
                failures,
                calls,
                ms,
                answer_chars: answer.chars().count(),
                agent_verdict: None,
                step_errors: Default::default(),
            });
            let _ = std::fs::remove_dir_all(&root);
        }
    }

    let header = RunHeader {
        run_id,
        started_ms,
        engine: engine_kind.clone(),
        model: model_label,
        quantization: None,
        benchmark_version: benchmark::BENCHMARK_VERSION.to_string(),
        commit,
        dirty_files: dirty.len(),
        dirty: dirty.clone(),
        cases: cases.len(),
        repetitions,
    };
    let run = RunFile::new(header, results);
    println!("\n{}", run.summary());
    let profile = benchmark::profile(&run);
    for entry in &profile.categories {
        println!(
            "  {:<12} {}/{} passed, {}/{} requirements, {} call(s){}",
            entry.category,
            entry.passed,
            entry.runs,
            entry.requirements_met,
            entry.requirements_total,
            entry.calls,
            if entry.insufficient { "  (too few runs to rate)" } else { "" }
        );
    }
    if !profile.insufficient.is_empty() {
        println!("  insufficient evidence: {}", profile.insufficient.join(", "));
    }
    if !dirty.is_empty() {
        println!("  dirty tree: {} file(s); this result is not from a commit", dirty.len());
    }
    let (json, csv) = benchmark::write_run(&results_dir, &run)?;
    println!("wrote {} and {}", json.display(), csv.display());
    Ok(())
}
