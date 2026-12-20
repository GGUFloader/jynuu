//! A turn benchmark: how many model calls a turn makes, and how much each one
//! thinks.
//!
//! Latency without a GPU is `(calls x thinking tokens) / tokens per second`, so
//! a change to the turn's shape is only real once it is counted. This drives the
//! *real* agent - same registry, same orchestrator, same tools - over a fixed
//! prompt set and writes down every call it made.
//!
//! ```text
//! cargo run -p jynuu-agent --bin bench -- --engine mock --out bench-mock.json
//! cargo run -p jynuu-agent --bin bench -- --engine real --only s1,s2 --out bench-real.json
//! ```
//!
//! The mock engine answers instantly, so it measures the *shape* of a turn:
//! which calls happen, at what budget, and which return nothing. The real
//! engine measures what that shape costs in seconds. Run the mock set for every
//! change; run the real engine on a subset, because a single turn can take
//! minutes.

use jynuu_agent::{Agent, AgentRun, AllowAll, CollectingSink, ToolRegistry, Transport};
use jynuu_core::config::ReasoningEffort;
use jynuu_core::presets;
use jynuu_llm::{CallRecord, InferenceEngine, MockEngine, RecordingEngine};
use jynuu_protocol::StepStatus;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use tokio_util::sync::CancellationToken;

struct Prompt {
    id: &'static str,
    class: &'static str,
    message: &'static str,
}

/// Eight simple turns and four complex ones. Simple means "a person would
/// expect an answer in seconds"; complex means "the tools have to be used
/// together and the answer depends on what they return".
const PROMPTS: &[Prompt] = &[
    Prompt { id: "s1", class: "simple", message: "What is the capital of France?" },
    Prompt { id: "s2", class: "simple", message: "What is 17 * 23?" },
    Prompt { id: "s3", class: "simple", message: "In one sentence, what is this project for?" },
    Prompt { id: "s4", class: "simple", message: "Read hello.txt and tell me its first line." },
    Prompt { id: "s5", class: "simple", message: "How many files are in this folder?" },
    Prompt { id: "s6", class: "simple", message: "Show me the first five lines of notes.md." },
    Prompt { id: "s7", class: "simple", message: "Summarise hello.txt in one sentence." },
    Prompt { id: "s8", class: "simple", message: "Which markdown files are here?" },
    Prompt {
        id: "c1",
        class: "complex",
        message: "Read every markdown file, compare them, and write a summary document.",
    },
    Prompt {
        id: "c2",
        class: "complex",
        message: "Build a spreadsheet of the files in this folder with their sizes.",
    },
    Prompt {
        id: "c3",
        class: "complex",
        message: "Find where the word \"timeout\" appears in the docs and explain the context.",
    },
    Prompt {
        id: "c4",
        class: "complex",
        message: "Create a presentation about this project's goals from the notes.",
    },
];

#[derive(serde::Serialize)]
struct TurnReport {
    id: String,
    class: String,
    message: String,
    turn_ms: u64,
    calls: Vec<CallRecord>,
    call_count: usize,
    empty_outputs: usize,
    reasoning_chars: usize,
    completion_tokens: usize,
    budgeted_max_tokens: usize,
    /// What the turn sent, in characters. `llama-server` reports the
    /// completion's usage and nothing about the prompt, so the prompt is counted
    /// where it is built rather than estimated here.
    prompt_chars: usize,
    /// Times the masking window moved: one cache break each.
    epoch_breaks: usize,
    /// Calls that judged a step rather than did one. Nothing in this build is an
    /// L2 judge yet, so the number is 0 - reported, not omitted, because a count
    /// that never appears looks like a count nobody keeps.
    judge_calls: usize,
    rollbacks: usize,
    /// Steps that reached `Done`: the denominator of the phase's own gate,
    /// tokens per completed job.
    steps_done: usize,
    answer_chars: usize,
    outcome: String,
}

#[derive(serde::Serialize)]
struct Report {
    engine: String,
    effort: String,
    workspace: String,
    turns: Vec<TurnReport>,
    total_calls: usize,
    total_empty_outputs: usize,
    total_turn_ms: u64,
    total_prompt_chars: usize,
    total_completion_tokens: usize,
    total_epoch_breaks: usize,
    total_judge_calls: usize,
    total_rollbacks: usize,
    /// Tokens retained per step that finished. `null` when no step finished,
    /// because a rate over zero steps is not 0.
    tokens_per_completed_step: Option<f64>,
}

fn fixture(root: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(root.join("docs"))?;
    std::fs::write(
        root.join("hello.txt"),
        "Hello from the benchmark fixture.\nSecond line.\nThird line.\n",
    )?;
    std::fs::write(
        root.join("notes.md"),
        "# Notes\n\nThe project is a local-first desktop agent.\n\n- one\n- two\n- three\n",
    )?;
    std::fs::write(
        root.join("docs/intro.md"),
        "# Intro\n\nA request that waits on a timeout is retried twice.\n",
    )?;
    std::fs::write(root.join("main.rs"), "fn main() {\n    let foo = 1;\n    println!(\"{foo}\");\n}\n")?;
    std::fs::write(root.join("data.csv"), "name,size\nhello.txt,64\nnotes.md,80\n")?;
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| -> Option<String> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1).cloned())
    };
    let engine_kind = flag("--engine").unwrap_or_else(|| "mock".to_string());
    let out = flag("--out");
    let effort = flag("--effort").unwrap_or_else(|| "xhigh".to_string());
    let only: Option<Vec<String>> = flag("--only").map(|v| {
        v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()
    });
    let keep = args.iter().any(|a| a == "--keep");
    let turn_timeout = flag("--turn-timeout-secs")
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(900);

    let effort = ReasoningEffort::from_wire(&effort).ok_or_else(|| {
        format!("--effort must be one of off, low, medium, xhigh - not {effort:?}")
    })?;

    let root: PathBuf = std::env::temp_dir().join(format!("jynuu-bench-{}", std::process::id()));
    fixture(&root)?;

    let inner: Arc<dyn InferenceEngine> = if engine_kind == "real" {
        let config = jynuu_core::config::AppConfig::from_env();
        let model = jynuu_llm::preferred_model_path(&config);
        println!("launching llama-server for {}", model.display());
        Arc::new(jynuu_llm::LlamaServerEngine::launch(&config, &model).await?)
    } else {
        Arc::new(MockEngine::new())
    };
    let recorder = Arc::new(RecordingEngine::new(inner));

    let mut turns = Vec::new();
    for prompt in PROMPTS {
        if let Some(only) = &only {
            if !only.iter().any(|id| id == prompt.id) {
                continue;
            }
        }
        recorder.clear();
        let sink = CollectingSink::new();
        let agent = Agent {
            engine: recorder.clone(),
            registry: Arc::new(ToolRegistry::new(&root)),
            transport: Arc::new(Transport::new(sink)),
            gate: Arc::new(AllowAll),
            cancel: CancellationToken::new(),
        };
        let run = AgentRun {
            message: prompt.message.to_string(),
            history: Vec::new(),
            preset: presets::get("general").unwrap_or_else(presets::default_preset),
            mode: "general".to_string(),
            mode_source: "default".to_string(),
            workspace: root.clone(),
            data_dir: None,
            session_id: None,
            max_tokens: jynuu_core::config::MAX_TOKENS,
            temperature: Some(1.0),
            reasoning_effort: effort,
            system_prompt: None,
            documents: Vec::new(),
            deck_type: None,
            doc_type: None,
            requested_tools: None,
            code_workspace: false,
            full_access: false,
            run: None,
            call_ceiling: None,
        };

        let started = Instant::now();
        let cancel = agent.cancel.clone();
        // Reported by the turn itself, not inferred here: the epoch that moved
        // is the one fact that says a cache break happened.
        let mut epoch_breaks = 0usize;
        let mut rollbacks = 0usize;
        let mut steps_done = 0usize;
        let outcome = match tokio::time::timeout(
            std::time::Duration::from_secs(turn_timeout),
            agent.run(run),
        )
        .await
        {
            Ok(Ok(result)) => {
                epoch_breaks = result.epoch_breaks;
                rollbacks = result.rollbacks;
                steps_done = result
                    .plan
                    .as_ref()
                    .map(|plan| {
                        plan.steps
                            .iter()
                            .filter(|step| step.status == StepStatus::Done)
                            .count()
                    })
                    .unwrap_or(0);
                format!("ok: {} chars, {} steps", result.text.chars().count(), result.steps.len())
            }
            Ok(Err(error)) => format!("error: {error}"),
            Err(_) => {
                cancel.cancel();
                format!("timeout after {turn_timeout}s")
            }
        };
        let turn_ms = started.elapsed().as_millis() as u64;

        let calls = recorder.calls();
        let report = TurnReport {
            id: prompt.id.to_string(),
            class: prompt.class.to_string(),
            message: prompt.message.to_string(),
            turn_ms,
            call_count: calls.len(),
            empty_outputs: calls.iter().filter(|c| c.empty_output).count(),
            reasoning_chars: calls.iter().map(|c| c.reasoning_chars).sum(),
            completion_tokens: calls.iter().map(|c| c.completion_tokens).sum(),
            budgeted_max_tokens: calls.iter().map(|c| c.max_tokens).sum(),
            prompt_chars: calls.iter().map(|c| c.prompt_chars).sum(),
            epoch_breaks,
            judge_calls: calls.iter().filter(|call| call.purpose == "judge").count(),
            rollbacks,
            steps_done,
            answer_chars: 0,
            outcome,
            calls,
        };
        println!(
            "{:<3} {:<8} {:>6} ms  {:>2} calls  {:>2} empty  {:>6} reasoning chars  \
             {:>7} sent / {:>5} kept  {:>2} breaks  {}",
            report.id,
            report.class,
            report.turn_ms,
            report.call_count,
            report.empty_outputs,
            report.reasoning_chars,
            report.prompt_chars,
            report.completion_tokens,
            report.epoch_breaks,
            report.outcome
        );
        turns.push(report);
    }

    let report = Report {
        engine: engine_kind.clone(),
        effort: effort.as_str().to_string(),
        workspace: root.display().to_string(),
        total_calls: turns.iter().map(|t| t.call_count).sum(),
        total_empty_outputs: turns.iter().map(|t| t.empty_outputs).sum(),
        total_turn_ms: turns.iter().map(|t| t.turn_ms).sum(),
        total_prompt_chars: turns.iter().map(|t| t.prompt_chars).sum(),
        total_completion_tokens: turns.iter().map(|t| t.completion_tokens).sum(),
        total_epoch_breaks: turns.iter().map(|t| t.epoch_breaks).sum(),
        total_judge_calls: turns.iter().map(|t| t.judge_calls).sum(),
        total_rollbacks: turns.iter().map(|t| t.rollbacks).sum(),
        tokens_per_completed_step: {
            let done: usize = turns.iter().map(|t| t.steps_done).sum();
            let kept: usize = turns.iter().map(|t| t.completion_tokens).sum();
            (done > 0).then(|| kept as f64 / done as f64)
        },
        turns,
    };

    println!(
        "\n{} turn(s), {} model call(s), {} empty output(s), {} ms",
        report.turns.len(),
        report.total_calls,
        report.total_empty_outputs,
        report.total_turn_ms
    );
    // The four numbers a change to the turn's shape has to move: what it sent,
    // what it kept, how many times it broke the engine's cached prefix, and how
    // many undo and judge calls it bought.
    println!(
        "tokens: {} chars sent, {} kept, {:.2} kept per completed step | \
         cache breaks: {} | judge calls: {} | rollbacks: {}",
        report.total_prompt_chars,
        report.total_completion_tokens,
        report.tokens_per_completed_step.unwrap_or(0.0),
        report.total_epoch_breaks,
        report.total_judge_calls,
        report.total_rollbacks
    );

    if let Some(path) = out {
        std::fs::write(&path, serde_json::to_string_pretty(&report)?)?;
        println!("wrote {path}");
    }
    if !keep {
        let _ = std::fs::remove_dir_all(&root);
    } else {
        println!("fixture kept at {}", root.display());
    }
    Ok(())
}
