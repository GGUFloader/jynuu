//! The model-led turn loop.
//!
//! One model call chooses one action: a tool call or a finish. The action is
//! recorded as a real step, executed through the same orchestrator as the
//! planned path, and its result is appended to the conversation. The next call
//! sees what happened and decides again. There is no plan written before the
//! work, and no plan JSON shown to the user.
//!
//! The planned path (`Agent::run`) stays for direct questions, deterministic
//! fan-out, the existing tests and rollback. This module shares its safety:
//! approvals, sandbox, backups, acceptance probes, verification, the report and
//! run-state resume all run on the loop's own step log.

use crate::action::{self, Action, ActionInput};
use crate::agent::{
    apply_run_options_to_steps, capture_step, class_of, collect_evidence_with, commit_run,
    evidence_answer, finish_run, notice_row, thinking_row, Agent, AgentRun, RunResult,
};
use crate::orchestrator::{call_signature, describe_call, Orchestrator};
use crate::planner;
use jynuu_core::config::{
    TurnClass, CONTEXT_FILE_CONTEXT_CHARS, CONTEXT_FILE_EXCERPT_MIN_CHARS,
    CONTEXT_PRESSURE_PERCENT, MAX_TOKENS, READ_OBSERVATION_CHARS, SHELL_OBSERVATION_CHARS,
    STEP_RESULT_STORE_CHARS, TRUNCATION_CONTINUATIONS,
};
use jynuu_core::Result;
use jynuu_llm::{budget_for, ChatMessage, ChatRequest, InferenceEngine, Purpose};
use jynuu_protocol::{ActivityRow, Plan, PlanStep, StepStatus};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Instant;

/// Why the loop stopped before finishing. Both kinds leave the run resumable
/// and report what was done; only the reason differs.
enum Stop {
    Spent(crate::meter::Spent),
    Context(String),
    Stalled(String),
}

impl Stop {
    fn describe(&self) -> String {
        match self {
            Self::Spent(spent) => spent.describe(),
            Self::Context(reason) => {
                format!("the input did not fit the context window ({reason})")
            }
            Self::Stalled(reason) => reason.clone(),
        }
    }
}

/// Record a context refusal as the turn's stop, save it with the run state and
/// tell the reader. The answer is then written from evidence without another
/// model call: a run that already spent calls on a request the engine rejected
/// as too large does not spend the reserved one on a likely second rejection.
fn stop_on_context(
    agent: &Agent,
    run: &mut AgentRun,
    engine: &Arc<dyn InferenceEngine>,
    reason: String,
    rows: &mut Vec<ActivityRow>,
) -> Stop {
    let note = format!(
        "Stopped: the input did not fit the model's context window. {reason}. The run stays \
         resumable."
    );
    agent.transport.notice(note.clone());
    rows.push(notice_row(&note));
    crate::agent::record_context_stop(run, engine, &reason);
    Stop::Context(reason)
}

impl Agent {
    /// Run a turn as a model-led tool loop.
    ///
    /// Direct questions and deterministic fan-out keep the planned path: the
    /// first has no tool to choose, and the second is a `for` loop in code.
    pub async fn run_loop(&self, mut run: AgentRun) -> Result<RunResult> {
        // A resumed turn continues the request the run was started for, not
        // the word "continue".
        if let Some(active) = run.run.as_ref() {
            if active.state.is_resumable() && !active.state.message.trim().is_empty() {
                run.message = active.state.message.clone();
            }
        }

        let class = class_of(&run);
        let allowed_by_preset = run.preset.allowed_for(run.code_workspace);
        let blocked_by_preset = run.preset.blocked_for(run.code_workspace);
        let allowed = self.registry.resolve_active_tools(
            run.requested_tools.as_deref(),
            allowed_by_preset.as_deref(),
            &blocked_by_preset,
        );
        let fanout = if allowed.iter().any(|name| name == "append_line") {
            jynuu_core::fanout::detect(&run.message, &run.workspace)
        } else {
            None
        };
        if class == TurnClass::Direct || fanout.is_some() {
            return self.run(run).await;
        }

        let started = Instant::now();
        let meter = crate::meter::Meter::from_config();
        let meter = match run.call_ceiling {
            Some(ceiling) => crate::meter::Meter::new(ceiling, meter.ceiling_time()),
            None => meter,
        };
        let metered: Arc<dyn InferenceEngine> = Arc::new(crate::meter::MeteredEngine::new(
            self.engine.clone(),
            meter.clone(),
        ));
        let usage_transport = self.transport.clone();
        // Which transcript messages the last compression pass folded or
        // dropped. The read ledger keeps the page text for these and the
        // working-file block restores it in the next call, so the model can
        // still copy `old_string` instead of re-reading the file forever.
        let hidden_messages: Arc<std::sync::Mutex<std::collections::HashSet<usize>>> =
            Arc::new(std::sync::Mutex::new(std::collections::HashSet::new()));
        let hidden_sink = {
            let hidden_messages = hidden_messages.clone();
            Arc::new(move |indices: Vec<usize>| {
                *hidden_messages
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) =
                    indices.into_iter().collect();
            })
        };
        let engine: Arc<dyn InferenceEngine> = Arc::new(
            crate::meter::AdmittingEngine::with_retry(metered, meter.clone(), None)
                .with_usage_sink(Arc::new(move |usage| {
                    usage_transport.context_usage(usage)
                }))
                .with_hidden_sink(hidden_sink),
        );
        let began = std::time::SystemTime::now();
        let mut tokens = 0usize;
        let mut rows: Vec<ActivityRow> = Vec::new();
        let fresh = run
            .run
            .as_ref()
            .map(|active| active.state.jobs.is_empty())
            .unwrap_or(false);

        self.transport.emit(jynuu_protocol::ServerEvent::AgentStarted {
            preset: run.preset.id.to_string(),
            workspace: run.workspace.display().to_string(),
            mode_source: run.mode_source.clone(),
            message_id: String::new(),
        });

        let catalog = self.registry.planner_catalog(&allowed);
        let documents: Vec<String> = run
            .documents
            .iter()
            .map(|path| path.display().to_string())
            .collect();
        let mode_note = jynuu_core::prompt::mode_note(&run.preset, &allowed);
        let workspace_note = self.planning_note(&run, "", &documents).await;

        let mut plan = Plan {
            goal: run.message.clone(),
            steps: Vec::new(),
            remaining: Vec::new(),
            scope: Vec::new(),
            deliverables: Vec::new(),
        };

        // Restore finished work from the run state. The state file says what
        // the run believed; the environment says what is true, so a finished
        // write is re-probed before it counts as done.
        let mut resume_notes: Vec<String> = Vec::new();
        if let Some(active) = run.run.as_ref() {
            if active.state.is_resumable() {
                let run_id = active.state.run_id.clone();
                let jobs = active.state.jobs.clone();
                let mut restored = Vec::new();
                let mut skipped = 0usize;
                for job in jobs {
                    let Some(tool) = job.tool.clone() else {
                        continue;
                    };
                    let Some(parameters) = job.parameters.clone() else {
                        continue;
                    };
                    let mut step = PlanStep {
                        number: job.number,
                        description: job.description.clone(),
                        tool: Some(tool),
                        parameters,
                        status: job.status,
                        result: job.result.clone(),
                        error: job.error.clone(),
                        verification: job.verification.clone(),
                        attempts: 1,
                        ..PlanStep::default()
                    };
                    match job.status {
                        StepStatus::Done => {
                            let mut probe = step.clone();
                            if crate::acceptance::apply(&mut probe, &run.workspace) {
                                step.acceptance = probe.acceptance;
                                step.verification = probe.verification;
                                step.evidence = probe.evidence;
                                step.status = StepStatus::Done;
                                skipped += 1;
                            } else {
                                step.status = StepStatus::Failed;
                                step.error = Some(
                                    "the earlier result no longer passes its check".to_string(),
                                );
                            }
                        }
                        StepStatus::Pending | StepStatus::Running => {
                            step.status = StepStatus::Failed;
                            step.error = Some("interrupted before it finished".to_string());
                        }
                        _ => {}
                    }
                    let outcome = match step.status {
                        StepStatus::Done => step
                            .result
                            .clone()
                            .unwrap_or_else(|| "done in the earlier run".to_string()),
                        StepStatus::Failed => step
                            .error
                            .clone()
                            .unwrap_or_else(|| "failed in the earlier run".to_string()),
                        other => format!("was {}", status_word(other)),
                    };
                    resume_notes.push(format!(
                        "- Step {} ({}): {} - {}",
                        step.number,
                        step.description,
                        status_word(step.status),
                        jynuu_core::json::clip(&outcome, 400)
                    ));
                    restored.push(step);
                }
                if !restored.is_empty() {
                    plan.steps = restored;
                    plan.renumber();
                    let note = format!(
                        "Resuming run {run_id}: {} earlier step(s) restored.",
                        plan.steps.len()
                    );
                    self.transport.notice(note.clone());
                    rows.push(notice_row(&note));
                    if let Some(active) = run.run.as_mut() {
                        let _ = active.event(&crate::run_state::Event::RunResumed { skipped });
                    }
                }
            }
        }

        if fresh {
            commit_run(
                &mut run,
                &plan,
                Some(&crate::run_state::Event::RunStarted {
                    goal: plan.goal.clone(),
                }),
            );
        } else if !plan.steps.is_empty() {
            commit_run(&mut run, &plan, None);
        }

        // The turn's tools only see the background commands this conversation
        // started, and the loop drains the same registry the API layer resumes
        // from, so a completion reaches whichever of the two is listening.
        let mut scoped = (*self.registry).clone();
        scoped.set_session_id(run.session_id.clone());
        let registry = Arc::new(scoped);
        let background = registry.background();
        let session = run.session_id.clone();

        let mut orchestrator = Orchestrator::new(
            registry.clone(),
            self.transport.clone(),
            self.gate.clone(),
            run.preset.auto_approve_write && !run.preset.auto_approve_command,
        )
        .without_dedupe();
        orchestrator.auto_approve = run.full_access;

        let mut guard = crate::loopguard::LoopGuard::new();
        let mut read_ledger = ReadLedger::default();
        let mut rollback = crate::rollback::Rollback::new();
        let mut epoch = crate::context::Epoch::new();
        // Message indices this loop has persistently folded to a stub in
        // `messages`. Kept across calls so the working-file block restores
        // their pages and later calls start from the compacted transcript
        // instead of re-folding the full one.
        let mut persisted_hidden: std::collections::HashSet<usize> =
            std::collections::HashSet::new();
        let act_budget = budget_for(Purpose::Act, run.reasoning_effort, MAX_TOKENS);
        let act_max_input = crate::context::budget::envelope_for_budget(
            self.engine.window(),
            &act_budget,
            0,
        )
        .map(|envelope| envelope.max_input)
        .unwrap_or(0);
        let mut rollbacks = 0usize;
        let mut drafts = 0usize;
        let mut artifacts: std::collections::HashMap<
            usize,
            crate::context::artifact::ArtifactRef,
        > = std::collections::HashMap::new();
        let mut stopped: Option<Stop> = None;
        let mut finish_description: Option<String> = None;

        let mut messages = {
            let input = ActionInput {
                message: &run.message,
                history: &run.history,
                preset: &run.preset,
                catalog: &catalog,
                system_prompt: run.system_prompt.as_deref(),
                documents: &documents,
                workspace_note: &workspace_note,
                mode_note: &mode_note,
                tool_names: &allowed,
                model: &self.engine.info().profile,
            };
            action::action_messages(&input)
        };
        if !resume_notes.is_empty() {
            messages.push(ChatMessage::user(format!(
                "Earlier work in this run (restored from the run state):\n{}\n\n\
                 Continue from here. Do not repeat work that is already done.",
                resume_notes.join("\n")
            )));
        }
        let schema = action::action_schema(&allowed);

        loop {
            if self.cancel.is_cancelled() {
                finish_run(&mut run, &plan, crate::run_state::RunStatus::Cancelled);
                return Ok(self.cancelled_result(
                    &plan,
                    "",
                    rows,
                    tokens,
                    started,
                    epoch.moves,
                    rollbacks,
                ));
            }
            if let Some(spent) = meter.out_of_room() {
                stopped = Some(Stop::Spent(spent));
                let note = format!(
                    "Stopped: {} is spent. The run stays resumable.",
                    spent.describe()
                );
                self.transport.notice(note.clone());
                rows.push(notice_row(&note));
                break;
            }
            // Safe boundary between action calls: a queued manual compaction,
            // memory action or explicit note runs here, never mid-stream.
            self.transport.boundary(engine.clone(), meter.work_room()).await;

            // A background command that settled while the loop was working is
            // claimed here and handed to the model as a notification, so a
            // completion that lands mid-turn costs no second turn. A result a
            // `wait` call already returned inline was claimed there and is not
            // repeated.
            for job in background.take_finished_for(session.as_deref()) {
                let note = format!(
                    "Background command finished: `{}` ({}, shell ID {})",
                    jynuu_core::json::clip(&job.command, 120),
                    job.status.as_str(),
                    job.id
                );
                self.transport.notice(note.clone());
                rows.push(notice_row(&note));
                messages.push(ChatMessage::user(job.message));
            }

            let step_hint = plan.steps.last().map(|step| step.number);
            self.transport
                .phase_at("working", Some("running"), step_hint);
            // Summary compaction at the pressure line, ported from OpenCode
            // v2.6.4: when the transcript reaches the ceiling, one call writes
            // a structured summary of the old part and the newest tokens stay
            // verbatim beside it in `<conversation-checkpoint>`, so the model
            // keeps the finding it just made (exact paths, symbols, error
            // strings) instead of losing it to a stub. When the summary call
            // is unavailable or fails, fall back to the in-place folding below,
            // which never loses the message slots the read ledger names.
            if act_max_input > 0 {
                let window = self.engine.window();
                let window_tokens = crate::context::budget::effective_window(
                    window.requested as usize,
                    window.fitted as usize,
                    window.trained.map(|trained| trained as usize),
                    window.per_sequence as usize,
                );
                let outcome = crate::context::compaction::compact(
                    &*self.engine,
                    &messages,
                    window_tokens,
                    &self.cancel,
                )
                .await;
                let mut summarized = false;
                if let crate::context::compaction::Outcome::Compacted { summary, keep_from } =
                    outcome
                {
                    apply_compaction(
                        &mut messages,
                        &summary,
                        keep_from,
                        &mut read_ledger,
                        &mut persisted_hidden,
                    );
                    summarized = true;
                }
                if !summarized {
                    let policy = crate::context::compress::Policy::for_input(act_max_input);
                    let folded = crate::context::compress::fold_in_place(
                        &mut messages,
                        act_max_input,
                        &policy,
                    );
                    for index in folded.hidden {
                        persisted_hidden.insert(index);
                    }
                }
            }
            let restore_budget = file_context_budget(&messages, act_max_input);
            let (restore_message, restored_entries) =
                file_context_restore(&read_ledger, &persisted_hidden, restore_budget);
            let mut call_messages = messages.clone();
            if let Some(message) = restore_message {
                call_messages.push(message);
            }
            let (chosen, raw) = match self
                .ask_action(&engine, &run, &call_messages, &schema, step_hint, &mut rows)
                .await
            {
                Ok(value) => value,
                Err(error) if matches!(error, jynuu_core::LoaderError::Cancelled) => {
                    finish_run(&mut run, &plan, crate::run_state::RunStatus::Cancelled);
                    return Ok(self.cancelled_result(
                        &plan,
                        "",
                        rows,
                        tokens,
                        started,
                        epoch.moves,
                        rollbacks,
                    ));
                }
                Err(error)
                    if matches!(
                        error,
                        jynuu_core::LoaderError::InputContextExceeded(_)
                    ) =>
                {
                    // No generic repair ladder and no second answer call for a
                    // prompt the engine rejected as too large. The one smaller
                    // retry (if any) already happened inside the admitting
                    // engine; the stop is saved with the window and revision.
                    let reason = error.to_string();
                    stopped = Some(stop_on_context(
                        self,
                        &mut run,
                        &engine,
                        reason,
                        &mut rows,
                    ));
                    break;
                }
                Err(error) if matches!(error, jynuu_core::LoaderError::OutputTruncated(_)) => {
                    let note = format!(
                        "The action reply was cut off at the output limit: {error}. Reporting \
                         what the work produced."
                    );
                    self.transport.notice(note.clone());
                    rows.push(notice_row(&note));
                    break;
                }
                Err(error) => {
                    let note = format!(
                        "The action call failed ({error}); reporting what the work produced."
                    );
                    self.transport.notice(note.clone());
                    rows.push(notice_row(&note));
                    break;
                }
            };

            // Keep the compression result for the messages this step will
            // consult. Repair and draft calls use the same engine and publish
            // their own hidden indices for their own prompts; those indices do
            // not name messages in `messages`.
            let action_hidden = hidden_messages
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone();

            match chosen {
                Action::Finish { description } => {
                    finish_description = Some(description);
                    break;
                }
                Action::Tool {
                    name,
                    parameters,
                    description,
                } => {
                    let raw = raw.trim().to_string();
                    let mut parameters = parameters;
                    if name == "shell" {
                        parameters = crate::tools::shell::normalize_shell_args(&parameters);
                    }
                    if name == "write" {
                        if let Some(object) = parameters.as_object_mut() {
                            object.remove("content");
                        }
                    }
                    let number = plan.steps.len() + 1;
                    let description = if description.trim().is_empty() {
                        describe_call(&name, &parameters)
                    } else {
                        description.trim().to_string()
                    };
                    let mut step = PlanStep {
                        number,
                        description,
                        tool: Some(name.clone()),
                        parameters,
                        status: StepStatus::Pending,
                        ..PlanStep::default()
                    };
                    apply_run_options_to_steps(std::slice::from_mut(&mut step), &run);
                    plan.steps.push(step);
                    let index = plan.steps.len() - 1;
                    if plan.steps.len() == 1 {
                        self.transport.plan("written", &plan);
                    } else {
                        self.transport.plan_step(&plan);
                    }
                    let job_started = Instant::now();

                    let describe = |tool: &str| {
                        self.registry.get(tool).map(|tool| {
                            planner::parameters_schema(&tool.schema(), tool.drafted_parameter())
                        })
                    };
                    let validate = |tool: &str, args: &Value| {
                        let tool_impl = self.registry.get(tool);
                        let schema = tool_impl.as_ref().map(|tool| tool.schema());
                        let drafted =
                            tool_impl.as_ref().and_then(|tool| tool.drafted_parameter());
                        planner::validate_call(schema.as_ref(), args, drafted)
                    };

                    if validate(&name, &plan.steps[index].parameters).is_err() {
                        if meter.work_room() < 2 {
                            if let Some(spent) = meter.out_of_room() {
                                stopped = Some(Stop::Spent(spent));
                            }
                            let observation = fail_step(
                                self,
                                &mut run,
                                &mut plan,
                                index,
                                "no model calls left to repair the call parameters".to_string(),
                                0,
                                &mut rows,
                                &mut guard,
                                job_started,
                            );
                            messages.push(ChatMessage::assistant(raw));
                            messages.push(ChatMessage::user(observation));
                            break;
                        }
                        let repair = planner::complete_step_parameters(
                            engine.clone(),
                            Some(&self.transport),
                            &mut plan.steps[index..=index],
                            &describe,
                            &validate,
                            run.reasoning_effort,
                            None,
                            &self.cancel,
                        )
                        .await;
                        if let Some(row) = thinking_row(&self.transport, Some(number)) {
                            rows.push(row);
                        }
                        match repair {
                            Ok(_) => {}
                            Err(error)
                                if matches!(error, jynuu_core::LoaderError::Cancelled) =>
                            {
                                finish_run(
                                    &mut run,
                                    &plan,
                                    crate::run_state::RunStatus::Cancelled,
                                );
                                return Ok(self.cancelled_result(
                                    &plan,
                                    "",
                                    rows,
                                    tokens,
                                    started,
                                    epoch.moves,
                                    rollbacks,
                                ));
                            }
                            Err(error)
                                if matches!(
                                    error,
                                    jynuu_core::LoaderError::InputContextExceeded(_)
                                ) =>
                            {
                                let reason = error.to_string();
                                stopped = Some(stop_on_context(
                                    self,
                                    &mut run,
                                    &engine,
                                    reason,
                                    &mut rows,
                                ));
                                break;
                            }
                            Err(error) => {
                                let observation = fail_step(
                                    self,
                                    &mut run,
                                    &mut plan,
                                    index,
                                    format!("Could not repair the call parameters: {error}"),
                                    0,
                                    &mut rows,
                                    &mut guard,
                                    job_started,
                                );
                                messages.push(ChatMessage::assistant(raw));
                                messages.push(ChatMessage::user(observation));
                                continue;
                            }
                        }
                    }
                    if let Err(error) = validate(&name, &plan.steps[index].parameters) {
                        let observation = fail_step(
                            self,
                            &mut run,
                            &mut plan,
                            index,
                            format!("The call is not valid: {error}"),
                            0,
                            &mut rows,
                            &mut guard,
                            job_started,
                        );
                        messages.push(ChatMessage::assistant(raw));
                        messages.push(ChatMessage::user(observation));
                        continue;
                    }

                    // DeepSeek Harness's read-before-edit policy: a mutation of
                    // an existing file needs an observation from a read in this
                    // turn, and the file must still be at the version that read
                    // saw. A refusal tells the model to read or re-read instead
                    // of spending a repair call on a file it has not seen.
                    if let Some(reason) = read_ledger.mutation_refusal(
                        &name,
                        &plan.steps[index].parameters,
                        &run.workspace,
                    ) {
                        let observation = fail_step(
                            self,
                            &mut run,
                            &mut plan,
                            index,
                            reason,
                            0,
                            &mut rows,
                            &mut guard,
                            job_started,
                        );
                        messages.push(ChatMessage::assistant(raw));
                        messages.push(ChatMessage::user(observation));
                        continue;
                    }

                    if name == "edit" && meter.out_of_room().is_none() {
                        match self
                            .prepare_edit(&engine, &mut plan, index, &run, &mut rows)
                            .await
                        {
                            Ok(()) => {}
                            Err(error)
                                if matches!(error, jynuu_core::LoaderError::Cancelled) =>
                            {
                                finish_run(
                                    &mut run,
                                    &plan,
                                    crate::run_state::RunStatus::Cancelled,
                                );
                                return Ok(self.cancelled_result(
                                    &plan,
                                    "",
                                    rows,
                                    tokens,
                                    started,
                                    epoch.moves,
                                    rollbacks,
                                ));
                            }
                            Err(error)
                                if matches!(
                                    error,
                                    jynuu_core::LoaderError::InputContextExceeded(_)
                                ) =>
                            {
                                let reason = error.to_string();
                                stopped = Some(stop_on_context(
                                    self,
                                    &mut run,
                                    &engine,
                                    reason,
                                    &mut rows,
                                ));
                                break;
                            }
                            Err(error) => {
                                self.transport.notice(format!(
                                    "Could not repair the edit in step {number}: {error}"
                                ));
                            }
                        }
                        if let Some(row) = thinking_row(&self.transport, Some(number)) {
                            rows.push(row);
                        }
                    }

                    let drafted_parameter = self
                        .registry
                        .get(&name)
                        .and_then(|tool| tool.drafted_parameter());
                    let needs_draft = drafted_parameter
                        .map(|parameter| {
                            parameter == "content"
                                || plan.steps[index]
                                    .parameters
                                    .get(parameter)
                                    .and_then(Value::as_str)
                                    .map(|value| value.trim().is_empty())
                                    .unwrap_or(true)
                        })
                        .unwrap_or(false);
                    if needs_draft {
                        if let Some(spent) = meter.out_of_room() {
                            stopped = Some(Stop::Spent(spent));
                            let observation = fail_step(
                                self,
                                &mut run,
                                &mut plan,
                                index,
                                "stopped before writing the file body: no model calls left"
                                    .to_string(),
                                0,
                                &mut rows,
                                &mut guard,
                                job_started,
                            );
                            messages.push(ChatMessage::assistant(raw));
                            messages.push(ChatMessage::user(observation));
                            break;
                        }
                        match self
                            .draft_step(
                                &engine,
                                &mut plan,
                                index,
                                &run,
                                &mut drafts,
                                &mut epoch,
                                &mut rows,
                                &artifacts,
                            )
                            .await
                        {
                            Ok(_) => {}
                            Err(error)
                                if matches!(error, jynuu_core::LoaderError::Cancelled) =>
                            {
                                finish_run(
                                    &mut run,
                                    &plan,
                                    crate::run_state::RunStatus::Cancelled,
                                );
                                return Ok(self.cancelled_result(
                                    &plan,
                                    "",
                                    rows,
                                    tokens,
                                    started,
                                    epoch.moves,
                                    rollbacks,
                                ));
                            }
                            Err(error)
                                if matches!(
                                    error,
                                    jynuu_core::LoaderError::InputContextExceeded(_)
                                ) =>
                            {
                                let reason = error.to_string();
                                stopped = Some(stop_on_context(
                                    self,
                                    &mut run,
                                    &engine,
                                    reason,
                                    &mut rows,
                                ));
                                break;
                            }
                            Err(error) => {
                                let observation = fail_step(
                                    self,
                                    &mut run,
                                    &mut plan,
                                    index,
                                    format!("Could not write the file body: {error}"),
                                    0,
                                    &mut rows,
                                    &mut guard,
                                    job_started,
                                );
                                messages.push(ChatMessage::assistant(raw));
                                messages.push(ChatMessage::user(observation));
                                continue;
                            }
                        }
                    }

                    let executed = plan.steps[index].clone();
                    let tool = executed.tool.clone().unwrap_or_default();
                    let signature = call_signature(&tool, &executed.parameters);
                    let attempts = orchestrator.attempts(&tool, &executed.parameters);
                    match guard.before_call(&signature, attempts) {
                        crate::loopguard::Verdict::Allow => {}
                        crate::loopguard::Verdict::Advise(note) => {
                            self.transport.notice(note.clone());
                            rows.push(notice_row(&note));
                        }
                        crate::loopguard::Verdict::Refuse(reason) => {
                            let observation = fail_step(
                                self,
                                &mut run,
                                &mut plan,
                                index,
                                reason,
                                attempts.max(1),
                                &mut rows,
                                &mut guard,
                                job_started,
                            );
                            messages.push(ChatMessage::assistant(raw));
                            messages.push(ChatMessage::user(observation));
                            continue;
                        }
                    }

                    // Five looks in a row with no decision: the sixth is
                    // refused before it runs, so the budget is not spent on
                    // another slice of a file the model has already seen.
                    // This is the action loop's stall point, so the progress
                    // reviewer is asked here (OpenCode's goal judge): a usable
                    // verdict replaces the structural count with
                    // `same_reason || !progress` and gives the model a next
                    // step; a missing verdict keeps the structural rule.
                    if let Some(mut reason) =
                        guard.look_only_refusal(&tool, Some(&executed.parameters))
                    {
                        let verdict = if meter.out_of_room().is_none()
                            && meter.work_room() >= 2
                        {
                            match crate::progress::review(
                                engine.as_ref(),
                                &plan.goal,
                                &plan,
                                &rows,
                                None,
                                &self.cancel,
                            )
                            .await
                            {
                                Some(review) => {
                                    if let Some(next) = review.next_step.as_deref() {
                                        reason.push_str(&format!(
                                            " Reviewer next step: {next}."
                                        ));
                                    }
                                    guard.after_review(review.progress, &review.reason)
                                }
                                None => guard.after_round(false),
                            }
                        } else {
                            guard.after_round(false)
                        };
                        if let crate::loopguard::Verdict::Refuse(stop_reason) = verdict {
                            let note = format!("Stopped: {stop_reason}");
                            self.transport.notice(note.clone());
                            rows.push(notice_row(&note));
                            let observation = refuse_step(
                                self,
                                &mut run,
                                &mut plan,
                                index,
                                stop_reason.clone(),
                                meter.work_room_opt(),
                                &mut rows,
                                job_started,
                            );
                            messages.push(ChatMessage::assistant(raw));
                            messages.push(ChatMessage::user(observation));
                            stopped = Some(Stop::Stalled(stop_reason));
                            break;
                        }
                        let observation = refuse_step(
                            self,
                            &mut run,
                            &mut plan,
                            index,
                            reason,
                            meter.work_room_opt(),
                            &mut rows,
                            job_started,
                        );
                        messages.push(ChatMessage::assistant(raw));
                        messages.push(ChatMessage::user(observation));
                        continue;
                    }

                    // The same successful call with nothing changed in between
                    // is a cycle, not progress: the third ask runs with one
                    // sentence, the fourth is refused before it runs.
                    match guard.repeat_verdict(&signature) {
                        crate::loopguard::Verdict::Allow => {}
                        crate::loopguard::Verdict::Advise(note) => {
                            self.transport.notice(note.clone());
                            rows.push(notice_row(&note));
                        }
                        crate::loopguard::Verdict::Refuse(reason) => {
                            let observation = refuse_step(
                                self,
                                &mut run,
                                &mut plan,
                                index,
                                reason,
                                meter.work_room_opt(),
                                &mut rows,
                                job_started,
                            );
                            messages.push(ChatMessage::assistant(raw));
                            messages.push(ChatMessage::user(observation));
                            continue;
                        }
                    }

                    if let Some(violation) = crate::report::scope_violation(
                        &plan.scope,
                        &executed.parameters,
                        &run.workspace,
                    ) {
                        let observation = fail_step(
                            self,
                            &mut run,
                            &mut plan,
                            index,
                            violation,
                            0,
                            &mut rows,
                            &mut guard,
                            job_started,
                        );
                        messages.push(ChatMessage::assistant(raw));
                        messages.push(ChatMessage::user(observation));
                        continue;
                    }

                    // A range already read this turn is answered from the
                    // ledger, not by reading the file again: the model gets a
                    // pointer to the earlier step instead of the same 8,000
                    // characters, so a read loop cannot spend the turn's calls.
                    if tool == "read" {
                        let path = executed
                            .parameters
                            .get("path")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let offset = executed
                            .parameters
                            .get("offset")
                            .and_then(Value::as_u64)
                            .filter(|value| *value > 0);
                        let limit = executed
                            .parameters
                            .get("limit")
                            .and_then(Value::as_u64)
                            .filter(|value| *value > 0);
                        let start = offset;
                        let end = limit.map(|count| {
                            offset
                                .unwrap_or(1)
                                .saturating_add(count)
                                .saturating_sub(1)
                        });
                        let key = path_key(&run.workspace, path);
                        let mut visible_hidden = persisted_hidden.clone();
                        visible_hidden.extend(action_hidden.iter().copied());
                        for index in &restored_entries {
                            visible_hidden.remove(index);
                        }
                        let pointer = read_ledger
                            .covered(&key, start, end, &visible_hidden)
                            .and_then(|previous| read_pointer(path, &previous));
                        if let Some(reason) = pointer {
                            plan.steps[index].status = StepStatus::Done;
                            plan.steps[index].result = Some(reason.clone());
                            self.transport.notice(format!("Step {number}: {reason}"));
                            rows.push(notice_row(&reason));
                            self.transport.plan_step(&plan);
                            let finished = plan.steps[index].clone();
                            commit_run(
                                &mut run,
                                &plan,
                                Some(&crate::run_state::Event::JobFinished {
                                    number: finished.number,
                                    tool: finished.tool.clone(),
                                    status: finished.status,
                                    verification: finished.verification.clone(),
                                    attempts: finished.attempts,
                                    error_kind: crate::run_state::error_kind(&finished)
                                        .map(str::to_string),
                                    ms: job_started.elapsed().as_millis() as u64,
                                }),
                            );
                            guard.after_call(
                                Some(&tool),
                                Some(&executed.parameters),
                                &signature,
                                true,
                            );
                            let mut observation = action::observation_message_with_room(
                                &tool,
                                number,
                                true,
                                &reason,
                                meter.work_room_opt(),
                            );
                            if let Some(nudge) = guard.look_only_nudge() {
                                self.transport.notice(nudge.clone());
                                rows.push(notice_row(&nudge));
                                observation.push_str("\n\n");
                                observation.push_str(&nudge);
                            }
                            messages.push(ChatMessage::assistant(raw));
                            messages.push(ChatMessage::user(observation));
                            continue;
                        }
                    }

                    rows.push(ActivityRow {
                        kind: "tool_call".into(),
                        content: describe_call(&tool, &executed.parameters),
                        tool_name: Some(tool.clone()),
                        success: None,
                        step_number: Some(number),
                        document: None,
                    });
                    self.transport.phase_at(
                        "executing",
                        Some(&format!("step {number}")),
                        Some(number),
                    );
                    let outcome = orchestrator.execute(&executed, &self.cancel).await;
                    rows.push(ActivityRow {
                        kind: "tool_result".into(),
                        content: outcome.summary.clone(),
                        tool_name: Some(tool.clone()),
                        success: Some(outcome.success),
                        step_number: Some(number),
                        document: outcome.document.clone(),
                    });
                    if let Some(changed) = &outcome.changed {
                        rows.push(ActivityRow {
                            kind: "change".into(),
                            content: format!(
                                "{} (+{} -{})",
                                changed.path, changed.added, changed.removed
                            ),
                            tool_name: Some(tool.clone()),
                            success: Some(true),
                            step_number: Some(number),
                            document: None,
                        });
                    }

                    if outcome.success {
                        let mut checked = executed.clone();
                        let verified = crate::acceptance::apply(&mut checked, &run.workspace);
                        plan.steps[index].acceptance = checked.acceptance.clone();
                        plan.steps[index].verification = checked.verification.clone();
                        plan.steps[index].evidence = checked.evidence.clone();
                        if let Some(error) = checked.error.clone() {
                            plan.steps[index].error = Some(error);
                        }
                        if verified {
                            plan.steps[index].status = StepStatus::Done;
                            if tool == "shell" {
                                plan.steps[index].evidence = Some(outcome.summary.clone());
                            }
                        } else {
                            let reason = plan.steps[index]
                                .error
                                .clone()
                                .unwrap_or_else(|| "the check did not pass".to_string());
                            self.transport.notice(format!(
                                "Step {number} reported success but the check failed: {reason}"
                            ));
                            plan.steps[index].status = StepStatus::Failed;
                            plan.steps[index].error = Some(reason);
                        }
                    } else {
                        plan.steps[index].status = StepStatus::Failed;
                        plan.steps[index].error = outcome.error.clone();
                    }
                    plan.steps[index].attempts = 1;

                    if outcome.success {
                        let stream_text = outcome.full.as_deref().unwrap_or(&outcome.content);
                        let producer_clipped = outcome.full.is_some();
                        if stream_text.chars().count() > STEP_RESULT_STORE_CHARS
                            || producer_clipped
                        {
                            if let Some(reference) = capture_step(
                                &run,
                                &plan.steps[index],
                                &executed,
                                1,
                                stream_text,
                                producer_clipped,
                                false,
                                None,
                            ) {
                                artifacts.insert(number, reference);
                            }
                        }
                        plan.steps[index].result = Some(jynuu_core::json::clip(
                            &outcome.content,
                            STEP_RESULT_STORE_CHARS,
                        ));
                    } else if let Some(error) = outcome
                        .error
                        .as_deref()
                        .filter(|text| text.chars().count() > STEP_RESULT_STORE_CHARS)
                    {
                        if let Some(reference) = capture_step(
                            &run,
                            &plan.steps[index],
                            &executed,
                            1,
                            error,
                            false,
                            true,
                            Some(error),
                        ) {
                            artifacts.insert(number, reference);
                        }
                    }

                    if plan.steps[index].status == StepStatus::Done {
                        supersede_recovered(&mut plan, index);
                        if tool == "read" {
                            let path = executed
                                .parameters
                                .get("path")
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            if !path.is_empty() {
                                // Record what the turn actually showed the model,
                                // not what it asked for. A clipped read clears
                                // the path's ranges so the model can read again
                                // instead of getting a pointer to a cut page.
                                // The clean page itself is recorded below, once
                                // its observation text exists.
                                let clipped = read_result_clipped(
                                    &outcome.summary,
                                    &outcome.content,
                                    outcome.full.is_some(),
                                );
                                if clipped {
                                    read_ledger.forget(&path_key(&run.workspace, path));
                                }
                            }
                        } else if matches!(
                            tool.as_str(),
                            "write" | "edit" | "patch" | "delete_file"
                        ) {
                            // A write makes the earlier read stale: the next
                            // read of that path must hit the disk again. The
                            // version fingerprint is refreshed afterwards so a
                            // second edit in this turn is not refused as
                            // unread; only a change since the read is.
                            let mut touched: Vec<String> = Vec::new();
                            if let Some(path) =
                                executed.parameters.get("path").and_then(Value::as_str)
                            {
                                touched.push(path.to_string());
                            }
                            if tool == "patch" {
                                if let Some(text) =
                                    executed.parameters.get("patchText").and_then(Value::as_str)
                                {
                                    touched.extend(patch_paths(text));
                                }
                            }
                            for path in &touched {
                                let resolved = resolve_workspace_path(&run.workspace, path);
                                let key = resolved.to_string_lossy().into_owned();
                                read_ledger.forget(&key);
                                read_ledger.refresh_version(&key, &resolved);
                            }
                        }
                    }
                    self.transport.plan_step(&plan);

                    let settled = plan.steps[index].status == StepStatus::Done;
                    guard.after_call(
                        Some(&tool),
                        Some(&executed.parameters),
                        &signature,
                        settled,
                    );
                    // The nudge is not only a line in the timeline: the model
                    // is the one that has to act on it, so it is appended to
                    // the observation this step hands back.
                    let mut look_nudge: Option<String> = None;
                    if let Some(nudge) = guard.look_only_nudge() {
                        self.transport.notice(nudge.clone());
                        rows.push(notice_row(&nudge));
                        look_nudge = Some(nudge);
                    }

                    let writes = crate::acceptance::derive(&tool, &executed.parameters).is_some();
                    rollback.record(&executed, &run.workspace);
                    if writes {
                        if let Some(trigger) = rollback.after_job(&run.workspace) {
                            if self.registry.get("restore_file").is_none() {
                                let note = "This mode cannot write, so nothing was rolled back.";
                                self.transport.notice(note.to_string());
                                rows.push(notice_row(note));
                            } else {
                                let outcome = rollback.restore(&trigger, &run.workspace);
                                let note = outcome.note();
                                self.transport.notice(note.clone());
                                rows.push(notice_row(&note));
                                if let Some(active) = run.run.as_mut() {
                                    let paths: Vec<String> = outcome
                                        .restored
                                        .iter()
                                        .map(|item| item.path.clone())
                                        .collect();
                                    active.state.record_rollback(&paths, &note);
                                    let _ = active.event(&crate::run_state::Event::RolledBack {
                                        paths,
                                        regressions: outcome.regressions,
                                    });
                                }
                                rollbacks += 1;
                            }
                        }
                    }

                    let finished = plan.steps[index].clone();
                    commit_run(
                        &mut run,
                        &plan,
                        Some(&crate::run_state::Event::JobFinished {
                            number: finished.number,
                            tool: finished.tool.clone(),
                            status: finished.status,
                            verification: finished.verification.clone(),
                            attempts: finished.attempts,
                            error_kind: crate::run_state::error_kind(&finished)
                                .map(str::to_string),
                            ms: job_started.elapsed().as_millis() as u64,
                        }),
                    );

                    if outcome.success {
                        if let Some(note) =
                            Agent::local_note(&plan.steps[index], &outcome.summary)
                        {
                            self.transport.note(number, note.clone());
                            rows.push(ActivityRow {
                                kind: "note".into(),
                                content: note,
                                tool_name: None,
                                success: None,
                                step_number: Some(number),
                                document: None,
                            });
                        }
                    }

                    let observation_text = if plan.steps[index].status == StepStatus::Done {
                        if outcome.content.trim().is_empty() {
                            outcome.summary.clone()
                        } else if outcome.summary.trim().is_empty()
                            || outcome.content.trim_start().starts_with(outcome.summary.trim())
                        {
                            // A ported tool carries its header as the first
                            // line of its body; joining the summary again
                            // would print that line twice.
                            outcome.content.clone()
                        } else {
                            // The summary carries the read range and where to
                            // continue; it used to be dropped when the body was
                            // present, so a clipped read lost its own pointer.
                            format!("{}\n{}", outcome.summary, outcome.content)
                        }
                    } else {
                        plan.steps[index]
                            .error
                            .clone()
                            .or_else(|| outcome.error.clone())
                            .unwrap_or_else(|| outcome.summary.clone())
                    };
                    let observation_limit = match tool.as_str() {
                        "read" => READ_OBSERVATION_CHARS,
                        "shell" => SHELL_OBSERVATION_CHARS,
                        _ => STEP_RESULT_STORE_CHARS,
                    };
                    let clipped = jynuu_core::json::clip_ends(&observation_text, observation_limit);
                    let mut observation = action::observation_message_with_room(
                        &tool,
                        number,
                        plan.steps[index].status == StepStatus::Done,
                        &clipped,
                        meter.work_room_opt(),
                    );
                    if let Some(reference) = artifacts.get(&number) {
                        if reference.is_available() {
                            observation.push_str(&format!(
                                "\n\nFull output: artifact handle \"{}\" ({} bytes captured; \
                                 {} bytes total).",
                                reference.handle,
                                reference.captured_bytes,
                                reference.source_bytes
                            ));
                        }
                    }
                    if let Some(nudge) = look_nudge {
                        observation.push_str("\n\n");
                        observation.push_str(&nudge);
                    }
                    // A clean read page is recorded with the exact text the
                    // model was shown, at the index its observation is about
                    // to take. If compression later folds that observation,
                    // the working-file block can restore this text verbatim
                    // instead of making the model read the file again.
                    if tool == "read" && plan.steps[index].status == StepStatus::Done {
                        let path = executed
                            .parameters
                            .get("path")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        if !path.is_empty()
                            && !read_result_clipped(
                                &outcome.summary,
                                &outcome.content,
                                outcome.full.is_some(),
                            )
                        {
                            if let Some(range) = outcome.read_range {
                                let resolved = resolve_workspace_path(&run.workspace, path);
                                let key = resolved.to_string_lossy().into_owned();
                                read_ledger.record(
                                    &key,
                                    path,
                                    range,
                                    number,
                                    messages.len() + 1,
                                    clipped,
                                    file_version(&resolved),
                                );
                            }
                        }
                    }
                    messages.push(ChatMessage::assistant(raw));
                    messages.push(ChatMessage::user(observation));
                }
            }
        }

        if self.cancel.is_cancelled() {
            finish_run(&mut run, &plan, crate::run_state::RunStatus::Cancelled);
            return Ok(self.cancelled_result(
                &plan,
                "",
                rows,
                tokens,
                started,
                epoch.moves,
                rollbacks,
            ));
        }

        let answer_description = finish_description
            .filter(|description| !description.trim().is_empty())
            .unwrap_or_else(|| "Answer the request using what the tools found".to_string());
        let answer_number = plan.steps.len() + 1;
        plan.steps.push(PlanStep {
            number: answer_number,
            description: answer_description,
            tool: None,
            parameters: json!({}),
            status: StepStatus::Pending,
            ..PlanStep::default()
        });
        let evidence = collect_evidence_with(
            &plan,
            plan.steps.len(),
            &run.workspace,
            &mut epoch,
            None,
            &artifacts,
        );
        self.transport
            .phase_at("answering", Some("running"), Some(answer_number));
        self.transport.announce("Synthesizing answer...");
        // Safe boundary before the reserved answer call: a request queued
        // during the last action call runs here, before the answer is built.
        self.transport.boundary(engine.clone(), meter.work_room()).await;
        let mut answer_text: String;
        if let Some(spent) = meter.exhausted() {
            self.transport.notice(format!(
                "Stopped before the answer call: {} is spent. Reporting what the work produced, \
                 and leaving the run resumable.",
                spent.describe()
            ));
            stopped = Some(Stop::Spent(spent));
            answer_text = evidence_answer(&evidence);
        } else if matches!(stopped, Some(Stop::Context(_))) {
            // The work call already stopped on a context refusal. Report what
            // the run produced deterministically instead of spending the last
            // reserved call on a prompt that will not fit either.
            answer_text = evidence_answer(&evidence);
        } else {
            let answer_budget = budget_for(Purpose::Answer, run.reasoning_effort, MAX_TOKENS);
            let _call = self
                .transport
                .start_call("answering", Some(answer_number), &answer_budget);
            match self
                .answer(
                    &engine,
                    &run,
                    &plan,
                    plan.steps.len(),
                    &evidence,
                    false,
                    class,
                    &catalog,
                    &allowed,
                    1,
                    false,
                )
                .await
            {
                Ok((text, used, _)) => {
                    tokens += used;
                    if let Some(row) = thinking_row(&self.transport, Some(answer_number)) {
                        rows.push(row);
                    }
                    answer_text = text;
                }
                Err(error) if matches!(error, jynuu_core::LoaderError::Cancelled) => {
                    finish_run(&mut run, &plan, crate::run_state::RunStatus::Cancelled);
                    return Ok(self.cancelled_result(
                        &plan,
                        "",
                        rows,
                        tokens,
                        started,
                        epoch.moves,
                        rollbacks,
                    ));
                }
                Err(error)
                    if matches!(
                        error,
                        jynuu_core::LoaderError::InputContextExceeded(_)
                    ) =>
                {
                    let reason = error.to_string();
                    stopped = Some(stop_on_context(
                        self,
                        &mut run,
                        &engine,
                        reason,
                        &mut rows,
                    ));
                    answer_text = evidence_answer(&evidence);
                }
                Err(error) => {
                    self.transport.notice(format!(
                        "The answer call failed ({error}); reporting what the work produced."
                    ));
                    answer_text = evidence_answer(&evidence);
                }
            }
        }
        let answer_index = answer_number - 1;
        plan.steps[answer_index].status = StepStatus::Done;
        plan.steps[answer_index].result =
            Some(jynuu_core::json::clip(&answer_text, STEP_RESULT_STORE_CHARS));
        self.transport.plan_step(&plan);

        answer_text = self.guard_undone_write(&plan, answer_text);
        // A turn cut off at its ceiling is a pause, not a failure. Say so at
        // the top of the reply, not only in the report tail, so the user does
        // not read the evidence fallback as "I couldn't do it".
        if let Some(stop) = stopped.as_ref() {
            let prefix = if meter.has_call_ceiling() {
                format!(
                    "Stopped after {} of {} model calls: {}. The work is not finished and the run \
                     can be resumed.",
                    meter.calls(),
                    meter.ceiling(),
                    stop.describe()
                )
            } else {
                format!(
                    "Stopped after {} model calls: {}. The work is not finished and the run can \
                     be resumed.",
                    meter.calls(),
                    stop.describe()
                )
            };
            if !answer_text.trim_start().starts_with("Stopped") {
                answer_text = format!("{prefix}\n\n{answer_text}");
            }
        }
        crate::branch::close(&mut plan);

        let mut report = crate::report::render(&plan);
        let missing = crate::report::missing_deliverables(&plan, &run.workspace, began);
        if !missing.is_empty() {
            report.push_str(&format!("\nNot produced: {}", missing.join("; ")));
        }
        let contract =
            crate::contract::Contract::from_plan(&run.message, &plan, &run.workspace, began);
        report.push_str(&contract.render());

        let mut findings: Vec<crate::verification::Finding> = Vec::new();
        for step in plan.steps.iter().filter(|step| {
            step.tool.is_some() && matches!(step.status, StepStatus::Done | StepStatus::Failed)
        }) {
            findings.extend(crate::verification::findings_for(step, &run.workspace));
        }
        for finding in findings.iter().filter(|finding| finding.status.is_failure()) {
            self.transport
                .notice(format!("{}: {}", finding.level.label(), finding.explanation));
        }
        let verification = crate::verification::verify_task(&contract, &findings);
        report.push_str(&verification.render());
        if let Some(stop) = stopped.as_ref() {
            report.push_str(&format!(
                "\nStopped at: {} ({} model call(s) made, {:.0} min elapsed). The rest is still \
                 to do and the run can be resumed.",
                stop.describe(),
                meter.calls(),
                meter.elapsed().as_secs_f64() / 60.0
            ));
        }
        // The counted report is kept for the run state and diagnostics; the
        // reader sees the model's own answer, not a raw dump appended to it.
        let context_stopped = matches!(stopped, Some(Stop::Context(_)));
        let failed = plan.steps.iter().any(|step| step.status == StepStatus::Failed)
            || (!missing.is_empty() && !context_stopped)
            || (stopped.is_none() && contract.blocks_completion())
            || verification.verdict == crate::verification::Status::Failed;
        if let Some(active) = run.run.as_mut() {
            active.state.set_contract(contract);
            active.state.set_verification(verification);
        }
        finish_run(
            &mut run,
            &plan,
            if failed {
                crate::run_state::RunStatus::Failed
            } else if stopped.is_some() {
                crate::run_state::RunStatus::Stopped
            } else {
                crate::run_state::RunStatus::Done
            },
        );

        self.transport.phase("done", Some("done"));
        Ok(RunResult {
            text: answer_text,
            report,
            plan_goal: Some(plan.goal.clone()),
            plan: Some(plan),
            steps: rows,
            tokens,
            duration_ms: started.elapsed().as_millis() as u64,
            cancelled: false,
            paused: stopped.is_some(),
            epoch_breaks: epoch.moves,
            rollbacks,
        })
    }

    async fn ask_action(
        &self,
        engine: &Arc<dyn InferenceEngine>,
        run: &AgentRun,
        messages: &[ChatMessage],
        schema: &Value,
        step: Option<usize>,
        rows: &mut Vec<ActivityRow>,
    ) -> Result<(Action, String)> {
        let mut parts: Vec<String> = Vec::new();
        let mut continuations = 0u32;
        loop {
            let partial = parts.concat();
            let (chunk, truncated) = self
                .ask_action_once(engine, run, messages, schema, step, rows, &partial)
                .await?;
            parts.push(chunk);
            if !truncated {
                break;
            }
            if continuations >= TRUNCATION_CONTINUATIONS {
                return Err(jynuu_core::LoaderError::OutputTruncated(
                    "the reply was cut off at the output limit twice in a row; split the step \
                     or narrow its scope"
                        .to_string(),
                ));
            }
            continuations += 1;
        }
        let joined = parts.concat();
        match parse_action_reply(&joined) {
            Ok(action) => Ok((action, joined)),
            Err(first_error) if parts.len() > 1 => {
                // A continuation that restarted the JSON instead of finishing
                // it leaves the partial prefix in front of a complete object;
                // the last piece is then the whole reply.
                let last = parts.last().cloned().unwrap_or_default();
                match parse_action_reply(&last) {
                    Ok(action) => Ok((action, last)),
                    Err(_) => Err(first_error),
                }
            }
            Err(error) => Err(error),
        }
    }

    /// One action call. `partial` is what the model has already written when
    /// the previous reply was cut off at the output limit: it is sent back as
    /// the assistant turn with a line saying where to resume.
    async fn ask_action_once(
        &self,
        engine: &Arc<dyn InferenceEngine>,
        run: &AgentRun,
        messages: &[ChatMessage],
        schema: &Value,
        step: Option<usize>,
        rows: &mut Vec<ActivityRow>,
        partial: &str,
    ) -> Result<(String, bool)> {
        let budget = budget_for(Purpose::Act, run.reasoning_effort, MAX_TOKENS);
        let _call = self.transport.start_call("working", step, &budget);
        let mut full = messages.to_vec();
        if !partial.is_empty() {
            full.push(ChatMessage::assistant(partial.to_string()));
            full.push(ChatMessage::user(CONTINUE_AFTER_OUTPUT_LIMIT));
        }
        let request = budget
            .apply(ChatRequest::new(Purpose::Act, full))
            .with_json_schema(schema.clone())
            .with_cancel(&self.cancel);
        let collected = std::sync::Mutex::new(String::new());
        let transport = self.transport.clone();
        let sink = |chunk: jynuu_llm::StreamChunk| match chunk {
            jynuu_llm::StreamChunk::Reasoning(content) => transport.reasoning(content),
            jynuu_llm::StreamChunk::Token(token) => {
                // The action JSON never becomes chat text, but it is still the
                // model working: report it so a long call shows motion.
                transport.output("the action", &token);
                collected
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .push_str(&token);
            }
        };
        let stats = engine.chat_stream(request, &sink, &self.cancel).await?;
        drop(_call);
        if let Some(row) = thinking_row(&self.transport, step) {
            rows.push(row);
        }
        let raw = collected
            .into_inner()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        Ok((raw, stats.truncated))
    }
}

/// What the model is told when its action reply was cut off at the output
/// ceiling. OpenCode's `CONTINUE_AFTER_OUTPUT_LIMIT`: resume, do not restart.
const CONTINUE_AFTER_OUTPUT_LIMIT: &str = "Your previous reply was cut off at the output \
    limit. Continue from exactly where it stopped; do not repeat what you already wrote.";

fn parse_action_reply(raw: &str) -> Result<Action> {
    let cleaned = jynuu_core::token_cleaner::clean("qwen4exp", raw);
    let value = jynuu_core::json::extract_json(&cleaned)
        .or_else(|| {
            jynuu_core::json::extract_json(&jynuu_core::json::strip_code_fence(raw))
        })
        .ok_or_else(|| {
            jynuu_core::LoaderError::Model("the action call did not return JSON".to_string())
        })?;
    action::parse_action(&value).map_err(jynuu_core::LoaderError::Model)
}

/// Mark an earlier failed attempt as superseded when a later call to the same
/// tool and path succeeds. A recovered error must not fail the contract.
fn supersede_recovered(plan: &mut Plan, success_index: usize) {
    let success = plan.steps[success_index].clone();
    let Some(tool) = success.tool.as_deref() else {
        return;
    };
    let path = success
        .parameters
        .get("path")
        .and_then(Value::as_str)
        .map(str::to_string);
    let signature = call_signature(tool, &success.parameters);
    for step in plan.steps.iter_mut().take(success_index) {
        if step.status != StepStatus::Failed || step.tool.as_deref() != Some(tool) {
            continue;
        }
        let same = match &path {
            Some(path) => {
                step.parameters.get("path").and_then(Value::as_str) == Some(path.as_str())
            }
            None => call_signature(tool, &step.parameters) == signature,
        };
        if same {
            step.status = StepStatus::Superseded;
        }
    }
}

/// Record a failed action as a real failed step, tell the model why, and commit
/// the state so a resume sees it.
fn fail_step(
    agent: &Agent,
    run: &mut AgentRun,
    plan: &mut Plan,
    index: usize,
    reason: String,
    attempts: u32,
    rows: &mut Vec<ActivityRow>,
    guard: &mut crate::loopguard::LoopGuard,
    job_started: Instant,
) -> String {
    let step = plan.steps[index].clone();
    let number = step.number;
    let tool = step.tool.clone().unwrap_or_default();
    let reason = reason.trim().to_string();
    plan.steps[index].status = StepStatus::Failed;
    plan.steps[index].error = Some(reason.clone());
    plan.steps[index].attempts = attempts;
    let note = format!("Step {number}: {reason}");
    agent.transport.notice(note.clone());
    rows.push(notice_row(&note));
    agent.transport.plan_step(plan);
    guard.after_step(step.tool.as_deref(), false);
    let finished = plan.steps[index].clone();
    commit_run(
        run,
        plan,
        Some(&crate::run_state::Event::JobFinished {
            number: finished.number,
            tool: finished.tool.clone(),
            status: finished.status,
            verification: finished.verification.clone(),
            attempts: finished.attempts,
            error_kind: crate::run_state::error_kind(&finished).map(str::to_string),
            ms: job_started.elapsed().as_millis() as u64,
        }),
    );
    action::observation_message(&tool, number, false, &reason)
}

/// The files a patch touches, read from its header lines (`*** Update File:`,
/// `*** Add File:`, `*** Delete File:`, `*** Move to:`), so the read ledger
/// and read-before-edit rule see the same paths the patch tool will write.
fn patch_paths(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        for prefix in [
            "*** Add File: ",
            "*** Update File: ",
            "*** Delete File: ",
            "*** Move to: ",
        ] {
            if let Some(path) = line.strip_prefix(prefix) {
                let path = path.trim();
                if !path.is_empty() {
                    out.push(path.to_string());
                }
            }
        }
    }
    out
}

/// The characters an observation of a `read` result carries before the
/// clip: the summary and body with the newline that joins them.
fn read_observation_chars(summary: &str, content: &str) -> usize {
    if content.trim().is_empty() {
        summary.chars().count()
    } else if summary.trim().is_empty()
        || content.trim_start().starts_with(summary.trim())
    {
        content.chars().count()
    } else {
        summary.chars().count() + 1 + content.chars().count()
    }
}

/// Whether a read result would be clipped by the loop's observation cap or by
/// its producer. A clipped read must clear the path from the ledger.
fn read_result_clipped(summary: &str, content: &str, full: bool) -> bool {
    full || read_observation_chars(summary, content) > READ_OBSERVATION_CHARS
}

/// A page this turn has already shown the model.
struct ReadCover {
    step: usize,
    first: u64,
    last: u64,
    total: u64,
    /// Whether the page's text is still visible to the model: its observation
    /// has not been folded, or the working-file block restored it whole.
    in_view: bool,
    /// Whether the request names the recorded page (from its first line, with
    /// no end or an end covering the page). A hidden page asked for exactly is
    /// read again and brought back into view; a sub-range of it is redirected
    /// to the exact recorded page instead.
    exact: bool,
}

/// One page the ledger saw, the transcript message that carried it, and the
/// exact text the model was shown so the page can be restored verbatim after
/// persistent compression folds it.
struct ReadEntry {
    /// Resolved workspace key, so `a.rs` and `./a.rs` name one file.
    key: String,
    /// The path as the model wrote it, for the restore block heading.
    display: String,
    first: u64,
    last: u64,
    total: u64,
    step: usize,
    message: usize,
    text: String,
}

/// A file's identity at the time it was last read or written. Used to refuse
/// an edit of a file the turn has not read, or that changed on disk since.
#[derive(Clone, Copy, PartialEq, Eq)]
struct FileVersion {
    len: u64,
    modified: Option<std::time::SystemTime>,
}

fn file_version(path: &std::path::Path) -> Option<FileVersion> {
    let meta = std::fs::metadata(path).ok()?;
    Some(FileVersion {
        len: meta.len(),
        modified: meta.modified().ok(),
    })
}

/// The workspace-relative or absolute path a tool argument names, resolved so
/// two spellings of the same file share one ledger key. A path that does not
/// exist yet keeps its joined form; both the read and the edit resolve the
/// same way once it does.
fn resolve_workspace_path(workspace: &std::path::Path, raw: &str) -> std::path::PathBuf {
    let candidate = std::path::Path::new(raw);
    let joined = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        workspace.join(candidate)
    };
    std::fs::canonicalize(&joined).unwrap_or(joined)
}

fn path_key(workspace: &std::path::Path, raw: &str) -> String {
    resolve_workspace_path(workspace, raw)
        .to_string_lossy()
        .into_owned()
}

/// What this turn has already read, so the same range is not read twice.
///
/// A large test file used to be re-read in overlapping slices because each
/// observation kept only 8,000 characters and the model could not see the tail
/// it needed. Now one call returns a page (2,000 lines / 32,000 characters)
/// and the ledger records the lines that page actually returned together with
/// the exact observation text. A range already covered returns a pointer to
/// the step that read it; a clipped read or a write forgets the path's ranges,
/// because the model did not see the whole content or the file changed. A
/// resumed turn starts with an empty ledger, so earlier reads never block a
/// new turn.
///
/// When compression folds an observation, the entry stays in the ledger and
/// `file_context_restore` puts its text back into the next call as a mandatory
/// working-file block. That is what breaks the read loop: the model keeps the
/// file text it needs for `old_string` instead of re-reading it forever.
#[derive(Default)]
struct ReadLedger {
    ranges: std::collections::HashMap<String, Vec<ReadEntry>>,
    /// The file version last seen per resolved key, for `mutation_refusal`.
    versions: std::collections::HashMap<String, FileVersion>,
}

impl ReadLedger {
    /// The page that already showed what `path` `[start, end]` asks for, if
    /// any. Without an `end`, any page containing `start` answers with a
    /// pointer, so a whole-file request repeated after page one does not read
    /// the same lines again. A request beyond the recorded page is not
    /// covered, so it reads the next page.
    ///
    /// A folded or evicted page still answers: the entry is never forgotten
    /// just because its text left the transcript. `in_view` says whether the
    /// text is still visible (verbatim in the transcript or restored whole in
    /// the working-file block); when it is not, `read_pointer` redirects a
    /// sub-range request to the exact recorded page, and an exact request
    /// executes the read to bring the page back.
    fn covered(
        &self,
        path: &str,
        start: Option<u64>,
        end: Option<u64>,
        hidden: &std::collections::HashSet<usize>,
    ) -> Option<ReadCover> {
        if path.is_empty() {
            return None;
        }
        let want_start = start.unwrap_or(1).max(1);
        let ranges = self.ranges.get(path)?;
        let covers = |entry: &&ReadEntry| match end {
            Some(want_end) => {
                let want_end = want_end.max(want_start);
                entry.first <= want_start && entry.last >= want_end
            }
            None => entry.first <= want_start && entry.last >= want_start,
        };
        // Prefer a page whose text is still in view over a newer hidden one
        // that happens to cover the same lines: the model can read the
        // visible page now, no redirect needed.
        let found = ranges
            .iter()
            .rev()
            .find(|entry| !hidden.contains(&entry.message) && covers(entry))
            .or_else(|| ranges.iter().rev().find(|entry| covers(entry)));
        found.map(|entry| {
            let in_view = !hidden.contains(&entry.message);
            let exact = want_start == entry.first
                && match end {
                    Some(want_end) => want_end.max(want_start) >= entry.last,
                    None => true,
                };
            ReadCover {
                step: entry.step,
                first: entry.first,
                last: entry.last,
                total: entry.total,
                in_view,
                exact,
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn record(
        &mut self,
        key: &str,
        display: &str,
        range: crate::tools::ReadRange,
        step: usize,
        message: usize,
        text: String,
        version: Option<FileVersion>,
    ) {
        let entries = self.ranges.entry(key.to_string()).or_default();
        // Reading the same range again replaces the older observation instead
        // of duplicating the page in the restore block.
        entries.retain(|entry| !(entry.first == range.first && entry.last == range.last));
        entries.push(ReadEntry {
            key: key.to_string(),
            display: display.to_string(),
            first: range.first,
            last: range.last,
            total: range.total,
            step,
            message,
            text,
        });
        match version {
            Some(version) => {
                self.versions.insert(key.to_string(), version);
            }
            None => {
                self.versions.remove(key);
            }
        }
    }

    fn forget(&mut self, key: &str) {
        self.ranges.remove(key);
        self.versions.remove(key);
    }

    /// Re-point recorded observation indices after summary compaction rewrote
    /// the transcript: the system message and the new checkpoint message take
    /// the first slots, the kept tail follows, and every page whose
    /// observation was summarized moves to the hidden sentinel `usize::MAX`
    /// (the working-file block then restores it in view).
    fn remap_after_compaction(&mut self, keep_from: usize, keep_start: usize) {
        for entries in self.ranges.values_mut() {
            for entry in entries.iter_mut() {
                if entry.message < keep_from {
                    entry.message = usize::MAX;
                } else {
                    entry.message = entry.message - keep_from + keep_start;
                }
            }
        }
    }

    /// Re-fingerprint a file this turn just wrote, so a second edit in the
    /// same turn is allowed while an external change after the read is not.
    fn refresh_version(&mut self, key: &str, path: &std::path::Path) {
        match file_version(path) {
            Some(version) => {
                self.versions.insert(key.to_string(), version);
            }
            None => {
                self.versions.remove(key);
            }
        }
    }

    /// DeepSeek Harness's read-before-edit rule: a mutation of an existing
    /// file needs an observation from this turn, and the file must still be
    /// at the version that observation saw. `write` is not gated (it
    /// creates or replaces a file whole); a missing file is left to the tool.
    fn mutation_refusal(
        &self,
        tool: &str,
        parameters: &Value,
        workspace: &std::path::Path,
    ) -> Option<String> {
        let paths: Vec<String> = match tool {
            "edit" | "delete_file" => parameters
                .get("path")
                .and_then(Value::as_str)
                .map(|path| vec![path.to_string()])
                .unwrap_or_default(),
            "patch" => parameters
                .get("patchText")
                .and_then(Value::as_str)
                .map(patch_paths)
                .unwrap_or_default(),
            _ => return None,
        };
        for raw in &paths {
            let raw = raw.as_str();
            if raw.trim().is_empty() {
                continue;
            }
            let resolved = resolve_workspace_path(workspace, raw);
            let Some(current) = file_version(&resolved) else {
                continue;
            };
            let key = resolved.to_string_lossy().into_owned();
            match self.versions.get(&key) {
                None => {
                    return Some(format!(
                        "Read {raw} before you edit it: this turn has not read that file \
                         yet. Call read on {raw} first, then repeat the edit using the \
                         exact text you saw."
                    ));
                }
                Some(seen) if *seen != current => {
                    return Some(format!(
                        "{raw} changed on disk after you read it. Call read on {raw} \
                         again so oldString matches what is there now."
                    ));
                }
                Some(_) => {}
            }
        }
        None
    }
}

/// The pointer message for a read the ledger already covers, or `None` when
/// the model asks for the exact page that was compacted out of view (the read
/// must then run and bring the page back into the transcript).
///
/// A page still in view answers "already in view". A page that left the
/// working set is not claimed to be visible: the pointer names the step and
/// range it was read in and gives the exact `read(path, offset, limit)` call
/// that loads it again, so a repeat read is a cheap redirect rather than a
/// fresh copy of a sub-range that would compete with the recorded page.
fn read_pointer(path: &str, cover: &ReadCover) -> Option<String> {
    if cover.in_view {
        let mut reason = format!(
            "Already read {path} in step {} (lines {}-{} of {}). That content is already in \
             view.",
            cover.step, cover.first, cover.last, cover.total
        );
        if cover.last < cover.total {
            reason.push_str(&format!(" Continue at offset={}.", cover.last + 1));
        }
        reason.push_str(
            " Ask for an offset and limit you have not read, or act on what you already have.",
        );
        return Some(reason);
    }
    if cover.exact {
        return None;
    }
    let count = cover.last.saturating_sub(cover.first).saturating_add(1);
    Some(format!(
        "Already read {path} in step {} (lines {}-{} of {}), but that page is no longer in \
         view. Call read with path=\"{path}\", offset={}, limit={} to load it again.",
        cover.step, cover.first, cover.last, cover.total, cover.first, count
    ))
}

/// Room left in the frame of the restored working-file block for its heading
/// and closing instructions.
const RESTORE_FRAME_CHARS: usize = 400;

/// How many characters the restored working-file block may carry in the next
/// action call.
///
/// The budget scales with the window: it fills the room between the current
/// (already folded) transcript and a ceiling just below the pressure line,
/// leaving two percentage points of slack for a tokenizer that runs a little
/// Rewrite the transcript after OpenCode-style summary compaction: the system
/// message stays, the summarized prefix becomes one `<conversation-checkpoint>`
/// user message (summary + serialized kept tail), and the kept tail follows
/// verbatim as the newest messages. The read ledger is re-pointed so pages
/// whose observations were summarized are restored by the working-file block.
fn apply_compaction(
    messages: &mut Vec<ChatMessage>,
    summary: &str,
    keep_from: usize,
    read_ledger: &mut ReadLedger,
    persisted_hidden: &mut std::collections::HashSet<usize>,
) {
    let keep_from = keep_from.min(messages.len());
    let has_system = messages
        .first()
        .is_some_and(|message| message.role == "system");
    let recent = crate::context::compaction::recent_text(&messages[keep_from..]);
    let checkpoint = crate::context::compaction::checkpoint_message(summary, &recent);
    let mut next = Vec::with_capacity(messages.len() - keep_from + 2);
    if has_system {
        next.push(messages[0].clone());
    }
    next.push(checkpoint);
    next.extend(messages[keep_from..].iter().cloned());
    let keep_start = if has_system { 2 } else { 1 };
    read_ledger.remap_after_compaction(keep_from, keep_start);
    persisted_hidden.clear();
    persisted_hidden.insert(usize::MAX);
    *messages = next;
}

/// above the four-chars-per-token estimate. The block is mandatory for the
/// call and never folded. A very large window is capped at
/// `CONTEXT_FILE_CONTEXT_CHARS`.
fn file_context_budget(messages: &[ChatMessage], max_input: usize) -> usize {
    if max_input == 0 {
        return 0;
    }
    let used = crate::context::compress::estimate_messages_tokens(messages);
    let ceiling_percent = CONTEXT_PRESSURE_PERCENT.saturating_sub(2);
    let ceiling = max_input.saturating_mul(ceiling_percent) / 100;
    let available = ceiling.saturating_sub(used);
    let chars = available.saturating_mul(crate::context::compress::CHARS_PER_TOKEN);
    chars
        .saturating_sub(RESTORE_FRAME_CHARS)
        .min(CONTEXT_FILE_CONTEXT_CHARS)
}

/// Build the working-file block for read pages the transcript no longer shows
/// verbatim.
///
/// Returns the message to append as the call's last user message and the set
/// of observation indices whose full text is now back in view (the read
/// ledger treats those as visible, so a repeated read answers with a pointer
/// that says so). Newest pages are restored first, and pages are kept whole:
/// a page that does not fit beside newer whole pages stays out of view (the
/// ledger redirects a repeat read to its exact range). Only a single page
/// larger than the whole budget is restored as a head/tail excerpt, and that
/// one is not marked fully in view so the model can re-read it for the middle.
fn file_context_restore(
    ledger: &ReadLedger,
    hidden: &std::collections::HashSet<usize>,
    budget: usize,
) -> (Option<ChatMessage>, std::collections::HashSet<usize>) {
    let mut restored: std::collections::HashSet<usize> = std::collections::HashSet::new();
    if budget == 0 || hidden.is_empty() {
        return (None, restored);
    }
    let mut pages: Vec<&ReadEntry> = ledger
        .ranges
        .values()
        .flatten()
        .filter(|entry| hidden.contains(&entry.message))
        .collect();
    pages.sort_by_key(|entry| {
        (
            std::cmp::Reverse(entry.message),
            std::cmp::Reverse(entry.step),
        )
    });
    // One block per (file, range): a page read again keeps its newest
    // observation, not a duplicate of the same lines.
    let mut seen: std::collections::HashSet<(String, u64, u64)> = std::collections::HashSet::new();
    pages.retain(|entry| seen.insert((entry.key.clone(), entry.first, entry.last)));

    let header = |entry: &ReadEntry| {
        format!(
            "--- {} lines {}-{} of {} (step {}) ---\n",
            entry.display, entry.first, entry.last, entry.total, entry.step
        )
    };
    let mut remaining = budget;
    let mut blocks: Vec<(usize, String)> = Vec::new();
    let mut oversized: Vec<&ReadEntry> = Vec::new();
    for entry in pages {
        let head = header(entry);
        let cost = head.chars().count() + entry.text.chars().count() + 2;
        if cost <= remaining {
            remaining -= cost;
            restored.insert(entry.message);
            blocks.push((entry.step, format!("{head}{}\n", entry.text)));
        } else if cost > budget {
            // It cannot fit even alone, so an excerpt is the only way to show
            // any of it. A page that merely lost to newer whole pages is not
            // excerpted; the ledger still redirects a read to its exact range.
            oversized.push(entry);
        }
    }
    if let Some(entry) = oversized.first() {
        let head = header(entry);
        let frame = head.chars().count() + 2;
        if remaining > frame + CONTEXT_FILE_EXCERPT_MIN_CHARS {
            let excerpt = jynuu_core::json::clip_ends(&entry.text, remaining - frame);
            blocks.push((
                entry.step,
                format!(
                    "--- {} lines {}-{} of {} (step {}, excerpt: text clipped to fit) ---\n\
                     {excerpt}\n",
                    entry.display, entry.first, entry.last, entry.total, entry.step
                ),
            ));
        }
    }
    if blocks.is_empty() {
        return (None, restored);
    }
    blocks.sort_by_key(|(step, _)| *step);
    let mut message = String::from(
        "Working files kept in view: read earlier this turn, exact text, line numbers match \
         the read result. Use this text for oldString or to follow the code; do not read these \
         ranges again unless you need lines not shown.\n\n",
    );
    for (_, block) in blocks {
        message.push_str(&block);
        message.push('\n');
    }
    (Some(ChatMessage::user(message)), restored)
}

/// Refuse a call before it runs without resetting the guard's look streak: a
/// refused read changed nothing, so the next read is refused too until
/// something acts.
fn refuse_step(
    agent: &Agent,
    run: &mut AgentRun,
    plan: &mut Plan,
    index: usize,
    reason: String,
    room: Option<usize>,
    rows: &mut Vec<ActivityRow>,
    job_started: Instant,
) -> String {
    let step = plan.steps[index].clone();
    let number = step.number;
    let tool = step.tool.clone().unwrap_or_default();
    let reason = reason.trim().to_string();
    plan.steps[index].status = StepStatus::Failed;
    plan.steps[index].error = Some(reason.clone());
    plan.steps[index].attempts = 1;
    let note = format!("Step {number}: {reason}");
    agent.transport.notice(note.clone());
    rows.push(notice_row(&note));
    agent.transport.plan_step(plan);
    let finished = plan.steps[index].clone();
    commit_run(
        run,
        plan,
        Some(&crate::run_state::Event::JobFinished {
            number: finished.number,
            tool: finished.tool.clone(),
            status: finished.status,
            verification: finished.verification.clone(),
            attempts: finished.attempts,
            error_kind: crate::run_state::error_kind(&finished).map(str::to_string),
            ms: job_started.elapsed().as_millis() as u64,
        }),
    );
    action::observation_message_with_room(&tool, number, false, &reason, room)
}

fn status_word(status: StepStatus) -> &'static str {
    match status {
        StepStatus::Pending => "pending",
        StepStatus::Running => "running",
        StepStatus::Done => "done",
        StepStatus::Failed => "failed",
        StepStatus::Skipped => "skipped",
        StepStatus::Superseded => "superseded",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::CollectingSink;
    use crate::{AllowAll, AgentRun};
    use jynuu_core::config::ReasoningEffort;
    use jynuu_llm::{
        ChatReply, ChatRequest, ChatStats, CountError, CountMethod, EngineInfo, InferenceEngine,
        Measurement, PreparedRequest, StreamChunk,
    };
    use jynuu_protocol::{ServerEvent, StepStatus};
    use std::sync::Mutex;
    use tokio_util::sync::CancellationToken;

    /// A scripted engine: one action per Act call, a fixed draft body, and a
    /// fixed answer. It records every purpose so a test can prove which calls
    /// the loop made.
    struct ScriptEngine {
        info: EngineInfo,
        actions: Mutex<Vec<Value>>,
        /// Raw Act replies, taking precedence over `actions` when non-empty.
        /// A truncated reply is half a JSON object, which no `Value` can be.
        raw_actions: Mutex<Vec<String>>,
        /// Whether each Act call's reply is cut off at the output limit.
        truncations: Mutex<Vec<bool>>,
        calls: Mutex<Vec<&'static str>>,
        act_messages: Mutex<Vec<Vec<ChatMessage>>>,
        act_schemas: Mutex<Vec<Option<Value>>>,
        /// Run once, just before an action call answers. A test uses it to make
        /// something happen while the loop is between two action calls.
        on_act: Mutex<Option<Box<dyn Fn() + Send + Sync>>>,
        /// The progress reviewer's replies, one per `Purpose::Assess` call.
        reviews: Mutex<Vec<String>>,
        /// Compaction summary replies, one per `Purpose::Note` call.
        summaries: Mutex<Vec<String>>,
        answer: String,
    }

    impl ScriptEngine {
        fn new(actions: Vec<Value>) -> Self {
            Self {
                info: jynuu_llm::MockEngine::new().info(),
                actions: Mutex::new(actions),
                raw_actions: Mutex::new(Vec::new()),
                truncations: Mutex::new(Vec::new()),
                calls: Mutex::new(Vec::new()),
                act_messages: Mutex::new(Vec::new()),
                act_schemas: Mutex::new(Vec::new()),
                on_act: Mutex::new(None),
                reviews: Mutex::new(Vec::new()),
                summaries: Mutex::new(Vec::new()),
                answer: "The answer from the evidence.".to_string(),
            }
        }

        /// The progress reviewer's replies, one per review call.
        fn reviews(mut self, reviews: &[&str]) -> Self {
            self.reviews = Mutex::new(reviews.iter().map(|reply| reply.to_string()).collect());
            self
        }

        /// Compaction summary replies, one per summary call.
        fn summaries(mut self, replies: &[&str]) -> Self {
            self.summaries = Mutex::new(replies.iter().map(|reply| reply.to_string()).collect());
            self
        }

        fn raw_actions(mut self, replies: &[&str]) -> Self {
            self.raw_actions =
                Mutex::new(replies.iter().map(|reply| reply.to_string()).collect());
            self
        }

        fn truncating(mut self, flags: &[bool]) -> Self {
            self.truncations = Mutex::new(flags.to_vec());
            self
        }

        /// Run `hook` once, during the first action call.
        fn settle_on_act(mut self, hook: impl Fn() + Send + Sync + 'static) -> Self {
            self.on_act = Mutex::new(Some(Box::new(hook)));
            self
        }

        fn calls(&self) -> Vec<&'static str> {
            self.calls.lock().unwrap_or_else(|p| p.into_inner()).clone()
        }
    }

    #[async_trait::async_trait]
    impl InferenceEngine for ScriptEngine {
        fn name(&self) -> &'static str {
            "script"
        }

        fn info(&self) -> EngineInfo {
            self.info.clone()
        }

        async fn measure(
            &self,
            prepared: &PreparedRequest,
        ) -> std::result::Result<Measurement, CountError> {
            let chars: usize = prepared
                .request()
                .messages
                .iter()
                .map(|message| message.content.chars().count())
                .sum();
            Ok(Measurement {
                tokens: chars.div_ceil(4).saturating_add(1),
                method: CountMethod::Mock,
                engine_revision: prepared.engine_revision(),
            })
        }

        async fn chat(&self, request: ChatRequest) -> jynuu_core::Result<ChatReply> {
            let text = match request.purpose {
                Purpose::Assess => {
                    self.calls.lock().unwrap().push("assess");
                    let mut reviews =
                        self.reviews.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                    if reviews.is_empty() {
                        String::new()
                    } else {
                        reviews.remove(0)
                    }
                }
                Purpose::Note => {
                    self.calls.lock().unwrap().push("summary");
                    let mut summaries =
                        self.summaries.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                    if summaries.is_empty() {
                        self.answer.clone()
                    } else {
                        summaries.remove(0)
                    }
                }
                _ => self.answer.clone(),
            };
            Ok(ChatReply {
                text,
                reasoning: String::new(),
                stats: ChatStats::default(),
            })
        }

        async fn chat_stream(
            &self,
            request: ChatRequest,
            sink: jynuu_llm::ChunkSink<'_>,
            _cancel: &CancellationToken,
        ) -> jynuu_core::Result<ChatStats> {
            let mut truncated = false;
            let text = match request.purpose {
                Purpose::Act => {
                    self.calls.lock().unwrap().push("act");
                    self.act_messages
                        .lock()
                        .unwrap()
                        .push(request.messages.clone());
                    self.act_schemas
                        .lock()
                        .unwrap()
                        .push(request.json_schema.clone());
                    let hook = self
                        .on_act
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .take();
                    if let Some(hook) = hook {
                        hook();
                    }
                    truncated = {
                        let mut flags =
                            self.truncations.lock().unwrap_or_else(|p| p.into_inner());
                        if flags.is_empty() {
                            false
                        } else {
                            flags.remove(0)
                        }
                    };
                    let mut raw = self.raw_actions.lock().unwrap_or_else(|p| p.into_inner());
                    if !raw.is_empty() {
                        raw.remove(0)
                    } else {
                        let mut actions = self.actions.lock().unwrap();
                        if actions.is_empty() {
                            json!({"tool": null, "parameters": {}, "description": "Answer"})
                        } else {
                            actions.remove(0)
                        }
                        .to_string()
                    }
                }
                Purpose::Draft => {
                    self.calls.lock().unwrap().push("draft");
                    "drafted body".to_string()
                }
                Purpose::Answer => {
                    self.calls.lock().unwrap().push("answer");
                    self.answer.clone()
                }
                Purpose::Plan => {
                    self.calls.lock().unwrap().push("plan");
                    "{}".to_string()
                }
                Purpose::Repair => {
                    self.calls.lock().unwrap().push("repair");
                    "{}".to_string()
                }
                _ => {
                    self.calls.lock().unwrap().push("other");
                    String::new()
                }
            };
            sink(StreamChunk::Token(text));
            Ok(ChatStats {
                truncated,
                ..Default::default()
            })
        }

        async fn unload(&self) -> jynuu_core::Result<()> {
            Ok(())
        }
    }

    fn workspace(tag: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "jynuu-loop-{tag}-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&path).expect("a workspace");
        path
    }

    fn run_for(message: &str, workspace: &std::path::Path) -> AgentRun {
        AgentRun {
            message: message.to_string(),
            history: Vec::new(),
            preset: jynuu_core::presets::default_preset(),
            mode: "general".into(),
            mode_source: "auto".into(),
            workspace: workspace.to_path_buf(),
            data_dir: None,
            session_id: None,
            max_tokens: 1024,
            call_ceiling: None,
            temperature: None,
            reasoning_effort: ReasoningEffort::Xhigh,
            system_prompt: None,
            documents: Vec::new(),
            deck_type: None,
            doc_type: None,
            requested_tools: None,
            code_workspace: false,
            full_access: true,
            run: None,
        }
    }

    fn agent(engine: Arc<ScriptEngine>, workspace: &std::path::Path) -> (Agent, Arc<CollectingSink>) {
        let sink = CollectingSink::new();
        let agent = Agent {
            engine,
            registry: Arc::new(crate::ToolRegistry::new(workspace)),
            transport: Arc::new(crate::Transport::new(sink.clone())),
            gate: Arc::new(AllowAll),
            cancel: CancellationToken::new(),
        };
        (agent, sink)
    }

    #[tokio::test]
    async fn a_question_runs_tools_and_answers_with_no_planning_call() {
        let root = workspace("question");
        std::fs::write(root.join("notes.txt"), "Alpha\n").unwrap();
        let engine = Arc::new(ScriptEngine::new(vec![
            json!({"tool": "read", "parameters": {"path": "notes.txt"}, "description": "Read notes.txt"}),
        ]));
        let (agent, sink) = agent(engine.clone(), &root);

        let result = agent
            .run_loop(run_for("what does notes.txt say?", &root))
            .await
            .expect("the loop completes");

        assert_eq!(engine.calls(), vec!["act", "act", "answer"]);
        assert!(!engine.calls().contains(&"plan"), "no planning call");
        let events = sink.take();
        assert!(
            !events.iter().any(|event| matches!(
                event,
                ServerEvent::AgentCallStarted { phase, .. } if phase == "planning"
            )),
            "the loop never opens a planning call"
        );
        let first_plan = events
            .iter()
            .find_map(|event| match event {
                ServerEvent::AgentPlanUpdate { plan, .. } => Some(plan.steps.len()),
                _ => None,
            })
            .expect("a plan update after the first action");
        assert_eq!(first_plan, 1, "no plan is written before the first action");
        let plan = result.plan.expect("the plan is kept");
        assert_eq!(plan.steps.len(), 2);
        assert_eq!(plan.steps[0].tool.as_deref(), Some("read"));
        assert_eq!(plan.steps[0].status, StepStatus::Done);
        assert_eq!(plan.steps[1].status, StepStatus::Done);
        assert!(result.text.contains("The answer from the evidence."));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn the_loop_reuses_the_same_system_prompt_prefix() {
        let root = workspace("prefix");
        std::fs::write(root.join("notes.txt"), "Alpha\n").unwrap();
        let engine = Arc::new(ScriptEngine::new(vec![
            json!({"tool": "read", "parameters": {"path": "notes.txt"}, "description": "Read notes.txt"}),
        ]));
        let (agent, _sink) = agent(engine.clone(), &root);

        agent
            .run_loop(run_for("what does notes.txt say?", &root))
            .await
            .expect("the loop completes");

        let requests = engine.act_messages.lock().unwrap().clone();
        assert!(requests.len() >= 2, "the loop made at least two action calls");
        assert_eq!(
            requests[0][0].content, requests[1][0].content,
            "the system prompt is the same on every action call"
        );
        assert!(
            requests[1].len() > requests[0].len()
                && requests[0].iter().zip(requests[1].iter()).all(|(a, b)| {
                    a.role == b.role && a.content == b.content
                }),
            "the second call keeps the first call's messages as its prefix"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn the_loop_stops_at_the_call_ceiling_and_keeps_the_answer_call() {
        let root = workspace("ceiling");
        std::fs::write(root.join("notes.txt"), "Alpha\n").unwrap();
        let engine = Arc::new(ScriptEngine::new(vec![
            json!({"tool": "read", "parameters": {"path": "notes.txt"}, "description": "Read notes.txt"}),
            json!({"tool": "read", "parameters": {"path": "notes.txt"}, "description": "Read notes.txt again"}),
        ]));
        let (agent, _sink) = agent(engine.clone(), &root);
        let mut run = run_for("what does notes.txt say?", &root);
        run.call_ceiling = Some(2);

        let result = agent.run_loop(run).await.expect("the loop stops cleanly");

        assert_eq!(engine.calls(), vec!["act", "answer"]);
        assert!(result.report.contains("Stopped at:"), "{}", result.report);
        let plan = result.plan.expect("the plan is kept");
        assert_eq!(plan.steps.len(), 2, "one action step and the answer step");
        assert_eq!(plan.steps[1].status, StepStatus::Done);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The default turn has no call ceiling: a task that needs more than the
    /// old 15 work calls keeps going until the model finishes.
    #[tokio::test]
    async fn a_long_task_is_not_stopped_at_fifteen_calls() {
        let root = workspace("long-task");
        let actions: Vec<Value> = (0..20)
            .map(|i| {
                json!({
                    "tool": "shell",
                    "parameters": {"command": format!("echo step {i}")},
                    "description": format!("step {i}")
                })
            })
            .collect();
        let engine = Arc::new(ScriptEngine::new(actions));
        let (agent, _sink) = agent(engine.clone(), &root);
        let result = agent
            .run_loop(run_for("what does notes.txt say?", &root))
            .await
            .expect("the loop completes");

        let calls = engine.calls();
        assert_eq!(
            calls.iter().filter(|call| **call == "act").count(),
            21,
            "twenty tool steps plus the finish decision: {calls:?}"
        );
        assert!(!result.text.contains("Stopped"), "{}", result.text);
        let plan = result.plan.expect("the plan is kept");
        assert_eq!(plan.steps.len(), 21, "twenty tool steps and the answer");
        assert_eq!(
            plan.steps
                .iter()
                .filter(|step| step.tool.is_some() && step.status == StepStatus::Done)
                .count(),
            20,
            "every tool step ran"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn an_action_chooses_only_tools_this_turn_can_use() {
        let root = workspace("tools");
        let engine = Arc::new(ScriptEngine::new(Vec::new()));
        let (agent, _sink) = agent(engine.clone(), &root);
        let mut run = run_for("what does notes.txt say?", &root);
        run.requested_tools = Some(vec!["read".to_string()]);

        agent.run_loop(run).await.expect("the loop completes");

        let schemas = engine.act_schemas.lock().unwrap().clone();
        let schema = schemas[0].as_ref().expect("the action call is constrained");
        let tools = schema
            .pointer("/properties/tool/enum")
            .and_then(Value::as_array)
            .expect("the tool enum");
        assert!(tools.contains(&json!("read")));
        assert!(tools.contains(&Value::Null), "the model can still finish");
        assert!(!tools.contains(&json!("write")));
        assert!(!tools.contains(&json!("shell")));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn a_failing_test_is_an_observation_not_a_dead_end() {
        let root = workspace("failing-test");
        let engine = Arc::new(ScriptEngine::new(vec![
            json!({"tool": "shell", "parameters": {"command": "exit 1"}, "description": "Run the tests"}),
        ]));
        let (agent, _sink) = agent(engine.clone(), &root);

        let result = agent
            .run_loop(run_for("run the tests and tell me what happened", &root))
            .await
            .expect("the loop completes");

        assert_eq!(engine.calls(), vec!["act", "act", "answer"]);
        let plan = result.plan.expect("the plan is kept");
        assert_eq!(plan.steps[0].status, StepStatus::Done);
        assert!(
            plan.steps[0]
                .result
                .as_deref()
                .unwrap_or_default()
                .contains("Exit code: 1"),
            "the exit code is data the model can read: {:?}",
            plan.steps[0].result
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn a_recovered_write_does_not_fail_the_turn() {
        let root = workspace("recovered");
        // A directory at the target path makes the first write fail.
        std::fs::create_dir_all(root.join("notes.txt")).unwrap();
        let engine = Arc::new(ScriptEngine::new(vec![
            json!({"tool": "write", "parameters": {"path": "notes.txt"}, "description": "Write notes.txt"}),
            json!({"tool": "shell", "parameters": {"command": "rmdir notes.txt"}, "description": "Remove the blocking folder"}),
            json!({"tool": "write", "parameters": {"path": "notes.txt"}, "description": "Write notes.txt"}),
        ]));
        let (agent, _sink) = agent(engine.clone(), &root);

        let result = agent
            .run_loop(run_for("write notes.txt", &root))
            .await
            .expect("the loop completes");

        let plan = result.plan.expect("the plan is kept");
        assert_eq!(plan.steps[0].status, StepStatus::Superseded);
        assert_eq!(plan.steps[2].status, StepStatus::Done);
        assert_eq!(
            std::fs::read_to_string(root.join("notes.txt")).unwrap_or_default(),
            "drafted body"
        );
        assert!(
            !result.report.contains("Final status: FAILED"),
            "a recovered failure does not fail the turn: {}",
            result.report
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn a_plan_description_is_never_written_as_a_file_body() {
        let root = workspace("description");
        let engine = Arc::new(ScriptEngine::new(vec![
            json!({
                "tool": "write",
                "parameters": {"path": "notes.txt", "content": "a one-sentence description"},
                "description": "Write notes.txt"
            }),
        ]));
        let (agent, _sink) = agent(engine.clone(), &root);

        agent
            .run_loop(run_for("write notes.txt", &root))
            .await
            .expect("the loop completes");

        assert_eq!(
            std::fs::read_to_string(root.join("notes.txt")).unwrap_or_default(),
            "drafted body",
            "the carried description is replaced by a real draft"
        );
        assert_eq!(engine.calls(), vec!["act", "draft", "act", "answer"]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn a_loop_plan_has_one_step_per_real_action() {
        let root = workspace("steps");
        std::fs::write(root.join("notes.txt"), "Alpha\n").unwrap();
        let engine = Arc::new(ScriptEngine::new(vec![
            json!({"tool": "read", "parameters": {"path": "notes.txt"}, "description": "Read notes.txt"}),
            json!({"tool": "list_directory", "parameters": {"path": "."}, "description": "List the workspace"}),
        ]));
        let (agent, _sink) = agent(engine.clone(), &root);

        let result = agent
            .run_loop(run_for("what does notes.txt say?", &root))
            .await
            .expect("the loop completes");

        let plan = result.plan.expect("the plan is kept");
        assert_eq!(plan.steps.len(), 3, "two real actions and the answer");
        assert_eq!(plan.steps[0].tool.as_deref(), Some("read"));
        assert_eq!(plan.steps[1].tool.as_deref(), Some("list_directory"));
        assert_eq!(plan.steps[2].tool, None);
        assert!(plan.steps.iter().all(|step| step.status == StepStatus::Done));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn a_loop_resume_continues_without_repeating_a_done_write() {
        let root = workspace("resume");
        let runs = workspace("resume-runs");
        std::fs::write(root.join("notes.txt"), "already written").unwrap();
        let mut state = crate::run_state::RunState::begin(
            "run_resume",
            None,
            "write notes.txt and second.txt",
        );
        state.status = crate::run_state::RunStatus::Stopped;
        state.jobs = vec![crate::run_state::Job {
            number: 1,
            description: "Write notes.txt".into(),
            tool: Some("write".into()),
            status: StepStatus::Done,
            signature: call_signature(
                "write",
                &json!({"path": "notes.txt", "content": "drafted body"}),
            ),
            verification: Some("l1".into()),
            error: None,
            task: None,
            parameters: Some(json!({"path": "notes.txt", "content": "drafted body"})),
            result: Some("wrote notes.txt".into()),
        }];
        let engine = Arc::new(ScriptEngine::new(vec![
            json!({"tool": "write", "parameters": {"path": "second.txt"}, "description": "Write second.txt"}),
        ]));
        let (agent, _sink) = agent(engine.clone(), &root);
        let mut run = run_for("continue", &root);
        run.run = Some(crate::run_state::Active::new(runs.clone(), state));

        let result = agent.run_loop(run).await.expect("the loop completes");

        assert_eq!(
            std::fs::read_to_string(root.join("notes.txt")).unwrap_or_default(),
            "already written",
            "the finished write is not repeated"
        );
        assert_eq!(
            std::fs::read_to_string(root.join("second.txt")).unwrap_or_default(),
            "drafted body"
        );
        assert_eq!(engine.calls(), vec!["act", "draft", "act", "answer"]);
        let plan = result.plan.expect("the plan is kept");
        assert_eq!(plan.steps.len(), 3);
        assert_eq!(plan.steps[0].status, StepStatus::Done);
        assert_eq!(plan.steps[1].status, StepStatus::Done);
        let requests = engine.act_messages.lock().unwrap().clone();
        let first_prompt = requests[0]
            .iter()
            .map(|message| message.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            first_prompt.contains("Earlier work in this run"),
            "the model is told what the earlier run finished"
        );
        assert!(first_prompt.contains("notes.txt"));
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&runs);
    }

    #[tokio::test]
    async fn a_nonzero_command_is_reported_not_treated_as_a_failed_requirement() {
        let root = workspace("nonzero");
        let engine = Arc::new(ScriptEngine::new(vec![
            json!({"tool": "shell", "parameters": {"command": "exit 1"}, "description": "Run the check"}),
        ]));
        let (agent, _sink) = agent(engine.clone(), &root);

        let result = agent
            .run_loop(run_for("run the check", &root))
            .await
            .expect("the loop completes");

        let plan = result.plan.expect("the plan is kept");
        assert_eq!(plan.steps[0].status, StepStatus::Done);
        assert!(
            plan.steps[0]
                .result
                .as_deref()
                .unwrap_or_default()
                .contains("Exit code: 1")
        );
        assert!(
            !result.report.contains("Final status: FAILED"),
            "a non-zero exit is data, not a failed requirement: {}",
            result.report
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The model's next action call must see the end of a long command output,
    /// not only its first 8,000 characters: that is where the failure is.
    #[tokio::test]
    async fn a_long_command_observation_keeps_its_tail_and_points_at_the_full_file() {
        let root = workspace("long-output");
        let command = if cfg!(windows) {
            "1..2500 | ForEach-Object { \"line $_\" }"
        } else {
            "i=0; while [ $i -lt 2500 ]; do i=$((i+1)); echo \"line $i\"; done"
        };
        let engine = Arc::new(ScriptEngine::new(vec![
            json!({"tool": "shell", "parameters": {"command": command}, "description": "Print a long log"}),
        ]));
        let (agent, _sink) = agent(engine.clone(), &root);

        agent
            .run_loop(run_for("print the log and tell me how it ends", &root))
            .await
            .expect("the loop completes");

        let requests = engine.act_messages.lock().unwrap().clone();
        assert!(requests.len() >= 2, "the second action call follows the command");
        let observation = requests[1]
            .last()
            .expect("the observation is the newest message")
            .content
            .clone();
        assert!(observation.contains("line 1"), "{}", &observation[..observation.len().min(400)]);
        assert!(
            observation.contains("line 2500"),
            "the tail reaches the model: {}",
            observation
        );
        assert!(
            observation.contains("full output saved to ")
                && observation.contains(".jynuu")
                && observation.contains("shell-output"),
            "{observation}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A background command that finishes while the loop is working reaches the
    /// next action call as a notification, and is claimed there: the API layer
    /// must not resume the session a second time for the same result.
    #[tokio::test]
    async fn a_background_command_that_settles_mid_turn_reaches_the_next_action_call_once() {
        use crate::background::{BackgroundOutcome, BackgroundStart, BackgroundStatus};

        let root = workspace("background");
        std::fs::write(root.join("notes.txt"), "hello").unwrap();
        let background = crate::background::BackgroundCommands::new();
        let settle = background.clone();
        let settle_root = root.clone();
        let engine = Arc::new(
            ScriptEngine::new(vec![json!({
                "tool": "read",
                "parameters": {"path": "notes.txt"},
                "description": "Read the notes"
            })])
            .settle_on_act(move || {
                // The job starts and settles after the loop's first drain, so
                // only the second action call can carry it.
                settle.start(BackgroundStart {
                    id: "sh_mid".to_string(),
                    command: "cargo test".to_string(),
                    workspace: settle_root.clone(),
                    session_id: None,
                    output_path: ".jynuu/shell-output/sh_mid.out".to_string(),
                    cancel: CancellationToken::new(),
                });
                settle.finish(
                    "sh_mid",
                    BackgroundOutcome {
                        status: BackgroundStatus::Completed,
                        exit_code: Some(0),
                        output: "test result: ok. 12 passed".to_string(),
                        summary: "`cargo test` completed in the background".to_string(),
                    },
                );
            }),
        );
        let sink = CollectingSink::new();
        let agent = Agent {
            engine: engine.clone(),
            registry: Arc::new(
                crate::ToolRegistry::new(&root).with_background(background.clone()),
            ),
            transport: Arc::new(crate::Transport::new(sink)),
            gate: Arc::new(AllowAll),
            cancel: CancellationToken::new(),
        };

        agent
            .run_loop(run_for("read the notes and say what the build did", &root))
            .await
            .expect("the loop completes");

        let requests = engine.act_messages.lock().unwrap().clone();
        assert!(requests.len() >= 2, "the second action call follows the first");
        let carries = |index: usize| {
            requests[index]
                .iter()
                .any(|message| message.content.contains("Background command `cargo test` finished"))
        };
        assert!(!carries(0), "the job settled after the first drain");
        assert!(carries(1), "the notification reaches the next action call");
        let copies = requests
            .iter()
            .filter(|messages| {
                messages
                    .iter()
                    .any(|message| message.content.contains("12 passed"))
            })
            .count();
        assert_eq!(copies, 1, "the result is handed over exactly once");
        assert!(
            background.next_undelivered().is_none() && !background.claim_delivery("sh_mid"),
            "the loop claimed it, so nothing resumes the session for it again"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Five looks in a row: the nudge must reach the model as part of the
    /// observation, and the sixth look is refused before it runs so the turn
    /// is spent acting or answering, not re-reading.
    #[tokio::test]
    async fn the_look_only_nudge_is_delivered_to_the_model_and_the_sixth_look_is_refused() {
        let root = workspace("look-only");
        let names = ["a", "b", "c", "d", "e", "f"];
        for name in names {
            std::fs::write(root.join(format!("{name}.txt")), format!("{}ontent\n", name.to_uppercase()))
                .unwrap();
        }
        let mut actions: Vec<Value> = names
            .iter()
            .map(|name| {
                json!({
                    "tool": "read",
                    "parameters": {"path": format!("{name}.txt")},
                    "description": format!("Read {name}.txt")
                })
            })
            .collect();
        actions.push(json!({"tool": null, "parameters": {}, "description": "Answer"}));
        let engine = Arc::new(ScriptEngine::new(actions));
        let (agent, _sink) = agent(engine.clone(), &root);

        let result = agent
            .run_loop(run_for("test this app", &root))
            .await
            .expect("the loop completes");

        let requests = engine.act_messages.lock().unwrap().clone();
        assert!(requests.len() >= 6, "six action calls were made");
        // The sixth action call follows the fifth read: the nudge is in the
        // observation the model reads, not only in the UI rows.
        let after_fifth = requests[5].last().expect("the observation").content.clone();
        assert!(
            after_fifth.contains("5 steps in a row only looked at the workspace. Act on what you have"),
            "{after_fifth}"
        );
        assert!(
            !after_fifth.contains("Calls left this turn:"),
            "an unbounded turn has no call count to show: {after_fifth}"
        );

        // The seventh call follows the refused sixth read.
        let after_refusal = requests[6].last().expect("the observation").content.clone();
        assert!(after_refusal.contains("refused before it runs"), "{after_refusal}");
        assert!(after_refusal.contains("write or edit a file"), "{after_refusal}");
        assert!(
            !after_refusal.contains("Fourent"),
            "the refused read never ran: {after_refusal}"
        );
        let plan = result.plan.expect("the plan is kept");
        let sixth = plan.steps.iter().find(|step| step.number == 6).expect("the sixth step");
        assert_eq!(sixth.status, StepStatus::Failed);
        assert!(
            sixth.error.as_deref().unwrap_or_default().contains("refused before it runs"),
            "{:?}",
            sixth.error
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The same successful command with nothing changed in between is a
    /// cycle, not progress: the third ask runs with one sentence, the fourth
    /// is refused before it runs and the observation tells the model why.
    #[tokio::test]
    async fn the_same_successful_command_is_refused_before_it_runs_again() {
        let root = workspace("repeat-command");
        let action = json!({
            "tool": "shell",
            "parameters": {"command": "echo hi"},
            "description": "Say hi"
        });
        let engine = Arc::new(ScriptEngine::new(vec![
            action.clone(),
            action.clone(),
            action.clone(),
            action.clone(),
            json!({"tool": null, "parameters": {}, "description": "Answer"}),
        ]));
        let (agent, _sink) = agent(engine.clone(), &root);

        let result = agent
            .run_loop(run_for("what does notes.txt say?", &root))
            .await
            .expect("the loop completes");

        let requests = engine.act_messages.lock().unwrap().clone();
        assert!(requests.len() >= 5, "five action calls were made: {}", requests.len());
        // The fifth action call follows the refused fourth ask: the refusal
        // is in the observation the model reads.
        let after_refusal = requests[4].last().expect("the observation").content.clone();
        assert!(
            after_refusal.contains("already succeeded 3 times"),
            "{after_refusal}"
        );
        assert!(
            after_refusal.contains("not being run again"),
            "{after_refusal}"
        );
        let plan = result.plan.expect("the plan is kept");
        let ran = plan
            .steps
            .iter()
            .filter(|step| step.tool.as_deref() == Some("shell"))
            .count();
        assert_eq!(ran, 4, "three runs and one refused call are four steps");
        let fourth = plan
            .steps
            .iter()
            .find(|step| step.number == 4)
            .expect("the fourth step");
        assert_eq!(fourth.status, StepStatus::Failed);
        assert!(
            fourth
                .error
                .as_deref()
                .unwrap_or_default()
                .contains("not being run again"),
            "{:?}",
            fourth.error
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A reply cut off at the output limit is continued with the partial text
    /// and a line saying where to resume; the two halves parse as one action.
    #[tokio::test]
    async fn a_truncated_action_reply_is_continued_once() {
        let root = workspace("truncated-continue");
        std::fs::write(root.join("a.txt"), "Alpha\n").unwrap();
        let first_half = "{\"tool\": \"read\", \"parameters\": {\"path\": \"a.tx";
        let second_half = "t\"}, \"description\": \"Read a.txt\"}";
        let engine = Arc::new(
            ScriptEngine::new(Vec::new())
                .raw_actions(&[first_half, second_half])
                .truncating(&[true, false]),
        );
        let (agent, _sink) = agent(engine.clone(), &root);

        let result = agent
            .run_loop(run_for("what does a.txt say?", &root))
            .await
            .expect("the loop completes");

        let requests = engine.act_messages.lock().unwrap().clone();
        assert_eq!(requests.len(), 3, "truncated reply, continuation, then the finish call");
        let continuation = &requests[1];
        let assistant = &continuation[continuation.len() - 2];
        assert_eq!(assistant.role, "assistant");
        assert_eq!(assistant.content, first_half, "the partial reply is sent back");
        let line = &continuation[continuation.len() - 1];
        assert_eq!(line.role, "user");
        assert!(line.content.contains("cut off at the output limit"), "{}", line.content);
        assert!(line.content.contains("Continue from exactly where it stopped"), "{}", line.content);

        let plan = result.plan.expect("the plan is kept");
        let read = plan
            .steps
            .iter()
            .find(|step| step.tool.as_deref() == Some("read"))
            .expect("the continued reply ran as one read");
        assert_eq!(read.status, StepStatus::Done);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// After two continuations a still-truncated reply ends the turn with the
    /// truncation notice instead of paying for another cut-off call.
    #[tokio::test]
    async fn after_two_continuations_a_still_truncated_reply_ends_the_turn() {
        let root = workspace("truncated-stop");
        let partial = "{\"tool\": \"read\", \"parameters\": {";
        let engine = Arc::new(
            ScriptEngine::new(Vec::new())
                .raw_actions(&[partial, partial, partial])
                .truncating(&[true, true, true]),
        );
        let (agent, _sink) = agent(engine.clone(), &root);

        let result = agent
            .run_loop(run_for("what does notes.txt say?", &root))
            .await
            .expect("the loop stops cleanly");

        let requests = engine.act_messages.lock().unwrap().clone();
        assert_eq!(requests.len(), 3, "the first call and two continuations");
        let contents: Vec<String> = result.steps.iter().map(|row| row.content.clone()).collect();
        assert!(
            contents.iter().any(|row| row.contains("cut off at the output limit twice in a row")),
            "{contents:?}"
        );
        assert!(
            !contents.iter().any(|row| row.contains("tool_result")),
            "no tool ran: {contents:?}"
        );
        let plan = result.plan.expect("the plan is kept");
        assert!(
            plan.steps.iter().all(|step| step.tool.is_none() || step.status != StepStatus::Done),
            "no step was completed from a fragment"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A complete reply is parsed as before and makes no continuation call.
    #[tokio::test]
    async fn a_complete_action_reply_makes_no_continuation_call() {
        let root = workspace("truncated-none");
        let engine = Arc::new(ScriptEngine::new(vec![
            json!({"tool": null, "parameters": {}, "description": "Answer"}),
        ]));
        let (agent, _sink) = agent(engine.clone(), &root);

        let _ = agent
            .run_loop(run_for("what does notes.txt say?", &root))
            .await
            .expect("the loop completes");

        let requests = engine.act_messages.lock().unwrap().clone();
        assert_eq!(requests.len(), 1, "one action call, no continuation");
        assert!(
            requests[0]
                .iter()
                .all(|message| !message.content.contains("cut off at the output limit")),
            "no continuation line was sent"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The model cannot see the meter, so each observation names the work
    /// calls left, and the last one before the answer says so. A ceiling of
    /// four leaves three work calls and keeps the fourth for the answer.
    #[tokio::test]
    async fn the_observation_names_the_calls_left_and_reserves_the_answer() {
        let root = workspace("calls-left");
        for name in ["a", "b", "c"] {
            std::fs::write(root.join(format!("{name}.txt")), "text\n").unwrap();
        }
        let engine = Arc::new(ScriptEngine::new(vec![
            json!({"tool": "read", "parameters": {"path": "a.txt"}, "description": "Read a"}),
            json!({"tool": "read", "parameters": {"path": "b.txt"}, "description": "Read b"}),
            json!({"tool": "read", "parameters": {"path": "c.txt"}, "description": "Read c"}),
        ]));
        let (agent, _sink) = agent(engine.clone(), &root);
        let mut run = run_for("test this app", &root);
        run.call_ceiling = Some(4);

        let result = agent.run_loop(run).await.expect("the loop stops cleanly");

        let requests = engine.act_messages.lock().unwrap().clone();
        assert_eq!(requests.len(), 3, "three work calls and the reserved answer call");
        let second = requests[1].last().unwrap().content.clone();
        assert!(
            second.contains("Calls left this turn: 2 work calls (one more is kept for the final answer)"),
            "{second}"
        );
        let third = requests[2].last().unwrap().content.clone();
        assert!(
            third.contains("Calls left this turn: 1 work call. This is the last one before the answer"),
            "{third}"
        );
        assert!(result.text.starts_with("Stopped after 4 of 4 model calls"), "{}", result.text);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A turn cut off at its ceiling reads as a pause: the reply says what was
    /// done, that it is not finished, and that the run can be resumed.
    #[tokio::test]
    async fn a_turn_stopped_at_the_ceiling_says_what_is_left_and_stays_resumable() {
        let root = workspace("ceiling-pause");
        for name in ["a", "b"] {
            std::fs::write(root.join(format!("{name}.txt")), "text\n").unwrap();
        }
        let engine = Arc::new(ScriptEngine::new(vec![
            json!({"tool": "read", "parameters": {"path": "a.txt"}, "description": "Read a"}),
            json!({"tool": "read", "parameters": {"path": "b.txt"}, "description": "Read b"}),
        ]));
        let (agent, _sink) = agent(engine.clone(), &root);
        let mut run = run_for("test this app", &root);
        run.call_ceiling = Some(3);

        let result = agent.run_loop(run).await.expect("the loop stops cleanly");

        assert!(
            result.text.starts_with("Stopped after 3 of 3 model calls:"),
            "{}",
            result.text
        );
        assert!(
            result.text.contains("The work is not finished and the run can be resumed."),
            "{}",
            result.text
        );
        assert!(result.report.contains("Stopped at:"), "{}", result.report);
        let plan = result.plan.expect("the plan is kept");
        assert!(
            plan.steps.iter().filter(|step| step.tool.is_some()).all(|step| step.status == StepStatus::Done),
            "the work that was done is kept in the plan"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The same range read twice in one turn: the second read is answered with
    /// a pointer to the first observation instead of the file body again. This
    /// is the loop that spent 20 of 30 calls re-reading one test file.
    #[tokio::test]
    async fn reading_a_range_already_covered_returns_a_pointer_not_the_file() {
        let root = workspace("read-ledger");
        std::fs::write(root.join("notes.txt"), "Alpha line\nBeta line\n").unwrap();
        let engine = Arc::new(ScriptEngine::new(vec![
            json!({"tool": "read", "parameters": {"path": "notes.txt"}, "description": "Read notes.txt"}),
            json!({"tool": "read", "parameters": {"path": "notes.txt"}, "description": "Read notes.txt again"}),
        ]));
        let (agent, _sink) = agent(engine.clone(), &root);

        let result = agent
            .run_loop(run_for("what does notes.txt say?", &root))
            .await
            .expect("the loop completes");

        let requests = engine.act_messages.lock().unwrap().clone();
        assert!(requests.len() >= 3, "the third action call follows the second read");
        let second_observation = requests[2].last().unwrap().content.clone();
        assert!(
            second_observation.contains("Already read notes.txt in step 1"),
            "{second_observation}"
        );
        assert!(
            !second_observation.contains("Alpha line"),
            "the second read returned a pointer, not the file: {second_observation}"
        );
        let plan = result.plan.expect("the plan is kept");
        assert_eq!(plan.steps[0].status, StepStatus::Done);
        assert_eq!(plan.steps[1].status, StepStatus::Done);
        assert!(
            plan.steps[1].result.as_deref().unwrap_or_default().contains("Already read notes.txt in step 1"),
            "{:?}",
            plan.steps[1].result
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A partial read says where to continue, and the observation carries the
    /// summary line as well as the body: the summary used to be dropped when
    /// the body was present.
    #[tokio::test]
    async fn a_clipped_read_names_where_to_continue_and_keeps_its_summary() {
        let root = workspace("clipped-read");
        let big: String = (1..=200).map(|n| format!("line {n}\n")).collect();
        std::fs::write(root.join("big.txt"), &big).unwrap();
        let engine = Arc::new(ScriptEngine::new(vec![
            json!({
                "tool": "read",
                "parameters": {"path": "big.txt", "offset": 1, "limit": 40},
                "description": "Read the first forty lines"
            }),
            json!({
                "tool": "read",
                "parameters": {"path": "big.txt", "offset": 41, "limit": 40},
                "description": "Read the next forty lines"
            }),
        ]));
        let (agent, _sink) = agent(engine.clone(), &root);

        agent
            .run_loop(run_for("what does big.txt contain?", &root))
            .await
            .expect("the loop completes");

        let requests = engine.act_messages.lock().unwrap().clone();
        let first = requests[1].last().unwrap().content.clone();
        assert!(first.contains("Read file big.txt, lines 1-40"), "{first}");
        assert!(
            first.contains("[Output truncated. Continue reading with offset: 41]"),
            "{first}"
        );
        assert!(first.contains("40: line 40"), "the body reaches the model: {first}");
        // The next range is not covered, so it is read rather than refused.
        let second = requests[2].last().unwrap().content.clone();
        assert!(second.contains("Read file big.txt, lines 41-80"), "{second}");
        assert!(
            second.contains("[Output truncated. Continue reading with offset: 81]"),
            "{second}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A whole-file read larger than one page is paged by the tool, opens
    /// with the line range it returned and names the next offset. The
    /// observation is not clipped a second time and loses no summary.
    #[tokio::test]
    async fn a_large_read_returns_a_named_page_instead_of_a_silent_clip() {
        let root = workspace("large-read");
        let big: String = (1..=800)
            .map(|n| {
                format!("row {n:04} padding padding padding padding padding padding padding\n")
            })
            .collect();
        std::fs::write(root.join("big.txt"), &big).unwrap();
        let engine = Arc::new(ScriptEngine::new(vec![json!({
            "tool": "read",
            "parameters": {"path": "big.txt"},
            "description": "Read big.txt"
        })]));
        let (agent, _sink) = agent(engine.clone(), &root);

        agent
            .run_loop(run_for("what does big.txt contain?", &root))
            .await
            .expect("the loop completes");

        let requests = engine.act_messages.lock().unwrap().clone();
        let observation = requests[1].last().unwrap().content.clone();
        assert!(
            observation.contains("Read file big.txt, lines 1-"),
            "the page summary survives: {}",
            &observation[..observation.len().min(400)]
        );
        assert!(
            observation.contains("[Output truncated. Continue reading with offset: "),
            "the page names where to continue: {}",
            &observation[..observation.len().min(400)]
        );
        assert!(observation.contains("row 0001"), "the first line is in the page");
        assert!(
            !observation.contains("row 0800"),
            "the whole file is not dumped in one observation"
        );
        assert!(
            !observation.contains("[truncated]"),
            "the page fits the read observation cap without a head+tail clip"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The ledger records the lines the page returned, not the requested end
    /// of the file. Page two is readable, and repeating page one returns a
    /// pointer with the continue line instead of the same body.
    #[tokio::test]
    async fn a_paged_read_records_only_the_returned_range() {
        let root = workspace("paged-ledger");
        let big: String = (1..=2010).map(|n| format!("line {n}\n")).collect();
        std::fs::write(root.join("big.txt"), &big).unwrap();
        let engine = Arc::new(ScriptEngine::new(vec![
            json!({"tool": "read", "parameters": {"path": "big.txt"}, "description": "Read big.txt"}),
            json!({"tool": "read", "parameters": {"path": "big.txt", "offset": 2001}, "description": "Read the rest"}),
            json!({"tool": "read", "parameters": {"path": "big.txt", "offset": 1}, "description": "Read the start again"}),
        ]));
        let (agent, _sink) = agent(engine.clone(), &root);

        agent
            .run_loop(run_for("what does big.txt contain?", &root))
            .await
            .expect("the loop completes");

        let requests = engine.act_messages.lock().unwrap().clone();
        let first = requests[1].last().unwrap().content.clone();
        assert!(first.contains("Read file big.txt, lines 1-2000"), "{first}");
        assert!(
            first.contains("[Output truncated. Continue reading with offset: 2001]"),
            "{first}"
        );
        let second = requests[2].last().unwrap().content.clone();
        assert!(
            second.contains("Read file big.txt, lines 2001-2010"),
            "page two is read, not refused: {second}"
        );
        assert!(second.contains("2010: line 2010"), "{second}");
        let third = requests[3].last().unwrap().content.clone();
        assert!(
            third.contains("Already read big.txt in step 1 (lines 1-2000 of 2010)"),
            "{third}"
        );
        assert!(third.contains("Continue at offset=2001"), "{third}");
        assert!(
            !third.contains("   1  line 1"),
            "the repeated page is a pointer, not the body: {third}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A read-only shell line counts as a look: five of them earn the nudge
    /// and the sixth is refused before it runs, just like five read_file calls.
    #[tokio::test]
    async fn shell_reads_count_as_looks_in_the_action_loop() {
        let root = workspace("shell-look");
        std::fs::write(root.join("a.txt"), "Acontent\n").unwrap();
        let command = if cfg!(windows) { "type a.txt" } else { "cat a.txt" };
        let action = json!({
            "tool": "shell",
            "parameters": {"command": command},
            "description": "Read a.txt with the shell"
        });
        let mut actions = vec![action; 6];
        actions.push(json!({"tool": null, "parameters": {}, "description": "Answer"}));
        let engine = Arc::new(ScriptEngine::new(actions));
        let (agent, _sink) = agent(engine.clone(), &root);

        let result = agent
            .run_loop(run_for("what does a.txt say?", &root))
            .await
            .expect("the loop completes");

        let requests = engine.act_messages.lock().unwrap().clone();
        let after_five = requests[5].last().unwrap().content.clone();
        assert!(
            after_five.contains("5 steps in a row only looked at the workspace"),
            "five shell reads get the look nudge: {after_five}"
        );
        let after_sixth = requests[6].last().unwrap().content.clone();
        assert!(
            after_sixth.contains("refused before it runs"),
            "the sixth shell read is refused: {after_sixth}"
        );
        let plan = result.plan.expect("the plan is kept");
        let sixth = plan.steps.iter().find(|step| step.number == 6).unwrap();
        assert_eq!(sixth.status, StepStatus::Failed);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The action loop asks the progress reviewer at the look-only stall, gives
    /// the model its next step, and stops after STALL_ROUNDS verdicts.
    #[tokio::test]
    async fn the_action_loop_asks_the_progress_reviewer_and_stops_when_stalled() {
        let root = workspace("loop-review");
        let names = ["a", "b", "c", "d", "e", "f", "g"];
        for name in names {
            std::fs::write(root.join(format!("{name}.txt")), format!("{}ontent\n", name.to_uppercase()))
                .unwrap();
        }
        let mut actions: Vec<Value> = names
            .iter()
            .map(|name| {
                json!({
                    "tool": "read",
                    "parameters": {"path": format!("{name}.txt")},
                    "description": format!("Read {name}.txt")
                })
            })
            .collect();
        actions.push(json!({"tool": null, "parameters": {}, "description": "Answer"}));
        let engine = Arc::new(
            ScriptEngine::new(actions).reviews(&[
                "{\"progress\": false, \"reason\": \"still reading files\", \"next_step\": \"edit the failing module\"}",
                "{\"progress\": false, \"reason\": \"no edit was made\"}",
            ]),
        );
        let (agent, _sink) = agent(engine.clone(), &root);

        let result = agent
            .run_loop(run_for("fix the failing test", &root))
            .await
            .expect("the loop stops cleanly");

        let calls = engine.calls();
        assert_eq!(
            calls.iter().filter(|call| **call == "assess").count(),
            2,
            "the progress reviewer ran twice: {calls:?}"
        );
        let requests = engine.act_messages.lock().unwrap().clone();
        let first_refusal = requests[6].last().unwrap().content.clone();
        assert!(
            first_refusal.contains("Reviewer next step: edit the failing module."),
            "the reviewer's next step reaches the model: {first_refusal}"
        );
        assert!(
            result.text.contains("not making progress: no edit was made"),
            "the second stall stops the loop: {}",
            result.text
        );
        assert!(result.text.contains("Stopped after"), "{}", result.text);
        let plan = result.plan.expect("the plan is kept");
        let seventh = plan.steps.iter().find(|step| step.number == 7).unwrap();
        assert_eq!(seventh.status, StepStatus::Failed);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A resumed turn opens a fresh read ledger: a file read in the earlier
    /// run is read from disk again instead of answered with a pointer.
    #[tokio::test]
    async fn a_resumed_turn_can_read_a_file_again() {
        let root = workspace("resume-read");
        let runs = workspace("resume-read-runs");
        std::fs::write(root.join("notes.txt"), "Alpha\n").unwrap();
        let mut state = crate::run_state::RunState::begin(
            "run_resume_read",
            None,
            "read notes.txt and say what it contains",
        );
        state.status = crate::run_state::RunStatus::Stopped;
        state.jobs = vec![crate::run_state::Job {
            number: 1,
            description: "Read notes.txt".into(),
            tool: Some("read".into()),
            status: StepStatus::Done,
            signature: call_signature("read", &json!({"path": "notes.txt"})),
            verification: None,
            error: None,
            task: None,
            parameters: Some(json!({"path": "notes.txt"})),
            result: Some("Read notes.txt (1 lines)".into()),
        }];
        let engine = Arc::new(ScriptEngine::new(vec![json!({
            "tool": "read",
            "parameters": {"path": "notes.txt"},
            "description": "Read notes.txt"
        })]));
        let (agent, _sink) = agent(engine.clone(), &root);
        let mut run = run_for("continue", &root);
        run.run = Some(crate::run_state::Active::new(runs.clone(), state));

        agent.run_loop(run).await.expect("the loop completes");

        let requests = engine.act_messages.lock().unwrap().clone();
        let observation = requests[1].last().unwrap().content.clone();
        assert!(
            observation.contains("Alpha"),
            "the resumed turn reads the file again: {observation}"
        );
        assert!(
            !observation.contains("Already read"),
            "the restored step does not block the read: {observation}"
        );
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&runs);
    }

    /// The ledger keeps only the range a clean page returned; a clipped read
    /// clears the path so a re-read reaches the file instead of a pointer.
    /// A page whose observation the compressor folded does not answer with a
    /// pointer while hidden, but its entry (and exact text) is kept so the
    /// working-file block can restore it; once restored it answers again.
    #[test]
    fn a_clipped_read_clears_the_ledger_and_a_clean_page_records_its_range() {
        let range = crate::tools::ReadRange { first: 1, last: 2000, total: 5000 };
        let mut ledger = ReadLedger::default();
        let visible = std::collections::HashSet::new();
        ledger.record(
            "big.txt",
            "big.txt",
            range,
            1,
            5,
            "Read big.txt lines 1-2000 of 5000\n   1  Alpha".to_string(),
            None,
        );
        assert_eq!(
            ledger
                .covered("big.txt", Some(1), None, &visible)
                .map(|cover| cover.step),
            Some(1)
        );
        assert!(
            ledger.covered("big.txt", Some(2001), None, &visible).is_none(),
            "page two is not covered by page one"
        );
        let folded: std::collections::HashSet<usize> = [5].into_iter().collect();
        let cover = ledger
            .covered("big.txt", Some(10), Some(100), &folded)
            .expect("a folded page still answers with a pointer");
        assert!(!cover.in_view, "the folded page is no longer in view");
        assert!(!cover.exact, "lines 10-100 are a sub-range of the recorded page");
        let redirect = read_pointer("big.txt", &cover).expect("a sub-range is redirected");
        assert!(
            redirect.contains("no longer in view")
                && redirect.contains("offset=1")
                && redirect.contains("limit=2000"),
            "the redirect names the exact read call that loads the page: {redirect}"
        );
        let exact = ledger
            .covered("big.txt", Some(1), Some(2000), &folded)
            .expect("the exact hidden page is covered");
        assert!(exact.in_view == false && exact.exact, "an exact hidden request runs");
        assert!(
            read_pointer("big.txt", &exact).is_none(),
            "an exact hidden request executes so the page comes back into view"
        );
        let visible_cover = ledger
            .covered("big.txt", Some(1), None, &visible)
            .expect("a visible page is covered");
        assert!(visible_cover.in_view);
        assert!(
            read_pointer("big.txt", &visible_cover)
                .expect("a visible page answers with a pointer")
                .contains("already in view"),
            "a visible page is not claimed to be hidden"
        );
        assert!(
            ledger.covered("big.txt", Some(1), None, &visible).is_some(),
            "the entry is kept, so restoring it makes the page visible again"
        );
        let (restore, restored) = file_context_restore(&ledger, &folded, 10_000);
        let block = restore.expect("a folded page is restored").content;
        assert!(
            block.contains("Read big.txt lines 1-2000 of 5000")
                && block.contains("   1  Alpha"),
            "the exact page text is restored: {block}"
        );
        assert!(restored.contains(&5), "the restored observation is in view");
        let mut visible_after = folded.clone();
        for index in &restored {
            visible_after.remove(index);
        }
        assert!(
            ledger
                .covered("big.txt", Some(1), None, &visible_after)
                .is_some_and(|cover| cover.in_view),
            "after restore the range is in view and answers with a pointer again"
        );
        ledger.record(
            "big.txt",
            "big.txt",
            range,
            11,
            9,
            "newer page".to_string(),
            None,
        );
        assert_eq!(
            ledger
                .covered("big.txt", Some(1), None, &visible)
                .map(|cover| cover.step),
            Some(11),
            "a page read again is recorded at its new message"
        );
        assert!(
            read_result_clipped("Read big.txt (1 lines)", "   1  Alpha", false) == false,
            "a page that fits its observation cap is not clipped"
        );
        assert!(
            read_result_clipped(
                "Read big.txt lines 1-2000 of 5000",
                &"x".repeat(jynuu_core::config::READ_OBSERVATION_CHARS),
                false
            ),
            "content past the observation cap is clipped"
        );
        assert!(
            read_result_clipped("Read big.txt", "body", true),
            "a producer-clipped read is clipped"
        );
        ledger.forget("big.txt");
        assert!(
            ledger.covered("big.txt", Some(1), None, &visible).is_none(),
            "forgetting the path re-opens it for reading"
        );
    }

    /// The restore block is bounded by its budget: newest pages are restored
    /// whole while they fit, an older page that loses to newer whole pages is
    /// evicted (not excerpted) and stays answerable through the ledger, and
    /// only a single page larger than the whole budget is excerpted. Nothing
    /// is built when no page was folded.
    #[test]
    fn the_working_file_block_restores_newest_pages_within_budget() {
        let range = |first, last| crate::tools::ReadRange { first, last, total: 500 };
        let mut ledger = ReadLedger::default();
        let page = |tag: &str| format!("{tag} {}", "x".repeat(4_000));
        ledger.record("a.rs", "a.rs", range(1, 100), 1, 3, page("PAGE_A"), None);
        ledger.record("b.rs", "b.rs", range(1, 100), 2, 7, page("PAGE_B"), None);
        let hidden: std::collections::HashSet<usize> = [3, 7].into_iter().collect();
        let (restore, restored) = file_context_restore(&ledger, &hidden, 9_000);
        let block = restore.expect("pages are restored").content;
        assert!(block.contains("PAGE_B"), "newest page is restored first: {block}");
        assert!(block.contains("PAGE_A"), "older page follows within budget");
        assert_eq!(restored.len(), 2, "both full pages count as in view");
        assert!(
            block.find("PAGE_A") < block.find("PAGE_B"),
            "blocks are rendered in step order"
        );
        let (one, only_one) = file_context_restore(&ledger, &hidden, 5_600);
        let one = one.expect("the newest page fits whole");
        assert!(one.content.contains("PAGE_B"), "{}", one.content);
        assert!(
            !one.content.contains("PAGE_A") && !one.content.contains("excerpt"),
            "a page that lost to newer whole pages is evicted, not excerpted: {}",
            one.content
        );
        assert_eq!(only_one.len(), 1, "only the whole page is in view");
        // A page larger than the whole budget is the only kind excerpted.
        let mut single = ReadLedger::default();
        single.record("a.rs", "a.rs", range(1, 100), 1, 3, page("PAGE_A"), None);
        let single_hidden: std::collections::HashSet<usize> = [3].into_iter().collect();
        let (excerpt, none_in_view) = file_context_restore(&single, &single_hidden, 3_000);
        let excerpt = excerpt.expect("an oversized page is excerpted");
        assert!(
            excerpt.content.contains("PAGE_A") && excerpt.content.contains("excerpt"),
            "{}",
            excerpt.content
        );
        assert!(
            none_in_view.is_empty(),
            "an excerpt does not claim the page is fully in view"
        );
        let (nothing, none) = file_context_restore(&ledger, &std::collections::HashSet::new(), 9_000);
        assert!(nothing.is_none() && none.is_empty(), "nothing folded, nothing restored");
        let (empty, none) = file_context_restore(&ledger, &hidden, 0);
        assert!(empty.is_none() && none.is_empty(), "no budget, no restore");
    }

    /// The working-file budget follows the window: a 64k window gets more
    /// room than a 32k one, and the 32k budget is no longer stuck at the old
    /// fixed 24,000-character cap.
    #[test]
    fn the_working_file_budget_scales_with_the_input_ceiling() {
        let messages = vec![
            ChatMessage::system("s".repeat(20_000)),
            ChatMessage::user("r".repeat(2_000)),
            ChatMessage::user("o".repeat(10_000)),
        ];
        let small = file_context_budget(&messages, 24_576);
        let large = file_context_budget(&messages, 49_152);
        assert!(
            small > jynuu_core::config::READ_PAGE_CHARS,
            "the 32k budget is derived from the window, not the old fixed cap: {small}"
        );
        assert!(
            large > small,
            "a larger window gets a larger working set: {small} vs {large}"
        );
        assert_eq!(
            large,
            CONTEXT_FILE_CONTEXT_CHARS,
            "a very large window is capped by the upper bound"
        );
        assert_eq!(file_context_budget(&messages, 0), 0, "no ceiling, no budget");
    }

    /// The analysis's real page sizes: a 14.5k-char page is kept whole beside
    /// two newer pages when the computed budget fits them all, and when it is
    /// evicted it is not excerpted while the newer pages fit; the ledger still
    /// answers a repeat read with the exact offset/limit to load it again.
    #[test]
    fn a_large_page_is_kept_whole_and_an_evicted_page_still_answers() {
        let range = |first, last| crate::tools::ReadRange { first, last, total: 716 };
        let mut ledger = ReadLedger::default();
        ledger.record(
            "database.py",
            "database.py",
            crate::tools::ReadRange { first: 1, last: 335, total: 335 },
            8,
            5,
            format!("DATABASE {}", "d".repeat(14_491)),
            None,
        );
        ledger.record(
            "services.py",
            "services.py",
            range(80, 339),
            10,
            9,
            format!("SERVICES_A {}", "a".repeat(10_480)),
            None,
        );
        ledger.record(
            "services.py",
            "services.py",
            range(340, 539),
            11,
            11,
            format!("SERVICES_B {}", "b".repeat(9_048)),
            None,
        );
        let hidden: std::collections::HashSet<usize> = [5, 9, 11].into_iter().collect();

        // 41,000 chars fits all three whole: 14.5k + 10.5k + 9k + headers.
        let (restore, restored) = file_context_restore(&ledger, &hidden, 41_000);
        let block = restore.expect("all three pages fit").content;
        assert!(block.contains("DATABASE"), "the 14.5k page is kept whole: {}", &block[..block.len().min(200)]);
        assert!(block.contains("SERVICES_A") && block.contains("SERVICES_B"));
        assert!(!block.contains("excerpt"), "no page was excerpted");
        assert_eq!(restored.len(), 3);

        // 25,000 chars fits the two newer pages; the 14.5k page is evicted,
        // not excerpted, and the ledger redirects a repeat read to it.
        let (partial, in_view) = file_context_restore(&ledger, &hidden, 25_000);
        let partial = partial.expect("newer pages fit").content;
        assert!(partial.contains("SERVICES_A") && partial.contains("SERVICES_B"));
        assert!(
            !partial.contains("DATABASE") && !partial.contains("excerpt"),
            "the evicted page is neither restored nor excerpted: {}",
            partial
        );
        assert_eq!(in_view.len(), 2, "only the two whole pages are in view");
        let mut visible_hidden = hidden.clone();
        for index in &in_view {
            visible_hidden.remove(index);
        }
        let cover = ledger
            .covered("database.py", Some(59), Some(303), &visible_hidden)
            .expect("the evicted page is still known");
        assert!(!cover.in_view, "the evicted page is not in view");
        let redirect = read_pointer("database.py", &cover).expect("a sub-range is redirected");
        assert!(
            redirect.contains("no longer in view")
                && redirect.contains("offset=1")
                && redirect.contains("limit=335"),
            "the redirect names the exact read call that reloads the page: {redirect}"
        );
        let exact = ledger
            .covered("database.py", Some(1), Some(335), &visible_hidden)
            .expect("the exact evicted page is covered");
        assert!(
            read_pointer("database.py", &exact).is_none(),
            "asking for the exact evicted page runs the read and brings it back"
        );
    }

    /// Read-before-edit: editing an existing file requires a read this turn,
    /// and the file must still be the version that read saw. A successful
    /// write refreshes the fingerprint so a second edit is allowed; a new
    /// file or a whole-file write is not gated.
    #[test]
    fn an_edit_requires_a_fresh_read_of_the_file() {
        let workspace = workspace("edit-policy");
        std::fs::write(workspace.join("a.txt"), "one\n").unwrap();
        let key = path_key(&workspace, "a.txt");
        let mut ledger = ReadLedger::default();
        let edit = json!({"path": "a.txt", "oldString": "one", "newString": "two"});

        let refusal = ledger
            .mutation_refusal("edit", &edit, &workspace)
            .expect("an unread file is refused");
        assert!(refusal.contains("Read a.txt before you edit it"), "{refusal}");
        assert!(
            ledger
                .mutation_refusal("write", &json!({"path": "a.txt"}), &workspace)
                .is_none(),
            "write_file creates or replaces whole files and is not gated"
        );
        assert!(
            ledger
                .mutation_refusal("edit", &json!({"path": "missing.txt"}), &workspace)
                .is_none(),
            "a missing file is left to the tool"
        );

        let resolved = resolve_workspace_path(&workspace, "a.txt");
        ledger.record(
            &key,
            "a.txt",
            crate::tools::ReadRange { first: 1, last: 1, total: 1 },
            1,
            3,
            "Read a.txt (1 lines)\n   1  one".to_string(),
            file_version(&resolved),
        );
        assert!(
            ledger.mutation_refusal("edit", &edit, &workspace).is_none(),
            "a fresh read allows the edit"
        );

        std::fs::write(workspace.join("a.txt"), "changed elsewhere\n").unwrap();
        let stale = ledger
            .mutation_refusal("edit", &edit, &workspace)
            .expect("a file changed since the read is refused");
        assert!(stale.contains("changed on disk"), "{stale}");

        // Our own write forgets the stale ranges and re-fingerprints the file.
        ledger.forget(&key);
        ledger.refresh_version(&key, &resolved);
        assert!(
            ledger.mutation_refusal("edit", &edit, &workspace).is_none(),
            "a write this turn refreshes the version for the next edit"
        );
        assert!(
            ledger
                .mutation_refusal("edit_files", &json!({"edits": [{"path": "a.txt"}]}), &workspace)
                .is_none(),
            "edit_files checks each target the same way"
        );
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// The recorded failure shape end to end: "test this app" in a workspace
    /// with a broken module runs the detected tests, edits the module, re-runs
    /// the tests and answers - with the failing run, the edit and the passing
    /// run each visible to the next action call.
    #[tokio::test]
    async fn testing_this_app_runs_tests_edits_and_answers() {
        let root = workspace("test-fix");
        let app = root.join("invoice-desk");
        std::fs::create_dir_all(app.join("tests")).unwrap();
        std::fs::write(
            app.join("maths.py"),
            "def add(a, b):\n    return a - b\n",
        )
        .unwrap();
        std::fs::write(
            app.join("tests/test_maths.py"),
            "import sys, unittest\nsys.dont_write_bytecode = True\n\nfrom maths import add\n\nclass T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n",
        )
        .unwrap();
        let engine = Arc::new(ScriptEngine::new(vec![
            json!({"tool": "run_tests", "parameters": {}, "description": "Run the tests"}),
            json!({
                "tool": "read",
                "parameters": {"path": "invoice-desk/maths.py"},
                "description": "Read the failing module"
            }),
            json!({
                "tool": "edit",
                "parameters": {
                    "path": "invoice-desk/maths.py",
                    "oldString": "    return a - b",
                    "newString": "    return a + b"
                },
                "description": "Fix add"
            }),
            json!({"tool": "run_tests", "parameters": {}, "description": "Run the tests again"}),
        ]));
        let (agent, _sink) = agent(engine.clone(), &root);

        let result = agent
            .run_loop(run_for("test this app", &root))
            .await
            .expect("the loop completes");

        let requests = engine.act_messages.lock().unwrap().clone();
        assert!(requests.len() >= 5, "four work calls and the answer");
        let after_first_run = requests[1].last().unwrap().content.clone();
        assert!(after_first_run.contains("Test report:"), "{after_first_run}");
        assert!(after_first_run.contains("exit code 1"), "{after_first_run}");
        assert!(after_first_run.contains("FAILED"), "{after_first_run}");
        let after_read = requests[2].last().unwrap().content.clone();
        assert!(
            after_read.contains("return a - b"),
            "the read shows the line the edit anchors on: {after_read}"
        );
        let after_second_run = requests[4].last().unwrap().content.clone();
        assert!(after_second_run.contains("exit code 0"), "{after_second_run}");
        assert!(after_second_run.contains("OK"), "{after_second_run}");

        let plan = result.plan.expect("the plan is kept");
        assert!(
            plan.steps
                .iter()
                .filter(|step| step.tool.as_deref() == Some("run_tests"))
                .all(|step| step.status == StepStatus::Done),
            "both test runs finished"
        );
        assert_eq!(
            std::fs::read_to_string(app.join("maths.py")).unwrap(),
            "def add(a, b):\n    return a + b\n"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A read page folded by compression is restored verbatim in the next
    /// action call as a working-file block, so the model keeps the file text
    /// it needs to edit instead of re-reading it in a loop.
    #[tokio::test]
    async fn a_folded_read_page_is_restored_in_the_next_action_call() {
        let root = workspace("restore-read");
        let mut actions = Vec::new();
        for index in 0..4 {
            let body: String = (1..=1500)
                .map(|n| {
                    format!(
                        "file{index} row {n:04} padding padding padding padding padding padding\n"
                    )
                })
                .collect();
            std::fs::write(root.join(format!("big{index}.txt")), body).unwrap();
            actions.push(json!({
                "tool": "read",
                "parameters": {"path": format!("big{index}.txt")},
                "description": format!("Read big{index}.txt")
            }));
        }
        let engine = Arc::new(ScriptEngine::new(actions));
        let (agent, _sink) = agent(engine.clone(), &root);

        agent
            .run_loop(run_for("what do the big files contain?", &root))
            .await
            .expect("the loop completes");

        let requests = engine.act_messages.lock().unwrap().clone();
        assert!(
            requests.len() >= 5,
            "four reads and the action calls that follow"
        );
        let restored_call = requests[3..]
            .iter()
            .find(|messages| {
                messages
                    .last()
                    .is_some_and(|message| message.content.contains("Working files kept in view"))
            })
            .expect("a later action call carries the restored working-file block");
        let block = restored_call.last().unwrap();
        assert_eq!(block.role, "user");
        assert!(
            block.content.contains("row 0001"),
            "the restored text is the page the model read: {}",
            &block.content[..block.content.len().min(600)]
        );
        assert!(
            block.content.contains("lines 1-"),
            "the block names the file and range: {}",
            &block.content[..block.content.len().min(600)]
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// No one-call lag: the very first action call whose transcript carries a
    /// folded observation already carries the working-file block with that
    /// page's exact text. Before persistent compaction the block was built
    /// from the previous call's fold, so this call saw stubs and no file text.
    #[tokio::test]
    async fn the_first_over_pressure_call_already_carries_the_working_file_block() {
        let root = workspace("no-lag-restore");
        let mut actions = Vec::new();
        for index in 0..4 {
            let body: String = (1..=1500)
                .map(|n| {
                    format!(
                        "file{index} row {n:04} padding padding padding padding padding padding\n"
                    )
                })
                .collect();
            std::fs::write(root.join(format!("big{index}.txt")), body).unwrap();
            actions.push(json!({
                "tool": "read",
                "parameters": {"path": format!("big{index}.txt")},
                "description": format!("Read big{index}.txt")
            }));
        }
        let engine = Arc::new(ScriptEngine::new(actions));
        let (agent, _sink) = agent(engine.clone(), &root);

        agent
            .run_loop(run_for("what do the big files contain?", &root))
            .await
            .expect("the loop completes");

        let requests = engine.act_messages.lock().unwrap().clone();
        let folded_call = requests
            .iter()
            .position(|messages| {
                messages
                    .iter()
                    .any(|message| message.content.starts_with("[compacted "))
            })
            .expect("some action call sees a folded observation");
        let messages = &requests[folded_call];
        let block = messages.last().expect("the call has a last message");
        assert!(
            block.content.contains("Working files kept in view"),
            "the first call that folds an observation already carries the working-file block: {}",
            &block.content[..block.content.len().min(400)]
        );
        assert!(
            block.content.contains("row 0001"),
            "the block carries the folded page's exact text in the same call: {}",
            &block.content[..block.content.len().min(600)]
        );
        assert!(
            messages
                .iter()
                .any(|message| message.content.starts_with("[compacted ")),
            "the transcript itself is compacted, not only the sent copy"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// At the ceiling one summary call replaces the old part of the transcript
    /// with an OpenCode `<conversation-checkpoint>` (summary plus the kept tail
    /// verbatim) instead of folding observations to stubs, so a finding made
    /// early in the turn is still in front of the model later.
    #[tokio::test]
    async fn an_over_ceiling_call_opens_with_a_conversation_checkpoint() {
        let root = workspace("summary-compaction");
        let mut actions = Vec::new();
        for index in 0..10 {
            let body: String = (1..=450)
                .map(|n| {
                    format!(
                        "file{index} row {n:04} padding padding padding padding padding padding\n"
                    )
                })
                .collect();
            std::fs::write(root.join(format!("big{index}.txt")), body).unwrap();
            actions.push(json!({
                "tool": "read",
                "parameters": {"path": format!("big{index}.txt")},
                "description": format!("Read big{index}.txt")
            }));
        }
        let engine = Arc::new(ScriptEngine::new(actions).summaries(&[
            "## Objective\n- read every big file\n\n## Important Context\n- the files are padding",
        ]));
        let (agent, _sink) = agent(engine.clone(), &root);

        agent
            .run_loop(run_for("what do the big files contain?", &root))
            .await
            .expect("the loop completes");

        assert!(
            engine.calls().iter().any(|call| *call == "summary"),
            "a summary call was made at the ceiling: {:?}",
            engine.calls()
        );
        let requests = engine.act_messages.lock().unwrap().clone();
        let checked = requests
            .iter()
            .find(|messages| {
                messages
                    .get(1)
                    .is_some_and(|message| message.content.starts_with("<conversation-checkpoint>"))
            })
            .expect("a later action call opens with the checkpoint");
        assert_eq!(checked[0].role, "system");
        assert_eq!(checked[1].role, "user");
        assert!(checked[1].content.contains("<summary>"));
        assert!(checked[1].content.contains("## Objective"));
        assert!(checked[1].content.contains("## Important Context"));
        assert!(
            checked
                .iter()
                .all(|message| !message.content.starts_with("[compacted ")),
            "the checkpoint path replaced folding for this call"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// An evicted read page still answers a repeat read: a sub-range request
    /// gets a redirect naming the exact `offset`/`limit` of the recorded page,
    /// and the exact request then runs the read and brings the page back into
    /// the transcript.
    #[tokio::test]
    async fn an_evicted_page_redirects_a_subrange_and_an_exact_request_loads_it() {
        let root = workspace("evicted-page");
        let mut actions = Vec::new();
        for index in 0..3 {
            let body: String = (1..=1500)
                .map(|n| {
                    format!(
                        "file{index} row {n:04} padding padding padding padding padding padding\n"
                    )
                })
                .collect();
            std::fs::write(root.join(format!("big{index}.txt")), body).unwrap();
            actions.push(json!({
                "tool": "read",
                "parameters": {"path": format!("big{index}.txt")},
                "description": format!("Read big{index}.txt")
            }));
        }
        actions.push(json!({
            "tool": "read",
            "parameters": {"path": "big0.txt", "offset": 50, "limit": 100},
            "description": "Read part of big0.txt again"
        }));
        actions.push(json!({
            "tool": "read",
            "parameters": {"path": "big0.txt", "offset": 1},
            "description": "Load big0.txt from the start"
        }));
        let engine = Arc::new(ScriptEngine::new(actions));
        let (agent, _sink) = agent(engine.clone(), &root);

        agent
            .run_loop(run_for("what do the big files contain?", &root))
            .await
            .expect("the loop completes");

        let requests = engine.act_messages.lock().unwrap().clone();
        assert!(requests.len() >= 6, "three reads, redirect, exact read, answer");
        let redirect = requests[4]
            .iter()
            .find(|message| message.content.contains("Observation from read (step 4"))
            .expect("the fourth action's observation is in the next call")
            .content
            .clone();
        assert!(
            redirect.contains("no longer in view")
                && redirect.contains("offset=1")
                && redirect.contains("limit="),
            "the sub-range read is redirected to the exact recorded page: {redirect}"
        );
        assert!(
            !redirect.contains("file0 row 0050"),
            "the redirect does not re-send the page body: {redirect}"
        );
        let loaded = requests[5]
            .iter()
            .find(|message| message.content.contains("Observation from read (step 5"))
            .expect("the fifth action's observation is in the next call")
            .content
            .clone();
        assert!(
            loaded.contains("Read file big0.txt") && loaded.contains("file0 row 0001"),
            "the exact request runs the read and returns the page: {}",
            &loaded[..loaded.len().min(400)]
        );
        assert!(
            !loaded.contains("no longer in view"),
            "the exact page request is not redirected again: {}",
            &loaded[..loaded.len().min(400)]
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
