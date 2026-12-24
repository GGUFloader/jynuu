//! The plan-driven agent: `START -> planner -> (agent <-> tools) -> END`.
//!
//! There is no reactive loop. The planner decides whether tools are needed and
//! writes the plan; the agent node follows it one step at a time; the final
//! answer always comes from the plan's answer step. What replaces the Python
//! app's LangGraph is this struct and the `run` method below - the state
//! machine is the same three phases, and the re-plan loop is the same bounded
//! rescue for evidence that provably cannot answer the request.

use crate::orchestrator::{call_signature, describe_call, Orchestrator};
use crate::planner::{self, PlanInput};
use crate::registry::ToolRegistry;
use crate::transport::Transport;
use crate::ApprovalGate;
use jynuu_core::config::{
    ReasoningEffort, TurnClass, DRAFT_CONTEXT_CHARS, MAX_DRAFTS_PER_TURN,
    MAX_REPLANS_PER_TURN, MAX_SIZE_REFUSAL_RETRIES, MAX_STEP_PARAMETER_REPAIRS, MAX_TOKENS,
    MAX_TOKENS_REPAIR, REPLAN_MAX_GROWTH, REPLAN_STEPS_PER_ROUND, RETRIES_PER_JOB,
    STEP_NOTE_RESULT_CHARS, STEP_RESULT_STORE_CHARS, TURN_STEP_CEILING, WORKSPACE_NOTE_CHARS,
};
use jynuu_core::presets::AgentPreset;
use jynuu_core::Result;
use jynuu_llm::{budget_for, ChatMessage, ChatRequest, InferenceEngine, Purpose};
use jynuu_protocol::{ActivityRow, Plan, PlanStep, StepStatus};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tokio_util::sync::CancellationToken;

pub struct AgentRun {
    pub message: String,
    pub history: Vec<ChatMessage>,
    pub preset: AgentPreset,
    pub mode: String,
    pub mode_source: String,
    pub workspace: PathBuf,
    /// Where the app keeps derived state. When present, the planner may add a
    /// bounded note from this workspace's memory. Tests and harnesses that do
    /// not keep app state pass `None`.
    pub data_dir: Option<PathBuf>,
    pub session_id: Option<String>,
    pub max_tokens: usize,
    pub temperature: Option<f64>,
    /// How hard the model thinks on every call this turn makes. The user
    /// chooses it per message, so it reaches the plan, the repairs, the step
    /// notes and the answer alike - a setting that moved one call and left the
    /// others would be a setting that did not mean what it said.
    pub reasoning_effort: ReasoningEffort,
    pub system_prompt: Option<String>,
    pub documents: Vec<PathBuf>,
    pub deck_type: Option<String>,
    pub doc_type: Option<String>,
    /// The activation the UI showed. The preset may only narrow it, never
    /// widen it, and the reading tools are always in.
    pub requested_tools: Option<Vec<String>>,
    /// Whether the workspace holds source code. An office preset blocks the
    /// shell; in a code workspace that block is lifted, because the turn after
    /// the deck is the one that compiles. See `presets::blocked_for`.
    pub code_workspace: bool,
    /// The user granted this turn unasked access to the workspace folder:
    /// commands and mutating git calls run without an approval card. Off by
    /// default, and scoped to this turn - it is a property of the message, not
    /// a standing permission.
    pub full_access: bool,
    /// This turn's run state, when the caller has a data directory to keep it
    /// in.
    ///
    /// One field for two jobs, because they are one thing: a fresh state is
    /// minted by the caller and saved as the run progresses; a *resumed* state
    /// arrives with jobs already `Done`, and the turn continues it instead of
    /// starting over. `None` - a unit test, the eval harness - runs the turn
    /// exactly as before and persists nothing.
    pub run: Option<crate::run_state::Active>,
    /// How many model calls this turn may make, when the caller knows better
    /// than the default.
    ///
    /// The default is a property of the machine (`config::MAX_MODEL_CALLS_PER_TURN`),
    /// but the right number is a property of the *task*: a benchmark that
    /// deliberately hands over four hours and a test that needs to prove the
    /// stop both need to say so without editing an environment variable that
    /// every other test in the process would see.
    pub call_ceiling: Option<usize>,
}

pub struct RunResult {
    pub text: String,
    /// The counted outcome of the run: steps, contract and verification. Kept
    /// out of `text` so the reader sees the model's answer, not a raw dump.
    pub report: String,
    pub plan: Option<Plan>,
    pub plan_goal: Option<String>,
    pub steps: Vec<ActivityRow>,
    pub tokens: usize,
    pub duration_ms: u64,
    pub cancelled: bool,
    /// The turn paused at a limit before it finished: not a failure and not a
    /// cancellation. The work stands and the run can be resumed.
    pub paused: bool,
    /// How many times the masking window moved. Each move rewrites the head of
    /// the evidence, so this is one cache break in the engine's prefix cache -
    /// the number `bench` reports, counted by the epoch that caused it rather
    /// than inferred from timings.
    pub epoch_breaks: usize,
    /// Runs of the workspace that went back to an earlier state.
    pub rollbacks: usize,
}

pub struct Agent {
    pub engine: Arc<dyn InferenceEngine>,
    pub registry: Arc<ToolRegistry>,
    pub transport: Arc<Transport>,
    pub gate: Arc<dyn ApprovalGate>,
    pub cancel: CancellationToken,
}

impl Agent {
    /// The bounded workspace note for one planning call.
    ///
    /// Memory is opened for the turn's workspace at each planning call, so an
    /// edit, rename, delete, rollback or workspace switch cannot reuse stale
    /// data. A missing or stopped index leaves the ordinary listing unchanged.
    pub(crate) async fn planning_note(&self, run: &AgentRun, extra: &str, active_paths: &[String]) -> String {
        let listing = workspace_note(&run.workspace);
        let Some(data_dir) = run.data_dir.as_deref() else {
            return listing;
        };
        let query = if extra.trim().is_empty() {
            run.message.clone()
        } else {
            format!("{}\n{}", run.message, extra)
        };
        let mut paths = active_paths.to_vec();
        for document in &run.documents {
            let text = document.to_string_lossy().to_string();
            if !paths.contains(&text) {
                paths.push(text);
            }
        }
        crate::workspace_memory::project_note(
            data_dir,
            &run.workspace,
            &query,
            &paths,
            &listing,
            WORKSPACE_NOTE_CHARS,
        )
        .await
        .text
    }

    pub async fn run(&self, run: AgentRun) -> Result<RunResult> {
        // Keep enough to close the run state if the planned path stops on a
        // context refusal that a `?` would otherwise surface as a plain error.
        let snapshot = run
            .run
            .as_ref()
            .map(|active| (active.root.clone(), active.state.run_id.clone(), active.state.clone()));
        let engine = self.engine.clone();
        match self.run_inner(run).await {
            Ok(result) => Ok(result),
            Err(error) if matches!(error, jynuu_core::LoaderError::InputContextExceeded(_)) => {
                let reason = error.to_string();
                if let Some((root, run_id, fallback)) = snapshot {
                    let mut state = crate::run_state::load(&root, &run_id).unwrap_or(fallback);
                    state.set_stop(
                        reason.clone(),
                        &engine.window(),
                        required_tokens_from(&reason),
                    );
                    state.status = crate::run_state::RunStatus::Stopped;
                    let done = state.done();
                    let failed = state.failed();
                    let mut active = crate::run_state::Active::new(root, state);
                    let _ = active.save();
                    let _ = active.event(&crate::run_state::Event::RunEnded {
                        status: crate::run_state::RunStatus::Stopped,
                        done,
                        failed,
                    });
                    let text = format!(
                        "Stopped: the input did not fit the model's context window. {reason}. \
                         The run stays resumable."
                    );
                    return Ok(RunResult {
                        text,
                        report: String::new(),
                        plan: None,
                        plan_goal: None,
                        steps: Vec::new(),
                        tokens: 0,
                        duration_ms: 0,
                        cancelled: false,
                        paused: true,
                        epoch_breaks: 0,
                        rollbacks: 0,
                    });
                }
                Err(error)
            }
            Err(error) => Err(error),
        }
    }

    async fn run_inner(&self, run: AgentRun) -> Result<RunResult> {
        let started = Instant::now();
        // What this turn may spend, and the engine that counts it. The wrapper
        // is the only place the count is exact: a plan call retries internally,
        // and counting at the call site would miss the retry.
        let meter = crate::meter::Meter::from_config();
        // A caller that knows what this task costs may say so; the machine's
        // default is the fallback, not the rule.
        let meter = match run.call_ceiling {
            Some(ceiling) => crate::meter::Meter::new(ceiling, meter.ceiling_time()),
            None => meter,
        };
        let metered: Arc<dyn InferenceEngine> = Arc::new(crate::meter::MeteredEngine::new(
            self.engine.clone(),
            meter.clone(),
        ));
        let usage_transport = self.transport.clone();
        let engine: Arc<dyn InferenceEngine> = Arc::new(
            crate::meter::AdmittingEngine::with_retry(metered, meter.clone(), None).with_usage_sink(
                Arc::new(move |usage| usage_transport.context_usage(usage)),
            ),
        );
        // The wall clock the deliverable probe compares against. `Instant` is
        // monotonic and cannot be compared with a file's mtime, and the probe
        // has to know which files this run wrote rather than which ones merely
        // exist - an old report.md must not pass for the one just asked for.
        let began = std::time::SystemTime::now();
        let mut tokens = 0usize;
        let mut rows: Vec<ActivityRow> = Vec::new();
        let mut run = run;

        // A resumed turn plans from the request the run was started for, not
        // from the word "continue". The half-finished plan was a plan for that
        // request; a detector handed "continue" would see no list to fan out
        // over and would plan something else entirely, which is how a resume
        // becomes a second, different run.
        if let Some(active) = run.run.as_ref() {
            if active.state.is_resumable() && !active.state.message.trim().is_empty() {
                run.message = active.state.message.clone();
            }
        }
        // A state with no jobs is a run starting; one with jobs is a run being
        // continued, and the log should say which.
        let fresh = run.run.as_ref().map(|active| active.state.jobs.is_empty()).unwrap_or(false);

        self.transport.emit(jynuu_protocol::ServerEvent::AgentStarted {
            preset: run.preset.id.to_string(),
            workspace: run.workspace.display().to_string(),
            mode_source: run.mode_source.clone(),
            message_id: String::new(),
        });

        let allowed_by_preset = run.preset.allowed_for(run.code_workspace);
        let blocked_by_preset = run.preset.blocked_for(run.code_workspace);
        let allowed = self.registry.resolve_active_tools(
            run.requested_tools.as_deref(),
            allowed_by_preset.as_deref(),
            &blocked_by_preset,
        );
        let catalog = self.registry.planner_catalog(&allowed);
        let documents: Vec<String> = run
            .documents
            .iter()
            .map(|path| path.display().to_string())
            .collect();
        let mode_note = jynuu_core::prompt::mode_note(&run.preset, &allowed);

        let class = class_of(&run);

        // What the planner said instead of planning, when it said anything.
        // Kept out here because the refusal is the turn's only evidence when
        // nothing runs, and the report below has to carry it rather than an
        // apology that names nothing.
        let mut refusal: Option<(String, bool)> = None;

        // How much of a plan this model can hold. A small model handed a
        // twenty-step plan does not run twenty steps, it loses the thread
        // around six and repeats itself; the preset's budget is the ceiling for
        // the *task*, and the model's tier is the ceiling for the *model*.
        let step_ceiling = self.engine.info().profile.tier.plan_steps();

        // A direct turn has nothing for a tool to do, so the planner would be
        // asked to write a one-step plan whose only step answers - a model call
        // whose output is already known, and on a CPU that call is minutes.
        // The tool gate is not bypassed: a direct turn executes no tools.
        //
        // A fan-out is the other side of the same coin. "Append this line to
        // every .md file" is one operation over a list, and the list is what
        // made the model answer "48 steps is too large" instead of planning
        // them. The decomposer for that shape is a `for` loop, so the model is
        // never shown the size: the plan is built here, one step per item, and
        // the planner is skipped entirely. It only applies when `append_line`
        // is actually allowed this turn, because a plan of steps the preset
        // would drop is a turn that answers nothing.
        let fanout = if allowed.iter().any(|name| name == "append_line") {
            jynuu_core::fanout::detect(&run.message, &run.workspace)
        } else {
            None
        };
        if let Some(fanout) = &fanout {
            self.transport.notice(format!(
                "{} files, one operation - decomposed in code, so the model is not asked to hold \
                 the whole job.",
                fanout.items.len()
            ));
        }
        let mut plan = if let Some(fanout) = &fanout {
            Some(crate::fanout::plan(fanout, &run.workspace))
        } else if class == TurnClass::Direct {
            Some(direct_plan(&run))
        } else {
            // What is actually on disk, so the plan reads files that exist. It
            // is capped, costs no model call, and is skipped for a direct turn
            // that has no plan to write.
            let workspace_note = self.planning_note(&run, "", &documents).await;
            let plan_input = PlanInput {
                message: &run.message,
                history: &run.history,
                preset: &run.preset,
                catalog: &catalog,
                system_prompt: run.system_prompt.as_deref(),
                documents: &documents,
                workspace_note: &workspace_note,
                mode_note: &mode_note,
                tool_names: &allowed,
                class,
                reasoning_effort: run.reasoning_effort,
                step_ceiling,
                model: &self.engine.info().profile,
            };
            match self.draft_plan(&engine, &plan_input, &run, &allowed).await? {
                planner::Drafted::Plan(plan) => Some(plan),
                planner::Drafted::Refusal { said, size } => {
                    refusal = Some((said, size));
                    None
                }
                planner::Drafted::Nothing => None,
            }
        };
        // The plan's thinking is kept with the turn. It is the thought that
        // explains why these steps and not others, and it was the one the live
        // panel replaced the moment the answer call began. It belongs to no
        // step: it happened before there was one.
        if let Some(row) = thinking_row(&self.transport, None) {
            rows.push(row);
        }
        let Some(mut plan) = plan.take() else {
            // A run that never planned is closed rather than left open: there
            // is nothing to resume, and an unfinished run is never pruned.
            if let Some(active) = run.run.as_mut() {
                active.state.status = crate::run_state::RunStatus::Failed;
                let _ = active.save();
            }
            self.transport.phase("done", Some("done"));
            let text = match refusal.take() {
                // The model's own words are the only evidence a turn that ran
                // nothing has, so they are the report. The old sentence - "I
                // could not write a plan for that request" - replaced a
                // detailed refusal with a blank one, and a reader could not
                // tell a request that was too large from one that was unclear.
                Some((said, true)) => format!(
                    "{said}\n\nNo step ran. The planner read the request, judged it larger than \
                     one plan, and answered instead of planning - twice, the second time with a \
                     single step allowed. Naming the first file or the first step is what turns \
                     it into a plan."
                ),
                Some((said, false)) => said,
                None => "I could not write a plan for that request, so I did not run anything. \
                         Try saying what you want done in one sentence."
                    .to_string(),
            };
            self.transport.token(text.clone());
            return Ok(RunResult {
                text,
                report: String::new(),
                plan: None,
                plan_goal: None,
                steps: rows,
                tokens,
                duration_ms: started.elapsed().as_millis() as u64,
                cancelled: false,
                paused: false,
                // No plan, no step, so nothing to mask and nothing to undo.
                epoch_breaks: 0,
                rollbacks: 0,
            });
        };

        // A type chosen in the composer is a setting, not a hint.
        apply_run_options(&mut plan, &run);

        // Repair broken arguments before dropping anything. The schema handed
        // over is the one the repair call is constrained to, so it is the tool's
        // own minus the body the agent drafts when the step runs: a constrained
        // decoder must emit every required key, and a file body written inside a
        // `MAX_TOKENS_REPAIR` budget is a truncated file that looks like a
        // success.
        let describe = |name: &str| {
            self.registry
                .get(name)
                .map(|tool| planner::parameters_schema(&tool.schema(), tool.drafted_parameter()))
        };
        let validate = |name: &str, args: &Value| {
            let tool = self.registry.get(name);
            let schema = tool.as_ref().map(|tool| tool.schema());
            let drafted = tool.as_ref().and_then(|tool| tool.drafted_parameter());
            planner::validate_call(schema.as_ref(), args, drafted)
        };
        planner::complete_step_parameters(
            engine.clone(),
            Some(&self.transport),
            &mut plan.steps,
            &describe,
            &validate,
            run.reasoning_effort,
            None,
            &self.cancel,
        )
        .await?;
        if let Some(row) = thinking_row(&self.transport, None) {
            rows.push(row);
        }
        let notes = planner::drop_unrunnable_steps(&mut plan, &allowed);
        for note in &notes {
            self.transport.notice(note.clone());
            rows.push(notice_row(note));
        }

        // A resumed run continues the plan it was already running. Every job
        // the state file says is finished is re-probed against the environment
        // before it counts - the file is what says the work is on disk, and a
        // job whose probe fails goes back to `Pending` and runs again.
        //
        // The jobs are copied first, and the copy is what the tasks drafted
        // later are matched against: the state's own log is projected from the
        // plan after every job, so after the first one it holds this turn's
        // work and no longer the previous run's. Without the copy a resumed
        // branch tree redid every finished task.
        let prior_jobs: Vec<crate::run_state::Job> = run
            .run
            .as_ref()
            .filter(|active| active.state.is_resumable())
            .map(|active| active.state.jobs.clone())
            .unwrap_or_default();
        if let Some(active) = run.run.as_ref() {
            if active.state.is_resumable() {
                // Read before the borrow is released: the notice is written
                // after the resume event, and the state is mutable by then.
                let owed = active
                    .state
                    .contract
                    .as_ref()
                    .filter(|contract| !contract.open().is_empty())
                    .map(|contract| contract.owed_line());
                let skipped = crate::run_state::resume_plan(&mut plan, &active.state, &run.workspace);
                if skipped > 0 {
                    let note = format!(
                        "Resuming run {}: {skipped} step(s) were already done, and each one was \
                         checked against the files before it was skipped.",
                        active.state.run_id
                    );
                    self.transport.notice(note.clone());
                    rows.push(notice_row(&note));
                    if let Some(active) = run.run.as_mut() {
                        let _ = active.event(&crate::run_state::Event::RunResumed { skipped });
                    }
                }
                // What the last turn owed and did not finish, restored before
                // the first decision. A resume that only knows the steps it
                // skipped continues a plan; a resume that knows the open
                // requirements continues the request.
                if let Some(owed) = owed {
                    let note = format!("Still owed from the last turn: {owed}");
                    self.transport.notice(note.clone());
                    rows.push(notice_row(&note));
                }
            }
        }

        // The run is committed before the first job, not after the last one. A
        // process killed during step 1 then leaves a state file naming the
        // request, which is what makes the run resumable at all.
        let opening = fresh.then(|| crate::run_state::Event::RunStarted { goal: plan.goal.clone() });
        commit_run(&mut run, &plan, opening.as_ref());

        self.transport.plan("written", &plan);
        self.transport.status(&format!("Goal: {}", plan.goal));

        let mut orchestrator = Orchestrator::new(
            self.registry.clone(),
            self.transport.clone(),
            self.gate.clone(),
            run.preset.auto_approve_write && !run.preset.auto_approve_command,
        );
        // A command is always gated, whatever the write default says - unless
        // the user granted this turn full access to the folder, which is the
        // one thing that opens the gate. The grant is the user's, so it is
        // read from the run and not from a preset or a tool.
        orchestrator.auto_approve = run.full_access;

        // The loop guard judges calls; it never runs one. Three shapes are
        // counted: the same call failing again, a run of looks with no
        // decision, and a re-plan round that finishes nothing.
        let mut guard = crate::loopguard::LoopGuard::new();
        // Checks this run has made true, and how many jobs in a row broke one.
        let mut rollback = crate::rollback::Rollback::new();
        // Where the masking window starts. It moves once per epoch, so the head
        // of the evidence is the same text across the calls of one epoch.
        let mut epoch = crate::context::Epoch::new();
        // Runs of the workspace that went back to an earlier state. Counted
        // where the undo happens, so `bench` reports what the run did rather
        // than what a notice row said about it.
        let mut rollbacks = 0usize;

        let mut replan_rounds = 0u32;
        let max_rounds = MAX_REPLANS_PER_TURN.max(2)
            + (run.preset.step_budget() as u32 / REPLAN_STEPS_PER_ROUND);

        let mut answer_text = String::new();
        let mut answered = false;
        let mut step_index = 0usize;
        // A re-plan round is judged by whether it finished a step. `Done` at
        // the moment the round was asked for is the baseline the next entry to
        // the answer step is compared against.
        let mut done_at_last_round: Option<usize> = None;
        let mut stalled = false;
        // Where the round's activity rows start, so the progress reviewer
        // reads the round and not the whole turn.
        let mut round_rows = 0usize;
        // The reviewer's next step for the next re-plan, when it gave one.
        let mut guidance: Option<String> = None;
        // Why the turn stopped early, when it did. A ceiling is not a failure
        // and not an answer: the run stopped with work left, said so, and stays
        // resumable - which is what `RunStatus::Stopped` records.
        let mut stopped: Option<crate::meter::Spent> = None;
        // A context refusal that was not recovered. Kept beside the meter stop
        // so the report and status treat both as a resumable stop rather than
        // as a successful answer.
        let mut context_stopped: Option<String> = None;
        // Bodies drafted this turn, and calls rewritten after a failure. Both
        // are full model calls, so both are bounded.
        let mut drafts = 0usize;
        let mut post_failure_repairs = 0usize;
        // Each finished step's whole output, by step number. A stored result is
        // clipped to `STEP_RESULT_STORE_CHARS`, and a reference that resolved
        // to the clipped text would write a truncated file.
        let mut results: std::collections::HashMap<usize, String> = std::collections::HashMap::new();
        // Handles for clipped results, and the steps whose exact output is not
        // all here (a producer cut it before capture could see the rest).
        let mut artifacts: std::collections::HashMap<usize, crate::context::artifact::ArtifactRef> =
            std::collections::HashMap::new();
        let mut truncated_steps: std::collections::BTreeSet<usize> =
            std::collections::BTreeSet::new();
        // How many times each task has been planned. Keyed by the task's root,
        // so a task whose continuation branch drafts again still counts against
        // the same budget.
        let mut branch_drafts: std::collections::HashMap<usize, u32> =
            std::collections::HashMap::new();
        // Each task's share of the turn's model calls, and the count when it was
        // given. Keyed by the task's root.
        //
        // The step share (`branch::share`) bounds how much a task may plan; this
        // bounds what it may *spend*, which is the unit that runs out first. A
        // task that spends its share is skipped rather than the whole turn
        // stopped, so four tasks against a small ceiling produce four reported
        // answers - one done, three not started - instead of one task done and
        // three silent.
        let mut branch_calls: std::collections::HashMap<usize, (usize, usize)> =
            std::collections::HashMap::new();
        // Tasks whose report has already been written, keyed by the branch's
        // step number (earlier branches keep their number when later ones are
        // grafted in after them).
        let mut reported_branches: std::collections::HashSet<usize> =
            std::collections::HashSet::new();

        loop {
            if self.cancel.is_cancelled() {
                finish_run(&mut run, &plan, crate::run_state::RunStatus::Cancelled);
                return Ok(self.cancelled_result(
                    &plan,
                    &answer_text,
                    rows,
                    tokens,
                    started,
                    epoch.moves,
                    rollbacks,
                ));
            }
            if step_index >= plan.steps.len() {
                break;
            }
            // A safe boundary between steps: a queued context request (manual
            // compaction, memory action or explicit note) runs here, never
            // while a call is streaming.
            self.transport.boundary(engine.clone(), meter.work_room()).await;
            // What a turn may spend. A call is minutes on a CPU-bound model, so
            // the ceiling is checked before the step rather than after it: a
            // step that starts now will finish, and one that would need a plan
            // call it cannot afford does not start at all. One call is kept
            // back for the answer, which is why this is `out_of_room` and not
            // `exhausted`.
            if let Some(spent) = meter.out_of_room() {
                stopped = Some(spent);
                self.transport.notice(format!(
                    "Stopped: {} is spent, with {} step(s) not run. The run stays resumable.",
                    spent.describe(),
                    plan.steps
                        .iter()
                        .filter(|step| {
                            matches!(step.status, StepStatus::Pending)
                                && !step.is_answer()
                                && !step.is_branch()
                        })
                        .count()
                ));
                break;
            }

            let step = plan.steps[step_index].clone();
            // A step that is already finished is not run again.
            //
            // Two things arrive here already finished. A resumed run brings the
            // steps its state file says are done - they were re-probed against
            // the files, and running them a second time is how a resume becomes
            // a second copy of the work. A re-plan retires the answer step it
            // replaced as `Superseded` and appends the step that closes the gap;
            // without this guard the loop re-entered on the retired answer step
            // and answered from the evidence the gap was about, so the step the
            // re-plan paid for never ran at all.
            if matches!(
                step.status,
                StepStatus::Done | StepStatus::Skipped | StepStatus::Superseded
            ) {
                step_index += 1;
                continue;
            }
            // A branch is a task, not a call. The request's first task arrives
            // with its steps already in the plan; every later one is planned
            // here, when the run reaches it, so it can be planned against what
            // the earlier tasks actually produced. Either way the loop then
            // descends into the children, which sit immediately after it.
            if step.is_branch() {
                // What this task may spend, taken when the run reaches it so a
                // task that finished inside its share gives the rest back.
                let open = crate::branch::open_tasks(&plan);
                let allowance = crate::branch::call_share(meter.work_room(), open);
                branch_calls.entry(step.number).or_insert((meter.calls(), allowance));
                if plan.children_of(step.number).is_empty() {
                    // A task that cannot afford its own draft is not a task
                    // that failed. It is work this turn cannot start, and the
                    // report says exactly that instead of marking it failed.
                    let spent = allowance == 0;
                    if spent {
                        let note = format!(
                            "Task not started: {} - this turn has {} model call(s) left for \
                             {open} task(s), and one is kept for the answer.",
                            step.description,
                            meter.work_room()
                        );
                        self.transport.notice(note.clone());
                        rows.push(notice_row(&note));
                        if let Some(node) =
                            plan.steps.iter_mut().find(|node| node.number == step.number)
                        {
                            node.error = Some(
                                "this turn's share of model calls is spent".to_string(),
                            );
                        }
                    } else {
                        let _ = self
                            .draft_branch(
                                &engine,
                                &mut plan,
                                &step,
                                &run,
                                &allowed,
                                &catalog,
                                class,
                                step_ceiling,
                                &meter,
                                &prior_jobs,
                                &mut branch_drafts,
                                &branch_calls,
                                &mut rows,
                            )
                            .await?;
                    }
                    // The draft can add a continuation branch of its own, so
                    // the step this index points at is re-read next round
                    // rather than assumed.
                }
                step_index += 1;
                continue;
            }
            if step.is_answer() {
                // A plan is one batch, not the whole job. When the batch left a
                // continuation, the request is not answered yet - it is
                // *started*, and the turn plans the next batch and keeps going.
                // This is the whole difference between a 24-file message that
                // wrote nothing and one that writes all 24: the turn used to
                // stop at the end of its first plan and report the rest as
                // undone, because a plan could not hold 48 steps.
                let ran = plan
                    .steps
                    .iter()
                    .filter(|step| !step.is_answer() && step.status == StepStatus::Done)
                    .count();
                if !plan.remaining.is_empty() && ran < TURN_STEP_CEILING {
                    if self
                        .next_batch(
                            &engine,
                            &mut plan,
                            &run,
                            &allowed,
                            &catalog,
                            class,
                            step_ceiling,
                            step_index,
                            &mut rows,
                        )
                        .await?
                    {
                        continue;
                    }
                }
                // The answer call has its own budget, so the counter the UI
                // draws switches to it when the call opens below.
                self.transport.phase_at(
                    "answering",
                    Some("running"),
                    Some(step.number),
                );
                self.transport.announce("Synthesizing answer...");

                let evidence = collect_evidence_with(
                    &plan,
                    step_index,
                    &run.workspace,
                    &mut epoch,
                    None,
                    &artifacts,
                );
                let weak = evidence_weakness(&plan, step_index, &evidence);

                // Did the last round buy anything? A round that added a step
                // which never reached `Done` is a model call and a tool call
                // spent for nothing, and the second one is where a run stops
                // re-planning and answers with what it has.
                //
                // When nothing finished, the progress reviewer is asked whether
                // the round still moved the goal forward and why not. A usable
                // verdict replaces the structural count (`sameReason ||
                // !progress`); a missing verdict - the call failed, was cut off
                // or was not JSON - keeps the structural rule.
                if let Some(before) = done_at_last_round.take() {
                    let now = plan
                        .steps
                        .iter()
                        .filter(|step| step.status == StepStatus::Done)
                        .count();
                    let verdict = if now > before {
                        guidance = None;
                        guard.after_round(true)
                    } else if meter.out_of_room().is_some() {
                        guard.after_round(false)
                    } else {
                        let start = round_rows.min(rows.len());
                        match crate::progress::review(
                            engine.as_ref(),
                            &plan.goal,
                            &plan,
                            &rows[start..],
                            weak.as_deref(),
                            &self.cancel,
                        )
                        .await
                        {
                            Some(review) => {
                                if review.next_step.is_some() {
                                    guidance = review.next_step.clone();
                                }
                                guard.after_review(review.progress, &review.reason)
                            }
                            None => guard.after_round(false),
                        }
                    };
                    if let crate::loopguard::Verdict::Refuse(reason) = verdict {
                        self.transport.notice(reason.clone());
                        rows.push(notice_row(&reason));
                        stalled = true;
                    }
                }

                if let Some(gap) = weak {
                    if replan_rounds < max_rounds
                        && !stalled
                        && self.replan_room(&plan, &run.preset, &mut orchestrator)
                    {
                        replan_rounds += 1;
                        self.transport.notice(format!(
                            "Evidence may be incomplete ({gap}) - checking what is missing..."
                        ));
                        let gap = match guidance.take() {
                            Some(step) => format!("{gap}; reviewer next step: {step}"),
                            None => gap,
                        };
                        let added = self
                            .extend_plan(
                                &engine,
                                &mut plan,
                                &run,
                                &gap,
                                replan_rounds,
                                &mut orchestrator,
                                &allowed,
                                &mut rows,
                            )
                            .await?;
                        if added {
                            done_at_last_round = Some(
                                plan.steps
                                    .iter()
                                    .filter(|step| step.status == StepStatus::Done)
                                    .count(),
                            );
                            round_rows = rows.len();
                            self.transport.plan("continue", &plan);
                            continue;
                        }
                    }
                }

                // The model may also ask for more evidence itself.
                //
                // Unless the turn is out of calls. Then the answer is written
                // from the evidence without one, because a turn that did the
                // work and cannot afford to describe it should still say what
                // it did - and the alternative is an error page after an hour
                // of a CPU model's time.
                let answer_leading = !answer_text.is_empty();
                let answer = if let Some(spent) = meter.exhausted() {
                    self.transport.notice(format!(
                        "Stopped before the answer call: {} is spent. Reporting what the plan \
                         produced, and leaving the run resumable.",
                        spent.describe()
                    ));
                    stopped = Some(spent);
                    Ok((evidence_answer(&evidence), 0, None))
                } else {
                    let answer_budget = budget_for(
                        Purpose::Answer,
                        run.reasoning_effort,
                        MAX_TOKENS,
                    );
                    // The answer is bracketed as its own call, so its thought
                    // opens under the answer step and closes before the
                    // message is folded.
                    let _call = self.transport.start_call(
                        "answering",
                        Some(step.number),
                        &answer_budget,
                    );
                    self.answer(
                        &engine,
                        &run,
                        &plan,
                        step_index,
                        &evidence,
                        replan_rounds < max_rounds,
                        class,
                        &catalog,
                        &allowed,
                        // Which attempt at answering this is. A re-plan round
                        // is a second attempt, and the recitation says so.
                        replan_rounds + 1,
                        answer_leading,
                    )
                    .await
                };
                // Taken before the result is matched, so a call that failed
                // still keeps what it thought on the way to failing. The
                // thought is the only record of why it went wrong.
                if let Some(row) = thinking_row(&self.transport, Some(step.number)) {
                    rows.push(row);
                }
                let (text, used, asked) = match answer {
                    Ok(answer) => answer,
                    // A turn that already ran steps has something to report.
                    // Letting the last call's failure throw that away is how a
                    // ten-minute turn ended with a red error and no content, so
                    // the evidence is reported instead and the reason is said
                    // plainly rather than dressed up as a result.
                    Err(error)
                        if matches!(error, jynuu_core::LoaderError::InputContextExceeded(_)) =>
                    {
                        let reason = error.to_string();
                        self.transport.notice(format!(
                            "Stopped: the input did not fit the model's context window. {reason}. \
                             The run stays resumable."
                        ));
                        record_context_stop(&mut run, &engine, &reason);
                        context_stopped = Some(reason);
                        (evidence_answer(&evidence), 0, None)
                    }
                    Err(error) if !matches!(error, jynuu_core::LoaderError::Cancelled) => {
                        self.transport.notice(format!(
                            "The answer call failed ({error}); reporting what the plan produced."
                        ));
                        (evidence_answer(&evidence), 0, None)
                    }
                    Err(error) => return Err(error),
                };
                tokens += used;
                let was_asked = asked.is_some();
                if let Some(gap) = asked {
                    if replan_rounds < max_rounds && !stalled {
                        replan_rounds += 1;
                        let gap = match guidance.take() {
                            Some(step) => format!("{gap}; reviewer next step: {step}"),
                            None => gap,
                        };
                        let added = self
                            .extend_plan(
                                &engine,
                                &mut plan,
                                &run,
                                &gap,
                                replan_rounds,
                                &mut orchestrator,
                                &allowed,
                                &mut rows,
                            )
                            .await?;
                        if added {
                            done_at_last_round = Some(
                                plan.steps
                                    .iter()
                                    .filter(|step| step.status == StepStatus::Done)
                                    .count(),
                            );
                            round_rows = rows.len();
                            self.transport.plan("continue", &plan);
                            continue;
                        }
                    }
                }
                answer_text = if answer_leading && !was_asked && !text.is_empty() {
                    format!("\n\n---\n\n{text}")
                } else {
                    text
                };
                answered = true;
                plan.steps[step_index].status = StepStatus::Done;
                plan.steps[step_index].result =
                    Some(jynuu_core::json::clip(&answer_text, STEP_RESULT_STORE_CHARS));
                self.transport.plan_step(&plan);
                break;
            }

            // A tool step.
            //
            // The clock starts here, before the body is drafted and before any
            // repair: what a reader wants from a job's latency is the wait it
            // caused, not the time its one tool call took.
            let job_started = Instant::now();
            plan.steps[step_index].status = StepStatus::Running;
            self.transport.plan_step(&plan);
            self.transport
                .phase_at("executing", Some(&format!("step {}", step.number)), Some(step.number));
            self.transport.status(&format!(
                "> Step {}/{}",
                step.number,
                plan.steps.len()
            ));

            // An edit planned ahead of the work ("fix whatever step 8
            // reported") carries an `old_string` the planner guessed before
            // the file existed or changed. Check it against the file before
            // drafting the replacement: a mismatch is repaired here with the
            // file in view, instead of failing after the draft was paid for.
            match self.prepare_edit(&engine, &mut plan, step_index, &run, &mut rows).await {
                Ok(()) => {}
                Err(error) if matches!(error, jynuu_core::LoaderError::Cancelled) => {
                    return Err(error)
                }
                Err(error) => self.transport.notice(format!(
                    "Could not repair the edit in step {}: {error}",
                    step.number
                )),
            }
            let step = plan.steps[step_index].clone();

            // The loop guard, before the call and not after it. A call that has
            // failed three times has had the environment's answer twice; asking
            // a third time costs the same as the first two and cannot learn
            // anything new. Refusing here is the difference between a bound and
            // a report of a bound that was exceeded.
            let signature = step
                .tool
                .as_deref()
                .map(|tool| call_signature(tool, &step.parameters))
                .unwrap_or_default();
            if let Some(tool) = step.tool.as_deref() {
                let attempts = orchestrator.attempts(tool, &step.parameters);
                match guard.before_call(&signature, attempts) {
                    crate::loopguard::Verdict::Allow => {}
                    // The sentence is kept with the turn as well as sent to the
                    // window: a reloaded turn that shows the same red row with
                    // no explanation is the one thing the advice exists to
                    // prevent.
                    crate::loopguard::Verdict::Advise(note) => {
                        self.transport.notice(note.clone());
                        rows.push(notice_row(&note));
                    }
                    crate::loopguard::Verdict::Refuse(reason) => {
                        let refusal = format!("Refused step {}: {reason}", step.number);
                        self.transport.notice(refusal.clone());
                        rows.push(notice_row(&refusal));
                        plan.steps[step_index].status = StepStatus::Failed;
                        plan.steps[step_index].error = Some(reason);
                        plan.steps[step_index].attempts = attempts.max(1);
                        self.transport.plan_step(&plan);
                        step_index += 1;
                        continue;
                    }
                }
                // The same successful call with nothing changed in between is
                // a cycle, not progress: the third ask runs with one sentence,
                // the fourth is refused before it runs.
                match guard.repeat_verdict(&signature) {
                    crate::loopguard::Verdict::Allow => {}
                    crate::loopguard::Verdict::Advise(note) => {
                        self.transport.notice(note.clone());
                        rows.push(notice_row(&note));
                    }
                    crate::loopguard::Verdict::Refuse(reason) => {
                        let refusal = format!("Refused step {}: {reason}", step.number);
                        self.transport.notice(refusal.clone());
                        rows.push(notice_row(&refusal));
                        plan.steps[step_index].status = StepStatus::Failed;
                        plan.steps[step_index].error = Some(reason);
                        plan.steps[step_index].attempts = attempts.max(1);
                        self.transport.plan_step(&plan);
                        step_index += 1;
                        continue;
                    }
                }
            }

            // A body the plan could not carry is written here, with the user's
            // own words in front of the model. The parameters change, so the
            // call announced below is the call that will actually run.
            match self
                .draft_step(&engine, &mut plan, step_index, &run, &mut drafts, &mut epoch, &mut rows, &artifacts)
                .await
            {
                Ok(_) => {}
                Err(error) if matches!(error, jynuu_core::LoaderError::Cancelled) => {
                    return Err(error)
                }
                // A draft that failed (the output ceiling cut the body off,
                // the engine errored) fails the step with that reason instead
                // of running the tool without its body and reporting
                // "write requires a content argument" as if the plan were at fault.
                Err(error) => {
                    let reason = format!("Could not write the file body: {error}");
                    self.transport.notice(format!("Step {}: {reason}", step.number));
                    rows.push(notice_row(&reason));
                    plan.steps[step_index].status = StepStatus::Failed;
                    plan.steps[step_index].error = Some(reason);
                    plan.steps[step_index].attempts = 0;
                    self.transport.plan_step(&plan);
                    guard.after_step(step.tool.as_deref(), false);
                    step_index += 1;
                    continue;
                }
            }
            let step = plan.steps[step_index].clone();

            // A parameter may name an earlier step's result. It is resolved
            // here, so the call announced below is the call that will actually
            // run, and the check derived from it is derived from the arguments
            // that ran. A reference that cannot be resolved fails the step: no
            // call, and no rewrite, because a rewrite cannot invent the data.
            let (mut executed, bound) = match crate::bindings::resolve_step_with(&plan, step_index, &results, &truncated_steps) {
                Ok(None) => (step.clone(), false),
                Ok(Some(resolved)) => (resolved, true),
                Err(reason) => {
                    plan.steps[step_index].status = StepStatus::Failed;
                    plan.steps[step_index].error = Some(reason.clone());
                    plan.steps[step_index].attempts = 0;
                    self.transport
                        .notice(format!("Step {} could not run: {reason}", step.number));
                    rows.push(notice_row(&reason));
                    self.transport.plan_step(&plan);
                    guard.after_step(step.tool.as_deref(), false);
                    step_index += 1;
                    continue;
                }
            };

            // The scope gate, before anything runs, and after the bindings are
            // resolved: the path that matters is the one the call will actually
            // touch. A fan-out resolved its items from the request, and a
            // planner-written plan declares the paths its own batch named; a
            // step reaching outside that is refused here rather than discovered
            // in the report afterwards.
            if let Some(violation) =
                crate::report::scope_violation(&plan.scope, &executed.parameters, &run.workspace)
            {
                self.transport.notice(format!("Refused step {}: {violation}", step.number));
                rows.push(notice_row(&format!("Refused step {}: {violation}", step.number)));
                plan.steps[step_index].status = StepStatus::Failed;
                plan.steps[step_index].error = Some(violation);
                self.transport.plan_step(&plan);
                guard.after_step(step.tool.as_deref(), false);
                step_index += 1;
                continue;
            }

            // The call itself is persisted, not just its result. A reloaded
            // turn used to show what each step found and never what it asked
            // for, so the process the reader could see live was gone the moment
            // the page was refreshed. `already_ran` is asked first because a
            // call the orchestrator skips announces nothing.
            if let Some(tool) = executed.tool.as_deref().filter(|tool| !tool.trim().is_empty()) {
                if !orchestrator.already_ran(tool, &executed.parameters) {
                    rows.push(ActivityRow {
                        kind: "tool_call".into(),
                        content: describe_call(tool, &executed.parameters),
                        tool_name: Some(tool.to_string()),
                        success: None,
                        step_number: Some(step.number),
                        document: None,
                    });
                }
            }

            let mut outcome = orchestrator.execute(&executed, &self.cancel).await;
            rows.push(ActivityRow {
                kind: "tool_result".into(),
                content: outcome.summary.clone(),
                tool_name: step.tool.clone(),
                success: Some(outcome.success),
                step_number: Some(step.number),
                document: outcome.document.clone(),
            });
            let mut attempts = 1u32;

            // The retry ladder: a rewrite that can see the error, then one more
            // run, up to `RETRIES_PER_JOB` attempts. Re-running the identical
            // call - which is what this used to do - fails identically, and the
            // reader watched the same red row twice.
            //
            // Each rung differs from the one before it in what the model is
            // told, not in how hard it is asked to think: the error text is the
            // only thing that says what was wrong, and a schema already fixes
            // the shape. The second rewrite is asked at a lower temperature
            // because a rewrite that came back identical to the call it was
            // replacing is the one failure a schema cannot prevent.
            while !outcome.success && !self.cancel.is_cancelled() && attempts < RETRIES_PER_JOB {
                let (Some(tool_name), Some(error)) = (step.tool.clone(), outcome.error.clone())
                else {
                    break;
                };
                // A rewrite is a `MAX_TOKENS_REPAIR` call. It must never be the
                // thing that writes a file body: 800 tokens produces a truncated
                // file that looks like a success, which is worse than the
                // failure it replaced. When the drafted parameter is the missing
                // one, the draft is the only path that can fix it, and it
                // already had its turn.
                let body_missing = self
                    .registry
                    .get(&tool_name)
                    .and_then(|tool| tool.drafted_parameter())
                    .map(|key| {
                        plan.steps[step_index]
                            .parameters
                            .get(key)
                            .and_then(Value::as_str)
                            .map(|value| value.trim().is_empty())
                            .unwrap_or(true)
                    })
                    .unwrap_or(false);
                let Some(tool) = self.registry.get(&tool_name) else {
                    break;
                };
                if !repairable(&error)
                    || body_missing
                    // A bound step's arguments are data, not a guess: there is
                    // nothing for a rewrite to invent, and a rewrite would
                    // spend a model call to produce the same failure.
                    || bound
                    || post_failure_repairs >= MAX_STEP_PARAMETER_REPAIRS
                {
                    break;
                }
                let before = call_signature(&tool_name, &plan.steps[step_index].parameters);
                post_failure_repairs += 1;
                // `attempts` counts executions, so it moves only when a call
                // actually runs. A rewrite that comes back identical is not an
                // attempt: it is the same call, and the reader is told so.
                let next_attempt = attempts + 1;
                self.transport.notice(format!(
                    "{tool_name} failed ({error}); rewriting the call, attempt {next_attempt} of \
                     {RETRIES_PER_JOB}."
                ));
                let schema =
                    planner::parameters_schema(&tool.schema(), tool.drafted_parameter());
                let repair_budget =
                    budget_for(Purpose::Repair, run.reasoning_effort, MAX_TOKENS);
                let repair_call = self.transport.start_call(
                    "repairing",
                    Some(step.number),
                    &repair_budget,
                );
                // A rewrite of an edit has to copy `oldString` from the file
                // itself: the planner never saw the file, and a rewrite that
                // cannot see it guesses the same way twice.
                let context = if tool_name == "edit" {
                    let anchor = plan.steps[step_index]
                        .parameters
                        .get("oldString")
                        .and_then(Value::as_str)
                        .map(str::to_string);
                    plan.steps[step_index]
                        .parameters
                        .get("path")
                        .and_then(Value::as_str)
                        .and_then(|path| {
                            crate::tools::sandbox::resolve_workspace(&run.workspace, path).ok()
                        })
                        .and_then(|resolved| std::fs::read_to_string(resolved).ok())
                        .map(|text| {
                            crate::context::pack::excerpt_around(
                                &text,
                                anchor.as_deref(),
                                DRAFT_CONTEXT_CHARS,
                            )
                        })
                } else {
                    None
                };
                let rewritten = planner::repair_after_failure(
                    engine.clone(),
                    Some(&self.transport),
                    &plan.steps[step_index],
                    &schema,
                    &error,
                    context.as_deref(),
                    // A second rewrite is asked colder: the first one produced
                    // the call that just failed, and asking the same question
                    // the same way is how a ladder becomes a loop.
                    attempts,
                    run.reasoning_effort,
                    &self.cancel,
                )
                .await;
                drop(repair_call);
                if let Some(row) = thinking_row(&self.transport, Some(step.number)) {
                    rows.push(row);
                }
                match rewritten {
                    Ok(Some(parameters)) => {
                        plan.steps[step_index].parameters = parameters;
                        let after =
                            call_signature(&tool_name, &plan.steps[step_index].parameters);
                        if after == before {
                            self.transport.notice(
                                "The rewritten call was the same call; not running it twice."
                                    .to_string(),
                            );
                            break;
                        }
                        attempts = next_attempt;
                        outcome = orchestrator
                            .execute(&plan.steps[step_index], &self.cancel)
                            .await;
                        rows.push(ActivityRow {
                            kind: "tool_result".into(),
                            content: outcome.summary.clone(),
                            tool_name: step.tool.clone(),
                            success: Some(outcome.success),
                            step_number: Some(step.number),
                            document: outcome.document.clone(),
                        });
                    }
                    Ok(None) => break,
                    Err(error) if matches!(error, jynuu_core::LoaderError::Cancelled) => {
                        return Err(error)
                    }
                    Err(error) => {
                        self.transport.notice(format!(
                            "Could not rewrite the call for step {}: {error}",
                            step.number
                        ));
                        break;
                    }
                }
            }
            plan.steps[step_index].attempts = attempts;

            if let Some(changed) = &outcome.changed {
                rows.push(ActivityRow {
                    kind: "change".into(),
                    content: format!("{} (+{} -{})", changed.path, changed.added, changed.removed),
                    tool_name: step.tool.clone(),
                    success: Some(true),
                    step_number: Some(step.number),
                    document: None,
                });
            }

            if outcome.success {
                // A tool that returned `Ok` has claimed the work, and a claim
                // is not a result. The acceptance check derived from the call
                // is probed against the environment before the status moves,
                // and a probe that fails makes the step a failure whatever the
                // tool said.
                //
                // The check is derived from the arguments that ran - resolved
                // bindings and all - so its verdict is written back onto the
                // plan step the report reads.
                let verified = crate::acceptance::apply(&mut executed, &run.workspace);
                plan.steps[step_index].acceptance = executed.acceptance.clone();
                plan.steps[step_index].verification = executed.verification.clone();
                plan.steps[step_index].evidence = executed.evidence.clone();
                if let Some(error) = executed.error.clone() {
                    plan.steps[step_index].error = Some(error);
                }
                if verified {
                    plan.steps[step_index].status = StepStatus::Done;
                } else {
                    let reason = plan.steps[step_index]
                        .error
                        .clone()
                        .unwrap_or_else(|| "the check did not pass".to_string());
                    self.transport.notice(format!(
                        "Step {} reported success but the check failed: {reason}",
                        step.number
                    ));
                    plan.steps[step_index].status = StepStatus::Failed;
                }
                // Capture the permitted useful part of the result before the
                // plan cut (8,000 chars) and, when the producer kept its
                // untruncated stream, before that producer cut too.
                let stream_text = outcome.full.as_deref().unwrap_or(&outcome.content);
                let producer_clipped = outcome.full.is_some();
                if stream_text.chars().count() > STEP_RESULT_STORE_CHARS || producer_clipped {
                    if let Some(reference) = capture_step(
                        &run,
                        &step,
                        &executed,
                        attempts,
                        stream_text,
                        producer_clipped,
                        false,
                        None,
                    ) {
                        artifacts.insert(step.number, reference);
                    }
                    if producer_clipped {
                        // The full stream is clipped, so the map below holds a
                        // prefix: an exact binding must refuse it rather than
                        // substitute a cut value.
                        truncated_steps.insert(step.number);
                    }
                }
                // The plan is broadcast and persisted; the evidence builder
                // only ever reads a slice of this, so a multi-megabyte read is
                // not worth carrying three more times.
                plan.steps[step_index].result =
                    Some(jynuu_core::json::clip(&outcome.content, STEP_RESULT_STORE_CHARS));
                // The whole output, for a later step that binds to this one.
                results.insert(step.number, outcome.content.clone());
            } else {
                plan.steps[step_index].status = StepStatus::Failed;
                plan.steps[step_index].error = outcome.error.clone();
                if let Some(error) = outcome
                    .error
                    .as_deref()
                    .filter(|text| text.chars().count() > STEP_RESULT_STORE_CHARS)
                {
                    if let Some(reference) = capture_step(
                        &run,
                        &step,
                        &executed,
                        attempts,
                        error,
                        false,
                        true,
                        Some(error),
                    ) {
                        artifacts.insert(step.number, reference);
                    }
                }
            }
            self.transport.plan_step(&plan);

            // The guard sees the environment's answer, not the tool's claim:
            // a step is a success only when it reached `Done`.
            let settled = plan.steps[step_index].status == StepStatus::Done;
            let executed_signature = executed
                .tool
                .as_deref()
                .map(|tool| call_signature(tool, &executed.parameters))
                .unwrap_or_default();
            guard.after_call(
                executed.tool.as_deref(),
                Some(&executed.parameters),
                &executed_signature,
                settled,
            );
            if let Some(nudge) = guard.look_only_nudge() {
                self.transport.notice(nudge.clone());
                rows.push(notice_row(&nudge));
            }

            // A check that passed is a fact about a file. A later write that
            // breaks it is a regression rather than progress, and enough of
            // them in a row is a run making the workspace worse - so the paths
            // go back to a state that passes, from the backups every write
            // already keeps. Only a call with a derived check can move the
            // workspace in a way this can see, and a *failed* call counts: the
            // file may have changed without anything confirming it was wanted.
            let writes = executed
                .tool
                .as_deref()
                .map(|tool| crate::acceptance::derive(tool, &executed.parameters).is_some())
                .unwrap_or(false);
            rollback.record(&executed, &run.workspace);
            if writes {
                if let Some(trigger) = rollback.after_job(&run.workspace) {
                    if self.registry.get("restore_file").is_none() {
                        // A preset that blocks writes blocks the undo too: a
                        // read-only run cannot have made the mess it is in.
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

            // The job is committed the moment its status settles, so a kill
            // between two steps costs at most the one that was running - and
            // that one is idempotent, so a resume simply runs it again.
            let finished = plan.steps[step_index].clone();
            commit_run(
                &mut run,
                &plan,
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

            // Narrate the finished step. Bounded, and never for the answer step
            // (that text is the reply).
            if outcome.success {
                if let Some(note) = Self::local_note(&plan.steps[step_index], &outcome.summary) {
                    self.transport.note(step.number, note.clone());
                    rows.push(ActivityRow {
                        kind: "note".into(),
                        content: note,
                        tool_name: None,
                        success: None,
                        step_number: Some(step.number),
                        document: None,
                    });
                }
            }

            // A task that just finished gets its own clean report while the
            // run keeps going, instead of leaving the reader to wait for the
            // final answer to mention it. It is a model call like the final
            // answer, and it is only made when a call is left for work.
            if let Some(branch) = Self::completed_branch(&plan, step.number) {
                // One task is reported by the final answer itself; a multi-task
                // request gets a report as each task finishes, while the run is
                // still going.
                let multi_task = plan.roots().len() > 1;
                if multi_task && reported_branches.insert(branch) && meter.work_room() > 0 {
                    let leading = !answer_text.is_empty();
                    if let Some((report, used)) = self
                        .report_task(&engine, &plan, branch, &run, leading, &artifacts)
                        .await?
                    {
                        answer_text.push_str(&report);
                        tokens += used;
                    }
                    if let Some(row) = thinking_row(&self.transport, Some(branch)) {
                        rows.push(row);
                    }
                }
            }

            step_index += 1;
        }

        if !answered {
            // The loop ended before the answer step ran - a ceiling stopped it,
            // or the plan had no answer step left. The one call kept back for
            // the answer is spent here so the reply is the model's own clean
            // report rather than a dump of raw evidence. Only when that call
            // cannot run does the evidence fallback speak.
            let evidence = collect_evidence_with(
                &plan,
                plan.steps.len(),
                &run.workspace,
                &mut epoch,
                None,
                &artifacts,
            );
            let leading = !answer_text.is_empty();
            let answer_step = plan
                .steps
                .iter()
                .find(|step| step.is_answer() && step.status != StepStatus::Superseded)
                .map(|step| step.number);
            let mut wrote = None;
            // Safe boundary before the reserved answer call: a request queued
            // during the last step runs here, before the answer is generated.
            self.transport.boundary(engine.clone(), meter.work_room()).await;
            if !self.cancel.is_cancelled() && meter.exhausted().is_none() {
                if let Some(number) = answer_step {
                    let budget = budget_for(Purpose::Answer, run.reasoning_effort, MAX_TOKENS);
                    let _call = self.transport.start_call("answering", Some(number), &budget);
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
                            replan_rounds + 1,
                            leading,
                        )
                        .await
                    {
                        Ok((text, used, _)) => {
                            tokens += used;
                            if let Some(row) = thinking_row(&self.transport, Some(number)) {
                                rows.push(row);
                            }
                            if !text.trim().is_empty() {
                                wrote = Some(if leading {
                                    format!("\n\n---\n\n{text}")
                                } else {
                                    text
                                });
                            }
                        }
                        Err(error) if matches!(error, jynuu_core::LoaderError::Cancelled) => {
                            return Err(error)
                        }
                        Err(error) => {
                            self.transport.notice(format!(
                                "The answer call failed ({error}); reporting what the plan produced."
                            ));
                        }
                    }
                }
            }
            answer_text = match wrote {
                Some(text) => {
                    answer_text.push_str(&text);
                    answer_text
                }
                None => {
                    let fallback = evidence_answer(&evidence);
                    let prefix = if leading { "\n\n---\n\n" } else { "" };
                    self.transport.token(format!("{prefix}{fallback}"));
                    format!("{answer_text}{prefix}{fallback}")
                }
            };
        }

        answer_text = self.guard_undone_write(&plan, answer_text);

        // A task's status is the state of the steps under it, settled before
        // anything reads it. Left pending, every finished run with a task tree
        // reported itself incomplete - the one thing a report may not do.
        crate::branch::close(&mut plan);

        // The counted outcome, built from the steps and not from the model's
        // sentence about them. It is appended to the reply because a report the
        // reader has to find in the timeline is a report nobody reads, and it
        // is emitted as a notice too so the timeline and the reply agree.
        let mut report = crate::report::render(&plan);
        // A deliverable the plan named and never produced is a failed run, not
        // an honest answer about a file nobody said was owed. This is the h1
        // case: the turn read 25 files, wrote nothing, and said so.
        let missing = crate::report::missing_deliverables(&plan, &run.workspace, began);
        if !missing.is_empty() {
            report.push_str(&format!("\nNot produced: {}", missing.join("; ")));
        }
        // The request, item by item: what this turn owed and did not do. Built
        // from the plan and the environment, never from the answer's sentence
        // about them, so "all done" cannot outrun the state.
        let contract =
            crate::contract::Contract::from_plan(&run.message, &plan, &run.workspace, began);
        report.push_str(&contract.render());

        // Verification, level by level. L1 is what the acceptance probe already
        // read; L2 reads the file the call named; L3 opens it again as its own
        // format; L4 puts each requirement against those findings. No model
        // call is made, and only the files this turn touched are read - a
        // failed level is narrated so the timeline shows it.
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
        // A stop is part of the outcome. Without this line the reply reads as a
        // finished job with a few odd gaps, and the reader has no way to know
        // that saying "continue" would pick the work up where it stopped.
        if let Some(spent) = stopped {
            report.push_str(&format!(
                "\nStopped at: {} ({} model call(s) made, {:.0} min elapsed). The rest is still \
                 to do and the run can be resumed.",
                spent.describe(),
                meter.calls(),
                meter.elapsed().as_secs_f64() / 60.0
            ));
        } else if let Some(reason) = context_stopped.as_deref() {
            report.push_str(&format!(
                "\nStopped at: the input did not fit the context window ({reason}) ({} model \
                 call(s) made, {:.0} min elapsed). The rest is still to do and the run can be \
                 resumed.",
                meter.calls(),
                meter.elapsed().as_secs_f64() / 60.0
            ));
        }
        // The counted report stays in the run result and run state; the
        // reader sees the model's answer, not a raw dump appended to it.
        // The run is over when the report is written, and the status is what
        // the steps say: a run that lost a step is a failed run even when it
        // answered, because the answer is not the outcome.
        // A requirement the turn left unfinished is a failed run - unless the
        // turn stopped at a ceiling, because that is not a decision about the
        // work and the run is offered to a resume instead.
        // A failed check at any level is a failed run. An unverified level is
        // not: the report says INCOMPLETE and the counts say what was not read,
        // and turning a missing check into a failure would be the same error as
        // turning it into a pass.
        let was_stopped = stopped.is_some() || context_stopped.is_some();
        let failed = plan.steps.iter().any(|step| step.status == StepStatus::Failed)
            || (!missing.is_empty() && context_stopped.is_none())
            || (!was_stopped && contract.blocks_completion())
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
            } else if was_stopped {
                // Not failed - nothing went wrong - and not done, because the
                // work is not. This is the status a resume looks for.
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
            paused: was_stopped,
            epoch_breaks: epoch.moves,
            rollbacks,
        })
    }

    // -----------------------------------------------------------------------
    // Answer
    // -----------------------------------------------------------------------

    pub(crate) async fn answer(
        &self,
        engine: &Arc<dyn InferenceEngine>,
        run: &AgentRun,
        plan: &Plan,
        answer_index: usize,
        evidence: &str,
        can_replan: bool,
        class: TurnClass,
        catalog: &str,
        tools: &[String],
        attempt: u32,
        leading: bool,
    ) -> Result<(String, usize, Option<String>)> {
        let request =
            self.answer_request(run, plan, evidence, can_replan, class, catalog, tools, attempt);

        // Collect the streamed text as it goes, so the reply is the model's own
        // words rather than a second call's paraphrase. The gate holds back the
        // first few characters: a rescue marker must not type itself into the
        // chat bubble, and nothing can tell a marker from a real sentence until
        // enough of it has arrived.
        let gate = std::sync::Mutex::new(StreamGate::default());
        let collected = std::sync::Mutex::new(String::new());
        let separated = std::sync::Mutex::new(false);
        let transport = self.transport.clone();
        let sink = |chunk: jynuu_llm::StreamChunk| match chunk {
            jynuu_llm::StreamChunk::Token(token) => {
                let mut gate = gate.lock().unwrap_or_else(|p| p.into_inner());
                if let Some(visible) = gate.push(&token) {
                    if leading {
                        let mut separated = separated.lock().unwrap_or_else(|p| p.into_inner());
                        if !*separated {
                            *separated = true;
                            transport.token("\n\n---\n\n");
                        }
                    }
                    collected
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .push_str(&visible);
                    transport.token(visible);
                }
            }
            jynuu_llm::StreamChunk::Reasoning(content) => transport.reasoning(content),
        };
        let stats = engine.chat_stream(request, &sink, &self.cancel).await?;
        if let Some(visible) = gate.into_inner().unwrap_or_else(|p| p.into_inner()).finish() {
            if leading {
                let mut separated = separated.lock().unwrap_or_else(|p| p.into_inner());
                if !*separated {
                    *separated = true;
                    transport.token("\n\n---\n\n");
                }
            }
            collected
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push_str(&visible);
            self.transport.token(visible);
        }
        let raw = collected.into_inner().unwrap_or_else(|p| p.into_inner());
        let cleaned = jynuu_core::token_cleaner::clean("qwen4exp", &raw);
        let (text, asked) = split_need_more(&cleaned);
        let _ = answer_index;
        Ok((text, stats.tokens, asked))
    }

    /// Write the progress report for one finished task.
    ///
    /// A branch's draft plans an answer step for the task and `branch::graft`
    /// drops it, so without this the reader hears nothing when a task finishes
    /// and only a final answer at the end. The report streams into the reply
    /// as its own markdown section, in plain language, and is kept in the
    /// turn's text so the stored message carries it too.
    async fn report_task(
        &self,
        engine: &Arc<dyn InferenceEngine>,
        plan: &Plan,
        branch: usize,
        run: &AgentRun,
        leading: bool,
        artifacts: &std::collections::HashMap<usize, crate::context::artifact::ArtifactRef>,
    ) -> Result<Option<(String, usize)>> {
        let Some(node) = plan.steps.iter().find(|step| step.number == branch) else {
            return Ok(None);
        };
        let scope = crate::context::Scope {
            node: Some(branch),
            depends: Vec::new(),
            references: Vec::new(),
        };
        let observations = crate::context::observations_in_scope_with_artifacts(
            plan,
            plan.steps.len(),
            &run.workspace,
            &scope,
            artifacts,
        );
        let evidence = crate::context::evidence_page(&observations);
        let digest = crate::branch::digest(plan, branch);
        let budget = budget_for(Purpose::Answer, run.reasoning_effort, MAX_TOKENS_REPAIR);
        let request = budget
            .apply(ChatRequest::new(
                Purpose::Answer,
                vec![
                    ChatMessage::system(
                        "You are reporting progress to the user right after one task of their \
                         request finished. Write a short, clean update in markdown in the user's \
                         language: what this task accomplished, which files were created or \
                         changed and what they now contain, and anything that failed or was \
                         left undone. Use plain sentences a non-technical reader can follow. Do \
                         not paste raw terminal output, JSON, logs or tool names; turn the \
                         results into a clear report. Do not describe your reasoning.",
                    ),
                    ChatMessage::user(format!(
                        "The user's request:\n{}\n\nThe task that just finished:\n{}\n\n\
                         Outcome: {}\n\nWhat happened during this task:\n{}\n\n\
                         Write the progress report for this task now.",
                        run.message,
                        node.description,
                        digest,
                        if evidence.trim().is_empty() {
                            "(no tool returned anything)"
                        } else {
                            evidence.as_str()
                        },
                    )),
                ],
            ))
            .with_cancel(&self.cancel);
        let _call = self.transport.start_call("reporting", Some(branch), &budget);
        let heading = if leading {
            format!("\n\n### {}\n\n", jynuu_core::json::clip(node.description.trim(), 90))
        } else {
            format!("### {}\n\n", jynuu_core::json::clip(node.description.trim(), 90))
        };
        let collected = std::sync::Mutex::new(String::new());
        let started = std::sync::Mutex::new(false);
        let transport = self.transport.clone();
        let sink = |chunk: jynuu_llm::StreamChunk| match chunk {
            jynuu_llm::StreamChunk::Reasoning(content) => transport.reasoning(content),
            jynuu_llm::StreamChunk::Token(token) => {
                let mut started = started.lock().unwrap_or_else(|p| p.into_inner());
                if !*started {
                    *started = true;
                    transport.token(heading.clone());
                    collected
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .push_str(&heading);
                }
                transport.token(token.clone());
                collected
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .push_str(&token);
            }
        };
        let stats = engine.chat_stream(request, &sink, &self.cancel).await?;
        drop(_call);
        let text = collected.into_inner().unwrap_or_else(|p| p.into_inner());
        if text.trim().is_empty() {
            return Ok(None);
        }
        // A trailing blank line keeps the next task's report or the final
        // answer from running straight into this one in the reply.
        self.transport.token("\n\n");
        let mut report = text;
        report.push_str("\n\n");
        Ok(Some((report, stats.tokens)))
    }

    /// The answer request: the system prompt, then the stored conversation,
    /// then the request and its evidence.
    ///
    /// Same order rule as `planner::plan_messages`: the Jinja chat template
    /// rejects a system message that is not first, and putting it after the
    /// history failed every second turn of a session.
    fn answer_request(
        &self,
        run: &AgentRun,
        plan: &Plan,
        evidence: &str,
        can_replan: bool,
        class: TurnClass,
        catalog: &str,
        tools: &[String],
        attempt: u32,
    ) -> ChatRequest {
        let mut messages = Vec::with_capacity(run.history.len() + 2);
        // The same preamble the plan call sent, byte for byte. That is what
        // lets the engine keep the KV it built while planning and read only the
        // answer's own instruction - the difference between a turn that starts
        // answering in a second and one that spends eighteen of them reading a
        // tool catalog it has already read.
        messages.push(ChatMessage::system(planner::preamble(
            &run.preset,
            // A direct turn uses no tool, so it is not handed the menu: 34
            // tool descriptions to answer "hi" is three thousand tokens of
            // prefill for nothing. Its system prompt is rendered with no tools
            // for the same reason.
            if class == TurnClass::Direct { "" } else { catalog },
            run.system_prompt.as_deref(),
            if class == TurnClass::Direct { &[] } else { tools },
            &self.engine.info().profile,
        )));
        messages.extend(run.history.iter().cloned());
        // A direct turn has no evidence and no plan, so asking it to answer
        // "from the evidence the plan produced" would invite it to report that
        // the evidence is missing. It is asked for the answer instead.
        if class == TurnClass::Direct {
            messages.push(ChatMessage::user(format!(
                "{}\n\nRequest:\n{}",
                self.answer_system(run, can_replan, class),
                run.message
            )));
        } else {
            // The answer step's own sentence is what the planner said the
            // answer has to cover. Dropping it is how a plan that listed three
            // deliverables was answered against the goal alone.
            let must_cover = plan
                .steps
                .iter()
                .find(|step| step.is_answer() && step.status != StepStatus::Superseded)
                .map(|step| step.description.trim().to_string())
                .filter(|description| !description.is_empty())
                .unwrap_or_else(|| "the request".to_string());
            // The user turn is built as layers B, C and D, in that order: the
            // request and the goal, then the evidence, then what this call is
            // for. B is first because it is the same text from one call of the
            // turn to the next, which is what makes it a cache prefix; the
            // evidence below it is the part that changes.
            let done = plan
                .steps
                .iter()
                .filter(|step| !step.is_answer() && step.status == StepStatus::Done)
                .count();
            let failed = plan
                .steps
                .iter()
                .filter(|step| step.status == StepStatus::Failed)
                .count();
            let total = plan.steps.iter().filter(|step| !step.is_answer()).count();
            let state = format!(
                "{}\n\nRequest:\n{}\n\nGoal:\n{}",
                self.answer_system(run, can_replan, class),
                run.message,
                plan.goal
            );
            let observations = format!(
                "TOOL EVIDENCE\n{}",
                if evidence.trim().is_empty() {
                    "(no tool returned anything)"
                } else {
                    evidence
                }
            );
            // The recitation is the last thing the call reads, and it is not
            // stored anywhere: a copy of the goal in the history is a second
            // copy that can disagree with the plan it was written from.
            let notices = format!(
                "This answer must cover:\n{must_cover}\n\nWrite the answer now.\n\n{}",
                crate::context::recitation(&plan.goal, done, total, failed, attempt)
            );
            messages.push(ChatMessage::user(
                crate::context::Layers {
                    state: &state,
                    observations: &observations,
                    notices: &notices,
                }
                .render(),
            ));
        }
        let budget = budget_for(Purpose::Answer, run.reasoning_effort, run.max_tokens);
        let mut request = budget.apply(ChatRequest::new(Purpose::Answer, messages));
        if let Some(temperature) = run.temperature {
            request.sampling.temperature = temperature;
        }
        request
    }

    /// What this call is for, as the first thing its own turn says.
    ///
    /// It used to be the system prompt, with the persona in front of it. The
    /// persona moved to the shared preamble (see `planner::preamble`), so what
    /// is left is the instruction that differs between the plan call and this
    /// one - which is exactly what belongs in the turn, not in the prompt the
    /// two calls have in common.
    fn answer_system(&self, run: &AgentRun, can_replan: bool, class: TurnClass) -> String {
        let _ = run;
        if class == TurnClass::Direct {
            return "Answer the request directly. No tool can serve it, so do not describe \
                    a plan, do not ask for files, and do not mention evidence. Answer in as few \
                    sentences as the request allows, and do not describe your reasoning."
                .to_string();
        }
        let replan = if can_replan {
            "\nIf the evidence above cannot answer the request, do not guess and do not say what \
             you would need. Reply with exactly one line:\n\
             NEED_MORE_EVIDENCE: {\"reason\": \"what is missing\", \"tool\": \"tool_name\", \
             \"parameters\": {...}}\n"
        } else {
            ""
        };
        format!(
            "You are writing the final report to the user after carrying out their request. \
             Use only what the evidence says. Write clean, well-structured prose in the user's \
             language: start with a short summary of what was accomplished, then say which \
             files were created or changed and what they now contain, then anything that \
             failed or is still missing. Never claim you created, wrote or changed a file \
             unless a step did that. A step marked FAILED did not happen: say what it was and \
             why in one sentence, and never report it as done. Do not paste raw terminal \
             output, JSON, logs or tool names into the reply; translate the results into plain \
             language a non-technical reader can follow. Do not describe the plan's step \
             numbers or your reasoning.{replan}"
        )
    }

    // -----------------------------------------------------------------------
    // Step notes
    // -----------------------------------------------------------------------

/// The branch a step just finished, when every work step under that branch is
/// terminal. `None` for a step outside a task, a branch node itself, or a task
/// that still has steps to run.
    fn completed_branch(plan: &Plan, step_number: usize) -> Option<usize> {
    let root = plan.root_of(step_number)?;
    if root == step_number {
        return None;
    }
    let node = plan.steps.iter().find(|step| step.number == root)?;
    if !node.is_branch() {
        return None;
    }
    let children: Vec<&PlanStep> = plan
        .subtree(root)
        .into_iter()
        .filter(|step| !step.is_branch() && !step.is_answer())
        .collect();
    if children.is_empty() {
        return None;
    }
    children
        .iter()
        .all(|step| {
            matches!(
                step.status,
                StepStatus::Done | StepStatus::Failed | StepStatus::Skipped | StepStatus::Superseded
            )
        })
        .then_some(root)
}

/// Narrate a finished step, without asking the model.
///
/// This used to be a model call with a 44-token budget. At any effort above
/// `off` the model spent those 44 tokens thinking and returned nothing, so a
/// turn paid for up to twelve calls to produce notes that were usually absent -
/// and the tokens were gone either way.
///
/// The plan already says what the step was for and the tool already says what
/// it returned. Joining them is a formatting job, and a formatting job that
/// costs a model call is a bug.
pub(crate) fn local_note(step: &PlanStep, summary: &str) -> Option<String> {
    if std::env::var("JYNUU_AGENT_STEP_NOTES").ok().as_deref() == Some("0") {
        return None;
    }
    let description = step.description.trim();
    let summary = summary.trim();
    match (description.is_empty(), summary.is_empty()) {
        (true, true) => None,
        // The step's own sentence is the readable narration. Appending the
        // tool's raw summary put command lines like "Ran `where python ...` ->
        // C:\\..." in the transcript, which is terminal output, not a report.
        (false, _) => Some(description.to_string()),
        (true, false) => Some(jynuu_core::json::clip(summary, STEP_NOTE_RESULT_CHARS)),
    }
}

    // -----------------------------------------------------------------------
    // Drafting
    // -----------------------------------------------------------------------

    /// Check an `edit` step's `oldString` against the file on disk.
    ///
    /// The planner cannot read a file's text, so a plan written ahead of the
    /// work ("fix whatever step 8 reported") carries an `oldString` guessed
    /// from the step's sentence. The edit then fails with "`oldString` was
    /// not found", and the rewrite ladder could not fix it because it never
    /// saw the file. When the text does not occur - or occurs more than once
    /// without `replaceAll` - the call is rebuilt once with the file's own
    /// text in front of the model, and only the rebuilt call is announced and
    /// run.
    pub(crate) async fn prepare_edit(
        &self,
        engine: &Arc<dyn InferenceEngine>,
        plan: &mut Plan,
        index: usize,
        run: &AgentRun,
        rows: &mut Vec<ActivityRow>,
    ) -> Result<()> {
        let step = plan.steps[index].clone();
        if step.tool.as_deref() != Some("edit") {
            return Ok(());
        }
        // A parameter that names an earlier step's result is data, not a
        // guess: the binding resolver fills it in, and checking the reference
        // text against the file would only replace the reference.
        if crate::bindings::has_reference(&step.parameters) {
            return Ok(());
        }
        let Some(path) = step.parameters.get("path").and_then(Value::as_str) else {
            return Ok(());
        };
        let Ok(resolved) = crate::tools::sandbox::resolve_workspace(&run.workspace, path) else {
            return Ok(());
        };
        let Ok(text) = std::fs::read_to_string(&resolved) else {
            return Ok(());
        };
        let old = step
            .parameters
            .get("oldString")
            .and_then(Value::as_str)
            .unwrap_or("");
        let new = step
            .parameters
            .get("newString")
            .and_then(Value::as_str)
            .unwrap_or("");
        let replace_all = step
            .parameters
            .get("replaceAll")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        // Dry-run the same matcher the tool runs: an edit that only differs
        // by typographic variants or trailing whitespace applies as planned
        // and needs no repair call.
        let problem = match crate::tools::opencode::edit::edit_text(&text, old, new, replace_all) {
            Ok(_) => return Ok(()),
            Err(crate::tools::opencode::edit::EditError::NotFound { .. }) => {
                format!("the planned `oldString` does not occur in {path}")
            }
            Err(crate::tools::opencode::edit::EditError::Multiple { count }) => {
                format!("the planned `oldString` occurs {count} times in {path}")
            }
            Err(crate::tools::opencode::edit::EditError::EmptyOld) => {
                "the planned edit has no `oldString`".to_string()
            }
            Err(crate::tools::opencode::edit::EditError::Identical) => {
                format!("the planned edit in {path} has the same `oldString` and `newString`")
            }
            Err(crate::tools::opencode::edit::EditError::Unchanged { .. }) => {
                format!("the planned edit in {path} leaves the file unchanged")
            }
        };
        self.transport.notice(format!(
            "{problem}; asking for an edit copied from the file on disk."
        ));
        let Some(tool) = self.registry.get("edit") else {
            return Ok(());
        };
        let schema = tool.schema();
        let budget = planner::repair_edit_budget(run.reasoning_effort);
        let _call = self.transport.start_call("repairing", Some(step.number), &budget);
        let repaired = planner::repair_edit(
            engine.clone(),
            Some(&self.transport),
            &step,
            &schema,
            &crate::context::pack::excerpt_around(&text, Some(old), DRAFT_CONTEXT_CHARS),
            &problem,
            run.reasoning_effort,
            &self.cancel,
        )
        .await;
        drop(_call);
        if let Some(row) = thinking_row(&self.transport, Some(step.number)) {
            rows.push(row);
        }
        if let Some(value) = repaired? {
            let fixed_old = value.get("oldString").and_then(Value::as_str).unwrap_or("");
            let fixed_new = value.get("newString").and_then(Value::as_str).unwrap_or("");
            let fixed_all = value
                .get("replaceAll")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if crate::tools::opencode::edit::edit_text(&text, fixed_old, fixed_new, fixed_all).is_ok() {
                plan.steps[index].parameters = value;
            } else {
                self.transport.notice(format!(
                    "The repaired edit still does not match {path}; running the planned edit as written."
                ));
            }
        }
        Ok(())
    }

    /// Write the body a step could not carry in the plan.
    ///
    /// Returns whether the step's parameters changed. A tool with no drafted
    /// parameter, or a step that already carries one, is left alone: a small
    /// edit the planner wrote inline is still a good edit, and re-writing it
    /// would cost a call to produce the same text.
    pub(crate) async fn draft_step(
        &self,
        engine: &Arc<dyn InferenceEngine>,
        plan: &mut Plan,
        index: usize,
        run: &AgentRun,
        drafts: &mut usize,
        epoch: &mut crate::context::Epoch,
        rows: &mut Vec<ActivityRow>,
        artifacts: &std::collections::HashMap<usize, crate::context::artifact::ArtifactRef>,
    ) -> Result<bool> {
        let step = plan.steps[index].clone();
        let Some(tool_name) = step.tool.clone() else {
            return Ok(false);
        };
        let Some(tool) = self.registry.get(&tool_name) else {
            return Ok(false);
        };
        let Some(parameter) = tool.drafted_parameter() else {
            return Ok(false);
        };
        // A file body is never carried in the plan or the action. A plan that
        // put a one-sentence description in `content` wrote that sentence to
        // disk as the whole file. Strip it and always draft the real body.
        // An edit's `newString` is small and may stay inline.
        if parameter == "content" {
            if let Some(object) = plan.steps[index].parameters.as_object_mut() {
                object.remove(parameter);
            }
        }
        let step = plan.steps[index].clone();
        // A step whose parameters name an earlier step's result already has
        // its data; drafting over it would replace the reference.
        if crate::bindings::has_reference(&step.parameters) {
            return Ok(false);
        }
        let carried = step
            .parameters
            .get(parameter)
            .and_then(Value::as_str)
            .map(|value| !value.trim().is_empty())
            .unwrap_or(false);
        if carried && parameter != "content" {
            return Ok(false);
        }
        let path = step
            .parameters
            .get("path")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if *drafts >= MAX_DRAFTS_PER_TURN {
            self.transport.notice(format!(
                "Not writing {path}: this turn has already drafted {drafts} file bodies."
            ));
            return Ok(false);
        }
        // The file as it is now, read the same way a tool would read it: the
        // path is resolved against the workspace and may not escape it. When
        // the step names an anchor past the first excerpt, keep the anchor's
        // own range in view instead of dumping the whole file.
        let anchor = plan.steps[index]
            .parameters
            .get("oldString")
            .and_then(Value::as_str)
            .map(str::to_string);
        let current = crate::tools::sandbox::resolve_workspace(&run.workspace, &path)
            .ok()
            .and_then(|resolved| std::fs::read_to_string(resolved).ok())
            .map(|text| {
                crate::context::pack::excerpt_around(
                    &text,
                    anchor.as_deref(),
                    DRAFT_CONTEXT_CHARS,
                )
            })
            .unwrap_or_default();
        let scope = crate::context::scope_of(plan, index);
        let evidence = collect_evidence_with(
            plan,
            index,
            &run.workspace,
            epoch,
            Some(&scope),
            artifacts,
        );
        let schema = tool.schema();
        *drafts += 1;
        self.transport
            .phase_at("drafting", Some(&format!("step {}", step.number)), Some(step.number));
        self.transport.status(&format!(
            "Writing the body of {}",
            if path.is_empty() { "the file" } else { path.as_str() }
        ));
        let budget = budget_for(Purpose::Draft, run.reasoning_effort, MAX_TOKENS);
        let _call = self.transport.start_call("drafting", Some(step.number), &budget);
        let mut accepted: Option<String> = None;
        let mut rejection: Option<String> = None;
        for attempt in 0..2 {
            let ask_description = match &rejection {
                Some(reason) if attempt > 0 => format!(
                    "{} (Your previous draft was rejected: {reason}. Write the complete file \
                     contents only, no description of the file.)",
                    step.description
                ),
                _ => step.description.clone(),
            };
            let body = planner::draft_body(
                engine.clone(),
                &self.transport,
                planner::DraftInput {
                    tool: &tool_name,
                    parameter,
                    schema: &schema,
                    description: &ask_description,
                    parameters: &step.parameters,
                    request: &run.message,
                    evidence: &evidence,
                    current: &current,
                },
                run.reasoning_effort,
                &self.cancel,
            )
            .await?;
            let Some(body) = body else {
                rejection = Some("the model wrote nothing".to_string());
                break;
            };
            if parameter == "content" {
                if let Some(reason) = body_problem(&step.description, &path, &body) {
                    rejection = Some(reason);
                    continue;
                }
            } else if let Some(reason) = description_problem(&step.description, &body) {
                // A replacement fragment is not a whole file, so only the
                // "the model wrote the description instead of the text" rule
                // applies; the truncation checks would reject a one-line edit.
                rejection = Some(reason);
                continue;
            }
            accepted = Some(body);
            break;
        }
        drop(_call);
        if let Some(row) = thinking_row(&self.transport, Some(step.number)) {
            rows.push(row);
        }
        let Some(body) = accepted else {
            let reason = rejection.unwrap_or_else(|| "the model wrote nothing".to_string());
            let note = format!("Not writing {path}: {reason}");
            self.transport.notice(note.clone());
            rows.push(notice_row(&note));
            return Ok(false);
        };
        if let Some(object) = plan.steps[index].parameters.as_object_mut() {
            object.insert(parameter.to_string(), Value::String(body));
        }
        Ok(true)
    }

    // -----------------------------------------------------------------------
    // Planning
    // -----------------------------------------------------------------------

    /// Ask for a plan, and treat "this is too large to plan" as a routing
    /// signal rather than an answer.
    ///
    /// Three things happen before a refusal is believed, and each is cheaper
    /// than the plan call it replaces:
    ///
    /// 1. the fan-out detector gets a second look over the request plus the
    ///    model's own restatement of it. A refusal means the job is large and
    ///    homogeneous, which is the shape a `for` loop decomposes, and the
    ///    paraphrase is often the more regular sentence;
    /// 2. the planner is asked again with a brief that names the step budget
    ///    and says where the rest of the work goes;
    /// 3. and once more for a single step, which is the smallest ask that can
    ///    still produce something that runs.
    ///
    /// After that the refusal is the answer, and the caller reports it in the
    /// model's own words. `MAX_SIZE_REFUSAL_RETRIES` is a count of *calls*, not
    /// of retries that repeat themselves: an identical ask cannot produce a
    /// different reply, and each of these asks something smaller than the last.
    async fn draft_plan(
        &self,
        engine: &Arc<dyn InferenceEngine>,
        plan_input: &PlanInput<'_>,
        run: &AgentRun,
        allowed: &[String],
    ) -> Result<planner::Drafted> {
        let budget = run.preset.step_budget().min(plan_input.step_ceiling);
        let mut said = String::new();
        let mut size = false;
        for attempt in 0..=MAX_SIZE_REFUSAL_RETRIES {
            let drafted = if attempt == 0 {
                planner::create_plan(
                    engine.clone(),
                    &self.transport,
                    plan_input,
                    &self.cancel,
                )
                .await?
            } else {
                let steps = if attempt == 1 { budget } else { 1 };
                planner::create_plan_chunked(
                    engine.clone(),
                    &self.transport,
                    plan_input,
                    &said,
                    steps,
                    &self.cancel,
                )
                .await?
            };
            match drafted {
                planner::Drafted::Refusal { said: words, size: complained } => {
                    said = words;
                    size = complained;
                    self.transport.notice(format!(
                        "The planner answered instead of planning: \"{said}\". Asking again for \
                         {}.",
                        if attempt + 1 >= MAX_SIZE_REFUSAL_RETRIES {
                            "a single step".to_string()
                        } else {
                            format!("at most {budget} steps")
                        }
                    ));
                    if attempt == 0 {
                        if let Some(fanout) = fanout_reread(run, &said, allowed) {
                            self.transport.notice(format!(
                                "{} files, one operation - the refusal described the job well \
                                 enough to decompose it in code, so the model is not asked to \
                                 hold it.",
                                fanout.items.len()
                            ));
                            return Ok(planner::Drafted::Plan(crate::fanout::plan(
                                &fanout,
                                &run.workspace,
                            )));
                        }
                    }
                }
                other => return Ok(other),
            }
        }
        Ok(planner::Drafted::Refusal { said, size })
    }

    // -----------------------------------------------------------------------
    // Re-plan
    // -----------------------------------------------------------------------

    /// Plan the next batch of a request that needs more than one plan.
    ///
    /// A plan holds one batch - that is all `PLAN_STEP_CEILING` ever meant - and
    /// the work that did not fit travels in `plan.remaining`. This is what
    /// spends it. The finished batch stays in the plan, the continuation becomes
    /// the next batch's brief, and the loop keeps running instead of stopping to
    /// answer a request it has only started.
    ///
    /// `false` means there is no next batch and the caller answers with what it
    /// has. Every false path is a real reason: the turn is out of budget, the
    /// planner wrote nothing usable, or the batch repeats work that already ran.
    async fn next_batch(
        &self,
        engine: &Arc<dyn InferenceEngine>,
        plan: &mut Plan,
        run: &AgentRun,
        allowed: &[String],
        catalog: &str,
        class: TurnClass,
        step_ceiling: usize,
        answer_index: usize,
        rows: &mut Vec<ActivityRow>,
    ) -> Result<bool> {
        let done: Vec<String> = plan
            .steps
            .iter()
            .filter(|step| !step.is_answer() && step.status == StepStatus::Done)
            .map(|step| step.description.clone())
            .collect();
        // A batch that ran nothing is not progress, and asking for the next one
        // would loop on the same continuation until the ceiling stopped it.
        if done.is_empty() {
            return Ok(false);
        }
        let documents: Vec<String> = run
            .documents
            .iter()
            .map(|path| path.display().to_string())
            .collect();
        let mode_note = jynuu_core::prompt::mode_note(&run.preset, allowed);
        let extra = plan.remaining.join("\n");
        let scope = plan.scope.clone();
        let workspace_note = self.planning_note(run, &extra, &scope).await;
        let plan_input = PlanInput {
            message: &run.message,
            history: &run.history,
            preset: &run.preset,
            catalog,
            system_prompt: run.system_prompt.as_deref(),
            documents: &documents,
            workspace_note: &workspace_note,
            mode_note: &mode_note,
            tool_names: allowed,
            class,
            reasoning_effort: run.reasoning_effort,
            step_ceiling,
            model: &self.engine.info().profile,
        };
        let batch = planner::create_next_batch(
            engine.clone(),
            &self.transport,
            &plan_input,
            &done,
            &plan.remaining,
            &self.cancel,
        )
        .await?;
        if let Some(row) = thinking_row(&self.transport, None) {
            rows.push(row);
        }
        // A refusal here is the same signal as a refusal at the start, except
        // that this turn already has evidence: the answer step that follows
        // reports what ran, which is a better answer than a retry would buy.
        let planner::Drafted::Plan(mut batch) = batch else {
            return Ok(false);
        };
        let notes = planner::drop_unrunnable_steps(&mut batch, allowed);
        for note in &notes {
            self.transport.notice(note.clone());
        }
        // Every step the preset would drop leaves a batch that runs nothing.
        // Asking for another batch would loop on the same continuation.
        if batch.steps.iter().all(|step| step.is_answer()) {
            return Ok(false);
        }
        // A batch joins a plan that already has state, so it is checked before
        // it is merged rather than after: work that is done must not be planned
        // again, the plan must stay a plan, and a step naming a tool this turn
        // dropped would be discarded by the call that wrote it. A refused batch
        // leaves the plan exactly as it was, and the turn answers with what ran.
        let room = crate::replan::Room {
            steps: run.preset.step_budget() * REPLAN_MAX_GROWTH,
        };
        if let Err(reject) =
            crate::replan::check_batch(&batch, plan, 1, &done, allowed, &room)
        {
            let note = reject.note();
            self.transport.notice(note.clone());
            rows.push(notice_row(&note));
            return Ok(false);
        }
        // The answer step this batch replaces is the one the loop is standing
        // on, and it has not run yet.
        plan.steps.truncate(answer_index);
        let tool_steps = batch.steps.iter().filter(|step| !step.is_answer()).count();
        let left = batch.remaining.len();
        // A continuation batch is new work, not drift: it widens the scope by
        // the paths it names. A rewrite of a failed call does not.
        plan.scope.extend(crate::report::declared_paths(&batch.steps));
        plan.scope.sort();
        plan.scope.dedup();
        plan.steps.extend(batch.steps);
        plan.renumber();
        plan.remaining = batch.remaining;
        self.transport.notice(format!(
            "Batch done. Continuing with {} more steps{}.",
            tool_steps,
            if left == 0 {
                ", which should finish the request".to_string()
            } else {
                format!(", {left} still to do after that")
            }
        ));
        self.transport.plan("continue", plan);
        Ok(true)
    }

    /// Plan one branch, when the run reaches it.
    ///
    /// This is the one place the architecture allows a plan to be written
    /// late, and it is late for a reason: a plan written before the work cannot
    /// contain the work's findings. The branch is drafted against the same
    /// request with only its own task in view, so the model is asked a question
    /// it can answer - "what does this task take" - instead of the question it
    /// kept failing, "what does the whole job take".
    ///
    /// `false` means the branch produced nothing to run, and the branch is
    /// marked so the report counts it. It is never silently skipped: a task the
    /// turn did not do is the one thing the answer must not imply it did.
    #[allow(clippy::too_many_arguments)]
    async fn draft_branch(
        &self,
        engine: &Arc<dyn InferenceEngine>,
        plan: &mut Plan,
        node: &PlanStep,
        run: &AgentRun,
        allowed: &[String],
        catalog: &str,
        class: TurnClass,
        step_ceiling: usize,
        meter: &crate::meter::Meter,
        prior_jobs: &[crate::run_state::Job],
        drafts: &mut std::collections::HashMap<usize, u32>,
        calls: &std::collections::HashMap<usize, (usize, usize)>,
        rows: &mut Vec<ActivityRow>,
    ) -> Result<bool> {
        let root = plan.root_of(node.number).unwrap_or(node.number);
        let used = drafts.entry(root).or_insert(0);
        if *used >= crate::branch::BRANCH_DRAFTS {
            let note = format!(
                "Task {} was planned {} times already, so this run stops asking and reports what \
                 it has.",
                node.description,
                *used
            );
            self.transport.notice(note.clone());
            rows.push(notice_row(&note));
            return Ok(false);
        }
        // The task's own share of the turn's model calls. A draft is one call -
        // minutes on a CPU-bound model - so a task that has spent its share
        // keeps the steps it already has and the run moves to the next task.
        // Without this, task one's second draft is paid for by task four's
        // first, which is the failure a per-task budget exists to stop.
        if let Some((at_entry, allowance)) = calls.get(&root).copied() {
            let spent = meter.calls().saturating_sub(at_entry);
            if spent >= allowance {
                let note = format!(
                    "Task {} keeps the steps it has: its share of this turn's model calls \
                     ({allowance}) is spent.",
                    node.description
                );
                self.transport.notice(note.clone());
                rows.push(notice_row(&note));
                return Ok(false);
            }
        }
        *used += 1;

        // What the other tasks have already produced, one line each. This is
        // the whole of what a branch is allowed to know about the rest of the
        // run: twenty-four read results would be the context the tree exists to
        // save.
        let done: Vec<String> = plan
            .roots()
            .into_iter()
            .filter(|other| other.number != root)
            .map(|other| crate::branch::digest(plan, other.number))
            .filter(|line| !line.is_empty())
            .collect();

        let documents: Vec<String> = run
            .documents
            .iter()
            .map(|path| path.display().to_string())
            .collect();
        let mode_note = jynuu_core::prompt::mode_note(&run.preset, allowed);
        let scope = plan.scope.clone();
        let workspace_note = self.planning_note(run, &node.description, &scope).await;
        // Each task gets its own share of what the turn has left, so the first
        // task cannot spend the budget the other three were going to need.
        let share = crate::branch::share(plan, run.preset.step_budget(), step_ceiling);
        let plan_input = PlanInput {
            message: &run.message,
            history: &run.history,
            preset: &run.preset,
            catalog,
            system_prompt: run.system_prompt.as_deref(),
            documents: &documents,
            workspace_note: &workspace_note,
            mode_note: &mode_note,
            tool_names: allowed,
            class,
            reasoning_effort: run.reasoning_effort,
            step_ceiling: share,
            model: &self.engine.info().profile,
        };

        self.transport.notice(format!("Planning task: {}", node.description));
        let drafted = planner::create_branch(
            engine.clone(),
            &self.transport,
            &plan_input,
            node,
            &done,
            &self.cancel,
        )
        .await?;
        if let Some(row) = thinking_row(&self.transport, Some(node.number)) {
            rows.push(row);
        }

        let mut batch = match drafted {
            planner::Drafted::Plan(batch) => batch,
            planner::Drafted::Refusal { said, .. } => {
                return Ok(self.branch_lost(plan, node, &said, rows));
            }
            planner::Drafted::Nothing => {
                return Ok(self.branch_lost(
                    plan,
                    node,
                    "the planner wrote nothing usable for this task",
                    rows,
                ))
            }
        };
        let notes = planner::drop_unrunnable_steps(&mut batch, allowed);
        for note in &notes {
            self.transport.notice(note.clone());
        }
        if batch.steps.iter().all(|step| step.is_answer()) {
            return Ok(self.branch_lost(
                plan,
                node,
                "every step this task planned names a tool this run cannot use",
                rows,
            ));
        }
        // The turn's own ceiling is the last word. A branch that would push the
        // plan past it is retired here rather than grafted and then half-run.
        if plan.steps.len() + batch.steps.len() > TURN_STEP_CEILING {
            let note = format!(
                "Task {} was left unplanned: this turn is at its step ceiling ({TURN_STEP_CEILING}).",
                node.description
            );
            self.transport.notice(note.clone());
            rows.push(notice_row(&note));
            return Ok(false);
        }
        let grafted = match crate::branch::graft(plan, node.number, &batch) {
            Ok(count) => count,
            Err(reason) => return Ok(self.branch_lost(plan, node, &reason, rows)),
        };
        // New work widens the scope by the paths it names, the same way a
        // continuation batch does. A task is not drift.
        plan.scope.extend(crate::report::declared_paths(&batch.steps));
        plan.scope.sort();
        plan.scope.dedup();
        // A resumed run re-plans the request, so this task's steps arrive
        // *after* the resume pass has already run over the first plan. Matching
        // them to the run's own job log here is what stops a continued run from
        // doing a finished task a second time. The draft call is spent again -
        // the plan is not stored, by design - but the work under it is not.
        if !prior_jobs.is_empty() {
            let arrived: Vec<usize> = plan
                .steps
                .iter()
                .filter(|step| step.parent == Some(node.number) && step.number > node.number)
                .map(|step| step.number)
                .collect();
            let run_id = run
                .run
                .as_ref()
                .map(|active| active.state.run_id.clone())
                .unwrap_or_default();
            let skipped = crate::run_state::resume_steps(
                plan,
                &prior_jobs,
                &run_id,
                &run.workspace,
                &arrived,
            );
            if skipped > 0 {
                let note = format!(
                    "Task {}: {skipped} step(s) were already done in run {run_id}, and each one \
                     was checked against the files before it was skipped.",
                    node.description
                );
                self.transport.notice(note.clone());
                rows.push(notice_row(&note));
            }
        }
        // What the draft said it could not fit becomes one more branch under
        // the same task, so the work is neither dropped nor flattened into the
        // chain the tree exists to replace.
        if !batch.remaining.is_empty() {
            let index = plan
                .steps
                .iter()
                .position(|step| step.number == node.number)
                .unwrap_or(0);
            let at = index + grafted + 1;
            plan.steps.insert(
                at,
                PlanStep {
                    number: 0,
                    description: format!("Finish: {}", batch.remaining.join("; ")),
                    kind: jynuu_protocol::NodeKind::Branch,
                    parent: Some(node.number),
                    depth: node.depth.saturating_add(1),
                    ..PlanStep::default()
                },
            );
            plan.renumber();
        }
        let note = format!("Task planned: {} - {grafted} step(s).", node.description);
        self.transport.notice(note.clone());
        rows.push(notice_row(&note));
        self.transport.plan("continue", plan);
        Ok(true)
    }

    /// A branch that produced nothing to run. It is marked failed, not skipped:
    /// a task the run did not do is the one thing the answer must not imply it
    /// did.
    fn branch_lost(
        &self,
        plan: &mut Plan,
        node: &PlanStep,
        reason: &str,
        rows: &mut Vec<ActivityRow>,
    ) -> bool {
        if let Some(step) = plan.steps.iter_mut().find(|step| step.number == node.number) {
            step.status = StepStatus::Failed;
            step.error = Some(reason.to_string());
        }
        let note = format!("Task not planned: {} - {reason}", node.description);
        self.transport.notice(note.clone());
        rows.push(notice_row(&note));
        false
    }

    /// Whether the plan may grow by the one step a re-plan adds.
    ///
    /// The same ceiling a batch is held to, so a long plan is not refused a
    /// gap-closing step for being long: a plan of twelve steps against a budget
    /// of six is a plan that has run two batches, and its evidence is exactly
    /// the kind that may be missing one call. `MAX_REPLANS_PER_TURN` is what
    /// bounds the calls.
    fn replan_room(
        &self,
        plan: &Plan,
        preset: &AgentPreset,
        orchestrator: &mut Orchestrator,
    ) -> bool {
        let _ = orchestrator;
        plan.steps.len() < preset.step_budget() * REPLAN_MAX_GROWTH
    }

    async fn extend_plan(
        &self,
        engine: &Arc<dyn InferenceEngine>,
        plan: &mut Plan,
        run: &AgentRun,
        gap: &str,
        round: u32,
        orchestrator: &mut Orchestrator,
        allowed: &[String],
        rows: &mut Vec<ActivityRow>,
    ) -> Result<bool> {
        let allowed_names = allowed.join(", ");
        let budget = budget_for(Purpose::Plan, run.reasoning_effort, MAX_TOKENS);
        let request = budget
            .apply(ChatRequest::new(
                Purpose::Plan,
                vec![
                    ChatMessage::system(format!(
                        "A plan reached its answer step but the evidence cannot answer the request. \
                         Write ONE new tool step that closes the gap. Reply with JSON only: \
                         {{\"tool\": \"name\", \"parameters\": {{...}}, \"description\": \"...\"}}. \
                         Available tools: {allowed_names}. A tool that is not on that list does not \
                         exist."
                    )),
                    ChatMessage::user(format!(
                        "Request:\n{}\n\nGap: {gap}\n\nWhat has already run:\n{}",
                        run.message,
                        plan.steps
                            .iter()
                            .filter_map(|step| step.tool.as_ref().map(|tool| format!(
                                "- {tool}({})",
                                step.parameters
                            )))
                            .collect::<Vec<_>>()
                            .join("\n")
                    )),
                ],
            ))
            // The prose above asks for one object with three keys; the schema says
            // the same thing, with `tool` closed to this run's list. The
            // `allowed.contains` check below stays: it is the rule, and a grammar is
            // the cheap way to make breaking it unreachable, not a replacement for
            // enforcing it.
            .with_json_schema(planner::single_step_schema(allowed))
            .with_cancel(&self.cancel);
        let gap_step = plan
            .steps
            .iter()
            .find(|step| step.is_answer() && step.status != StepStatus::Superseded)
            .map(|step| step.number);
        let _call = self.transport.start_call("replanning", gap_step, &budget);
        // Streamed like a plan call: the thinking arrives under the gap step
        // and the one-step JSON is visible in the drafting panel while it is
        // written, instead of the window waiting on a silent call.
        let collected = std::sync::Mutex::new(String::new());
        let transport = self.transport.clone();
        let sink = |chunk: jynuu_llm::StreamChunk| match chunk {
            jynuu_llm::StreamChunk::Reasoning(content) => transport.reasoning(content),
            jynuu_llm::StreamChunk::Token(token) => {
                transport.plan_draft(token.clone());
                collected
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .push_str(&token);
            }
        };
        let _stats = engine.chat_stream(request, &sink, &self.cancel).await?;
        drop(_call);
        if let Some(row) = thinking_row(&self.transport, gap_step) {
            rows.push(row);
        }
        let text = collected.into_inner().unwrap_or_else(|poisoned| poisoned.into_inner());
        let cleaned = jynuu_core::token_cleaner::clean("qwen4exp", &text);
        let Some(value) = jynuu_core::json::extract_json(&cleaned) else {
            return Ok(false);
        };
        let Some(tool) = value.get("tool").and_then(Value::as_str).map(str::to_string) else {
            return Ok(false);
        };
        if !allowed.contains(&tool) {
            let note = format!(
                "Re-plan proposed {tool}, which this run cannot use; not adding it."
            );
            self.transport.notice(note.clone());
            rows.push(notice_row(&note));
            return Ok(false);
        }
        let parameters = value.get("parameters").cloned().unwrap_or_else(|| json!({}));
        if orchestrator.already_ran(&tool, &parameters) {
            let note =
                format!("Re-plan proposed {tool} again, which already ran; not repeating it.");
            self.transport.notice(note.clone());
            rows.push(notice_row(&note));
            return Ok(false);
        }
        let description = value
            .get("description")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| format!("Run {tool}"));

        let mut new_step = PlanStep {
            number: 0,
            description,
            tool: Some(tool),
            parameters,
            status: StepStatus::Pending,
            added_in_replan: Some(round),
            replan_reason: Some(gap.to_string()),
            ..PlanStep::default()
        };
        // Repair the re-planned step's own arguments before validating it: the
        // loop exists to fill a gap, and rejecting its step over a missing key
        // leaves the gap exactly as it was.
        let describe = |name: &str| {
            self.registry
                .get(name)
                .map(|tool| planner::parameters_schema(&tool.schema(), tool.drafted_parameter()))
        };
        let validate = |name: &str, args: &Value| {
            let tool = self.registry.get(name);
            let schema = tool.as_ref().map(|tool| tool.schema());
            let drafted = tool.as_ref().and_then(|tool| tool.drafted_parameter());
            planner::validate_call(schema.as_ref(), args, drafted)
        };
        let mut single = vec![new_step.clone()];
        planner::complete_step_parameters(
            engine.clone(),
            Some(&self.transport),
            &mut single,
            &describe,
            &validate,
            run.reasoning_effort,
            None,
            &self.cancel,
        )
        .await?;
        new_step = single.remove(0);
        if let Some(row) = thinking_row(&self.transport, Some(new_step.number)) {
            rows.push(row);
        }

        let mut restamped = vec![new_step];
        apply_run_options_to_steps(&mut restamped, run);
        new_step = restamped.remove(0);

        // The gap-closing step joins a plan that already has state, so it is
        // held to the same rules as a batch: it may not repeat a step that
        // finished, and it may not take the plan past the length a run of this
        // size may hold. Its tool and its exact call were already checked above,
        // before the call that would repair its arguments.
        let room = crate::replan::Room {
            steps: run.preset.step_budget() * REPLAN_MAX_GROWTH,
        };
        let done: Vec<String> = plan
            .steps
            .iter()
            .filter(|step| step.status == StepStatus::Done)
            .map(|step| step.description.clone())
            .collect();
        if let Err(reject) = crate::replan::check_step(&new_step, plan, &done, allowed, &room) {
            let note = reject.note();
            self.transport.notice(note.clone());
            // Kept with the turn as well as sent to the window: a reloaded turn
            // that shows the plan unchanged and no reason is a turn whose step
            // disappeared for no visible cause.
            rows.push(notice_row(&note));
            return Ok(false);
        }

        // Retire the answer step it replaces, so it can never surface as
        // evidence. This is the merge itself, so it happens only once the step
        // has passed the gate: retiring it before the check left a refused
        // re-plan standing on a plan it had already half-changed.
        let answer_index = plan
            .steps
            .iter()
            .position(|step| step.is_answer() && step.status != StepStatus::Superseded);
        if let Some(index) = answer_index {
            plan.steps[index].status = StepStatus::Superseded;
            plan.steps[index].superseded_in_replan = true;
        }

        // A re-planned step is new work, so it widens the scope by the paths it
        // names. Only a rewrite of a failed call may not.
        plan.scope.extend(crate::report::declared_paths(std::slice::from_ref(&new_step)));
        plan.scope.sort();
        plan.scope.dedup();
        plan.steps.push(new_step);
        plan.steps.push(PlanStep {
            number: 0,
            description: "Answer the request using what the tools found".into(),
            tool: None,
            parameters: json!({}),
            ..PlanStep::default()
        });
        plan.renumber();
        Ok(true)
    }

    // -----------------------------------------------------------------------
    // Guards
    // -----------------------------------------------------------------------

    /// Catch the one lie the user cannot check and will act on: a completion
    /// verb plus a filename, with no completed step that could have produced it.
    pub(crate) fn guard_undone_write(&self, plan: &Plan, text: String) -> String {
        let wrote = plan.steps.iter().any(|step| {
            let organize_wrote = step.tool.as_deref() == Some("organize_files")
                && step.status == StepStatus::Done
                && !step
                    .parameters
                    .get("dry_run")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
            organize_wrote
                || matches!(
                    step.tool.as_deref(),
                    Some("write")
                        | Some("edit")
                        | Some("patch")
                        | Some("move_file")
                        | Some("create_presentation")
                        | Some("create_document")
                        | Some("create_spreadsheet")
                        | Some("revise_document")
                        | Some("edit_workbook")
                        | Some("shell")
                        | Some("run_python")
                ) && step.status == StepStatus::Done
        });
        if wrote {
            return text;
        }
        let Some(claimed) = claimed_filename(&text) else {
            return text;
        };
        let replacement = format!(
            "I did not create or change {claimed}: no step in the plan wrote a file. \
             The rest of what I found is below.\n\n"
        );
        let cleaned = strip_claim_sentences(&text);
        format!("{replacement}{cleaned}")
    }

    pub(crate) fn cancelled_result(
        &self,
        plan: &Plan,
        text: &str,
        rows: Vec<ActivityRow>,
        tokens: usize,
        started: Instant,
        epoch_breaks: usize,
        rollbacks: usize,
    ) -> RunResult {
        self.transport
            .emit(jynuu_protocol::ServerEvent::AgentStopped { reason: Some("cancelled".into()) });
        RunResult {
            text: text.to_string(),
            report: String::new(),
            plan: Some(plan.clone()),
            plan_goal: Some(plan.goal.clone()),
            steps: rows,
            tokens,
            duration_ms: started.elapsed().as_millis() as u64,
            cancelled: true,
            paused: false,
            epoch_breaks,
            rollbacks,
        }
    }
}

/// Write the run's state and log the event that explains it.
///
/// A state file that cannot be written is a warning, not a failed turn. The
/// user's work is in the workspace; the state is bookkeeping for a resume that
/// may never be asked for, and losing a turn over it would be trading the thing
/// that matters for the thing that helps.
pub(crate) fn commit_run(run: &mut AgentRun, plan: &Plan, event: Option<&crate::run_state::Event>) {
    let Some(active) = run.run.as_mut() else {
        return;
    };
    if let Err(error) = active.commit(plan, event) {
        tracing::warn!("could not write run state for {}: {error}", active.state.run_id);
    }
}

/// Pull a required-token count out of a typed context-refusal message when
/// the message names one. Best effort: the window fields are always exact.
pub(crate) fn required_tokens_from(reason: &str) -> Option<usize> {
    for marker in [
        "mandatory context is ",
        "the formatted input is ",
        "previous input was ",
    ] {
        if let Some(start) = reason.find(marker) {
            let rest = &reason[start + marker.len()..];
            let digits: String = rest.chars().take_while(|ch| ch.is_ascii_digit()).collect();
            if let Ok(value) = digits.parse::<usize>() {
                return Some(value);
            }
        }
    }
    None
}

/// Save why a run stopped on a context refusal, with the engine revision and
/// window that could not hold the input.
pub(crate) fn record_context_stop(
    run: &mut AgentRun,
    engine: &Arc<dyn InferenceEngine>,
    reason: &str,
) {
    let window = engine.window();
    if let Some(active) = run.run.as_mut() {
        active
            .state
            .set_stop(reason.to_string(), &window, required_tokens_from(reason));
    }
}

/// End the run: the status is the outcome, and the counts are the report's
/// numbers rather than a second opinion about them.
pub(crate) fn finish_run(run: &mut AgentRun, plan: &Plan, status: crate::run_state::RunStatus) {
    let done = plan.steps.iter().filter(|step| step.status == StepStatus::Done).count();
    let failed = plan.steps.iter().filter(|step| step.status == StepStatus::Failed).count();
    if let Some(active) = run.run.as_mut() {
        active.state.status = status;
        if status == crate::run_state::RunStatus::Done {
            // A completed run is not a stopped one; a stale reason would tell
            // a later reader it is still waiting to be resumed.
            active.state.stop = None;
        }
    }
    commit_run(run, plan, Some(&crate::run_state::Event::RunEnded { status, done, failed }));
}

/// Stamp the run's chosen document type onto the calls that take one, unless
/// the model named its own. The two keys are separate settings, and each tool
/// ignores the one its mode does not write.
fn apply_run_options(plan: &mut Plan, run: &AgentRun) {
    apply_run_options_to_steps(&mut plan.steps, run);
}

pub(crate) fn apply_run_options_to_steps(steps: &mut [PlanStep], run: &AgentRun) {
    for step in steps.iter_mut() {
        let (key, value) = match step.tool.as_deref() {
            Some("create_presentation") => ("deck_type", run.deck_type.as_ref()),
            Some("create_document") => ("doc_type", run.doc_type.as_ref()),
            _ => continue,
        };
        let Some(value) = value.filter(|text| !text.trim().is_empty()) else {
            continue;
        };
        if let Some(map) = step.parameters.as_object_mut() {
            let already = map
                .get(key)
                .and_then(Value::as_str)
                .map(|text| !text.trim().is_empty())
                .unwrap_or(false);
            if !already {
                map.insert(key.to_string(), Value::String(value.clone()));
            }
        } else {
            let mut map = serde_json::Map::new();
            map.insert(key.to_string(), Value::String(value.clone()));
            step.parameters = Value::Object(map);
        }
    }
}

/// Whether a failed call is worth one rewrite. A refusal, a switched-off tool
/// and an unknown tool are decisions, not mistakes: asking again changes
/// nothing, and a second card for the same refusal is noise.
fn repairable(error: &str) -> bool {
    !(error.contains("did not approve")
        || error.contains("switched off")
        || error.contains("Unknown tool")
        || error.contains("not available")
        || error.contains("cancelled"))
}

/// What is in the workspace, for the planner.
///
/// Capped, two levels deep, and no model call. The planner used to plan against
/// a catalog and nothing else, so it guessed paths; a listing is the cheapest
/// way to stop a plan that reads a file which was never there.
fn workspace_note(root: &std::path::Path) -> String {
    const SKIP: [&str; 4] = ["target", "node_modules", "dist", ".git"];

    fn walk(dir: &std::path::Path, depth: usize, out: &mut String, seen: &mut usize) {
        if depth > 2 || *seen >= 200 || out.len() >= WORKSPACE_NOTE_CHARS {
            return;
        }
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut names: Vec<(String, bool)> = entries
            .flatten()
            .map(|entry| {
                let is_dir = entry.path().is_dir();
                (entry.file_name().to_string_lossy().to_string(), is_dir)
            })
            .collect();
        names.sort();
        for (name, is_dir) in names {
            if name.starts_with('.') || SKIP.contains(&name.as_str()) {
                continue;
            }
            let line = format!(
                "{}{}{}",
                "  ".repeat(depth),
                name,
                if is_dir { "/" } else { "" }
            );
            if out.len() + line.len() + 1 > WORKSPACE_NOTE_CHARS || *seen >= 200 {
                return;
            }
            out.push_str(&line);
            out.push('\n');
            *seen += 1;
            if is_dir {
                walk(&dir.join(&name), depth + 1, out, seen);
            }
        }
    }

    let mut out = String::new();
    let mut seen = 0usize;
    walk(root, 0, &mut out, &mut seen);
    out
}

// ---------------------------------------------------------------------------
// Evidence
// ---------------------------------------------------------------------------

/// Collect the evidence an answer call is given: one page, newest step first,
/// with a pointer past whatever it could not show.
///
/// It used to spend a 6,000-character budget from the *first* step forward and
/// `break` when it ran out, so a long plan showed its oldest results and cut
/// the newest ones - the answer was asked to report on work it could not see,
/// and a failure near the end of the plan never reached the check that looks
/// for one. The page, its dedupe and its read pointers live in `context`.
/// The workspace snapshot for a capture, when the tool read a file.
///
/// Returns the workspace-relative path and its revision, the 1-based first line
/// of the result, and whether the source is a file at all. A changed revision
/// later makes the handle stale instead of serving old bytes as current.
fn artifact_source(
    executed: &PlanStep,
    workspace: &std::path::Path,
) -> (Option<crate::context::artifact::SourceSnapshot>, usize) {
    if executed.tool.as_deref() != Some("read") {
        return (None, 1);
    }
    let Some(path) = executed.parameters.get("path").and_then(Value::as_str) else {
        return (None, 1);
    };
    let first_line = executed
        .parameters
        .get("offset")
        .and_then(Value::as_u64)
        .unwrap_or(1)
        .max(1) as usize;
    let revision = crate::tools::sandbox::resolve_workspace(workspace, path)
        .ok()
        .and_then(|resolved| crate::context::artifact::file_revision(&resolved));
    (
        Some(crate::context::artifact::SourceSnapshot {
            path: path.to_string(),
            revision,
        }),
        first_line,
    )
}

/// Capture a clipped result into the run's private artifact store.
///
/// `None` when this turn has no run state to keep artifacts under: tests and
/// harnesses without `data_dir` run exactly as before.
pub(crate) fn capture_step(
    run: &AgentRun,
    step: &PlanStep,
    executed: &PlanStep,
    attempt: u32,
    content: &str,
    producer_clipped: bool,
    failed: bool,
    error_excerpt: Option<&str>,
) -> Option<crate::context::artifact::ArtifactRef> {
    let active = run.run.as_ref()?;
    let reference = crate::context::artifact::RunRef {
        root: &active.root,
        run_id: &active.state.run_id,
        workspace: &run.workspace,
    };
    let (source, first_line) = artifact_source(executed, &run.workspace);
    let mut stream =
        crate::context::artifact::BoundedStream::new(content, executed.tool.as_deref().unwrap_or(""))
            .with_source_bytes(content.len() as u64)
            .with_first_line(first_line)
            .with_exit_status(if failed { None } else { Some(0) });
    if let Some(source) = source {
        stream = stream.with_source(source.path, source.revision);
    }
    if producer_clipped {
        stream = stream.with_cause(crate::context::artifact::TruncationCause::ProducerLimit);
    }
    if let Some(excerpt) = error_excerpt {
        stream = stream.with_error_excerpt(excerpt);
    }
    Some(crate::context::artifact::capture(
        &reference,
        step.number,
        attempt,
        stream,
    ))
}

pub fn collect_evidence(
    plan: &Plan,
    before_index: usize,
    workspace: &std::path::Path,
    epoch: &mut crate::context::Epoch,
    scope: Option<&crate::context::Scope>,
) -> String {
    collect_evidence_with(
        plan,
        before_index,
        workspace,
        epoch,
        scope,
        &std::collections::HashMap::new(),
    )
}

/// `collect_evidence`, with artifact handles for clipped results.
pub fn collect_evidence_with(
    plan: &Plan,
    before_index: usize,
    workspace: &std::path::Path,
    epoch: &mut crate::context::Epoch,
    scope: Option<&crate::context::Scope>,
    artifacts: &std::collections::HashMap<usize, crate::context::artifact::ArtifactRef>,
) -> String {
    let observations = match scope {
        Some(scope) => crate::context::observations_in_scope_with_artifacts(
            plan,
            before_index,
            workspace,
            scope,
            artifacts,
        ),
        None => crate::context::observations_with_artifacts(
            plan,
            before_index,
            workspace,
            artifacts,
        ),
    };
    let budget = jynuu_core::config::EVIDENCE_BUDGET_CHARS;
    // The masked band is selected by stable step numbers, so a scoped call's
    // filtered observations fold the same steps as the full list.
    let mut page = crate::context::mask_covered(&observations, &epoch.covered);
    // Completed work is counted even inside a task; only permission to move
    // the boundary waits for a node boundary. Moving it per call would rewrite
    // the head the engine has cached, and inside a task it may not move at all.
    let steps: Vec<usize> = observations.iter().map(|item| item.step).collect();
    epoch.observe(&steps);
    let node = crate::context::node_of(plan, before_index);
    if epoch.at_boundary(node) && epoch.advance(page.chars().count(), budget) {
        page = crate::context::mask_covered(&observations, &epoch.covered);
    }
    // A continuation the turn did not get to is part of what the answer has to
    // say. Without it the reply reads as if the request were finished, which is
    // the one thing a turn that ran out of budget must not claim.
    if plan.remaining.is_empty() {
        return page;
    }
    format!(
        "{page}\n\nStill to do - this turn ran out of steps before it got here, so say plainly \
         that these are not done:\n{}",
        plan.remaining
            .iter()
            .map(|line| format!("- {line}"))
            .collect::<Vec<_>>()
            .join("\n")
    )
}

/// What to say when the answer call cannot run.
///
/// A turn that ran steps did real work, and its evidence is worth more than an
/// error message. Used both when the plan ends without an answer step and when
/// the answer call itself fails - one wording, so the reader cannot tell which
/// happened from the shape of the reply, only from the notice above it.
pub fn evidence_answer(evidence: &str) -> String {
    if evidence.trim().is_empty() {
        "I did not manage to run a plan for that request, so there is nothing to report."
            .to_string()
    } else {
        format!(
            "Here is what the plan produced:\n\n{}",
            jynuu_core::json::clip(evidence, 4_000)
        )
    }
}

/// The agent's own check on evidence that provably cannot answer the request.
/// A permission problem is not a gap a new plan can fill, and is not re-planned.
pub fn evidence_weakness(plan: &Plan, before_index: usize, evidence: &str) -> Option<String> {
    let steps: Vec<&PlanStep> = plan.steps.iter().take(before_index).collect();
    let tool_steps: Vec<&&PlanStep> = steps.iter().filter(|step| step.tool.is_some()).collect();
    if tool_steps.is_empty() {
        return None;
    }
    if evidence.trim().is_empty() {
        return Some("every step came back empty".to_string());
    }
    // "Every tool step failed" used to be a gap, and the turn spent a model
    // call re-planning a failure it already had an answer for. A failure with a
    // reason in it *is* a result: the answer step can say what went wrong, and
    // the report names it. What is missing is only a failure with nothing said
    // about it - an empty error, which is the one shape the answer cannot work
    // with.
    let all_failed_without_a_reason = tool_steps
        .iter()
        .all(|step| step.status == StepStatus::Failed && step.error.is_none());
    if all_failed_without_a_reason {
        return Some("every tool step failed and none said why".to_string());
    }
    let searched_without_reading = tool_steps.iter().any(|step| {
        matches!(
            step.tool.as_deref(),
            Some("grep") | Some("glob")
        ) && step.status == StepStatus::Done
            && step
                .result
                .as_deref()
                .map(|result| {
                    result.trim().is_empty()
                        || result.contains("No matches")
                        || result.contains("No files found")
                })
                .unwrap_or(true)
    }) && !tool_steps
        .iter()
        .any(|step| matches!(step.tool.as_deref(), Some("read") | Some("open_document")));
    if searched_without_reading {
        return Some("a search found nothing and no file was opened".to_string());
    }
    None
}

// ---------------------------------------------------------------------------
// Completion-claim guard
// ---------------------------------------------------------------------------

/// The text's sentences, cut only where a terminator is followed by whitespace
/// or the end of the text. A dot inside a filename is not the end of a sentence,
/// and cutting there hid every claim the guard exists to catch.
fn sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    for (index, ch) in text.char_indices() {
        let after = index + ch.len_utf8();
        let ends_here = after >= text.len()
            || text[after..]
                .chars()
                .next()
                .map(char::is_whitespace)
                .unwrap_or(true);
        if matches!(ch, '.' | '!' | '?') && ends_here {
            out.push(&text[start..after]);
            start = after;
        }
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

fn claimed_filename(text: &str) -> Option<String> {
    const VERBS: &[&str] = &[
        "created",
        "wrote",
        "written",
        "saved",
        "generated",
        "built",
        "made",
        "produced",
    ];
    for sentence in sentences(text) {
        let lower = sentence.to_ascii_lowercase();
        let has_verb = VERBS.iter().any(|verb| lower.contains(verb));
        if !has_verb {
            continue;
        }
        for token in sentence.split(|ch: char| {
            ch.is_whitespace() || matches!(ch, '(' | ')' | ',' | '`' | '"' | '\'' | ':' | ';')
        }) {
            let token = token
                .trim_matches(|ch: char| !ch.is_alphanumeric() && ch != '.' && ch != '_' && ch != '-');
            // The full stop that ended the sentence is not part of the name.
            let token = token.trim_end_matches('.');
            if looks_like_filename(token) {
                return Some(token.to_string());
            }
        }
    }
    None
}

fn looks_like_filename(token: &str) -> bool {
    let Some((stem, extension)) = token.rsplit_once('.') else {
        return false;
    };
    if stem.is_empty() || extension.len() > 5 {
        return false;
    }
    extension.chars().all(|ch| ch.is_ascii_alphanumeric())
        && matches!(
            extension.to_ascii_lowercase().as_str(),
            "md" | "txt" | "rs" | "py" | "json" | "toml" | "csv" | "html" | "docx" | "xlsx" | "pptx"
                | "pdf" | "yaml" | "yml" | "js" | "ts" | "tsx" | "jsx" | "css"
        )
}

fn strip_claim_sentences(text: &str) -> String {
    let kept: Vec<&str> = sentences(text)
        .into_iter()
        .filter(|sentence| claimed_filename(sentence).is_none())
        .collect();
    let joined = kept.join("").trim().to_string();
    if joined.is_empty() {
        "(no other findings)".to_string()
    } else {
        joined
    }
}

pub(crate) fn notice_row(text: &str) -> ActivityRow {
    ActivityRow {
        kind: "notice".into(),
        content: text.to_string(),
        tool_name: None,
        success: None,
        step_number: None,
        document: None,
    }
}

/// The thinking a call just streamed, as a row the turn can persist.
///
/// `None` when the call thought nothing. The kind is the one the protocol
/// already reserves for it, so a reader's client can tell a thought apart from
/// the tool activity it was choosing between and draw it beside the step it
/// was thinking for.
pub(crate) fn thinking_row(transport: &Transport, step_number: Option<usize>) -> Option<ActivityRow> {
    transport.take_thinking().map(|content| ActivityRow {
        kind: "thinking".into(),
        content,
        tool_name: None,
        success: None,
        step_number,
        document: None,
    })
}

// ---------------------------------------------------------------------------
// The rescue marker, and the gate that keeps it out of the chat bubble
// ---------------------------------------------------------------------------

pub const NEED_MORE_MARKER: &str = "NEED_MORE_EVIDENCE:";

/// A stream gate for the answer path. It holds back the first few characters
/// until it can tell whether the reply is a rescue marker. Once it decides the
/// reply is real it flushes and passes everything through; once it decides the
/// reply is a marker it suppresses the rest.
#[derive(Default)]
struct StreamGate {
    buffer: String,
    decided: Option<bool>, // Some(true) = a marker, Some(false) = real prose
}

impl StreamGate {
    fn push(&mut self, chunk: &str) -> Option<String> {
        if self.decided == Some(true) {
            return None;
        }
        if self.decided == Some(false) {
            return Some(chunk.to_string());
        }
        self.buffer.push_str(chunk);
        let trimmed = self.buffer.trim_start();
        if NEED_MORE_MARKER.starts_with(trimmed) && !trimmed.is_empty() {
            // Still a prefix of the marker: wait for more.
            if trimmed.chars().count() < NEED_MORE_MARKER.len() {
                return None;
            }
        }
        if trimmed.starts_with(NEED_MORE_MARKER) {
            self.decided = Some(true);
            return None;
        }
        if trimmed.len() >= NEED_MORE_MARKER.len() || self.buffer.contains('\n') {
            self.decided = Some(false);
            return Some(std::mem::take(&mut self.buffer));
        }
        None
    }

    fn finish(&mut self) -> Option<String> {
        if self.decided == Some(true) {
            return None;
        }
        if self.buffer.is_empty() {
            return None;
        }
        let buffered = std::mem::take(&mut self.buffer);
        if buffered.trim_start().starts_with(NEED_MORE_MARKER) {
            self.decided = Some(true);
            return None;
        }
        self.decided = Some(false);
        Some(buffered)
    }
}

/// Split a reply into the text the user sees and the rescue request, if any.
pub fn split_need_more(text: &str) -> (String, Option<String>) {
    let Some(at) = text.find(NEED_MORE_MARKER) else {
        return (text.trim().to_string(), None);
    };
    let visible = text[..at].trim().to_string();
    let tail = &text[at + NEED_MORE_MARKER.len()..];
    let reason = jynuu_core::json::extract_json(tail)
        .and_then(|value| {
            value
                .get("reason")
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .unwrap_or_else(|| "the model asked for more evidence".to_string());
    (visible, Some(reason))
}

/// A call signature helper exposed for tests and the eval harness.
pub fn signature_of(tool: &str, args: &Value) -> String {
    call_signature(tool, args)
}

/// What kind of turn this is, decided before any model call is made.
///
/// A document the user handed over is in reach whether or not the words name
/// it, so it counts.
///
/// Only a *remembered* mode is passed, never the resolved one. `run.mode` is
/// the mode after resolution, and a mode the message named is already scored by
/// its own words - passing it here as well would count "create a presentation"
/// twice. `mode_source` is what distinguishes the two: `"remembered"` means the
/// words named nothing and the conversation supplied the context, which is
/// exactly the follow-up this has to catch.
pub(crate) fn class_of(run: &AgentRun) -> TurnClass {
    let remembered = (run.mode_source == "remembered").then_some(run.mode.as_str());
    class_for(&run.message, !run.documents.is_empty(), remembered)
}

/// What kind of turn a message is, from the message alone.
///
/// Public because the effort a turn will run at is part of the *prompt* - the
/// level reaches the chat template - and so the prefix read into the cache
/// before the turn starts has to be the one that turn will actually use. One
/// implementation, so a warm and a turn cannot classify the same words
/// differently.
pub fn class_for(message: &str, has_documents: bool, remembered: Option<&str>) -> TurnClass {
    jynuu_core::triage(message, has_documents, false, remembered)
}

/// The fan-out detector's second look, over the request plus the model's own
/// restatement of it.
///
/// Detection is deliberately narrow - a verb, a quoted literal, and a scope that
/// resolves to at least two files - and a request vague on any one of the three
/// reaches the planner. A model that has just refused the job has described it
/// in words, and those words are a second reading of the same sentence: "append
/// the review line to every markdown file in docs" gains its quoted literal from
/// "you asked to append \"Reviewed by QA.\" to every .md file". Detection is
/// cheap and a plan call is not, so the re-read happens before the re-ask.
///
/// It is still gated on `append_line`, for the same reason the first look is: a
/// plan of steps the preset would drop is a turn that answers nothing.
fn fanout_reread(
    run: &AgentRun,
    said: &str,
    allowed: &[String],
) -> Option<jynuu_core::fanout::Fanout> {
    if !allowed.iter().any(|name| name == "append_line") {
        return None;
    }
    jynuu_core::fanout::detect(&format!("{} {said}", run.message), &run.workspace)
}

/// The plan a direct turn runs: one step, and that step answers.
///
/// This is not a shortcut around the planner's rules - it is the plan the
/// planner would have written for a request no tool can serve, minus the call
/// that writes it.
fn direct_plan(run: &AgentRun) -> Plan {
    Plan {
        goal: run.message.clone(),
        steps: vec![PlanStep {
            number: 1,
            description: "Answer the request".to_string(),
            tool: None,
            parameters: Value::Object(serde_json::Map::new()),
            status: StepStatus::Pending,
            result: None,
            error: None,
            added_in_replan: None,
            replan_reason: None,
            superseded_in_replan: false,
            acceptance: None,
            verification: None,
            evidence: None,
            attempts: 0,
            parent: None,
            depth: 0,
            kind: jynuu_protocol::NodeKind::Call,
        }],
        remaining: Vec::new(),
        scope: Vec::new(),
        deliverables: Vec::new(),
    }
}

/// Why a drafted file body must not be written as it stands, if it must not.
///
/// Three shapes from real runs: the description sentence written as the whole
/// file, a one-line prose answer where a source file was asked for, and a file
/// that stops mid-definition (`def test_..._on_the` with no colon or body) at
/// the draft token ceiling. The step is re-drafted once with the reason; a
/// body that still fails is refused instead of written.
fn description_problem(description: &str, body: &str) -> Option<String> {
    let trimmed = body.trim();
    let desc = description.trim();
    if desc.chars().count() >= 20 && (trimmed == desc || trimmed.starts_with(desc)) {
        return Some(
            "the draft repeated the step description instead of writing the file".to_string(),
        );
    }
    None
}

fn body_problem(description: &str, path: &str, body: &str) -> Option<String> {
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return Some("the draft was empty".to_string());
    }
    if let Some(reason) = description_problem(description, body) {
        return Some(reason);
    }
    let ext = path.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    let source = matches!(
        ext.as_str(),
        "py" | "rs"
            | "js"
            | "jsx"
            | "ts"
            | "tsx"
            | "go"
            | "java"
            | "kt"
            | "c"
            | "h"
            | "cc"
            | "cpp"
            | "hpp"
            | "cs"
            | "rb"
            | "php"
            | "swift"
            | "sql"
            | "sh"
    );
    if !source {
        return None;
    }
    if ext == "py"
        && !trimmed.contains('\n')
        && trimmed.chars().count() > 60
        && !trimmed.contains('=')
        && !trimmed.contains(':')
    {
        return Some("the draft is one prose line, not a source file".to_string());
    }
    if let Some(last) = trimmed.lines().rev().find(|line| !line.trim().is_empty()) {
        let last = last.trim();
        let opens = [
            "def ",
            "async def ",
            "class ",
            "fn ",
            "struct ",
            "enum ",
            "interface ",
            "function ",
            "impl ",
            "trait ",
        ];
        if opens.iter().any(|prefix| last.starts_with(prefix))
            && !last.ends_with(':')
            && !last.ends_with('{')
        {
            return Some(format!(
                "the draft stops mid-definition at `{}`",
                jynuu_core::json::clip(last, 80)
            ));
        }
    }
    for (open, close) in [('(', ')'), ('{', '}'), ('[', ']')] {
        let opens = trimmed.chars().filter(|ch| *ch == open).count();
        let closes = trimmed.chars().filter(|ch| *ch == close).count();
        if opens > closes {
            return Some(format!(
                "the draft has {opens} `{open}` and {closes} `{close}`, so it looks truncated"
            ));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use jynuu_core::config::STALL_ROUNDS;
    use jynuu_protocol::Plan;

    fn test_window() -> jynuu_llm::WindowInfo {
        jynuu_llm::WindowInfo {
            requested: 32_768,
            fitted: 32_768,
            trained: None,
            per_sequence: 32_768,
            engine_revision: 1,
        }
    }

    fn test_engine_info() -> jynuu_llm::EngineInfo {
        jynuu_llm::EngineInfo {
            context: 32_768,
            window: test_window(),
            ..Default::default()
        }
    }

    fn test_measure(
        prepared: &jynuu_llm::PreparedRequest,
    ) -> std::result::Result<jynuu_llm::Measurement, jynuu_llm::CountError> {
        Ok(jynuu_llm::Measurement {
            tokens: 1,
            method: jynuu_llm::CountMethod::Mock,
            engine_revision: prepared.engine_revision(),
        })
    }

    fn test_draft_body(request: &ChatRequest) -> String {
        let prompt = request
            .messages
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .map(|m| m.content.as_str())
            .unwrap_or("");
        let path = prompt
            .split("\"path\":\"")
            .nth(1)
            .and_then(|rest| rest.split('"').next())
            .unwrap_or("file");
        path.to_string()
    }

    fn plan_with(results: Vec<(&str, StepStatus, Option<&str>)>) -> Plan {
        let mut plan = Plan {
            goal: "g".into(),
            steps: results
                .into_iter()
                .enumerate()
                .map(|(index, (tool, status, result))| PlanStep {
                    number: index + 1,
                    description: format!("step {index}"),
                    tool: Some(tool.to_string()),
                    parameters: json!({}),
                    status,
                    result: result.map(str::to_string),
                    ..PlanStep::default()
                })
                .collect(),
            remaining: Vec::new(),
            scope: Vec::new(),
            deliverables: Vec::new(),
        };
        plan.renumber();
        plan
    }

    #[test]
    fn a_plan_that_searched_and_never_read_is_weak() {
        let plan = plan_with(vec![(
            "grep",
            StepStatus::Done,
            Some("No matches found"),
        )]);
        assert!(evidence_weakness(&plan, 1, "No matches found").is_some());
    }

    #[test]
    fn a_permission_failure_is_not_a_gap_a_new_plan_can_fill() {
        let mut plan = plan_with(vec![("shell", StepStatus::Failed, None)]);
        plan.steps[0].error =
            Some("run_command is switched off in this workspace.".to_string());
        assert!(evidence_weakness(&plan, 1, "x").is_none());
    }

    #[test]
    fn a_completion_claim_without_a_write_is_replaced() {
        let agent = Agent {
            engine: Arc::new(jynuu_llm::MockEngine::new()),
            registry: Arc::new(ToolRegistry::new(std::env::temp_dir())),
            transport: Arc::new(Transport::new(crate::transport::CollectingSink::new())),
            gate: Arc::new(crate::registry::DenyAll),
            cancel: CancellationToken::new(),
        };
        let plan = plan_with(vec![("read", StepStatus::Done, Some("hello"))]);
        let text = "I created tools_summary.md with the list.\n\nThe file says hello.".to_string();
        let guarded = agent.guard_undone_write(&plan, text);
        assert!(guarded.contains("The file says hello."));
    }

    #[test]
    fn an_organize_run_counts_as_writing_copies() {
        let agent = Agent {
            engine: Arc::new(jynuu_llm::MockEngine::new()),
            registry: Arc::new(ToolRegistry::new(std::env::temp_dir())),
            transport: Arc::new(Transport::new(crate::transport::CollectingSink::new())),
            gate: Arc::new(crate::registry::DenyAll),
            cancel: CancellationToken::new(),
        };
        let plan = plan_with(vec![("organize_files", StepStatus::Done, Some("Organized 3 file(s)"))]);
        let text = "I copied the files into organized/ and saved .jynuu/organize/manifest.json.".to_string();
        assert_eq!(agent.guard_undone_write(&plan, text.clone()), text);
        let mut dry = plan_with(vec![("organize_files", StepStatus::Done, Some("Preview only"))]);
        dry.steps[0].parameters = json!({"path": ".", "dry_run": true});
        let dry_text = "I created organized/Quarterly Budget Review.md.".to_string();
        assert!(agent.guard_undone_write(&dry, dry_text).starts_with("I did not create or change"));
    }

    #[test]
    fn a_true_completion_claim_is_left_alone() {
        let agent = Agent {
            engine: Arc::new(jynuu_llm::MockEngine::new()),
            registry: Arc::new(ToolRegistry::new(std::env::temp_dir())),
            transport: Arc::new(Transport::new(crate::transport::CollectingSink::new())),
            gate: Arc::new(crate::registry::DenyAll),
            cancel: CancellationToken::new(),
        };
        let plan = plan_with(vec![("write", StepStatus::Done, Some("ok"))]);
        let text = "I created NOTES.md.".to_string();
        assert_eq!(agent.guard_undone_write(&plan, text.clone()), text);
    }

    #[test]
    fn the_answer_prompt_starts_with_the_system_message() {
        let agent = Agent {
            engine: Arc::new(jynuu_llm::MockEngine::new()),
            registry: Arc::new(ToolRegistry::new(std::env::temp_dir())),
            transport: Arc::new(Transport::new(crate::transport::CollectingSink::new())),
            gate: Arc::new(crate::registry::DenyAll),
            cancel: CancellationToken::new(),
        };
        let run = AgentRun {
            message: "second question".into(),
            history: vec![
                ChatMessage::user("first question"),
                ChatMessage::assistant("first answer"),
            ],
            preset: jynuu_core::presets::default_preset(),
            mode: "general".into(),
            mode_source: "auto".into(),
            workspace: std::env::temp_dir(),
            data_dir: None,
            session_id: None,
            max_tokens: 1024,
            call_ceiling: None,
            temperature: None,
            reasoning_effort: ReasoningEffort::default(),
            system_prompt: None,
            documents: Vec::new(),
            deck_type: None,
            doc_type: None,
            requested_tools: None,
            code_workspace: false,
            full_access: false,
            run: None,
        };
        let plan = plan_with(vec![("read", StepStatus::Done, Some("hello"))]);
        let request = agent.answer_request(&run, &plan, "evidence", false, TurnClass::Tool, "", &[], 1);
        assert_eq!(request.messages[0].role, "system");
        assert_eq!(request.messages[1].content, "first question");
        assert_eq!(request.messages[2].content, "first answer");
        let last = request.messages.last().unwrap();
        assert_eq!(last.role, "user");
        assert!(last.content.contains("Write the answer now"));
    }

    /// The plan call and the answer call have to open with the same system
    /// message, or the engine cannot reuse what it read while planning. This is
    /// the whole point of splitting the instruction out of the system prompt,
    /// so it is asserted across the two modules rather than in either alone.
    #[test]
    fn the_answer_call_opens_with_the_planners_preamble() {
        let agent = Agent {
            engine: Arc::new(jynuu_llm::MockEngine::new()),
            registry: Arc::new(ToolRegistry::new(std::env::temp_dir())),
            transport: Arc::new(Transport::new(crate::transport::CollectingSink::new())),
            gate: Arc::new(crate::registry::DenyAll),
            cancel: CancellationToken::new(),
        };
        let run = AgentRun {
            message: "second question".into(),
            history: vec![ChatMessage::user("first question")],
            preset: jynuu_core::presets::default_preset(),
            mode: "general".into(),
            mode_source: "auto".into(),
            workspace: std::env::temp_dir(),
            data_dir: None,
            session_id: None,
            max_tokens: 1024,
            call_ceiling: None,
            temperature: None,
            reasoning_effort: ReasoningEffort::default(),
            system_prompt: None,
            documents: Vec::new(),
            deck_type: None,
            doc_type: None,
            requested_tools: None,
            code_workspace: false,
            full_access: false,
            run: None,
        };
        let catalog = "- read_file(path): Read a text file.";
        let profile = agent.engine.info().profile;
        let planned = planner::plan_messages(&PlanInput {
            message: &run.message,
            history: &run.history,
            preset: &run.preset,
            catalog,
            system_prompt: None,
            documents: &[],
            workspace_note: "",
            mode_note: "",
            tool_names: &[],
            class: TurnClass::Tool,
            reasoning_effort: ReasoningEffort::default(),
            step_ceiling: jynuu_core::config::PLAN_STEP_CEILING,
            model: &profile,
        });
        let plan = plan_with(vec![("read", StepStatus::Done, Some("hello"))]);
        let answered =
            agent.answer_request(&run, &plan, "evidence", false, TurnClass::Tool, catalog, &[], 1);

        assert_eq!(
            planned[0].content, answered.messages[0].content,
            "a different system message is a cache miss on the whole catalog"
        );
    }

    /// A level chosen for the message has to reach the answer call too, not
    /// just the plan: a setting that moved one call and left the others would
    /// not mean what the menu says.
    #[test]
    fn the_chosen_effort_reaches_the_answer_call() {
        let agent = Agent {
            engine: Arc::new(jynuu_llm::MockEngine::new()),
            registry: Arc::new(ToolRegistry::new(std::env::temp_dir())),
            transport: Arc::new(Transport::new(crate::transport::CollectingSink::new())),
            gate: Arc::new(crate::registry::DenyAll),
            cancel: CancellationToken::new(),
        };
        let plan = plan_with(vec![("read", StepStatus::Done, Some("hello"))]);

        for effort in ReasoningEffort::all() {
            let run = AgentRun {
                message: "a question".into(),
                history: Vec::new(),
                preset: jynuu_core::presets::default_preset(),
                mode: "general".into(),
                mode_source: "auto".into(),
                workspace: std::env::temp_dir(),
                data_dir: None,
                session_id: None,
                max_tokens: 1024,
                call_ceiling: None,
                temperature: None,
                reasoning_effort: effort,
                system_prompt: None,
                documents: Vec::new(),
                deck_type: None,
                doc_type: None,
                requested_tools: None,
                code_workspace: false,
                full_access: false,
                run: None,
            };
            let request = agent.answer_request(&run, &plan, "evidence", false, TurnClass::Tool, "", &[], 1);
            assert_eq!(
                request.reasoning_effort, effort,
                "the answer must run at the effort the user chose, whatever the turn's class"
            );
            assert_eq!(
                request.thinking_budget,
                Some(effort.thinking_budget())
            );
        }
    }

    fn recorder_agent(
        workspace: &std::path::Path,
    ) -> (Agent, Arc<jynuu_llm::RecordingEngine>) {
        let recorder =
            Arc::new(jynuu_llm::RecordingEngine::new(Arc::new(jynuu_llm::MockEngine::new())));
        let agent = Agent {
            engine: recorder.clone(),
            registry: Arc::new(ToolRegistry::new(workspace)),
            transport: Arc::new(Transport::new(crate::transport::CollectingSink::new())),
            gate: Arc::new(crate::registry::AllowAll),
            cancel: CancellationToken::new(),
        };
        (agent, recorder)
    }

    /// An engine that refuses every direct call, so a turn can only pass when
    /// every call goes through the admission wrapper.
    struct GuardedMock {
        inner: jynuu_llm::MockEngine,
    }

    #[async_trait::async_trait]
    impl jynuu_llm::InferenceEngine for GuardedMock {
        fn name(&self) -> &'static str {
            "guarded-mock"
        }

        fn info(&self) -> jynuu_llm::EngineInfo {
            self.inner.info()
        }

        fn prepare(
            &self,
            request: ChatRequest,
            stream: bool,
        ) -> jynuu_llm::PreparedRequest {
            self.inner.prepare(request, stream)
        }

        async fn measure(
            &self,
            prepared: &jynuu_llm::PreparedRequest,
        ) -> std::result::Result<jynuu_llm::Measurement, jynuu_llm::CountError> {
            self.inner.measure(prepared).await
        }

        async fn chat(&self, _request: ChatRequest) -> Result<jynuu_llm::ChatReply> {
            Err(jynuu_core::LoaderError::Model(
                "unmeasured blocking call".to_string(),
            ))
        }

        async fn chat_stream(
            &self,
            _request: ChatRequest,
            _sink: jynuu_llm::ChunkSink<'_>,
            _cancel: &CancellationToken,
        ) -> Result<jynuu_llm::ChatStats> {
            Err(jynuu_core::LoaderError::Model(
                "unmeasured streamed call".to_string(),
            ))
        }

        async fn chat_measured(
            &self,
            measured: jynuu_llm::MeasuredRequest,
        ) -> Result<jynuu_llm::ChatReply> {
            self.inner.chat_measured(measured).await
        }

        async fn chat_stream_measured(
            &self,
            measured: jynuu_llm::MeasuredRequest,
            sink: jynuu_llm::ChunkSink<'_>,
            cancel: &CancellationToken,
        ) -> Result<jynuu_llm::ChatStats> {
            self.inner.chat_stream_measured(measured, sink, cancel).await
        }

        async fn unload(&self) -> Result<()> {
            self.inner.unload().await
        }
    }

    /// A normal turn cannot bypass admission: the guarded engine rejects any
    /// call that did not arrive with its measured payload.
    #[tokio::test]
    async fn context_admission_keeps_a_turn_on_the_measured_path() {
        use crate::transport::CollectingSink;
        use crate::AllowAll;
        let workspace = std::env::temp_dir().join(format!(
            "jynuu-admission-turn-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::create_dir_all(&workspace);
        let agent = Agent {
            engine: Arc::new(GuardedMock {
                inner: jynuu_llm::MockEngine::new(),
            }),
            registry: Arc::new(ToolRegistry::new(&workspace)),
            transport: Arc::new(Transport::new(CollectingSink::new())),
            gate: Arc::new(AllowAll),
            cancel: CancellationToken::new(),
        };
        let run = AgentRun {
            message: "What is in this folder?".into(),
            history: Vec::new(),
            preset: jynuu_core::presets::default_preset(),
            mode: "general".into(),
            mode_source: "auto".into(),
            workspace: workspace.clone(),
            data_dir: None,
            session_id: None,
            max_tokens: 1024,
            call_ceiling: Some(4),
            temperature: None,
            reasoning_effort: ReasoningEffort::default(),
            system_prompt: None,
            documents: Vec::new(),
            deck_type: None,
            doc_type: None,
            requested_tools: None,
            code_workspace: false,
            full_access: false,
            run: None,
        };
        let result = agent.run(run).await.expect("the guarded turn runs");
        assert!(!result.text.is_empty());
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// An engine that plans one step, then asks for one more when it answers.
    ///
    /// It is the shape of the model-requested re-plan: the answer call comes
    /// back with `NEED_MORE_EVIDENCE` instead of prose, and the turn is supposed
    /// to add the step the model named and *run it* before answering again.
    struct NeedMoreEngine {
        plan_calls: std::sync::Mutex<usize>,
        answer_calls: std::sync::Mutex<usize>,
    }

    #[async_trait::async_trait]
    impl jynuu_llm::InferenceEngine for NeedMoreEngine {
        fn name(&self) -> &'static str {
            "need-more"
        }

        fn info(&self) -> jynuu_llm::EngineInfo {
            test_engine_info()
        }

        async fn measure(
            &self,
            prepared: &jynuu_llm::PreparedRequest,
        ) -> std::result::Result<jynuu_llm::Measurement, jynuu_llm::CountError> {
            test_measure(prepared)
        }

        async fn chat(&self, request: ChatRequest) -> Result<jynuu_llm::ChatReply> {
            let text = match request.purpose {
                jynuu_llm::Purpose::Plan => {
                    let mut calls =
                        self.plan_calls.lock().unwrap_or_else(|p| p.into_inner());
                    *calls += 1;
                    if *calls == 1 {
                        json!({
                            "goal": "read both files",
                            "steps": [
                                {"description": "Read first.txt", "tool": "read",
                                 "parameters": {"path": "first.txt"}},
                                {"description": "Answer", "tool": null, "parameters": {}}
                            ]
                        })
                        .to_string()
                    } else {
                        // The re-plan: one step, which is what `extend_plan`
                        // reads.
                        json!({
                            "tool": "read",
                            "parameters": {"path": "second.txt"},
                            "description": "Read second.txt"
                        })
                        .to_string()
                    }
                }
                jynuu_llm::Purpose::Answer => {
                    let mut calls =
                        self.answer_calls.lock().unwrap_or_else(|p| p.into_inner());
                    *calls += 1;
                    if *calls == 1 {
                        "I need one more file.\nNEED_MORE_EVIDENCE: {\"reason\": \"second.txt was \
                         never read\"}"
                            .to_string()
                    } else {
                        "Both files are read: final answer.".to_string()
                    }
                }
                _ => "{}".to_string(),
            };
            Ok(jynuu_llm::ChatReply {
                text,
                reasoning: String::new(),
                stats: jynuu_llm::ChatStats::default(),
            })
        }

        async fn chat_stream(
            &self,
            request: ChatRequest,
            sink: jynuu_llm::ChunkSink<'_>,
            _cancel: &CancellationToken,
        ) -> Result<jynuu_llm::ChatStats> {
            let reply = self.chat(request).await?;
            sink(jynuu_llm::StreamChunk::Token(reply.text));
            Ok(jynuu_llm::ChatStats::default())
        }

        async fn unload(&self) -> Result<()> {
            Ok(())
        }
    }

    /// An engine with one plan and a script of repairs: enough to drive the
    /// ladder and the guard without a model.
    struct ScriptEngine {
        plan: serde_json::Value,
        repairs: std::sync::Mutex<Vec<String>>,
        planned: std::sync::Mutex<bool>,
        /// What a re-plan is answered with: one step, or nothing.
        replan: Option<serde_json::Value>,
        /// A queue of re-plan steps, taking precedence over `replan` when non-empty.
        replans: std::sync::Mutex<Vec<serde_json::Value>>,
        /// What each progress review is answered with, in order. Empty means
        /// `{}`, which is no usable verdict and keeps the structural stall.
        reviews: std::sync::Mutex<Vec<String>>,
        /// What each answer call says, in order. Empty means "final answer".
        answers: std::sync::Mutex<Vec<String>>,
        /// Answer the plan call with `plan` every time, however often it is
        /// asked. A model that has read the request and judged it too large
        /// does not change its mind because it was asked again in the same
        /// words; only a smaller ask can move it, and that is what this
        /// reproduces.
        refuse: bool,
        /// The user prompt of every plan call, in order, so a test can read
        /// what the second and third asks actually said.
        plan_prompts: std::sync::Mutex<Vec<String>>,
        /// The prompt of every non-plan/repair call, so a test can see the
        /// evidence page the answer call was handed.
        answer_prompts: std::sync::Mutex<Vec<String>>,
        /// How many repair calls the engine was asked for.
        repair_calls: std::sync::atomic::AtomicUsize,
    }

    impl ScriptEngine {
        fn new(plan: serde_json::Value, repairs: &[&str]) -> Self {
            Self {
                plan,
                repairs: std::sync::Mutex::new(repairs.iter().map(|r| r.to_string()).collect()),
                planned: std::sync::Mutex::new(false),
                replan: None,
                replans: std::sync::Mutex::new(Vec::new()),
                reviews: std::sync::Mutex::new(Vec::new()),
                answers: std::sync::Mutex::new(Vec::new()),
                refuse: false,
                plan_prompts: std::sync::Mutex::new(Vec::new()),
                answer_prompts: std::sync::Mutex::new(Vec::new()),
                repair_calls: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn repair_calls(&self) -> usize {
            self.repair_calls.load(std::sync::atomic::Ordering::Relaxed)
        }

        /// A planner that refuses the size of the request every time it is
        /// asked, which is the case the retry ladder has to give up on.
        fn refusing(plan: serde_json::Value) -> Self {
            let mut engine = Self::new(plan, &[]);
            engine.refuse = true;
            engine
        }

        fn replanning(mut self, step: serde_json::Value) -> Self {
            self.replan = Some(step);
            self
        }

        /// A queue of re-plan steps, one per round.
        fn replanning_steps(mut self, steps: &[serde_json::Value]) -> Self {
            self.replans =
                std::sync::Mutex::new(steps.iter().cloned().collect());
            self
        }

        /// The progress reviewer's replies, one per review call.
        fn reviews(mut self, reviews: &[&str]) -> Self {
            self.reviews =
                std::sync::Mutex::new(reviews.iter().map(|r| r.to_string()).collect());
            self
        }

        fn answers(mut self, answers: &[&str]) -> Self {
            self.answers =
                std::sync::Mutex::new(answers.iter().map(|a| a.to_string()).collect());
            self
        }

        fn plan_prompts(&self) -> Vec<String> {
            self.plan_prompts
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone()
        }

        fn answer_prompts(&self) -> Vec<String> {
            self.answer_prompts
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone()
        }
    }

    #[async_trait::async_trait]
    impl jynuu_llm::InferenceEngine for ScriptEngine {
        fn name(&self) -> &'static str {
            "script"
        }

        fn info(&self) -> jynuu_llm::EngineInfo {
            test_engine_info()
        }

        async fn measure(
            &self,
            prepared: &jynuu_llm::PreparedRequest,
        ) -> std::result::Result<jynuu_llm::Measurement, jynuu_llm::CountError> {
            test_measure(prepared)
        }

        async fn chat(&self, request: ChatRequest) -> Result<jynuu_llm::ChatReply> {
            let text = match request.purpose {
                jynuu_llm::Purpose::Plan => {
                    // The prompt is what the retry ladder changes, so it is
                    // read off the wire rather than inferred from the reply.
                    let prompt = request
                        .messages
                        .last()
                        .map(|message| message.content.clone())
                        .unwrap_or_default();
                    self.plan_prompts
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .push(prompt);
                    let mut planned = self.planned.lock().unwrap_or_else(|p| p.into_inner());
                    if *planned && !self.refuse {
                        // A re-plan asks for one step; answering with the full
                        // plan object is a refusal to add anything, which is
                        // what a scripted engine should do when it has no step
                        // to offer.
                        let mut replans =
                            self.replans.lock().unwrap_or_else(|p| p.into_inner());
                        if !replans.is_empty() {
                            replans.remove(0).to_string()
                        } else {
                            self.replan
                                .as_ref()
                                .map(|step| step.to_string())
                                .unwrap_or_else(|| "{}".to_string())
                        }
                    } else {
                        *planned = true;
                        self.plan.to_string()
                    }
                }
                jynuu_llm::Purpose::Assess => {
                    let mut reviews =
                        self.reviews.lock().unwrap_or_else(|p| p.into_inner());
                    if reviews.is_empty() {
                        "{}".to_string()
                    } else {
                        reviews.remove(0)
                    }
                }
                jynuu_llm::Purpose::Repair => {
                    self.repair_calls
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let mut repairs = self.repairs.lock().unwrap_or_else(|p| p.into_inner());
                    if repairs.is_empty() {
                        "{}".to_string()
                    } else {
                        repairs.remove(0)
                    }
                }
                _ => {
                    let prompt = request
                        .messages
                        .last()
                        .map(|message| message.content.clone())
                        .unwrap_or_default();
                    self.answer_prompts
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .push(prompt);
                    let mut answers = self.answers.lock().unwrap_or_else(|p| p.into_inner());
                    if answers.is_empty() {
                        "final answer".to_string()
                    } else {
                        answers.remove(0)
                    }
                }
            };
            Ok(jynuu_llm::ChatReply {
                text,
                reasoning: String::new(),
                stats: jynuu_llm::ChatStats::default(),
            })
        }

        async fn chat_stream(
            &self,
            request: ChatRequest,
            sink: jynuu_llm::ChunkSink<'_>,
            _cancel: &CancellationToken,
        ) -> Result<jynuu_llm::ChatStats> {
            let reply = self.chat(request).await?;
            sink(jynuu_llm::StreamChunk::Token(reply.text));
            Ok(jynuu_llm::ChatStats::default())
        }

        async fn unload(&self) -> Result<()> {
            Ok(())
        }
    }

    fn script_agent(workspace: &std::path::Path, engine: Arc<ScriptEngine>) -> Agent {
        Agent {
            engine,
            registry: Arc::new(ToolRegistry::new(workspace)),
            transport: Arc::new(Transport::new(crate::transport::CollectingSink::new())),
            gate: Arc::new(crate::registry::AllowAll),
            cancel: CancellationToken::new(),
        }
    }

    /// The draft validator from the recorded run: a `.py` file written as one
    /// prose line, and a test file that stops mid-definition at the draft
    /// ceiling. Both are refused before they reach disk; a complete file is not.
    #[test]
    fn a_body_that_stops_mid_identifier_is_refused_before_it_is_written() {
        let desc = "Write the invoice service";
        let prose = "This module implements the invoice service storage layer and CLI";
        let reason = body_problem(desc, "cli.py", prose).expect("one prose line is not a .py file");
        assert!(reason.contains("prose"), "{reason}");

        let truncated = "import unittest\n\nclass T(unittest.TestCase):\n    def test_data_survives_a_new_service_on_the";
        let reason =
            body_problem(desc, "tests/test_x.py", truncated).expect("a def with no colon is truncated");
        assert!(reason.contains("stops mid-definition"), "{reason}");

        let unbalanced = "def add(a, b):\n    return (a + b\n";
        let reason = body_problem(desc, "maths.py", unbalanced).expect("an unclosed bracket");
        assert!(reason.contains("looks truncated"), "{reason}");

        let repeated = body_problem(
            "Write notes.txt with the greeting line for the team",
            "notes.txt",
            "Write notes.txt with the greeting line for the team",
        );
        assert!(repeated.is_some(), "the description is not a file body");

        let good = "import unittest\n\nclass T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(1 + 1, 2)\n";
        assert!(body_problem(desc, "tests/test_x.py", good).is_none());
        assert!(body_problem(desc, "notes.txt", "a short note").is_none());
    }

    /// A planned edit whose `oldString` differs from the file only by trailing
    /// whitespace applies as written: `prepare_edit` dry-runs the ported
    /// matcher, accepts it, and spends no repair call.
    #[tokio::test]
    async fn a_planned_edit_with_whitespace_drift_runs_without_a_repair_call() {
        let workspace =
            std::env::temp_dir().join(format!("jynuu-drift-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        std::fs::write(
            workspace.join("src.rs"),
            "fn a() {\n    let x = 1;   \n    let y = 2;  \n}\n",
        )
        .expect("a file");
        let engine = Arc::new(ScriptEngine::new(
            json!({
                "goal": "fix the values in src.rs",
                "steps": [
                    {"description": "Update the two assignments", "tool": "edit",
                     "parameters": {"path": "src.rs",
                                    "oldString": "    let x = 1;\n    let y = 2;",
                                    "newString": "    let x = 10;\n    let y = 20;"}},
                    {"description": "Answer", "tool": null, "parameters": {}}
                ]
            }),
            &[],
        ));
        let agent = script_agent(&workspace, engine.clone());

        let result = agent
            .run(run_for("fix src.rs", &workspace))
            .await
            .expect("the turn completes");

        let body = std::fs::read_to_string(workspace.join("src.rs")).expect("the file");
        assert_eq!(body, "fn a() {\n    let x = 10;\n    let y = 20;\n}\n");
        let plan = result.plan.expect("the turn has a plan");
        let edit = plan
            .steps
            .iter()
            .find(|step| step.tool.as_deref() == Some("edit"))
            .expect("the planned edit");
        assert_eq!(edit.status, StepStatus::Done, "{:?}", edit.error);
        assert_eq!(edit.attempts, 1);
        assert_eq!(engine.repair_calls(), 0, "a tolerant match needs no repair call");
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// An `oldString` that is really absent still triggers the one repair ask
    /// with the file's own text, and the repaired edit lands.
    #[tokio::test]
    async fn an_edit_whose_old_string_is_absent_still_asks_for_a_repaired_edit() {
        let workspace =
            std::env::temp_dir().join(format!("jynuu-repair-edit-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        std::fs::write(workspace.join("src.rs"), "fn a() {\n    let x = 1;\n}\n").expect("a file");
        let engine = Arc::new(ScriptEngine::new(
            json!({
                "goal": "fix the value in src.rs",
                "steps": [
                    {"description": "Update the assignment", "tool": "edit",
                     "parameters": {"path": "src.rs",
                                    "oldString": "let zzz = 9;",
                                    "newString": "let x = 2;"}},
                    {"description": "Answer", "tool": null, "parameters": {}}
                ]
            }),
            &["{\"path\": \"src.rs\", \"oldString\": \"let x = 1;\", \"newString\": \"let x = 2;\"}"],
        ));
        let agent = script_agent(&workspace, engine.clone());

        let result = agent
            .run(run_for("fix src.rs", &workspace))
            .await
            .expect("the turn completes");

        let body = std::fs::read_to_string(workspace.join("src.rs")).expect("the file");
        assert!(body.contains("let x = 2;"), "{body}");
        assert_eq!(engine.repair_calls(), 1, "one repair ask for the absent anchor");
        let plan = result.plan.expect("the turn has a plan");
        let edit = plan
            .steps
            .iter()
            .find(|step| step.tool.as_deref() == Some("edit"))
            .expect("the planned edit");
        assert_eq!(edit.status, StepStatus::Done, "{:?}", edit.error);
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A drafted `new_string` that repeats the step description is re-drafted
    /// once and then refused, never written into the file.
    #[tokio::test]
    async fn a_new_string_that_repeats_the_description_is_redrafted_or_refused() {
        let workspace =
            std::env::temp_dir().join(format!("jynuu-draft-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        std::fs::write(workspace.join("src.rs"), "let x = 1;\n").expect("a file");
        let desc = "Replace the assignment with the corrected formula";
        let engine = Arc::new(ScriptEngine::new(json!({}), &[]).answers(&[desc, desc]));
        let agent = script_agent(&workspace, engine);
        let run = run_for("fix src.rs", &workspace);
        let mut plan = plan_with(vec![("edit", StepStatus::Pending, None)]);
        plan.steps[0].description = desc.into();
        plan.steps[0].parameters = json!({"path": "src.rs", "oldString": "let x = 1;"});

        let mut drafts = 0usize;
        let drafted = agent
            .draft_step(
                &agent.engine,
                &mut plan,
                0,
                &run,
                &mut drafts,
                &mut crate::context::Epoch::new(),
                &mut Vec::new(),
                &std::collections::HashMap::new(),
            )
            .await
            .expect("the draft runs");

        assert!(!drafted, "a description repeated as new_string is not accepted");
        assert!(plan.steps[0].parameters.get("newString").is_none());
        assert_eq!(drafts, 1, "one step drafted, with a retry inside it");
        let _ = std::fs::remove_dir_all(&workspace);
    }

    #[test]
    fn description_problem_only_rejects_a_repeated_long_description() {
        let desc = "Replace the return statement with the corrected formula";
        assert!(description_problem(desc, desc).is_some());
        assert!(description_problem(desc, "    return a + b").is_none());
        assert!(description_problem("short", "short").is_none());
    }

    /// A job that cannot succeed stops after `RETRIES_PER_JOB` attempts, and the
    /// report says how many it took. Without the bound a rewrite that keeps
    /// changing one parameter keeps buying calls.
    #[tokio::test]
    async fn a_job_that_never_succeeds_fails_after_three_attempts() {
        let workspace =
            std::env::temp_dir().join(format!("jynuu-ladder-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        let engine = Arc::new(ScriptEngine::new(
            json!({
                "goal": "read a file that is not there",
                "steps": [
                    {"description": "Read missing.txt", "tool": "read",
                     "parameters": {"path": "missing.txt"}},
                    {"description": "Answer", "tool": null, "parameters": {}}
                ]
            }),
            // Each rewrite names a different missing file, so the ladder keeps
            // climbing instead of stopping at "the same call again".
            &["{\"path\": \"also-missing.txt\"}", "{\"path\": \"still-missing.txt\"}"],
        ));
        let agent = script_agent(&workspace, engine);

        let result = agent
            .run(run_for("Read missing.txt", &workspace))
            .await
            .expect("the turn completes");

        let plan = result.plan.expect("the turn has a plan");
        let step = plan
            .steps
            .iter()
            .find(|step| step.tool.as_deref() == Some("read"))
            .expect("the planned step");
        assert_eq!(step.status, StepStatus::Failed);
        assert_eq!(step.attempts, RETRIES_PER_JOB, "three attempts, no more");
        assert!(
            result.report.contains("after 3 attempts"),
            "the report says how many attempts bought the failure: {}",
            result.report
        );
        assert_eq!(
            result.steps.iter().filter(|row| row.kind == "tool_result").count(),
            RETRIES_PER_JOB as usize,
            "each attempt is one call and one row"
        );

        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// The anchor problem, as a test. The plan cannot know what the file
    /// contains, so it names step 1's result instead of guessing it, and the
    /// edit lands on the first attempt. The failure this replaces was 68 steps
    /// dead on "`oldString` was not found".
    ///
    /// Step 1 is a `shell` print rather than a `read`: a read result is a
    /// numbered page (`1: ` prefixes and a header), so its text is not the
    /// file's bytes; a command's stdout is.
    #[tokio::test]
    async fn a_step_that_binds_to_an_earlier_result_does_not_guess_the_anchor() {
        let workspace = std::env::temp_dir().join(format!("jynuu-bind-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        std::fs::write(workspace.join("build01.txt"), "build 01 start\n").expect("a file");
        let print = if cfg!(windows) {
            "Get-Content build01.txt"
        } else {
            "cat build01.txt"
        };

        let engine = Arc::new(ScriptEngine::new(
            json!({
                "goal": "append a line to build01.txt",
                "steps": [
                    {"description": "Print build01.txt", "tool": "shell",
                     "parameters": {"command": print}},
                    {"description": "Append built v2", "tool": "edit",
                     "parameters": {"path": "build01.txt",
                                    "oldString": "STEP_1.result#L1",
                                    "newString": "STEP_1.result#L1\nbuilt v2"}},
                    {"description": "Answer", "tool": null, "parameters": {}}
                ]
            }),
            // No rewrite is scripted: a bound step must not spend one.
            &[],
        ));
        let agent = script_agent(&workspace, engine);

        let result = agent
            .run(run_for("Append built v2 to build01.txt", &workspace))
            .await
            .expect("the turn completes");

        let body = std::fs::read_to_string(workspace.join("build01.txt")).expect("the file");
        assert!(body.contains("built v2"), "{body}");

        let plan = result.plan.expect("the turn has a plan");
        let edit = plan
            .steps
            .iter()
            .find(|step| step.tool.as_deref() == Some("edit"))
            .expect("the planned edit");
        assert_eq!(edit.status, StepStatus::Done, "{:?}", edit.error);
        assert_eq!(edit.attempts, 1, "the anchor was data, so no rewrite was needed");
        // The plan still carries the reference, so a re-run resolves it again.
        assert_eq!(edit.parameters["oldString"], "STEP_1.result#L1");

        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A reference that cannot be resolved fails the step without running it
    /// and without a rewrite: the data is missing, and a rewrite cannot make it.
    #[tokio::test]
    async fn a_reference_to_a_step_that_failed_stops_the_step() {
        let workspace = std::env::temp_dir().join(format!("jynuu-bind-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).expect("a workspace");

        let engine = Arc::new(ScriptEngine::new(
            json!({
                "goal": "append to a file that is not there",
                "steps": [
                    {"description": "Read missing.txt", "tool": "read",
                     "parameters": {"path": "missing.txt"}},
                    {"description": "Append built v2", "tool": "edit",
                     "parameters": {"path": "missing.txt",
                                    "oldString": "STEP_1.result",
                                    "newString": "STEP_1.result\nbuilt v2"}},
                    {"description": "Answer", "tool": null, "parameters": {}}
                ]
            }),
            &[],
        ));
        let agent = script_agent(&workspace, engine);

        let result = agent
            .run(run_for("Append built v2 to missing.txt", &workspace))
            .await
            .expect("the turn completes");

        let plan = result.plan.expect("the turn has a plan");
        let edit = plan
            .steps
            .iter()
            .find(|step| step.tool.as_deref() == Some("edit"))
            .expect("the planned edit");
        assert_eq!(edit.status, StepStatus::Failed);
        assert_eq!(edit.attempts, 0, "the step never ran");
        let error = edit.error.clone().unwrap_or_default();
        assert!(error.contains("did not finish"), "{error}");
        assert!(
            !workspace.join("missing.txt").exists(),
            "an unresolved reference must not write the literal text"
        );

        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A bound step is not rewritten. The ladder exists to invent arguments a
    /// model could not know; a reference is already the data, so a rewrite
    /// would spend a model call to fail the same way.
    #[tokio::test]
    async fn a_repair_never_replaces_a_reference() {
        let workspace = std::env::temp_dir().join(format!("jynuu-bind-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        std::fs::write(workspace.join("build01.txt"), "build 01 start\n").expect("a file");

        let engine = Arc::new(ScriptEngine::new(
            json!({
                "goal": "append to a path that is not there",
                "steps": [
                    {"description": "Read build01.txt", "tool": "read",
                     "parameters": {"path": "build01.txt"}},
                    {"description": "Append built v2", "tool": "edit",
                     "parameters": {"path": "elsewhere.txt",
                                    "oldString": "STEP_1.result",
                                    "newString": "STEP_1.result\nbuilt v2"}},
                    {"description": "Answer", "tool": null, "parameters": {}}
                ]
            }),
            // A rewrite is scripted, and it would fix the path.
            &["{\"path\": \"build01.txt\", \"old_string\": \"build 01 start\", \"new_string\": \"build 01 start\\nbuilt v2\"}"],
        ));
        let agent = script_agent(&workspace, engine);

        let result = agent
            .run(run_for("Append built v2 to build01.txt", &workspace))
            .await
            .expect("the turn completes");

        let plan = result.plan.expect("the turn has a plan");
        let edit = plan
            .steps
            .iter()
            .find(|step| step.tool.as_deref() == Some("edit"))
            .unwrap_or_else(|| panic!("no edit step in {:#?}", plan.steps));
        assert_eq!(edit.attempts, 1, "a bound step is not rewritten");
        assert_eq!(edit.parameters["path"], "elsewhere.txt");

        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// The h1 case, as a test. The plan reads and never writes, and the turn
    /// used to answer honestly about a file nobody said was owed. Naming the
    /// deliverable makes that a failure instead of a clean turn.
    #[tokio::test]
    async fn a_run_that_owes_a_file_and_writes_none_says_so() {
        let workspace = std::env::temp_dir().join(format!("jynuu-owe-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        std::fs::write(workspace.join("doc01.md"), "marker01 is the key term\n").expect("a file");

        let engine = Arc::new(ScriptEngine::new(
            json!({
                "goal": "summarise the docs into report.md",
                "deliverables": [{"path": "report.md", "note": "one line per file"}],
                "steps": [
                    {"description": "Read doc01.md", "tool": "read",
                     "parameters": {"path": "doc01.md"}},
                    {"description": "Answer", "tool": null, "parameters": {}}
                ]
            }),
            &[],
        ));
        let agent = script_agent(&workspace, engine);

        let result = agent
            .run(run_for("Read doc01.md and write report.md", &workspace))
            .await
            .expect("the turn completes");

        assert!(
            result.report.contains("Not produced: report.md"),
            "the reply has to name what was owed: {}",
            result.report
        );
        assert!(
            !workspace.join("report.md").exists(),
            "nothing may be written on a deliverable's behalf"
        );

        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// The contract is what the reply admits to, and it is saved with the run.
    /// A resumed turn then reads the items the request still owes instead of a
    /// plan's leftovers - and an owed file nobody wrote makes the run failed,
    /// not a clean answer.
    #[tokio::test]
    async fn a_run_saves_the_contract_it_ends_with() {
        let workspace =
            std::env::temp_dir().join(format!("jynuu-contract-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        std::fs::write(workspace.join("doc01.md"), "marker01 is the key term\n").expect("a file");
        let request = "Read doc01.md and write report.md";

        let engine = Arc::new(ScriptEngine::new(
            json!({
                "goal": "summarise the docs into report.md",
                "deliverables": [{"path": "report.md", "note": "one line per file"}],
                "steps": [
                    {"description": "Read doc01.md", "tool": "read",
                     "parameters": {"path": "doc01.md"}},
                    {"description": "Answer", "tool": null, "parameters": {}}
                ]
            }),
            &[],
        ));
        let agent = script_agent(&workspace, engine);
        let runs =
            std::env::temp_dir().join(format!("jynuu-contract-runs-{}", uuid::Uuid::new_v4()));
        let mut run = run_for(request, &workspace);
        run.run = Some(crate::run_state::Active::new(
            &runs,
            crate::run_state::RunState::begin("run_contract", None, request),
        ));

        let result = agent.run(run).await.expect("the turn completes");

        assert!(
            result.report.contains("Requirements: 1 of 2 satisfied"),
            "the read is done and the file is owed: {}",
            result.report
        );
        assert!(
            result.report.contains("[2] report.md - one line per file (pending: no step wrote it)"),
            "the file the request named is named back: {}",
            result.report
        );

        let saved = crate::run_state::load(&runs, "run_contract").expect("the run is saved");
        assert_eq!(
            saved.status,
            crate::run_state::RunStatus::Failed,
            "a requirement left owed is a failed run"
        );
        let contract = saved.contract.expect("the contract is saved with the run");
        assert_eq!(contract.request, request, "the user's words, verbatim");
        assert!(
            contract.requirements.iter().any(|item| item.text.starts_with("report.md")),
            "the deliverable is one of its items: {contract:?}"
        );

        let _ = std::fs::remove_dir_all(&workspace);
        let _ = std::fs::remove_dir_all(&runs);
    }

    /// The call after `RETRIES_PER_JOB` identical failures is refused *before*
    /// the environment is asked. The tool has answered three times; a fourth
    /// call costs the same and cannot learn anything.
    ///
    /// The bound and the refusal are the same number seen twice: three attempts
    /// run (the plan's, and two rewrites), and the call that would be the fourth
    /// never leaves the process.
    #[tokio::test]
    async fn the_call_after_three_identical_failures_is_refused() {
        let workspace =
            std::env::temp_dir().join(format!("jynuu-loop-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        let step = json!({"description": "Read missing.txt", "tool": "read",
                          "parameters": {"path": "missing.txt"}});
        let engine = Arc::new(ScriptEngine::new(
            json!({
                "goal": "read the same missing file four times",
                "steps": [step.clone(), step.clone(), step.clone(), step,
                          {"description": "Answer", "tool": null, "parameters": {}}]
            }),
            // The rewrite comes back identical, so the ladder stops at "the
            // same call again" and the third *step* is what reaches the guard.
            &[],
        ));
        let agent = script_agent(&workspace, engine);

        let result = agent
            .run(run_for("Read missing.txt three times", &workspace))
            .await
            .expect("the turn completes");

        let plan = result.plan.expect("the turn has a plan");
        let steps: Vec<&PlanStep> = plan
            .steps
            .iter()
            .filter(|step| step.tool.as_deref() == Some("read"))
            .collect();
        assert_eq!(steps.len(), 4, "the plan asked for four");
        assert_eq!(
            result.steps.iter().filter(|row| row.kind == "tool_result").count(),
            RETRIES_PER_JOB as usize,
            "the fourth call never reached the environment: {:?}",
            result
                .steps
                .iter()
                .filter(|row| row.kind == "tool_result")
                .map(|row| row.content.clone())
                .collect::<Vec<_>>()
        );
        assert_eq!(steps[3].status, StepStatus::Failed);
        let reason = steps[3].error.clone().unwrap_or_default();
        assert!(reason.contains("not being run again"), "{reason}");
        assert!(reason.contains("already failed 3 times"), "{reason}");
        assert!(
            result.report.contains("not being run again"),
            "the report names the refusal: {}",
            result.report
        );
        // The advice is not decoration: it is the one sentence that tells the
        // reader a retry is happening, and it is said once per call - before
        // the attempt that follows it, not on every attempt. The refusal is a
        // different sentence and is counted separately.
        let advice: Vec<&str> = result
            .steps
            .iter()
            .filter(|row| row.kind == "notice" && row.content.contains("running it once more"))
            .map(|row| row.content.as_str())
            .collect();
        assert_eq!(advice.len(), 1, "one sentence per call: {advice:?}");
        assert!(
            advice[0].contains("already failed 2 times"),
            "the sentence names the count: {}",
            advice[0]
        );
        let refusals: Vec<&str> = result
            .steps
            .iter()
            .filter(|row| row.kind == "notice" && row.content.contains("Refused step"))
            .map(|row| row.content.as_str())
            .collect();
        assert_eq!(refusals.len(), 1, "the refusal is kept with the turn too");

        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// Five steps that only look are a run that has stopped deciding, and the
    /// nudge reaches the reader - once. The counter belongs to the guard; this
    /// is the wiring that turns it into a sentence in the timeline, and a nudge
    /// per read would be noise on a plan that legitimately reads six files.
    #[tokio::test]
    async fn a_run_of_reads_is_nudged_once() {
        let workspace =
            std::env::temp_dir().join(format!("jynuu-look-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        let mut steps = Vec::new();
        for index in 0..6 {
            let name = format!("note{index}.txt");
            std::fs::write(workspace.join(&name), format!("line {index}\n")).expect("a file");
            steps.push(json!({
                "description": format!("Read {name}"),
                "tool": "read",
                "parameters": {"path": name}
            }));
        }
        steps.push(json!({"description": "Answer", "tool": null, "parameters": {}}));
        let engine = Arc::new(ScriptEngine::new(
            json!({"goal": "read six notes", "steps": steps}),
            &[],
        ));
        let agent = script_agent(&workspace, engine);

        let result = agent
            .run(run_for(
                "Read note0.txt through note5.txt and tell me what they say.",
                &workspace,
            ))
            .await
            .expect("the turn completes");

        let nudges: Vec<&str> = result
            .steps
            .iter()
            .filter(|row| row.kind == "notice" && row.content.contains("only looked"))
            .map(|row| row.content.as_str())
            .collect();
        assert_eq!(nudges.len(), 1, "one nudge, not one per read: {nudges:?}");
        assert_eq!(
            result
                .steps
                .iter()
                .filter(|row| row.kind == "tool_result" && row.success == Some(true))
                .count(),
            6,
            "the nudge is advice; every read still ran"
        );

        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A run that keeps adding steps and finishing none stops re-planning and
    /// answers with what it has. Two rounds that bought nothing are not going to
    /// make the third one work.
    #[tokio::test]
    async fn a_stalled_run_stops_and_reports() {
        let workspace =
            std::env::temp_dir().join(format!("jynuu-stall-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        std::fs::write(workspace.join("first.txt"), "one\n").expect("a file");

        let need_more = "I need more.\nNEED_MORE_EVIDENCE: {\"reason\": \"missing.txt was never read\"}";
        let engine = Arc::new(
            ScriptEngine::new(
                json!({
                    "goal": "read two files",
                    "steps": [
                        {"description": "Read first.txt", "tool": "read",
                         "parameters": {"path": "first.txt"}},
                        {"description": "Answer", "tool": null, "parameters": {}}
                    ]
                }),
                &[],
            )
            // Every re-plan adds a step that cannot succeed: the file is not
            // there, so the round finishes nothing.
            .replanning(json!({
                "tool": "read",
                "parameters": {"path": "missing.txt"},
                "description": "Read missing.txt"
            }))
            // The third answer is the one that counts: the stall is detected
            // before it, so no further round is bought and the run answers.
            .answers(&[need_more, need_more, "final answer"]),
        );
        let agent = script_agent(&workspace, engine);

        let result = agent
            .run(run_for("Read first.txt and missing.txt and tell me what they say.", &workspace))
            .await
            .expect("the turn completes");

        assert!(
            result.text.contains("final answer"),
            "the run answered with what it had: {}",
            result.text
        );
        assert!(
            result
                .steps
                .iter()
                .any(|row| row.kind == "notice" && row.content.contains("added no finished step")),
            "the timeline says why it stopped re-planning: {:?}",
            result
                .steps
                .iter()
                .filter(|row| row.kind == "notice")
                .map(|row| row.content.clone())
                .collect::<Vec<_>>()
        );
        let added = result
            .plan
            .expect("the turn has a plan")
            .steps
            .iter()
            .filter(|step| step.added_in_replan.is_some())
            .count();
        assert_eq!(
            added, STALL_ROUNDS as usize,
            "two rounds were bought and the third was not"
        );

        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// The recitation is built for one call and thrown away: it is the last
    /// thing the answer reads, and it is not a message in the history
    /// afterwards. A copy kept there is a second copy of the goal, and the copy
    /// is the one the next turn would believe.
    #[tokio::test]
    async fn the_recitation_is_not_stored_in_history() {
        let workspace =
            std::env::temp_dir().join(format!("jynuu-recite-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        let engine = Arc::new(ScriptEngine::new(json!({}), &[]));
        let agent = script_agent(&workspace, engine);

        let mut run = run_for("Append reviewed to every doc.", &workspace);
        run.history = vec![ChatMessage::user("an earlier turn")];
        let before = run.history.clone();
        let plan = Plan {
            goal: "append reviewed to every doc".into(),
            steps: vec![
                PlanStep {
                    number: 1,
                    description: "append to a.md".into(),
                    tool: Some("append_line".into()),
                    parameters: json!({"path": "a.md", "line": "reviewed"}),
                    status: StepStatus::Done,
                    ..PlanStep::default()
                },
                PlanStep { number: 2, description: "Say what was appended".into(), ..PlanStep::default() },
            ],
            ..Plan::default()
        };

        let request =
            agent.answer_request(&run, &plan, "evidence", false, TurnClass::Tool, "", &[], 2);

        let last = request.messages.last().expect("a user turn");
        assert_eq!(last.role, "user");
        assert!(
            last.content.trim_end().ends_with("This is attempt 2."),
            "the recitation is the last thing the call reads: {}",
            last.content
        );
        assert!(last.content.contains("1 of 1 step(s) done"), "{}", last.content);
        assert!(
            last.content.contains("append reviewed to every doc"),
            "the goal is restated where it cannot drift: {}",
            last.content
        );
        assert_eq!(run.history.len(), before.len(), "the recitation was not stored");
        assert_eq!(run.history[0].content, before[0].content);
        assert_eq!(request.messages.len(), 3, "system, the history, the turn - and nothing else");

        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// The step a re-plan paid for must run before the answer is tried again.
    ///
    /// It did not. `extend_plan` retires the answer step as `Superseded` and
    /// appends the new step, then the loop re-entered on the *retired* answer
    /// step and answered from the same evidence the gap was about - so a model
    /// asking for one more file got the same answer twice and the step it named
    /// never ran. The loop now skips a step that is already finished.
    #[tokio::test]
    async fn a_replanned_step_runs_before_the_answer_is_tried_again() {
        let workspace =
            std::env::temp_dir().join(format!("jynuu-replan-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        std::fs::write(workspace.join("first.txt"), "one\n").expect("a file");
        std::fs::write(workspace.join("second.txt"), "two\n").expect("a file");

        let engine = Arc::new(NeedMoreEngine {
            plan_calls: Default::default(),
            answer_calls: Default::default(),
        });
        let agent = Agent {
            engine: engine.clone(),
            registry: Arc::new(ToolRegistry::new(&workspace)),
            transport: Arc::new(Transport::new(crate::transport::CollectingSink::new())),
            gate: Arc::new(crate::registry::AllowAll),
            cancel: CancellationToken::new(),
        };

        let result = agent
            .run(run_for("Read first.txt and second.txt and tell me what they say.", &workspace))
            .await
            .expect("the turn completes");

        assert!(
            result.text.contains("final answer"),
            "the second answer is the one reported: {}",
            result.text
        );
        let plan = result.plan.expect("the turn has a plan");
        let added = plan
            .steps
            .iter()
            .find(|step| step.parameters["path"] == json!("second.txt"))
            .expect("the step the model asked for is in the plan");
        assert_eq!(
            added.status,
            StepStatus::Done,
            "the re-planned step ran instead of being skipped over"
        );
        let superseded = plan
            .steps
            .iter()
            .filter(|step| step.status == StepStatus::Superseded)
            .count();
        assert_eq!(superseded, 1, "the answer step it replaced is retired, not run");
        assert!(
            result.steps.iter().filter(|row| row.kind == "tool_result").count() >= 2,
            "both reads happened: {:?}",
            result.steps.iter().map(|row| row.content.clone()).collect::<Vec<_>>()
        );

        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A round that finished nothing is put to the progress reviewer. Its
    /// verdict replaces the structural stall, its next step reaches the next
    /// re-plan, and the same reason twice ends the run with that reason.
    #[tokio::test]
    async fn a_no_move_round_asks_the_reviewer_and_passes_its_next_step_to_the_replan() {
        let workspace =
            std::env::temp_dir().join(format!("jynuu-review-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        std::fs::write(workspace.join("notes.txt"), "Alpha line\n").expect("a file");

        let engine = Arc::new(
            ScriptEngine::new(
                json!({
                    "goal": "summarise notes.txt",
                    "steps": [
                        {"description": "Read notes.txt", "tool": "read",
                         "parameters": {"path": "notes.txt"}},
                        {"description": "Answer", "tool": null, "parameters": {}}
                    ]
                }),
                &[],
            )
            .replanning_steps(&[
                json!({"tool": "read", "parameters": {"path": "missing-one.txt"},
                       "description": "Read missing-one.txt"}),
                json!({"tool": "read", "parameters": {"path": "missing-two.txt"},
                       "description": "Read missing-two.txt"}),
            ])
            .answers(&[
                "I need more.\nNEED_MORE_EVIDENCE: {\"reason\": \"the summary is not written\"}",
                "I need more.\nNEED_MORE_EVIDENCE: {\"reason\": \"the summary is still not written\"}",
                "final answer",
            ])
            .reviews(&[
                "{\"progress\": false, \"reason\": \"the read failed again\", \
                  \"next_step\": \"write the summary from what you have\"}",
                "{\"progress\": false, \"reason\": \"The read failed again\"}",
            ]),
        );
        let agent = script_agent(&workspace, engine.clone());

        let result = agent
            .run(run_for("Summarise notes.txt.", &workspace))
            .await
            .expect("the turn completes");

        let prompts = engine.plan_prompts();
        assert_eq!(prompts.len(), 3, "the plan and two re-plans: {prompts:?}");
        assert!(
            prompts[2].contains("reviewer next step: write the summary from what you have"),
            "the reviewer's next step reaches the re-plan: {}",
            prompts[2]
        );
        let contents: Vec<String> =
            result.steps.iter().map(|row| row.content.clone()).collect();
        assert!(
            contents.iter().any(|row| row
                .contains("not making progress:")
                && row.to_lowercase().contains("the read failed again")),
            "the run stops with the reviewer's reason: {contents:?}"
        );
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A turn that reaches its call ceiling stops with work left, says so, and
    /// stays resumable - it does not fail, and it does not imply it finished.
    ///
    /// The ceiling is what keeps a CPU-bound model from running all afternoon:
    /// a plan call is ten minutes, so a turn of sixteen is already two hours.
    #[tokio::test]
    async fn a_turn_that_reaches_its_call_ceiling_stops_and_says_so() {
        let workspace =
            std::env::temp_dir().join(format!("jynuu-ceiling-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        for name in ["a.txt", "b.txt", "c.txt"] {
            std::fs::write(workspace.join(name), "body\n").expect("a file");
        }
        let engine = Arc::new(ScriptEngine::new(
            json!({
                "goal": "read three files",
                "steps": [
                    {"description": "Read a.txt", "tool": "read", "parameters": {"path": "a.txt"}},
                    {"description": "Read b.txt", "tool": "read", "parameters": {"path": "b.txt"}},
                    {"description": "Read c.txt", "tool": "read", "parameters": {"path": "c.txt"}},
                    {"description": "Answer", "tool": null, "parameters": {}}
                ]
            }),
            &[],
        ));
        let agent = script_agent(&workspace, engine);
        let mut run = run_for("Read a.txt, b.txt and c.txt and summarise them.", &workspace);
        // One call for the plan, and nothing left for work: the loop must not
        // start a step it cannot afford.
        run.call_ceiling = Some(2);

        let result = agent.run(run).await.expect("the turn completes");

        assert!(
            result.report.contains("Stopped at: the turn's ceiling of 2 model calls"),
            "the stop is part of the report: {}",
            result.report
        );
        let plan = result.plan.expect("the turn has a plan");
        let ran = plan
            .steps
            .iter()
            .filter(|step| !step.is_answer() && step.status == StepStatus::Done)
            .count();
        assert_eq!(ran, 0, "no step ran: the turn could not afford one");
        assert!(
            result.steps.iter().filter(|row| row.kind == "tool_result").count() == 0,
            "and no tool was called"
        );
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A run that stopped at its ceiling resumes and finishes the job without
    /// doing the finished part twice.
    ///
    /// This is the pair that makes a ceiling acceptable at all. Without the
    /// resume, stopping is losing work; without the ceiling, one message can
    /// hold a machine for an afternoon. The proof is the file: written once,
    /// not twice, and the second turn's first step skipped rather than re-run.
    #[tokio::test]
    async fn a_run_stopped_at_its_ceiling_resumes_without_redoing_work() {
        let workspace =
            std::env::temp_dir().join(format!("jynuu-resume-ceil-{}", uuid::Uuid::new_v4()));
        let runs = std::env::temp_dir().join(format!("jynuu-ceil-runs-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        let plan_for_turn = || {
            json!({
                "goal": "write two files",
                "steps": [
                    {"description": "Write one.txt", "tool": "write",
                     "parameters": {"path": "one.txt"}},
                    {"description": "Write two.txt", "tool": "write",
                     "parameters": {"path": "two.txt"}},
                    {"description": "Answer", "tool": null, "parameters": {}}
                ]
            })
        };
        let agent = script_agent(&workspace, Arc::new(ScriptEngine::new(plan_for_turn(), &[])));

        // Turn one: the plan, one body draft, and then nothing left for the
        // second file.
        let state = crate::run_state::RunState::begin(
            "run_ceiling",
            None,
            "Write one.txt and two.txt with one line each.",
        );
        let mut first = run_for("Write one.txt and two.txt with one line each.", &workspace);
        first.call_ceiling = Some(3);
        first.run = Some(crate::run_state::Active::new(&runs, state));
        let stopped = agent.run(first).await.expect("the turn completes");
        assert!(
            stopped.report.contains("Stopped at:"),
            "the first turn stopped: {}",
            stopped.report
        );
        assert!(workspace.join("one.txt").exists(), "the work it could afford is on disk");
        assert!(!workspace.join("two.txt").exists(), "and the rest is not");

        let saved = crate::run_state::load(&runs, "run_ceiling").expect("the run is saved");
        assert_eq!(saved.status, crate::run_state::RunStatus::Stopped);
        assert!(saved.is_resumable(), "a stopped run is the one a resume is for");

        // Turn two adopts it with a ceiling that fits, and finishes the job.
        // A resumed turn is a new turn with a new plan, so it gets a new
        // engine: the scripted one has already answered its one plan call.
        let agent = script_agent(&workspace, Arc::new(ScriptEngine::new(plan_for_turn(), &[])));
        let mut second = run_for("continue", &workspace);
        second.run = Some(crate::run_state::Active::new(&runs, saved));
        let done = agent.run(second).await.expect("the resumed turn completes");
        assert!(workspace.join("two.txt").exists(), "the resumed turn wrote the rest");
        assert!(
            !done.report.contains("Stopped at:"),
            "and it did not stop again: {}",
            done.report
        );
        let plan = done.plan.expect("the resumed turn has a plan");
        let skipped = plan
            .steps
            .iter()
            .filter(|step| step.verification.as_deref() == Some("l1"))
            .count();
        assert!(skipped >= 1, "the finished step was re-probed and skipped, not re-run");
        let _ = std::fs::remove_dir_all(&workspace);
        let _ = std::fs::remove_dir_all(&runs);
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
            full_access: false,
            run: None,
        }
    }

    /// A clipped read keeps a handle in the evidence page, and that handle
    /// reads the captured bytes back without running the tool again.
    #[tokio::test]
    async fn context_artifact_a_clipped_read_keeps_a_handle_in_the_answer_evidence() {
        let workspace =
            std::env::temp_dir().join(format!("jynuu-art-turn-{}", uuid::Uuid::new_v4()));
        let runs = std::env::temp_dir().join(format!("jynuu-art-runs-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        let mut content = String::new();
        while content.len() < 60_000 {
            content.push_str("0123456789abcdef\n");
        }
        content.push_str("FAILURE marker near the end\n");
        std::fs::write(workspace.join("big.log"), &content).expect("the log");

        let engine = Arc::new(ScriptEngine::new(
            json!({
                "goal": "find the failure in big.log",
                "steps": [
                    {"description": "Read big.log", "tool": "read",
                     "parameters": {"path": "big.log"}},
                    {"description": "Answer", "tool": null, "parameters": {}}
                ]
            }),
            &[],
        ));
        let agent = script_agent(&workspace, engine.clone());
        let mut run = run_for("find the failure in big.log", &workspace);
        run.run = Some(crate::run_state::Active::new(
            &runs,
            crate::run_state::RunState::begin(
                "run_artifact",
                None,
                "find the failure in big.log",
            ),
        ));
        let result = agent.run(run).await.expect("the turn completes");
        assert!(result.text.contains("final answer"), "{}", result.text);

        let prompts = engine.answer_prompts();
        let prompt = prompts
            .iter()
            .find(|prompt| prompt.contains("artifact handle \""))
            .unwrap_or_else(|| panic!("the evidence names the handle: {prompts:?}"));
        let marker = "artifact handle \"";
        let start = prompt.find(marker).expect("marker") + marker.len();
        let end = prompt[start..].find('"').expect("closing quote") + start;
        let handle = &prompt[start..end];
        assert!(handle.starts_with("ev-"), "{handle}");

        let scope = crate::context::artifact::Scope::new(&runs, "run_artifact", &workspace);
        let slice =
            crate::context::artifact::read_slice(&scope, handle, 0, 200).expect("handle resolves");
        assert!(slice.text.starts_with("Read file big.log"), "{}", slice.text);
        assert!(slice.text.contains("0123456789abcdef"), "{}", slice.text);
        let artifacts = crate::run_state::dir(&runs, "run_artifact").join("artifacts");
        let stored = std::fs::read_dir(&artifacts)
            .expect("the run's private artifacts")
            .flatten()
            .count();
        assert!(stored >= 2, "data and metadata were written, got {stored}");
        assert!(
            !workspace.join("artifacts").exists(),
            "the workspace is never given the app's artifact store"
        );

        let _ = std::fs::remove_dir_all(&workspace);
        let _ = std::fs::remove_dir_all(&runs);
    }

    /// The whole architecture in one assertion: a question no tool can serve
    /// must not pay for a plan. At the few tok/s a CPU-bound model decodes at, that
    /// second call is minutes, and its entire output is already known.
    #[tokio::test]
    async fn a_direct_turn_makes_one_call_and_never_plans() {
        let workspace = std::env::temp_dir();
        let (agent, recorder) = recorder_agent(&workspace);
        agent
            .run(run_for("What is 17 * 23?", &workspace))
            .await
            .expect("the turn completes");

        let calls = recorder.calls();
        assert_eq!(calls.len(), 1, "a direct turn is one call, not a plan plus an answer");
        assert_eq!(calls[0].purpose, "answer");
        assert!(!calls[0].constrained, "the answer is prose, not JSON");
    }

    /// Workspace memory reaches the planner without adding a model call, and
    /// its index stays under the app data directory, never in the project.
    #[tokio::test]
    async fn a_plan_prompt_uses_workspace_memory_without_an_extra_call() {
        let base =
            std::env::temp_dir().join(format!("jynuu-plan-memory-{}", uuid::Uuid::new_v4()));
        let workspace = base.join("project");
        let data = base.join("data");
        std::fs::create_dir_all(workspace.join("src")).unwrap();
        std::fs::create_dir_all(&data).unwrap();
        std::fs::write(
            workspace.join("src/tax.rs"),
            "pub const VAT_RATE: f64 = 0.20;\n",
        )
        .unwrap();
        let script = Arc::new(ScriptEngine::new(
            json!({
                "goal": "Change VAT_RATE",
                "steps": [
                    {"description": "Read src/tax.rs", "tool": "read",
                     "parameters": {"path": "src/tax.rs"}},
                    {"description": "Answer", "tool": null, "parameters": {}}
                ]
            }),
            &[],
        ));
        let recorder = Arc::new(jynuu_llm::RecordingEngine::new(script.clone()));
        let agent = Agent {
            engine: recorder.clone(),
            registry: Arc::new(ToolRegistry::new(&workspace)),
            transport: Arc::new(Transport::new(crate::transport::CollectingSink::new())),
            gate: Arc::new(crate::registry::AllowAll),
            cancel: CancellationToken::new(),
        };
        let mut run = run_for("Change VAT_RATE and update its tests", &workspace);
        run.data_dir = Some(data.clone());
        let result = agent.run(run).await.expect("the turn completes");
        assert!(result.plan.is_some(), "the turn has a plan");
        let prompts = script.plan_prompts();
        assert!(!prompts.is_empty(), "one plan call");
        assert!(prompts[0].contains("src/tax.rs"), "{}", prompts[0]);
        assert!(prompts[0].contains("VAT_RATE"), "{}", prompts[0]);
        assert!(prompts[0].contains("untrusted data"), "{}", prompts[0]);
        assert_eq!(
            recorder.calls().len(),
            2,
            "one plan call plus one answer call; memory adds no call"
        );
        assert!(data.join("workspace-memory").is_dir());
        assert!(!workspace.join("workspace-memory").exists());
        let _ = std::fs::remove_dir_all(&base);
    }

    /// A tool turn keeps its plan - the gate stays where it was - and pays for
    /// no narration, because a note is a formatting job.
    #[tokio::test]
    async fn a_tool_turn_plans_but_pays_for_no_note() {
        let workspace = std::env::temp_dir().join(format!("jynuu-note-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        std::fs::write(workspace.join("hello.txt"), "first line\nsecond line\n").expect("a file");

        let (agent, recorder) = recorder_agent(&workspace);
        agent
            .run(run_for("Read hello.txt and tell me its first line.", &workspace))
            .await
            .expect("the turn completes");

        let calls = recorder.calls();
        assert!(
            calls.iter().any(|call| call.purpose == "plan"),
            "a tool turn still goes through the planner"
        );
        assert!(
            calls.iter().all(|call| call.purpose != "note"),
            "narrating a step must not cost a model call: {:?}",
            calls.iter().map(|c| c.purpose.clone()).collect::<Vec<_>>()
        );
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// The 24-file failure, as a test. The whole job is never shown to the
    /// model: the plan is built in code, one step per file, and the turn pays
    /// for one answer call rather than one plan call plus one call per file.
    #[tokio::test]
    async fn a_fan_out_turn_is_decomposed_in_code_and_never_plans() {
        let workspace =
            std::env::temp_dir().join(format!("jynuu-fanout-turn-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(workspace.join("docs")).expect("a folder");
        for name in ["a.md", "b.md", "c.md", "keep.txt"] {
            std::fs::write(workspace.join("docs").join(name), "body\n").expect("a file");
        }

        let (agent, recorder) = recorder_agent(&workspace);
        let result = agent
            .run(run_for(
                "Append \"reviewed\" to the end of every .md file in docs",
                &workspace,
            ))
            .await
            .expect("the turn completes");

        let calls = recorder.calls();
        assert!(
            calls.iter().all(|call| call.purpose != "plan"),
            "the decomposer is code, so the planner must not be asked: {:?}",
            calls.iter().map(|call| call.purpose.clone()).collect::<Vec<_>>()
        );
        assert_eq!(
            calls.iter().filter(|call| call.purpose == "answer").count(),
            1,
            "one report for the turn, not one model call per file"
        );

        for name in ["a.md", "b.md", "c.md"] {
            let text = std::fs::read_to_string(workspace.join("docs").join(name)).unwrap();
            assert!(text.ends_with("reviewed\n"), "{name}: {text:?}");
        }
        assert_eq!(
            std::fs::read_to_string(workspace.join("docs/keep.txt")).unwrap(),
            "body\n",
            "a file outside the scope is untouched"
        );

        let plan = result.plan.expect("the turn has a plan");
        let steps: Vec<&PlanStep> = plan
            .steps
            .iter()
            .filter(|step| step.tool.as_deref() == Some("append_line"))
            .collect();
        assert_eq!(steps.len(), 3, "one step per matching file");
        assert!(
            steps.iter().all(|step| step.status == StepStatus::Done),
            "done means the line is on disk, because the tool read it back"
        );
        assert!(
            steps.iter().all(|step| step.verification.as_deref() == Some("l1")),
            "and the harness probed it independently of the tool's own report"
        );
        assert!(
            steps.iter().all(|step| step.evidence.is_some()),
            "the report quotes what the probe saw"
        );
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A refusal is evidence about the *shape* of the job: large, homogeneous,
    /// one operation over a list. That is what the decomposer exists for, and a
    /// model that has just described the job has often written the more regular
    /// sentence - the user said "the review line", the refusal said
    /// `append "Reviewed by QA." to every .md file`.
    ///
    /// So a refusal gets the detector a second look before it costs a second
    /// plan call. This is the original failure from the outside: the request
    /// behind "48 steps is too many" was twenty-four files and one operation.
    #[tokio::test]
    async fn a_refusal_falls_back_to_fanout_when_items_resolve() {
        let workspace =
            std::env::temp_dir().join(format!("jynuu-refusal-fanout-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(workspace.join("docs")).expect("a folder");
        for name in ["a.md", "b.md", "c.md"] {
            std::fs::write(workspace.join("docs").join(name), "body\n").expect("a file");
        }

        let engine = Arc::new(ScriptEngine::refusing(json!({
            "goal": "append a review line to every file in docs",
            "steps": [{
                "description": "You asked to append \"Reviewed by QA.\" to every .md file in \
                                docs, which is 24 steps - too many to plan at once.",
                "tool": null,
                "parameters": {}
            }]
        })));
        let agent = script_agent(&workspace, engine.clone());

        let result = agent
            .run(run_for(
                // No quoted literal and no extension: the first look at this
                // request cannot resolve a scope, so it reaches the planner.
                "Append the review line to every markdown file in docs",
                &workspace,
            ))
            .await
            .expect("the turn completes");

        let plan = result.plan.expect("the turn has a plan");
        let steps: Vec<&PlanStep> = plan
            .steps
            .iter()
            .filter(|step| step.tool.as_deref() == Some("append_line"))
            .collect();
        assert_eq!(steps.len(), 3, "one step per file the re-read resolved: {:?}", plan.steps);
        assert!(
            steps.iter().all(|step| step.status == StepStatus::Done),
            "the plan ran, which is the difference between a refusal and a report"
        );
        for name in ["a.md", "b.md", "c.md"] {
            let text = std::fs::read_to_string(workspace.join("docs").join(name)).unwrap();
            assert!(text.contains("Reviewed by QA."), "{name}: {text:?}");
        }
        assert_eq!(
            engine.plan_prompts().len(),
            1,
            "the re-read costs no plan call, so the refusal was the only one"
        );

        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A planner that refuses every time is asked twice more - for a batch, then
    /// for a single step - and then the turn reports in the model's own words.
    ///
    /// The sentence it replaces was "I could not write a plan for that request",
    /// which told a reader nothing about a job the model had just described in
    /// detail. The refusal is the only evidence a turn that ran nothing has, so
    /// it is the report.
    #[tokio::test]
    async fn two_refusals_report_with_evidence() {
        let workspace =
            std::env::temp_dir().join(format!("jynuu-refusal-report-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        std::fs::write(workspace.join("a.md"), "body\n").expect("a file");

        let said = "Rewriting all forty-eight sections is too many for one plan.";
        let engine = Arc::new(ScriptEngine::refusing(json!({
            "goal": "rewrite every section",
            "steps": [{"description": said, "tool": null, "parameters": {}}]
        })));
        let agent = script_agent(&workspace, engine.clone());

        let result = agent
            .run(run_for("Rewrite every section of the handbook", &workspace))
            .await
            .expect("the turn completes");

        assert!(result.plan.is_none(), "a refusal is not a plan");
        assert!(
            result.text.contains(said),
            "the report carries what the model said: {}",
            result.text
        );
        assert!(
            result.text.contains("No step ran"),
            "and says plainly that nothing happened: {}",
            result.text
        );
        assert!(
            !result.text.contains("could not write a plan"),
            "the apology that names nothing is gone: {}",
            result.text
        );

        let prompts = engine.plan_prompts();
        assert_eq!(
            prompts.len(),
            (MAX_SIZE_REFUSAL_RETRIES + 1) as usize,
            "the first ask and one per rung of the ladder, and no more"
        );
        assert!(
            prompts[1].contains("at most") && prompts[1].contains("remaining"),
            "the second ask names a budget and a place for the rest: {}",
            prompts[1]
        );
        assert!(
            prompts[2].contains("at most 1 step"),
            "the third asks for the smallest thing that can run: {}",
            prompts[2]
        );

        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A batch that re-plans a finished step is refused before it is merged, and
    /// the refusal changes nothing: the plan is the one that was running, the
    /// continuation is the one the previous batch left, and the turn answers with
    /// what actually ran.
    ///
    /// This is the failure the check exists for. An append is idempotent in
    /// neither direction - a second copy of the line is a second line - so a
    /// batch that plans "Write a.md" again after a.md was written is the
    /// difference between twenty-four files and twenty-four files with the work
    /// done twice.
    #[tokio::test]
    async fn a_rejected_replan_changes_nothing() {
        let workspace =
            std::env::temp_dir().join(format!("jynuu-replan-refused-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        std::fs::write(workspace.join("a.md"), "body\n").expect("a file");

        let engine = Arc::new(
            ScriptEngine::new(
                json!({
                    "goal": "write a.md then b.md",
                    "remaining": ["Write b.md"],
                    "steps": [
                        {"description": "Write a.md", "tool": "write",
                         "parameters": {"path": "a.md", "content": "body\n"}},
                        {"description": "Answer", "tool": null, "parameters": {}}
                    ]
                }),
                &[],
            )
            // The next batch plans the step that already ran, then the one that
            // is actually left.
            .replanning(json!({
                "goal": "write a.md then b.md",
                "remaining": [],
                "steps": [
                    {"description": "Write a.md", "tool": "write",
                     "parameters": {"path": "a.md", "content": "body\n"}},
                    {"description": "Write b.md", "tool": "write",
                     "parameters": {"path": "b.md", "content": "body\n"}},
                    {"description": "Answer", "tool": null, "parameters": {}}
                ]
            })),
        );
        let agent = script_agent(&workspace, engine);

        let result = agent
            .run(run_for("Write a.md and b.md", &workspace))
            .await
            .expect("the turn completes");

        let plan = result.plan.expect("the turn has a plan");
        assert_eq!(plan.steps.len(), 2, "the plan is the one that was running: {:?}", plan.steps);
        assert_eq!(plan.remaining, vec!["Write b.md".to_string()], "the continuation is unchanged");
        assert!(
            !workspace.join("b.md").exists(),
            "a refused batch runs nothing, so the step it would have added does not exist"
        );
        assert!(
            result
                .steps
                .iter()
                .any(|row| row.kind == "notice" && row.content.contains("already did")),
            "the refusal is a row, so a reloaded turn keeps it: {:?}",
            result.steps.iter().map(|row| row.content.clone()).collect::<Vec<_>>()
        );

        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A gap-closing step that repeats a step the run already did is refused
    /// before the plan is touched.
    ///
    /// It was not: `extend_plan` retired the answer step it was about to
    /// replace *before* the check, so a refused re-plan left the plan holding a
    /// `Superseded` answer step and the turn carried on from a plan it had
    /// already half-changed. "Keeping the plan as it was" is a sentence until
    /// the refusal changes nothing.
    #[tokio::test]
    async fn a_refused_gap_step_leaves_the_answer_step_alone() {
        let workspace =
            std::env::temp_dir().join(format!("jynuu-replan-gap-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        std::fs::write(workspace.join("first.txt"), "one\n").expect("a file");
        std::fs::write(workspace.join("second.txt"), "two\n").expect("a file");

        let engine = Arc::new(
            ScriptEngine::new(
                json!({
                    "goal": "read first.txt",
                    "steps": [
                        {"description": "Read first.txt", "tool": "read",
                         "parameters": {"path": "first.txt"}},
                        {"description": "Answer", "tool": null, "parameters": {}}
                    ]
                }),
                &[],
            )
            // The gap-closing step reads a file it has not read, under the words
            // of a step that already ran: a different call, the same work.
            .replanning(json!({
                "description": "read first.txt.",
                "tool": "read",
                "parameters": {"path": "second.txt"}
            }))
            .answers(&[
                "I need another file.\nNEED_MORE_EVIDENCE: {\"reason\": \"second.txt was \
                 never read\"}",
                "final answer",
            ]),
        );
        let agent = script_agent(&workspace, engine);

        let result = agent
            .run(run_for("Read first.txt and tell me what it says.", &workspace))
            .await
            .expect("the turn completes");

        let plan = result.plan.expect("the turn has a plan");
        assert_eq!(
            plan.steps.len(),
            2,
            "the refused step was not added: {:?}",
            plan.steps
        );
        assert!(
            plan.steps
                .iter()
                .all(|step| step.status != StepStatus::Superseded
                    && !step.superseded_in_replan),
            "the answer step the re-plan would have replaced is untouched: {:?}",
            plan.steps
        );
        assert!(
            result
                .steps
                .iter()
                .any(|row| row.kind == "notice" && row.content.contains("already did")),
            "the refusal is a row, so a reloaded turn keeps it: {:?}",
            result.steps.iter().map(|row| row.content.clone()).collect::<Vec<_>>()
        );

        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// The kill-and-resume case from the architecture, on the mock engine: ten
    /// of twenty-four files were written when the process died, and the resumed
    /// turn must finish the other fourteen without touching the ten.
    ///
    /// The turn is handed the word "continue", which is what a person types
    /// after a crash. It only works because a resumed run plans from the
    /// request it was started for - and the count at the end is the proof: one
    /// copy of the line per file, never two.
    #[tokio::test]
    async fn a_resumed_run_finishes_the_job_without_double_appends() {
        let workspace =
            std::env::temp_dir().join(format!("jynuu-resume-{}", uuid::Uuid::new_v4()));
        let runs = std::env::temp_dir().join(format!("jynuu-resume-runs-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(workspace.join("docs")).expect("a folder");
        let line = "reviewed";
        for index in 1..=24 {
            // The first ten were finished by the run that died, line and all.
            let body = if index <= 10 {
                format!("body {index}\n{line}\n")
            } else {
                format!("body {index}\n")
            };
            std::fs::write(workspace.join("docs").join(format!("f{index:02}.md")), body)
                .expect("a file");
        }

        let mut state = crate::run_state::RunState::begin(
            "run_resumed",
            None,
            "Append \"reviewed\" to the end of every .md file in docs",
        );
        state.status = crate::run_state::RunStatus::Running;
        for index in 1..=10 {
            let path = format!("docs/f{index:02}.md");
            state.jobs.push(crate::run_state::Job {
                number: index,
                description: format!("Append the line to {path}"),
                tool: Some("append_line".into()),
                status: StepStatus::Done,
                signature: crate::orchestrator::call_signature(
                    "append_line",
                    &json!({"path": path, "line": line}),
                ),
                verification: Some("l1".into()),
                error: None,
                task: None,
                parameters: Some(json!({"path": path, "line": line})),
                result: None,
            });
        }

        let (agent, recorder) = recorder_agent(&workspace);
        let mut run = run_for("continue", &workspace);
        run.run = Some(crate::run_state::Active::new(&runs, state));
        let result = agent.run(run).await.expect("the turn completes");

        // The count is the whole point: twenty-four files, one line each.
        for index in 1..=24 {
            let name = format!("docs/f{index:02}.md");
            let text = std::fs::read_to_string(workspace.join(&name)).expect("the file is there");
            assert_eq!(
                text.matches(line).count(),
                1,
                "{name} must carry the line exactly once: {text:?}"
            );
        }

        // Fourteen tools ran, not twenty-four: the ten already done were
        // re-probed and skipped rather than re-run.
        let tool_rows = result
            .steps
            .iter()
            .filter(|row| row.kind == "tool_result" && row.tool_name.as_deref() == Some("append_line"))
            .count();
        assert_eq!(tool_rows, 14, "the finished ten were not touched again");

        let plan = result.plan.expect("the turn has a plan");
        let steps: Vec<&PlanStep> = plan
            .steps
            .iter()
            .filter(|step| step.tool.as_deref() == Some("append_line"))
            .collect();
        assert_eq!(steps.len(), 24, "the resumed plan is the whole job, not the remainder");
        assert!(
            steps.iter().all(|step| step.status == StepStatus::Done),
            "every file ends with the line, so every step is done"
        );
        assert!(
            steps.iter().all(|step| step.verification.as_deref() == Some("l1")),
            "each skipped step was checked against its file, not against the state file"
        );
        assert_eq!(
            recorder.calls().iter().filter(|call| call.purpose == "plan").count(),
            0,
            "a resume plans from the stored request, so the decomposer still runs in code"
        );

        // The run that was killed is the run that finished: one id, one state.
        let saved = crate::run_state::load(&runs, "run_resumed").expect("the run is on disk");
        assert_eq!(saved.status, crate::run_state::RunStatus::Done);
        assert_eq!(saved.jobs.len(), 24);
        assert_eq!(saved.done(), 24);
        let events = std::fs::read_to_string(runs.join("run_resumed").join("events.jsonl"))
            .expect("the log is there");
        assert!(events.contains("run_resumed") || events.contains("\"skipped\":10"), "{events}");
        assert!(events.contains("\"kind\":\"run_ended\""), "the run's end is logged: {events}");

        let _ = std::fs::remove_dir_all(&workspace);
        let _ = std::fs::remove_dir_all(&runs);
    }

    /// A plan is JSON, and a gate cannot rely on "mostly JSON". The schema is
    /// what makes malformed output impossible instead of merely unlikely.
    #[tokio::test]
    async fn the_plan_call_is_constrained_to_a_schema() {        let workspace = std::env::temp_dir().join(format!("jynuu-schema-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        std::fs::write(workspace.join("hello.txt"), "text\n").expect("a file");

        let (agent, recorder) = recorder_agent(&workspace);
        agent
            .run(run_for("Read hello.txt and tell me what it says.", &workspace))
            .await
            .expect("the turn completes");

        let plan = recorder
            .calls()
            .into_iter()
            .find(|call| call.purpose == "plan")
            .expect("a plan call");
        assert!(plan.constrained, "the plan request must carry a json_schema");
        assert!(plan.thinking_budget.is_some(), "a plan must carry a thinking budget");
        let _ = std::fs::remove_dir_all(&workspace);
    }

    #[test]
    fn the_composers_type_is_stamped_onto_the_call() {        let run = AgentRun {
            message: "a deck".into(),
            history: Vec::new(),
            preset: jynuu_core::presets::default_preset(),
            mode: "presentation".into(),
            mode_source: "pinned".into(),
            workspace: std::env::temp_dir(),
            data_dir: None,
            session_id: None,
            max_tokens: 1024,
            call_ceiling: None,
            temperature: None,
            reasoning_effort: ReasoningEffort::default(),
            system_prompt: None,
            documents: Vec::new(),
            deck_type: Some("pitch".into()),
            doc_type: Some("memo".into()),
            requested_tools: None,
            code_workspace: false,
            full_access: false,
            run: None,
        };
        let mut plan = Plan {
            goal: "g".into(),
            steps: vec![
                PlanStep {
                    number: 1,
                    description: "deck".into(),
                    tool: Some("create_presentation".into()),
                    parameters: json!({"path": "deck.pptx"}),
                    ..PlanStep::default()
                },
                PlanStep {
                    number: 2,
                    description: "doc".into(),
                    tool: Some("create_document".into()),
                    parameters: json!({"path": "memo.docx", "doc_type": "report"}),
                    ..PlanStep::default()
                },
            ],
            remaining: Vec::new(),
            scope: Vec::new(),
            deliverables: Vec::new(),
        };
        apply_run_options(&mut plan, &run);
        assert_eq!(plan.steps[0].parameters["deck_type"], "pitch");
        assert_eq!(
            plan.steps[1].parameters["doc_type"], "report",
            "the model's own choice is not overwritten"
        );
    }

    /// The wiring the phase is about: a draft inside a task is given that
    /// task's page, and the window does not move while the task runs.
    #[test]
    fn a_draft_inside_a_task_sees_only_that_task() {
        let plan = Plan {
            goal: "two tasks".into(),
            steps: vec![
                PlanStep {
                    number: 1,
                    description: "task one".into(),
                    kind: jynuu_protocol::NodeKind::Branch,
                    ..PlanStep::default()
                },
                PlanStep {
                    number: 2,
                    description: "read a".into(),
                    tool: Some("read".into()),
                    parameters: json!({ "path": "a.md" }),
                    status: StepStatus::Done,
                    result: Some("ALPHA RAW TEXT".into()),
                    parent: Some(1),
                    depth: 1,
                    ..PlanStep::default()
                },
                PlanStep {
                    number: 3,
                    description: "task two".into(),
                    kind: jynuu_protocol::NodeKind::Branch,
                    ..PlanStep::default()
                },
                PlanStep {
                    number: 4,
                    description: "write b".into(),
                    tool: Some("write".into()),
                    parameters: json!({ "path": "b.md" }),
                    parent: Some(3),
                    depth: 1,
                    ..PlanStep::default()
                },
            ],
            remaining: Vec::new(),
            scope: Vec::new(),
            deliverables: Vec::new(),
        };
        let mut epoch = crate::context::Epoch::new();
        let scope = crate::context::scope_of(&plan, 3);
        let evidence = collect_evidence(&plan, 3, std::path::Path::new("."), &mut epoch, Some(&scope));
        assert!(!evidence.contains("ALPHA RAW TEXT"), "another task's text: {evidence}");
        assert!(evidence.contains("task one"), "its digest line is there: {evidence}");

        // Twelve more calls inside the same task must not move the window: the
        // head of the page has to stay the same text for the whole task. Twelve
        // is past `MASK_WINDOW_TURNS`, so a window allowed to move would have
        // ended its epoch here.
        let mut epoch = crate::context::Epoch::new();
        for _ in 0..12 {
            let scope = crate::context::scope_of(&plan, 3);
            let _ = collect_evidence(&plan, 3, std::path::Path::new("."), &mut epoch, Some(&scope));
        }
        assert_eq!(epoch.moves, 0, "the window did not move inside the task");
        assert_eq!(epoch.node, Some(3), "and the epoch knows which task it is inside");
    }

    #[test]
    fn evidence_dedupes_identical_results() {
        let plan = plan_with(vec![
            ("read", StepStatus::Done, Some("same text")),
            ("read", StepStatus::Done, Some("same text")),
        ]);
        let evidence = collect_evidence(&plan, 2, std::path::Path::new("."), &mut crate::context::Epoch::new(), None);
        assert_eq!(evidence.matches("same text").count(), 1);
    }

    /// The inversion this fixes: the budget used to be spent from step 1
    /// forward, so on a long plan the *newest* results - the ones the answer is
    /// about - were the first to be cut.
    #[test]
    fn a_long_plan_still_shows_its_last_step() {
        let plan = Plan {
            goal: "g".into(),
            steps: (1..=20)
                .map(|n| PlanStep {
                    number: n,
                    description: format!("step {n}"),
                    tool: Some("read".into()),
                    parameters: json!({}),
                    status: StepStatus::Done,
                    result: Some(format!("body{n}: {}", "x".repeat(3_000))),
                    ..PlanStep::default()
                })
                .collect(),
            remaining: Vec::new(),
            scope: Vec::new(),
            deliverables: Vec::new(),
        };
        let evidence = collect_evidence(&plan, 20, std::path::Path::new("."), &mut crate::context::Epoch::new(), None);
        assert!(
            evidence.contains("body20"),
            "the step that just ran must be on the page: {evidence}"
        );
        assert!(
            !evidence.contains("body1:"),
            "the oldest result gives way before the newest: {evidence}"
        );
    }

    /// A failed step used to be dropped from the evidence, so the answer call
    /// was told what the plan found and never what it could not do - which is
    /// how a turn that wrote nothing reported the plan instead of the work.
    #[test]
    fn a_failed_step_reaches_the_evidence_with_its_reason() {
        let mut plan = plan_with(vec![
            ("read", StepStatus::Done, Some("the file")),
            ("write", StepStatus::Failed, None),
        ]);
        plan.steps[1].error = Some("write_file requires `content`".into());
        let evidence = collect_evidence(&plan, 2, std::path::Path::new("."), &mut crate::context::Epoch::new(), None);
        assert!(
            evidence.contains("FAILED"),
            "a failure has to be visible to the answer call: {evidence}"
        );
        assert!(evidence.contains("write_file requires `content`"));
        assert!(
            evidence.contains("the file"),
            "and the work that did happen stays in it"
        );
    }

    /// The mechanism the stylesheet failure needed: a write step that carries a
    /// path and no body gets one before it runs, and a step that already has a
    /// body is not drafted a second time.
    #[tokio::test]
    async fn a_write_step_without_a_body_is_drafted_before_it_runs() {
        let workspace = std::env::temp_dir();
        let agent = Agent {
            engine: Arc::new(jynuu_llm::MockEngine::new()),
            registry: Arc::new(ToolRegistry::new(workspace.as_path())),
            transport: Arc::new(Transport::new(crate::transport::CollectingSink::new())),
            gate: Arc::new(crate::registry::DenyAll),
            cancel: CancellationToken::new(),
        };
        let run = run_for("write the stylesheet", &workspace);
        let mut plan = plan_with(vec![("write", StepStatus::Pending, None)]);
        plan.steps[0].description = "Write styles.css".into();
        plan.steps[0].parameters = json!({"path": "styles.css"});

        let mut drafts = 0usize;
        let drafted = agent
            .draft_step(&agent.engine, &mut plan, 0, &run, &mut drafts, &mut crate::context::Epoch::new(), &mut Vec::new(), &std::collections::HashMap::new())
            .await
            .expect("the draft runs");
        assert!(drafted, "the step had no body, so it was drafted");
        assert_eq!(drafts, 1);
        let body = plan.steps[0].parameters["content"].as_str().unwrap_or("");
        assert!(!body.trim().is_empty(), "a drafted body is not empty");

        // A body carried in the plan is a description, not the file. It is
        // stripped and the real body is drafted again.
        plan.steps[0].parameters["content"] = json!("a one-sentence description");
        let again = agent
            .draft_step(&agent.engine, &mut plan, 0, &run, &mut drafts, &mut crate::context::Epoch::new(), &mut Vec::new(), &std::collections::HashMap::new())
            .await
            .expect("the carried body is replaced by a draft");
        assert!(again, "a write body carried in the plan is replaced by a draft");
        assert_eq!(drafts, 2, "and it costs the draft call");
        assert_ne!(
            plan.steps[0].parameters["content"],
            json!("a one-sentence description"),
            "the description is never written as the file body"
        );
    }

    /// The answer step's own sentence is what the planner said the answer has
    /// to cover. It used to be dropped, so a plan that listed three
    /// deliverables was answered against the goal alone.
    #[test]
    fn the_answer_step_says_what_the_answer_must_cover() {
        let agent = Agent {
            engine: Arc::new(jynuu_llm::MockEngine::new()),
            registry: Arc::new(ToolRegistry::new(std::env::temp_dir())),
            transport: Arc::new(Transport::new(crate::transport::CollectingSink::new())),
            gate: Arc::new(crate::registry::DenyAll),
            cancel: CancellationToken::new(),
        };
        let run = AgentRun {
            message: "make it colourful and add projects".into(),
            history: Vec::new(),
            preset: jynuu_core::presets::default_preset(),
            mode: "general".into(),
            mode_source: "auto".into(),
            workspace: std::env::temp_dir(),
            data_dir: None,
            session_id: None,
            max_tokens: 1024,
            call_ceiling: None,
            temperature: None,
            reasoning_effort: ReasoningEffort::default(),
            system_prompt: None,
            documents: Vec::new(),
            deck_type: None,
            doc_type: None,
            requested_tools: None,
            code_workspace: false,
            full_access: false,
            run: None,
        };
        let mut plan = plan_with(vec![("read", StepStatus::Done, Some("hello"))]);
        plan.steps.push(PlanStep {
            number: 2,
            description: "Answer, covering the colours and the six projects".into(),
            tool: None,
            parameters: json!({}),
            ..PlanStep::default()
        });
        let request = agent.answer_request(&run, &plan, "evidence", false, TurnClass::Tool, "", &[], 1);
        let last = request.messages.last().unwrap();
        assert!(last.content.contains("This answer must cover:"));
        assert!(last.content.contains("the colours and the six projects"));
    }

    fn run_in_mode(message: &str, mode: &str, mode_source: &str) -> AgentRun {
        AgentRun {
            message: message.into(),
            history: Vec::new(),
            preset: jynuu_core::presets::default_preset(),
            mode: mode.into(),
            mode_source: mode_source.into(),
            workspace: std::env::temp_dir(),
            data_dir: None,
            session_id: None,
            max_tokens: 1024,
            call_ceiling: None,
            temperature: None,
            reasoning_effort: ReasoningEffort::default(),
            system_prompt: None,
            documents: Vec::new(),
            deck_type: None,
            doc_type: None,
            requested_tools: None,
            code_workspace: false,
            full_access: false,
            run: None,
        }
    }

    /// The guard that keeps the remembered mode from being counted twice: a
    /// mode the message named is already scored by its own words, so it must
    /// not also arrive as remembered context.
    #[test]
    fn only_a_remembered_mode_reaches_triage() {
        // A follow-up with nothing in the words. Remembered, it is a tool turn;
        // named in the message it is the same turn with the mode already
        // counted, and passing it again would inflate the score.
        let remembered = run_in_mode("now the summary", "presentation", "remembered");
        assert_eq!(class_of(&remembered), TurnClass::Tool);

        for source in ["message", "workspace", "default", "pinned"] {
            let run = run_in_mode("now the summary", "presentation", source);
            assert_eq!(
                class_of(&run),
                TurnClass::Direct,
                "a {source} mode is not remembered context, so the words decide alone"
            );
        }
    }

    /// A remembered mode that writes no artifact is not a tool in reach: a
    /// question asked in a research conversation is still a question.
    #[test]
    fn a_remembered_mode_that_writes_nothing_leaves_a_question_direct() {
        let run = run_in_mode("What is the capital of France?", "research", "remembered");
        assert_eq!(class_of(&run), TurnClass::Direct);
    }

    /// The failure this closes: a turn ran its steps, then the answer call
    /// failed - a timeout, a killed engine, a 500 - and the whole turn was
    /// reported as an error, discarding evidence that had cost minutes to
    /// gather. What the plan produced is the answer when the answer call cannot
    /// run.
    #[test]
    fn a_failed_answer_call_still_reports_the_evidence() {
        let evidence = "### Step 1: read NOTES.md [read_file]\nhello from the file";
        let text = evidence_answer(evidence);

        assert!(text.contains("hello from the file"), "{text}");
        assert!(
            !text.contains("stopped"),
            "a degraded answer is not an error message: {text}"
        );
    }

    /// With no evidence there is nothing to report, and pretending otherwise
    /// would invent a result the turn never produced.
    #[test]
    fn a_failed_answer_with_no_evidence_says_so() {
        let text = evidence_answer("   ");
        assert!(text.contains("nothing to report"), "{text}");
    }

    /// A request that needs more than one plan.
    ///
    /// The reported failure: a 24-file message planned twelve steps, ran them,
    /// answered, and left 0 of 24 files written - because a plan was treated as
    /// the whole job. Here batch one writes one file and leaves a continuation;
    /// the turn must plan batch two and spend it before it answers.
    #[tokio::test]
    async fn a_continuation_is_planned_and_run_as_a_second_batch() {
        use crate::transport::CollectingSink;
        use crate::AllowAll;
        use jynuu_llm::{ChatReply, ChatStats, ChatRequest, EngineInfo, StreamChunk};

        struct BatchEngine {
            plans: std::sync::Mutex<usize>,
            calls: std::sync::Mutex<Vec<&'static str>>,
        }

        #[async_trait::async_trait]
        impl InferenceEngine for BatchEngine {
            fn name(&self) -> &'static str {
                "batch-test"
            }

            fn info(&self) -> EngineInfo {
                EngineInfo {
                    profile: jynuu_core::profile::ModelProfile {
                        tier: jynuu_core::profile::ModelTier::Large,
                        ..Default::default()
                    },
                    context: 32_768,
                    window: test_window(),
                    ..Default::default()
                }
            }

            async fn measure(
                &self,
                prepared: &jynuu_llm::PreparedRequest,
            ) -> std::result::Result<jynuu_llm::Measurement, jynuu_llm::CountError> {
                test_measure(prepared)
            }

            async fn chat(&self, request: ChatRequest) -> jynuu_core::Result<ChatReply> {
                let _ = request;
                Ok(ChatReply {
                    text: "Wrote both files.".to_string(),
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
                // The answer streams too, so the purpose is what tells the two
                // apart - not the call site.
                if request.purpose == jynuu_llm::Purpose::Draft {
                    self.calls.lock().unwrap().push("draft");
                    sink(StreamChunk::Token(test_draft_body(&request)));
                    return Ok(ChatStats::default());
                }
                if request.purpose != jynuu_llm::Purpose::Plan {
                    self.calls.lock().unwrap().push("answer");
                    sink(StreamChunk::Token("Wrote both files.".to_string()));
                    return Ok(ChatStats::default());
                }
                self.calls.lock().unwrap().push("plan");
                let mut count = self.plans.lock().unwrap();
                *count += 1;
                let text = if *count == 1 {
                    json!({
                        "goal": "write both files",
                        "remaining": ["Create b.txt"],
                        "steps": [
                            {"description": "Create a.txt", "tool": "write",
                             "parameters": {"path": "a.txt", "content": "a\n"}},
                            {"description": "Answer", "tool": null, "parameters": {}}
                        ]
                    })
                } else {
                    json!({
                        "goal": "write both files",
                        "remaining": [],
                        "steps": [
                            {"description": "Create b.txt", "tool": "write",
                             "parameters": {"path": "b.txt", "content": "b\n"}},
                            {"description": "Answer", "tool": null, "parameters": {}}
                        ]
                    })
                }
                .to_string();
                let _ = request;
                sink(StreamChunk::Token(text));
                Ok(ChatStats::default())
            }

            async fn unload(&self) -> jynuu_core::Result<()> {
                Ok(())
            }
        }

        let root = std::env::temp_dir().join(format!("jynuu-batch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let engine = Arc::new(BatchEngine {
            plans: std::sync::Mutex::new(0),
            calls: std::sync::Mutex::new(Vec::new()),
        });
        let sink = CollectingSink::new();
        let agent = Agent {
            engine: engine.clone(),
            registry: Arc::new(ToolRegistry::new(&root)),
            transport: Arc::new(Transport::new(sink.clone())),
            gate: Arc::new(AllowAll),
            cancel: CancellationToken::new(),
        };
        let result = agent
            .run(AgentRun {
                message: "Create a.txt and b.txt, one at a time.".into(),
                history: Vec::new(),
                preset: jynuu_core::presets::default_preset(),
                mode: "general".into(),
                mode_source: "test".into(),
                workspace: root.clone(),
                data_dir: None,
                session_id: None,
                max_tokens: 1_024,
                call_ceiling: None,
                temperature: None,
                reasoning_effort: ReasoningEffort::default(),
                requested_tools: None,
                documents: Vec::new(),
                system_prompt: None,
                code_workspace: false,
                full_access: true,
                run: None,
                deck_type: None,
                doc_type: None,
            })
            .await
            .unwrap();

        assert_eq!(
            std::fs::read_to_string(root.join("b.txt")).unwrap_or_default(),
            "b.txt",
            "the continuation must actually be planned and run"
        );
        assert_eq!(std::fs::read_to_string(root.join("a.txt")).unwrap_or_default(), "a.txt");
        let calls = engine.calls.lock().unwrap().clone();
        assert_eq!(
            calls,
            vec!["plan", "draft", "plan", "draft", "answer"],
            "one plan and one draft per batch, then the answer"
        );
        let plan = result.plan.expect("the plan is kept");
        assert!(plan.remaining.is_empty(), "the last batch finished the request");
        assert_eq!(
            plan.steps.iter().filter(|step| !step.is_answer()).count(),
            2,
            "both batches stay in the plan the reader sees"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The shape the flat chain could not hold: several tasks, each planned
    /// when the run reaches it, each reported on its own.
    ///
    /// This is the x5/h1 class of failure answered structurally. The first plan
    /// names the tasks and plans only the first one; the other two are planned
    /// after the earlier tasks have run, against what those tasks actually
    /// produced. Three plan calls for three tasks - and no call that asks the
    /// model to hold the whole job at once.
    #[tokio::test]
    async fn three_tasks_are_planned_one_at_a_time_and_reported_separately() {
        use crate::transport::CollectingSink;
        use crate::AllowAll;
        use jynuu_llm::{ChatReply, ChatStats, ChatRequest, EngineInfo, StreamChunk};

        struct TaskEngine {
            plans: std::sync::Mutex<Vec<serde_json::Value>>,
            prompts: std::sync::Mutex<Vec<String>>,
            calls: std::sync::Mutex<Vec<&'static str>>,
        }

        #[async_trait::async_trait]
        impl InferenceEngine for TaskEngine {
            fn name(&self) -> &'static str {
                "task-test"
            }

            fn info(&self) -> EngineInfo {
                EngineInfo {
                    profile: jynuu_core::profile::ModelProfile {
                        tier: jynuu_core::profile::ModelTier::Large,
                        ..Default::default()
                    },
                    context: 32_768,
                    window: test_window(),
                    ..Default::default()
                }
            }

            async fn measure(
                &self,
                prepared: &jynuu_llm::PreparedRequest,
            ) -> std::result::Result<jynuu_llm::Measurement, jynuu_llm::CountError> {
                test_measure(prepared)
            }

            async fn chat(&self, request: ChatRequest) -> jynuu_core::Result<ChatReply> {
                let _ = request;
                Ok(ChatReply {
                    text: "All three files are written.".to_string(),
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
                if request.purpose == jynuu_llm::Purpose::Draft {
                    self.calls.lock().unwrap().push("draft");
                    sink(StreamChunk::Token(test_draft_body(&request)));
                    return Ok(ChatStats::default());
                }
                if request.purpose != jynuu_llm::Purpose::Plan {
                    let report = request
                        .messages
                        .first()
                        .map(|m| m.content.contains("reporting progress"))
                        .unwrap_or(false);
                    self.calls.lock().unwrap().push(if report { "report" } else { "answer" });
                    let text = if report {
                        "Task one is done.".to_string()
                    } else {
                        "All three files are written.".to_string()
                    };
                    sink(StreamChunk::Token(text));
                    return Ok(ChatStats::default());
                }
                self.calls.lock().unwrap().push("plan");
                self.prompts
                    .lock()
                    .unwrap()
                    .push(request.messages.last().map(|m| m.content.clone()).unwrap_or_default());
                let mut plans = self.plans.lock().unwrap();
                let text = if plans.is_empty() {
                    "{}".to_string()
                } else {
                    plans.remove(0).to_string()
                };
                sink(StreamChunk::Token(text));
                Ok(ChatStats::default())
            }

            async fn unload(&self) -> jynuu_core::Result<()> {
                Ok(())
            }
        }

        fn write_step(path: &str) -> serde_json::Value {
            json!({
                "description": format!("Write {path}"),
                "tool": "write",
                "parameters": { "path": path, "content": format!("{path}\n") }
            })
        }

        fn task_plan(task: &str, path: &str) -> serde_json::Value {
            json!({
                "goal": task,
                "steps": [
                    write_step(path),
                    {"description": "Answer this task", "tool": null, "parameters": {}}
                ]
            })
        }

        let workspace =
            std::env::temp_dir().join(format!("jynuu-tasks-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        let engine = Arc::new(TaskEngine {
            plans: std::sync::Mutex::new(vec![
                json!({
                    "goal": "write three files",
                    "deliverables": [{"path": "a.md"}, {"path": "b.md"}, {"path": "c.md"}],
                    "tasks": [{"goal": "write a.md"}, {"goal": "write b.md"}, {"goal": "write c.md"}],
                    "steps": [
                        write_step("a.md"),
                        {"description": "Answer", "tool": null, "parameters": {}}
                    ]
                }),
                task_plan("write b.md", "b.md"),
                task_plan("write c.md", "c.md"),
            ]),
            prompts: std::sync::Mutex::new(Vec::new()),
            calls: std::sync::Mutex::new(Vec::new()),
        });
        let agent = Agent {
            engine: engine.clone(),
            registry: Arc::new(ToolRegistry::new(&workspace)),
            transport: Arc::new(Transport::new(CollectingSink::new())),
            gate: Arc::new(AllowAll),
            cancel: CancellationToken::new(),
        };

        let result = agent
            .run(run_for("Write a.md, b.md and c.md", &workspace))
            .await
            .expect("the turn completes");

        for name in ["a.md", "b.md", "c.md"] {
            assert_eq!(
                std::fs::read_to_string(workspace.join(name)).unwrap_or_default(),
                name,
                "{name} was planned late and still written"
            );
        }
        assert_eq!(
            engine.calls.lock().unwrap().clone(),
            vec![
                "plan", "draft", "report", "plan", "draft", "report", "plan", "draft",
                "report", "answer"
            ],
            "one plan, one draft and one clean report per task, then the final answer: {:?}",
            engine.prompts.lock().unwrap()
        );

        let plan = result.plan.expect("the turn has a plan");
        let roots: Vec<String> = plan.roots().iter().map(|s| s.description.clone()).collect();
        assert_eq!(roots, vec!["write a.md", "write b.md", "write c.md"]);
        assert!(
            plan.roots().iter().all(|root| root.status == StepStatus::Done),
            "a task whose steps all finished is done: {:?}",
            plan.roots().iter().map(|r| (r.description.clone(), r.status)).collect::<Vec<_>>()
        );
        let orphans: Vec<usize> = plan
            .steps
            .iter()
            .filter(|step| !step.is_answer() && step.parent.is_none() && !step.is_branch())
            .map(|step| step.number)
            .collect();
        assert!(orphans.is_empty(), "every call belongs to a task: {orphans:?}");

        // The per-task section is the point: the run-wide count cannot say
        // which of three tasks did not finish.
        assert!(result.report.contains("Tasks:"), "{}", result.report);
        assert!(result.report.contains("- write b.md: done 1/1, wrote b.md"), "{}", result.report);

        // The branch draft saw its own task and the tasks already done - not
        // the request's other work, and not the first task's raw results.
        let prompts = engine.prompts.lock().unwrap().clone();
        assert!(prompts[1].contains("Task: write b.md"), "{}", prompts[1]);
        assert!(
            prompts[1].contains("write a.md: done 1/1, wrote a.md"),
            "the second task is told what the first one produced: {}",
            prompts[1]
        );
        assert!(
            !prompts[1].contains("write c.md: done"),
            "a task that has not run is not reported as done: {}",
            prompts[1]
        );
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A task's own share of the turn's model calls (change 6).
    ///
    /// Three tasks, and a ceiling that pays for the first plan and the answer
    /// and nothing else. Task one arrives planned and runs; tasks two and three
    /// cannot afford their own draft, so they are *not started* - not failed,
    /// and not implied to have run. Before the share, task two's draft was paid
    /// for out of the calls the answer needed, and the turn ended unable to say
    /// what it had done.
    #[tokio::test]
    async fn a_task_that_cannot_afford_its_draft_is_not_started() {
        use crate::transport::CollectingSink;
        use crate::AllowAll;
        use jynuu_llm::{ChatReply, ChatRequest, ChatStats, EngineInfo, StreamChunk};

        struct Tasks {
            plans: std::sync::Mutex<Vec<serde_json::Value>>,
            calls: std::sync::Mutex<Vec<&'static str>>,
        }

        #[async_trait::async_trait]
        impl InferenceEngine for Tasks {
            fn name(&self) -> &'static str {
                "task-budget"
            }

            fn info(&self) -> EngineInfo {
                EngineInfo {
                    profile: jynuu_core::profile::ModelProfile {
                        tier: jynuu_core::profile::ModelTier::Large,
                        ..Default::default()
                    },
                    context: 32_768,
                    window: test_window(),
                    ..Default::default()
                }
            }

            async fn measure(
                &self,
                prepared: &jynuu_llm::PreparedRequest,
            ) -> std::result::Result<jynuu_llm::Measurement, jynuu_llm::CountError> {
                test_measure(prepared)
            }

            async fn chat(&self, _request: ChatRequest) -> jynuu_core::Result<ChatReply> {
                Ok(ChatReply {
                    text: "One file is written.".to_string(),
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
                if request.purpose == jynuu_llm::Purpose::Draft {
                    self.calls.lock().unwrap().push("draft");
                    sink(StreamChunk::Token(test_draft_body(&request)));
                    return Ok(ChatStats::default());
                }
                if request.purpose != jynuu_llm::Purpose::Plan {
                    let report = request
                        .messages
                        .first()
                        .map(|m| m.content.contains("reporting progress"))
                        .unwrap_or(false);
                    self.calls.lock().unwrap().push(if report { "report" } else { "answer" });
                    sink(StreamChunk::Token("One file is written.".to_string()));
                    return Ok(ChatStats::default());
                }
                self.calls.lock().unwrap().push("plan");
                let mut plans = self.plans.lock().unwrap();
                let text = if plans.is_empty() {
                    "{}".to_string()
                } else {
                    plans.remove(0).to_string()
                };
                sink(StreamChunk::Token(text));
                Ok(ChatStats::default())
            }

            async fn unload(&self) -> jynuu_core::Result<()> {
                Ok(())
            }
        }

        let write = |path: &str| {
            json!({
                "description": format!("write {path}"),
                "tool": "write",
                "parameters": { "path": path, "content": format!("{path}\n") }
            })
        };
        let workspace =
            std::env::temp_dir().join(format!("jynuu-task-budget-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        let engine = Arc::new(Tasks {
            // Only the first plan is ever asked for: the other two tasks cannot
            // afford a draft, and a draft that is not afforded must not be made.
            plans: std::sync::Mutex::new(vec![json!({
                "goal": "write three files",
                "tasks": [{"goal": "write a.md"}, {"goal": "write b.md"}, {"goal": "write c.md"}],
                "steps": [write("a.md"), {"description": "Answer", "tool": null, "parameters": {}}]
            })]),
            calls: std::sync::Mutex::new(Vec::new()),
        });
        let agent = Agent {
            engine: engine.clone(),
            registry: Arc::new(ToolRegistry::new(&workspace)),
            transport: Arc::new(Transport::new(CollectingSink::new())),
            gate: Arc::new(AllowAll),
            cancel: CancellationToken::new(),
        };
        let mut run = run_for("Write a.md, b.md and c.md", &workspace);
        // One plan, one draft, one report and one answer; nothing left for a
        // second task.
        run.call_ceiling = Some(4);

        let result = agent.run(run).await.expect("the turn completes");

        assert_eq!(
            engine.calls.lock().unwrap().clone(),
            vec!["plan", "draft", "report", "answer"],
            "no task was drafted on calls the answer needed"
        );
        assert_eq!(
            std::fs::read_to_string(workspace.join("a.md")).unwrap_or_default(),
            "a.md",
            "the task that could be afforded was done"
        );
        let plan = result.plan.expect("the turn has a plan");
        let roots = plan.roots();
        assert_eq!(roots[0].status, StepStatus::Done);
        assert_eq!(roots[1].status, StepStatus::Pending, "not started, not failed");
        assert_eq!(roots[2].status, StepStatus::Pending);
        assert!(
            result.report.contains("write b.md: not started"),
            "the report says the task did not start: {}",
            result.report
        );
        assert!(
            !result.report.contains("write b.md: failed"),
            "a task the turn could not afford did not fail: {}",
            result.report
        );
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A resumed branch tree does not redo the task it already finished.
    ///
    /// A resumed run re-plans the request, and every task after the first is
    /// drafted *when the run reaches it* - after the resume pass has already
    /// walked the plan. Left there, the grafted steps were never matched to the
    /// job log and a finished task ran a second time. The proof is the notice
    /// the graft now emits and the step it settles: task two's write is taken
    /// from the log, re-probed against the file, and not run again.
    #[tokio::test]
    async fn a_resumed_branch_does_not_redo_the_task_it_finished() {
        use crate::transport::CollectingSink;
        use crate::{AllowAll, run_state};
        use jynuu_llm::{ChatReply, ChatRequest, ChatStats, EngineInfo, StreamChunk};

        struct TwoTasks {
            plans: std::sync::Mutex<Vec<serde_json::Value>>,
            calls: std::sync::Mutex<Vec<&'static str>>,
        }

        #[async_trait::async_trait]
        impl InferenceEngine for TwoTasks {
            fn name(&self) -> &'static str {
                "resume-tree"
            }

            fn info(&self) -> EngineInfo {
                EngineInfo {
                    profile: jynuu_core::profile::ModelProfile {
                        tier: jynuu_core::profile::ModelTier::Large,
                        ..Default::default()
                    },
                    context: 32_768,
                    window: test_window(),
                    ..Default::default()
                }
            }

            async fn measure(
                &self,
                prepared: &jynuu_llm::PreparedRequest,
            ) -> std::result::Result<jynuu_llm::Measurement, jynuu_llm::CountError> {
                test_measure(prepared)
            }

            async fn chat(&self, _request: ChatRequest) -> jynuu_core::Result<ChatReply> {
                Ok(ChatReply {
                    text: "Both files are written.".to_string(),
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
                if request.purpose != jynuu_llm::Purpose::Plan {
                    self.calls.lock().unwrap().push("answer");
                    sink(StreamChunk::Token("Both files are written.".to_string()));
                    return Ok(ChatStats::default());
                }
                self.calls.lock().unwrap().push("plan");
                let mut plans = self.plans.lock().unwrap();
                let text = if plans.is_empty() {
                    "{}".to_string()
                } else {
                    plans.remove(0).to_string()
                };
                sink(StreamChunk::Token(text));
                Ok(ChatStats::default())
            }

            async fn unload(&self) -> jynuu_core::Result<()> {
                Ok(())
            }
        }

        let write = |path: &str| {
            json!({
                "description": format!("write {path}"),
                "tool": "write",
                "parameters": { "path": path, "content": format!("{path}\n") }
            })
        };
        let workspace =
            std::env::temp_dir().join(format!("jynuu-resume-tree-{}", uuid::Uuid::new_v4()));
        let runs = std::env::temp_dir().join(format!("jynuu-tree-runs-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        // What the previous run left: b.md written, and the job that says so.
        std::fs::write(workspace.join("b.md"), "b.md\n").expect("the finished task's file");
        let mut state = run_state::RunState::begin("run_prev", None, "Write a.md and b.md");
        state.status = run_state::RunStatus::Stopped;
        state.goal = "write two files".into();
        state.jobs = vec![run_state::Job {
            number: 1,
            description: "write b.md".into(),
            tool: Some("write".into()),
            status: StepStatus::Done,
            signature: crate::orchestrator::call_signature(
                "write",
                &json!({ "path": "b.md", "content": "b.md\n" }),
            ),
            verification: Some("l1".into()),
            error: None,
            task: Some("write b.md".into()),
            parameters: Some(json!({"path": "b.md", "content": "b.md\n"})),
            result: None,
        }];
        run_state::save(&runs, &mut state).expect("the state file");

        let engine = Arc::new(TwoTasks {
            plans: std::sync::Mutex::new(vec![
                json!({
                    "goal": "write two files",
                    "tasks": [{"goal": "write a.md"}, {"goal": "write b.md"}],
                    "steps": [write("a.md"), {"description": "Answer", "tool": null, "parameters": {}}]
                }),
                json!({
                    "goal": "write b.md",
                    "steps": [write("b.md"), {"description": "Answer this task", "tool": null, "parameters": {}}]
                }),
            ]),
            calls: std::sync::Mutex::new(Vec::new()),
        });
        let agent = Agent {
            engine: engine.clone(),
            registry: Arc::new(ToolRegistry::new(&workspace)),
            transport: Arc::new(Transport::new(CollectingSink::new())),
            gate: Arc::new(AllowAll),
            cancel: CancellationToken::new(),
        };
        let mut run = run_for("Write a.md and b.md", &workspace);
        run.run = Some(run_state::Active::new(runs.clone(), state));

        let result = agent.run(run).await.expect("the turn completes");

        assert!(
            result.steps.iter().any(|row| row.content.contains("already done in run run_prev")),
            "the graft says what it took from the log: {:#?}",
            result.steps.iter().map(|row| row.content.clone()).collect::<Vec<_>>()
        );
        let plan = result.plan.expect("the turn has a plan");
        let second = plan
            .steps
            .iter()
            .find(|step| step.parent.is_some() && step.parameters["path"] == "b.md")
            .expect("task two's step is in the plan");
        assert_eq!(second.status, StepStatus::Done, "taken from the log, not run again");
        assert_eq!(
            second.verification.as_deref(),
            Some("l1"),
            "and re-probed against the file rather than trusted"
        );
        assert_eq!(
            std::fs::read_to_string(workspace.join("b.md")).unwrap_or_default(),
            "b.md\n",
            "the finished task's file is untouched"
        );
        let _ = std::fs::remove_dir_all(&workspace);
        let _ = std::fs::remove_dir_all(&runs);
    }
}

