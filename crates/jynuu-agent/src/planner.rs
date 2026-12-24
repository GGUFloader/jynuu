//! The planner: the only gate to tool execution.
//!
//! It asks for JSON, repairs malformed JSON once with a hint, then normalizes
//! what came back. Three rules are load-bearing and all three were bugs first:
//!
//! * the prompt's step cap and the clamp are the same number. A prompt saying
//!   "max 6" in front of a clamp that allows 20 teaches the model to plan small
//!   for nothing, and every preset above six was decoration;
//! * a step whose *arguments* are invalid is repaired before anything is
//!   dropped. A live run planned `edit` with `oldString`/`newString`
//!   under the wrong keys, so the call had no `path`; dropping the step left
//!   the turn with nothing that could change the file, reported to the user as
//!   "the requested changes were not completed".
//! * a plan with no tool step is a refusal, not a plan. It comes back as
//!   `Drafted::Refusal` with the model's own words, so the caller can ask again
//!   with a smaller ask and, failing that, report what the model said instead
//!   of an apology that names nothing.

use crate::transport::Transport;
use jynuu_core::config::{
    ReasoningEffort, TurnClass, MAX_STEP_PARAMETER_REPAIRS, MAX_TOKENS, MAX_TOKENS_DRAFT,
};
use jynuu_core::presets::AgentPreset;
use jynuu_core::profile::ModelProfile;
use jynuu_core::Result;
use jynuu_llm::{budget_for, CallBudget, ChatMessage, ChatRequest, InferenceEngine, Purpose};
use jynuu_protocol::{Deliverable, Plan, PlanStep, StepStatus};
use serde_json::{json, Value};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

pub struct PlanInput<'a> {
    pub message: &'a str,
    pub history: &'a [ChatMessage],
    pub preset: &'a AgentPreset,
    pub catalog: &'a str,
    /// A system prompt the client supplied, when it did. It is part of the
    /// shared preamble, so the answer call has to be given the same one or the
    /// two calls stop sharing a prefix.
    pub system_prompt: Option<&'a str>,
    /// Documents the user named this turn, as paths. The planner is told they
    /// are reachable; nothing else outside the workspace is.
    pub documents: &'a [String],
    /// What is actually in the workspace, capped. The planner used to plan
    /// against a catalog and nothing else, so it guessed paths and planned
    /// reads of files that were never there.
    pub workspace_note: &'a str,
    pub mode_note: &'a str,
    /// The tools this turn may actually use, so the plan's schema can only
    /// name real ones.
    pub tool_names: &'a [String],
    /// What kind of turn this is, decided before any model call. It shapes the
    /// prompt; the effort is the user's chosen level, whatever the class.
    pub class: TurnClass,
    /// How hard the model thinks while it plans. The planner is the gate to
    /// tool execution, so a turn that was told to think less plans less
    /// carefully - that is the choice the user made, not a default to override.
    pub reasoning_effort: ReasoningEffort,
    /// The most steps this model can hold a plan for. The preset's budget is
    /// what the task allows; this is what the model does, and the smaller of
    /// the two is what the prompt asks for.
    pub step_ceiling: usize,
    /// The loaded model's profile. The system prompt's model adapters match on
    /// its label/architecture, so the plan call, the action call and the answer
    /// call all render the same head.
    pub model: &'a ModelProfile,
}

/// The part of a prompt that does not change from call to call: who the model
/// is, and which tools exist this turn.
///
/// Every model call in a turn starts with exactly this string, and it is the
/// same string from one turn to the next. That is not tidiness - it is what
/// makes the engine's prompt cache work at all. `llama-server` keeps the KV of
/// the prompt it last saw and re-reads only the part that differs; with the
/// catalog at the front and the request at the end, a turn re-reads a few
/// hundred tokens instead of the whole menu.
///
/// It used to be the other way round. Each purpose had its own system prompt -
/// the planner's listed the catalog, the answer call's did not mention tools at
/// all - so two consecutive calls shared no prefix, and every call re-read the
/// catalog. With 34 tools that is ~3,300 tokens, which on a CPU-bound model is
/// eighteen seconds of the model saying nothing, every single message.
pub fn preamble(
    preset: &AgentPreset,
    catalog: &str,
    system_prompt: Option<&str>,
    tools: &[String],
    model: &ModelProfile,
) -> String {
    let base = match system_prompt {
        Some(prompt) if !prompt.trim().is_empty() => prompt.to_string(),
        _ => jynuu_core::prompt::render_system(preset, tools, model),
    };
    if catalog.trim().is_empty() {
        return base;
    }
    format!("{base}\n\nTools:\n{catalog}")
}

/// The shell rule, re-exported for the parameter-fill and repair prompts.
/// The system preamble carries it only when the turn actually offers a shell.
pub(crate) use jynuu_core::prompt::shell_note;

pub fn plan_prompt(input: &PlanInput<'_>) -> String {
    let budget = input.preset.step_budget().min(input.step_ceiling);
    let workspace = if input.workspace_note.trim().is_empty() {
        String::new()
    } else {
        format!(
            "\nThe workspace, as it is on disk right now:\n{}\n",
            input.workspace_note
        )
    };
    let documents = if input.documents.is_empty() {
        String::new()
    } else {
        format!(
            "\nThe user handed you these documents this turn. They are readable by \
             find_in_document and open_document even though they sit outside the workspace:\n{}\n",
            input
                .documents
                .iter()
                .map(|path| format!("- {path}"))
                .collect::<Vec<_>>()
                .join("\n")
        )
    };
    format!(
        "Write a plan for the request. Reply with JSON only, no prose and no code fence.\n\n\
         Purpose: say what the user actually wants in `goal` - one sentence, and every step\n\
         serves it. If this catalog cannot serve the request - no file, folder or task it can\n\
         reach - the answer step asks one short question naming what you need; a question is a\n\
         real answer, so do not plan around a guess.\n\n\
         Shape:\n\
         {{\"goal\": \"one sentence\", \"remaining\": [\"work the batch below does not do\"], \
         \"steps\": [{{\"description\": \"what this step does\", \"tool\": \"tool_name\", \
         \"parameters\": {{...}}}}, ...]}}\n\n\
         Rules:\n\
         - A plan is one batch, not the whole job: up to {budget} steps, and the last has \"tool\": null\n\
         and answers the request, not the plan. So write `remaining` first: every piece of the request\n\
         the batch below will not do, one short line each, in the order the work has to happen. Then\n\
         write the first {budget} steps of that list. Never refuse because the work is long, and never\n\
         reply with a plan that has no tool steps when the request names files - start the work and let\n\
         the answer step say what is still undone.\n\
         - `remaining` is the continuation, not a summary: every line is work this batch does not do,\n\
         so a later batch can pick it up without re-reading the request. Omit it only when the batch\n\
         below is the whole request, which is most of the time. Never repeat a step from `steps` in it.\n\
         - A batch that reads and never writes is half a batch. When the request names files and says\n\
         what to do to them, the read and the write belong to the same batch, so plan them in pairs\n\
         rather than reading everything first and leaving every write in `remaining`.\n\
         - Only tools from the catalog above, with exactly the parameter names it lists; a tool not\n\
         listed does not exist.\n\
         - Read before you claim: read a named file; find_file when it is only described;\n\
         open_document to open one; find_in_document for where something is in a document.\n\
         - Name the request's deliverables first, in `deliverables`: every file the request requires\n\
         you to produce or change, with its path and what it must be. Do not name a file you only\n\
         read, and do not invent one the request did not ask for. A run that ends without producing\n\
         a deliverable fails, so a plan that reads and never writes is a plan that fails.\n\
         - When the request asks for more than one separate thing - four tasks, each with its own\n\
         work - name them in `tasks`, one short line each, in the order they must happen. Plan only\n\
         the first one in `steps`; each later task is planned when the run reaches it, with that\n\
         task alone in view. Do not flatten several tasks into one chain, and do not describe the\n\
         same task twice. Leave `tasks` out when the request is one thing, which is most of the\n\
         time: a single task is just a plan, and a task list of one costs a plan call for nothing.\n\
         - Never repeat a call, and never invent data. When a step needs data an earlier step in\n\
         this batch produces, write `STEP_<n>.result` as that parameter's value: the whole result\n\
         text of step n, substituted when the step runs. When a parameter needs one line of it\n\
         and not the whole thing, write `STEP_<n>.result#L<k>` for line k of that result - a\n\
         document's marker line, its title. Read a file in one step and reference it\n\
         in the next rather than guessing what it contains, and never reference a step that comes\n\
         later. If no earlier step can produce it, use the tool that produces it in one call\n\
         (file_inventory writes a folder's files as a workbook); otherwise plan the read and answer\n\
         from what it found.\n\
         - Use the fewest steps that work. One tool step is normal for a simple request, and a\n\
         step that answers is always the last one.\n\
         - Commit to the first plan that satisfies these rules. Do not weigh alternatives, and do\n\
         not plan for requests that were not made.\n\
         - A step that writes a file carries the path, and its description says what the file must\n\
         contain. Never put a file's contents in the plan: the body is written when the step runs,\n\
         from the user's own words. A plan that tries to carry a body loses it.\n\
         - Plan against the workspace below. Do not read a file that is not in it, and do not\n\
         guess a path; find_file is for a file that is only described.\n\
         - The last step answers, and its description lists every concrete thing the user asked\n\
         for, so the answer can be held to it.\n\
         - An `edit` step's `oldString` must be text that exists in the file: read the file\n\
         in an earlier step and reference its content, or plan the read first. Never guess an\n\
         `oldString` for a file you have not read.\n\
         {workspace}\
         {mode_note}\
         {documents}\n\
         Request:\n{message}",
        budget = budget,
        workspace = workspace,
        mode_note = input.mode_note,
        documents = documents,
        message = input.message
    )
}

/// The plan request: the shared preamble, then the stored conversation, then the
/// request itself.
///
/// The order is functional, not cosmetic. The chat template is Jinja, and it
/// refuses a system message anywhere but the start
/// (`System message must be at the beginning.`). Appending it after the history
/// broke every second turn of a session - the first turn has no history to put
/// it behind, which is why the failure only showed up once a conversation
/// existed.
///
/// The instruction sits in the user turn rather than in the system prompt so
/// that the system prompt can be the *same string* the answer call sends. Two
/// calls that share a system prompt share a cached prefix; two calls that each
/// write their own share nothing.
pub fn plan_messages(input: &PlanInput<'_>) -> Vec<ChatMessage> {
    plan_messages_with(input, "")
}

/// The same messages, with a section appended to the request.
///
/// A later batch of a long request is the same request, asked again with what
/// the earlier batches did in front of it. Appending rather than replacing is
/// what keeps the prompt's prefix intact: the preamble, the history and the
/// request are byte-identical to the first batch, so the engine re-reads the
/// batch note and not the conversation.
fn plan_messages_with(input: &PlanInput<'_>, extra: &str) -> Vec<ChatMessage> {
    let mut messages = Vec::with_capacity(input.history.len() + 2);
    messages.push(ChatMessage::system(preamble(
        input.preset,
        input.catalog,
        input.system_prompt,
        input.tool_names,
        input.model,
    )));
    messages.extend(input.history.iter().cloned());
    let mut prompt = plan_prompt(input);
    if !extra.is_empty() {
        prompt.push_str(extra);
    }
    messages.push(ChatMessage::user(prompt));
    messages
}

/// What a later batch is told: what is done, and what the previous batch said
/// was left.
///
/// The two lists are the whole mechanism. Without `done` the model re-plans
/// work it already finished; without `remaining` it re-derives the rest of the
/// request from a conversation that has since grown by twenty step results.
/// Both were how a long job turned into a turn that did the first batch twice.
pub fn batch_note(done: &[String], remaining: &[String], budget: usize) -> String {
    let mut note = String::from(
        "\n\nThis is the next batch of the request above, not a new request. \
         Do not repeat a step that is already done.\n",
    );
    if !done.is_empty() {
        note.push_str("\nAlready done:\n");
        for line in done {
            note.push_str(&format!("- {line}\n"));
        }
    }
    note.push_str("\nStill to do, in the order the work has to happen:\n");
    for line in remaining {
        note.push_str(&format!("- {line}\n"));
    }
    note.push_str(&format!(
        "\nPlan the next {budget} steps of that list and nothing else. Put whatever you cannot \
         fit back in `remaining`, keeping its order. The answer step of this batch says what this \
         batch did - the request is only finished when `remaining` is empty, and it is not a \
         failure to still have work left."
    ));
    note
}

/// The shape a plan is allowed to take, as a JSON schema.
///
/// The prompt asks for this shape in prose and the model mostly obliges, which
/// is why the repair path exists: "mostly" is not a property a gate can rely
/// on. With the schema the engine will not emit anything else, so a malformed
/// plan stops being a case to handle and becomes an impossible one.
///
/// `tool` is an enum of the tools this turn may actually use, plus `null` for
/// the step that answers. A plan can therefore no longer name a tool that does
/// not exist, which was the other way a plan failed.
pub fn plan_schema(tool_names: &[String]) -> Value {
    let mut tools: Vec<Value> = tool_names.iter().map(|name| json!(name)).collect();
    tools.push(Value::Null);
    json!({
        "type": "object",
        "properties": {
            "goal": { "type": "string" },
            // Declared before `remaining` and `steps` for the same reason
            // `remaining` is: a constrained decoder emits properties in schema
            // order, so the model says what the request owes *before* it starts
            // picking steps. A plan that reads eleven files and writes nothing
            // is a plan that never named a deliverable.
            "deliverables": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "note": { "type": "string" }
                    },
                    "required": ["path"],
                    "additionalProperties": false
                }
            },
            // Declared before `steps` for the same reason the others are: the
            // model has to say how many separate things the request asks for
            // *before* it plans one of them. Four tasks flattened into one
            // chain is how the first task eats the whole batch budget and the
            // other three are never planned at all.
            "tasks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": { "goal": { "type": "string" } },
                    "required": ["goal"],
                    "additionalProperties": false
                }
            },
            // Declared before `steps` on purpose: a constrained decoder emits
            // properties in schema order, so the model writes down the rest of
            // the job *before* it starts picking a batch out of it. The other
            // order produced plans that read eleven files and put every write
            // in a `remaining` list it had already stopped thinking about.
            "remaining": {
                "type": "array",
                "items": { "type": "string" }
            },
            "steps": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "description": { "type": "string" },
                        "tool": { "enum": tools },
                        "parameters": { "type": "object" }
                    },
                    "required": ["description", "tool", "parameters"],
                    "additionalProperties": false
                }
            }
        },
        "required": ["goal", "steps"],
        "additionalProperties": false
    })
}

/// The shape one re-planned step is allowed to take.
///
/// Same enum trick as `plan_schema`, for the same reason: a re-plan that names
/// a tool this run cannot use is a call refused *after* the model has already
/// been paid for it. There is no `null` here - a gap is closed by running
/// something, and a step that answers is what the answer step already is.
pub fn single_step_schema(tool_names: &[String]) -> Value {
    json!({
        "type": "object",
        "properties": {
            "tool": { "enum": tool_names.iter().map(|name| json!(name)).collect::<Vec<_>>() },
            "parameters": { "type": "object" },
            "description": { "type": "string" }
        },
        "required": ["tool", "parameters", "description"],
        "additionalProperties": false
    })
}

/// The schema a call that writes a tool call's parameters is constrained to.
///
/// It is the tool's own schema with one change: the parameter the agent drafts
/// when the step runs is dropped from `required`. A constrained decoder *must*
/// emit every required key, so leaving `content` required would make every
/// repair spend its whole `MAX_TOKENS_REPAIR` budget writing a file body at 800
/// tokens - a truncated file that reports success, which is the failure the
/// draft path exists to avoid. The key stays in `properties`: nothing here may
/// forbid a parameter the executor accepts, and a body that is already right is
/// kept by the merge that follows the reply.
///
/// Everything else is left alone on purpose. `additionalProperties: false`
/// would read tidier and could refuse a key a tool reads without declaring it -
/// a repair that cannot produce what the executor accepts is a repair that
/// cannot work.
pub fn parameters_schema(schema: &Value, drafted: Option<&str>) -> Value {
    let mut schema = schema.clone();
    if schema.get("type").is_none() {
        if let Some(object) = schema.as_object_mut() {
            object.insert("type".to_string(), json!("object"));
        }
    }
    let Some(drafted) = drafted else {
        return schema;
    };
    if let Some(required) = schema.get_mut("required").and_then(Value::as_array_mut) {
        required.retain(|key| key.as_str() != Some(drafted));
    }
    schema
}

/// What a planning call came back with.
///
/// The three cases are kept apart because the caller routes them differently
/// and a `None` could not tell them apart: a refusal is a model that understood
/// the request and declined its size, `Nothing` is a reply with no usable plan
/// in it, and only the first of those is worth asking again - with something the
/// model has not been told yet.
pub enum Drafted {
    /// A plan with at least one tool step.
    Plan(Plan),
    /// The model answered instead of planning, so nothing would run.
    ///
    /// `said` is what it wrote, kept because it is the only evidence the turn
    /// has: the reported failure was "48 steps is too many" with zero tool
    /// calls, and the turn replaced that sentence with an apology. `size` says
    /// whether it complained about the size of the job - that is the case a
    /// smaller ask can fix, and the case where a report has to say so.
    Refusal { said: String, size: bool },
    /// No usable plan and no refusal: not JSON, or JSON with no steps.
    Nothing,
}

/// Ask for a plan and normalize it. Returns `Drafted::Nothing` when the model
/// produced nothing usable, which the caller reports as an honest wrap-up
/// rather than inventing steps.
pub async fn create_plan(
    engine: Arc<dyn InferenceEngine>,
    transport: &Transport,
    input: &PlanInput<'_>,
    cancel: &CancellationToken,
) -> Result<Drafted> {
    ask(engine, transport, input, "", None, cancel).await
}

/// Ask again, for a planner that refused the size of the request.
///
/// `steps` is the rung of the ladder: the batch budget first, then a single
/// step. The brief names a number the model can hold and says where the rest of
/// the work goes, which is the whole of what the refusal was missing.
pub async fn create_plan_chunked(
    engine: Arc<dyn InferenceEngine>,
    transport: &Transport,
    input: &PlanInput<'_>,
    said: &str,
    steps: usize,
    cancel: &CancellationToken,
) -> Result<Drafted> {
    let extra = chunk_note(said, steps);
    ask(engine, transport, input, &extra, None, cancel).await
}

/// The words of a refusal, when a plan is one.
///
/// A plan with no tool step runs nothing, so it cannot be the answer to a
/// request that needs work: the model either answered the request outright or
/// refused its size. The text is read from the answer step first and the goal
/// second, because a small model puts the complaint in whichever field it fills
/// first.
pub fn refusal_of(plan: &Plan) -> Option<String> {
    if plan.steps.iter().any(|step| step.tool.is_some()) {
        return None;
    }
    let answer = plan
        .steps
        .iter()
        .rev()
        .find(|step| step.is_answer())
        .map(|step| step.description.trim())
        .filter(|text| !text.is_empty());
    let said = answer.unwrap_or_else(|| plan.goal.trim());
    Some(if said.is_empty() {
        "No step was planned for that request.".to_string()
    } else {
        said.to_string()
    })
}

/// Whether a sentence is a complaint about the size of the job rather than an
/// answer to it.
///
/// This is a classifier for prose a model wrote, so it is a phrase list and not
/// a parser: the point is only to tell "48 steps is too many" from "the file
/// has three sections", and the two are not close.
pub fn complains_of_size(text: &str) -> bool {
    const PHRASES: &[&str] = &[
        "too many",
        "too large",
        "too big",
        "too long",
        "too complex",
        "too much to plan",
        "exceeds",
        "cannot plan",
        "can't plan",
        "not able to plan",
        "unable to plan",
    ];
    let lower = text.to_lowercase();
    PHRASES.iter().any(|phrase| lower.contains(phrase))
}

/// The brief for a planner that refused the size of a request.
///
/// Three things were missing from the ask that produced the refusal, and this
/// says all three: the number of steps allowed, that a batch is the unit of a
/// plan, and where the rest of the work goes. `steps` is the rung - the batch
/// budget, then one - because asking the same question again cannot produce a
/// different answer and a plan call is minutes on a CPU-bound model.
pub fn chunk_note(said: &str, steps: usize) -> String {
    let said = said.trim();
    let said = if said.is_empty() {
        "The request is too large to plan."
    } else {
        said
    };
    let noun = if steps == 1 { "step" } else { "steps" };
    format!(
        "\n\nYou answered this request instead of planning it: \"{said}\". That is a refusal, and \
         a turn with no tool step runs nothing.\n\
         \n\
         The request is one batch, not the whole job. Write at most {steps} {noun} that make real \
         progress on the first part of it, and put every item that does not fit in `remaining`, \
         one line each, keeping its order. Do not count the whole job before starting, and do not \
         answer the request inside the plan: a step with \"tool\": null only reports what the tool \
         steps did.\n\
         \n\
         {steps} {noun} is a complete answer here. The next batch is asked for afterwards, and the \
         request is finished when `remaining` is empty - it is not a failure to still have work \
         left."
    )
}

/// The next batch of a request that needs more than one plan.
///
/// Same call, same schema, same retry - only the request text grows a section
/// saying what is done and what the previous batch left. That is deliberate:
/// a second planner with its own prompt would be a second set of rules for the
/// same gate.
pub async fn create_next_batch(
    engine: Arc<dyn InferenceEngine>,
    transport: &Transport,
    input: &PlanInput<'_>,
    done: &[String],
    remaining: &[String],
    cancel: &CancellationToken,
) -> Result<Drafted> {
    let budget = input.preset.step_budget().min(input.step_ceiling);
    let extra = batch_note(done, remaining, budget);
    ask(engine, transport, input, &extra, None, cancel).await
}

/// Plan one task of the request, when the run reaches it.
///
/// The same request, asked again with one task in view. It shares the prompt's
/// prefix with every other call of the turn, so the engine re-reads the note and
/// not the conversation.
pub async fn create_branch(
    engine: Arc<dyn InferenceEngine>,
    transport: &Transport,
    input: &PlanInput<'_>,
    node: &PlanStep,
    done: &[String],
    cancel: &CancellationToken,
) -> Result<Drafted> {
    let budget = input.preset.step_budget().min(input.step_ceiling);
    let extra = crate::branch::note(node, done, budget);
    ask(engine, transport, input, &extra, Some(node.number), cancel).await
}

async fn ask(
    engine: Arc<dyn InferenceEngine>,
    transport: &Transport,
    input: &PlanInput<'_>,
    extra: &str,
    step: Option<usize>,
    cancel: &CancellationToken,
) -> Result<Drafted> {
    transport.announce("Planning...");
    transport.phase("planning", Some("running"));
    let messages = plan_messages_with(input, extra);
    let schema = plan_schema(input.tool_names);

    let mut attempt = 0;
    let mut hint = String::new();
    while attempt < 2 {
        // Every attempt runs at the effort the user chose: a retry repeats the
        // question, it does not quietly think harder than the setting.
        let budget = budget_for(Purpose::Plan, input.reasoning_effort, MAX_TOKENS);
        // Bracketed as a model call, so the UI opens a thought under this
        // step, draws its counter against this call's budget, and closes it
        // the moment the call ends.
        let _call = transport.start_call("planning", step, &budget);
        let mut request = budget
            .apply(ChatRequest::new(Purpose::Plan, messages.clone()))
            .with_json_schema(schema.clone())
            .with_cancel(cancel);
        if !hint.is_empty() {
            request.messages.push(ChatMessage::user(hint.clone()));
        }
        // The plan is asked for over the streaming endpoint for one reason: the
        // model thinks before it answers, and a non-streaming call turned that
        // thinking into a frozen "Planning..." label for as long as it ran.
        //
        // The reasoning is shown as reasoning. The JSON goes to the drafting
        // panel and nowhere else: a plan is not prose, and braces arriving in
        // the reply bubble would be the reader watching the wrong thing.
        let collected = std::sync::Mutex::new(String::new());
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
        let _stats = engine.chat_stream(request, &sink, cancel).await?;
        let text = collected.into_inner().unwrap_or_else(|poisoned| poisoned.into_inner());
        let cleaned = jynuu_core::token_cleaner::clean("qwen4exp", &text);
        let candidate = jynuu_core::json::extract_json(&cleaned)
            .or_else(|| jynuu_core::json::extract_json(&jynuu_core::json::strip_code_fence(&text)));
        match candidate {
            Some(value) => {
                if let Some(plan) = normalize(&value, input.preset, input.step_ceiling) {
                    // A plan whose only step answers is a refusal wearing the
                    // shape of a plan: the model read the step budget, counted
                    // a longer request, and gave up instead of starting. It is
                    // returned rather than retried here, because the retry that
                    // works says something this call has not said - a step
                    // count the model is allowed, and where the rest of the
                    // work goes. Repeating the same question in this loop is
                    // what turned the original failure into an apology.
                    return Ok(match refusal_of(&plan) {
                        Some(said) => {
                            let size = complains_of_size(&said) || complains_of_size(&plan.goal);
                            Drafted::Refusal { said, size }
                        }
                        None => Drafted::Plan(plan),
                    });
                } else {
                    hint = "That JSON had no usable steps. Reply with the shape again, and give at \
                            least one step. A step that only answers has \"tool\": null."
                        .to_string();
                }
            }
            None => {
                hint = "That was not JSON. Reply with JSON only: {\"goal\": \"...\", \"steps\": \
                        [...]}. No prose before or after."
                    .to_string();
            }
        }
        attempt += 1;
    }
    Ok(Drafted::Nothing)
}

fn normalize(value: &Value, preset: &AgentPreset, step_ceiling: usize) -> Option<Plan> {
    let goal = value
        .get("goal")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let raw_steps = value.get("steps")?.as_array()?;
    let mut steps = Vec::new();
    for (index, raw) in raw_steps.iter().enumerate() {
        let description = raw
            .get("description")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .unwrap_or("")
            .to_string();
        let tool = raw
            .get("tool")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|name| !name.is_empty() && *name != "null")
            .map(str::to_string);
        let parameters = raw
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| json!({}));
        if description.is_empty() && tool.is_none() {
            continue;
        }
        steps.push(PlanStep {
            number: index + 1,
            description: if description.is_empty() {
                format!("Run {}", tool.clone().unwrap_or_default())
            } else {
                description
            },
            tool,
            parameters,
            status: StepStatus::Pending,
            ..PlanStep::default()
        });
    }
    if steps.is_empty() {
        return None;
    }
    let budget = preset.step_budget().min(step_ceiling);
    // What the model wrote past the budget is continuation, not waste. It used
    // to be dropped on the floor, so a plan clamped from 40 steps to 20 lost
    // the second half of the job and the answer said the rest was undone.
    let mut remaining = remaining_lines(value);
    if steps.len() > budget {
        for step in steps.drain(budget..) {
            if step.is_answer() {
                continue;
            }
            remaining.push(step.description);
        }
    }
    // The plan must end with an answer step. If the model wrote only tool
    // steps, the answer is appended rather than hoped for.
    let ends_with_answer = steps
        .last()
        .map(|step| step.is_answer())
        .unwrap_or(false);
    if !ends_with_answer {
        steps.push(PlanStep {
            number: steps.len() + 1,
            description: "Answer the request using what the tools found".into(),
            tool: None,
            parameters: json!({}),
            ..PlanStep::default()
        });
    }
    let deliverables = deliverables_of(value);
    // A model-written plan declares the blast radius it just chose: the
    // deliverables, and every path its own steps name. A rewrite of a failed
    // call may not move a write outside that; a continuation batch extends it
    // in code, because new work is not drift.
    let mut scope: Vec<String> = deliverables.iter().map(|item| item.path.clone()).collect();
    scope.extend(crate::report::declared_paths(&steps));
    scope.sort();
    scope.dedup();
    // Several separate tasks are a tree, not a chain. The model named them
    // before it planned anything, so the shape is known here; what each later
    // task *contains* is drafted when the run arrives at it, because a plan
    // written now cannot hold what the earlier tasks will find.
    let tasks = task_goals(value);
    let mut plan = if tasks.len() >= 2 {
        branch_plan(tasks, steps, goal, deliverables, remaining)
    } else {
        Plan { goal, steps, remaining, deliverables, scope: Vec::new() }
    };
    plan.scope = scope;
    plan.renumber();
    Some(plan)
}

/// The task list, cleaned. Empty when the request is one thing.
///
/// A duplicate line is dropped: the same task twice is two branch nodes and
/// two plan calls for one piece of work. The list is capped because each entry
/// is a model call, and a request that names forty things is a request to ask
/// about, not to spend forty plans on.
fn task_goals(value: &Value) -> Vec<String> {
    let Some(items) = value.get("tasks").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut out: Vec<String> = Vec::new();
    for item in items {
        let goal = item
            .get("goal")
            .and_then(Value::as_str)
            .or_else(|| item.as_str())
            .map(|text| one_line(text, 160))
            .unwrap_or_default();
        if goal.is_empty() || out.iter().any(|seen| seen.eq_ignore_ascii_case(&goal)) {
            continue;
        }
        out.push(goal);
        if out.len() == jynuu_core::config::MAX_TASKS {
            break;
        }
    }
    out
}

/// The plan for a request that named several tasks.
///
/// The shape is: one `Branch` node per task, the first task's steps under the
/// first branch, then the answer. A later branch has no children yet - that is
/// the point. It is drafted when the run gets there, so task four is planned
/// against what tasks one to three actually produced instead of against a
/// guess made before any of them ran.
fn branch_plan(
    tasks: Vec<String>,
    steps: Vec<PlanStep>,
    goal: String,
    deliverables: Vec<Deliverable>,
    remaining: Vec<String>,
) -> Plan {
    let mut answer = steps
        .iter()
        .rev()
        .find(|step| step.is_answer())
        .cloned()
        .unwrap_or_else(|| PlanStep {
            description: "Answer the request using what the tools found".into(),
            ..PlanStep::default()
        });
    let planned: Vec<PlanStep> = steps.into_iter().filter(|step| !step.is_answer()).collect();

    let mut out: Vec<PlanStep> = Vec::new();
    for (index, task) in tasks.iter().enumerate() {
        // Numbered as it is pushed. A cloned step that kept the number it had
        // in the model's own list would collide with a branch node, and
        // `renumber` - which remaps parents through the old numbers - would
        // then attach every child to whichever step happened to share its
        // number. That bug put task two's write under task one.
        let number = out.len() + 1;
        out.push(PlanStep {
            number,
            description: task.clone(),
            kind: jynuu_protocol::NodeKind::Branch,
            depth: 0,
            ..PlanStep::default()
        });
        // The steps the model wrote belong to the task it planned: the first
        // one. Handing them to no branch would leave them parentless, and a
        // failure in them would be counted against the whole run instead of
        // against the task that owns them.
        if index == 0 {
            for step in &planned {
                let child = out.len() + 1;
                out.push(PlanStep {
                    number: child,
                    parent: Some(number),
                    depth: 1,
                    ..step.clone()
                });
            }
        }
    }
    answer.number = out.len() + 1;
    answer.parent = None;
    answer.depth = 0;
    out.push(answer);
    Plan {
        goal,
        steps: out,
        deliverables,
        remaining,
        scope: Vec::new(),
    }
}

/// The `deliverables` array, cleaned.
///
/// A path that is empty, absolute or climbs out of the workspace is dropped: a
/// deliverable the probe cannot resolve would fail the run for a reason that is
/// not the run's fault.
fn deliverables_of(value: &Value) -> Vec<Deliverable> {
    let Some(items) = value.get("deliverables").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut out: Vec<Deliverable> = Vec::new();
    for item in items {
        let path = item
            .get("path")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("");
        if path.is_empty()
            || path.starts_with('/')
            || path.contains("..")
            || path.contains(':')
        {
            continue;
        }
        if out.iter().any(|existing| existing.path == path) {
            continue;
        }
        out.push(Deliverable {
            path: path.to_string(),
            note: item
                .get("note")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_string(),
        });
        if out.len() == MAX_DELIVERABLES {
            break;
        }
    }
    out
}

/// How many deliverables one plan may name. A request that owes more than this
/// is a request whose plan will not fit in one batch anyway, and `remaining`
/// already carries the rest of the work.
const MAX_DELIVERABLES: usize = 32;

#[cfg(test)]
mod deliverables_tests {
    use super::*;

    fn plan_of(value: serde_json::Value) -> Plan {
        normalize(
            &value,
            &jynuu_core::presets::default_preset(),
            jynuu_core::config::PLAN_STEP_CEILING,
        )
        .expect("a plan")
    }

    #[test]
    fn a_plan_names_its_deliverables_and_its_scope() {
        let plan = plan_of(json!({
            "goal": "write the summary",
            "deliverables": [{"path": "summary.md", "note": "one line per file"}],
            "steps": [
                {"description": "Read a.md", "tool": "read", "parameters": {"path": "a.md"}},
                {"description": "Write summary.md", "tool": "write",
                 "parameters": {"path": "summary.md"}},
                {"description": "Answer", "tool": null, "parameters": {}}
            ]
        }));
        assert_eq!(plan.deliverables.len(), 1);
        assert_eq!(plan.deliverables[0].path, "summary.md");
        assert_eq!(plan.deliverables[0].note, "one line per file");
        assert!(plan.scope.contains(&"summary.md".to_string()));
        assert!(plan.scope.contains(&"a.md".to_string()), "{:?}", plan.scope);
    }

    /// A deliverable the probe could not resolve would fail the run for a
    /// reason that is not the run's fault.
    #[test]
    fn a_deliverable_that_leaves_the_workspace_is_dropped() {
        let plan = plan_of(json!({
            "goal": "g",
            "deliverables": [
                {"path": "../secret.txt"},
                {"path": "/etc/passwd"},
                {"path": "C:\\Windows\\win.ini"},
                {"path": "   "},
                {"path": "ok.md"},
                {"path": "ok.md"}
            ],
            "steps": [{"description": "Answer", "tool": null, "parameters": {}}]
        }));
        let paths: Vec<&str> = plan.deliverables.iter().map(|item| item.path.as_str()).collect();
        assert_eq!(paths, vec!["ok.md"], "deduped, and only the one inside the workspace");
    }

    #[test]
    fn a_bound_path_is_not_a_declared_path() {
        let plan = plan_of(json!({
            "goal": "g",
            "steps": [
                {"description": "read", "tool": "read", "parameters": {"path": "a.md"}},
                {"description": "edit", "tool": "edit",
                 "parameters": {"path": "STEP_1.result", "oldString": "x"}},
                {"description": "Answer", "tool": null, "parameters": {}}
            ]
        }));
        assert_eq!(plan.scope, vec!["a.md".to_string()]);
    }

    #[test]
    fn a_plan_that_names_no_deliverable_owes_nothing() {
        let plan = plan_of(json!({
            "goal": "answer a question",
            "steps": [{"description": "Answer", "tool": null, "parameters": {}}]
        }));
        assert!(plan.deliverables.is_empty());
    }
}

/// The `remaining` array, cleaned and bounded.
///
/// Bounded on both axes because it is a prompt, not a store: `REMAINING_MAX`
/// lines of `REMAINING_ITEM_CHARS` is what a later batch can be told without
/// spending the context it needs for the work itself. One line each, because
/// the list is rendered as bullets and a newline inside an item is a bullet
/// that lost its marker.
fn remaining_lines(value: &Value) -> Vec<String> {
    let Some(raw) = value.get("remaining").and_then(Value::as_array) else {
        return Vec::new();
    };
    raw.iter()
        .filter_map(Value::as_str)
        .map(|line| one_line(line, jynuu_core::config::REMAINING_ITEM_CHARS))
        .filter(|line| !line.is_empty())
        .take(jynuu_core::config::REMAINING_MAX)
        .collect()
}

/// Flatten to a single line of at most `max` characters.
///
/// `json::clip` is the wrong tool here: it appends a `\n...[truncated]` marker,
/// which both breaks the list and spends the cap it was given.
fn one_line(text: &str, max: usize) -> String {
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= max {
        return flat;
    }
    let mut out: String = flat.chars().take(max.saturating_sub(3)).collect();
    out.push_str("...");
    out
}

/// Remove steps this run cannot execute, and the steps that read their
/// results. Returns the notes for the user, in the order the drops happened.
pub fn drop_unrunnable_steps(
    plan: &mut Plan,
    allowed: &[String],
) -> Vec<String> {
    let mut notes = Vec::new();
    let mut dropped: Vec<usize> = Vec::new();
    for step in plan.steps.iter() {
        if let Some(tool) = &step.tool {
            if tool.trim().is_empty() {
                continue;
            }
            if !allowed.contains(tool) {
                notes.push(format!(
                    "Dropped unrunnable step {}: {} is not available in this run.",
                    step.number, tool
                ));
                dropped.push(step.number);
            }
        }
    }
    // A step that reads a dropped step's result cannot run either.
    let mut changed = true;
    while changed {
        changed = false;
        for step in plan.steps.iter() {
            if dropped.contains(&step.number) {
                continue;
            }
            let text = step.parameters.to_string();
            for number in &dropped {
                if text.contains(&format!("STEP_{number}.result")) {
                    notes.push(format!(
                        "Dropped step {}: it read step {}'s result, and that step was dropped.",
                        step.number, number
                    ));
                    dropped.push(step.number);
                    changed = true;
                    break;
                }
            }
        }
    }
    if dropped.is_empty() {
        return notes;
    }
    let dropped_set: std::collections::HashSet<usize> = dropped.into_iter().collect();
    let mut kept: Vec<PlanStep> = Vec::new();
    let mut remap: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for step in plan.steps.iter() {
        if dropped_set.contains(&step.number) {
            continue;
        }
        remap.insert(step.number, kept.len() + 1);
        kept.push(step.clone());
    }
    for step in kept.iter_mut() {
        let mut text = step.parameters.to_string();
        for (old, new) in &remap {
            text = text.replace(&format!("STEP_{old}.result"), &format!("STEP_{new}.result"));
        }
        if let Ok(value) = serde_json::from_str(&text) {
            step.parameters = value;
        }
    }
    // An answer step must survive a drop: without it the turn has nowhere to
    // put the answer.
    if !kept.iter().any(|step| step.is_answer()) {
        kept.push(PlanStep {
            number: kept.len() + 1,
            description: "Answer the request using what the tools found".into(),
            tool: None,
            parameters: json!({}),
            ..PlanStep::default()
        });
    }
    plan.steps = kept;
    plan.renumber();
    notes
}

/// Fill in a step whose call is invalid for want of a parameter. Bounded,
/// because each repair is a full model call and a plan with more broken
/// arguments than the bound is a plan to rewrite.
///
/// `effort` is the user's chosen level, and this call runs at exactly that
/// level: filling in a parameter is not an excuse to think less than asked.
///
/// A repair is not assumed to have worked. If what it produced still fails the
/// same validation, the step is asked once more at the same chosen effort.
/// Two calls per step is the bound - a third would be a plan to rewrite, and
/// `MAX_STEP_PARAMETER_REPAIRS` still caps the whole turn.
pub async fn complete_step_parameters(
    engine: Arc<dyn InferenceEngine>,
    transport: Option<&Transport>,
    steps: &mut [PlanStep],
    describe_tool: &(dyn Fn(&str) -> Option<Value> + Send + Sync),
    validate: &(dyn Fn(&str, &Value) -> std::result::Result<(), String> + Send + Sync),
    effort: ReasoningEffort,
    // What the executor said when it ran this call, when this repair follows a
    // failure rather than a plan. The error text is the only thing that tells
    // the model what was wrong with what it wrote.
    failure: Option<&str>,
    cancel: &CancellationToken,
) -> Result<usize> {
    let mut repaired = 0usize;
    for step in steps.iter_mut() {
        if repaired >= MAX_STEP_PARAMETER_REPAIRS {
            break;
        }
        let Some(tool) = step.tool.clone() else {
            continue;
        };
        if step.parameters.is_null() {
            step.parameters = json!({});
        }
        if step.parameters.as_object().is_none() {
            step.parameters = json!({});
        }
        if validate(&tool, &step.parameters).is_ok() {
            continue;
        }
        let Some(schema) = describe_tool(&tool) else {
            continue;
        };
        for _ in 0..2 {
            let budget = budget_for(Purpose::Repair, effort, MAX_TOKENS);
            let request = budget
                .apply(ChatRequest::new(
                    Purpose::Repair,
                    vec![
                        ChatMessage::system(
                            "Fill in a tool call's parameters. Reply with a JSON object of \
                             parameters only - no prose, no wrapper, no tool name.",
                        ),
                        ChatMessage::user(format!(
                            "Tool: {tool}\nThe step says: {description}\nSchema: {schema}\n\
                             Parameters written so far: {parameters}\n\
                             {failure}\
                             {shell}\n\
                             Reply with the complete parameter object for this tool.",
                            description = step.description,
                            schema = schema,
                            parameters = step.parameters,
                            shell = if tool == "shell" {
                                format!("{shell_note}\n", shell_note = shell_note())
                            } else {
                                String::new()
                            },
                            failure = match failure {
                                Some(error) => format!(
                                    "The call ran and failed with: {error}\nFix that, and keep \
                                     every parameter that was already right.\n"
                                ),
                                None => String::new(),
                            },
                        )),
                    ],
                ))
                // The reply is a parameter object and nothing else, so the
                // engine is told the shape rather than asked for it. The
                // schema is the tool's own, minus the body the agent drafts.
                .with_json_schema(schema.clone())
                .with_cancel(cancel);
            // Bracketed and streamed like every other call, so the parameter
            // fill's thinking reaches the window under its step instead of
            // freezing a "waiting" label for the whole call. The JSON is not
            // prose and stays out of the transcript.
            let _call = transport.map(|transport| {
                transport.start_call("repairing", Some(step.number), &budget)
            });
            let collected = std::sync::Mutex::new(String::new());
            let target = writing_target(&step.parameters, "the call");
            let sink = |chunk: jynuu_llm::StreamChunk| match chunk {
                jynuu_llm::StreamChunk::Reasoning(content) => {
                    if let Some(transport) = transport {
                        transport.reasoning(content);
                    }
                }
                jynuu_llm::StreamChunk::Token(token) => {
                    if let Some(transport) = transport {
                        transport.output(&target, &token);
                    }
                    collected
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .push_str(&token);
                }
            };
            let _stats = engine.chat_stream(request, &sink, cancel).await?;
            drop(_call);
            repaired += 1;
            let text = collected.into_inner().unwrap_or_else(|poisoned| poisoned.into_inner());
            let cleaned = jynuu_core::token_cleaner::clean("qwen4exp", &text);
            let Some(value) = jynuu_core::json::extract_json(&cleaned) else {
                // Not JSON at all: the step is worth one more call rather than
                // a silent skip.
                continue;
            };
            // Merge over what the planner wrote, so a step that already carries
            // the right `content` keeps it.
            let mut merged = step.parameters.clone();
            if let (Some(target), Some(source)) = (merged.as_object_mut(), value.as_object()) {
                for (key, value) in source {
                    target.insert(key.clone(), value.clone());
                }
            } else {
                merged = value;
            }
            step.parameters = merged;
            // The repair is only finished when the call it produced is one the
            // executor would run. Anything else is the same failure again, and
            // the reason the second attempt exists.
            if validate(&tool, &step.parameters).is_ok() {
                break;
            }
        }
    }
    Ok(repaired)
}

/// A tool call is valid when the parameters are an object, no value is null,
/// and every key the tool's own schema marks required is present and not blank.
///
/// The schema is the rule. The previous version took the tool's *name* and
/// threw it away (`let _ = name;`), so it rejected nulls and nothing else: it
/// called `{"path": "styles.css"}` a valid `write`, the repair path that
/// exists for exactly that case never ran, and the step failed at execution
/// with `write requires a content argument` instead.
///
/// `drafted` names the parameter the agent writes when the step runs. The
/// executor requires it; the plan does not carry it, because a plan that did
/// would have to fit a whole file inside `MAX_TOKENS_PLAN`.
pub fn validate_call(
    schema: Option<&Value>,
    args: &Value,
    drafted: Option<&str>,
) -> std::result::Result<(), String> {
    let Some(object) = args.as_object() else {
        return Err("parameters must be an object".to_string());
    };
    for (key, value) in object {
        if value.is_null() {
            return Err(format!("`{key}` is null"));
        }
    }
    let Some(required) = schema
        .and_then(|schema| schema.get("required"))
        .and_then(Value::as_array)
    else {
        return Ok(());
    };
    for key in required.iter().filter_map(Value::as_str) {
        if Some(key) == drafted {
            continue;
        }
        match object.get(key) {
            None => return Err(format!("`{key}` is missing")),
            Some(Value::String(text)) if text.trim().is_empty() => {
                return Err(format!("`{key}` is blank"))
            }
            Some(Value::Array(list)) if list.is_empty() => {
                return Err(format!("`{key}` is empty"))
            }
            Some(Value::Object(map)) if map.is_empty() => {
                return Err(format!("`{key}` is empty"))
            }
            Some(_) => {}
        }
    }
    Ok(())
}

/// What a draft call is given. Everything the model needs to write a file that
/// is the one the user asked for, and nothing that would let it wander.
pub struct DraftInput<'a> {
    pub tool: &'a str,
    /// The parameter this call fills - `content` for a write, `newString` for
    /// an edit.
    pub parameter: &'a str,
    pub schema: &'a Value,
    /// The step's own sentence, which is where the planner said what the file
    /// must contain.
    pub description: &'a str,
    pub parameters: &'a Value,
    /// The user's message, verbatim. A body that drifts from the request is
    /// the failure this whole path exists to prevent.
    pub request: &'a str,
    /// What the plan has already found, clipped.
    pub evidence: &'a str,
    /// The file as it is on disk now, clipped. Empty for a file that does not
    /// exist yet.
    pub current: &'a str,
}

const DRAFT_SYSTEM: &str = "You write the contents of one file. Reply with the file's text and \
                           nothing else: no explanation, no JSON, no code fence, no sentence \
                           before or after. What you reply is written to disk exactly as it \
                           arrives, so a file that needs a trailing newline should end with \
                           one. Write the whole file, not a fragment and not a description of \
                           one.";

/// What a call whose text stays out of the reply is writing, named the way the
/// reader knows it: the file's path when the step names one, otherwise the
/// fallback ("the call", "the file").
fn writing_target(parameters: &Value, fallback: &str) -> String {
    parameters
        .get("path")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|path| !path.is_empty())
        .unwrap_or(fallback)
        .to_string()
}

/// Write the body a step's drafted parameter needs.
///
/// The reply is the file, not JSON. Asking a model to carry a stylesheet inside
/// a JSON string is how a body became `content: null` once, and how a body
/// truncated at the plan's token ceiling became a file with half a rule in it.
///
/// This is the one structured-looking call that carries **no** schema, and the
/// reason is the point: the reply is not structure. Its stop condition is the
/// token ceiling and the engine's own end-of-sequence. A delimiter - a fence, a
/// sentinel, an XML close tag - cannot serve as one, because any marker a file
/// may legitimately contain would truncate the file at the marker.
///
/// `None` means the call produced nothing usable. The caller fails the step
/// with that said plainly, rather than writing an empty file and reporting a
/// success.
pub async fn draft_body(
    engine: Arc<dyn InferenceEngine>,
    transport: &Transport,
    input: DraftInput<'_>,
    effort: ReasoningEffort,
    cancel: &CancellationToken,
) -> Result<Option<String>> {
    let budget = budget_for(Purpose::Draft, effort, MAX_TOKENS);
    let current = if input.current.trim().is_empty() {
        "(the file does not exist yet)".to_string()
    } else {
        input.current.to_string()
    };
    // A write's body is the whole file; an edit's drafted parameter is only
    // the replacement text. Asking for "the contents of one file" when the
    // parameter is `newString` produces a whole-file rewrite for an edit.
    let (system, ask) = if input.parameter == "content" {
        (
            DRAFT_SYSTEM,
            format!("Write the complete {parameter} now.", parameter = input.parameter),
        )
    } else {
        (
            EDIT_DRAFT_SYSTEM,
            format!(
                "Write the replacement text for `{parameter}` now.",
                parameter = input.parameter
            ),
        )
    };
    let request = budget
        .apply(ChatRequest::new(
            Purpose::Draft,
            vec![
                ChatMessage::system(system),
                ChatMessage::user(format!(
                    "Tool: {tool}\nParameter to write: {parameter}\nSchema: {schema}\n\n\
                     The step: {description}\n\n\
                     The user's request, word for word:\n{request}\n\n\
                     What the plan has already found:\n{evidence}\n\n\
                     The file as it is on disk now:\n{current}\n\n\
                     Parameters already decided: {parameters}\n\n\
                     {ask}",
                    tool = input.tool,
                    parameter = input.parameter,
                    schema = input.schema,
                    description = input.description,
                    request = input.request,
                    evidence = if input.evidence.trim().is_empty() {
                        "(nothing yet)"
                    } else {
                        input.evidence
                    },
                    current = current,
                    parameters = input.parameters,
                    ask = ask,
                )),
            ],
        ))
        .with_cancel(cancel);
    // Streamed so the thinking arrives while the call runs, under the step it
    // serves; the body itself is collected and never shown in the reply. It is
    // still reported as progress: a whole file is minutes of tokens on a CPU,
    // and a panel that does not move for minutes looks like a hung app.
    let collected = std::sync::Mutex::new(String::new());
    let target = writing_target(input.parameters, "the file");
    let sink = |chunk: jynuu_llm::StreamChunk| match chunk {
        jynuu_llm::StreamChunk::Reasoning(content) => transport.reasoning(content),
        jynuu_llm::StreamChunk::Token(token) => {
            transport.output(&target, &token);
            collected
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push_str(&token);
        }
    };
    let stats = engine.chat_stream(request, &sink, cancel).await?;
    // A reply cut off at the output ceiling is a fragment, not a file. One
    // live run wrote a test module that ended mid-identifier
    // (`def test_data_survives_a_new_service_on_the`) and reported the step
    // done; the suite then failed to import, and every fix step was spent on a
    // file that had never been complete. Refusing here keeps half a file off
    // the disk and says why.
    if stats.truncated {
        return Err(jynuu_core::LoaderError::OutputTruncated(format!(
            "the reply hit the {tokens}-token ceiling before it was finished; split the file \
             into smaller writes or steps",
            tokens = stats.tokens
        )));
    }
    let text = collected.into_inner().unwrap_or_else(|poisoned| poisoned.into_inner());
    let cleaned = jynuu_core::token_cleaner::clean("qwen4exp", &text);
    // A model that fences its answer is still usable; one that answers with a
    // sentence about the file is not, and an empty body is worse than none.
    let stripped = jynuu_core::json::strip_code_fence(&cleaned);
    // Some replies arrive as the parameter object the model was told not to
    // write - `{"content": "..."}`. Written verbatim that is not the file: one
    // live run's services.py was a single JSON line. Unwrap the one string.
    let unwrapped = unwrap_parameter_wrapper(&stripped, input.parameter);
    let body = unwrapped.as_deref().unwrap_or(&stripped);
    if body.trim().is_empty() {
        return Ok(None);
    }
    Ok(Some(body.to_string()))
}

/// The system prompt for a drafted `newString` (an edit's replacement text).
const EDIT_DRAFT_SYSTEM: &str = "You write the replacement text for one edit to an existing \
                                  file. Reply with only the text that replaces the old text and \
                                  nothing else: no explanation, no JSON, no code fence, no \
                                  sentence before or after. Copy the surrounding indentation \
                                  and style exactly; what you reply is inserted into the file \
                                  as written.";

/// Unwrap `{"<parameter>": "..."}` when the reply is a one-key JSON object
/// naming the parameter. A real file that happens to be JSON is left alone:
/// only a single key equal to the parameter counts as a wrapper.
fn unwrap_parameter_wrapper(reply: &str, parameter: &str) -> Option<String> {
    let trimmed = reply.trim();
    if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return None;
    }
    let value: Value = serde_json::from_str(trimmed).ok()?;
    let object = value.as_object()?;
    if object.len() != 1 {
        return None;
    }
    object.get(parameter).and_then(Value::as_str).map(str::to_string)
}

/// Rewrite a step's parameters after the executor rejected them.
///
/// The executor used to retry the identical call, which fails identically: a
/// missing argument is still missing the second time, and the turn paid for
/// the same failure twice. This asks the model once, with the error text in
/// front of it, and returns the merged parameters.
///
/// `None` means the reply was not JSON. The caller keeps the failure it
/// already has rather than running something it cannot read. With a schema
/// that case is the engine's, not the model's: a grammar-constrained call
/// cannot answer in prose, so this path is a guard rather than the rule.
///
/// `schema` is the *derived* schema - `parameters_schema` of the tool - so the
/// body the agent drafted is not re-written at `MAX_TOKENS_REPAIR`.
pub async fn repair_after_failure(
    engine: Arc<dyn InferenceEngine>,
    transport: Option<&Transport>,
    step: &PlanStep,
    schema: &Value,
    error: &str,
    // The file the call works on, as it is on disk now, when there is one. An
    // `edit` rewrite that cannot see the file cannot copy an `oldString`
    // that matches it, and guessed twice in a row.
    context: Option<&str>,
    // Which rewrite this is: 1 for the first, more for a later one. Only the
    // temperature changes; the effort is always the user's chosen level.
    attempt: u32,
    effort: ReasoningEffort,
    cancel: &CancellationToken,
) -> Result<Option<Value>> {
    let Some(tool) = step.tool.clone() else {
        return Ok(None);
    };
    let budget = budget_for(Purpose::Repair, effort, MAX_TOKENS);
    let context = match context {
        Some(text) if !text.trim().is_empty() => {
            format!("The file as it is on disk now:\n{text}\n\n")
        }
        _ => String::new(),
    };
    let shell = if tool == "shell" {
        format!("{}\n\n", shell_note())
    } else {
        String::new()
    };
    let request = budget
        .apply(ChatRequest::new(
            Purpose::Repair,
            vec![
                ChatMessage::system(
                    "Rewrite a tool call's parameters so that the call succeeds. Reply with a \
                     JSON object of parameters only - no prose, no wrapper, no tool name.",
                ),
                ChatMessage::user(format!(
                    "Tool: {tool}\nThe step says: {description}\nSchema: {schema}\n\
                     Parameters that were used: {parameters}\n\n\
                     The call ran and failed with: {error}\n\n\
                     {context}{shell}\
                     Reply with the corrected, complete parameter object.",
                    description = step.description,
                    schema = schema,
                    parameters = step.parameters,
                    error = error,
                    context = context,
                    shell = shell,
                )),
            ],
        ))
        .with_json_schema(schema.clone())
        .with_cancel(cancel);
    // A second rewrite is asked colder. The first rewrite produced the call that
    // just failed, and asking the same question the same way is how a ladder
    // becomes a loop - the schema fixed the shape, so what is left to vary is
    // how much the model is allowed to wander inside it. The effort stays the
    // user's chosen level.
    let mut request = request;
    if attempt > 1 {
        request.sampling.temperature = request.sampling.temperature.min(0.2);
    }
    let collected = std::sync::Mutex::new(String::new());
    let target = writing_target(&step.parameters, "the call");
    let sink = |chunk: jynuu_llm::StreamChunk| match chunk {
        jynuu_llm::StreamChunk::Reasoning(content) => {
            if let Some(transport) = transport {
                transport.reasoning(content);
            }
        }
        jynuu_llm::StreamChunk::Token(token) => {
            if let Some(transport) = transport {
                transport.output(&target, &token);
            }
            collected
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push_str(&token);
        }
    };
    let _stats = engine.chat_stream(request, &sink, cancel).await?;
    let text = collected.into_inner().unwrap_or_else(|poisoned| poisoned.into_inner());
    let cleaned = jynuu_core::token_cleaner::clean("qwen4exp", &text);
    let Some(value) = jynuu_core::json::extract_json(&cleaned) else {
        return Ok(None);
    };
    let mut merged = step.parameters.clone();
    if let (Some(target), Some(source)) = (merged.as_object_mut(), value.as_object()) {
        for (key, value) in source {
            target.insert(key.clone(), value.clone());
        }
    } else {
        merged = value;
    }
    Ok(Some(merged))
}

/// The budget of an edit repair: a repair call whose reply also carries the
/// replacement text, so it gets the draft allowance for output.
pub fn repair_edit_budget(effort: ReasoningEffort) -> CallBudget {
    let base = budget_for(Purpose::Repair, effort, MAX_TOKENS);
    CallBudget {
        max_tokens: MAX_TOKENS_DRAFT + base.thinking_budget,
        ..base
    }
}

/// Rebuild an `edit` call against the file as it is on disk.
///
/// A plan written before the work ("fix whatever step 8 reported") carries an
/// `oldString` the planner guessed: the file it describes had not been read,
/// or had changed since. The edit then fails with "`oldString` was not found"
/// after a draft call already wrote the replacement, and the rewrite ladder
/// could not fix it because it never saw the file either. This asks once, with
/// the file's own text and the planned call in front of the model, for a
/// complete edit whose `oldString` is copied from the file. The schema is the
/// tool's whole schema, because the replacement is part of the answer.
pub async fn repair_edit(
    engine: Arc<dyn InferenceEngine>,
    transport: Option<&Transport>,
    step: &PlanStep,
    schema: &Value,
    current: &str,
    problem: &str,
    effort: ReasoningEffort,
    cancel: &CancellationToken,
) -> Result<Option<Value>> {
    // The replacement text travels in this reply, so it gets the draft
    // allowance rather than the 800-token repair allowance.
    let budget = repair_edit_budget(effort);
    let request = budget
        .apply(ChatRequest::new(
            Purpose::Repair,
            vec![
                ChatMessage::system(
                    "Repair a file edit so that it applies to the file as it is now. Reply with a \
                     JSON object of parameters only - no prose, no wrapper, no tool name. \
                     `oldString` must be copied verbatim from the file and must occur exactly \
                     once unless `replaceAll` is true.",
                ),
                ChatMessage::user(format!(
                    "Tool: {tool}\nThe step says: {description}\nSchema: {schema}\n\
                     Parameters the plan wrote: {parameters}\n\n\
                     Why this edit cannot run: {problem}\n\n\
                     The file as it is on disk now:\n{current}\n\n\
                     Reply with the corrected, complete parameter object for this edit.",
                    tool = step.tool.as_deref().unwrap_or("edit"),
                    description = step.description,
                    schema = schema,
                    parameters = step.parameters,
                    problem = problem,
                    current = current,
                )),
            ],
        ))
        .with_json_schema(schema.clone())
        .with_cancel(cancel);
    let collected = std::sync::Mutex::new(String::new());
    let target = writing_target(&step.parameters, "the file");
    let sink = |chunk: jynuu_llm::StreamChunk| match chunk {
        jynuu_llm::StreamChunk::Reasoning(content) => {
            if let Some(transport) = transport {
                transport.reasoning(content);
            }
        }
        jynuu_llm::StreamChunk::Token(token) => {
            if let Some(transport) = transport {
                transport.output(&target, &token);
            }
            collected
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push_str(&token);
        }
    };
    let stats = engine.chat_stream(request, &sink, cancel).await?;
    if stats.truncated {
        return Ok(None);
    }
    let text = collected.into_inner().unwrap_or_else(|poisoned| poisoned.into_inner());
    let cleaned = jynuu_core::token_cleaner::clean("qwen4exp", &text);
    let Some(value) = jynuu_core::json::extract_json(&cleaned) else {
        return Ok(None);
    };
    Ok(Some(value))
}

#[cfg(test)]
mod tests {
    use super::*;
    use jynuu_core::presets;

    /// Captures the request `create_plan` actually sends, so the budget is
    /// asserted on the wire rather than on the constant alone. It answers over
    /// the streaming path, because that is the path the planner uses.
    struct Recorder {
        seen: std::sync::Mutex<Vec<ChatRequest>>,
        /// What the model "thinks" before it writes the plan.
        thinking: Option<&'static str>,
    }

    #[async_trait::async_trait]
    impl InferenceEngine for Recorder {
        fn name(&self) -> &'static str {
            "recorder"
        }

        fn info(&self) -> jynuu_llm::EngineInfo {
            jynuu_llm::EngineInfo::default()
        }

        async fn chat(&self, _request: ChatRequest) -> Result<jynuu_llm::ChatReply> {
            unimplemented!("the planner streams; a blocking call here is the bug")
        }

        async fn chat_stream(
            &self,
            request: ChatRequest,
            sink: jynuu_llm::ChunkSink<'_>,
            _cancel: &CancellationToken,
        ) -> Result<jynuu_llm::ChatStats> {
            if let Some(thinking) = self.thinking {
                sink(jynuu_llm::StreamChunk::Reasoning(thinking.to_string()));
            }
            let text = json!({
                "goal": "read it",
                "steps": [{"description": "Read NOTES.md", "tool": "read",
                           "parameters": {"path": "NOTES.md"}}]
            })
            .to_string();
            sink(jynuu_llm::StreamChunk::Token(text));
            self.seen
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(request);
            Ok(jynuu_llm::ChatStats::default())
        }

        async fn unload(&self) -> Result<()> {
            Ok(())
        }
    }

    /// A planner that first refuses the request and then, told that a batch is
    /// enough, starts it. This is the shape of the reported failure: a 24-file
    /// request answered with "48 steps is too many" and zero tool calls.
    struct RefusingEngine {
        seen: std::sync::Mutex<Vec<ChatRequest>>,
    }

    #[async_trait::async_trait]
    impl InferenceEngine for RefusingEngine {
        fn name(&self) -> &'static str {
            "refusing"
        }

        fn info(&self) -> jynuu_llm::EngineInfo {
            jynuu_llm::EngineInfo::default()
        }

        async fn chat(&self, request: ChatRequest) -> Result<jynuu_llm::ChatReply> {
            self.seen
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(request);
            Ok(jynuu_llm::ChatReply {
                text: "{}".to_string(),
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
            let first = {
                let seen = self.seen.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                seen.is_empty()
            };
            self.seen
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(request);
            let text = if first {
                json!({
                    "goal": "rewrite 24 files",
                    "steps": [{"description": "48 steps is too many; I cannot do this",
                               "tool": null, "parameters": {}}]
                })
            } else {
                json!({
                    "goal": "rewrite 24 files",
                    "steps": [
                        {"description": "Read build01.txt", "tool": "read",
                         "parameters": {"path": "build01.txt"}},
                        {"description": "Append the line to build01.txt", "tool": "edit",
                         "parameters": {"path": "build01.txt"}},
                        {"description": "Answer", "tool": null, "parameters": {}}
                    ]
                })
            };
            sink(jynuu_llm::StreamChunk::Token(text.to_string()));
            Ok(jynuu_llm::ChatStats::default())
        }

        async fn unload(&self) -> Result<()> {
            Ok(())
        }
    }

    /// A `Drafted` that must be a plan, with the refusal printed when it is not.
    fn planned(drafted: Drafted) -> Plan {
        match drafted {
            Drafted::Plan(plan) => plan,
            Drafted::Refusal { said, size } => {
                panic!("refused (size complaint: {size}): {said}")
            }
            Drafted::Nothing => panic!("no plan at all"),
        }
    }

    /// The reported failure, pinned: 24 files in one message, 48 steps. The
    /// model read the budget, counted 48, and answered that it could not - a
    /// plan with no tool steps, which the turn then reported as the answer.
    ///
    /// The planner itself does not retry it. A retry that repeats the same
    /// question cannot produce a different reply, and the retry that works says
    /// something this call has not said; that is the caller's, and it is the
    /// next test.
    #[tokio::test]
    async fn a_plan_with_no_tool_steps_is_a_refusal_not_an_answer() {
        let engine = Arc::new(RefusingEngine { seen: Default::default() });
        let transport = Transport::new(crate::transport::CollectingSink::new());
        let preset = presets::default_preset();
        let cancel = CancellationToken::new();

        let drafted = create_plan(
            engine.clone(),
            &transport,
            &PlanInput {
                message: "Do these steps in this exact order, one file at a time: \
                          1. Read build01.txt, then append 'built v2' to it. ... 24. Read verify12.txt.",
                history: &[],
                preset: &preset,
                catalog: "- read(path)\n- edit(path, old_string, new_string)",
                system_prompt: None,
                documents: &[],
                workspace_note: "",
                mode_note: "",
                tool_names: &[],
                class: TurnClass::Complex,
                reasoning_effort: ReasoningEffort::default(),
                step_ceiling: jynuu_core::config::PLAN_STEP_CEILING,
            model: &jynuu_core::profile::ModelProfile::default(),
            },
            &cancel,
        )
        .await
        .expect("the engine answers");

        match drafted {
            Drafted::Refusal { said, size } => {
                assert!(
                    said.contains("too many"),
                    "the model's own words come back, so the report can carry them: {said}"
                );
                assert!(size, "\"48 steps is too many\" is a complaint about size");
            }
            Drafted::Plan(plan) => {
                panic!("a refusal was accepted as a plan: {:?}", plan.steps)
            }
            Drafted::Nothing => panic!("a refusal is not a parse failure"),
        }
        let seen = engine.seen.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        assert_eq!(
            seen.len(),
            1,
            "the planner asks once: the retry belongs to the caller that can say something new"
        );
    }

    /// The retry that works asks something smaller than the question that was
    /// refused: a number of steps the model can hold, and a place for the rest.
    /// Both halves matter - "a batch is enough" without the number was the hint
    /// the planner used to give itself, and a model that cannot see where the
    /// remaining work goes counts the whole job again and refuses again.
    #[tokio::test]
    async fn a_refusal_retries_with_a_chunked_brief() {
        let engine = Arc::new(RefusingEngine { seen: Default::default() });
        let transport = Transport::new(crate::transport::CollectingSink::new());
        let preset = presets::default_preset();
        let cancel = CancellationToken::new();
        let budget = 6;
        let input = PlanInput {
            message: "Do these steps in this exact order, one file at a time: \
                      1. Read build01.txt, then append 'built v2' to it. ... 24. Read \
                      verify12.txt.",
            history: &[],
            preset: &preset,
            catalog: "- read(path)\n- edit(path, old_string, new_string)",
            system_prompt: None,
            documents: &[],
            workspace_note: "",
            mode_note: "",
            tool_names: &[],
            class: TurnClass::Complex,
            reasoning_effort: ReasoningEffort::default(),
            step_ceiling: jynuu_core::config::PLAN_STEP_CEILING,
            model: &jynuu_core::profile::ModelProfile::default(),
        };

        let first = create_plan(engine.clone(), &transport, &input, &cancel)
            .await
            .expect("the engine answers");
        let said = match first {
            Drafted::Refusal { said, .. } => said,
            _ => panic!("the scripted engine refuses first"),
        };

        let plan = planned(
            create_plan_chunked(engine.clone(), &transport, &input, &said, budget, &cancel)
                .await
                .expect("the engine answers"),
        );

        assert!(
            plan.steps.iter().any(|step| step.tool.is_some()),
            "the second reply is the batch: {:?}",
            plan.steps
        );
        let seen = engine.seen.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        assert_eq!(seen.len(), 2, "one retry, and it is the chunked one");
        let brief = seen[1]
            .messages
            .last()
            .map(|message| message.content.clone())
            .unwrap_or_default();
        assert!(brief.contains("48 steps is too many"), "the brief quotes the refusal: {brief}");
        assert!(brief.contains("at most 6 steps"), "the brief names the budget: {brief}");
        assert!(brief.contains("remaining"), "the brief says where the rest goes: {brief}");
    }

    /// The plan call is the only one that inherited `MAX_TOKENS`, the answer's
    /// 16,384-token budget. At the 8.4 tok/s this machine decodes a CPU-bound
    /// model at, that is a long time per attempt and two attempts, which is the
    /// hour of "Planning..." with nothing else on the screen.
    #[tokio::test]
    async fn the_plan_call_cannot_spend_the_answers_budget() {        let recorder = Arc::new(Recorder { seen: Default::default(), thinking: None });
        let transport = Transport::new(crate::transport::CollectingSink::new());
        let preset = presets::default_preset();
        let cancel = CancellationToken::new();

        let drafted = create_plan(
            recorder.clone(),
            &transport,
            &PlanInput {
                message: "what is in NOTES.md",
                history: &[],
                preset: &preset,
                catalog: "- read(path)",
                system_prompt: None,
                documents: &[],
                workspace_note: "",
                mode_note: "",
                tool_names: &[],
                class: TurnClass::Tool,
                reasoning_effort: ReasoningEffort::default(),
                step_ceiling: jynuu_core::config::PLAN_STEP_CEILING,
            model: &jynuu_core::profile::ModelProfile::default(),
            },
            &cancel,
        )
        .await
        .expect("the recorder answers");
        let plan = planned(drafted);
        assert_eq!(plan.steps.len(), 2);

        let seen = recorder.seen.lock().unwrap_or_else(|p| p.into_inner());
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].purpose, Purpose::Plan);
        assert_eq!(
            seen[0].max_tokens,
            jynuu_core::config::MAX_TOKENS_PLAN
                + ReasoningEffort::default().thinking_budget(),
            "the plan's output allowance sits on top of the chosen thinking budget"
        );
        assert!(
            seen[0].max_tokens < jynuu_core::config::MAX_TOKENS,
            "a plan must not inherit the answer's budget"
        );

        // Stop has to reach this call, or the button cancels a token nothing is
        // watching and the turn outlives it.
        cancel.cancel();
        assert!(
            seen[0].cancel.is_cancelled(),
            "the plan call must carry the turn's cancellation token"
        );
    }

    /// The whole point of the control: a level the user picked has to reach the
    /// plan call, which is where the turn spends most of its time. Asserted on
    /// the request the planner actually sent, not on the field it was handed.
    #[tokio::test]
    async fn the_chosen_effort_reaches_the_plan_call() {
        for effort in ReasoningEffort::all() {
            let recorder = Arc::new(Recorder { seen: Default::default(), thinking: None });
            let transport = Transport::new(crate::transport::CollectingSink::new());
            let preset = presets::default_preset();

            let drafted = create_plan(
                recorder.clone(),
                &transport,
                &PlanInput {
                    message: "what is in NOTES.md",
                    history: &[],
                    preset: &preset,
                    catalog: "- read(path)",
                    system_prompt: None,
                    documents: &[],
                    workspace_note: "",
                    mode_note: "",
                    tool_names: &[],
                    class: TurnClass::Tool,
                    reasoning_effort: effort,
                    step_ceiling: jynuu_core::config::PLAN_STEP_CEILING,
            model: &jynuu_core::profile::ModelProfile::default(),
                },
                &CancellationToken::new(),
            )
            .await
            .expect("the recorder answers");
            // The recorder's plan is valid; what this test reads is the request
            // that was sent, so the plan itself is only checked for presence.
            let _ = planned(drafted);

            let seen = recorder.seen.lock().unwrap_or_else(|p| p.into_inner());
            assert_eq!(seen.len(), 1);
            // The chosen level is what every call runs at, whatever the turn's
            // class is: a tool-shaped turn does not lower it to Medium.
            assert_eq!(
                seen[0].reasoning_effort, effort,
                "the plan call must run at the effort the user chose"
            );
            assert_eq!(
                seen[0].thinking_budget,
                Some(effort.thinking_budget()),
                "the level has to arrive as a token budget, or it is only advice"
            );
        }
    }

    /// What the model is thinking has to reach the screen while it thinks, not
    /// after. The plan itself must not: it is JSON, and a reader watching braces
    /// arrive is watching the wrong thing.
    #[tokio::test]
    async fn the_plans_thinking_reaches_the_screen_but_its_json_does_not() {
        let recorder = Arc::new(Recorder {
            seen: Default::default(),
            thinking: Some("Reading the request and choosing the tools."),
        });
        let sink = crate::transport::CollectingSink::new();
        let transport = Transport::new(sink.clone());

        let drafted = create_plan(
            recorder,
            &transport,
            &PlanInput {
                message: "what is in NOTES.md",
                history: &[],
                preset: &presets::default_preset(),
                catalog: "- read(path)",
                system_prompt: None,
                documents: &[],
                workspace_note: "",
                mode_note: "",
                tool_names: &[],
                class: TurnClass::Tool,
                reasoning_effort: ReasoningEffort::default(),
                step_ceiling: jynuu_core::config::PLAN_STEP_CEILING,
            model: &jynuu_core::profile::ModelProfile::default(),
            },
            &CancellationToken::new(),
        )
        .await
        .expect("the recorder answers");
        let plan = planned(drafted);
        assert_eq!(plan.steps.len(), 2);

        let events = sink.take();
        let reasoning: String = events
            .iter()
            .filter_map(|event| match event {
                jynuu_protocol::ServerEvent::Reasoning { content, .. } => Some(content.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            reasoning.contains("Reading the request and choosing the tools."),
            "the plan's thinking must be streamed as reasoning, got {reasoning:?}"
        );
        // Nothing the model wrote as the plan may appear as chat text.
        let typed: String = events
            .iter()
            .filter_map(|event| match event {
                jynuu_protocol::ServerEvent::Token { token, .. } => Some(token.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            typed.trim().is_empty(),
            "the plan's JSON must be accumulated, not typed into the bubble: {typed:?}"
        );
    }

    /// The prompt used to describe only the shape of a plan, never the job: a
    /// request it could not carry out ("run this project" in a folder with no
    /// project) had no allowed answer, so the model spent its thinking
    /// restating the rules instead of naming the purpose or asking.
    #[test]
    fn the_plan_prompt_names_the_purpose_and_allows_a_question() {
        let preset = presets::default_preset();
        let prompt = plan_prompt(&PlanInput {
            message: "run this project",
            history: &[],
            preset: &preset,
            catalog: "- read(path)",
            system_prompt: None,
            documents: &[],
            workspace_note: "",
            mode_note: "",
            tool_names: &[],
            class: TurnClass::Tool,
            reasoning_effort: ReasoningEffort::default(),
            step_ceiling: jynuu_core::config::PLAN_STEP_CEILING,
            model: &jynuu_core::profile::ModelProfile::default(),
        });
        assert!(
            prompt.contains("what the user actually wants"),
            "the planner has to be told that `goal` is the request's purpose"
        );
        assert!(
            prompt.contains("asks one short question"),
            "a request this catalog cannot serve has an allowed answer"
        );
    }

    #[test]
    fn the_plan_prompt_starts_with_the_shared_preamble() {
        let preset = presets::default_preset();
        let history = vec![
            ChatMessage::user("first question"),
            ChatMessage::assistant("first answer"),
        ];
        let messages = plan_messages(&PlanInput {
            message: "second question",
            history: &history,
            preset: &preset,
            catalog: "- read(path)",
            system_prompt: None,
            documents: &[],
            workspace_note: "",
            mode_note: "",
            tool_names: &[],
            class: TurnClass::Tool,
            reasoning_effort: ReasoningEffort::default(),
            step_ceiling: jynuu_core::config::PLAN_STEP_CEILING,
            model: &jynuu_core::profile::ModelProfile::default(),
        });
        assert_eq!(messages[0].role, "system");
        assert!(
            messages[0].content.contains("- read(path)"),
            "the catalog is the preamble's job"
        );
        assert!(
            !messages[0].content.contains("Write a plan"),
            "the instruction is the turn's job, so the two calls can share the prompt"
        );
        assert_eq!(messages[1].content, "first question");
        assert_eq!(messages[2].content, "first answer");
        let last = messages.last().unwrap();
        assert!(last.content.contains("Write a plan"));
        assert!(last.content.ends_with("second question"));
    }

    /// The load-bearing invariant behind prompt caching: two turns with
    /// different requests send the *same* system message, so the engine keeps
    /// the KV it already built for it. A preamble that moved with the request
    /// would make every call re-read the whole tool catalog.
    #[test]
    fn the_preamble_is_the_same_string_whatever_is_asked() {
        let preset = presets::default_preset();
        let ask = |message: &'static str| {
            plan_messages(&PlanInput {
                message,
                history: &[],
                preset: &preset,
                catalog: "- read(path)",
                system_prompt: None,
                documents: &[],
                workspace_note: "",
                mode_note: "",
                tool_names: &[],
                class: TurnClass::Tool,
                reasoning_effort: ReasoningEffort::default(),
                step_ceiling: jynuu_core::config::PLAN_STEP_CEILING,
            model: &jynuu_core::profile::ModelProfile::default(),
            })
            .remove(0)
            .content
        };
        assert_eq!(ask("what is in NOTES.md"), ask("make me a deck"));
    }

    #[test]
    fn a_plan_without_an_answer_step_gets_one() {
        let value = json!({
            "goal": "read it",
            "steps": [{"description": "Read NOTES.md", "tool": "read", "parameters": {"path": "NOTES.md"}}]
        });
        let plan = normalize(&value, &presets::default_preset(), jynuu_core::config::PLAN_STEP_CEILING).unwrap();
        assert_eq!(plan.steps.len(), 2);
        assert!(plan.steps[1].is_answer());
    }

    /// Several tasks become a tree: one branch per task, the planned steps
    /// under the first, and the answer last. A chain cannot say which task a
    /// failure belongs to, which is why four tasks in one list degraded into
    /// one task that ate the whole budget.
    #[test]
    fn several_tasks_become_branches_with_the_first_one_planned() {
        let value = json!({
            "goal": "three files",
            "tasks": [{"goal": "write a.md"}, {"goal": "write b.md"}, {"goal": "write c.md"}],
            "steps": [
                {"description": "Write a.md", "tool": "write", "parameters": {"path": "a.md"}},
                {"description": "Answer", "tool": null, "parameters": {}}
            ]
        });
        let plan = normalize(&value, &presets::default_preset(), jynuu_core::config::PLAN_STEP_CEILING).unwrap();
        let shape: Vec<String> = plan
            .steps
            .iter()
            .map(|step| {
                format!(
                    "{}:{}{}",
                    step.number,
                    step.description,
                    if step.is_branch() { " (task)" } else { "" }
                )
            })
            .collect();
        assert_eq!(
            shape,
            vec![
                "1:write a.md (task)".to_string(),
                "2:Write a.md".to_string(),
                "3:write b.md (task)".to_string(),
                "4:write c.md (task)".to_string(),
                "5:Answer".to_string(),
            ]
        );
        assert_eq!(plan.steps[1].parent, Some(1), "the planned step serves task one");
        assert_eq!(plan.steps[3].parent, None);
        assert!(plan.children_of(3).is_empty(), "task two is planned when reached");
        assert_eq!(plan.roots().len(), 3);
        assert!(plan.steps.last().unwrap().is_answer());
    }

    /// One task is a plan, not a tree. A task list of one would cost a plan
    /// call to plan the same thing the first call already planned.
    #[test]
    fn a_single_task_stays_a_flat_plan() {
        let value = json!({
            "goal": "write one file",
            "tasks": [{"goal": "write a.md"}],
            "steps": [
                {"description": "Write a.md", "tool": "write", "parameters": {"path": "a.md"}},
                {"description": "Answer", "tool": null, "parameters": {}}
            ]
        });
        let plan = normalize(&value, &presets::default_preset(), jynuu_core::config::PLAN_STEP_CEILING).unwrap();
        assert_eq!(plan.steps.len(), 2);
        assert!(plan.steps.iter().all(|step| !step.is_branch()));
    }

    /// The same task twice is two plan calls for one piece of work.
    #[test]
    fn a_repeated_task_is_named_once() {
        let value = json!({
            "goal": "g",
            "tasks": [{"goal": "write a.md"}, {"goal": "Write A.md"}, {"goal": "write b.md"}],
            "steps": [{"description": "Answer", "tool": null, "parameters": {}}]
        });
        let plan = normalize(&value, &presets::default_preset(), jynuu_core::config::PLAN_STEP_CEILING).unwrap();
        let tasks: Vec<&str> = plan
            .roots()
            .iter()
            .map(|step| step.description.as_str())
            .collect();
        assert_eq!(tasks, vec!["write a.md", "write b.md"]);
    }

    #[test]
    fn the_plan_is_capped_at_the_presets_budget() {
        let steps: Vec<Value> = (0..40)
            .map(|index| json!({"description": format!("step {index}"), "tool": null}))
            .collect();
        let value = json!({"goal": "g", "steps": steps});
        let plan = normalize(&value, &presets::default_preset(), jynuu_core::config::PLAN_STEP_CEILING).unwrap();
        assert_eq!(plan.steps.len(), 12);
    }

    /// The clamp used to be a silent drop: a 40-step plan became 12 steps and
    /// the other 28 were gone, so the turn answered a request it had only
    /// started and could not say what was left.
    #[test]
    fn a_clamped_plan_keeps_the_steps_it_could_not_hold() {
        let steps: Vec<Value> = (0..30)
            .map(|index| {
                json!({
                    "description": format!("step {index}"),
                    "tool": "read",
                    "parameters": {"path": format!("f{index}.txt")}
                })
            })
            .collect();
        let value = json!({"goal": "g", "steps": steps});
        let plan =
            normalize(&value, &presets::default_preset(), jynuu_core::config::PLAN_STEP_CEILING)
                .unwrap();
        assert_eq!(plan.steps.len(), 13, "twelve tools plus the answer step");
        assert_eq!(plan.remaining.len(), 18, "everything past the budget is continuation");
        assert_eq!(plan.remaining[0], "step 12", "in the order the model wrote them");
    }

    #[test]
    fn a_continuation_list_is_bounded_on_both_axes() {
        let lines: Vec<Value> = (0..60)
            .map(|index| json!(format!("{index} {}", "x".repeat(500))))
            .collect();
        let value = json!({"goal": "g", "remaining": lines, "steps": [
            {"description": "Read it", "tool": "read", "parameters": {"path": "a.txt"}}
        ]});
        let plan =
            normalize(&value, &presets::default_preset(), jynuu_core::config::PLAN_STEP_CEILING)
                .unwrap();
        assert_eq!(plan.remaining.len(), jynuu_core::config::REMAINING_MAX);
        for line in &plan.remaining {
            assert!(
                line.chars().count() <= jynuu_core::config::REMAINING_ITEM_CHARS,
                "a continuation line is a pointer, not a specification: {line}"
            );
        }
    }

    #[test]
    fn the_batch_note_says_what_is_done_and_what_is_left() {
        let note = batch_note(
            &["Read build01.txt".to_string()],
            &["Append to build02.txt".to_string(), "Append to build03.txt".to_string()],
            12,
        );
        assert!(note.contains("Already done:\n- Read build01.txt"));
        assert!(note.contains("- Append to build02.txt\n- Append to build03.txt"));
        assert!(note.contains("next 12 steps"));
        assert!(note.contains("`remaining` is empty"));
    }

    #[test]
    fn the_prompt_and_the_clamp_are_one_number() {
        let full_stack = presets::get("full_stack").unwrap();
        let prompt = plan_prompt(&PlanInput {
            message: "do it",
            history: &[],
            preset: &full_stack,
            catalog: "- read(path)",
            system_prompt: None,
            documents: &[],
            workspace_note: "",
            mode_note: "",
            tool_names: &[],
            class: TurnClass::Tool,
            reasoning_effort: ReasoningEffort::default(),
            step_ceiling: jynuu_core::config::PLAN_STEP_CEILING,
            model: &jynuu_core::profile::ModelProfile::default(),
        });
        assert!(prompt.contains("up to 20 steps"));
        assert_eq!(full_stack.step_budget(), 20);
    }

    #[test]
    fn a_step_reading_a_dropped_result_is_dropped_too() {
        let mut plan = Plan {
            goal: "g".into(),
            steps: vec![
                PlanStep {
                    number: 1,
                    description: "Use a tool that does not exist".into(),
                    tool: Some("frobnicate".into()),
                    parameters: json!({}),
                    ..PlanStep::default()
                },
                PlanStep {
                    number: 2,
                    description: "Read what step 1 found".into(),
                    tool: Some("read".into()),
                    parameters: json!({"path": "STEP_1.result"}),
                    ..PlanStep::default()
                },
                PlanStep {
                    number: 3,
                    description: "Answer".into(),
                    tool: None,
                    parameters: json!({}),
                    ..PlanStep::default()
                },
            ],
            remaining: Vec::new(),
            scope: Vec::new(),
            deliverables: Vec::new(),
        };
        let allowed = vec!["read".to_string()];
        let notes = drop_unrunnable_steps(&mut plan, &allowed);
        assert_eq!(plan.steps.len(), 1);
        assert!(plan.steps[0].is_answer());
        assert_eq!(notes.len(), 2);
    }

    /// A repair that answers the streaming endpoint with scripted replies, so a
    /// test can say what the first attempt got wrong and whether the second
    /// fixed it. Every call streams now, so this drives `chat_stream`.
    struct RepairEngine {
        replies: std::sync::Mutex<Vec<String>>,
        seen: std::sync::Mutex<Vec<ChatRequest>>,
    }

    #[async_trait::async_trait]
    impl InferenceEngine for RepairEngine {
        fn name(&self) -> &'static str {
            "repair"
        }

        fn info(&self) -> jynuu_llm::EngineInfo {
            jynuu_llm::EngineInfo::default()
        }

        async fn chat(&self, request: ChatRequest) -> Result<jynuu_llm::ChatReply> {
            self.seen
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(request);
            let mut replies = self
                .replies
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let text = if replies.is_empty() {
                "{}".to_string()
            } else {
                replies.remove(0)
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
            Ok(reply.stats)
        }

        async fn unload(&self) -> Result<()> {
            Ok(())
        }
    }

    fn step_needing_a_path() -> Vec<PlanStep> {
        vec![PlanStep {
            number: 1,
            description: "Read NOTES.md".into(),
            tool: Some("read".into()),
            parameters: json!({"file": "NOTES.md"}),
            ..PlanStep::default()
        }]
    }

    fn describe(name: &str) -> Option<Value> {
        (name == "read").then(|| json!({"type": "object", "required": ["path"]}))
    }

    /// The rule the executor applies to `read`: a `path` has to be there.
    ///
    /// Deliberately stricter than `validate_call`, which only rejects nulls and
    /// non-objects and therefore calls `{"file": "NOTES.md"}` valid. The
    /// validator is a parameter precisely so a caller can be stricter than that,
    /// and this is the shape the repair path exists to fix - a plan that named
    /// the right file under the wrong key.
    fn requires_path(name: &str, args: &Value) -> std::result::Result<(), String> {
        if name != "read" {
            return Ok(());
        }
        match args.get("path").and_then(Value::as_str) {
            Some(path) if !path.trim().is_empty() => Ok(()),
            _ => Err("read_file needs `path`".to_string()),
        }
    }

    /// The rule D states: a repair whose own output still fails validation is
    /// the same failure the retry exists for, so it is asked again rather than
    /// accepted because it was well-formed JSON. Both calls keep the effort the
    /// user chose - a retry does not quietly think harder.
    #[tokio::test]
    async fn a_repair_that_still_fails_is_asked_again_at_the_chosen_effort() {
        let engine = Arc::new(RepairEngine {
            // First reply is valid JSON and still the wrong parameter; the
            // second names the key the executor wants.
            replies: std::sync::Mutex::new(vec![
                json!({"file": "NOTES.md"}).to_string(),
                json!({"path": "NOTES.md"}).to_string(),
            ]),
            seen: Default::default(),
        });
        let mut steps = step_needing_a_path();

        let repaired = complete_step_parameters(
            engine.clone(),
            None,
            &mut steps,
            &describe,
            &requires_path,
            ReasoningEffort::Xhigh,
            None,
            &CancellationToken::new(),
        )
        .await
        .expect("the engine answers");

        assert_eq!(repaired, 2, "both attempts were spent on the one step");
        assert_eq!(steps[0].parameters["path"], json!("NOTES.md"));
        requires_path("read", &steps[0].parameters)
            .expect("the step is now runnable, which is what the retry bought");

        let seen = engine.seen.lock().unwrap_or_else(|p| p.into_inner());
        assert_eq!(seen.len(), 2);
        for call in seen.iter() {
            assert_eq!(call.reasoning_effort, ReasoningEffort::Xhigh);
            assert_eq!(
                call.thinking_budget,
                Some(ReasoningEffort::Xhigh.thinking_budget()),
                "both attempts must run at the chosen effort"
            );
        }
    }

    /// A repair that works the first time must not pay for a second call. The
    /// bound is what keeps a turn from doubling its cost on a step that was
    /// never broken.
    #[tokio::test]
    async fn a_repair_that_works_is_not_asked_again() {
        let engine = Arc::new(RepairEngine {
            replies: std::sync::Mutex::new(vec![json!({"path": "NOTES.md"}).to_string()]),
            seen: Default::default(),
        });
        let mut steps = step_needing_a_path();

        let repaired = complete_step_parameters(
            engine.clone(),
            None,
            &mut steps,
            &describe,
            &requires_path,
            ReasoningEffort::Xhigh,
            None,
            &CancellationToken::new(),
        )
        .await
        .expect("the engine answers");

        assert_eq!(repaired, 1);
        assert_eq!(
            engine.seen.lock().unwrap_or_else(|p| p.into_inner()).len(),
            1,
            "one working repair is one call"
        );
    }

    /// The user's level is a ceiling on the retry too: a repair may think less
    /// than asked, never more, so a capped turn stays capped.
    #[tokio::test]
    async fn a_repair_retry_never_exceeds_the_users_ceiling() {
        let engine = Arc::new(RepairEngine {
            replies: std::sync::Mutex::new(vec![
                json!({"file": "NOTES.md"}).to_string(),
                json!({"path": "NOTES.md"}).to_string(),
            ]),
            seen: Default::default(),
        });
        let mut steps = step_needing_a_path();

        complete_step_parameters(
            engine.clone(),
            None,
            &mut steps,
            &describe,
            &requires_path,
            ReasoningEffort::Off,
            None,
            &CancellationToken::new(),
        )
        .await
        .expect("the engine answers");

        let seen = engine.seen.lock().unwrap_or_else(|p| p.into_inner());
        assert_eq!(seen.len(), 2, "the retry still happens");
        for request in seen.iter() {
            assert_eq!(
                request.reasoning_effort,
                ReasoningEffort::Off,
                "a ceiling of off means the retry thinks no more than the first try"
            );
        }
    }

    /// The bug this validator exists for: it took the tool's name and threw it
    /// away, so `{"path": "styles.css"}` was a valid `write`, the repair
    /// path never ran, and the call failed at execution instead.
    #[test]
    fn a_call_missing_a_required_parameter_is_invalid() {
        let schema = json!({"type": "object", "required": ["path", "content"]});
        assert!(
            validate_call(Some(&schema), &json!({"path": "a.css"}), None).is_err(),
            "no body is not a write"
        );
        assert!(
            validate_call(Some(&schema), &json!({"content": "x"}), None).is_err(),
            "no path is not a write either"
        );
        assert!(
            validate_call(Some(&schema), &json!({"path": "a.css", "content": "  "}), None).is_err(),
            "a blank body is not a body"
        );
        assert!(
            validate_call(Some(&schema), &json!({"path": "a.css", "content": "x"}), None).is_ok()
        );
    }

    /// A body the agent writes at execution is not the plan's to supply - and
    /// the path beside it still is.
    #[test]
    fn a_drafted_parameter_is_exempt_but_its_siblings_are_not() {
        let schema = json!({"type": "object", "required": ["path", "content"]});
        assert!(validate_call(Some(&schema), &json!({"path": "a.css"}), Some("content")).is_ok());
        assert!(validate_call(Some(&schema), &json!({}), Some("content")).is_err());
    }

    /// Phase 3. The schema a repair is constrained to is the tool's own, minus
    /// the body the agent drafts - and the body stays legal to send.
    ///
    /// Both halves matter. Required `content` would make a constrained decoder
    /// write a file body inside `MAX_TOKENS_REPAIR`, which is a truncated file
    /// reported as a success. Forbidding `content` would refuse a body the
    /// merge is holding on to, and a repair that cannot reproduce a correct
    /// parameter is a repair that undoes good work.
    #[test]
    fn a_drafted_body_is_not_required_and_not_forbidden() {
        let schema = json!({
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"]
        });
        let derived = parameters_schema(&schema, Some("content"));
        assert_eq!(derived["required"], json!(["path"]));
        assert_eq!(
            derived["properties"]["content"],
            json!({"type": "string"}),
            "the body must still be a legal key to send"
        );
    }

    /// A tool whose schema never said it wanted an object still gets one, so the
    /// constrained decoder cannot answer with a bare string.
    #[test]
    fn a_schema_without_a_type_is_told_it_is_an_object() {
        let derived = parameters_schema(&json!({"properties": {"path": {}}}), None);
        assert_eq!(derived["type"], json!("object"));
    }

    /// The re-plan call is constrained to one step, and `tool` is closed to the
    /// tools this run may use. No `null`: a gap is closed by running something.
    #[test]
    fn a_single_step_schema_closes_the_tool_list() {
        let schema = single_step_schema(&["read".to_string(), "write".to_string()]);
        assert_eq!(schema["properties"]["tool"]["enum"], json!(["read", "write"]));
        assert_eq!(schema["required"], json!(["tool", "parameters", "description"]));
        assert!(
            schema["properties"]["tool"]["enum"]
                .as_array()
                .expect("an enum")
                .iter()
                .all(|name| !name.is_null()),
            "a re-plan step that only answers is the answer step it was meant to replace"
        );
    }

    /// The plan call is constrained; the two repair calls were not. This is the
    /// assertion that keeps them that way: a repair answered in prose is a step
    /// silently dropped from the plan.
    #[tokio::test]
    async fn a_repair_call_carries_a_schema() {
        let engine = Arc::new(RepairEngine {
            replies: std::sync::Mutex::new(vec![json!({"path": "NOTES.md"}).to_string()]),
            seen: Default::default(),
        });
        let mut steps = step_needing_a_path();

        complete_step_parameters(
            engine.clone(),
            None,
            &mut steps,
            &describe,
            &requires_path,
            ReasoningEffort::Xhigh,
            None,
            &CancellationToken::new(),
        )
        .await
        .expect("the engine answers");

        let seen = engine.seen.lock().unwrap_or_else(|p| p.into_inner());
        assert_eq!(seen.len(), 1);
        assert!(seen[0].purpose.emits_structure(), "a repair is structure");
        let schema = seen[0]
            .json_schema
            .as_ref()
            .expect("the repair call must be constrained");
        assert_eq!(schema["type"], json!("object"));
        assert_eq!(schema["required"], json!(["path"]));
    }

    /// The rewrite after a failed call is constrained the same way, and with the
    /// drafted body removed from `required` so it cannot rewrite a file at
    /// `MAX_TOKENS_REPAIR`.
    #[tokio::test]
    async fn a_rewrite_after_a_failure_carries_a_schema() {
        let schema = parameters_schema(
            &json!({
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"]
            }),
            Some("content"),
        );
        let engine = Arc::new(RepairEngine {
            replies: std::sync::Mutex::new(vec![json!({"path": "b.css"}).to_string()]),
            seen: Default::default(),
        });
        let step = PlanStep {
            number: 1,
            description: "Write the stylesheet".into(),
            tool: Some("write".into()),
            parameters: json!({"path": "a.css", "content": "body { color: red; }"}),
            ..PlanStep::default()
        };

        let merged = repair_after_failure(
            engine.clone(),
            None,
            &step,
            &schema,
            "a.css is a directory",
            None,
            1,
            ReasoningEffort::Xhigh,
            &CancellationToken::new(),
        )
        .await
        .expect("the engine answers")
        .expect("a JSON object came back");

        let seen = engine.seen.lock().unwrap_or_else(|p| p.into_inner());
        let wire = seen[0]
            .json_schema
            .as_ref()
            .expect("the rewrite call must be constrained");
        assert_eq!(wire["required"], json!(["path"]));
        assert_eq!(
            merged["content"],
            json!("body { color: red; }"),
            "the body that was already right survives the rewrite"
        );
        assert_eq!(merged["path"], json!("b.css"));
    }

    /// The second rung is asked colder. A rewrite that comes back identical to
    /// the call it replaced is the one failure a schema cannot prevent, and
    /// asking the same question at the same temperature is how a ladder turns
    /// into a loop. The first rung keeps the agent's own temperature: the plan
    /// was written at that temperature, and the rewrite is correcting the plan.
    #[tokio::test]
    async fn the_second_rewrite_is_asked_colder() {
        use jynuu_core::config::Sampling;

        let schema = parameters_schema(
            &json!({
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"]
            }),
            None,
        );
        let step = PlanStep {
            number: 1,
            description: "Read NOTES.md".into(),
            tool: Some("read".into()),
            parameters: json!({"path": "NOTES.md"}),
            ..PlanStep::default()
        };
        let engine = Arc::new(RepairEngine {
            replies: std::sync::Mutex::new(vec![
                json!({"path": "NOTES.md"}).to_string(),
                json!({"path": "NOTES.md"}).to_string(),
            ]),
            seen: Default::default(),
        });

        for attempt in 1..=2 {
            repair_after_failure(
                engine.clone(),
                None,
                &step,
                &schema,
                "NOTES.md is a directory",
                None,
                attempt,
                ReasoningEffort::Xhigh,
                &CancellationToken::new(),
            )
            .await
            .expect("the engine answers");
        }

        let seen = engine.seen.lock().unwrap_or_else(|p| p.into_inner());
        assert_eq!(seen.len(), 2, "one call per rung");
        assert_eq!(
            seen[0].sampling.temperature,
            Sampling::agent().temperature,
            "the first rung is the temperature the plan was written at"
        );
        assert_eq!(seen[1].sampling.temperature, 0.2, "the second rung is colder");
    }

    /// The half of the Phase 3 acceptance the mock cannot prove: it ignores
    /// `json_schema`, so a constrained call can still be answered in prose here.
    /// What must hold is that the prose path is *unreachable rather than
    /// crash-prone* - the step keeps the parameters it had, the failure the
    /// caller already holds is the one it reports, and nothing is invented from
    /// a sentence.
    #[tokio::test]
    async fn a_prose_reply_to_a_constrained_repair_changes_nothing() {
        let engine = Arc::new(RepairEngine {
            replies: std::sync::Mutex::new(vec![
                "The path should probably be NOTES.md.".to_string(),
                "I would use NOTES.md.".to_string(),
            ]),
            seen: Default::default(),
        });
        let mut steps = step_needing_a_path();
        let before = steps[0].parameters.clone();

        let repaired = complete_step_parameters(
            engine.clone(),
            None,
            &mut steps,
            &describe,
            &requires_path,
            ReasoningEffort::Xhigh,
            Some("read_file requires path"),
            &CancellationToken::new(),
        )
        .await
        .expect("a prose reply is not an error, it is a wasted call");

        assert_eq!(repaired, 2, "both rungs were spent, neither produced JSON");
        assert_eq!(
            steps[0].parameters, before,
            "a sentence must never become a parameter"
        );
        assert!(
            engine
                .seen
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .iter()
                .all(|request| request.json_schema.is_some()),
            "both rungs were constrained, which is why the real engine cannot answer like this"
        );
    }

    fn draft_input<'a>(
        schema: &'a Value,
        parameters: &'a Value,
        request: &'a str,
    ) -> DraftInput<'a> {
        DraftInput {
            tool: "write",
            parameter: "content",
            schema,
            description: "Write the stylesheet",
            parameters,
            request,
            evidence: "",
            current: "",
        }
    }

    /// The body is the file, not JSON: a fence around it is dropped, and a
    /// blank reply is a failure the caller can report rather than an empty file.
    #[tokio::test]
    async fn a_draft_returns_the_body_without_its_fence() {
        let engine = Arc::new(RepairEngine {
            replies: std::sync::Mutex::new(vec![
                "```css\nbody { color: red; }\n```".to_string(),
                "   ".to_string(),
            ]),
            seen: Default::default(),
        });
        let schema = json!({"type": "object", "required": ["path", "content"]});
        let parameters = json!({"path": "styles.css"});

        let transport = Transport::new(crate::transport::CollectingSink::new());
        let body = draft_body(
            engine.clone(),
            &transport,
            draft_input(&schema, &parameters, "make it colourful"),
            ReasoningEffort::default(),
            &CancellationToken::new(),
        )
        .await
        .expect("the engine answers");
        assert_eq!(body.as_deref(), Some("body { color: red; }"));

        let empty = draft_body(
            engine,
            &transport,
            draft_input(&schema, &parameters, "make it colourful"),
            ReasoningEffort::default(),
            &CancellationToken::new(),
        )
        .await
        .expect("the engine answers");
        assert!(empty.is_none(), "a blank reply is not an empty file");
    }

    /// A drafted body never becomes chat text, but it must not be silent
    /// either: the sink sees a progress report naming the file, with the
    /// latest text, so the window can show the write moving while it happens.
    #[tokio::test]
    async fn a_draft_reports_its_progress_instead_of_staying_silent() {
        let engine = Arc::new(RepairEngine {
            replies: std::sync::Mutex::new(vec!["body { color: red; }".to_string()]),
            seen: Default::default(),
        });
        let schema = json!({"type": "object", "required": ["path", "content"]});
        let parameters = json!({"path": "styles.css"});
        let sink = crate::transport::CollectingSink::new();
        let transport = Transport::new(sink.clone());
        let body = draft_body(
            engine,
            &transport,
            draft_input(&schema, &parameters, "make it colourful"),
            ReasoningEffort::default(),
            &CancellationToken::new(),
        )
        .await
        .expect("the engine answers");
        assert_eq!(body.as_deref(), Some("body { color: red; }"));

        let events = sink.take();
        let progress: Vec<(String, usize, String)> = events
            .iter()
            .filter_map(|event| match event {
                jynuu_protocol::ServerEvent::AgentOutputProgress {
                    target, tokens, tail, ..
                } => Some((target.clone(), *tokens, tail.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(
            progress,
            vec![("styles.css".to_string(), 1, "body { color: red; }".to_string())]
        );
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, jynuu_protocol::ServerEvent::Token { .. })),
            "the body stays out of the reply"
        );
    }

    /// A body written without the user's own words is the drift this path
    /// exists to prevent, so the request travels with the call.
    #[tokio::test]
    async fn the_draft_prompt_carries_the_request_and_the_step() {
        let engine = Arc::new(RepairEngine {
            replies: std::sync::Mutex::new(vec!["body{}".to_string()]),
            seen: Default::default(),
        });
        let schema = json!({"type": "object", "required": ["path", "content"]});
        let parameters = json!({"path": "styles.css"});
        let transport = Transport::new(crate::transport::CollectingSink::new());
        draft_body(
            engine.clone(),
            &transport,
            draft_input(&schema, &parameters, "make it colourful and add six projects"),
            ReasoningEffort::default(),
            &CancellationToken::new(),
        )
        .await
        .expect("the engine answers");

        let seen = engine.seen.lock().unwrap_or_else(|p| p.into_inner());
        assert_eq!(seen.len(), 1, "one draft is one call");
        assert_eq!(seen[0].purpose, Purpose::Draft);
        // The deliberate exception in the Phase 3 audit: the reply is the file,
        // not a payload, and a grammar over file text would truncate the file.
        assert!(!seen[0].purpose.emits_structure());
        assert!(
            seen[0].json_schema.is_none(),
            "a draft is constrained by its token ceiling, not by a grammar"
        );
        let prompt = &seen[0].messages[1].content;
        assert!(prompt.contains("make it colourful and add six projects"));
        assert!(prompt.contains("Write the stylesheet"));
        assert!(prompt.contains("styles.css"));
    }

    /// An engine whose reply stopped at the generation ceiling.
    struct TruncatedEngine;

    #[async_trait::async_trait]
    impl InferenceEngine for TruncatedEngine {
        fn name(&self) -> &'static str {
            "truncated"
        }

        fn info(&self) -> jynuu_llm::EngineInfo {
            jynuu_llm::EngineInfo::default()
        }

        async fn chat(&self, _request: ChatRequest) -> Result<jynuu_llm::ChatReply> {
            unimplemented!("a draft streams")
        }

        async fn chat_stream(
            &self,
            _request: ChatRequest,
            sink: jynuu_llm::ChunkSink<'_>,
            _cancel: &CancellationToken,
        ) -> Result<jynuu_llm::ChatStats> {
            sink(jynuu_llm::StreamChunk::Token(
                "class PersistenceTests:\n\n    def test_data_survives_a_new_service_on_the".to_string(),
            ));
            Ok(jynuu_llm::ChatStats {
                tokens: 12_000,
                truncated: true,
                ..Default::default()
            })
        }

        async fn unload(&self) -> Result<()> {
            Ok(())
        }
    }

    /// A reply wrapped in the parameter object the model was told not to write
    /// must not land on disk as the file's text: one live run's services.py was
    /// a single line of JSON with escaped quotes, and nothing could import it.
    #[tokio::test]
    async fn a_draft_unwraps_a_parameter_object() {
        let engine = Arc::new(RepairEngine {
            replies: std::sync::Mutex::new(vec![
                json!({"content": "print('hi')\n"}).to_string(),
            ]),
            seen: Default::default(),
        });
        let schema = json!({"type": "object", "required": ["path", "content"]});
        let parameters = json!({"path": "hello.py"});
        let transport = Transport::new(crate::transport::CollectingSink::new());
        let body = draft_body(
            engine,
            &transport,
            draft_input(&schema, &parameters, "write it"),
            ReasoningEffort::default(),
            &CancellationToken::new(),
        )
        .await
        .expect("the engine answers");
        assert_eq!(body.as_deref(), Some("print('hi')\n"));
    }

    /// A body cut off at the output ceiling is a fragment, not a file. A live
    /// run wrote a test module ending mid-identifier and marked the step done;
    /// the suite could not even import it.
    #[tokio::test]
    async fn a_truncated_draft_is_refused() {
        let transport = Transport::new(crate::transport::CollectingSink::new());
        let schema = json!({"type": "object", "required": ["path", "content"]});
        let parameters = json!({"path": "tests.py"});
        let error = draft_body(
            Arc::new(TruncatedEngine),
            &transport,
            draft_input(&schema, &parameters, "write tests"),
            ReasoningEffort::default(),
            &CancellationToken::new(),
        )
        .await
        .expect_err("a truncated reply must not become a file");
        assert!(
            error.to_string().contains("ceiling"),
            "the reason names the ceiling: {error}"
        );
    }

    /// A drafted `newString` is replacement text for one edit, not a whole
    /// file: the prompt must not ask for the file's contents.
    #[tokio::test]
    async fn a_draft_for_an_edit_asks_for_replacement_text() {
        let engine = Arc::new(RepairEngine {
            replies: std::sync::Mutex::new(vec!["    return x".to_string()]),
            seen: Default::default(),
        });
        let schema = json!({"type": "object", "required": ["path", "oldString", "newString"]});
        let parameters = json!({"path": "a.py", "oldString": "    return y"});
        let transport = Transport::new(crate::transport::CollectingSink::new());
        draft_body(
            engine.clone(),
            &transport,
            DraftInput {
                tool: "edit",
                parameter: "newString",
                schema: &schema,
                description: "Fix the return",
                parameters: &parameters,
                request: "fix it",
                evidence: "",
                current: "def f():\n    return y\n",
            },
            ReasoningEffort::default(),
            &CancellationToken::new(),
        )
        .await
        .expect("the engine answers");
        let seen = engine.seen.lock().unwrap_or_else(|p| p.into_inner());
        assert!(seen[0].messages[0].content.contains("replacement text"));
        assert!(seen[0].messages[1]
            .content
            .contains("replacement text for `newString`"));
    }

    /// An edit repaired against the file it is meant to change sees the file's
    /// text and returns a complete parameter object.
    #[tokio::test]
    async fn an_edit_repair_sees_the_file_text() {
        let schema = json!({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "oldString": {"type": "string"},
                "newString": {"type": "string"}
            },
            "required": ["path", "oldString", "newString"]
        });
        let engine = Arc::new(RepairEngine {
            replies: std::sync::Mutex::new(vec![
                json!({"path": "a.py", "oldString": "x = 1", "newString": "x = 2"}).to_string(),
            ]),
            seen: Default::default(),
        });
        let step = PlanStep {
            number: 4,
            description: "Fix the value of x".into(),
            tool: Some("edit".into()),
            parameters: json!({"path": "a.py", "oldString": "x = 99", "newString": "x = 2"}),
            ..PlanStep::default()
        };
        let value = repair_edit(
            engine.clone(),
            None,
            &step,
            &schema,
            "def main():\n    x = 1\n",
            "the planned `oldString` does not occur in a.py",
            ReasoningEffort::default(),
            &CancellationToken::new(),
        )
        .await
        .expect("the engine answers")
        .expect("a JSON object came back");
        assert_eq!(value["oldString"], json!("x = 1"));
        let seen = engine.seen.lock().unwrap_or_else(|p| p.into_inner());
        let prompt = &seen[0].messages[1].content;
        assert!(
            prompt.contains("def main():\n    x = 1"),
            "the file text travels with the repair"
        );
        assert!(
            prompt.contains("does not occur in a.py"),
            "the reason travels with the repair"
        );
        assert!(seen[0].json_schema.is_some(), "an edit repair is constrained");
    }

    fn plan_system(
        preset: &AgentPreset,
        tool_names: &[String],
        message: &str,
        class: TurnClass,
    ) -> String {
        let profile = jynuu_core::profile::ModelProfile::default();
        plan_messages(&PlanInput {
            message,
            history: &[],
            preset,
            catalog: "",
            system_prompt: None,
            documents: &[],
            workspace_note: "",
            mode_note: "",
            tool_names,
            class,
            reasoning_effort: ReasoningEffort::default(),
            step_ceiling: jynuu_core::config::PLAN_STEP_CEILING,
            model: &profile,
        })[0]
            .content
            .clone()
    }

    /// The system prompt names the shell `shell` lands in, so the model
    /// stops writing `python3` and `rm -f` into the wrong shell - and stays
    /// silent about the shell when the turn offers none.
    #[test]
    fn the_plan_prompt_names_the_shell_only_when_shell_is_offered() {
        let preset = presets::get("full_stack").expect("a preset");
        let with_shell = vec!["shell".to_string()];
        let without_shell = vec!["read".to_string()];
        let system = plan_system(&preset, &with_shell, "test the app", TurnClass::Complex);
        let expected = if cfg!(windows) {
            if jynuu_core::prompt::shell_note().contains("PowerShell") { "Windows PowerShell" } else { "Command Prompt" }
        } else {
            "/bin/sh"
        };
        assert!(system.contains(expected), "the system prompt must name {expected}: {system}");
        let quiet = plan_system(&preset, &without_shell, "test the app", TurnClass::Complex);
        assert!(!quiet.contains("Commands run in"), "{quiet}");
        assert!(!quiet.contains("/bin/sh"), "{quiet}");
    }

    /// An office preset in a code workspace is offered the shell by
    /// `blocked_for`; its system prompt must not keep saying it has no shell.
    #[test]
    fn an_office_preset_drops_the_no_shell_claim_when_the_shell_is_offered() {
        let deck = presets::get("presentation").expect("a preset");
        let with_shell = vec!["create_presentation".to_string(), "shell".to_string()];
        let without_shell = vec!["create_presentation".to_string()];
        let offered = plan_system(&deck, &with_shell, "make a deck", TurnClass::Tool);
        assert!(offered.contains("MODE: Presentation"), "{offered}");
        assert!(!offered.contains("no shell and no git"), "{offered}");
        let blocked = plan_system(&deck, &without_shell, "make a deck", TurnClass::Tool);
        assert!(blocked.contains("no shell and no git"), "{blocked}");
    }
}
