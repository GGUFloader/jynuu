//! Port of OpenCode `tool/plugin/subagent.ts` (with `SubagentDepth` from
//! `session/subagent-depth.ts` and the report wording from
//! `session/subagent-completion.ts` / `session/background-result.ts`).
//!
//! `subagent` spawns an agent in a child session for one task. The input is
//! `agent`, `description`, `prompt` and the optional `model` and `sessionID`
//! (the reference renamed `subagent_type` to `agent` and `task_id` to
//! `sessionID`); an empty `model` or `sessionID` string is dropped before
//! validation, as the reference's `execute.before` hook does. New children get
//! the prompt prefixed with `You are a subagent spawned by another session.`,
//! follow-ups continue the same child, and the child's report is relayed as a
//! `<background-result kind="subagent">` block.
//!
//! OpenCode runs the child as a background job and returns immediately with
//! `backgroundResult`. This app has no background turn runner, so the default
//! [`AgentSubagentService`] runs the child synchronously through the existing
//! agent runner and the tool relays the settled report inline; the reference's
//! immediate `backgroundResult` wording is still produced when a service
//! reports the child as still `Running`. A nested `subagent` call is capped by
//! `experimental.subagent_depth` (default 2), walked through the parent chain.
//!
//! OpenCode asserts the `subagent` permission against the agent id; the
//! default agent allows it, so `requires_approval` is `false` here and
//! [`permission_denied`] carries the reference's `Subagent denied: <id>`
//! failure.

use super::support::subagent::{
    AgentMode, AgentSubagentService, CreateSessionError, PromptRequest, PromptResult,
    RunnerContext, SessionRecord, SubagentAgent, SubagentService, SubagentState,
    DEFAULT_DEPTH_LIMIT,
};
use crate::tools::{Tool, ToolCategory, ToolContext, ToolError, ToolOutput, ToolResult};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::sync::{Arc, OnceLock};

pub const NAME: &str = "subagent";

/// The prefix a new child session's prompt carries.
pub const CHILD_PREFIX: &str = "You are a subagent spawned by another session.";

/// `SubagentCompletion.NO_TEXT`.
pub const NO_TEXT: &str = "Subagent completed without a text response.";
/// `SubagentCompletion.deliver` failure body when the job carries no error.
pub const FAILED_TEXT: &str = "Subagent failed";
/// `SubagentCompletion.deliver` cancellation body when the job carries no output.
pub const CANCELLED_TEXT: &str = "Subagent cancelled";

/// The default description an agent without one is listed with.
pub const DEFAULT_AGENT_DESCRIPTION: &str =
    "This subagent should only be called when explicitly requested.";

/// `Input = Schema.Struct({ agent, description, prompt, model?, sessionID? })`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Input {
    pub agent: String,
    pub description: String,
    pub prompt: String,
    pub model: Option<String>,
    pub session_id: Option<String>,
}

/// The `execute.before` hook drops an empty `model` or `sessionID` before the
/// schema sees it; the schema itself requires `agent`, `description` and
/// `prompt` strings and accepts an absent or string `model`/`sessionID`.
pub fn parse_input(args: &Value) -> Result<Input, String> {
    let object = args
        .as_object()
        .ok_or_else(|| "subagent requires an object of arguments".to_string())?;
    let required = |key: &str| -> Result<String, String> {
        object
            .get(key)
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| format!("subagent requires a `{key}` string"))
    };
    let agent = required("agent")?;
    let description = required("description")?;
    let prompt = required("prompt")?;
    let optional = |key: &str| -> Result<Option<String>, String> {
        match object.get(key) {
            None => Ok(None),
            Some(Value::String(value)) if value.is_empty() => Ok(None),
            Some(Value::String(value)) => Ok(Some(value.clone())),
            Some(_) => Err(format!("subagent `{key}` must be a string")),
        }
    };
    let model = optional("model")?;
    let session_id = optional("sessionID")?;
    Ok(Input { agent, description, prompt, model, session_id })
}

/// `Output = Schema.Struct({ sessionID, status: "running", output })`, widened
/// with the settled states this app's synchronous runner reports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Output {
    pub session_id: String,
    pub status: SubagentState,
    pub output: String,
}

/// `description(wait, join)`: the flag-dependent tool description.
///
/// The shipped flags leave `waitOffered` and `subagent_join` off, so
/// `description(false, false)` is what the model sees by default.
pub fn description(wait: bool, join: bool) -> String {
    [
        "Spawns an agent in a child session to work on the specified task.",
        if join {
            "Subagents always run in the background: the call returns immediately with a sessionID, and you receive a `<background-result kind=\"subagent\">` message when the child goes idle."
        } else {
            "Subagents always run in the background: the call returns immediately with a sessionID, and you receive a `<background-result kind=\"subagent\">` message each time the child goes idle, including after later work."
        },
        if wait {
            "Keep working on non-overlapping tasks, or call `wait` when you have nothing else to do. Do not sleep, poll, or proactively check on the child's progress."
        } else {
            "Keep working on non-overlapping tasks, or briefly tell the user what you launched and end your response. Do not sleep, poll, or proactively check on the child's progress."
        },
        "New child sessions start with fresh context, so include all relevant context and instructions when you don't pass a sessionID.",
        "Pass the returned sessionID to continue that specific child conversation. A follow-up to a running child joins its current run.",
    ]
    .join("\n")
}

/// `backgroundResult(sessionID, wait, join)`: the immediate return of a child
/// that is still running.
pub fn background_result(session_id: &str, wait: bool, join: bool) -> Output {
    let first = if join {
        format!(
            "The subagent is working in the background (sessionID: {session_id}). You will receive a <background-result kind=\"subagent\"> message when it goes idle."
        )
    } else {
        format!(
            "The subagent is working in the background (sessionID: {session_id}). You will receive a <background-result kind=\"subagent\"> message when it goes idle, and again after each later round of work."
        )
    };
    let output = [
        first,
        "DO NOT sleep, poll, proactively check on its progress, or duplicate this subagent's work."
            .to_string(),
        if wait {
            "Keep working on other tasks, or call `wait` when you have nothing else to do."
                .to_string()
        } else {
            "Work on non-overlapping tasks, or briefly tell the user what you launched and end your response."
                .to_string()
        },
        "To send it follow-ups or change its instructions while it runs, call subagent again with this sessionID."
            .to_string(),
    ]
    .join("\n");
    Output { session_id: session_id.to_string(), status: SubagentState::Running, output }
}

/// `SubagentCompletion.deliver` + `BackgroundResult.render`: the report a
/// parent receives when its child settles.
pub fn render_result(session_id: &str, description: &str, state: SubagentState, body: &str) -> String {
    format!(
        "<background-result kind=\"subagent\" sessionID=\"{session_id}\" state=\"{}\" description=\"{description}\">\n{body}\n</background-result>",
        state.as_str()
    )
}

/// The settled report body for a child state.
pub fn report_body(result: &PromptResult) -> String {
    match result.state {
        SubagentState::Completed => result.output.clone().unwrap_or_else(|| NO_TEXT.to_string()),
        SubagentState::Error => result.output.clone().unwrap_or_else(|| FAILED_TEXT.to_string()),
        SubagentState::Cancelled => {
            result.output.clone().unwrap_or_else(|| CANCELLED_TEXT.to_string())
        }
        SubagentState::Running => result.output.clone().unwrap_or_default(),
    }
}

/// `SubagentDepth.reached`: the configured limit when another generation of
/// children would exceed it, `None` while the parent chain is shallow enough.
pub fn depth_reached(
    service: &dyn SubagentService,
    parent: &SessionRecord,
    limit: usize,
) -> Option<usize> {
    let mut current = parent.clone();
    for _ in 0..limit {
        let Some(parent_id) = current.parent_id.clone() else {
            return None;
        };
        let Some(next) = service.session(&parent_id) else {
            return None;
        };
        current = next;
    }
    Some(limit)
}

/// The subagent list a context hook appends to the tool description: not
/// primary, not hidden, sorted by id.
pub fn available_subagents(service: &dyn SubagentService) -> Vec<SubagentAgent> {
    let mut agents: Vec<SubagentAgent> = service
        .list_agents()
        .into_iter()
        .filter(|agent| agent.mode != AgentMode::Primary && !agent.hidden)
        .collect();
    agents.sort_by(|a, b| a.id.cmp(&b.id));
    agents
}

/// The `context` hook: `base` followed by `Available subagents:` and one line
/// per available agent.
pub fn with_available_subagents(base: &str, agents: &[SubagentAgent]) -> String {
    if agents.is_empty() {
        return base.to_string();
    }
    let mut lines = vec![
        base.to_string(),
        String::new(),
        "Available subagents:".to_string(),
    ];
    for agent in agents {
        lines.push(format!(
            "- {}: {}",
            agent.id,
            agent.description.as_deref().unwrap_or(DEFAULT_AGENT_DESCRIPTION)
        ));
    }
    lines.join("\n")
}

/// The permission refusal `subagent.ts` maps a failed assert to.
pub fn permission_denied(agent_id: &str) -> ToolError {
    ToolError::Message(format!("Subagent denied: {agent_id}"))
}

fn default_service() -> Arc<dyn SubagentService> {
    static SERVICE: OnceLock<Arc<AgentSubagentService>> = OnceLock::new();
    let service = SERVICE.get_or_init(|| Arc::new(AgentSubagentService::default()));
    service.clone()
}

fn tool_description() -> &'static str {
    static DESCRIPTION: OnceLock<String> = OnceLock::new();
    DESCRIPTION
        .get_or_init(|| {
            let agents = available_subagents(&AgentSubagentService::default());
            with_available_subagents(&description(false, false), &agents)
        })
        .as_str()
}

pub struct SubagentTool {
    service: Arc<dyn SubagentService>,
    depth_limit: usize,
    wait: bool,
    join: bool,
}

impl Default for SubagentTool {
    fn default() -> Self {
        Self::new()
    }
}

impl SubagentTool {
    /// The shared default service (built-in agents, in-memory child sessions,
    /// the app's agent runner). Shared process-wide so a nested subagent sees
    /// its parent's child session and the depth chain.
    pub fn new() -> Self {
        Self {
            service: default_service(),
            depth_limit: DEFAULT_DEPTH_LIMIT,
            wait: false,
            join: false,
        }
    }

    pub fn with_service(service: Arc<dyn SubagentService>) -> Self {
        Self { service, depth_limit: DEFAULT_DEPTH_LIMIT, wait: false, join: false }
    }

    pub fn with_depth_limit(mut self, limit: usize) -> Self {
        self.depth_limit = limit;
        self
    }

    pub fn with_flags(mut self, wait: bool, join: bool) -> Self {
        self.wait = wait;
        self.join = join;
        self
    }
}

#[async_trait]
impl Tool for SubagentTool {
    fn name(&self) -> &'static str {
        NAME
    }

    fn description(&self) -> &'static str {
        tool_description()
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "agent": {
                    "type": "string",
                    "description": "The type of specialized agent to use for this task. If the user asks for a subagent by a name that is not one of the available subagents, they most likely mean a model: pick a suitable agent and pass the name through the model parameter instead."
                },
                "description": {
                    "type": "string",
                    "description": "A short 3-5 word label for the task, displayed to the user"
                },
                "prompt": {
                    "type": "string",
                    "description": "The task for the subagent to perform"
                },
                "model": {
                    "type": "string",
                    "description": "NEVER set this unless the user explicitly asks for a particular model or variant. It must be a chat model; image and decision models can't run subagents. The value is written as \"providerID/modelID\", or \"providerID/modelID#variant\" to include a variant. Do not guess the ID: look the model up with the models tool, filtering to your own provider first."
                },
                "sessionID": {
                    "type": "string",
                    "description": "Send a follow-up to an existing subagent, running or finished. Omit to start a new one."
                }
            },
            "required": ["agent", "description", "prompt"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Read
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let input = parse_input(&args).map_err(ToolError::Message)?;
        let parent_id = ctx.session_id.clone().unwrap_or_default();
        let parent = self.service.session(&parent_id).ok_or_else(|| {
            ToolError::Message(format!("Parent session not found: {parent_id}"))
        })?;
        if let Some(limit) = depth_reached(self.service.as_ref(), &parent, self.depth_limit) {
            return Err(ToolError::Message(format!(
                "Subagent depth limit reached ({limit}). Increase \"experimental.subagent_depth\" to allow nested subagents."
            )));
        }
        let agent = self
            .service
            .resolve_agent(&input.agent)
            .ok_or_else(|| ToolError::Message(format!("Unknown agent: {}", input.agent)))?;
        if agent.mode == AgentMode::Primary {
            return Err(ToolError::Message(format!(
                "Agent {} cannot run as a subagent",
                input.agent
            )));
        }

        let existing = match input.session_id.as_deref() {
            None => None,
            Some(id) => {
                let found = self
                    .service
                    .child_session(id)
                    .ok_or_else(|| ToolError::Message(format!("Subagent session not found: {id}")))?;
                if found.parent_id.as_deref() != Some(parent_id.as_str()) {
                    return Err(ToolError::Message(format!(
                        "Session {} is not a child of the current session",
                        found.id
                    )));
                }
                Some(found)
            }
        };

        let runner_context = RunnerContext {
            workspace: ctx.workspace.clone(),
            engine: ctx.model.clone(),
            reasoning_effort: ctx.reasoning_effort,
            background: ctx.background.clone(),
            cancel: ctx.cancel.clone(),
        };
        let override_model = match input.model.as_deref() {
            None => None,
            Some(model) => Some(self.service.resolve_model(model).map_err(ToolError::Message)?),
        };

        let is_new = existing.is_none();
        let child = match existing {
            Some(existing) => {
                let switched = existing.agent != agent.id;
                let model = override_model
                    .clone()
                    .or_else(|| if switched { agent.model.clone() } else { None });
                if switched {
                    self.service.switch_agent(&existing.id, &agent.id).map_err(|_| {
                        ToolError::Message(format!(
                            "Failed to switch subagent session: {}",
                            existing.id
                        ))
                    })?;
                }
                if let Some(model) = &model {
                    self.service.switch_model(&existing.id, model).map_err(|_| {
                        ToolError::Message(format!(
                            "Failed to switch subagent session: {}",
                            existing.id
                        ))
                    })?;
                }
                let mut updated = existing;
                if switched {
                    updated.agent = agent.id.clone();
                }
                if let Some(model) = model {
                    updated.model = Some(model);
                }
                updated
            }
            None => {
                let model = override_model.clone().or_else(|| agent.model.clone());
                self.service
                    .create_session(&parent_id, &input.description, &agent.id, model.as_deref())
                    .map_err(|error| match error {
                        CreateSessionError::FolderNotFound(message) => {
                            ToolError::Message(message)
                        }
                        CreateSessionError::Other => {
                            ToolError::Message(format!("Parent session not found: {parent_id}"))
                        }
                    })?
            }
        };

        let running = !is_new && self.service.is_running(&child.id);
        let text = if is_new {
            format!("{CHILD_PREFIX}\n{}", input.prompt)
        } else {
            input.prompt.clone()
        };
        let result = self
            .service
            .prompt(
                &runner_context,
                PromptRequest {
                    session_id: child.id.clone(),
                    text,
                    agent: agent.id.clone(),
                    description: input.description.clone(),
                    model: child.model.clone(),
                    resume: if running { None } else { Some(false) },
                },
            )
            .await
            .map_err(|_| {
                ToolError::Message(format!("Failed to prompt subagent: {}", child.id))
            })?;

        let output = match result.state {
            SubagentState::Running => background_result(&child.id, self.wait, self.join),
            state => {
                let body = report_body(&result);
                Output {
                    session_id: child.id.clone(),
                    status: state,
                    output: render_result(&child.id, &input.description, state, &body),
                }
            }
        };
        Ok(ToolOutput::text(
            format!("Subagent {}: {}", output.status.as_str(), input.description),
            output.output,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::opencode::support::subagent::{
        resolve_model_ref, OtherModelKind, PromptResult, RunnerContext, SessionRecord,
        SubagentState,
    };
    use async_trait::async_trait;
    use jynuu_core::config::ReasoningEffort;
    use jynuu_llm::{
        ChatReply, ChatRequest, ChatStats, ChunkSink, CountError, CountMethod, EngineInfo,
        InferenceEngine, Measurement, PreparedRequest, Purpose, StreamChunk,
    };
    use std::collections::HashMap;
    use std::sync::Mutex;
    use tokio_util::sync::CancellationToken;

    fn context(session_id: Option<&str>) -> ToolContext {
        ToolContext {
            workspace: std::env::temp_dir(),
            handed_over: Vec::new(),
            focused_document: None,
            model: None,
            reasoning_effort: ReasoningEffort::default(),
            background: crate::background::BackgroundCommands::new(),
            session_id: session_id.map(str::to_string),
            cancel: CancellationToken::new(),
            transport: None,
        }
    }

    fn sample_args() -> Value {
        json!({
            "agent": "general",
            "description": "Inspect the repo",
            "prompt": "Read the notes and report back."
        })
    }

    /// A service double that records every call and answers with a scripted
    /// result.
    struct FakeService {
        agents: Vec<SubagentAgent>,
        sessions: Mutex<HashMap<String, SessionRecord>>,
        prompts: Mutex<Vec<PromptRequest>>,
        switches: Mutex<Vec<(String, String)>>,
        models: Mutex<Vec<String>>,
        result: PromptResult,
        create_error: Option<CreateSessionError>,
        running: bool,
    }

    impl FakeService {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                agents: crate::tools::opencode::support::subagent::default_agents(),
                sessions: Mutex::new(HashMap::new()),
                prompts: Mutex::new(Vec::new()),
                switches: Mutex::new(Vec::new()),
                models: Mutex::new(Vec::new()),
                result: PromptResult {
                    state: SubagentState::Completed,
                    output: Some("done".to_string()),
                },
                create_error: None,
                running: false,
            })
        }

        fn with_result(mut self: Arc<Self>, result: PromptResult) -> Arc<Self> {
            let inner = Arc::get_mut(&mut self).expect("unique");
            inner.result = result;
            self
        }

        fn with_running(mut self: Arc<Self>, running: bool) -> Arc<Self> {
            let inner = Arc::get_mut(&mut self).expect("unique");
            inner.running = running;
            self
        }

        fn seed(&self, record: SessionRecord) {
            self.sessions.lock().unwrap().insert(record.id.clone(), record);
        }

        fn prompts(&self) -> Vec<PromptRequest> {
            self.prompts.lock().unwrap().clone()
        }

        fn switches(&self) -> Vec<(String, String)> {
            self.switches.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl SubagentService for FakeService {
        fn session(&self, id: &str) -> Option<SessionRecord> {
            if id.is_empty() {
                return None;
            }
            if let Some(record) = self.sessions.lock().unwrap().get(id) {
                return Some(record.clone());
            }
            Some(SessionRecord {
                id: id.to_string(),
                parent_id: None,
                title: String::new(),
                agent: String::new(),
                model: None,
                history: Vec::new(),
            })
        }

        fn child_session(&self, id: &str) -> Option<SessionRecord> {
            self.sessions.lock().unwrap().get(id).cloned()
        }

        fn create_session(
            &self,
            parent_id: &str,
            title: &str,
            agent: &str,
            model: Option<&str>,
        ) -> Result<SessionRecord, CreateSessionError> {
            if let Some(error) = &self.create_error {
                return Err(error.clone());
            }
            let record = SessionRecord {
                id: "ses_child".to_string(),
                parent_id: Some(parent_id.to_string()),
                title: title.to_string(),
                agent: agent.to_string(),
                model: model.map(str::to_string),
                history: Vec::new(),
            };
            self.seed(record.clone());
            Ok(record)
        }

        fn switch_agent(&self, session_id: &str, agent: &str) -> Result<(), String> {
            self.switches.lock().unwrap().push((session_id.to_string(), agent.to_string()));
            Ok(())
        }

        fn switch_model(&self, session_id: &str, model: &str) -> Result<(), String> {
            self.switches.lock().unwrap().push((session_id.to_string(), model.to_string()));
            Ok(())
        }

        fn is_running(&self, _session_id: &str) -> bool {
            self.running
        }

        fn resolve_agent(&self, id: &str) -> Option<SubagentAgent> {
            self.agents.iter().find(|agent| agent.id == id).cloned()
        }

        fn list_agents(&self) -> Vec<SubagentAgent> {
            self.agents.clone()
        }

        fn resolve_model(&self, input: &str) -> Result<String, String> {
            self.models.lock().unwrap().push(input.to_string());
            if input == "missing/model" {
                return Err("Model \"missing/model\" is not available. Use the models tool to see what is available.".to_string());
            }
            Ok(input.to_string())
        }

        async fn prompt(
            &self,
            _context: &RunnerContext,
            request: PromptRequest,
        ) -> Result<PromptResult, String> {
            self.prompts.lock().unwrap().push(request);
            Ok(self.result.clone())
        }
    }

    #[test]
    fn exposes_the_reference_name_description_and_schema() {
        let tool = SubagentTool::new();
        assert_eq!(tool.name(), "subagent");
        assert_eq!(tool.category(), ToolCategory::Read);
        assert!(!tool.requires_approval(&sample_args()));

        let base = description(false, false);
        assert!(base.starts_with(
            "Spawns an agent in a child session to work on the specified task.\n"
        ));
        assert!(base.contains("message each time the child goes idle, including after later work."));
        assert!(base.contains(
            "or briefly tell the user what you launched and end your response. Do not sleep, poll, or proactively check on the child's progress."
        ));
        assert!(description(false, true).contains("message when the child goes idle.\n"));
        assert!(!description(false, true).contains("and again after each later round"));
        assert!(description(true, false).contains("or call `wait` when you have nothing else to do."));
        assert!(!description(true, false).contains("briefly tell the user what you launched"));

        let full = tool.description();
        assert!(full.starts_with(&base));
        assert!(full.ends_with(
            "\n\nAvailable subagents:\n- explore: Read-only search agent for broad searches, when an answer means looking across many files, directories or naming conventions and you only need the conclusion, not the file contents. It works from excerpts rather than whole files, so it finds code but doesn't review or audit it.\n- general: General-purpose agent for researching complex questions and executing multi-step tasks. Use this agent to execute multiple units of work in parallel."
        ));
        assert!(!full.contains("- build:"));

        assert_eq!(
            tool.schema(),
            json!({
                "type": "object",
                "properties": {
                    "agent": {
                        "type": "string",
                        "description": "The type of specialized agent to use for this task. If the user asks for a subagent by a name that is not one of the available subagents, they most likely mean a model: pick a suitable agent and pass the name through the model parameter instead."
                    },
                    "description": {
                        "type": "string",
                        "description": "A short 3-5 word label for the task, displayed to the user"
                    },
                    "prompt": {
                        "type": "string",
                        "description": "The task for the subagent to perform"
                    },
                    "model": {
                        "type": "string",
                        "description": "NEVER set this unless the user explicitly asks for a particular model or variant. It must be a chat model; image and decision models can't run subagents. The value is written as \"providerID/modelID\", or \"providerID/modelID#variant\" to include a variant. Do not guess the ID: look the model up with the models tool, filtering to your own provider first."
                    },
                    "sessionID": {
                        "type": "string",
                        "description": "Send a follow-up to an existing subagent, running or finished. Omit to start a new one."
                    }
                },
                "required": ["agent", "description", "prompt"]
            })
        );
    }

    #[test]
    fn parses_the_input_and_drops_empty_optional_strings() {
        let parsed = parse_input(&sample_args()).unwrap();
        assert_eq!(
            parsed,
            Input {
                agent: "general".to_string(),
                description: "Inspect the repo".to_string(),
                prompt: "Read the notes and report back.".to_string(),
                model: None,
                session_id: None,
            }
        );
        let parsed = parse_input(&json!({
            "agent": "explore",
            "description": "Find it",
            "prompt": "search",
            "model": "",
            "sessionID": ""
        }))
        .unwrap();
        assert_eq!(parsed.model, None);
        assert_eq!(parsed.session_id, None);

        let parsed = parse_input(&json!({
            "agent": "explore",
            "description": "Find it",
            "prompt": "search",
            "model": "provider/model",
            "sessionID": "ses_1",
            "ignored": true
        }))
        .unwrap();
        assert_eq!(parsed.model.as_deref(), Some("provider/model"));
        assert_eq!(parsed.session_id.as_deref(), Some("ses_1"));

        assert!(parse_input(&json!("nope")).is_err());
        assert!(parse_input(&json!({"description": "d", "prompt": "p"})).is_err());
        assert!(parse_input(&json!({"agent": "a", "prompt": "p"})).is_err());
        assert!(parse_input(&json!({"agent": "a", "description": "d"})).is_err());
        assert!(parse_input(&json!({"agent": 1, "description": "d", "prompt": "p"})).is_err());
        assert!(parse_input(&json!({
            "agent": "a", "description": "d", "prompt": "p", "model": 1
        }))
        .is_err());
        assert!(parse_input(&json!({
            "agent": "a", "description": "d", "prompt": "p", "sessionID": null
        }))
        .is_err());
    }

    #[test]
    fn background_result_matches_the_reference_wording() {
        let running = background_result("ses_1", false, false);
        assert_eq!(running.session_id, "ses_1");
        assert_eq!(running.status, SubagentState::Running);
        assert_eq!(
            running.output,
            "The subagent is working in the background (sessionID: ses_1). You will receive a <background-result kind=\"subagent\"> message when it goes idle, and again after each later round of work.\nDO NOT sleep, poll, proactively check on its progress, or duplicate this subagent's work.\nWork on non-overlapping tasks, or briefly tell the user what you launched and end your response.\nTo send it follow-ups or change its instructions while it runs, call subagent again with this sessionID."
        );
        let join = background_result("ses_2", false, true);
        assert!(join.output.starts_with(
            "The subagent is working in the background (sessionID: ses_2). You will receive a <background-result kind=\"subagent\"> message when it goes idle.\n"
        ));
        let wait = background_result("ses_3", true, false);
        assert!(wait.output.contains(
            "\nKeep working on other tasks, or call `wait` when you have nothing else to do.\n"
        ));
    }

    #[test]
    fn resolve_model_ref_ports_the_reference_messages() {
        let chat = vec!["acme/chat-1".to_string()];
        let other = vec![
            ("acme/image-1".to_string(), OtherModelKind::Image),
            ("acme/video-1".to_string(), OtherModelKind::Video),
            ("acme/decision-1".to_string(), OtherModelKind::Decision),
        ];
        assert_eq!(
            resolve_model_ref("acme/chat-1", &chat, &other),
            Ok("acme/chat-1".to_string())
        );
        assert_eq!(
            resolve_model_ref("nope", &chat, &other).unwrap_err(),
            "Invalid model \"nope\". Use \"providerID/modelID\" or \"providerID/modelID#variant\"."
        );
        assert_eq!(
            resolve_model_ref("/chat", &chat, &other).unwrap_err(),
            "Invalid model \"/chat\". Use \"providerID/modelID\" or \"providerID/modelID#variant\"."
        );
        assert_eq!(
            resolve_model_ref("acme/#v", &chat, &other).unwrap_err(),
            "Invalid model \"acme/#v\". Use \"providerID/modelID\" or \"providerID/modelID#variant\"."
        );
        assert_eq!(
            resolve_model_ref("acme/chat-1#high", &chat, &other).unwrap_err(),
            "Model \"acme/chat-1\" has no variants. Omit the variant."
        );
        assert_eq!(
            resolve_model_ref("acme/missing", &chat, &other).unwrap_err(),
            "Model \"acme/missing\" is not available. Use the models tool to see what is available."
        );
        assert_eq!(
            resolve_model_ref("acme/image-1", &chat, &other).unwrap_err(),
            "Model \"acme/image-1\" is an image model; subagents need a chat model. Use the models tool to find one."
        );
        assert_eq!(
            resolve_model_ref("acme/video-1", &chat, &other).unwrap_err(),
            "Model \"acme/video-1\" is a video model; subagents need a chat model. Use the models tool to find one."
        );
        assert_eq!(
            resolve_model_ref("acme/decision-1", &chat, &other).unwrap_err(),
            "Model \"acme/decision-1\" is a decision model; subagents need a chat model. Use the models tool to find one."
        );
    }

    #[tokio::test]
    async fn reports_the_reference_failures_before_creating_a_child() {
        let service = FakeService::new();
        let tool = SubagentTool::with_service(service.clone());

        let error = tool.execute(&context(None), sample_args()).await.unwrap_err();
        assert_eq!(error.to_string(), "Parent session not found: ");

        let error = tool
            .execute(&context(Some("ses_root")), json!({"agent": "nope", "description": "d", "prompt": "p"}))
            .await
            .unwrap_err();
        assert_eq!(error.to_string(), "Unknown agent: nope");

        let error = tool
            .execute(&context(Some("ses_root")), json!({"agent": "build", "description": "d", "prompt": "p"}))
            .await
            .unwrap_err();
        assert_eq!(error.to_string(), "Agent build cannot run as a subagent");

        let error = tool
            .execute(
                &context(Some("ses_root")),
                json!({"agent": "general", "description": "d", "prompt": "p", "sessionID": "ses_missing"}),
            )
            .await
            .unwrap_err();
        assert_eq!(error.to_string(), "Subagent session not found: ses_missing");

        // A child of another session is not ours to continue.
        service.seed(SessionRecord {
            id: "ses_other".to_string(),
            parent_id: Some("ses_other_parent".to_string()),
            title: "Other".to_string(),
            agent: "general".to_string(),
            model: None,
            history: Vec::new(),
        });
        let error = tool
            .execute(
                &context(Some("ses_root")),
                json!({"agent": "general", "description": "d", "prompt": "p", "sessionID": "ses_other"}),
            )
            .await
            .unwrap_err();
        assert_eq!(error.to_string(), "Session ses_other is not a child of the current session");

        let error = tool
            .execute(
                &context(Some("ses_root")),
                json!({"agent": "general", "description": "d", "prompt": "p", "model": "missing/model"}),
            )
            .await
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "Model \"missing/model\" is not available. Use the models tool to see what is available."
        );
        assert!(service.prompts().is_empty());
        assert_eq!(permission_denied("explore").to_string(), "Subagent denied: explore");
    }

    #[tokio::test]
    async fn runs_a_new_child_relays_the_report_and_keeps_follow_ups_plain() {
        let service = FakeService::new();
        let tool = SubagentTool::with_service(service.clone());
        let output = tool.execute(&context(Some("ses_root")), sample_args()).await.unwrap();

        assert_eq!(output.summary, "Subagent completed: Inspect the repo");
        assert_eq!(
            output.content,
            "<background-result kind=\"subagent\" sessionID=\"ses_child\" state=\"completed\" description=\"Inspect the repo\">\ndone\n</background-result>"
        );

        let prompts = service.prompts();
        assert_eq!(prompts.len(), 1);
        assert_eq!(prompts[0].session_id, "ses_child");
        assert_eq!(prompts[0].agent, "general");
        assert_eq!(prompts[0].description, "Inspect the repo");
        assert_eq!(prompts[0].text, "You are a subagent spawned by another session.\nRead the notes and report back.");
        assert_eq!(prompts[0].resume, Some(false));

        // A follow-up uses the same child and sends the prompt without the prefix.
        let output = tool
            .execute(
                &context(Some("ses_root")),
                json!({
                    "agent": "general",
                    "description": "Inspect the repo",
                    "prompt": "Now check the tests."
                }),
            )
            .await
            .unwrap();
        assert!(output.content.contains("state=\"completed\""));
        let prompts = service.prompts();
        assert_eq!(prompts.len(), 2);
        assert_eq!(prompts[1].session_id, "ses_child");

        let output = tool
            .execute(
                &context(Some("ses_root")),
                json!({
                    "agent": "explore",
                    "description": "Inspect the repo",
                    "prompt": "Search again.",
                    "sessionID": "ses_child",
                    "model": "acme/chat-1"
                }),
            )
            .await
            .unwrap();
        assert!(output.content.contains("state=\"completed\""));
        let prompts = service.prompts();
        assert_eq!(prompts[2].text, "Search again.");
        assert_eq!(prompts[2].agent, "explore");
        assert_eq!(prompts[2].model.as_deref(), Some("acme/chat-1"));
        let switches = service.switches();
        assert!(switches.contains(&("ses_child".to_string(), "explore".to_string())));
        assert!(switches.contains(&("ses_child".to_string(), "acme/chat-1".to_string())));
    }

    #[tokio::test]
    async fn settled_states_map_to_the_reference_report_bodies() {
        let service = FakeService::new().with_result(PromptResult {
            state: SubagentState::Completed,
            output: None,
        });
        let tool = SubagentTool::with_service(service);
        let output = tool.execute(&context(Some("ses_root")), sample_args()).await.unwrap();
        assert_eq!(
            output.content,
            "<background-result kind=\"subagent\" sessionID=\"ses_child\" state=\"completed\" description=\"Inspect the repo\">\nSubagent completed without a text response.\n</background-result>"
        );

        let service = FakeService::new().with_result(PromptResult {
            state: SubagentState::Error,
            output: None,
        });
        let tool = SubagentTool::with_service(service);
        let output = tool.execute(&context(Some("ses_root")), sample_args()).await.unwrap();
        assert_eq!(output.summary, "Subagent error: Inspect the repo");
        assert!(output.content.contains("state=\"error\""));
        assert!(output.content.ends_with("\nSubagent failed\n</background-result>"));

        let service = FakeService::new().with_result(PromptResult {
            state: SubagentState::Cancelled,
            output: Some("stopped by user".to_string()),
        });
        let tool = SubagentTool::with_service(service);
        let output = tool.execute(&context(Some("ses_root")), sample_args()).await.unwrap();
        assert!(output.content.contains("state=\"cancelled\""));
        assert!(output.content.ends_with("\nstopped by user\n</background-result>"));

        // A service that reports the child still running gets the immediate
        // backgroundResult wording instead of a report.
        let service = FakeService::new().with_result(PromptResult {
            state: SubagentState::Running,
            output: None,
        });
        let tool = SubagentTool::with_service(service);
        let output = tool.execute(&context(Some("ses_root")), sample_args()).await.unwrap();
        assert_eq!(
            output.content,
            background_result("ses_child", false, false).output
        );
        assert_eq!(output.summary, "Subagent running: Inspect the repo");
    }

    #[tokio::test]
    async fn the_depth_limit_walks_the_parent_chain() {
        let service = FakeService::new();
        service.seed(SessionRecord {
            id: "ses_depth2".to_string(),
            parent_id: Some("ses_depth1".to_string()),
            title: String::new(),
            agent: "general".to_string(),
            model: None,
            history: Vec::new(),
        });
        service.seed(SessionRecord {
            id: "ses_depth1".to_string(),
            parent_id: Some("ses_root".to_string()),
            title: String::new(),
            agent: "general".to_string(),
            model: None,
            history: Vec::new(),
        });
        let tool = SubagentTool::with_service(service.clone());

        // root -> child: one generation, allowed.
        tool.execute(&context(Some("ses_root")), sample_args()).await.unwrap();
        // depth1 -> depth2: second generation, allowed.
        tool.execute(&context(Some("ses_depth1")), sample_args()).await.unwrap();
        // depth2 -> depth3 would exceed the default limit of 2.
        let error = tool.execute(&context(Some("ses_depth2")), sample_args()).await.unwrap_err();
        assert_eq!(
            error.to_string(),
            "Subagent depth limit reached (2). Increase \"experimental.subagent_depth\" to allow nested subagents."
        );
        let shallow = SubagentTool::with_service(service.clone()).with_depth_limit(1);
        let error = shallow.execute(&context(Some("ses_depth1")), sample_args()).await.unwrap_err();
        assert_eq!(
            error.to_string(),
            "Subagent depth limit reached (1). Increase \"experimental.subagent_depth\" to allow nested subagents."
        );
        let none = SubagentTool::with_service(service.clone()).with_depth_limit(0);
        let error = none.execute(&context(Some("ses_root")), sample_args()).await.unwrap_err();
        assert_eq!(
            error.to_string(),
            "Subagent depth limit reached (0). Increase \"experimental.subagent_depth\" to allow nested subagents."
        );
    }

    #[tokio::test]
    async fn a_follow_up_to_a_running_child_joins_without_resume_false() {
        let service = FakeService::new().with_running(true);
        service.seed(SessionRecord {
            id: "ses_child".to_string(),
            parent_id: Some("ses_root".to_string()),
            title: "Inspect the repo".to_string(),
            agent: "general".to_string(),
            model: None,
            history: Vec::new(),
        });
        let tool = SubagentTool::with_service(service.clone());
        tool.execute(
            &context(Some("ses_root")),
            json!({
                "agent": "general",
                "description": "Inspect the repo",
                "prompt": "keep going",
                "sessionID": "ses_child"
            }),
        )
        .await
        .unwrap();
        let prompts = service.prompts();
        assert_eq!(prompts[0].resume, None);
        assert_eq!(prompts[0].text, "keep going");
    }

    #[tokio::test]
    async fn a_failed_prompt_names_the_child() {
        struct Wrapper(Arc<FakeService>);
        #[async_trait]
        impl SubagentService for Wrapper {
            fn session(&self, id: &str) -> Option<SessionRecord> {
                self.0.session(id)
            }
            fn child_session(&self, id: &str) -> Option<SessionRecord> {
                self.0.child_session(id)
            }
            fn create_session(
                &self,
                parent_id: &str,
                title: &str,
                agent: &str,
                model: Option<&str>,
            ) -> Result<SessionRecord, CreateSessionError> {
                self.0.create_session(parent_id, title, agent, model)
            }
            fn switch_agent(&self, session_id: &str, agent: &str) -> Result<(), String> {
                self.0.switch_agent(session_id, agent)
            }
            fn switch_model(&self, session_id: &str, model: &str) -> Result<(), String> {
                self.0.switch_model(session_id, model)
            }
            fn is_running(&self, session_id: &str) -> bool {
                self.0.is_running(session_id)
            }
            fn resolve_agent(&self, id: &str) -> Option<SubagentAgent> {
                self.0.resolve_agent(id)
            }
            fn list_agents(&self) -> Vec<SubagentAgent> {
                self.0.list_agents()
            }
            fn resolve_model(&self, input: &str) -> Result<String, String> {
                self.0.resolve_model(input)
            }
            async fn prompt(
                &self,
                _context: &RunnerContext,
                _request: PromptRequest,
            ) -> Result<PromptResult, String> {
                Err("engine exploded".to_string())
            }
        }
        let tool = SubagentTool::with_service(Arc::new(Wrapper(FakeService::new())));
        let error = tool.execute(&context(Some("ses_root")), sample_args()).await.unwrap_err();
        assert_eq!(error.to_string(), "Failed to prompt subagent: ses_child");
    }

    // ---- Default service: the child runs through the app's agent runner ----

    struct ReplyEngine {
        info: EngineInfo,
        requests: Mutex<Vec<ChatRequest>>,
        answer: String,
    }

    impl ReplyEngine {
        fn new(answer: &str) -> Arc<Self> {
            Arc::new(Self {
                info: jynuu_llm::MockEngine::new().info(),
                requests: Mutex::new(Vec::new()),
                answer: answer.to_string(),
            })
        }

        fn requests(&self) -> Vec<ChatRequest> {
            self.requests.lock().unwrap().clone()
        }

        fn reply(&self, request: &ChatRequest) -> String {
            self.requests.lock().unwrap().push(request.clone());
            match request.purpose {
                Purpose::Plan | Purpose::Repair => json!({
                    "goal": "Answer",
                    "steps": [{"description": "Answer", "tool": null, "parameters": {}}]
                })
                .to_string(),
                Purpose::Act => json!({"tool": null, "parameters": {}, "description": "Answer"}).to_string(),
                Purpose::Answer => self.answer.clone(),
                _ => self.answer.clone(),
            }
        }
    }

    #[async_trait]
    impl InferenceEngine for ReplyEngine {
        fn name(&self) -> &'static str {
            "reply"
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
            let text = self.reply(&request);
            Ok(ChatReply { text, reasoning: String::new(), stats: ChatStats::default() })
        }

        async fn chat_stream(
            &self,
            request: ChatRequest,
            sink: ChunkSink<'_>,
            _cancel: &CancellationToken,
        ) -> jynuu_core::Result<ChatStats> {
            let text = self.reply(&request);
            sink(StreamChunk::Token(text));
            Ok(ChatStats::default())
        }

        async fn unload(&self) -> jynuu_core::Result<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn the_default_service_runs_the_child_through_the_agent_runner() {
        let workspace = std::env::temp_dir().join(format!(
            "opencode-subagent-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&workspace).unwrap();
        let engine = ReplyEngine::new("The child's final answer.");
        let service = Arc::new(AgentSubagentService::default());
        let tool = SubagentTool::with_service(service.clone());
        let mut ctx = context(Some("ses_root"));
        ctx.workspace = workspace.clone();
        ctx.model = Some(engine.clone());

        let output = tool
            .execute(
                &ctx,
                json!({"agent": "explore", "description": "Search the repo", "prompt": "Find the notes."}),
            )
            .await
            .unwrap();
        assert!(output.summary.starts_with("Subagent completed: Search the repo"));
        assert!(output.content.starts_with(
            "<background-result kind=\"subagent\" sessionID=\"ses_"
        ));
        assert!(output.content.contains("state=\"completed\" description=\"Search the repo\">"));
        assert!(output.content.contains("\nThe child's final answer."));
        assert!(output.content.ends_with("\n</background-result>"));
        let session_id = output
            .content
            .split("sessionID=\"")
            .nth(1)
            .unwrap()
            .split('"')
            .next()
            .unwrap()
            .to_string();

        // The child's run carried the prefix and the explore system prompt.
        let requests = engine.requests();
        assert!(!requests.is_empty());
        let first = &requests[0];
        assert!(first
            .messages
            .iter()
            .any(|message| message.role == "user"
                && message.content.contains("You are a subagent spawned by another session.\nFind the notes.")));
        assert!(first
            .messages
            .iter()
            .any(|message| message.role == "system"
                && message.content.contains("You are a file search specialist.")));

        // Follow-up continues the same child with its history and no prefix.
        let output = tool
            .execute(
                &ctx,
                json!({
                    "agent": "explore",
                    "description": "Search the repo",
                    "prompt": "Now the tests.",
                    "sessionID": session_id
                }),
            )
            .await
            .unwrap();
        assert!(output.content.contains("\nThe child's final answer."));
        assert!(output.content.ends_with("\n</background-result>"));
        let requests = engine.requests();
        let last = requests.last().unwrap();
        assert!(last
            .messages
            .iter()
            .any(|message| message.role == "assistant" && message.content.contains("The child's final answer.")));
        assert!(last
            .messages
            .iter()
            .any(|message| message.role == "user" && message.content.contains("Now the tests.")));

        let _ = std::fs::remove_dir_all(&workspace);
    }

    #[tokio::test]
    async fn the_default_service_without_an_engine_fails_the_prompt() {
        let workspace = std::env::temp_dir().join(format!(
            "opencode-subagent-no-engine-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&workspace).unwrap();
        let tool = SubagentTool::with_service(Arc::new(AgentSubagentService::default()));
        let mut ctx = context(Some("ses_root"));
        ctx.workspace = workspace.clone();
        let error = tool.execute(&ctx, sample_args()).await.unwrap_err();
        assert!(error.to_string().starts_with("Failed to prompt subagent: ses_"));
        let _ = std::fs::remove_dir_all(&workspace);
    }
}
