//! Child-session service for the `subagent` tool (OpenCode
//! `Session.Service` + `Agent.Service` + `Model.Service` + `Job.Service`,
//! narrowed to what this app has).
//!
//! OpenCode runs a subagent as a background session job and relays its report
//! as a `<background-result kind="subagent">` message. This app has no
//! background turn runner, so the default [`AgentSubagentService`] runs the
//! child synchronously through the existing [`crate::Agent`] runner
//! (`Agent::run_loop`), keeps the child's conversation history for follow-ups,
//! and hands the final text back for the tool to relay.
//!
//! The built-in agents are OpenCode's `agent.ts` defaults: `build` (primary,
//! refused as a subagent), `general` and `explore` (subagents). `explore`
//! carries `PROMPT_EXPLORE` and is narrowed to the reading tools, matching its
//! read-only permission set.

use crate::background::BackgroundCommands;
use crate::registry::ToolRegistry;
use crate::{Agent, AgentRun, CollectingSink, DenyAll, Transport};
use async_trait::async_trait;
use jynuu_core::config::{ReasoningEffort, MAX_TOKENS};
use jynuu_core::presets;
use jynuu_llm::{ChatMessage, InferenceEngine};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tokio_util::sync::CancellationToken;

/// Default `experimental.subagent_depth`.
pub const DEFAULT_DEPTH_LIMIT: usize = 2;

/// `PROMPT_EXPLORE` (`plugin/agent.ts`), verbatim.
pub const PROMPT_EXPLORE: &str = "You are a file search specialist. You excel at thoroughly navigating and exploring codebases.

Guidelines:
- Your role is EXCLUSIVELY to search and analyze
- Parallelize independent tool calls for searches and reads whenever possible
- Read the relevant parts of files (search matches and targeted line ranges) rather than whole files
- Return file paths as absolute paths in your final response
- You MUST NOT create, modify, delete, move, or copy files, including temporary files and reports
- Shell commands MUST be read-only. NEVER run commands that write files or change system state

Complete the user's search request efficiently and report your findings clearly.";

/// The tools `explore` may use: this app's reading tools plus the ported
/// read-only OpenCode tools. The `explore` permission set in `agent.ts` allows
/// shell (read-only per its prompt), grep, glob, webfetch, websearch and read;
/// `shell` is omitted here because the app has no read-only shell gate.
pub const EXPLORE_TOOLS: &[&str] = &[
    "read",
    "list_directory",
    "grep",
    "glob",
    "find_in_document",
    "find_file",
    "open_document",
    "read_document",
    "read_workbook",
    "code_outline",
    "file_inventory",
    "webfetch",
    "websearch",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentMode {
    Primary,
    Subagent,
    All,
}

/// One entry of `Agent.Service`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubagentAgent {
    pub id: String,
    pub name: String,
    pub description: Option<String>,
    pub mode: AgentMode,
    pub hidden: bool,
    /// The model the agent is configured with, when any.
    pub model: Option<String>,
    /// Custom system prompt (`explore` uses `PROMPT_EXPLORE`).
    pub system_prompt: Option<String>,
    /// The tools the child may use, when the agent narrows them.
    pub allowed_tools: Option<Vec<String>>,
}

/// `agent.ts` defaults: `build`, `general`, `explore`.
pub fn default_agents() -> Vec<SubagentAgent> {
    vec![
        SubagentAgent {
            id: "build".to_string(),
            name: "Build".to_string(),
            description: Some(
                "The default agent. Executes tools based on configured permissions.".to_string(),
            ),
            mode: AgentMode::Primary,
            hidden: false,
            model: None,
            system_prompt: None,
            allowed_tools: None,
        },
        SubagentAgent {
            id: "general".to_string(),
            name: "General".to_string(),
            description: Some(
                "General-purpose agent for researching complex questions and executing multi-step tasks. Use this agent to execute multiple units of work in parallel.".to_string(),
            ),
            mode: AgentMode::Subagent,
            hidden: false,
            model: None,
            system_prompt: None,
            allowed_tools: None,
        },
        SubagentAgent {
            id: "explore".to_string(),
            name: "Explore".to_string(),
            description: Some(
                "Read-only search agent for broad searches, when an answer means looking across many files, directories or naming conventions and you only need the conclusion, not the file contents. It works from excerpts rather than whole files, so it finds code but doesn't review or audit it.".to_string(),
            ),
            mode: AgentMode::Subagent,
            hidden: false,
            model: None,
            system_prompt: Some(PROMPT_EXPLORE.to_string()),
            allowed_tools: Some(EXPLORE_TOOLS.iter().map(|name| (*name).to_string()).collect()),
        },
    ]
}

/// One session as the service knows it. Root sessions belong to the app's
/// session store; child sessions are kept here.
#[derive(Debug, Clone)]
pub struct SessionRecord {
    pub id: String,
    pub parent_id: Option<String>,
    pub title: String,
    pub agent: String,
    pub model: Option<String>,
    pub history: Vec<ChatMessage>,
}

/// Why `create_session` failed. Only `FolderNotFound` has its own message in
/// the reference; every other failure becomes `Parent session not found`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CreateSessionError {
    FolderNotFound(String),
    Other,
}

/// The pieces of a tool call the default runner needs to run a child turn.
#[derive(Clone)]
pub struct RunnerContext {
    pub workspace: PathBuf,
    pub engine: Option<Arc<dyn InferenceEngine>>,
    pub reasoning_effort: ReasoningEffort,
    pub background: Arc<BackgroundCommands>,
    pub cancel: CancellationToken,
}

/// `sessions.prompt` input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptRequest {
    pub session_id: String,
    pub text: String,
    pub agent: String,
    pub description: String,
    pub model: Option<String>,
    /// `resume: false` when the child is not already running.
    pub resume: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubagentState {
    Running,
    Completed,
    Error,
    Cancelled,
}

impl SubagentState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Error => "error",
            Self::Cancelled => "cancelled",
        }
    }
}

/// What one prompt produces. The reference returns immediately with
/// `Running`; the synchronous default runner returns the settled state and
/// the child's final text (or its failure/cancel body).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptResult {
    pub state: SubagentState,
    pub output: Option<String>,
}

#[async_trait]
pub trait SubagentService: Send + Sync {
    /// A session for the parent-chain walk: a known child, or the calling
    /// turn's own root session.
    fn session(&self, id: &str) -> Option<SessionRecord>;
    /// A child session by id, for `sessionID` follow-ups.
    fn child_session(&self, id: &str) -> Option<SessionRecord>;
    fn create_session(
        &self,
        parent_id: &str,
        title: &str,
        agent: &str,
        model: Option<&str>,
    ) -> Result<SessionRecord, CreateSessionError>;
    fn switch_agent(&self, session_id: &str, agent: &str) -> Result<(), String>;
    fn switch_model(&self, session_id: &str, model: &str) -> Result<(), String>;
    fn is_running(&self, session_id: &str) -> bool;
    fn resolve_agent(&self, id: &str) -> Option<SubagentAgent>;
    fn list_agents(&self) -> Vec<SubagentAgent>;
    /// `Model.resolveRef`: `Ok` is the accepted ref, `Err` is the model-facing
    /// reason.
    fn resolve_model(&self, input: &str) -> Result<String, String>;
    async fn prompt(
        &self,
        context: &RunnerContext,
        request: PromptRequest,
    ) -> Result<PromptResult, String>;
}

/// The non-chat model kinds `Model.resolveRef` names in its refusal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OtherModelKind {
    Image,
    Video,
    Decision,
}

impl OtherModelKind {
    fn article(self) -> &'static str {
        match self {
            Self::Image => "an image",
            Self::Video => "a video",
            Self::Decision => "a decision",
        }
    }
}

/// `Model.Ref.parse` + `Model.resolveRef` message logic.
///
/// `chat_models` holds the available `providerID/modelID` chat refs;
/// `other_models` holds the image/video/decision models that answer with the
/// "subagents need a chat model" message. A catalog carries no variants, so a
/// named variant is refused the same way a model without variants is.
pub fn resolve_model_ref(
    input: &str,
    chat_models: &[String],
    other_models: &[(String, OtherModelKind)],
) -> Result<String, String> {
    let invalid = || {
        format!(
            "Invalid model \"{input}\". Use \"providerID/modelID\" or \"providerID/modelID#variant\"."
        )
    };
    let Some(provider_end) = input.find('/') else {
        return Err(invalid());
    };
    if provider_end == 0 {
        return Err(invalid());
    }
    let provider_id = &input[..provider_end];
    let rest = &input[provider_end + 1..];
    let (id, variant) = match rest.find('#') {
        Some(index) => (&rest[..index], Some(&rest[index + 1..])),
        None => (rest, None),
    };
    if id.is_empty()
        || provider_id.contains('#')
        || variant.is_some_and(|variant| variant.is_empty() || variant.contains('#'))
    {
        return Err(invalid());
    }
    let reference = format!("{provider_id}/{id}");
    if !chat_models.iter().any(|model| *model == reference) {
        if let Some((_, kind)) = other_models.iter().find(|(model, _)| *model == reference) {
            return Err(format!(
                "Model \"{reference}\" is {} model; subagents need a chat model. Use the models tool to find one.",
                kind.article()
            ));
        }
        return Err(format!(
            "Model \"{reference}\" is not available. Use the models tool to see what is available."
        ));
    }
    if variant.is_some() {
        return Err(format!(
            "Model \"{reference}\" has no variants. Omit the variant."
        ));
    }
    Ok(input.to_string())
}

/// The default child-session service: OpenCode's agent defaults, an in-memory
/// child session table, and the app's agent runner.
pub struct AgentSubagentService {
    agents: Vec<SubagentAgent>,
    chat_models: Vec<String>,
    other_models: Vec<(String, OtherModelKind)>,
    sessions: Mutex<HashMap<String, SessionRecord>>,
}

impl AgentSubagentService {
    pub fn new(agents: Vec<SubagentAgent>) -> Self {
        Self {
            agents,
            chat_models: Vec::new(),
            other_models: Vec::new(),
            sessions: Mutex::new(HashMap::new()),
        }
    }

    pub fn with_models(
        mut self,
        chat_models: Vec<String>,
        other_models: Vec<(String, OtherModelKind)>,
    ) -> Self {
        self.chat_models = chat_models;
        self.other_models = other_models;
        self
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, SessionRecord>> {
        self.sessions.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

impl Default for AgentSubagentService {
    fn default() -> Self {
        Self::new(default_agents())
    }
}

#[async_trait]
impl SubagentService for AgentSubagentService {
    fn session(&self, id: &str) -> Option<SessionRecord> {
        if id.is_empty() {
            return None;
        }
        if let Some(record) = self.lock().get(id) {
            return Some(record.clone());
        }
        // Root conversations live in the app's session store, which a tool
        // cannot see; a non-empty id that is not a child is the calling turn's
        // own root session.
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
        self.lock().get(id).cloned()
    }

    fn create_session(
        &self,
        parent_id: &str,
        title: &str,
        agent: &str,
        model: Option<&str>,
    ) -> Result<SessionRecord, CreateSessionError> {
        if parent_id.is_empty() {
            return Err(CreateSessionError::Other);
        }
        let record = SessionRecord {
            id: format!("ses_{}", uuid::Uuid::new_v4().simple()),
            parent_id: Some(parent_id.to_string()),
            title: title.to_string(),
            agent: agent.to_string(),
            model: model.map(str::to_string),
            history: Vec::new(),
        };
        self.lock().insert(record.id.clone(), record.clone());
        Ok(record)
    }

    fn switch_agent(&self, session_id: &str, agent: &str) -> Result<(), String> {
        let mut sessions = self.lock();
        let record = sessions.get_mut(session_id).ok_or_else(|| "session not found".to_string())?;
        record.agent = agent.to_string();
        Ok(())
    }

    fn switch_model(&self, session_id: &str, model: &str) -> Result<(), String> {
        let mut sessions = self.lock();
        let record = sessions.get_mut(session_id).ok_or_else(|| "session not found".to_string())?;
        record.model = Some(model.to_string());
        Ok(())
    }

    fn is_running(&self, _session_id: &str) -> bool {
        false
    }

    fn resolve_agent(&self, id: &str) -> Option<SubagentAgent> {
        self.agents.iter().find(|agent| agent.id == id).cloned()
    }

    fn list_agents(&self) -> Vec<SubagentAgent> {
        self.agents.clone()
    }

    fn resolve_model(&self, input: &str) -> Result<String, String> {
        resolve_model_ref(input, &self.chat_models, &self.other_models)
    }

    async fn prompt(
        &self,
        context: &RunnerContext,
        request: PromptRequest,
    ) -> Result<PromptResult, String> {
        let session = self.child_session(&request.session_id).ok_or_else(|| "session not found".to_string())?;
        let agent = self.resolve_agent(&request.agent);
        let engine = context.engine.clone().ok_or_else(|| "no model attached to this run".to_string())?;
        let mut registry = ToolRegistry::new(&context.workspace).with_background(context.background.clone());
        registry.set_model(Some(engine.clone()));
        registry.set_reasoning_effort(context.reasoning_effort);
        registry.set_session_id(Some(request.session_id.clone()));
        let runner = Agent {
            engine,
            registry: Arc::new(registry),
            transport: Arc::new(Transport::new(CollectingSink::new())),
            gate: Arc::new(DenyAll),
            cancel: context.cancel.child_token(),
        };
        let run = AgentRun {
            message: request.text.clone(),
            history: session.history.clone(),
            preset: presets::default_preset(),
            mode: request.agent.clone(),
            mode_source: "subagent".to_string(),
            workspace: context.workspace.clone(),
            data_dir: None,
            session_id: Some(request.session_id.clone()),
            max_tokens: MAX_TOKENS,
            temperature: None,
            reasoning_effort: context.reasoning_effort,
            system_prompt: agent.as_ref().and_then(|agent| agent.system_prompt.clone()),
            documents: Vec::new(),
            deck_type: None,
            doc_type: None,
            requested_tools: agent.as_ref().and_then(|agent| agent.allowed_tools.clone()),
            code_workspace: false,
            full_access: false,
            run: None,
            call_ceiling: None,
        };
        let result = runner.run_loop(run).await.map_err(|error| error.to_string())?;
        let state = if result.cancelled {
            SubagentState::Cancelled
        } else {
            SubagentState::Completed
        };
        {
            let mut sessions = self.lock();
            if let Some(record) = sessions.get_mut(&request.session_id) {
                record.history.push(ChatMessage::user(request.text.clone()));
                record.history.push(ChatMessage::assistant(result.text.clone()));
            }
        }
        Ok(PromptResult { state, output: Some(result.text) })
    }
}
