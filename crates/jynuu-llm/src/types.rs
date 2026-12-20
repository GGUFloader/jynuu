use jynuu_core::config::{ReasoningEffort, Sampling};
use jynuu_core::LoaderError;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};
use tokio_util::sync::CancellationToken;

/// How a failed model call is classified for recovery policy.
///
/// Only `InputContextExceeded` is a prompt overflow: it is the one class that
/// may trigger a single smaller retry. An output-length finish, a transport
/// failure, an allocation failure, a cancellation and malformed model output
/// are all separate answers and must never be compacted into a retry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallFailure {
    InputContextExceeded,
    OutputTruncated,
    OutOfMemory,
    Transport,
    Cancelled,
    Malformed,
}

/// Classify one failed call from its typed error. The fallback is
/// `Malformed` rather than a guess: an error nobody translated is not known to
/// be a prompt overflow.
pub fn classify_failure(error: &LoaderError) -> CallFailure {
    match error {
        LoaderError::InputContextExceeded(_) => CallFailure::InputContextExceeded,
        LoaderError::OutputTruncated(_) => CallFailure::OutputTruncated,
        LoaderError::OutOfMemory(_) => CallFailure::OutOfMemory,
        LoaderError::Transport(_) => CallFailure::Transport,
        LoaderError::Cancelled => CallFailure::Cancelled,
        _ => CallFailure::Malformed,
    }
}

static ENGINE_REVISION: AtomicU64 = AtomicU64::new(1);

/// A revision that changes every time an engine is launched or replaced.
///
/// A saved token count belongs to one engine configuration. A reload can change
/// the fitted context, so a count from the old engine must not be reused.
pub(crate) fn next_engine_revision() -> u64 {
    ENGINE_REVISION.fetch_add(1, Ordering::Relaxed)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self { role: "system".into(), content: content.into() }
    }
    pub fn user(content: impl Into<String>) -> Self {
        Self { role: "user".into(), content: content.into() }
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self { role: "assistant".into(), content: content.into() }
    }
}

/// Why a call is being made. It is not decoration: the step-note call has a
/// tiny token budget and a prompt that must not ask about the user's request,
/// and the planner is the only gate to tool execution. The engine uses it for
/// accounting, the mock engine uses it to answer deterministically.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Purpose {
    Plan,
    /// One action of the model-led turn loop: a tool call or a finish.
    Act,
    Repair,
    /// Writing the body of a file the plan asked for. It is its own purpose
    /// because it is the one call whose output is not JSON and not prose for
    /// the reader: it is the file, verbatim, and nothing may decorate it.
    Draft,
    Note,
    Answer,
    Assess,
    Chat,
}

impl Purpose {
    /// Whether this call's reply is machine-read structure, and so must be
    /// generated against a schema.
    ///
    /// One owner for the fact: the recorder audits calls against this, the
    /// agent's tests assert it, and a purpose added here without a schema is a
    /// finding rather than a matter of taste. `Draft` is the deliberate
    /// exception - its reply is a file body, and a grammar over file text would
    /// truncate the file. `Note`, `Answer` and `Chat` reply in prose for a
    /// reader; `Assess` is a judgement, not a payload.
    pub fn emits_structure(self) -> bool {
        matches!(self, Self::Plan | Self::Act | Self::Repair)
    }
}

#[derive(Debug, Clone)]
pub struct ChatRequest {
    pub messages: Vec<ChatMessage>,
    pub sampling: Sampling,
    pub max_tokens: usize,
    pub reasoning_effort: ReasoningEffort,
    pub purpose: Purpose,
    /// A ceiling on thinking tokens for this call, when the engine supports
    /// one. `None` leaves the engine's own default, which is unrestricted.
    ///
    /// This is separate from `max_tokens` on purpose: `max_tokens` caps every
    /// generated token, thinking included, so a small budget cannot hold a
    /// thought *and* an answer. A note with 44 tokens spends them thinking and
    /// returns nothing.
    pub thinking_budget: Option<usize>,
    /// A JSON schema the engine constrains generation to. The planner's whole
    /// repair path exists because a model can write prose where JSON belongs;
    /// a schema makes malformed output impossible rather than unlikely.
    pub json_schema: Option<serde_json::Value>,
    /// Set when the caller can be stopped.
    ///
    /// `chat` is the non-streaming path, so it has no other way to hear a Stop:
    /// the plan, repair and note calls carried no token at all, and pressing
    /// Stop during "Planning..." cancelled a token nothing was watching. The
    /// turn then sat there until the engine finished or the 900 s request
    /// timeout fired - which is how a plan became an hour of a dead label.
    pub cancel: CancellationToken,
}

impl ChatRequest {
    pub fn new(purpose: Purpose, messages: Vec<ChatMessage>) -> Self {
        let sampling = match purpose {
            Purpose::Plan
            | Purpose::Act
            | Purpose::Repair
            | Purpose::Draft
            | Purpose::Note
            | Purpose::Assess => Sampling::agent(),
            Purpose::Answer | Purpose::Chat => Sampling::answer(),
        };
        Self {
            messages,
            sampling,
            max_tokens: sampling.max_tokens,
            reasoning_effort: ReasoningEffort::Xhigh,
            purpose,
            thinking_budget: None,
            json_schema: None,
            cancel: CancellationToken::new(),
        }
    }

    pub fn with_max_tokens(mut self, max_tokens: usize) -> Self {
        self.max_tokens = max_tokens;
        self
    }

    /// Cap this call's thinking. Zero means "do not think at all" to an engine
    /// that supports the budget.
    pub fn with_thinking_budget(mut self, tokens: usize) -> Self {
        self.thinking_budget = Some(tokens);
        self
    }

    /// Constrain generation to a JSON schema, so the reply is well-formed by
    /// construction rather than by repair.
    pub fn with_json_schema(mut self, schema: serde_json::Value) -> Self {
        self.json_schema = Some(schema);
        self
    }

    /// Tie this call to the turn's cancellation token, so Stop reaches it.
    pub fn with_cancel(mut self, cancel: &CancellationToken) -> Self {
        self.cancel = cancel.clone();
        self
    }

    pub fn with_effort(mut self, effort: ReasoningEffort) -> Self {
        self.reasoning_effort = effort;
        self
    }
}

/// How the token count of a prepared request was obtained.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CountMethod {
    /// The managed engine counted the exact formatted request.
    Exact,
    /// The mock engine counted its deterministic stand-in prompt.
    Mock,
}

impl CountMethod {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Mock => "mock",
        }
    }
}

/// The measured size of one prepared input, tied to the engine that counted it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Measurement {
    pub tokens: usize,
    pub method: CountMethod,
    pub engine_revision: u64,
}

/// Why an input could not be measured.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CountError {
    /// This engine has no exact counter and no proven upper bound.
    Unsupported { engine_revision: u64 },
    /// The engine was replaced between preparing the request and counting it.
    EngineChanged { measured: u64, current: u64 },
    /// The engine's counter failed or returned an unreadable result.
    Failed(String),
}

impl std::fmt::Display for CountError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported { engine_revision } => write!(
                formatter,
                "exact input counting is unavailable for engine revision {engine_revision}"
            ),
            Self::EngineChanged { measured, current } => write!(
                formatter,
                "the engine changed while the request was being measured (revision {measured} to {current})"
            ),
            Self::Failed(message) => write!(formatter, "input token count failed: {message}"),
        }
    }
}

impl std::error::Error for CountError {}

/// One request's immutable outgoing payload.
///
/// `body` is built once, before measurement. The measured request carries this
/// same value to the engine, so no later wrapper can add text after counting.
#[derive(Debug, Clone)]
pub struct PreparedRequest {
    request: ChatRequest,
    stream: bool,
    body: serde_json::Value,
    engine_revision: u64,
}

impl PreparedRequest {
    pub fn new(
        request: ChatRequest,
        stream: bool,
        body: serde_json::Value,
        engine_revision: u64,
    ) -> Self {
        Self { request, stream, body, engine_revision }
    }

    pub fn request(&self) -> &ChatRequest {
        &self.request
    }

    pub fn stream(&self) -> bool {
        self.stream
    }

    pub fn body(&self) -> &serde_json::Value {
        &self.body
    }

    pub fn engine_revision(&self) -> u64 {
        self.engine_revision
    }

    pub fn into_request(self) -> ChatRequest {
        self.request
    }
}

/// A prepared payload and the count made from it, bound to one revision.
#[derive(Debug, Clone)]
pub struct MeasuredRequest {
    prepared: PreparedRequest,
    measurement: Measurement,
}

impl MeasuredRequest {
    pub fn new(
        prepared: PreparedRequest,
        measurement: Measurement,
    ) -> Result<Self, CountError> {
        if prepared.engine_revision() != measurement.engine_revision {
            return Err(CountError::EngineChanged {
                measured: prepared.engine_revision(),
                current: measurement.engine_revision,
            });
        }
        Ok(Self { prepared, measurement })
    }

    pub fn prepared(&self) -> &PreparedRequest {
        &self.prepared
    }

    pub fn measurement(&self) -> &Measurement {
        &self.measurement
    }

    pub fn into_parts(self) -> (PreparedRequest, Measurement) {
        (self.prepared, self.measurement)
    }
}

#[derive(Debug, Clone)]
pub enum StreamChunk {
    /// Visible answer text.
    Token(String),
    /// The model's private thinking. The UI shows it as reasoning, never as
    /// the answer.
    Reasoning(String),
}

#[derive(Debug, Clone, Default)]
pub struct ChatStats {
    pub tokens: usize,
    pub duration_ms: u64,
    /// Decode rate measured from first token to last, so prefill is not
    /// charged to it. `None` when the engine did not report it.
    pub decode_tps: Option<f64>,
    /// The engine stopped because it reached the generation ceiling, not
    /// because the model finished. A reply with this set is a fragment: a file
    /// body written from it ends mid-line, and a JSON reply cannot be parsed.
    pub truncated: bool,
}

#[derive(Debug, Clone, Default)]
pub struct ChatReply {
    pub text: String,
    pub reasoning: String,
    pub stats: ChatStats,
}

/// The capacity of one loaded engine, with the path that produced it.
///
/// `requested` is what the user asked for, `fitted` is what RAM allows,
/// `trained` is the model header's limit, and `per_sequence` is the actual
/// `-c` for the single sequence the app launches (`-np 1`). A reload gets a
/// new `engine_revision`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowInfo {
    pub requested: u32,
    pub fitted: u32,
    pub trained: Option<u32>,
    pub per_sequence: u32,
    pub engine_revision: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EngineInfo {
    pub backend: String,
    pub model_path: String,
    pub context: u32,
    pub gpu_layers: i32,
    pub quant: String,
    pub base_url: Option<String>,
    /// What the loaded model can be asked for: its size tier, and which of the
    /// thinking switches its chat template actually reads. Carried on the
    /// engine rather than looked up per turn because reading it means walking
    /// the GGUF header, which is not something to do on every message.
    pub profile: jynuu_core::profile::ModelProfile,
    /// The full path to the window that became `-c`, plus its engine revision.
    #[serde(default)]
    pub window: WindowInfo,
}
