//! A deterministic engine for demos and tests.
//!
//! It exists so the agent loop, the tool registry, the WebSocket contract and
//! the UI can be exercised without the 6 GB model or a GPU. It never pretends
//! to have done work: the answer is built from the evidence the plan actually
//! produced, and the tool calls it plans are real calls the orchestrator runs.

use crate::engine::{ChunkSink, InferenceEngine, StreamClock};
use crate::types::{
    next_engine_revision, ChatReply, ChatRequest, ChatStats, CountError, CountMethod, EngineInfo,
    Measurement, PreparedRequest, Purpose, StreamChunk, WindowInfo,
};
use async_trait::async_trait;
use jynuu_core::Result;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone)]
pub struct MockEngine {
    info: EngineInfo,
    latency: Duration,
}

impl MockEngine {
    pub fn new() -> Self {
        let context = jynuu_core::config::DEFAULT_CONTEXT;
        Self {
            info: EngineInfo {
                backend: "mock".into(),
                model_path: "mock://qwen4-35b-a3b".into(),
                context,
                gpu_layers: 0,
                quant: "UD-Q4_K_M".into(),
                base_url: None,
                // The stand-in stands in for the shipped model, so it declares
                // what that model declares. A mock that hid the thinking
                // control would make every test of it test the hidden branch.
                profile: jynuu_core::profile::ModelProfile {
                    label: "Qwen4 35B A3B".to_string(),
                    tier: jynuu_core::profile::ModelTier::Large,
                    honours_effort: true,
                    honours_thinking_switch: true,
                    ..Default::default()
                },
                window: WindowInfo {
                    requested: context,
                    fitted: context,
                    trained: None,
                    per_sequence: context,
                    engine_revision: next_engine_revision(),
                },
            },
            latency: Duration::from_millis(8),
        }
    }

    /// A mock whose engine reports a different fitted context, for tests that
    /// need a window smaller or larger than the default.
    pub fn with_context(context: u32) -> Self {
        let mut engine = Self::new();
        engine.info.context = context;
        engine.info.window = WindowInfo {
            requested: context,
            fitted: context,
            trained: None,
            per_sequence: context,
            engine_revision: next_engine_revision(),
        };
        engine
    }

    /// A mock with a fully specified window, including the trained cap.
    pub fn with_window(mut self, window: WindowInfo) -> Self {
        self.info.context = window.per_sequence;
        self.info.window = window;
        self
    }

    fn plan_reply(&self, request: &ChatRequest) -> String {
        let message = request
            .messages
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .map(|m| m.content.as_str())
            .unwrap_or("");
        let lower = message.to_ascii_lowercase();
        let file = first_filename(message);
        let step = if let Some(path) = file.clone() {
            if lower.contains("write") || lower.contains("create") {
                serde_json::json!({
                    "description": format!("Create {path}"),
                    "tool": "write",
                    "parameters": {
                        "path": path,
                        "content": "Created by the mock engine.\n"
                    }
                })
            } else {
                serde_json::json!({
                    "description": format!("Read {path}"),
                    "tool": "read",
                    "parameters": { "path": path }
                })
            }
        } else {
            serde_json::json!({
                "description": "List the workspace files",
                "tool": "list_directory",
                "parameters": { "path": "." }
            })
        };
        serde_json::json!({
            "goal": first_line(message),
            "steps": [
                step,
                {
                    "description": "Answer the request using what the tools found",
                    "tool": null,
                    "parameters": {}
                }
            ]
        })
        .to_string()
    }

    /// One action for the model-led loop. The mock reads the request part of
    /// the action prompt, makes one real tool call, then finishes on the next
    /// round. It never invents a plan.
    fn action_reply(&self, request: &ChatRequest) -> String {
        let allowed: Vec<String> = request
            .json_schema
            .as_ref()
            .and_then(|schema| schema.pointer("/properties/tool/enum"))
            .and_then(|value| value.as_array())
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| item.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let has_tool = |name: &str| allowed.is_empty() || allowed.iter().any(|item| item == name);
        let finish = serde_json::json!({
            "tool": null,
            "parameters": {},
            "description": "Answer the request using what the tools found"
        });
        let acted = request
            .messages
            .iter()
            .any(|message| message.role == "user" && message.content.starts_with("Observation from "));
        if acted {
            return finish.to_string();
        }
        let prompt = request
            .messages
            .iter()
            .find(|message| message.role == "user")
            .map(|message| message.content.as_str())
            .unwrap_or("");
        let request_text = prompt.split("Request:\n").last().unwrap_or(prompt);
        let lower = request_text.to_ascii_lowercase();
        let action = if let Some(path) = first_filename(request_text) {
            if (lower.contains("write") || lower.contains("create")) && has_tool("write") {
                serde_json::json!({
                    "tool": "write",
                    "parameters": { "path": path },
                    "description": format!("Create {path}")
                })
            } else if has_tool("read") {
                serde_json::json!({
                    "tool": "read",
                    "parameters": { "path": path },
                    "description": format!("Read {path}")
                })
            } else {
                finish.clone()
            }
        } else if has_tool("list_directory") {
            serde_json::json!({
                "tool": "list_directory",
                "parameters": { "path": "." },
                "description": "List the workspace files"
            })
        } else {
            finish.clone()
        };
        action.to_string()
    }

    fn answer(&self, request: &ChatRequest) -> String {
        let prompt = request
            .messages
            .iter()
            .rev()
            .find(|m| m.role == "user")
            .map(|m| m.content.as_str())
            .unwrap_or("");
        // The evidence ends where the call's own instruction begins. Without
        // the cut the mock echoes the recitation back as if the tools had said
        // it, and an eval that looks for an honest-failure phrase finds one in
        // the prompt instead of in the answer.
        let evidence = prompt
            .split("TOOL EVIDENCE")
            .nth(1)
            .unwrap_or("")
            .split("Write the answer now.")
            .next()
            .unwrap_or("")
            .trim();
        if evidence.is_empty() {
            return "The mock engine is running, so the full agent loop is wired up. \
                    Load Qwen4 35B A3B with `llama-server` to get a real answer."
                .to_string();
        }
        let excerpt: String = evidence.chars().take(900).collect();
        format!(
            "Mock engine report: the plan ran and the tools returned the following.\n\n{excerpt}\n\n\
             This is the mock engine, not Qwen4 35B A3B. Start `llama-server` and load the \
             Qwen4 model to replace this with the real model's answer."
        )
    }

    fn reply_for(&self, request: &ChatRequest) -> String {
        match request.purpose {
            Purpose::Plan | Purpose::Repair => self.plan_reply(request),
            Purpose::Act => self.action_reply(request),
            // A draft's reply is the file, verbatim. The mock returns a body a
            // tool can write without making the test suite lie about content.
            Purpose::Draft => {
                "Mock draft: the real engine writes this file's body.\n".to_string()
            }
            Purpose::Note => {
                "The tool ran and returned its result to the plan.".to_string()
            }
            Purpose::Assess => "ANSWER".to_string(),
            Purpose::Answer => self.answer(request),
            Purpose::Chat => {
                let message = request
                    .messages
                    .iter()
                    .rev()
                    .find(|m| m.role == "user")
                    .map(|m| m.content.as_str())
                    .unwrap_or("");
                format!("Mock engine received: {}", first_line(message))
            }
        }
    }
}

impl Default for MockEngine {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl InferenceEngine for MockEngine {
    fn name(&self) -> &'static str {
        "mock"
    }

    fn info(&self) -> EngineInfo {
        self.info.clone()
    }

    fn prepare(&self, request: ChatRequest, stream: bool) -> PreparedRequest {
        let body = serde_json::json!({
            "messages": &request.messages,
            "max_tokens": request.max_tokens,
            "stream": stream,
            "purpose": request.purpose,
        });
        let engine_revision = self.info.window.engine_revision;
        PreparedRequest::new(request, stream, body, engine_revision)
    }

    async fn measure(
        &self,
        prepared: &PreparedRequest,
    ) -> std::result::Result<Measurement, CountError> {
        if prepared.engine_revision() != self.info.window.engine_revision {
            return Err(CountError::EngineChanged {
                measured: prepared.engine_revision(),
                current: self.info.window.engine_revision,
            });
        }
        // The mock has no tokenizer. Its deterministic count is only for the
        // mock and for fake engines in tests; a real engine must never use it.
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

    async fn chat(&self, request: ChatRequest) -> Result<ChatReply> {
        if request.cancel.is_cancelled() {
            return Err(jynuu_core::LoaderError::Cancelled);
        }
        let text = self.reply_for(&request);
        Ok(ChatReply {
            text,
            reasoning: String::new(),
            stats: ChatStats::default(),
        })
    }

    async fn chat_stream(
        &self,
        request: ChatRequest,
        sink: ChunkSink<'_>,
        cancel: &CancellationToken,
    ) -> Result<ChatStats> {
        let reasoning = if matches!(request.purpose, Purpose::Plan | Purpose::Repair) {
            "Reading the request, choosing the tools, and writing the plan."
        } else if request.purpose == Purpose::Act {
            "Choosing the next action."
        } else if request.purpose == Purpose::Draft {
            "Writing the file the step asked for."
        } else if request.purpose == Purpose::Note {
            "Looking at what the step returned."
        } else {
            ""
        };
        for chunk in chunks(reasoning) {
            if cancel.is_cancelled() {
                return Err(jynuu_core::LoaderError::Cancelled);
            }
            sink(StreamChunk::Reasoning(chunk));
            tokio::time::sleep(self.latency).await;
        }
        let mut clock = StreamClock::new();
        for chunk in chunks(&self.reply_for(&request)) {
            if cancel.is_cancelled() {
                return Err(jynuu_core::LoaderError::Cancelled);
            }
            clock.token();
            sink(StreamChunk::Token(chunk));
            tokio::time::sleep(self.latency).await;
        }
        Ok(clock.finish())
    }

    async fn unload(&self) -> Result<()> {
        Ok(())
    }
}

fn chunks(text: &str) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        current.push(ch);
        if ch.is_whitespace() || current.chars().count() >= 12 {
            out.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

fn first_line(text: &str) -> String {
    text.lines()
        .next()
        .unwrap_or("")
        .chars()
        .take(120)
        .collect()
}

fn first_filename(text: &str) -> Option<String> {
    let mut token = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || matches!(ch, '.' | '_' | '-' | '/' | '\\') {
            token.push(ch);
        } else if !token.is_empty() {
            if looks_like_file(&token) {
                return Some(token);
            }
            token.clear();
        }
    }
    if looks_like_file(&token) {
        Some(token)
    } else {
        None
    }
}

fn looks_like_file(token: &str) -> bool {
    let lower = token.to_ascii_lowercase();
    [".md", ".txt", ".rs", ".py", ".json", ".toml", ".csv", ".html"]
        .iter()
        .any(|ext| lower.ends_with(ext))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ChatMessage;

    /// `chat` is the non-streaming path: it returns nothing until it is done,
    /// so a Stop has to be read off the request or it is never read at all.
    #[tokio::test]
    async fn a_cancelled_request_is_not_answered() {
        let engine = MockEngine::new();
        let request =
            ChatRequest::new(Purpose::Plan, vec![ChatMessage::user("what is in the workspace")]);
        request.cancel.cancel();
        let error = engine.chat(request).await.expect_err("a cancelled call has no reply");
        assert!(matches!(error, jynuu_core::LoaderError::Cancelled));
    }

    /// The same call without a cancel answers, so the test above is reading the
    /// token and not a mock that never replies.
    #[tokio::test]
    async fn an_uncancelled_request_is_answered() {
        let engine = MockEngine::new();
        let request =
            ChatRequest::new(Purpose::Plan, vec![ChatMessage::user("what is in the workspace")]);
        assert!(engine.chat(request).await.is_ok());
    }

    #[test]
    fn the_mock_reports_a_window_and_a_fresh_revision() {
        let engine = MockEngine::with_context(16_384);
        assert_eq!(engine.info().context, 16_384);
        assert_eq!(engine.window().per_sequence, 16_384);
        assert_eq!(engine.window().requested, 16_384);
        assert_eq!(engine.window().fitted, 16_384);
        assert!(engine.window().engine_revision > 0);
        assert_ne!(
            engine.window().engine_revision,
            MockEngine::new().window().engine_revision
        );
    }
}
