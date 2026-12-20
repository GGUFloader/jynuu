//! A recording engine: every call the agent makes, as data.
//!
//! Latency on a machine without a GPU is `(calls x thinking tokens) / tokens
//! per second`, so the two numbers that matter are how many calls a turn makes
//! and how much each one thinks. Neither is visible from the outside: a turn
//! that takes nine minutes and a turn that takes one look identical until you
//! count. This wraps any engine and writes both down, which is what makes a
//! change to the turn's shape measurable instead of merely plausible.
//!
//! It delegates, so what it records is what the real engine was asked.

use crate::engine::{ChunkSink, InferenceEngine};
use crate::types::{
    ChatReply, ChatRequest, ChatStats, CountError, EngineInfo, MeasuredRequest, Measurement,
    PreparedRequest, StreamChunk,
};
use async_trait::async_trait;
use jynuu_core::Result;
use serde::Serialize;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio_util::sync::CancellationToken;

/// One model call, as the agent made it.
#[derive(Debug, Clone, Serialize)]
pub struct CallRecord {
    pub purpose: String,
    pub effort: String,
    pub max_tokens: usize,
    /// `None` means the engine's own default, which is unrestricted.
    pub thinking_budget: Option<usize>,
    /// Whether generation was constrained to a schema.
    pub constrained: bool,
    /// Whether this purpose had to be constrained - `Purpose::emits_structure`.
    /// Kept as its own field so the audit does not have to re-parse `purpose`
    /// and guess, and so a violation reads as a fact about the call rather than
    /// an inference about a string.
    pub structured: bool,
    pub streamed: bool,
    pub wall_ms: u64,
    /// The prompt this call sent, in characters.
    ///
    /// Characters rather than tokens on purpose: `llama-server` reports the
    /// completion's usage and nothing about the prompt, and estimating tokens
    /// from characters would be a number with a guess in it. A prompt that grew
    /// by a third shows up here as a third more characters, which is what a
    /// regression check needs to see.
    pub prompt_chars: usize,
    pub input_tokens: Option<usize>,
    pub count_method: Option<String>,
    pub completion_tokens: usize,
    pub reasoning_chars: usize,
    pub output_chars: usize,
    /// A call that spent its budget thinking and returned nothing. This is the
    /// shape of bug that has no other symptom: the turn is slower and a note
    /// or a repaired step is simply absent.
    pub empty_output: bool,
}

impl CallRecord {
    fn of(request: &ChatRequest, streamed: bool) -> Self {
        Self {
            purpose: serde_json::to_value(request.purpose)
                .ok()
                .and_then(|v| v.as_str().map(str::to_string))
                .unwrap_or_else(|| format!("{:?}", request.purpose)),
            effort: request.reasoning_effort.as_str().to_string(),
            max_tokens: request.max_tokens,
            thinking_budget: request.thinking_budget,
            constrained: request.json_schema.is_some(),
            structured: request.purpose.emits_structure(),
            streamed,
            wall_ms: 0,
            prompt_chars: request
                .messages
                .iter()
                .map(|message| message.content.chars().count())
                .sum(),
            input_tokens: None,
            count_method: None,
            completion_tokens: 0,
            reasoning_chars: 0,
            output_chars: 0,
            empty_output: false,
        }
    }
}

pub struct RecordingEngine {
    inner: Arc<dyn InferenceEngine>,
    calls: Mutex<Vec<CallRecord>>,
}

impl RecordingEngine {
    pub fn new(inner: Arc<dyn InferenceEngine>) -> Self {
        Self { inner, calls: Mutex::new(Vec::new()) }
    }

    pub fn calls(&self) -> Vec<CallRecord> {
        self.calls.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    pub fn clear(&self) {
        self.calls.lock().unwrap_or_else(|p| p.into_inner()).clear();
    }

    /// Every call that had to carry a schema and did not.
    ///
    /// This is the audit Phase 3 of the deployment plan asks for, and it is a
    /// list rather than a panic: a missing schema is a defect in the caller, not
    /// a reason to lose the turn the user is waiting for. The eval harness and
    /// the tests fail on a non-empty list; production only records it.
    pub fn unconstrained(&self) -> Vec<CallRecord> {
        self.calls
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .filter(|call| call.structured && !call.constrained)
            .cloned()
            .collect()
    }

    fn push(&self, record: CallRecord) {
        self.calls.lock().unwrap_or_else(|p| p.into_inner()).push(record);
    }
}

#[async_trait]
impl InferenceEngine for RecordingEngine {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn info(&self) -> EngineInfo {
        self.inner.info()
    }

    fn prepare(&self, request: ChatRequest, stream: bool) -> PreparedRequest {
        self.inner.prepare(request, stream)
    }

    async fn measure(
        &self,
        prepared: &PreparedRequest,
    ) -> std::result::Result<Measurement, CountError> {
        self.inner.measure(prepared).await
    }

    async fn chat_measured(&self, measured: MeasuredRequest) -> Result<ChatReply> {
        let mut record = CallRecord::of(measured.prepared().request(), false);
        record.input_tokens = Some(measured.measurement().tokens);
        record.count_method = Some(measured.measurement().method.as_str().to_string());
        let started = Instant::now();
        let reply = self.inner.chat_measured(measured).await?;
        record.wall_ms = started.elapsed().as_millis() as u64;
        record.completion_tokens = reply.stats.tokens;
        record.reasoning_chars = reply.reasoning.chars().count();
        record.output_chars = reply.text.chars().count();
        record.empty_output = reply.text.trim().is_empty();
        self.push(record);
        Ok(reply)
    }

    async fn chat_stream_measured(
        &self,
        measured: MeasuredRequest,
        sink: ChunkSink<'_>,
        cancel: &CancellationToken,
    ) -> Result<ChatStats> {
        let mut record = CallRecord::of(measured.prepared().request(), true);
        record.input_tokens = Some(measured.measurement().tokens);
        record.count_method = Some(measured.measurement().method.as_str().to_string());
        let seen = Arc::new(Mutex::new((0usize, 0usize)));
        let tally = Arc::clone(&seen);
        let forward: &(dyn Fn(StreamChunk) + Send + Sync) = &move |chunk: StreamChunk| {
            {
                let mut counts = tally.lock().unwrap_or_else(|p| p.into_inner());
                match &chunk {
                    StreamChunk::Reasoning(text) => counts.0 += text.chars().count(),
                    StreamChunk::Token(text) => counts.1 += text.chars().count(),
                }
            }
            sink(chunk);
        };

        let started = Instant::now();
        let stats = self.inner.chat_stream_measured(measured, forward, cancel).await?;
        record.wall_ms = started.elapsed().as_millis() as u64;
        record.completion_tokens = stats.tokens;
        let (reasoning, output) = *seen.lock().unwrap_or_else(|p| p.into_inner());
        record.reasoning_chars = reasoning;
        record.output_chars = output;
        record.empty_output = output == 0;
        self.push(record);
        Ok(stats)
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatReply> {
        let mut record = CallRecord::of(&request, false);
        let started = Instant::now();
        let reply = self.inner.chat(request).await?;
        record.wall_ms = started.elapsed().as_millis() as u64;
        record.completion_tokens = reply.stats.tokens;
        record.reasoning_chars = reply.reasoning.chars().count();
        record.output_chars = reply.text.chars().count();
        record.empty_output = reply.text.trim().is_empty();
        self.push(record);
        Ok(reply)
    }

    async fn chat_stream(
        &self,
        request: ChatRequest,
        sink: ChunkSink<'_>,
        cancel: &CancellationToken,
    ) -> Result<ChatStats> {
        let mut record = CallRecord::of(&request, true);
        let seen = Arc::new(Mutex::new((0usize, 0usize)));
        let tally = Arc::clone(&seen);
        let forward: &(dyn Fn(StreamChunk) + Send + Sync) = &move |chunk: StreamChunk| {
            {
                let mut counts = tally.lock().unwrap_or_else(|p| p.into_inner());
                match &chunk {
                    StreamChunk::Reasoning(text) => counts.0 += text.chars().count(),
                    StreamChunk::Token(text) => counts.1 += text.chars().count(),
                }
            }
            sink(chunk);
        };

        let started = Instant::now();
        let stats = self.inner.chat_stream(request, forward, cancel).await?;
        record.wall_ms = started.elapsed().as_millis() as u64;
        record.completion_tokens = stats.tokens;
        let (reasoning, output) = *seen.lock().unwrap_or_else(|p| p.into_inner());
        record.reasoning_chars = reasoning;
        record.output_chars = output;
        record.empty_output = output == 0;
        self.push(record);
        Ok(stats)
    }

    async fn unload(&self) -> Result<()> {
        self.inner.unload().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock::MockEngine;
    use crate::types::{ChatMessage, Purpose};

    /// The recorder has to see the request as the agent built it, or the
    /// numbers it produces describe a turn that never happened.
    #[tokio::test]
    async fn a_recorded_call_carries_the_request_it_was_given() {
        let recorder = RecordingEngine::new(Arc::new(MockEngine::new()));
        let request = ChatRequest::new(Purpose::Note, vec![ChatMessage::user("hi")])
            .with_max_tokens(44)
            .with_thinking_budget(0)
            .with_json_schema(serde_json::json!({"type": "object"}));
        recorder.chat(request).await.expect("the mock answers");

        let calls = recorder.calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].purpose, "note");
        assert_eq!(calls[0].max_tokens, 44);
        assert_eq!(calls[0].thinking_budget, Some(0));
        assert!(calls[0].constrained);
        assert!(!calls[0].streamed);
    }

    #[tokio::test]
    async fn a_measured_call_records_its_input_count_and_method() {
        let recorder = RecordingEngine::new(Arc::new(MockEngine::new()));
        let request =
            ChatRequest::new(Purpose::Chat, vec![ChatMessage::user("measure this prompt")]);
        let prepared = recorder.prepare(request, false);
        let measurement = recorder.measure(&prepared).await.expect("the mock counts");
        let measured =
            MeasuredRequest::new(prepared, measurement).expect("the revision matches");
        recorder.chat_measured(measured).await.expect("the mock answers");
        let calls = recorder.calls();
        assert_eq!(calls.len(), 1);
        assert!(calls[0].input_tokens.unwrap_or(0) > 0);
        assert_eq!(calls[0].count_method.as_deref(), Some("mock"));
    }

    /// A streamed call must be counted too, and its reasoning kept apart from
    /// its answer - the two are the whole point of the measurement.
    #[tokio::test]
    async fn a_streamed_call_separates_reasoning_from_output() {
        let recorder = RecordingEngine::new(Arc::new(MockEngine::new()));
        let request = ChatRequest::new(Purpose::Plan, vec![ChatMessage::user("plan this")]);
        let sink: &(dyn Fn(StreamChunk) + Send + Sync) = &|_| {};
        recorder
            .chat_stream(request, sink, &CancellationToken::new())
            .await
            .expect("the mock streams");

        let calls = recorder.calls();
        assert_eq!(calls.len(), 1);
        assert!(calls[0].streamed);
        assert!(calls[0].reasoning_chars > 0, "the mock reasons on a plan");
        assert!(calls[0].output_chars > 0);
    }

    /// An empty reply is the failure this exists to catch, so it is recorded
    /// rather than inferred later from a missing note.
    #[tokio::test]
    async fn an_empty_reply_is_recorded_as_empty() {
        struct Silent;
        #[async_trait]
        impl InferenceEngine for Silent {
            fn name(&self) -> &'static str {
                "silent"
            }
            fn info(&self) -> EngineInfo {
                MockEngine::new().info()
            }
            async fn chat(&self, _request: ChatRequest) -> Result<ChatReply> {
                Ok(ChatReply {
                    text: "   ".into(),
                    reasoning: "a long deliberation that used the whole budget".into(),
                    stats: ChatStats::default(),
                })
            }
            async fn chat_stream(
                &self,
                _request: ChatRequest,
                _sink: ChunkSink<'_>,
                _cancel: &CancellationToken,
            ) -> Result<ChatStats> {
                Ok(ChatStats::default())
            }
            async fn unload(&self) -> Result<()> {
                Ok(())
            }
        }

        let recorder = RecordingEngine::new(Arc::new(Silent));
        let request = ChatRequest::new(Purpose::Note, vec![ChatMessage::user("hi")]);
        recorder.chat(request).await.expect("silent answers");

        let calls = recorder.calls();
        assert!(calls[0].empty_output, "a blank reply is recorded as empty");
        assert!(calls[0].reasoning_chars > 0);
    }

    /// The Phase 3 audit, at the one place that sees every call: a call whose
    /// reply is machine-read structure and which was not constrained is a
    /// finding, and a prose call is not.
    #[tokio::test]
    async fn an_unconstrained_structured_call_is_reported() {
        let recorder = RecordingEngine::new(Arc::new(MockEngine::new()));
        // A plan asked for in prose, which is the defect this looks for.
        recorder
            .chat(ChatRequest::new(Purpose::Plan, vec![ChatMessage::user("plan this")]))
            .await
            .expect("the mock answers");
        // The same purpose, constrained: not a finding.
        recorder
            .chat(
                ChatRequest::new(Purpose::Plan, vec![ChatMessage::user("plan this")])
                    .with_json_schema(serde_json::json!({"type": "object"})),
            )
            .await
            .expect("the mock answers");
        // A draft: prose by design, so it is never a finding.
        recorder
            .chat(ChatRequest::new(Purpose::Draft, vec![ChatMessage::user("write it")]))
            .await
            .expect("the mock answers");

        let unconstrained = recorder.unconstrained();
        assert_eq!(unconstrained.len(), 1, "one of the three is a defect");
        assert_eq!(unconstrained[0].purpose, "plan");
        assert!(unconstrained[0].structured);
        assert!(!unconstrained[0].constrained);
    }
}
