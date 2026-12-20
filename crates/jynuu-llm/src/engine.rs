use crate::types::{
    ChatReply, ChatRequest, ChatStats, CountError, EngineInfo, MeasuredRequest, Measurement,
    PreparedRequest, StreamChunk, WindowInfo,
};
use async_trait::async_trait;
use jynuu_core::Result;
use tokio_util::sync::CancellationToken;

/// A sink for streamed chunks. Synchronous on purpose: the engine parses a
/// byte stream and the transport decides whether a chunk becomes a `token` or
/// a `reasoning` event.
pub type ChunkSink<'a> = &'a (dyn Fn(StreamChunk) + Send + Sync);

#[async_trait]
pub trait InferenceEngine: Send + Sync {
    fn name(&self) -> &'static str;
    fn info(&self) -> EngineInfo;

    /// The fitted window and engine revision this engine will run calls in.
    fn window(&self) -> WindowInfo {
        self.info().window
    }

    /// Build the immutable outgoing payload once. A real engine puts the exact
    /// request body here; the default keeps the request for test engines.
    fn prepare(&self, request: ChatRequest, stream: bool) -> PreparedRequest {
        PreparedRequest::new(
            request,
            stream,
            serde_json::Value::Null,
            self.window().engine_revision,
        )
    }

    /// Count the prepared input. An engine without an exact counter or proven
    /// bound refuses instead of guessing.
    async fn measure(
        &self,
        prepared: &PreparedRequest,
    ) -> std::result::Result<Measurement, CountError> {
        let _ = prepared;
        Err(CountError::Unsupported {
            engine_revision: self.window().engine_revision,
        })
    }

    /// Run an admitted, already-measured request.
    async fn chat_measured(&self, measured: MeasuredRequest) -> Result<ChatReply> {
        let (prepared, _) = measured.into_parts();
        self.chat(prepared.into_request()).await
    }

    async fn chat_stream_measured(
        &self,
        measured: MeasuredRequest,
        sink: ChunkSink<'_>,
        cancel: &CancellationToken,
    ) -> Result<ChatStats> {
        let (prepared, _) = measured.into_parts();
        self.chat_stream(prepared.into_request(), sink, cancel).await
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatReply>;

    async fn chat_stream(
        &self,
        request: ChatRequest,
        sink: ChunkSink<'_>,
        cancel: &CancellationToken,
    ) -> Result<ChatStats>;

    async fn unload(&self) -> Result<()>;
}

/// Shared bookkeeping for a streamed call: token count and decode rate.
#[derive(Debug, Default)]
pub struct StreamClock {
    started: Option<std::time::Instant>,
    first_token: Option<std::time::Instant>,
    tokens: usize,
}

impl StreamClock {
    pub fn new() -> Self {
        Self { started: Some(std::time::Instant::now()), ..Self::default() }
    }

    pub fn token(&mut self) {
        let now = std::time::Instant::now();
        self.first_token.get_or_insert(now);
        self.tokens += 1;
    }

    pub fn finish(self) -> ChatStats {
        let now = std::time::Instant::now();
        let duration_ms = self
            .started
            .map(|started| now.duration_since(started).as_millis() as u64)
            .unwrap_or(0);
        let decode_tps = self.first_token.and_then(|first| {
            let seconds = now.duration_since(first).as_secs_f64();
            if seconds > 0.05 && self.tokens > 1 {
                Some((self.tokens - 1) as f64 / seconds)
            } else {
                None
            }
        });
        ChatStats { tokens: self.tokens, duration_ms, decode_tps, truncated: false }
    }
}
