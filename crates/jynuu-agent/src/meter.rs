//! What one turn is allowed to spend.
//!
//! On a CPU-bound model the unit of cost is not the step, it is the model call.
//! From `config.rs`: a plan is 4,096 tokens and a file draft 6,000, at 5-8.4
//! tok/s - so one plan call is ten minutes of a quiet machine, and a step note
//! is forty-four tokens, which is nothing. Counting steps therefore measures the
//! wrong thing: a turn of twenty free tool calls looks expensive and a turn of
//! four plan calls looks cheap, while the second is the one that ran all
//! afternoon.
//!
//! Two ceilings, both about time rather than effort:
//!
//! * a **call ceiling**, because every call is minutes;
//! * a **wall-clock ceiling**, because a call can stall.
//!
//! A turn that reaches either stops, reports per task, and leaves the run
//! resumable. It never claims the rest is done, and it never spends the last
//! call on work when the answer still needs one - `work_room` keeps that call
//! back, because a run that cannot say what it did is worth less than one that
//! did less and said so.
//!
//! Counting is done by `MeteredEngine`, a decorator around the real engine, so
//! the count is exact: it includes the retries inside a plan call, which no
//! amount of counting at the call site would see.

use crate::context::budget::{admit, envelope, Admission, Envelope};
use crate::context::compress::{at_pressure, compress_messages, Compression, Policy};
use crate::task::{TaskBudget, TaskSpend};
use jynuu_core::{LoaderError, Result};
use jynuu_llm::{
    classify_failure, CallFailure, ChatReply, ChatRequest, ChatStats, ChunkSink, CountError,
    EngineInfo, InferenceEngine, MeasuredRequest, Measurement, PreparedRequest, Purpose,
    StreamChunk, WindowInfo,
};
use jynuu_protocol::{ContextLayer, ContextUsage};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

/// Where the latest admitted measurement is announced. The turn's transport
/// publishes a `ContextUsage` event; tests collect the numbers directly.
pub type UsageSink = Arc<dyn Fn(ContextUsage) + Send + Sync>;

/// Where the message indices hidden by the last compression pass are
/// announced. The read ledger keeps the page text for these and restores it
/// in a working-file block so the model still sees the file verbatim.
pub type HiddenSink = Arc<dyn Fn(Vec<usize>) + Send + Sync>;

/// The layer breakdown of one measured request, from the message roles the
/// compressor classifies: system, pinned first user message, the current
/// request (the evidence page for an answer call) and optional history.
fn layers_for(request: &ChatRequest) -> Vec<ContextLayer> {
    use crate::context::compress::estimate_tokens;
    let mut system = 0usize;
    let mut pinned = 0usize;
    let mut request_tokens = 0usize;
    let mut history = 0usize;
    let first_user = request.messages.iter().position(|message| message.role == "user");
    let last = request.messages.len().saturating_sub(1);
    let current_turn_start = request
        .messages
        .iter()
        .rposition(|message| message.role == "assistant")
        .map(|index| index + 1)
        .unwrap_or(0);
    for (index, message) in request.messages.iter().enumerate() {
        let tokens = estimate_tokens(&message.content);
        if message.role == "system" {
            system += tokens;
        } else if index == last
            || (index >= current_turn_start && message.role == "user")
        {
            request_tokens += tokens;
        } else if Some(index) == first_user {
            pinned += tokens;
        } else {
            history += tokens;
        }
    }
    let mut layers = Vec::new();
    let request_label = if request.purpose == Purpose::Answer { "evidence" } else { "request" };
    for (name, tokens) in [
        ("system", system),
        ("pinned", pinned),
        (request_label, request_tokens),
        ("history", history),
    ] {
        if tokens > 0 {
            layers.push(ContextLayer { name: name.to_string(), tokens });
        }
    }
    layers
}

/// Why a turn may not make another call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spent {
    /// The call ceiling was reached.
    Calls(usize),
    /// The wall-clock ceiling was reached.
    Wall(Duration),
}

impl Spent {
    /// The sentence the report and the notice both use.
    pub fn describe(&self) -> String {
        match self {
            Self::Calls(ceiling) => format!("the turn's ceiling of {ceiling} model calls"),
            Self::Wall(ceiling) => format!(
                "the turn's {} minute wall-clock ceiling",
                ceiling.as_secs().div_ceil(60)
            ),
        }
    }
}

/// The wall clock a retry must still have room in.
#[derive(Debug, Clone, Copy)]
pub struct RetryClock {
    pub elapsed: Duration,
    pub ceiling: Duration,
}

impl RetryClock {
    pub fn from_meter(meter: &Meter) -> Self {
        Self {
            elapsed: meter.elapsed(),
            ceiling: meter.ceiling_time(),
        }
    }

    pub fn expired(&self) -> bool {
        self.ceiling.is_zero() || self.elapsed >= self.ceiling
    }
}

/// The task-level budget a retry must respect, when the caller has one.
#[derive(Debug, Clone)]
pub struct RetryTaskBudget {
    pub budget: TaskBudget,
    pub spend: TaskSpend,
}

impl RetryTaskBudget {
    pub fn exhausted(&self) -> bool {
        self.budget.exhausted(&self.spend).is_some()
    }
}

/// Whether a failed call may be rebuilt smaller and submitted once more.
///
/// The rule is deliberately narrow: only a positively classified
/// `InputContextExceeded`, only before any streamed content reached the
/// caller, only for the first failed attempt of one logical call, and only
/// when the clock, task budget and call meter all still have room. An
/// output-length finish, a transport failure, an allocation failure, a
/// cancellation or malformed output is never retried here.
pub fn retry_allowed(
    error: &LoaderError,
    emitted_content: bool,
    attempts: usize,
    meter: &Meter,
    task_budget: Option<&RetryTaskBudget>,
    clock: &RetryClock,
) -> bool {
    if classify_failure(error) != CallFailure::InputContextExceeded {
        return false;
    }
    if emitted_content || attempts >= 2 {
        return false;
    }
    if clock.expired() {
        return false;
    }
    if let Some(task) = task_budget {
        if task.exhausted() {
            return false;
        }
    }
    // The retry is another dispatched call, so a slot must remain. Callers
    // also check the answer reserve before resubmitting a work call; a last
    // reserved answer call has no slot left and fails here.
    meter.remaining() > 0
}

/// A turn's budget. Cloning shares the count, because the engine holds one and
/// the agent holds one.
#[derive(Clone)]
pub struct Meter {
    calls: Arc<AtomicUsize>,
    started: Instant,
    calls_ceiling: usize,
    wall_ceiling: Duration,
}

impl Meter {
    pub fn new(calls_ceiling: usize, wall_ceiling: Duration) -> Self {
        Self {
            calls: Arc::new(AtomicUsize::new(0)),
            started: Instant::now(),
            calls_ceiling: calls_ceiling.max(1),
            wall_ceiling,
        }
    }

    /// The ceilings from `config`, which the environment may override: a
    /// benchmark that wants a four-hour run and a laptop that does not should
    /// not need two builds.
    pub fn from_config() -> Self {
        let (calls, wall) = jynuu_core::config::turn_ceilings();
        Self::new(calls, wall)
    }

    pub fn calls(&self) -> usize {
        self.calls.load(Ordering::Relaxed)
    }

    pub fn ceiling(&self) -> usize {
        self.calls_ceiling
    }

    /// Whether this turn has a finite call ceiling. The default turn does not:
    /// `MAX_MODEL_CALLS_PER_TURN` is `usize::MAX`, so the meter never stops a
    /// turn for running out of calls, only when an explicit cap was set.
    pub fn has_call_ceiling(&self) -> bool {
        self.calls_ceiling != usize::MAX
    }

    /// Calls left for work when a ceiling exists. `None` means the turn is
    /// unbounded, so the observation must not print a "calls left" count.
    pub fn work_room_opt(&self) -> Option<usize> {
        if self.has_call_ceiling() {
            Some(self.work_room())
        } else {
            None
        }
    }

    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    /// The wall-clock ceiling, so a caller that only wants to change the call
    /// count does not have to know what the time bound was.
    pub fn ceiling_time(&self) -> Duration {
        self.wall_ceiling
    }

    /// Count one call. Called by `MeteredEngine` and nowhere else.
    pub fn note_call(&self) {
        self.calls.fetch_add(1, Ordering::Relaxed);
    }

    /// How many calls are left, including the one the answer needs.
    pub fn remaining(&self) -> usize {
        self.calls_ceiling.saturating_sub(self.calls())
    }

    /// Calls left for *work*: one is always kept back for the answer.
    ///
    /// A turn that spends its last call drafting a file has nothing left to
    /// report with, and reports an apology instead of the work it did.
    pub fn work_room(&self) -> usize {
        self.remaining().saturating_sub(1)
    }

    /// Why the turn must stop, if it must.
    pub fn exhausted(&self) -> Option<Spent> {
        if self.elapsed() >= self.wall_ceiling {
            return Some(Spent::Wall(self.wall_ceiling));
        }
        if self.remaining() == 0 {
            return Some(Spent::Calls(self.calls_ceiling));
        }
        None
    }

    /// Why the turn may not do more *work*, if it may not.
    pub fn out_of_room(&self) -> Option<Spent> {
        if self.elapsed() >= self.wall_ceiling {
            return Some(Spent::Wall(self.wall_ceiling));
        }
        if self.work_room() == 0 {
            return Some(Spent::Calls(self.calls_ceiling));
        }
        None
    }
}

/// The engine, counting what it costs.
///
/// It never refuses a call. A refusal here would arrive as an error inside a
/// retry ladder that does not know what it means, and the turn would fail
/// instead of stopping - so the meter counts, and the agent decides.
pub struct MeteredEngine {
    inner: Arc<dyn InferenceEngine>,
    meter: Meter,
}

impl MeteredEngine {
    pub fn new(inner: Arc<dyn InferenceEngine>, meter: Meter) -> Self {
        Self { inner, meter }
    }
}

#[async_trait::async_trait]
impl InferenceEngine for MeteredEngine {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn info(&self) -> EngineInfo {
        self.inner.info()
    }

    fn window(&self) -> WindowInfo {
        self.inner.window()
    }

    fn prepare(&self, request: ChatRequest, stream: bool) -> PreparedRequest {
        self.inner.prepare(request, stream)
    }

    async fn measure(
        &self,
        prepared: &PreparedRequest,
    ) -> std::result::Result<Measurement, CountError> {
        // Counting is outside the decoded-call meter. Only a dispatched call
        // pays for a call slot.
        self.inner.measure(prepared).await
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatReply> {
        self.meter.note_call();
        self.inner.chat(request).await
    }

    async fn chat_measured(&self, measured: MeasuredRequest) -> Result<ChatReply> {
        self.meter.note_call();
        self.inner.chat_measured(measured).await
    }

    async fn chat_stream(
        &self,
        request: ChatRequest,
        sink: ChunkSink<'_>,
        cancel: &CancellationToken,
    ) -> Result<ChatStats> {
        self.meter.note_call();
        self.inner.chat_stream(request, sink, cancel).await
    }

    async fn chat_stream_measured(
        &self,
        measured: MeasuredRequest,
        sink: ChunkSink<'_>,
        cancel: &CancellationToken,
    ) -> Result<ChatStats> {
        self.meter.note_call();
        self.inner.chat_stream_measured(measured, sink, cancel).await
    }

    async fn unload(&self) -> Result<()> {
        self.inner.unload().await
    }
}

/// The final gate around every model call of a turn.
///
/// It prepares the outgoing payload once, measures that exact payload, checks
/// the engine revision, and admits the call only when the measured input fits
/// the fitted window after generation and the safety margin. A refusal happens
/// before the metered engine is called, so it sends no inference request and
/// spends no call slot.
///
/// It also owns the one-shot overflow recovery: if the engine rejects an
/// admitted call with a typed `InputContextExceeded` before any streamed
/// content, the same immutable request snapshot is rebuilt smaller, measured
/// again, required to be strictly smaller, and submitted once more. Both
/// dispatched attempts are counted by the metered engine underneath.
pub struct AdmittingEngine {
    inner: Arc<dyn InferenceEngine>,
    retry: Option<RetryGate>,
    usage: Arc<std::sync::Mutex<Option<ContextUsage>>>,
    usage_sink: Option<UsageSink>,
    hidden_sink: Option<HiddenSink>,
}

struct RetryGate {
    meter: Meter,
    task_budget: Option<RetryTaskBudget>,
}

impl AdmittingEngine {
    pub fn new(inner: Arc<dyn InferenceEngine>) -> Self {
        Self {
            inner,
            retry: None,
            usage: Arc::new(std::sync::Mutex::new(None)),
            usage_sink: None,
            hidden_sink: None,
        }
    }

    /// An admitting gate that may grant one smaller retry when the turn's
    /// meter and optional task budget still have room.
    pub fn with_retry(
        inner: Arc<dyn InferenceEngine>,
        meter: Meter,
        task_budget: Option<RetryTaskBudget>,
    ) -> Self {
        Self {
            inner,
            retry: Some(RetryGate { meter, task_budget }),
            usage: Arc::new(std::sync::Mutex::new(None)),
            usage_sink: None,
            hidden_sink: None,
        }
    }

    /// Publish the message indices the last compression pass hid.
    pub fn with_hidden_sink(mut self, sink: HiddenSink) -> Self {
        self.hidden_sink = Some(sink);
        self
    }

    fn publish_hidden(&self, hidden: &[usize]) {
        if let Some(sink) = &self.hidden_sink {
            sink(hidden.to_vec());
        }
    }

    /// Publish every admitted measurement through `sink` (the turn's transport)
    /// and keep the latest one on the gate for diagnostics.
    pub fn with_usage_sink(mut self, sink: UsageSink) -> Self {
        self.usage_sink = Some(sink);
        self
    }

    /// The latest measurement this gate admitted, if any.
    pub fn latest_usage(&self) -> Option<ContextUsage> {
        self.usage.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).clone()
    }

    #[allow(clippy::too_many_arguments)]
    fn publish_usage(
        &self,
        request: &ChatRequest,
        measured: &MeasuredRequest,
        window: &WindowInfo,
        limits: &Envelope,
        compression: Option<&Compression>,
        recovered: bool,
        reason: String,
    ) {
        let input = measured.measurement().tokens;
        let usage = ContextUsage {
            engine_revision: window.engine_revision,
            window: window.per_sequence,
            input,
            generation_reserved: request.max_tokens,
            margin: limits.margin,
            target: limits.target,
            headroom: limits.max_input.saturating_sub(input),
            tokens_by_layer: layers_for(request),
            count_method: measured.measurement().method.as_str().to_string(),
            checkpoint_revision: 0,
            recovered,
            reason: match compression {
                Some(stats) => format!(
                    "{reason} (kept recent {}, folded {}, dropped {})",
                    stats.kept_recent, stats.folded, stats.dropped
                ),
                None => reason,
            },
            stale: false,
            pending: None,
        };
        *self.usage.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(usage.clone());
        if let Some(sink) = &self.usage_sink {
            sink(usage);
        }
    }

    fn has_retry_slot(&self, purpose: Purpose) -> bool {
        let Some(gate) = self.retry.as_ref() else {
            return false;
        };
        if purpose == Purpose::Answer {
            gate.meter.remaining() > 0
        } else {
            // A work retry must leave the last call for the answer.
            gate.meter.work_room() > 0
        }
    }

    fn can_retry(
        &self,
        request: &ChatRequest,
        error: &LoaderError,
        emitted_content: bool,
        attempts: usize,
    ) -> bool {
        let Some(gate) = self.retry.as_ref() else {
            return false;
        };
        if request.cancel.is_cancelled() {
            return false;
        }
        if !self.has_retry_slot(request.purpose) {
            return false;
        }
        let clock = RetryClock::from_meter(&gate.meter);
        retry_allowed(
            error,
            emitted_content,
            attempts,
            &gate.meter,
            gate.task_budget.as_ref(),
            &clock,
        )
    }

    async fn measure_and_admit(
        &self,
        request: ChatRequest,
        stream: bool,
    ) -> Result<MeasuredRequest> {
        let window = self.inner.window();
        let generation = request.max_tokens;
        let limits = envelope(window.clone(), generation, usize::MAX).map_err(|_| {
            LoaderError::InputContextExceeded(format!(
                "context admission refused before inference: the {}-token window has no input \
                 room after {generation} generation tokens and the safety margin; no request was \
                 sent",
                window.per_sequence
            ))
        })?;
        let measured = self.measure_request(request.clone(), stream, &window).await?;
        let policy = Policy::for_input(limits.max_input);
        let tokens = measured.measurement().tokens;
        let fits = admit(measured.measurement(), &limits) == Admission::Fits;
        // Below the pressure line a call that fits is left byte-for-byte alone,
        // so the engine's prefix cache is not broken for no reason. At or over
        // the pressure line - or over the hard ceiling - optional context is
        // compressed deterministically and re-measured with the same counter.
        if fits && !at_pressure(tokens, limits.max_input, &policy) {
            self.publish_hidden(&[]);
            self.publish_usage(
                &request,
                &measured,
                &window,
                &limits,
                None,
                false,
                "within target".to_string(),
            );
            return Ok(measured);
        }
        let (messages, stats) = match compress_messages(&request.messages, limits.max_input, &policy)
        {
            Ok(compressed) => compressed,
            Err(error) => {
                return Err(LoaderError::InputContextExceeded(format!(
                    "context admission refused before inference: {error}; no request was sent"
                )))
            }
        };
        self.publish_hidden(&stats.hidden);
        if stats.dropped + stats.folded > 0 {
            let mut compacted = request.clone();
            compacted.messages = messages;
            let measured = self.measure_request(compacted.clone(), stream, &window).await?;
            if admit(measured.measurement(), &limits) == Admission::Fits {
                tracing::info!(
                    before_tokens = stats.before_tokens,
                    after_tokens = stats.after_tokens,
                    dropped = stats.dropped,
                    folded = stats.folded,
                    "context compressed before inference"
                );
                self.publish_usage(
                    &compacted,
                    &measured,
                    &window,
                    &limits,
                    Some(&stats),
                    false,
                    "compressed before inference".to_string(),
                );
                return Ok(measured);
            }
            return Err(LoaderError::InputContextExceeded(format!(
                "context admission refused before inference: compression reduced the input from \
                 {} to {} tokens, still over the {}-token input ceiling (window {}, generation {}, \
                 margin {}); no request was sent",
                stats.before_tokens,
                measured.measurement().tokens,
                limits.max_input,
                window.per_sequence,
                generation,
                limits.margin
            )));
        }
        if fits {
            self.publish_usage(
                &request,
                &measured,
                &window,
                &limits,
                Some(&stats),
                false,
                "at pressure; nothing optional to remove".to_string(),
            );
            return Ok(measured);
        }
        Err(LoaderError::InputContextExceeded(format!(
            "context admission refused before inference: the formatted input is {} tokens, over \
             the {}-token input ceiling (window {}, generation {}, margin {}); no request was sent",
            measured.measurement().tokens,
            limits.max_input,
            window.per_sequence,
            generation,
            limits.margin
        )))
    }

    /// Prepare, measure and revision-check one request. Shared by the first
    /// measurement and the re-measurement of a compressed request.
    async fn measure_request(
        &self,
        request: ChatRequest,
        stream: bool,
        window: &WindowInfo,
    ) -> Result<MeasuredRequest> {
        let prepared = self.inner.prepare(request, stream);
        if prepared.engine_revision() != window.engine_revision {
            return Err(LoaderError::InputContextExceeded(format!(
                "context admission invalidated: the engine changed from revision {} to {} while \
                 preparing the call; no request was sent",
                window.engine_revision,
                prepared.engine_revision()
            )));
        }
        let measurement = self.inner.measure(&prepared).await.map_err(|error| {
            LoaderError::InputContextExceeded(format!(
                "context admission refused before inference: {error}; no request was sent"
            ))
        })?;
        let measured = MeasuredRequest::new(prepared, measurement).map_err(|error| {
            LoaderError::InputContextExceeded(format!(
                "context admission invalidated: {error}; no request was sent"
            ))
        })?;
        let current = self.inner.window();
        if current.engine_revision != measured.prepared().engine_revision() {
            return Err(LoaderError::InputContextExceeded(format!(
                "context admission invalidated: the engine changed from revision {} to {} during \
                 measurement; no request was sent",
                measured.prepared().engine_revision(),
                current.engine_revision
            )));
        }
        Ok(measured)
    }

    /// Rebuild the same immutable request snapshot smaller after a typed
    /// context rejection: remove optional content, aim at most 75% of the
    /// previous measured input, remeasure and require strictly smaller input
    /// while keeping the same generation policy.
    async fn rebuild_smaller(
        &self,
        request: &ChatRequest,
        previous_tokens: usize,
        stream: bool,
    ) -> Result<MeasuredRequest> {
        let window = self.inner.window();
        let generation = request.max_tokens;
        let limits = envelope(window.clone(), generation, usize::MAX).map_err(|_| {
            LoaderError::InputContextExceeded(format!(
                "context recovery refused before the smaller retry: the {}-token window has no \
                 input room after {generation} generation tokens and the safety margin; previous \
                 input was {previous_tokens} tokens (engine revision {}); no retry was sent",
                window.per_sequence, window.engine_revision
            ))
        })?;
        let lowered = previous_tokens.saturating_mul(3) / 4;
        if lowered == 0 || lowered >= previous_tokens {
            return Err(LoaderError::InputContextExceeded(format!(
                "context recovery could not lower the input target below the previous measured \
                 input of {previous_tokens} tokens (target {lowered}, window {}, engine revision \
                 {}); no retry was sent",
                window.per_sequence, window.engine_revision
            )));
        }
        let target = lowered.min(limits.max_input);
        let policy = Policy::for_input(target);
        let (messages, stats) =
            compress_messages(&request.messages, target, &policy).map_err(|error| {
                LoaderError::InputContextExceeded(format!(
                    "mandatory context is too large for the smaller retry: {error}; previous \
                     input was {previous_tokens} tokens, target {target} (window {}, generation \
                     {generation}, margin {}, engine revision {}); no retry was sent",
                    window.per_sequence, limits.margin, window.engine_revision
                ))
            })?;
        if stats.dropped + stats.folded == 0 {
            return Err(LoaderError::InputContextExceeded(format!(
                "context recovery found no optional content to remove for a smaller retry; \
                 previous input was {previous_tokens} tokens, target {target} (window {}, engine \
                 revision {}); no retry was sent",
                window.per_sequence, window.engine_revision
            )));
        }
        let mut compacted = request.clone();
        compacted.messages = messages;
        let measured = self.measure_request(compacted.clone(), stream, &window).await?;
        let rebuilt_tokens = measured.measurement().tokens;
        if rebuilt_tokens >= previous_tokens {
            return Err(LoaderError::InputContextExceeded(format!(
                "the smaller rebuild did not measure strictly smaller (previous \
                 {previous_tokens} tokens, rebuilt {rebuilt_tokens} tokens, target {target}, \
                 window {}, engine revision {}); no retry was sent",
                window.per_sequence, window.engine_revision
            )));
        }
        if admit(measured.measurement(), &limits) != Admission::Fits {
            return Err(LoaderError::InputContextExceeded(format!(
                "the smaller rebuild is {rebuilt_tokens} tokens, still over the {}-token input \
                 ceiling (window {}, generation {generation}, margin {}, engine revision {}); no \
                 retry was sent",
                limits.max_input, window.per_sequence, limits.margin, window.engine_revision
            )));
        }
        tracing::info!(
            previous_tokens,
            rebuilt_tokens,
            target,
            dropped = stats.dropped,
            folded = stats.folded,
            "retrying once with a smaller rebuilt input after a context rejection"
        );
        self.publish_hidden(&stats.hidden);
        self.publish_usage(
            &compacted,
            &measured,
            &window,
            &limits,
            Some(&stats),
            true,
            "recovered after context rejection: rebuilt smaller".to_string(),
        );
        Ok(measured)
    }

    /// Explain why an input-context rejection was not retried, and keep the
    /// error typed as `InputContextExceeded`. Other failures pass through
    /// untouched: they are not prompt overflow.
    fn refused(
        &self,
        error: LoaderError,
        request: &ChatRequest,
        emitted_content: bool,
        attempts: usize,
    ) -> LoaderError {
        if classify_failure(&error) != CallFailure::InputContextExceeded {
            return error;
        }
        let reason = self.refusal_reason(request, emitted_content, attempts);
        match error {
            LoaderError::InputContextExceeded(detail) => LoaderError::InputContextExceeded(
                format!("{detail} (no smaller retry was permitted: {reason})"),
            ),
            other => other,
        }
    }

    fn refusal_reason(
        &self,
        request: &ChatRequest,
        emitted_content: bool,
        attempts: usize,
    ) -> &'static str {
        let Some(gate) = self.retry.as_ref() else {
            return "retry recovery is not enabled for this call";
        };
        if request.cancel.is_cancelled() {
            return "the call was cancelled";
        }
        if emitted_content {
            return "streamed output had already reached the client";
        }
        if attempts >= 2 {
            return "the one smaller retry was already used";
        }
        if request.purpose == Purpose::Answer {
            if gate.meter.remaining() == 0 {
                return "no model call remains, including the reserved answer call";
            }
        } else if gate.meter.work_room() == 0 {
            return "no spare work slot remains before the reserved answer call";
        }
        if RetryClock::from_meter(&gate.meter).expired() {
            return "the turn's wall-clock ceiling is spent";
        }
        if gate.task_budget.as_ref().is_some_and(|task| task.exhausted()) {
            return "the task budget is spent";
        }
        if gate.meter.remaining() == 0 {
            return "no model call remains";
        }
        "the retry conditions were not met"
    }

    fn second_failure(&self, second: LoaderError, previous_tokens: usize) -> LoaderError {
        match second {
            LoaderError::InputContextExceeded(detail) => {
                let window = self.inner.window();
                LoaderError::InputContextExceeded(format!(
                    "input context recovery failed: the one smaller retry was rejected too \
                     ({detail}); previous input was {previous_tokens} tokens (window requested \
                     {}, fitted {}, per sequence {}, engine revision {})",
                    window.requested,
                    window.fitted,
                    window.per_sequence,
                    window.engine_revision
                ))
            }
            other => other,
        }
    }
}

#[async_trait::async_trait]
impl InferenceEngine for AdmittingEngine {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn info(&self) -> EngineInfo {
        self.inner.info()
    }

    fn window(&self) -> WindowInfo {
        self.inner.window()
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatReply> {
        let measured = self.measure_and_admit(request.clone(), false).await?;
        let previous_tokens = measured.measurement().tokens;
        match self.inner.chat_measured(measured).await {
            Ok(reply) => Ok(reply),
            Err(error) => {
                if !self.can_retry(&request, &error, false, 1) {
                    return Err(self.refused(error, &request, false, 1));
                }
                let retry = self.rebuild_smaller(&request, previous_tokens, false).await?;
                match self.inner.chat_measured(retry).await {
                    Ok(reply) => Ok(reply),
                    Err(second) => Err(self.second_failure(second, previous_tokens)),
                }
            }
        }
    }

    async fn chat_stream(
        &self,
        request: ChatRequest,
        sink: ChunkSink<'_>,
        cancel: &CancellationToken,
    ) -> Result<ChatStats> {
        let measured = self.measure_and_admit(request.clone(), true).await?;
        let previous_tokens = measured.measurement().tokens;
        let emitted = AtomicBool::new(false);
        let first = {
            let guard = |chunk: StreamChunk| {
                emitted.store(true, Ordering::Relaxed);
                sink(chunk);
            };
            self.inner.chat_stream_measured(measured, &guard, cancel).await
        };
        match first {
            Ok(stats) => Ok(stats),
            Err(error) => {
                let was_emitted = emitted.load(Ordering::Relaxed);
                if !self.can_retry(&request, &error, was_emitted, 1) {
                    return Err(self.refused(error, &request, was_emitted, 1));
                }
                if cancel.is_cancelled() || request.cancel.is_cancelled() {
                    return Err(LoaderError::Cancelled);
                }
                let retry = self.rebuild_smaller(&request, previous_tokens, true).await?;
                let guard = |chunk: StreamChunk| {
                    emitted.store(true, Ordering::Relaxed);
                    sink(chunk);
                };
                match self.inner.chat_stream_measured(retry, &guard, cancel).await {
                    Ok(stats) => Ok(stats),
                    Err(second) => Err(self.second_failure(second, previous_tokens)),
                }
            }
        }
    }

    async fn unload(&self) -> Result<()> {
        self.inner.unload().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meter(calls: usize, secs: u64) -> Meter {
        Meter::new(calls, Duration::from_secs(secs))
    }

    #[test]
    fn the_last_call_is_kept_for_the_answer() {
        let meter = meter(3, 600);
        assert_eq!(meter.work_room(), 2, "three calls, one reserved");
        meter.note_call();
        meter.note_call();
        assert_eq!(meter.work_room(), 0);
        assert_eq!(meter.remaining(), 1);
        assert!(meter.exhausted().is_none(), "the answer still has its call");
        assert_eq!(meter.out_of_room(), Some(Spent::Calls(3)));
        meter.note_call();
        assert_eq!(meter.exhausted(), Some(Spent::Calls(3)));
    }

    /// The default turn is unbounded: no call ceiling and no wall clock, so a
    /// task that needs thirty tool calls is not stopped at fifteen.
    #[test]
    fn an_unbounded_meter_never_runs_out_of_calls_or_time() {
        let meter = Meter::new(usize::MAX, Duration::MAX);
        for _ in 0..100 {
            meter.note_call();
        }
        assert!(!meter.has_call_ceiling());
        assert_eq!(meter.work_room_opt(), None, "no count is shown when there is no ceiling");
        assert!(meter.exhausted().is_none());
        assert!(meter.out_of_room().is_none());
    }

    #[test]
    fn the_wall_clock_stops_a_turn_that_a_call_ceiling_would_not() {
        let meter = meter(100, 0);
        assert_eq!(meter.out_of_room(), Some(Spent::Wall(Duration::from_secs(0))));
        assert_eq!(meter.remaining(), 100, "no call was spent");
    }

    /// The sentence a reader gets. "Ceiling of 8 model calls" says why the turn
    /// stopped; "out of budget" would not.
    #[test]
    fn a_stop_explains_itself() {
        assert_eq!(Spent::Calls(8).describe(), "the turn's ceiling of 8 model calls");
        assert_eq!(
            Spent::Wall(Duration::from_secs(3_600)).describe(),
            "the turn's 60 minute wall-clock ceiling"
        );
    }

    #[test]
    fn cloning_the_meter_shares_the_count() {
        let meter = meter(4, 600);
        let copy = meter.clone();
        copy.note_call();
        assert_eq!(meter.calls(), 1, "the engine and the agent see one count");
    }

    #[tokio::test]
    async fn context_admission_count_only_does_not_decrement_meter() {
        use jynuu_llm::{ChatMessage, MockEngine, Purpose};
        let meter = meter(4, 600);
        let metered = MeteredEngine::new(Arc::new(MockEngine::new()), meter.clone());
        let request = ChatRequest::new(Purpose::Chat, vec![ChatMessage::user("hello")]);
        let prepared = metered.prepare(request, false);
        let measurement = metered
            .measure(&prepared)
            .await
            .expect("the mock counts its prompt");
        assert!(measurement.tokens > 0);
        assert_eq!(meter.calls(), 0, "counting spends no model call");
    }

    #[tokio::test]
    async fn context_admission_unsupported_count_sends_no_request() {
        use jynuu_llm::{ChatMessage, MockEngine, Purpose};
        struct NoCount {
            dispatched: Arc<AtomicUsize>,
            info: EngineInfo,
        }

        #[async_trait::async_trait]
        impl InferenceEngine for NoCount {
            fn name(&self) -> &'static str {
                "no-count"
            }

            fn info(&self) -> EngineInfo {
                self.info.clone()
            }

            async fn chat(&self, _request: ChatRequest) -> Result<ChatReply> {
                self.dispatched.fetch_add(1, Ordering::Relaxed);
                Ok(ChatReply::default())
            }

            async fn chat_stream(
                &self,
                _request: ChatRequest,
                _sink: ChunkSink<'_>,
                _cancel: &CancellationToken,
            ) -> Result<ChatStats> {
                self.dispatched.fetch_add(1, Ordering::Relaxed);
                Ok(ChatStats::default())
            }

            async fn unload(&self) -> Result<()> {
                Ok(())
            }
        }

        let dispatched = Arc::new(AtomicUsize::new(0));
        let engine = AdmittingEngine::new(Arc::new(NoCount {
            dispatched: dispatched.clone(),
            info: MockEngine::new().info(),
        }));
        let request = ChatRequest::new(Purpose::Chat, vec![ChatMessage::user("hello")]);
        let error = engine
            .chat(request)
            .await
            .expect_err("an unsupported count refuses the call");
        assert!(
            error.to_string().contains("exact input counting is unavailable"),
            "{error}"
        );
        let request = ChatRequest::new(Purpose::Chat, vec![ChatMessage::user("hello")]);
        let sink: &(dyn Fn(jynuu_llm::StreamChunk) + Send + Sync) = &|_| {};
        assert!(
            engine
                .chat_stream(request, sink, &CancellationToken::new())
                .await
                .is_err()
        );
        assert_eq!(dispatched.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn context_admission_measures_streaming_and_blocking_paths() {
        use jynuu_llm::{ChatMessage, MockEngine, Purpose};
        let meter = meter(4, 600);
        let metered: Arc<dyn InferenceEngine> =
            Arc::new(MeteredEngine::new(Arc::new(MockEngine::new()), meter.clone()));
        let engine = AdmittingEngine::new(metered);
        let reply = engine
            .chat(ChatRequest::new(
                Purpose::Chat,
                vec![ChatMessage::user("hello")],
            ))
            .await
            .expect("the blocking call is admitted");
        assert!(!reply.text.is_empty());
        let sink: &(dyn Fn(jynuu_llm::StreamChunk) + Send + Sync) = &|_| {};
        engine
            .chat_stream(
                ChatRequest::new(Purpose::Chat, vec![ChatMessage::user("hello")]),
                sink,
                &CancellationToken::new(),
            )
            .await
            .expect("the streamed call is admitted");
        assert_eq!(meter.calls(), 2, "both admitted calls spend one slot each");
    }

    /// A test engine that records the exact message list it was handed, so a
    /// test can prove what the gate actually dispatched.
    struct SpyEngine {
        inner: jynuu_llm::MockEngine,
        seen: Arc<std::sync::Mutex<Vec<Vec<jynuu_llm::ChatMessage>>>>,
    }

    #[async_trait::async_trait]
    impl InferenceEngine for SpyEngine {
        fn name(&self) -> &'static str {
            self.inner.name()
        }

        fn info(&self) -> EngineInfo {
            self.inner.info()
        }

        fn window(&self) -> jynuu_llm::WindowInfo {
            self.inner.window()
        }

        fn prepare(
            &self,
            request: ChatRequest,
            stream: bool,
        ) -> PreparedRequest {
            self.inner.prepare(request, stream)
        }

        async fn measure(
            &self,
            prepared: &PreparedRequest,
        ) -> std::result::Result<Measurement, CountError> {
            self.inner.measure(prepared).await
        }

        async fn chat(&self, request: ChatRequest) -> Result<ChatReply> {
            self.seen
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(request.messages.clone());
            self.inner.chat(request).await
        }

        async fn chat_stream(
            &self,
            request: ChatRequest,
            sink: ChunkSink<'_>,
            cancel: &CancellationToken,
        ) -> Result<ChatStats> {
            self.seen
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(request.messages.clone());
            self.inner.chat_stream(request, sink, cancel).await
        }

        async fn unload(&self) -> Result<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn context_admission_compresses_optional_history_at_pressure() {
        use jynuu_llm::{ChatMessage, MockEngine, Purpose};
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let spy = SpyEngine {
            inner: MockEngine::with_context(8_192),
            seen: seen.clone(),
        };
        let engine = AdmittingEngine::new(Arc::new(spy));

        let mut messages = vec![
            ChatMessage::system("system prompt"),
            ChatMessage::user("Never delete files. This is the original request."),
        ];
        for index in 0..10 {
            messages.push(ChatMessage::assistant(format!(
                "earlier exchange {index}: {}",
                "a".repeat(3_000)
            )));
        }
        messages.push(ChatMessage::user("Now do the task."));
        let original_len = messages.len();
        let request = ChatRequest::new(Purpose::Answer, messages).with_max_tokens(1_024);

        let reply = engine
            .chat(request)
            .await
            .expect("compression makes the call fit instead of refusing it");
        assert!(!reply.text.is_empty());

        let seen = seen.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        assert_eq!(seen.len(), 1, "exactly one admitted request was dispatched");
        let sent = &seen[0];
        assert_eq!(sent[0].role, "system", "the system prompt is never dropped");
        assert_eq!(sent.last().map(|m| m.content.as_str()), Some("Now do the task."));
        assert!(
            sent.iter().any(|m| m.content.contains("Never delete files")),
            "the pinned first request survives"
        );
        assert!(
            sent.iter().filter(|m| m.content.chars().count() > 1_000).count() < 10,
            "some older chatter was folded away to reach the target"
        );
        assert!(
            !sent.iter().any(|m| m.content.starts_with("earlier exchange 0:")),
            "the oldest message is folded first"
        );
        let _ = original_len;
        assert!(
            sent.iter().any(|m| m.content.contains("[compacted")),
            "the folded messages leave a bounded stub: {:?}",
            sent.iter().map(|m| &m.content[..m.content.len().min(40)]).collect::<Vec<_>>()
        );
    }

    #[tokio::test]
    async fn context_admission_refuses_when_mandatory_content_alone_is_too_large() {
        use jynuu_llm::{ChatMessage, MockEngine, Purpose};
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let spy = SpyEngine {
            inner: MockEngine::with_context(8_192),
            seen: seen.clone(),
        };
        let engine = AdmittingEngine::new(Arc::new(spy));
        let messages = vec![
            ChatMessage::system("s".repeat(30_000)),
            ChatMessage::user("r".repeat(30_000)),
        ];
        let request = ChatRequest::new(Purpose::Answer, messages).with_max_tokens(1_024);
        let error = engine
            .chat(request)
            .await
            .expect_err("mandatory content that cannot fit must stop");
        assert!(error.to_string().contains("mandatory context"), "{error}");
        assert_eq!(
            seen.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).len(),
            0,
            "no request is sent when mandatory context cannot fit"
        );
    }

    #[tokio::test]
    async fn context_admission_leaves_a_small_call_untouched() {
        use jynuu_llm::{ChatMessage, MockEngine, Purpose};
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let spy = SpyEngine {
            inner: MockEngine::with_context(32_768),
            seen: seen.clone(),
        };
        let engine = AdmittingEngine::new(Arc::new(spy));
        let messages = vec![
            ChatMessage::system("system prompt"),
            ChatMessage::user("hello"),
        ];
        engine
            .chat(ChatRequest::new(Purpose::Chat, messages.clone()))
            .await
            .expect("a small call fits");
        let seen = seen.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        assert_eq!(seen[0].len(), messages.len(), "nothing was compressed below pressure");
        assert_eq!(seen[0][1].content, "hello");
    }

    #[test]
    fn context_recovery_retry_allowed_is_narrow() {
        let meter = meter(4, 600);
        let clock = RetryClock::from_meter(&meter);
        let context = LoaderError::InputContextExceeded("too long".into());
        assert!(retry_allowed(&context, false, 1, &meter, None, &clock));
        for other in [
            LoaderError::OutputTruncated("cut".into()),
            LoaderError::OutOfMemory("oom".into()),
            LoaderError::Transport("stalled".into()),
            LoaderError::Cancelled,
            LoaderError::Model("bad json".into()),
        ] {
            assert!(
                !retry_allowed(&other, false, 1, &meter, None, &clock),
                "{other:?} is not prompt overflow"
            );
        }
        assert!(!retry_allowed(&context, true, 1, &meter, None, &clock), "streamed content");
        assert!(!retry_allowed(&context, false, 2, &meter, None, &clock), "one retry only");
        let expired = RetryClock { elapsed: Duration::from_secs(601), ceiling: Duration::from_secs(600) };
        assert!(!retry_allowed(&context, false, 1, &meter, None, &expired), "clock spent");
        let empty = Meter::new(1, Duration::from_secs(600));
        empty.note_call();
        assert!(!retry_allowed(&context, false, 1, &empty, None, &clock), "no call remains");
        let task = RetryTaskBudget {
            budget: TaskBudget { model_calls: Some(1), ..TaskBudget::default() },
            spend: TaskSpend { model_calls: 1, ..TaskSpend::default() },
        };
        assert!(task.exhausted());
        assert!(!retry_allowed(&context, false, 1, &meter, Some(&task), &clock), "task spent");
    }

    #[derive(Clone, Copy)]
    enum RejectKind {
        Context,
        Transport,
        Oom,
        PartialThenContext,
    }

    struct RejectEngine {
        inner: jynuu_llm::MockEngine,
        seen: Arc<std::sync::Mutex<Vec<Vec<jynuu_llm::ChatMessage>>>>,
        fail_remaining: AtomicUsize,
        kind: RejectKind,
    }

    impl RejectEngine {
        fn new(fail: usize, kind: RejectKind) -> (Self, Arc<std::sync::Mutex<Vec<Vec<jynuu_llm::ChatMessage>>>>) {
            let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
            (
                Self {
                    inner: jynuu_llm::MockEngine::with_context(32_768),
                    seen: seen.clone(),
                    fail_remaining: AtomicUsize::new(fail),
                    kind,
                },
                seen,
            )
        }

        fn should_fail(&self) -> bool {
            self.fail_remaining
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |left| left.checked_sub(1))
                .is_ok()
        }
    }

    #[async_trait::async_trait]
    impl InferenceEngine for RejectEngine {
        fn name(&self) -> &'static str {
            "reject"
        }

        fn info(&self) -> EngineInfo {
            self.inner.info()
        }

        fn window(&self) -> WindowInfo {
            self.inner.window()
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

        async fn chat(&self, request: ChatRequest) -> Result<ChatReply> {
            self.seen
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(request.messages.clone());
            if self.should_fail() {
                return Err(match self.kind {
                    RejectKind::Context => LoaderError::InputContextExceeded("too long".into()),
                    RejectKind::Transport => LoaderError::Transport("stalled".into()),
                    RejectKind::Oom => LoaderError::OutOfMemory("oom".into()),
                    RejectKind::PartialThenContext => {
                        LoaderError::InputContextExceeded("too long".into())
                    }
                });
            }
            self.inner.chat(request).await
        }

        async fn chat_stream(
            &self,
            request: ChatRequest,
            sink: ChunkSink<'_>,
            cancel: &CancellationToken,
        ) -> Result<ChatStats> {
            self.seen
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(request.messages.clone());
            if self.should_fail() {
                return match self.kind {
                    RejectKind::Context => {
                        Err(LoaderError::InputContextExceeded("too long".into()))
                    }
                    RejectKind::Transport => Err(LoaderError::Transport("stalled".into())),
                    RejectKind::Oom => Err(LoaderError::OutOfMemory("oom".into())),
                    RejectKind::PartialThenContext => {
                        sink(StreamChunk::Token("partial".into()));
                        Err(LoaderError::InputContextExceeded("too long".into()))
                    }
                };
            }
            self.inner.chat_stream(request, sink, cancel).await
        }

        async fn unload(&self) -> Result<()> {
            Ok(())
        }
    }

    fn history_request(purpose: Purpose) -> ChatRequest {
        let messages = vec![
            jynuu_llm::ChatMessage::system("system prompt"),
            jynuu_llm::ChatMessage::user("original request"),
            jynuu_llm::ChatMessage::assistant("a".repeat(4_000)),
            jynuu_llm::ChatMessage::user("current request"),
        ];
        ChatRequest::new(purpose, messages).with_max_tokens(1_024)
    }

    #[tokio::test]
    async fn context_recovery_retries_once_smaller_and_counts_both_calls() {
        let (reject, seen) = RejectEngine::new(1, RejectKind::Context);
        let meter = meter(4, 600);
        let metered: Arc<dyn InferenceEngine> =
            Arc::new(MeteredEngine::new(Arc::new(reject), meter.clone()));
        let engine = AdmittingEngine::with_retry(metered, meter.clone(), None);
        let reply = engine
            .chat(history_request(Purpose::Act))
            .await
            .expect("the one smaller retry is accepted");
        assert!(!reply.text.is_empty());
        assert_eq!(meter.calls(), 2, "both submitted calls are counted");
        let seen = seen.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        assert_eq!(seen.len(), 2, "one rejection and one retry");
        let first_chars: usize = seen[0].iter().map(|m| m.content.chars().count()).sum();
        let second_chars: usize = seen[1].iter().map(|m| m.content.chars().count()).sum();
        assert!(second_chars < first_chars, "the retry is strictly smaller");
        assert!(
            !seen[1].iter().any(|m| m.content.starts_with("aaaa")),
            "the optional history was removed"
        );
        assert!(
            seen[1].iter().any(|m| m.content == "original request"),
            "the pinned request survives"
        );
    }

    #[tokio::test]
    async fn context_recovery_second_rejection_is_typed_and_not_retried_again() {
        let (reject, seen) = RejectEngine::new(9, RejectKind::Context);
        let meter = meter(6, 600);
        let metered: Arc<dyn InferenceEngine> =
            Arc::new(MeteredEngine::new(Arc::new(reject), meter.clone()));
        let engine = AdmittingEngine::with_retry(metered, meter.clone(), None);
        let error = engine
            .chat(history_request(Purpose::Act))
            .await
            .expect_err("the retry is rejected too");
        let text = error.to_string();
        assert!(text.contains("input context recovery failed"), "{text}");
        assert!(text.contains("one smaller retry was rejected too"), "{text}");
        assert_eq!(meter.calls(), 2, "two submitted calls, no third");
        assert_eq!(seen.lock().unwrap_or_else(|p| p.into_inner()).len(), 2);
    }

    #[tokio::test]
    async fn context_recovery_no_work_retry_with_one_work_slot_before_reserve() {
        let (reject, seen) = RejectEngine::new(9, RejectKind::Context);
        // Ceiling 2: the work call consumes one, leaving only the answer reserve.
        let meter = meter(2, 600);
        let metered: Arc<dyn InferenceEngine> =
            Arc::new(MeteredEngine::new(Arc::new(reject), meter.clone()));
        let engine = AdmittingEngine::with_retry(metered, meter.clone(), None);
        let error = engine
            .chat(history_request(Purpose::Act))
            .await
            .expect_err("no work retry may spend the answer reserve");
        let text = error.to_string();
        assert!(text.contains("no spare work slot remains"), "{text}");
        assert_eq!(meter.calls(), 1, "the rejected work call was counted once");
        assert_eq!(seen.lock().unwrap_or_else(|p| p.into_inner()).len(), 1);
    }

    #[tokio::test]
    async fn context_recovery_answer_call_with_no_slot_left_is_not_retried() {
        let (reject, seen) = RejectEngine::new(9, RejectKind::Context);
        let meter = meter(1, 600);
        let metered: Arc<dyn InferenceEngine> =
            Arc::new(MeteredEngine::new(Arc::new(reject), meter.clone()));
        let engine = AdmittingEngine::with_retry(metered, meter.clone(), None);
        let error = engine
            .chat(history_request(Purpose::Answer))
            .await
            .expect_err("the reserved answer call has no spare slot");
        let text = error.to_string();
        assert!(text.contains("no model call remains"), "{text}");
        assert_eq!(meter.calls(), 1);
        assert_eq!(seen.lock().unwrap_or_else(|p| p.into_inner()).len(), 1);
    }

    #[tokio::test]
    async fn context_recovery_mandatory_too_large_does_not_send_a_retry() {
        let (reject, seen) = RejectEngine::new(9, RejectKind::Context);
        let meter = meter(4, 600);
        let metered: Arc<dyn InferenceEngine> =
            Arc::new(MeteredEngine::new(Arc::new(reject), meter.clone()));
        let engine = AdmittingEngine::with_retry(metered, meter.clone(), None);
        let request = ChatRequest::new(
            Purpose::Act,
            vec![
                jynuu_llm::ChatMessage::system("system prompt"),
                jynuu_llm::ChatMessage::user("current request"),
            ],
        )
        .with_max_tokens(1_024);
        let error = engine.chat(request).await.expect_err("no optional content to remove");
        let text = error.to_string();
        assert!(text.contains("mandatory context is too large"), "{text}");
        assert_eq!(meter.calls(), 1, "no retry request was submitted");
        assert_eq!(seen.lock().unwrap_or_else(|p| p.into_inner()).len(), 1);
    }

    #[tokio::test]
    async fn context_recovery_partial_stream_and_other_failures_are_not_retried() {
        for kind in [
            RejectKind::Transport,
            RejectKind::Oom,
            RejectKind::PartialThenContext,
        ] {
            let (reject, seen) = RejectEngine::new(9, kind);
            let meter = meter(4, 600);
            let metered: Arc<dyn InferenceEngine> =
                Arc::new(MeteredEngine::new(Arc::new(reject), meter.clone()));
            let engine = AdmittingEngine::with_retry(metered, meter.clone(), None);
            let emitted = Arc::new(AtomicUsize::new(0));
            let sink = {
                let emitted = emitted.clone();
                move |_chunk: StreamChunk| {
                    emitted.fetch_add(1, Ordering::Relaxed);
                }
            };
            let error = engine
                .chat_stream(history_request(Purpose::Act), &sink, &CancellationToken::new())
                .await
                .expect_err("the failure is surfaced");
            let text = error.to_string();
            assert!(!text.contains("input context recovery failed"), "{text}");
            assert_eq!(meter.calls(), 1, "no second request was submitted: {text}");
            assert_eq!(seen.lock().unwrap_or_else(|p| p.into_inner()).len(), 1);
            if matches!(kind, RejectKind::PartialThenContext) {
                assert_eq!(emitted.load(Ordering::Relaxed), 1, "partial output is not replayed");
                assert!(text.contains("streamed output had already reached"), "{text}");
            }
        }
    }

    #[tokio::test]
    async fn context_controls_admitting_engine_publishes_usage_layers_and_recovery() {
        use jynuu_llm::{ChatMessage, MockEngine};
        let published: Arc<std::sync::Mutex<Vec<ContextUsage>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = {
            let published = published.clone();
            Arc::new(move |usage: ContextUsage| {
                published
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .push(usage);
            })
        };
        let first_meter = meter(4, 600);
        let metered: Arc<dyn InferenceEngine> = Arc::new(MeteredEngine::new(
            Arc::new(MockEngine::with_context(32_768)),
            first_meter.clone(),
        ));
        let engine = AdmittingEngine::with_retry(metered, first_meter.clone(), None)
            .with_usage_sink(sink.clone());
        let request = ChatRequest::new(
            Purpose::Act,
            vec![
                ChatMessage::system("system prompt"),
                ChatMessage::user("original request"),
                ChatMessage::assistant("a".repeat(2_000)),
                ChatMessage::user("current request"),
            ],
        )
        .with_max_tokens(1_024);
        engine.chat(request).await.expect("the call is admitted");
        let recorded = published.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).clone();
        let usage = recorded.last().expect("one measurement was published").clone();
        assert_eq!(usage.window, 32_768);
        assert_eq!(usage.generation_reserved, 1_024);
        assert_eq!(usage.margin, 2_048);
        assert!(usage.input > 0);
        assert!(usage.target > 0 && usage.target <= usage.window as usize);
        assert_eq!(usage.headroom, (32_768 - 1_024 - 2_048) - usage.input);
        assert_eq!(usage.count_method, "mock");
        assert!(!usage.recovered);
        assert!(!usage.stale);
        assert!(usage.reason.contains("within target"), "{}", usage.reason);
        let names: Vec<&str> = usage.tokens_by_layer.iter().map(|l| l.name.as_str()).collect();
        assert!(names.contains(&"system"), "{names:?}");
        assert!(names.contains(&"pinned"), "{names:?}");
        assert!(names.contains(&"request"), "{names:?}");
        assert!(names.contains(&"history"), "{names:?}");
        assert_eq!(engine.latest_usage().as_ref(), Some(&usage));

        // A one-shot smaller retry publishes the recovered flag with the
        // smaller input while the meter counts both dispatches.
        let (reject, _seen) = RejectEngine::new(1, RejectKind::Context);
        let second_meter = meter(4, 600);
        let metered: Arc<dyn InferenceEngine> =
            Arc::new(MeteredEngine::new(Arc::new(reject), second_meter.clone()));
        let recovered_published: Arc<std::sync::Mutex<Vec<ContextUsage>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = {
            let published = recovered_published.clone();
            Arc::new(move |usage: ContextUsage| {
                published
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .push(usage);
            })
        };
        let engine = AdmittingEngine::with_retry(metered, second_meter.clone(), None)
            .with_usage_sink(sink);
        engine
            .chat(history_request(Purpose::Act))
            .await
            .expect("the one smaller retry is accepted");
        let recorded =
            recovered_published.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).clone();
        assert_eq!(recorded.len(), 2, "both admissions are published");
        assert!(recorded[0].input > recorded[1].input);
        assert!(recorded[1].recovered);
        assert!(recorded[1].reason.contains("recovered after context rejection"));
        assert!(recorded[1].reason.contains("folded"));
        assert_eq!(second_meter.calls(), 2);
    }
}
