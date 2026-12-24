//! Status strings to typed events.
//!
//! The Python app had one place that decided which channel a status belongs to,
//! and it was easy to get wrong: every announcement committed to the transcript
//! made the model's own sentences indistinguishable from the process describing
//! itself. The rules below are the same ones, ported:
//!
//! * `Goal:`, `Plan (N steps):` and the numbered list are the *tracker's* text.
//!   Dropped, not demoted.
//! * `[plan] -> read(...)` is a second announcement of a call the
//!   orchestrator already announced. Dropped.
//! * `[OK] ...` / `[FAIL] ...` become result rows. The tag that matched is
//!   sliced off, never a fixed `len("[ok]")` - that left failures reading
//!   `L] File not found`.
//! * A bare `Step N/M` counter is dropped: the tracker and the labelled row
//!   have already numbered it.
//! * Anything else is the process explaining itself: a small muted notice.

use jynuu_llm::{CallBudget, InferenceEngine};
use jynuu_protocol::{ContextUsage, DiffPreview, DocumentRef, Plan, ServerEvent};
use std::sync::Arc;

/// A future the turn awaits at a safe boundary (between action calls, before
/// the reserved answer call) so a queued context request can run there and
/// never mid-stream.
pub type BoundaryFuture = std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>;

/// What the API layer installs for a turn: given the wrapped engine (metered
/// and admitted) and the remaining work slots, run any queued request.
pub type BoundaryHook =
    Arc<dyn Fn(Arc<dyn InferenceEngine>, usize) -> BoundaryFuture + Send + Sync>;

/// Where events go. The WebSocket implements this; tests collect into a vec.
pub trait EventSink: Send + Sync {
    fn emit(&self, event: ServerEvent);
}

pub type SharedSink = Arc<dyn EventSink>;

/// A sink that remembers everything, for tests and for the eval harness.
#[derive(Default)]
pub struct CollectingSink {
    events: std::sync::Mutex<Vec<ServerEvent>>,
}

impl CollectingSink {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn take(&self) -> Vec<ServerEvent> {
        let mut events = self.events.lock().unwrap_or_else(|p| p.into_inner());
        std::mem::take(&mut *events)
    }

    pub fn len(&self) -> usize {
        self.events.lock().unwrap_or_else(|p| p.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl EventSink for CollectingSink {
    fn emit(&self, event: ServerEvent) {
        self.events.lock().unwrap_or_else(|p| p.into_inner()).push(event);
    }
}

/// The typed channels, so the agent never writes a raw string and hopes.
///
/// The transport owns the streaming discipline: which model call is open, which
/// plan step it serves, and which thought buffer belongs to it. Every event
/// that is part of a call is stamped from that one place, so the window never
/// has to guess a thought's step or call from the last phase it happened to
/// see.
#[derive(Clone)]
pub struct Transport {
    sink: SharedSink,
    /// The thinking streamed since the last `take_thinking`.
    ///
    /// Reasoning is emitted as it arrives so the UI can draw it live, and it is
    /// also kept here so the turn can persist it. Without the second copy a
    /// reloaded session has no thinking at all: the transcript's thoughts were
    /// drawn from events that were never stored, so the one place a reader
    /// could check why the model answered as it did was gone on reload.
    thinking: Arc<std::sync::Mutex<String>>,
    /// The model call currently running, if any.
    active: Arc<std::sync::Mutex<Option<ActiveCall>>>,
    /// Monotonic id source, so every call has a stable identity on the wire.
    call_seq: Arc<std::sync::atomic::AtomicU64>,
    /// The plan step the turn is currently in, stamped onto rows and notices.
    step: Arc<std::sync::Mutex<Option<usize>>>,
    /// The latest admitted context measurement, shared with the API layer so
    /// a manual compaction can report the same numbers the turn measured.
    usage: Arc<std::sync::Mutex<Option<ContextUsage>>>,
    /// The checkpoint revision currently in force for this session.
    checkpoint_revision: Arc<std::sync::atomic::AtomicU64>,
    /// Optional safe-boundary hook installed by the API layer for queued
    /// context requests.
    boundary: Arc<std::sync::Mutex<Option<BoundaryHook>>>,
    /// Hidden output progress for the open call: tokens and characters counted
    /// per call and emitted on a throttle.
    progress: Arc<std::sync::Mutex<OutputProgress>>,
    /// Last throttled tool-internal stream tail: (stage, text, when).
    progress_tail: Arc<std::sync::Mutex<(String, String, std::time::Instant)>>,
}

#[derive(Clone, Debug)]
struct ActiveCall {
    id: String,
    step: Option<usize>,
}

/// What a call whose output is not typed into the reply - a drafted file body
/// or a call's JSON - has written so far.
///
/// One per transport, reset when the call id changes, so the counters always
/// belong to the call that is open rather than accumulating across calls.
#[derive(Default)]
struct OutputProgress {
    call_id: Option<String>,
    target: String,
    tokens: usize,
    chars: usize,
    tail: String,
    last_emit: Option<std::time::Instant>,
}

/// Closes the model call when it goes out of scope.
///
/// A guard rather than a matching call at the end of every function: an early
/// return, a cancelled future or a `?` would otherwise leave the call open and
/// the thought streaming forever.
pub struct CallGuard {
    transport: Transport,
    call_id: String,
}

impl Drop for CallGuard {
    fn drop(&mut self) {
        self.transport.finish_call(&self.call_id);
    }
}

impl Transport {
    pub fn new(sink: SharedSink) -> Self {
        Self {
            sink,
            thinking: Arc::new(std::sync::Mutex::new(String::new())),
            active: Arc::new(std::sync::Mutex::new(None)),
            call_seq: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            step: Arc::new(std::sync::Mutex::new(None)),
            usage: Arc::new(std::sync::Mutex::new(None)),
            checkpoint_revision: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            boundary: Arc::new(std::sync::Mutex::new(None)),
            progress: Arc::new(std::sync::Mutex::new(OutputProgress::default())),
            progress_tail: Arc::new(std::sync::Mutex::new((
                String::new(),
                String::new(),
                std::time::Instant::now(),
            ))),
        }
    }

    pub fn emit(&self, event: ServerEvent) {
        self.sink.emit(event);
    }

    /// Install the safe-boundary hook for this turn.
    pub fn set_boundary_hook(&self, hook: BoundaryHook) {
        *self.boundary.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(hook);
    }

    /// Run whatever was queued for the next safe boundary, if anything. The
    /// loop awaits this between action calls and before the reserved answer
    /// call, never while a call is streaming.
    pub async fn boundary(&self, engine: Arc<dyn InferenceEngine>, work_room: usize) {
        let hook = self
            .boundary
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        if let Some(hook) = hook {
            hook(engine, work_room).await;
        }
    }

    /// Set the checkpoint revision that new usage events carry.
    pub fn set_checkpoint_revision(&self, revision: u64) {
        self.checkpoint_revision
            .store(revision, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn checkpoint_revision(&self) -> u64 {
        self.checkpoint_revision.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Publish one admitted measurement. The checkpoint revision is filled
    /// from the turn's live revision when the measurement did not carry one.
    pub fn context_usage(&self, mut usage: ContextUsage) {
        if usage.checkpoint_revision == 0 {
            usage.checkpoint_revision = self.checkpoint_revision();
        }
        *self.usage.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(usage.clone());
        self.emit(ServerEvent::ContextUsage { usage });
    }

    /// The latest measurement published on this transport, if any.
    pub fn latest_usage(&self) -> Option<ContextUsage> {
        self.usage.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).clone()
    }

    fn current_step(&self) -> Option<usize> {
        *self.step.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The call id and step a delta belongs to: the open call's when there is
    /// one, otherwise the turn's current step with no call id.
    fn stamp(&self) -> (Option<String>, Option<usize>) {
        let active = self.active.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        match active.as_ref() {
            Some(call) => (Some(call.id.clone()), call.step),
            None => (None, self.current_step()),
        }
    }

    /// Open a model call. Every call that can think or stream goes through
    /// here; the guard closes it on drop.
    pub fn start_call(&self, phase: &str, step: Option<usize>, budget: &CallBudget) -> CallGuard {
        // A caller that forgot its guard must not leave two calls open.
        self.finish_active();
        let seq = self
            .call_seq
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
            + 1;
        let call_id = format!("call_{seq}");
        *self.step.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = step;
        *self.active.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) =
            Some(ActiveCall { id: call_id.clone(), step });
        self.emit(ServerEvent::AgentCallStarted {
            call_id: call_id.clone(),
            phase: phase.to_string(),
            step,
            status: Some("running".to_string()),
            thinking_budget: Some(budget.thinking_budget),
            effort: Some(budget.effort.as_str().to_string()),
        });
        CallGuard { transport: self.clone(), call_id }
    }

    fn finish_active(&self) {
        let taken = self
            .active
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        if let Some(call) = taken {
            self.clear_progress();
            self.emit(ServerEvent::AgentCallEnded { call_id: call.id });
        }
    }

    fn finish_call(&self, call_id: &str) {
        let mut active = self.active.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if active.as_ref().map(|call| call.id == call_id).unwrap_or(false) {
            *active = None;
            drop(active);
            self.clear_progress();
            self.emit(ServerEvent::AgentCallEnded { call_id: call_id.to_string() });
        }
    }

    /// Forget the hidden output progress of the call that just closed, so the
    /// next call's counters start at zero instead of continuing this one's.
    fn clear_progress(&self) {
        *self.progress.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) =
            OutputProgress::default();
    }

    pub fn token(&self, token: impl Into<String>) {
        let (call_id, step) = self.stamp();
        self.emit(ServerEvent::Token {
            token: token.into(),
            message_id: None,
            call_id,
            step,
        });
    }

    pub fn reasoning(&self, content: impl Into<String>) {
        let content = content.into();
        self.thinking
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push_str(&content);
        let (call_id, step) = self.stamp();
        self.emit(ServerEvent::Reasoning {
            content,
            message_id: None,
            call_id,
            step,
        });
    }

    /// Emit a non-streaming call's thinking as one delta inside its call
    /// bracket, so it still lands under the step that call served.
    pub fn reasoning_block(&self, content: &str) {
        let clipped = jynuu_core::json::clip(content, jynuu_core::config::THINKING_STORE_CHARS);
        if !clipped.trim().is_empty() {
            self.reasoning(clipped);
        }
    }

    /// Take the thinking streamed since the last call, clipped to what the
    /// store keeps. `None` when the call thought nothing: a row saying so is a
    /// row that costs a slot in the turn's activity and tells a reader nothing.
    pub fn take_thinking(&self) -> Option<String> {
        let mut guard = self.thinking.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.trim().is_empty() {
            guard.clear();
            return None;
        }
        let taken = std::mem::take(&mut *guard);
        Some(jynuu_core::json::clip(&taken, jynuu_core::config::THINKING_STORE_CHARS))
    }

    /// A wait status. Live only; the store clears it the moment anything real
    /// arrives and never commits it.
    pub fn announce(&self, content: impl Into<String>) {
        self.emit(ServerEvent::ProgressAnnounce { content: content.into() });
    }

    pub fn notice(&self, content: impl Into<String>) {
        self.emit(ServerEvent::ProgressNotice {
            content: content.into(),
            step: self.current_step(),
        });
    }

    pub fn phase(&self, phase: &str, status: Option<&str>) {
        self.phase_at(phase, status, None);
    }

    /// A phase that names the plan step it belongs to.
    ///
    /// Sets the transport's current step, so the tool calls, results and
    /// notices emitted while the phase is active carry the step on the wire.
    pub fn phase_at(&self, phase: &str, status: Option<&str>, plan_step: Option<usize>) {
        *self.step.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = plan_step;
        self.emit(ServerEvent::AgentPhase {
            phase: Some(phase.to_string()),
            status: status.map(str::to_string),
            plan_step,
            preset: None,
            thinking_budget: None,
            effort: None,
        });
    }

    /// One delta of the plan's text, as the model writes it. The reader sees it
    /// in the drafting panel, never in the reply.
    pub fn plan_draft(&self, content: impl Into<String>) {
        self.emit(ServerEvent::AgentPlanDraft { content: content.into() });
    }

    /// One token of a call whose text is not typed into the reply: a drafted
    /// file body or a call's JSON.
    ///
    /// Counted and throttled here rather than at each call site, so every
    /// silent call reports the same way. A whole file at CPU decode speed is
    /// minutes of tokens nobody sees; this is what lets the window show tokens
    /// arriving, and the latest lines with them, while the file is still being
    /// written. Nothing is emitted more often than
    /// `OUTPUT_PROGRESS_INTERVAL_MS`, so the report stays proof of progress
    /// instead of becoming a second stream.
    pub fn output(&self, target: &str, token: &str) {
        self.output_at(target, token, std::time::Instant::now());
    }

    fn output_at(&self, target: &str, token: &str, now: std::time::Instant) {
        let (call_id, step) = self.stamp();
        let mut progress = self
            .progress
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if progress.call_id != call_id {
            *progress = OutputProgress::default();
            progress.call_id = call_id.clone();
        }
        progress.target = target.to_string();
        progress.tokens += 1;
        progress.chars += token.chars().count();
        progress.tail.push_str(token);
        keep_tail(&mut progress.tail, jynuu_core::config::OUTPUT_PROGRESS_TAIL_CHARS);
        let due = progress
            .last_emit
            .map(|last| {
                now.duration_since(last).as_millis() as u64
                    >= jynuu_core::config::OUTPUT_PROGRESS_INTERVAL_MS
            })
            .unwrap_or(true);
        if !due {
            return;
        }
        progress.last_emit = Some(now);
        let event = ServerEvent::AgentOutputProgress {
            call_id: progress.call_id.clone(),
            step,
            target: progress.target.clone(),
            tokens: progress.tokens,
            chars: progress.chars,
            tail: progress.tail.clone(),
        };
        drop(progress);
        self.emit(event);
    }

    /// A plan *revision*. The snapshot is taken here, before the caller keeps
    /// mutating the plan for the rest of the turn.
    pub fn plan(&self, phase: &str, plan: &Plan) {
        self.emit(ServerEvent::AgentPlanUpdate {
            phase: Some(phase.to_string()),
            plan: plan.clone(),
            goal: plan.goal.clone(),
        });
    }

    /// A step *transition*. Deliberately carries no `phase`: the two channels
    /// are not interchangeable, and folding them would redefine "did this turn
    /// re-plan?" as "did this turn run more than one step?".
    pub fn plan_step(&self, plan: &Plan) {
        self.emit(ServerEvent::AgentPlanUpdate {
            phase: None,
            plan: plan.clone(),
            goal: plan.goal.clone(),
        });
    }

    pub fn tool_call(&self, content: impl Into<String>, name: &str, args: &serde_json::Value) {
        self.emit(ServerEvent::ProgressToolCall {
            content: content.into(),
            name: name.to_string(),
            args: args.clone(),
            step: self.current_step(),
        });
    }

    /// Emit a live activity update from inside a tool call (immediate).
    pub fn tool_progress(
        &self,
        tool: &str,
        stage: &str,
        done: usize,
        total: usize,
        line: impl Into<String>,
        kind: Option<&str>,
        tail: Option<String>,
        tokens: Option<usize>,
    ) {
        if let Some(text) = &tail {
            let mut guard = self
                .progress_tail
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.0 = stage.to_string();
            guard.1 = text.clone();
            guard.2 = std::time::Instant::now();
        }
        self.emit(ServerEvent::ToolProgress {
            step: self.current_step(),
            tool: tool.to_string(),
            stage: stage.to_string(),
            done,
            total,
            line: line.into(),
            kind: kind.map(str::to_string),
            tail,
            tokens,
        });
    }

    /// Emit a throttled live tail for tokens streaming from a model call inside
    /// a tool. A new stage (e.g. the next naming batch) always emits at once.
    pub fn tool_stream_progress(
        &self,
        tool: &str,
        stage: &str,
        done: usize,
        total: usize,
        text: &str,
        tokens: usize,
    ) {
        let now = std::time::Instant::now();
        {
            let mut guard = self
                .progress_tail
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let interval = std::time::Duration::from_millis(
                jynuu_core::config::OUTPUT_PROGRESS_INTERVAL_MS,
            );
            if guard.0 == stage && now.duration_since(guard.2) < interval {
                return;
            }
            guard.0 = stage.to_string();
            guard.1 = text.to_string();
            guard.2 = now;
        }
        let tail = tail_chars(text, jynuu_core::config::OUTPUT_PROGRESS_TAIL_CHARS);
        self.emit(ServerEvent::ToolProgress {
            step: self.current_step(),
            tool: tool.to_string(),
            stage: stage.to_string(),
            done,
            total,
            line: String::new(),
            kind: None,
            tail: Some(tail),
            tokens: Some(tokens),
        });
    }

    pub fn tool_result(
        &self,
        content: impl Into<String>,
        tool: &str,
        success: bool,
        result: Option<String>,
        error: Option<String>,
        document: Option<DocumentRef>,
        change: Option<jynuu_protocol::FileChange>,
    ) {
        self.emit(ServerEvent::ProgressToolResult {
            content: content.into(),
            tool: tool.to_string(),
            success,
            result,
            error,
            document,
            change,
            step: self.current_step(),
        });
    }

    pub fn note_delta(&self, step: usize, content: impl Into<String>) {
        self.emit(ServerEvent::ProgressNoteDelta { step, content: content.into() });
    }

    pub fn note(&self, step: usize, content: impl Into<String>) {
        self.emit(ServerEvent::ProgressNote { step, content: content.into() });
    }

    pub fn step_complete(&self, content: impl Into<String>, step: Option<usize>) {
        self.emit(ServerEvent::ProgressStepComplete { content: content.into(), step });
    }

    pub fn approval(&self, id: &str, call_id: &str, tool: &str, args: &serde_json::Value, preview: Option<DiffPreview>, description: Option<String>) {
        self.emit(ServerEvent::ToolApproval {
            id: id.to_string(),
            call_id: call_id.to_string(),
            tool: tool.to_string(),
            args: args.clone(),
            preview,
            description,
        });
    }

    pub fn document(&self, path: &str, anchor: Option<u32>, anchor_name: &str, quote: &str) {
        self.emit(ServerEvent::DocumentScreen {
            path: path.to_string(),
            anchor,
            anchor_name: anchor_name.to_string(),
            quote: quote.to_string(),
        });
    }

    pub fn error(&self, message: impl Into<String>) {
        self.emit(ServerEvent::Error { message: message.into() });
    }

    /// Route one of the process's own status strings. This is the function the
    /// Python `AgentTransport._handle_status` became.
    pub fn status(&self, status: &str) {
        let trimmed = status.trim();
        if trimmed.is_empty() {
            return;
        }
        if trimmed.starts_with("Goal:")
            || trimmed.starts_with("Plan (")
            || is_numbered_step_list(trimmed)
        {
            return;
        }
        if trimmed.starts_with("[plan] ->") || trimmed.starts_with("[plan]→") {
            return;
        }
        if let Some(rest) = trimmed.strip_prefix("[OK]") {
            let rest = rest.trim();
            if !rest.is_empty() {
                self.emit(ServerEvent::ProgressToolResult {
                    content: rest.to_string(),
                    tool: String::new(),
                    success: true,
                    result: None,
                    error: None,
                    document: None,
                    change: None,
                    step: self.current_step(),
                });
            }
            return;
        }
        if let Some(rest) = trimmed.strip_prefix("[FAIL]") {
            let rest = rest.trim();
            if !rest.is_empty() {
                self.emit(ServerEvent::ProgressToolResult {
                    content: rest.to_string(),
                    tool: String::new(),
                    success: false,
                    result: None,
                    error: Some(rest.to_string()),
                    document: None,
                    change: None,
                    step: self.current_step(),
                });
            }
            return;
        }
        if is_bare_step_counter(trimmed) {
            return;
        }
        if let Some(rest) = strip_routing_tag(trimmed) {
            let rest = rest.trim();
            if !rest.is_empty() {
                self.notice(rest);
            }
            return;
        }
        self.notice(trimmed);
    }
}

/// "1. read" / "2) search" - the plan list the tracker already draws.
fn is_numbered_step_list(text: &str) -> bool {
    let first = text.lines().next().unwrap_or("").trim();
    let Some(rest) = first
        .strip_prefix(|c: char| c.is_ascii_digit())
        .and_then(|rest| rest.strip_prefix(|c: char| c.is_ascii_digit()))
        .or_else(|| first.strip_prefix(|c: char| c.is_ascii_digit()))
    else {
        return false;
    };
    rest.starts_with('.') || rest.starts_with(')')
}

/// `Step 3`, `Step 3/12` or `> Step 3/12`.
///
/// The arrow was enough to keep it out of this rule, and the transcript then
/// drew `> Step 1/2` as a row of its own directly under a section head that
/// already says step 1 of the plan.
fn is_bare_step_counter(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    let lower = lower.trim_start_matches('>').trim_start();
    let Some(rest) = lower.strip_prefix("step ") else {
        return false;
    };
    let rest = rest.trim();
    if rest.is_empty() {
        return false;
    }
    rest.chars()
        .all(|ch| ch.is_ascii_digit() || ch == '/' || ch == ' ')
}

/// Strip a leading `[plan]`, `[skip]`, `[dup]`, `[approve]` as a *tag*.
/// `lstrip(chars)` ate the tag's letters and left `plan] Synthesizing...`.
fn strip_routing_tag(text: &str) -> Option<&str> {
    let inner = text.strip_prefix('[')?;
    let close = inner.find(']')?;
    let tag = &inner[..close];
    if tag.len() > 24 || tag.contains(char::is_whitespace) {
        return None;
    }
    if tag
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || ch == '-' || ch == '_')
    {
        Some(&inner[close + 1..])
    } else {
        None
    }
}

/// Keep only the last `max` characters of a preview, cut on a char boundary.
///
/// The tail is what a reader watching a long write looks at - the lines that
/// just arrived - so it is the end that is kept, never the beginning.
fn tail_chars(text: &str, max: usize) -> String {
    let count = text.chars().count();
    if count <= max {
        return text.to_string();
    }
    text.chars().skip(count - max).collect()
}

fn keep_tail(text: &mut String, max: usize) {
    let count = text.chars().count();
    if count <= max {
        return;
    }
    let excess = count - max;
    if let Some((byte, _)) = text.char_indices().nth(excess) {
        text.drain(..byte);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transport() -> (Transport, Arc<CollectingSink>) {
        let sink = CollectingSink::new();
        (Transport::new(sink.clone()), sink)
    }

    #[test]
    fn the_plans_own_text_never_becomes_a_row() {
        let (transport, sink) = transport();
        transport.status("Goal: read the file");
        transport.status("Plan (2 steps):");
        transport.status("1. read_file(NOTES.md)");
        assert!(sink.is_empty());
    }

    #[test]
    fn a_second_announcement_of_a_call_is_dropped() {
        let (transport, sink) = transport();
        transport.status("[plan] -> read_file({'path': 'NOTES.md'})");
        assert!(sink.is_empty());
    }

    #[test]
    fn a_failure_keeps_its_own_wording() {
        let (transport, sink) = transport();
        transport.status("[FAIL] File not found");
        let events = sink.take();
        match &events[0] {
            ServerEvent::ProgressToolResult { content, success, .. } => {
                assert_eq!(content, "File not found");
                assert!(!success);
            }
            other => panic!("wrong event: {other:?}"),
        }
    }

    #[test]
    fn a_routing_tag_is_stripped_as_a_tag() {
        let (transport, sink) = transport();
        transport.status("[skip] nothing to do");
        match &sink.take()[0] {
            ServerEvent::ProgressNotice { content, .. } => assert_eq!(content, "nothing to do"),
            other => panic!("wrong event: {other:?}"),
        }
    }

    #[test]
    fn a_bare_counter_is_dropped() {
        let (transport, sink) = transport();
        transport.status("Step 3/12");
        transport.status("Step 2");
        transport.status("> Step 1/2");
        assert!(sink.is_empty());
    }

    #[test]
    fn the_process_explaining_itself_is_a_notice() {
        let (transport, sink) = transport();
        transport.status("Dropped step 2: unknown tool frobnicate");
        match &sink.take()[0] {
            ServerEvent::ProgressNotice { content, .. } => {
                assert!(content.starts_with("Dropped step 2"))
            }
            other => panic!("wrong event: {other:?}"),
        }
    }

    /// A phase can name the plan step it belongs to. Without that the
    /// transcript cannot put a thought beside the work it was thinking for, and
    /// stacks every thought of a turn in one place instead.
    #[test]
    fn a_phase_carries_the_step_it_belongs_to() {
        let (transport, sink) = transport();
        transport.phase_at("executing", Some("step 2"), Some(2));
        match &sink.take()[0] {
            ServerEvent::AgentPhase { phase, plan_step, .. } => {
                assert_eq!(phase.as_deref(), Some("executing"));
                assert_eq!(*plan_step, Some(2));
            }
            other => panic!("wrong event: {other:?}"),
        }
    }

    /// A phase that belongs to no step says so, rather than inheriting the last
    /// step's number: the planning call happens before there is a step to name.
    #[test]
    fn a_phase_outside_a_step_names_none() {
        let (transport, sink) = transport();
        transport.phase("planning", Some("running"));
        match &sink.take()[0] {
            ServerEvent::AgentPhase { plan_step, .. } => assert_eq!(*plan_step, None),
            other => panic!("wrong event: {other:?}"),
        }
    }

    /// Reasoning is streamed so the UI can draw it, and kept so the turn can
    /// store it. A reloaded session's thoughts come from the second copy and
    /// nowhere else, so a transport that only emitted would look identical in
    /// every test that reads the sink.
    #[test]
    fn reasoning_is_kept_as_well_as_emitted() {
        let (transport, sink) = transport();
        transport.reasoning("Reading the request. ");
        transport.reasoning("Choosing the tools.");

        assert_eq!(sink.len(), 2, "still streamed, delta by delta");
        assert_eq!(
            transport.take_thinking().as_deref(),
            Some("Reading the request. Choosing the tools.")
        );
    }

    /// Taking is what bounds the buffer. A second call's thought must not carry
    /// the first one's text, or every row in a long turn repeats the turn's
    /// opening thought.
    #[test]
    fn taking_the_thinking_clears_it() {
        let (transport, _sink) = transport();
        transport.reasoning("first call");
        assert!(transport.take_thinking().is_some());
        assert_eq!(transport.take_thinking(), None, "nothing left to take");
    }

    /// A call that thought nothing is not a row. A row saying a mechanical call
    /// did not think costs a slot in the turn's activity and tells a reader
    /// nothing.
    #[test]
    fn a_call_that_thought_nothing_leaves_nothing_to_take() {
        let (transport, _sink) = transport();
        assert_eq!(transport.take_thinking(), None);
    }

    /// Thinking is clipped to what the store keeps. This model at extra high can
    /// think for tens of thousands of characters, and the transcript keeps the
    /// start - where the model says what it understood the request to be.
    #[test]
    fn a_very_long_thought_is_clipped_to_what_the_store_keeps() {
        let (transport, _sink) = transport();
        transport.reasoning("x".repeat(jynuu_core::config::THINKING_STORE_CHARS * 2));

        let taken = transport.take_thinking().expect("it thought something");
        assert!(
            taken.chars().count() <= jynuu_core::config::THINKING_STORE_CHARS + 32,
            "clipped to the cap, got {}",
            taken.chars().count()
        );
        assert!(taken.ends_with("[truncated]"));
    }

    /// The reported bug, stated as a rule: a call that writes a whole file
    /// emits no chat tokens, so without this the panel froze for the minutes
    /// the file took. The first token reports at once, every later token is
    /// counted, and the next report waits for the throttle.
    #[test]
    fn hidden_output_reports_progress_without_streaming_the_body() {
        let (transport, sink) = transport();
        let budget = CallBudget {
            max_tokens: 12_000,
            thinking_budget: 2_048,
            effort: jynuu_core::ReasoningEffort::Medium,
        };
        let _call = transport.start_call("drafting", Some(2), &budget);
        let _ = sink.take(); // the call bracket itself
        let start = std::time::Instant::now();
        transport.output_at("index.html", "const a = 1;", start);
        let first = sink.take();
        assert_eq!(first.len(), 1, "the first token is reported at once");
        match &first[0] {
            ServerEvent::AgentOutputProgress { call_id, step, target, tokens, chars, tail } => {
                assert_eq!(call_id.as_deref(), Some("call_1"));
                assert_eq!(*step, Some(2));
                assert_eq!(target, "index.html");
                assert_eq!(*tokens, 1);
                assert_eq!(*chars, 12);
                assert_eq!(tail, "const a = 1;");
            }
            other => panic!("wrong event: {other:?}"),
        }
        assert!(
            !sink.take().iter().any(|event| matches!(event, ServerEvent::Token { .. })),
            "the body never becomes a chat token"
        );

        // Within the throttle window: counted, not emitted.
        transport.output_at("index.html", "\nconst b = 2;", start);
        assert!(sink.is_empty(), "a burst of tokens does not become a burst of events");

        // Past the window: one report with the accumulated numbers and the tail.
        let later = start + std::time::Duration::from_millis(
            jynuu_core::config::OUTPUT_PROGRESS_INTERVAL_MS + 1,
        );
        transport.output_at("index.html", "\nconst c = 3;", later);
        let events = sink.take();
        assert_eq!(events.len(), 1);
        match &events[0] {
            ServerEvent::AgentOutputProgress { tokens, chars, tail, .. } => {
                assert_eq!(*tokens, 3);
                assert_eq!(*chars, 38);
                assert_eq!(tail, "const a = 1;\nconst b = 2;\nconst c = 3;");
            }
            other => panic!("wrong event: {other:?}"),
        }
    }

    /// The preview is a tail, not a copy of the file: it stays inside its cap,
    /// cuts on a character boundary, and keeps the newest text.
    #[test]
    fn the_progress_preview_keeps_only_the_latest_characters() {
        let mut text = "é".repeat(jynuu_core::config::OUTPUT_PROGRESS_TAIL_CHARS + 10);
        keep_tail(&mut text, jynuu_core::config::OUTPUT_PROGRESS_TAIL_CHARS);
        assert_eq!(text.chars().count(), jynuu_core::config::OUTPUT_PROGRESS_TAIL_CHARS);
        assert!(text.chars().all(|ch| ch == 'é'));

        let mut small = "abc".to_string();
        keep_tail(&mut small, 10);
        assert_eq!(small, "abc");
    }

    /// A new call starts from zero, and closing a call forgets its counters:
    /// a second file's progress must not report the first file's tokens.
    #[test]
    fn progress_belongs_to_the_call_that_is_open() {
        let (transport, sink) = transport();
        let budget = CallBudget {
            max_tokens: 12_000,
            thinking_budget: 0,
            effort: jynuu_core::ReasoningEffort::Medium,
        };
        let start = std::time::Instant::now();
        {
            let _first = transport.start_call("drafting", Some(1), &budget);
            transport.output_at("a.txt", "one", start);
            transport.output_at("a.txt", " two", start);
        }
        let _ = sink.take();
        assert_eq!(transport.progress.lock().unwrap().tokens, 0, "cleared when the call closed");

        let _second = transport.start_call("drafting", Some(2), &budget);
        transport.output_at("b.txt", "fresh", start);
        match sink.take().last() {
            Some(ServerEvent::AgentOutputProgress { target, tokens, chars, tail, .. }) => {
                assert_eq!(target, "b.txt");
                assert_eq!(*tokens, 1);
                assert_eq!(*chars, 5);
                assert_eq!(tail, "fresh");
            }
            other => panic!("wrong event: {other:?}"),
        }
    }
}
