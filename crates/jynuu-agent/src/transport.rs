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
}

#[derive(Clone, Debug)]
struct ActiveCall {
    id: String,
    step: Option<usize>,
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
            self.emit(ServerEvent::AgentCallEnded { call_id: call.id });
        }
    }

    fn finish_call(&self, call_id: &str) {
        let mut active = self.active.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if active.as_ref().map(|call| call.id == call_id).unwrap_or(false) {
            *active = None;
            drop(active);
            self.emit(ServerEvent::AgentCallEnded { call_id: call_id.to_string() });
        }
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

    pub fn tool_result(
        &self,
        content: impl Into<String>,
        tool: &str,
        success: bool,
        result: Option<String>,
        error: Option<String>,
        document: Option<DocumentRef>,
    ) {
        self.emit(ServerEvent::ProgressToolResult {
            content: content.into(),
            tool: tool.to_string(),
            success,
            result,
            error,
            document,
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
}
