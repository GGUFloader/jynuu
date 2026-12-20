//! Manual context controls: derived compaction, scoped memory actions and the
//! safe-boundary queue that runs them between model calls.
//!
//! Everything here is deterministic and never rewrites the transcript: manual
//! compaction rebuilds and records the derived checkpoint view plus the usage
//! numbers, pin/unpin/forget/supersede update that derived view, and an
//! explicit optional note (see `run_note`) is the only path that may make one
//! bounded model call - through the turn's own wrapped engine so it is metered
//! and admitted like any other call.

use crate::state::AppState;
use jynuu_agent::context::budget::margin_for;
use jynuu_agent::context::checkpoint::{
    annotate, apply_memory, checkpoint, memory_entries, records_from_run, render_checkpoint,
    Checkpoint, CheckpointScope, MemoryEdit, NoteContext, NoteOutcome, NoteSource, UserRecord,
};
use jynuu_agent::Transport;
use jynuu_core::config::{
    CHECKPOINT_TOKENS, CONTEXT_NOTE_EXCERPT_CHARS, CONTEXT_NOTE_MAX_SOURCES,
    CONTEXT_TARGET_PERCENT,
};
use jynuu_protocol::{ContextLayer, ContextUsage, MemoryAction, MemoryEntry, ServerEvent};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// What kind of request is waiting for the loop's next safe boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PendingKind {
    Compact,
    Memory,
    Note,
}

impl PendingKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Compact => "compact",
            Self::Memory => "memory",
            Self::Note => "note",
        }
    }
}

/// At most one queued request while a turn is decoding. The workspace it was
/// queued in travels with it: if the workspace changed before the boundary,
/// the request is discarded instead of acting on a different folder.
#[derive(Debug, Clone)]
pub struct PendingContext {
    pub kind: PendingKind,
    pub workspace: PathBuf,
    pub session_id: Option<String>,
    pub reason: String,
    pub entry_id: String,
    pub action: Option<MemoryAction>,
    pub text: Option<String>,
}

/// The result of one manual compaction or memory action.
#[derive(Debug, Clone)]
pub struct CompactOutcome {
    pub session_id: String,
    pub reason: String,
    pub message: String,
    pub changed: bool,
    pub usage: ContextUsage,
    pub entries: Vec<MemoryEntry>,
    pub revision: u64,
}

fn action_name(action: MemoryAction) -> &'static str {
    match action {
        MemoryAction::Pin => "pin",
        MemoryAction::Unpin => "unpin",
        MemoryAction::Forget => "forget",
        MemoryAction::Supersede => "supersede",
    }
}

fn emit(state: &Arc<AppState>, transport: Option<&Arc<Transport>>, event: ServerEvent) {
    match transport {
        Some(transport) => transport.emit(event),
        None => state.hub.broadcast(event),
    }
}

fn emit_usage(state: &Arc<AppState>, transport: Option<&Arc<Transport>>, usage: ContextUsage) {
    match transport {
        Some(transport) => transport.context_usage(usage),
        None => state.hub.broadcast(ServerEvent::ContextUsage { usage }),
    }
}

fn memory_edits(records: &[jynuu_store::MemoryRecord]) -> Vec<MemoryEdit> {
    records
        .iter()
        .filter_map(|record| {
            let action = match record.action.as_str() {
                "pin" => MemoryAction::Pin,
                "unpin" => MemoryAction::Unpin,
                "forget" => MemoryAction::Forget,
                "supersede" => MemoryAction::Supersede,
                _ => return None,
            };
            Some(MemoryEdit {
                entry_id: record.entry_id.clone(),
                action,
                text: record.text.clone(),
                source_id: record.source_id.clone(),
            })
        })
        .collect()
}

/// The checkpoint allowance clamped to the live window envelope.
fn checkpoint_allowance(window: Option<jynuu_llm::WindowInfo>) -> usize {
    let Some(window) = window else {
        return CHECKPOINT_TOKENS;
    };
    let fitted = window.per_sequence as usize;
    if fitted == 0 {
        return CHECKPOINT_TOKENS;
    }
    let margin = margin_for(fitted);
    let max_input = fitted.saturating_sub(margin);
    let target = max_input.saturating_mul(CONTEXT_TARGET_PERCENT) / 100;
    CHECKPOINT_TOKENS.min(target.max(64))
}

fn baseline_usage(
    window: Option<jynuu_llm::WindowInfo>,
    input: usize,
    revision: u64,
    reason: String,
) -> ContextUsage {
    match window {
        Some(window) => {
            let fitted = window.per_sequence as usize;
            let margin = margin_for(fitted);
            let max_input = fitted.saturating_sub(margin);
            let target = max_input.saturating_mul(CONTEXT_TARGET_PERCENT) / 100;
            ContextUsage {
                engine_revision: window.engine_revision,
                window: window.per_sequence,
                input,
                generation_reserved: 0,
                margin,
                target,
                headroom: max_input.saturating_sub(input),
                tokens_by_layer: vec![ContextLayer {
                    name: "checkpoint".to_string(),
                    tokens: input,
                }],
                count_method: "estimated".to_string(),
                checkpoint_revision: revision,
                recovered: false,
                reason,
                stale: true,
                pending: None,
            }
        }
        None => ContextUsage {
            input,
            checkpoint_revision: revision,
            count_method: "estimated".to_string(),
            reason,
            stale: true,
            ..ContextUsage::default()
        },
    }
}

fn same_workspace(left: &Path, right: &Path) -> bool {
    let left = left.canonicalize().unwrap_or_else(|_| left.to_path_buf());
    let right = right.canonicalize().unwrap_or_else(|_| right.to_path_buf());
    left == right
}

/// Rebuild and record the derived session checkpoint view at the transcript's
/// current revision, applying any recorded memory actions. No model call is
/// made and the transcript is never rewritten.
pub async fn compact_session(
    state: &Arc<AppState>,
    transport: Option<&Arc<Transport>>,
    session_id: &str,
    reason: &str,
) -> Result<CompactOutcome, String> {
    let previous_stored = state.store.load_checkpoint(session_id).map_err(|error| error.to_string())?;
    let previous: Option<Checkpoint> = previous_stored
        .as_ref()
        .and_then(|stored| serde_json::from_str(&stored.checkpoint_json).ok());
    let exchanges = state.store.list_exchanges(session_id).unwrap_or_default();
    let user: Vec<UserRecord> = exchanges
        .iter()
        .enumerate()
        .filter(|(_, exchange)| exchange.role == "user")
        .map(|(index, exchange)| UserRecord {
            id: exchange.id.clone(),
            order: index as u64 + 1,
            text: exchange.content.clone(),
        })
        .collect();
    let covered_through = exchanges
        .last()
        .map(|exchange| exchange.id.clone())
        .unwrap_or_default();
    let revision = (exchanges.len() as u64)
        .max(previous.as_ref().map(|view| view.revision).unwrap_or(0));
    let goal = previous.as_ref().map(|view| view.goal.clone()).unwrap_or_default();
    let mut records = records_from_run(
        &goal,
        None,
        None,
        &[],
        Vec::new(),
        user,
        &covered_through,
        previous.clone(),
        Vec::new(),
    );
    // `checkpoint()` carries outcomes, checks and tool counts from the previous
    // view when the new records are empty, but takes rollbacks from the
    // records directly: a manual compaction has no run state to read, so keep
    // the ones the checkpoint already knew.
    records.rolled_back = previous
        .as_ref()
        .map(|view| view.rolled_back.clone())
        .unwrap_or_default();
    let mut view = checkpoint(&records, &CheckpointScope::Session, revision);
    let memory = state.store.list_memory(session_id).unwrap_or_default();
    let applied = apply_memory(&mut view, &memory_edits(&memory));

    let window = state.manager.engine().await.map(|engine| engine.window());
    let allowance = checkpoint_allowance(window.clone());
    let rendered = match render_checkpoint(&view, allowance) {
        Ok(part) => part,
        Err(error) => {
            return Err(format!(
                "the derived memory does not fit the live envelope: {error}"
            ))
        }
    };
    let json = serde_json::to_string(&view).map_err(|error| error.to_string())?;
    let changed = previous.as_ref() != Some(&view);
    if changed {
        match state.store.replace_checkpoint(
            session_id,
            view.revision,
            &view.covered_through,
            &json,
        ) {
            Ok(jynuu_store::CheckpointCommit::Committed { .. }) => {}
            Ok(jynuu_store::CheckpointCommit::Stale { current }) => {
                return Err(format!("a newer checkpoint (revision {current}) is already stored"))
            }
            Ok(jynuu_store::CheckpointCommit::Rejected(why)) => return Err(why),
            Err(error) => return Err(error.to_string()),
        }
    }

    let active = view
        .entries
        .iter()
        .filter(|entry| entry.active && !entry.forgotten)
        .count();
    let pinned = view
        .entries
        .iter()
        .filter(|entry| entry.active && !entry.forgotten && entry.pinned)
        .count();
    let outcomes = view.outcomes.iter().filter(|item| item.current).count();
    let checks = view.checks.iter().filter(|item| item.current).count();
    let mut message = if changed {
        format!(
            "Compacted session memory at revision {} ({reason}): kept {active} \
             constraint/decision(s) ({pinned} pinned), {outcomes} outcome(s), {checks} \
             verification(s), {} invalidated source(s). The transcript is unchanged.",
            view.revision,
            view.invalidated.len()
        )
    } else {
        format!(
            "Session memory at revision {} is already compact ({reason}): kept {active} \
             constraint/decision(s) ({pinned} pinned), {outcomes} outcome(s), {checks} \
             verification(s). The transcript is unchanged.",
            view.revision
        )
    };
    if applied != Default::default() {
        message.push_str(&format!(" Memory: {}.", applied.describe()));
    }

    let mut usage = transport
        .and_then(|transport| transport.latest_usage())
        .or_else(|| state.hub.latest_usage())
        .unwrap_or_else(|| baseline_usage(window, rendered.tokens, view.revision, String::new()));
    usage.checkpoint_revision = view.revision;
    usage.stale = true;
    usage.pending = None;
    usage.reason = format!(
        "compacted session memory ({reason}): {} tokens kept",
        rendered.tokens
    );
    emit_usage(state, transport, usage.clone());
    emit(
        state,
        transport,
        ServerEvent::ContextCompacted {
            session_id: session_id.to_string(),
            reason: reason.to_string(),
            message: message.clone(),
            changed,
            usage: usage.clone(),
        },
    );

    Ok(CompactOutcome {
        session_id: session_id.to_string(),
        reason: reason.to_string(),
        message,
        changed,
        usage,
        entries: memory_entries(&view),
        revision: view.revision,
    })
}

/// Apply one scoped memory action (pin, unpin, forget, supersede) and rebuild
/// the derived view. The original transcript messages are never modified.
pub async fn apply_memory_action(
    state: &Arc<AppState>,
    transport: Option<&Arc<Transport>>,
    session_id: &str,
    action: MemoryAction,
    entry_id: &str,
    text: Option<&str>,
) -> Result<CompactOutcome, String> {
    let existing = state
        .store
        .load_checkpoint(session_id)
        .ok()
        .flatten()
        .and_then(|stored| serde_json::from_str::<Checkpoint>(&stored.checkpoint_json).ok());
    if existing.is_none() {
        compact_session(state, transport, session_id, "before memory action").await?;
    }
    let current = state
        .store
        .load_checkpoint(session_id)
        .ok()
        .flatten()
        .and_then(|stored| serde_json::from_str::<Checkpoint>(&stored.checkpoint_json).ok());
    let entry = current
        .as_ref()
        .and_then(|view| view.entries.iter().find(|entry| entry.id == entry_id).cloned());
    let resolved_text = text
        .map(str::to_string)
        .or_else(|| entry.as_ref().map(|entry| entry.text.clone()))
        .unwrap_or_default();
    let source_id = entry
        .as_ref()
        .map(|entry| entry.source_id.clone())
        .unwrap_or_else(|| "manual".to_string());
    let name = action_name(action);
    state
        .store
        .record_memory(session_id, entry_id, name, &resolved_text, &source_id)
        .map_err(|error| error.to_string())?;
    let outcome = compact_session(state, transport, session_id, &format!("memory action: {name}")).await?;
    let clipped = jynuu_core::json::clip(resolved_text.trim(), 80);
    let message = match action {
        MemoryAction::Pin => format!(
            "Pinned \"{clipped}\". It now appears first in the derived memory. The transcript is \
             unchanged."
        ),
        MemoryAction::Unpin => format!(
            "Unpinned \"{clipped}\". It keeps no priority now; the original message is still in \
             the transcript."
        ),
        MemoryAction::Forget => format!(
            "Forgot \"{clipped}\". The derived view no longer claims it and dependent items are \
             not current; the transcript is unchanged."
        ),
        MemoryAction::Supersede => format!(
            "Superseded \"{clipped}\" with \"{}\". The transcript is unchanged.",
            jynuu_core::json::clip(text.unwrap_or("").trim(), 80)
        ),
    };
    emit(
        state,
        transport,
        ServerEvent::MemoryUpdated {
            session_id: session_id.to_string(),
            entries: outcome.entries.clone(),
            message: message.clone(),
        },
    );
    Ok(outcome)
}

/// Queue at most one request while a turn is decoding; reject a second one
/// with a notice instead of building an invisible backlog.
async fn queue(state: &Arc<AppState>, pending: PendingContext) {
    let label = pending.kind.label();
    let queued = {
        let mut slot = state
            .pending_context
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if slot.is_some() {
            false
        } else {
            *slot = Some(pending);
            true
        }
    };
    if queued {
        if let Some(mut usage) = state.hub.latest_usage() {
            usage.pending = Some(label.to_string());
            state.hub.broadcast(ServerEvent::ContextUsage { usage });
        }
        state.hub.broadcast(ServerEvent::ProgressNotice {
            content: format!("Queued the context request ({label}) for the next safe boundary."),
            step: None,
        });
    } else {
        state.hub.broadcast(ServerEvent::ProgressNotice {
            content: "A context request is already queued; it will run at the next safe boundary."
                .to_string(),
            step: None,
        });
    }
}

/// Handle a manual compaction request: run it now when idle, queue it when a
/// turn is decoding.
pub async fn request_compact(
    state: &Arc<AppState>,
    session_id: Option<String>,
    reason: Option<String>,
) {
    let reason = reason
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "manual".to_string());
    let running = state.run.lock().await.as_ref().map(|run| run.session_id.clone());
    if let Some(running_session) = running {
        let session = session_id.or(running_session);
        let workspace = state.workspace().await;
        queue(
            state,
            PendingContext {
                kind: PendingKind::Compact,
                workspace,
                session_id: session,
                reason,
                entry_id: String::new(),
                action: None,
                text: None,
            },
        )
        .await;
        return;
    }
    let Some(session) = session_id else {
        state.hub.broadcast(ServerEvent::Error {
            message: "No session is open for compaction.".to_string(),
        });
        return;
    };
    if let Err(message) = compact_session(state, None, &session, &reason).await {
        state.hub.broadcast(ServerEvent::Error { message });
    }
}

/// Handle one manual memory action: apply it now when idle, queue it when a
/// turn is decoding.
pub async fn request_memory(
    state: &Arc<AppState>,
    session_id: Option<String>,
    action: MemoryAction,
    entry_id: String,
    text: Option<String>,
) {
    let name = action_name(action);
    let running = state.run.lock().await.as_ref().map(|run| run.session_id.clone());
    if let Some(running_session) = running {
        let session = session_id.or(running_session);
        let workspace = state.workspace().await;
        queue(
            state,
            PendingContext {
                kind: PendingKind::Memory,
                workspace,
                session_id: session,
                reason: format!("memory action: {name}"),
                entry_id,
                action: Some(action),
                text,
            },
        )
        .await;
        return;
    }
    let Some(session) = session_id else {
        state.hub.broadcast(ServerEvent::Error {
            message: "No session is open for a memory action.".to_string(),
        });
        return;
    };
    if let Err(message) =
        apply_memory_action(state, None, &session, action, &entry_id, text.as_deref()).await
    {
        state.hub.broadcast(ServerEvent::Error { message });
    }
}

/// Handle an explicit optional-note request: run now when idle, queue when a
/// turn is decoding.
pub async fn request_note(state: &Arc<AppState>, session_id: Option<String>) {
    let running = state.run.lock().await.as_ref().map(|run| run.session_id.clone());
    if let Some(running_session) = running {
        let session = session_id.or(running_session);
        let workspace = state.workspace().await;
        queue(
            state,
            PendingContext {
                kind: PendingKind::Note,
                workspace,
                session_id: session,
                reason: "explicit note request".to_string(),
                entry_id: String::new(),
                action: None,
                text: None,
            },
        )
        .await;
        return;
    }
    let Some(session) = session_id else {
        state.hub.broadcast(ServerEvent::Error {
            message: "No session is open for a note request.".to_string(),
        });
        return;
    };
    let workspace = state.workspace().await;
    let Some(raw) = state.manager.engine().await else {
        state.hub.broadcast(ServerEvent::Error {
            message: "No model is loaded, so no note can be written.".to_string(),
        });
        return;
    };
    let meter = jynuu_agent::meter::Meter::from_config();
    let metered: Arc<dyn jynuu_llm::InferenceEngine> = Arc::new(
        jynuu_agent::meter::MeteredEngine::new(raw, meter.clone()),
    );
    let engine: Arc<dyn jynuu_llm::InferenceEngine> = Arc::new(
        jynuu_agent::meter::AdmittingEngine::with_retry(metered, meter.clone(), None),
    );
    let transport = Arc::new(Transport::new(Arc::new(crate::state::HubSink {
        hub: state.hub.clone(),
    })));
    run_note(
        state,
        &transport,
        engine,
        meter.work_room(),
        &session,
        &workspace,
    )
    .await;
}

/// Run whatever is queued at the loop's next safe boundary. Called with the
/// turn's wrapped engine so a note is metered and admitted like any other call.
pub async fn run_pending(
    state: &Arc<AppState>,
    transport: &Arc<Transport>,
    engine: Arc<dyn jynuu_llm::InferenceEngine>,
    work_room: usize,
    session: Option<&str>,
    workspace: &Path,
) {
    let pending = state
        .pending_context
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .take();
    let Some(pending) = pending else {
        return;
    };
    if !same_workspace(&pending.workspace, workspace) {
        transport.notice("Discarded the queued context request: the workspace changed.");
        if let Some(mut usage) = transport
            .latest_usage()
            .or_else(|| state.hub.latest_usage())
        {
            usage.pending = None;
            transport.context_usage(usage);
        }
        return;
    }
    let session = pending
        .session_id
        .as_deref()
        .or(session)
        .map(str::to_string);
    let Some(session) = session else {
        transport.notice("No session is open for the queued context request.");
        return;
    };
    match pending.kind {
        PendingKind::Compact => {
            if let Err(message) =
                compact_session(state, Some(transport), &session, &pending.reason).await
            {
                transport.notice(format!("Context compaction failed: {message}"));
            }
        }
        PendingKind::Memory => {
            let action = pending.action.unwrap_or(MemoryAction::Pin);
            if let Err(message) = apply_memory_action(
                state,
                Some(transport),
                &session,
                action,
                &pending.entry_id,
                pending.text.as_deref(),
            )
            .await
            {
                transport.notice(format!("Memory action failed: {message}"));
            }
        }
        PendingKind::Note => {
            run_note(state, transport, engine, work_room, &session, workspace).await;
        }
    }
}

fn load_checkpoint(state: &Arc<AppState>, session_id: &str) -> Option<Checkpoint> {
    state
        .store
        .load_checkpoint(session_id)
        .ok()
        .flatten()
        .and_then(|stored| serde_json::from_str::<Checkpoint>(&stored.checkpoint_json).ok())
}

/// A bounded, workspace-contained excerpt of a file named by the checkpoint.
fn workspace_excerpt(workspace: &Path, relative: &str) -> Option<String> {
    let path = Path::new(relative);
    if relative.trim().is_empty() || path.is_absolute() || relative.contains("..") {
        return None;
    }
    let root = workspace.canonicalize().ok()?;
    let full = workspace.join(path).canonicalize().ok()?;
    if !full.starts_with(&root) || !full.is_file() {
        return None;
    }
    let text = std::fs::read_to_string(&full).ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(jynuu_core::json::clip(trimmed, CONTEXT_NOTE_EXCERPT_CHARS))
}

/// Select at most a handful of current, bounded sources for an optional note.
/// Pinned user facts come first, then other current facts, then the files and
/// records the checkpoint already names. Nothing outside the checkpoint or the
/// workspace is read, and no source may exceed the excerpt cap.
fn note_sources(view: &Checkpoint, workspace: &Path) -> (Vec<String>, Vec<NoteSource>) {
    let mut selected: Vec<String> = Vec::new();
    let mut sources: Vec<NoteSource> = Vec::new();
    let mut add = |reference: String, path: Option<String>, excerpt: String| -> bool {
        if selected.len() >= CONTEXT_NOTE_MAX_SOURCES {
            return false;
        }
        let excerpt = jynuu_core::json::clip(excerpt.trim(), CONTEXT_NOTE_EXCERPT_CHARS);
        if excerpt.is_empty() || selected.iter().any(|item| item == &reference) {
            return true;
        }
        selected.push(reference.clone());
        sources.push(NoteSource {
            reference,
            path,
            excerpt,
        });
        true
    };

    let mut entries: Vec<&jynuu_agent::context::checkpoint::Entry> = view
        .entries
        .iter()
        .filter(|entry| entry.active && !entry.forgotten)
        .collect();
    entries.sort_by_key(|entry| (!entry.pinned, entry.source_order));
    for entry in entries {
        let added = add(
            format!("entry:{}", entry.id),
            None,
            format!("{}: {}", entry.kind.label(), entry.text.trim()),
        );
        if !added {
            break;
        }
    }

    for outcome in view.outcomes.iter().filter(|item| item.current) {
        if let Some(path) = outcome.path.as_deref() {
            if let Some(excerpt) = workspace_excerpt(workspace, path) {
                let normalized = path.replace('\\', "/");
                if !add(
                    format!("file:{normalized}"),
                    Some(normalized),
                    excerpt,
                ) {
                    break;
                }
            }
        }
    }
    for check in view.checks.iter().filter(|item| item.current) {
        if let Some(path) = check.path.as_deref() {
            if let Some(excerpt) = workspace_excerpt(workspace, path) {
                let normalized = path.replace('\\', "/");
                if !add(
                    format!("file:{normalized}"),
                    Some(normalized),
                    excerpt,
                ) {
                    break;
                }
            }
        }
    }
    for outcome in view.outcomes.iter().filter(|item| item.current) {
        let evidence = if outcome.evidence.trim().is_empty() {
            String::new()
        } else {
            format!(": {}", outcome.evidence.trim())
        };
        if !add(
            format!("outcome:{}", outcome.id),
            outcome.path.clone().map(|path| path.replace('\\', "/")),
            format!("{} ({}{})", outcome.text.trim(), outcome.state, evidence),
        ) {
            break;
        }
    }
    for check in view.checks.iter().filter(|item| item.current) {
        let evidence = if check.evidence.is_empty() {
            String::new()
        } else {
            format!(": {}", check.evidence.join("; "))
        };
        if !add(
            format!("check:{}", check.id),
            check.path.clone().map(|path| path.replace('\\', "/")),
            format!("{} ({}{})", check.text.trim(), check.status, evidence),
        ) {
            break;
        }
    }
    (selected, sources)
}

/// The explicit optional-note request. Disabled by default; when enabled it
/// makes at most one bounded, source-linked call through the wrapped engine,
/// validates the result against the checkpoint revision and selected sources,
/// and stores it separately from the authoritative memory.
async fn run_note(
    state: &Arc<AppState>,
    transport: &Arc<Transport>,
    engine: Arc<dyn jynuu_llm::InferenceEngine>,
    work_room: usize,
    session_id: &str,
    workspace: &Path,
) {
    let emit_skipped = |message: String| {
        transport.emit(ServerEvent::ContextNote {
            session_id: session_id.to_string(),
            note: None,
            message,
        });
    };
    let policy = *state
        .context_policy
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if !policy.semantic_notes {
        emit_skipped(
            "Optional context notes are disabled; deterministic memory was kept.".to_string(),
        );
        return;
    }
    if policy.background_inference {
        emit_skipped(
            "Optional context notes are skipped: background inference is not allowed.".to_string(),
        );
        return;
    }
    if work_room == 0 {
        emit_skipped(
            "Skipped the optional note: no spare work room remains before the reserved answer \
             call."
                .to_string(),
        );
        return;
    }
    let mut view = load_checkpoint(state, session_id);
    if view.is_none() {
        if let Err(message) =
            compact_session(state, Some(transport), session_id, "before note request").await
        {
            emit_skipped(format!(
                "Skipped the optional note: session memory could not be derived: {message}"
            ));
            return;
        }
        view = load_checkpoint(state, session_id);
    }
    let Some(view) = view else {
        emit_skipped(
            "Skipped the optional note: no readable session memory to annotate.".to_string(),
        );
        return;
    };
    let (selected_refs, sources) = note_sources(&view, workspace);
    if selected_refs.is_empty() {
        emit_skipped(
            "Skipped the optional note: no current source was selected to cite.".to_string(),
        );
        return;
    }
    let effort = *state
        .effort
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let outcome = annotate(
        &engine,
        NoteContext {
            checkpoint: &view,
            sources: &sources,
            policy: &policy,
            effort,
        },
        view.revision,
        &selected_refs,
        work_room,
    )
    .await;
    match outcome {
        NoteOutcome::Skipped(reason) => emit_skipped(reason),
        NoteOutcome::Note(note) => {
            let current = load_checkpoint(state, session_id).map(|view| view.revision);
            if current != Some(note.checkpoint_revision) {
                emit_skipped(format!(
                    "Discarded the optional note: the checkpoint revision changed while it was \
                     being written (note revision {}, stored revision {}).",
                    note.checkpoint_revision,
                    current
                        .map(|value| value.to_string())
                        .unwrap_or_else(|| "none".to_string())
                ));
                return;
            }
            let json = match serde_json::to_string(&note) {
                Ok(json) => json,
                Err(error) => {
                    emit_skipped(format!("Could not store the optional note: {error}"));
                    return;
                }
            };
            if let Err(error) = state
                .store
                .save_note(session_id, note.checkpoint_revision, &json)
            {
                emit_skipped(format!("Could not store the optional note: {error}"));
                return;
            }
            transport.emit(ServerEvent::ContextNote {
                session_id: session_id.to_string(),
                message: format!(
                    "Wrote one optional note at checkpoint revision {} from {} source(s). It is \
                     stored separately and is not an authoritative fact.",
                    note.checkpoint_revision,
                    note.sources.len()
                ),
                note: Some(note),
            });
        }
    }
}
