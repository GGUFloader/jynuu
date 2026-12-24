//! The WebSocket: the UI's only live channel.
//!
//! One socket carries tokens, the plan, the timeline, approvals and the
//! terminal `message_complete`. The vocabulary is `jynuu-protocol`'s, so a
//! field cannot be renamed on one side without the other failing to compile.

use crate::state::{AppState, HubSink, Running};
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::response::IntoResponse;
use jynuu_agent::{
    Agent, AgentRun, ApprovalGate, ApprovalRequest, DenyAll, ToolRegistry, Transport,
};
use jynuu_core::config::ReasoningEffort;
use jynuu_core::presets;
use jynuu_llm::ChatMessage;
use jynuu_protocol::{ClientEvent, ServerEvent, TaskAction};
use futures_util::{FutureExt, SinkExt, StreamExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

pub async fn upgrade(
    State(state): State<Arc<AppState>>,
    ws: WebSocketUpgrade,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle(state, socket))
}

async fn handle(state: Arc<AppState>, socket: WebSocket) {
    let (mut sender, mut receiver) = socket.split();
    let (id, mut events) = state.hub.register().await;

    // The first event on every socket is which model is loaded, whether or not
    // it changed while nobody was listening. Startup auto-load finishes after
    // the window's first paint, and a broadcast that arrives before a socket
    // exists is a broadcast nobody received - the window then reported "No
    // model loaded" for the rest of the session about a model that was running
    // the whole time.
    let hello = ServerEvent::ModelStatus {
        status: state.manager.status().await,
    };
    if let Ok(text) = serde_json::to_string(&hello) {
        if sender.send(Message::Text(text.into())).await.is_err() {
            state.hub.unregister(id).await;
            return;
        }
    }
    // Every task this install knows about, once, before the socket joins the
    // hub. A window that reopened after a crash has to draw the tasks that were
    // running when it closed, and an event stream only carries what happens
    // next.
    let snapshot = ServerEvent::TasksSnapshot { tasks: state.tasks.snapshot() };
    if let Ok(text) = serde_json::to_string(&snapshot) {
        if sender.send(Message::Text(text.into())).await.is_err() {
            state.hub.unregister(id).await;
            return;
        }
    }

    // Outbound: hub events, a heartbeat, and nothing else.
    let outbound = tokio::spawn(async move {
        let mut heartbeat = tokio::time::interval(Duration::from_secs(15));
        heartbeat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                event = events.recv() => {
                    let Some(event) = event else { break };
                    let Ok(text) = serde_json::to_string(&event) else { continue };
                    if sender.send(Message::Text(text.into())).await.is_err() {
                        break;
                    }
                }
                _ = heartbeat.tick() => {
                    let event = ServerEvent::Heartbeat {
                        ts: chrono::Utc::now().timestamp_millis() as f64 / 1000.0,
                    };
                    let Ok(text) = serde_json::to_string(&event) else { continue };
                    if sender.send(Message::Text(text.into())).await.is_err() {
                        break;
                    }
                }
            }
        }
    });

    // Inbound.
    while let Some(message) = receiver.next().await {
        let text = match message {
            Ok(Message::Text(text)) => text.to_string(),
            Ok(Message::Close(_)) => break,
            Ok(Message::Ping(_)) | Ok(Message::Pong(_)) => continue,
            Ok(Message::Binary(_)) => continue,
            Err(_) => break,
        };
        let Ok(event) = serde_json::from_str::<ClientEvent>(&text) else {
            state.hub.broadcast(ServerEvent::Error {
                message: format!("unreadable event: {}", jynuu_core::json::clip(&text, 300)),
            });
            continue;
        };
        match event {
            ClientEvent::Ping {} => {
                state.hub.broadcast(ServerEvent::Pong {
                    ts: chrono::Utc::now().timestamp_millis() as f64 / 1000.0,
                });
            }
            ClientEvent::Stop {} => {
                if let Some(running) = state.run.lock().await.as_ref() {
                    running.cancel.cancel();
                }
            }
            ClientEvent::ApprovalResponse { id, allowed, edits } => {
                state.hub.resolve_approval(&id, allowed, edits).await;
            }
            ClientEvent::TaskControl { task_id, action } => {
                match state.tasks.control(&task_id, action) {
                    Ok(Some(view)) => {
                        state.hub.broadcast(ServerEvent::TaskUpdated { task: view });
                    }
                    Ok(None) => {}
                    Err(message) => {
                        state.hub.broadcast(ServerEvent::Error { message });
                    }
                }
                // A resume is the one verb that starts work. It runs only when
                // every job still owed a run is a call the registry can make:
                // a job the controller has not decided yet is left to the next
                // turn, and the task stays `Running` rather than being failed
                // for a decision nobody has asked for yet.
                if action == TaskAction::Resume && state.tasks.can_run_without_model(&task_id) {
                    let executor = task_executor(&state).await;
                    let workspace = state.workspace().await;
                    let config = jynuu_agent::task::SchedulerConfig {
                        workers: jynuu_core::config::TASK_WORKERS,
                        root: Some(state.tasks.root().to_path_buf()),
                    };
                    if let Err(message) =
                        state.tasks.start(&task_id, executor, config, workspace)
                    {
                        state.hub.broadcast(ServerEvent::Error { message });
                    }
                }
            }
            ClientEvent::DocumentFocus { path, anchor } => {
                let root = state.workspace().await;
                let focus = if path.trim().is_empty() {
                    None
                } else {
                    match jynuu_agent::tools::sandbox::resolve_document(&root, &[], &path) {
                        Ok(resolved) if resolved.is_file() => Some(resolved),
                        Ok(_) => {
                            state.hub.broadcast(ServerEvent::Error {
                                message: format!("not a file in the workspace: {path}"),
                            });
                            continue;
                        }
                        Err(error) => {
                            state.hub.broadcast(ServerEvent::Error {
                                message: error.to_string(),
                            });
                            continue;
                        }
                    }
                };
                *state.focused.lock().await = focus.clone();
                state.hub.broadcast(ServerEvent::DocumentFocused {
                    path: focus
                        .as_ref()
                        .map(|path| path.to_string_lossy().to_string())
                        .unwrap_or_default(),
                    anchor,
                });
            }
            ClientEvent::CompactContext { session_id, reason } => {
                crate::context_control::request_compact(&state, session_id, reason).await;
            }
            ClientEvent::MemoryAction { action, session_id, entry_id, text } => {
                crate::context_control::request_memory(&state, session_id, action, entry_id, text)
                    .await;
            }
            ClientEvent::AnnotateContext { session_id } => {
                crate::context_control::request_note(&state, session_id).await;
            }
            ClientEvent::AgentStart {
                message,
                workspace,
                session_id,
                preset,
                active_tools,
                deck_type,
                doc_type,
                system_prompt,
                temperature,
                max_tokens,
                reasoning_effort,
                model_path,
                full_access,
                resume,
                ..
            } => {
                start_run(
                    state.clone(),
                    StartPayload {
                        message,
                        workspace,
                        session_id,
                        preset,
                        active_tools,
                        deck_type,
                        doc_type,
                        system_prompt,
                        temperature,
                        max_tokens,
                        reasoning_effort,
                        model_path,
                        full_access,
                        resume,
                    },
                )
                .await;
            }
        }
    }

    state.hub.unregister(id).await;
    outbound.abort();
}

/// A model path on the request: blank means "whatever is already loaded", the
/// mock engine refuses one, and a path that is not there is named rather than
/// quietly ignored.
fn requested_model(raw: Option<&str>, mock: bool) -> Result<Option<PathBuf>, String> {
    let Some(raw) = raw.map(str::trim).filter(|raw| !raw.is_empty()) else {
        return Ok(None);
    };
    if mock {
        return Err(
            "the mock engine ignores a model path; unset JYNUU_MOCK_MODEL to load a model"
                .to_string(),
        );
    }
    let path = PathBuf::from(raw);
    if !path.is_file() {
        return Err(format!("model file not found: {}", path.display()));
    }
    Ok(Some(path))
}

/// The documents a turn is handed: the ones the message names, plus the one the
/// reading pane has open. Only real files are handed over, and a file named
/// twice is handed over once.
fn documents_for_run(message: &str, workspace: &Path, focus: Option<&Path>) -> Vec<PathBuf> {
    let mut documents = jynuu_agent::named_in_text(message, workspace);
    if let Some(focus) = focus.filter(|path| path.is_file()) {
        if !documents.iter().any(|path| path == focus) {
            documents.push(focus.to_path_buf());
        }
    }
    documents
}

/// The single way a turn ends without an engine: the same error on the timeline
/// and in the terminal message, so a reader never sees one without the other.
fn fail(transport: &Transport, message_id: &str, error: String) {
    transport.error(error.clone());
    transport.emit(ServerEvent::MessageComplete {
        message_id: message_id.to_string(),
        content: error,
        tokens_used: 0,
        duration_ms: 0,
        cancelled: false,
        paused: false,
        plan: None,
        plan_goal: None,
    });
}

struct StartPayload {
    message: String,
    workspace: Option<String>,
    session_id: Option<String>,
    preset: Option<String>,
    active_tools: Option<Vec<String>>,
    deck_type: Option<String>,
    doc_type: Option<String>,
    system_prompt: Option<String>,
    temperature: f64,
    max_tokens: usize,
    reasoning_effort: Option<String>,
    model_path: Option<String>,
    /// The user granted this turn unasked access to the workspace folder.
    full_access: bool,
    /// Continue the newest unfinished run of this session.
    resume: bool,
}

async fn start_run(state: Arc<AppState>, payload: StartPayload) {
    try_start_run(state, payload, None, true).await;
}

/// Take the run slot and start one turn.
///
/// `claim` is a background command whose delivery is claimed only once the slot
/// is held, so a result another path already handed over - a `wait` call, the
/// running loop's own drain - never starts a second turn for it. `announce`
/// says whether a busy slot is the user's problem, and so gets a message naming
/// what is running, or an ordinary race that stays quiet and leaves the result
/// for the end-of-turn drain.
async fn try_start_run(
    state: Arc<AppState>,
    payload: StartPayload,
    claim: Option<String>,
    announce: bool,
) -> bool {
    {
        let mut slot = state.run.lock().await;
        let busy = slot
            .as_ref()
            .map(|running| jynuu_core::json::clip(&running.message, 80));
        if let Some(busy) = busy {
            // The guard is still held here; drop it before broadcasting so a
            // listener cannot deadlock against this lock.
            drop(slot);
            if announce {
                state.hub.broadcast(ServerEvent::Error {
                    message: format!(
                        "A run is already working on \"{busy}\". Stop it before starting another."
                    ),
                });
            }
            return false;
        }
        if let Some(id) = claim.as_deref() {
            if !state.background.claim_delivery(id) {
                return false;
            }
        }
        *slot = Some(Running {
            cancel: CancellationToken::new(),
            message: payload.message.clone(),
            session_id: payload.session_id.clone(),
        });
    }

    let cancel = {
        let slot = state.run.lock().await;
        slot.as_ref().map(|running| running.cancel.clone()).unwrap_or_default()
    };

    // The id is minted before the turn starts, not inside it, so the panic path
    // can close the message the client is waiting on.
    let message_id = format!("msg_{}", uuid::Uuid::new_v4().simple());
    tokio::spawn(with_run_slot(
        state.clone(),
        message_id.clone(),
        run_turn(state.clone(), payload, cancel, message_id),
    ));
    true
}

/// Resume a session for a background command that settled and nobody
/// collected.
///
/// A turn that is already running collects the result itself at its next
/// action, and the end-of-turn drain picks up whatever settled after that, so
/// a busy slot is left alone rather than answered with a refusal. A command
/// started outside a conversation has nothing to resume: it is claimed so the
/// drain stops seeing it, and the window already has its event.
pub(crate) async fn resume_for_background(
    state: Arc<AppState>,
    job: jynuu_agent::BackgroundFinished,
) {
    let Some(session_id) = job.session_id.clone() else {
        state.background.claim_delivery(&job.id);
        return;
    };
    let payload = StartPayload {
        message: job.message.clone(),
        workspace: Some(job.workspace.display().to_string()),
        session_id: Some(session_id),
        preset: None,
        active_tools: None,
        deck_type: None,
        doc_type: None,
        system_prompt: None,
        temperature: 1.0,
        max_tokens: jynuu_core::config::MAX_TOKENS,
        reasoning_effort: None,
        model_path: None,
        // The grant is per message and never standing: a turn nobody typed
        // does not inherit the right to run commands unasked.
        full_access: false,
        resume: false,
    };
    try_start_run(state, payload, Some(job.id.clone()), false).await;
}

/// Deliver a settled background command on its own task.
///
/// A plain function, not an `async` one: the end-of-turn drain calls it, and a
/// turn is started by what it spawns, so an awaited version would make the
/// turn's own future part of the type that starts it.
fn spawn_background_resume(state: Arc<AppState>, job: jynuu_agent::BackgroundFinished) {
    tokio::spawn(async move {
        resume_for_background(state, job).await;
    });
}

/// Run one turn and release the run slot whatever happens.
///
/// A panic in the turn used to strand the slot: the task died before the clear,
/// and every later turn answered "A run is already working on ..." until the
/// app restarted. The turn is caught so the slot is released either way, then
/// the panic is resumed, so it stays visible as a panic rather than swallowed.
///
/// Releasing the slot is not enough on its own. The client ends a turn on
/// `MessageComplete` and on nothing else, so a panic left the window spinning
/// on a run that no longer existed - the turn never completed and nothing said
/// why. The id is here for that: the run is closed and the reason is logged and
/// shown before the panic is resumed.
async fn with_run_slot(
    state: Arc<AppState>,
    message_id: String,
    turn: impl std::future::Future<Output = ()>,
) {
    let outcome = std::panic::AssertUnwindSafe(turn).catch_unwind().await;
    *state.run.lock().await = None;
    // A background command that settled after the loop's last drain, or while
    // the planned path was running, is delivered now that the slot is free.
    // One turn at most: it collects the rest of its own session's results at
    // its next action, and another session's job waits for that turn to end.
    //
    // Spawned through a plain function on purpose. Awaiting the resume here
    // would put this future's own type inside itself - the resume starts a
    // turn, and a turn ends here - and that cycle stops rustc from computing
    // either opaque type.
    if let Some(job) = state.background.next_undelivered() {
        spawn_background_resume(state.clone(), job);
    }
    if let Err(payload) = outcome {
        // `&*` matters: `&payload` is a `Box`, and a `Box` is itself `'static`
        // and therefore itself an `Any`, so downcasting it finds nothing. The
        // message is in what the box points at.
        let reason = panic_reason(&*payload);
        tracing::error!("the turn stopped on a panic: {reason}");
        state.hub.broadcast(ServerEvent::Error {
            message: format!("The run stopped on an internal error: {reason}"),
        });
        state.hub.broadcast(ServerEvent::MessageComplete {
            message_id,
            content: format!(
                "The run stopped on an internal error, so it did not finish.\n\n{reason}"
            ),
            tokens_used: 0,
            duration_ms: 0,
            cancelled: false,
            paused: false,
            plan: None,
            plan_goal: None,
        });
        std::panic::resume_unwind(payload);
    }
}

/// What a panic payload says, when it says anything a person can read.
fn panic_reason(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|text| text.to_string())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "no message".to_string())
}

async fn run_turn(
    state: Arc<AppState>,
    payload: StartPayload,
    cancel: CancellationToken,
    message_id: String,
) {
    // History from the store, oldest first, cut to what one call can replay.
    // The durable session checkpoint carries grounded constraints, outcomes and
    // verification up to its coverage cursor; the recent verbatim tail starts
    // strictly after that cursor, so an exchange is never replayed twice. Only
    // user/assistant text is replayed - stored thinking is never returned.
    //
    // This is read before the question below is written, so the turn's own
    // message is not replayed back to the model as history as well as being
    // the message it is answering.
    // How much of the session one call can replay. Read from the loaded model
    // rather than from a constant: the budget exists to keep the prompt inside
    // the context, and a 7B's context is not a 35B's.
    let budget = state
        .manager
        .profile()
        .await
        .map(|profile| profile.tier.history_chars())
        .unwrap_or(jynuu_core::config::HISTORY_BUDGET_CHARS);

    let mut history: Vec<ChatMessage> = Vec::new();
    if let Some(id) = payload.session_id.as_deref() {
        if let Some(view) = state
            .store
            .load_checkpoint(id)
            .ok()
            .flatten()
            .and_then(|stored| {
                serde_json::from_str::<jynuu_agent::context::checkpoint::Checkpoint>(
                    &stored.checkpoint_json,
                )
                .ok()
            })
        {
            if let Ok(part) = jynuu_agent::context::checkpoint::render_checkpoint(
                &view,
                jynuu_core::config::CHECKPOINT_TOKENS,
            ) {
                if !part.text.trim().is_empty() {
                    history.push(ChatMessage::user(part.text));
                }
            }
        }
        let page = state
            .store
            .recent_exchanges(id, None, budget * 4)
            .unwrap_or_default();
        history.extend(page.messages.into_iter().map(|message| ChatMessage {
            role: message.role,
            content: message.content,
        }));
    }
    let history: Vec<ChatMessage> = jynuu_agent::history_within_budget(history, budget);

    // The question is recorded before anything that can refuse it. It used to
    // be written after `agent.run`, so every early return below - no engine
    // loaded, a refused model path, a failed load - left a session holding
    // nothing and titled "New conversation" forever. Six of twelve sessions on
    // a real install were those orphans. Writing it here also means a turn
    // that fails still shows what was asked.
    if let Some(session_id) = payload.session_id.as_deref() {
        let _ = state.store.append_message(
            session_id,
            "user",
            &payload.message,
            None,
            None,
            &serde_json::json!([]),
        );
    }

    let workspace = match payload.workspace.as_deref().map(std::path::PathBuf::from) {
        Some(path) if path.is_dir() => path,
        // No per-turn override: follow the live root, which the picker can
        // change between turns.
        _ => state.workspace().await,
    };

    // The mode is read, never fixed.
    //
    // `code_workspace` is read even when the mode is pinned: a pinned deck mode
    // in a folder of source code still has to keep the shell, or the user
    // pinned a mode and lost the tool the other half of their work needs.
    let code_workspace = jynuu_core::modes::workspace_has_code(&workspace);
    let (mode, mode_source) = match payload.preset.as_deref() {
        Some(preset) if preset != "auto" && presets::get(preset).is_some() => {
            (preset.to_string(), "pinned".to_string())
        }
        _ => {
            let resolved = jynuu_core::modes::resolve_mode(
                &workspace,
                &payload.message,
                payload.session_id.as_deref(),
            );
            (resolved.mode, resolved.source)
        }
    };
    let preset = presets::get(&mode).unwrap_or_else(presets::default_preset);
    jynuu_core::modes::remember_mode(payload.session_id.as_deref(), &mode);

    let sink = Arc::new(HubSink { hub: state.hub.clone() });
    // The turn's work is also a durable task: the sink writes the plan and each
    // finished step into the store as it goes, so a window that closes - or a
    // process that dies - leaves something that can be resumed rather than only
    // a transcript.
    let sink = Arc::new(crate::recorder::TaskRecorder::new(
        sink,
        state.tasks.clone(),
        payload.session_id.clone().unwrap_or_default(),
        payload.message.clone(),
    ));
    let transport = Arc::new(Transport::new(sink));

    // Publish every admitted measurement and install the safe-boundary hook
    // that runs at most one queued context request between model calls.
    let hook_state = state.clone();
    let hook_transport = transport.clone();
    let hook_session = payload.session_id.clone();
    let hook_workspace = workspace.clone();
    transport.set_boundary_hook(Arc::new(
        move |engine: Arc<dyn jynuu_llm::InferenceEngine>,
              work_room: usize|
              -> jynuu_agent::BoundaryFuture {
            let state = hook_state.clone();
            let transport = hook_transport.clone();
            let session = hook_session.clone();
            let workspace = hook_workspace.clone();
            Box::pin(async move {
                crate::context_control::run_pending(
                    &state,
                    &transport,
                    engine,
                    work_room,
                    session.as_deref(),
                    &workspace,
                )
                .await;
            })
        },
    ));
    if let Some(session_id) = payload.session_id.as_deref() {
        let revision = state
            .store
            .load_checkpoint(session_id)
            .ok()
            .flatten()
            .map(|stored| stored.revision)
            .unwrap_or(0);
        transport.set_checkpoint_revision(revision);
    }

    // A grant the transcript does not record is a grant nobody can audit
    // later. The turn says, in its own timeline, that it ran unasked and in
    // which folder - the folder is the whole scope of the grant, so it is named.
    if payload.full_access {
        transport.notice(format!(
            "Full access is on for this turn: commands and git changes in {} run without asking.",
            workspace.display()
        ));
    }

    // The thinking level is the user's, per message. A value the template would
    // reject is refused here with the setting named, rather than reaching
    // llama-server and coming back as a Jinja error about a variable nobody
    // chose. `None` - a client that predates the control - falls back to the
    // configured default.
    let reasoning_effort = match payload.reasoning_effort.as_deref() {
        None => state.config.reasoning_effort,
        Some(raw) => match ReasoningEffort::from_wire(raw) {
            Some(effort) => effort,
            None => {
                fail(
                    &transport,
                    &message_id,
                    format!(
                        "\"{raw}\" is not a thinking level. Choose one of: off, low, medium, xhigh."
                    ),
                );
                return;
            }
        },
    };

    // A model path on the request is a request to switch engines, not a
    // suggestion: honour it before the turn reads the engine, and report a
    // refusal the same way the missing-model path does.
    match requested_model(payload.model_path.as_deref(), state.config.mock_model) {
        Ok(Some(path)) => {
            if let Err(error) = state.manager.load(Some(path)).await {
                fail(&transport, &message_id, error.to_string());
                return;
            }
        }
        Ok(None) => {}
        Err(error) => {
            fail(&transport, &message_id, error);
            return;
        }
    }

    let engine = match state.manager.engine().await {
        Some(engine) => engine,
        None => {
            let error = if state.config.mock_model {
                "the mock engine failed to start".to_string()
            } else {
                jynuu_llm::missing_model_message(&state.config)
            };
            fail(&transport, &message_id, error);
            return;
        }
    };

    // The focus is read once, so a pane that changes mid-turn cannot split the
    // documents the run was handed from the focus its tools resolve against.
    let focus = state.focused.lock().await.clone();
    let documents = documents_for_run(&payload.message, &workspace, focus.as_deref());

    // The class decides the level this turn plans at, and the level is part of
    // the prompt. Remembering it here is what lets the next warm read the right
    // prefix - a warm at the wrong level re-reads the whole system message.
    *state
        .class
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = jynuu_agent::class_for(
        &payload.message,
        !documents.is_empty(),
        (mode_source == "remembered").then_some(mode.as_str()),
    );

    {
        let mut registry: tokio::sync::RwLockWriteGuard<'_, ToolRegistry> =
            state.registry.write().await;
        registry.set_workspace(workspace.clone());
        if let Some(requested) = payload.active_tools.as_deref() {
            registry.apply_requested(requested);
        }
        registry.set_model(Some(engine.clone()));
        registry.set_transport(Some(transport.clone()));
        registry.set_reasoning_effort(reasoning_effort);
        registry.set_handed_over(documents.clone());
        registry.set_focused_document(focus);
        // `wait` and `cancel` only reach the background commands this
        // conversation started, and the loop drains the same registry the
        // finish hook resumes from - one registry, so a result is claimed by
        // whichever of the two sees it first and by nothing else.
        registry.set_background(state.background.clone());
        registry.set_session_id(payload.session_id.clone());
    }
    // Remember the level for the next warm: it is part of the prompt, so a
    // warm at the level this turn did not use would re-read the whole system
    // message to no purpose.
    *state
        .effort
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = reasoning_effort;
    let registry = Arc::new(state.registry.read().await.clone());

    let gate: Arc<dyn ApprovalGate> = if state.hub.has_sockets() {
        Arc::new(SocketGate {
            hub: state.hub.clone(),
            transport: transport.clone(),
        })
    } else {
        Arc::new(DenyAll)
    };

    let agent = Agent {
        engine: engine.clone(),
        registry,
        transport: transport.clone(),
        gate,
        cancel: cancel.clone(),
    };

    // A run lives under `data_dir`, never in the workspace. `resume` adopts the
    // newest unfinished run of this session; anything else mints a new one. A
    // resume with nothing to resume is an ordinary turn, and says so rather
    // than silently starting over.
    let runs_root = jynuu_agent::run_state::root(&state.config.data_dir);
    let mut run_state = if payload.resume {
        match jynuu_agent::run_state::newest_unfinished(&runs_root, payload.session_id.as_deref())
        {
            Some(found) => Some(jynuu_agent::run_state::Active::new(runs_root.clone(), found)),
            None => {
                transport.notice(
                    "There is no unfinished run to resume in this conversation, so this is a new \
                     turn."
                        .to_string(),
                );
                None
            }
        }
    } else {
        None
    };
    if run_state.is_none() {
        jynuu_agent::run_state::prune_default(&runs_root);
        let state = jynuu_agent::run_state::RunState::begin(
            format!("run_{}", uuid::Uuid::new_v4().simple()),
            payload.session_id.clone(),
            &payload.message,
        );
        run_state = Some(jynuu_agent::run_state::Active::new(runs_root, state));
    }
    let checkpoint_run_id = run_state
        .as_ref()
        .map(|active| active.state.run_id.clone());

    let run = AgentRun {
        message: payload.message.clone(),
        history,
        preset,
        mode: mode.clone(),
        mode_source: mode_source.clone(),
        workspace: workspace.clone(),
        data_dir: Some(state.config.data_dir.clone()),
        session_id: payload.session_id.clone(),
        max_tokens: payload.max_tokens,
        temperature: Some(payload.temperature),
        reasoning_effort,
        system_prompt: payload.system_prompt.clone(),
        documents,
        deck_type: payload.deck_type.clone(),
        doc_type: payload.doc_type.clone(),
        requested_tools: payload.active_tools.clone(),
        code_workspace,
        full_access: payload.full_access,
        run: run_state,
        // The real turn takes the configured ceilings. The override exists for
        // tests and the benchmark, which need a turn to stop on demand.
        call_ceiling: None,
    };

    let result = agent.run_loop(run).await;

    // The mode is settled by now, so it is recorded here. The question itself
    // was written before the turn could fail - see the top of `run_turn`.
    if let Some(session_id) = payload.session_id.as_deref() {
        let _ = state.store.set_mode(session_id, &mode);
    }

    match result {
        Ok(result) => {
            state.manager.record_decode_tps(None);
            if let Some(session_id) = payload.session_id.as_deref() {
                let steps = serde_json::to_value(&result.steps).unwrap_or(serde_json::json!([]));
                if let Ok(saved) = state.store.append_message(
                    session_id,
                    "assistant",
                    &result.text,
                    result.plan.as_ref(),
                    result.plan_goal.as_deref(),
                    &steps,
                ) {
                    // A paused turn keeps its status on disk, so a reloaded
                    // transcript draws the same tag it drew live.
                    if result.paused {
                        let _ = state.store.mark_paused(&saved.id);
                    }
                }
            }
            transport.emit(ServerEvent::AgentComplete {
                plan: result.plan.clone().unwrap_or_default(),
                phase_log: Vec::new(),
            });
            transport.emit(ServerEvent::MessageComplete {
                message_id,
                content: result.text,
                tokens_used: result.tokens,
                duration_ms: result.duration_ms,
                cancelled: result.cancelled,
                paused: result.paused,
                plan: result.plan,
                plan_goal: result.plan_goal,
            });
        }
        Err(error) => {
            transport.error(error.to_string());
            transport.emit(ServerEvent::MessageComplete {
                message_id,
                content: format!("The run stopped: {error}"),
                tokens_used: 0,
                duration_ms: 0,
                cancelled: matches!(error, jynuu_core::LoaderError::Cancelled),
                paused: false,
                plan: None,
                plan_goal: None,
            });
        }
    }

    // A request queued during the turn that never reached a boundary (a
    // cancelled turn, or one that stopped early) is discarded rather than
    // leaking into the next turn.
    let leftover = state
        .pending_context
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .take();
    if leftover.is_some() {
        transport.notice("Discarded the queued context request: the turn ended first.");
    }

    // Turn completion is one of the checkpoint boundaries: derive the durable
    // view from the run's contract, verification and rollback record plus the
    // user's own messages, and commit it with revision comparison. A stale
    // write is ignored by the store; the transcript is never rewritten.
    let mut committed_revision = None;
    if let Some(session_id) = payload.session_id.as_deref() {
        committed_revision =
            commit_turn_checkpoint(&state, session_id, checkpoint_run_id.as_deref());
    }
    if let Some(revision) = committed_revision {
        transport.set_checkpoint_revision(revision);
    }
    // The last admitted measurement is now last-call use, not a live one.
    if let Some(mut usage) = transport.latest_usage() {
        if let Some(revision) = committed_revision {
            usage.checkpoint_revision = revision;
        }
        usage.stale = true;
        usage.pending = None;
        transport.context_usage(usage);
    }
}

/// Derive and commit the session checkpoint after a turn.
///
/// Task state stays in the run directory; the conversation database only gets
/// the derived checkpoint and its coverage cursor, in their own table.
fn commit_turn_checkpoint(
    state: &Arc<AppState>,
    session_id: &str,
    run_id: Option<&str>,
) -> Option<u64> {
    use jynuu_agent::context::checkpoint::{
        checkpoint, records_from_run, Checkpoint, CheckpointScope, UserRecord,
    };
    let runs_root = jynuu_agent::run_state::root(&state.config.data_dir);
    let run_state = run_id.and_then(|id| jynuu_agent::run_state::load(&runs_root, id));
    let previous = state
        .store
        .load_checkpoint(session_id)
        .ok()
        .flatten()
        .and_then(|stored| serde_json::from_str::<Checkpoint>(&stored.checkpoint_json).ok());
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
    let revision = exchanges.len() as u64;
    let mut counts: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    if let Some(run) = &run_state {
        for job in run.jobs.iter().filter(|job| job.tool.is_some()) {
            if let Some(tool) = &job.tool {
                *counts.entry(tool.clone()).or_insert(0) += 1;
            }
        }
    }
    let records = records_from_run(
        run_state.as_ref().map(|run| run.goal.as_str()).unwrap_or(""),
        run_state.as_ref().and_then(|run| run.contract.as_ref()),
        run_state.as_ref().and_then(|run| run.verification.as_ref()),
        run_state
            .as_ref()
            .map(|run| run.rolled_back.as_slice())
            .unwrap_or(&[]),
        counts.into_iter().collect(),
        user,
        &covered_through,
        previous,
        Vec::new(),
    );
    let view = checkpoint(&records, &CheckpointScope::Session, revision);
    if let Ok(json) = serde_json::to_string(&view) {
        match state
            .store
            .commit_checkpoint(session_id, view.revision, &view.covered_through, &json)
        {
            Ok(jynuu_store::CheckpointCommit::Committed { revision }) => Some(revision),
            _ => None,
        }
    } else {
        None
    }
}

/// The gate the socket uses: send the card, wait for the answer.
struct SocketGate {
    hub: Arc<crate::state::Hub>,
    transport: Arc<Transport>,
}

/// The adapter a durable task runs its jobs through.
///
/// It is the same `RegistryExecutor` a turn uses, with the same registry, the
/// same transport and the same approval gate - so a job that needed a card in a
/// turn needs a card here, and a job that was allowed there is allowed here for
/// the same reason. Nothing about a resumed task is more permissive than the
/// turn that created it.
async fn task_executor(state: &Arc<AppState>) -> Arc<dyn jynuu_agent::task::JobExecutor> {
    let transport = Arc::new(Transport::new(Arc::new(HubSink { hub: state.hub.clone() })));
    let mut registry = state.registry.read().await.clone();
    registry.set_transport(Some(transport.clone()));
    let registry = Arc::new(registry);
    let gate: Arc<dyn ApprovalGate> = if state.hub.has_sockets() {
        Arc::new(SocketGate { hub: state.hub.clone(), transport: transport.clone() })
    } else {
        Arc::new(DenyAll)
    };
    let workspace = state.workspace().await;
    Arc::new(jynuu_agent::task::RegistryExecutor::new(
        registry,
        transport,
        gate,
        workspace,
        false,
    ))
}

#[async_trait::async_trait]
impl ApprovalGate for SocketGate {
    async fn request(&self, request: ApprovalRequest) -> bool {
        self.request_with(request).await.allowed
    }

    async fn request_with(&self, request: ApprovalRequest) -> jynuu_agent::ApprovalReply {
        self.transport.approval(
            &request.id,
            &request.call_id,
            &request.tool,
            &request.args,
            request.preview,
            request.description,
        );
        self.hub
            .await_approval(&request.id)
            .await
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn workspace() -> PathBuf {
        let root = std::env::temp_dir().join(format!("jynuu-ws-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    #[tokio::test]
    async fn a_panicking_turn_releases_the_run_slot() {
        let mut config = jynuu_core::config::AppConfig::from_env();
        config.data_dir = std::env::temp_dir().join(format!(
            "jynuu-slot-{}",
            uuid::Uuid::new_v4()
        ));
        let state = crate::create_app(config);
        *state.run.lock().await = Some(Running {
            cancel: CancellationToken::new(),
            message: "hi".into(),
            session_id: None,
        });
        let task = tokio::spawn(with_run_slot(
            state.clone(),
            "msg_test".into(),
            async { panic!("turn failed") },
        ));
        assert!(task.await.is_err(), "the panic is resumed, not swallowed");
        assert!(
            state.run.lock().await.is_none(),
            "a failed turn must not keep the next one out"
        );
        let _ = std::fs::remove_dir_all(&state.config.data_dir);
    }

    /// Releasing the slot is not the same as ending the turn. The client ends a
    /// turn on `MessageComplete` and on nothing else, so a panic that only
    /// resumed left the window spinning on a run that no longer existed.
    #[tokio::test]
    async fn a_panicking_turn_closes_the_message_the_client_is_waiting_on() {
        let mut config = jynuu_core::config::AppConfig::from_env();
        config.data_dir = std::env::temp_dir().join(format!(
            "jynuu-panic-{}",
            uuid::Uuid::new_v4()
        ));
        let state = crate::create_app(config);
        let (_id, mut events) = state.hub.register().await;

        let task = tokio::spawn(with_run_slot(
            state.clone(),
            "msg_panic".into(),
            async { panic!("the engine answered with nonsense") },
        ));
        assert!(task.await.is_err());

        // Drain what the turn emitted and look for the close.
        let mut closed = None;
        while let Ok(event) = events.try_recv() {
            if let ServerEvent::MessageComplete { message_id, content, .. } = event {
                closed = Some((message_id, content));
            }
        }
        let (message_id, content) = closed.expect("the turn has to be closed, not abandoned");
        assert_eq!(message_id, "msg_panic");
        assert!(
            content.contains("the engine answered with nonsense"),
            "the reader is told what happened: {content}"
        );

        let _ = std::fs::remove_dir_all(&state.config.data_dir);
    }

    #[test]
    fn a_blank_model_path_is_not_a_request() {
        assert_eq!(requested_model(None, false), Ok(None));
        assert_eq!(requested_model(Some("   "), false), Ok(None));
        // Even under the mock engine: nothing was asked for.
        assert_eq!(requested_model(Some(""), true), Ok(None));
    }

    #[test]
    fn the_mock_engine_refuses_a_model_path() {
        let error = requested_model(Some("C:/models/qwen.gguf"), true).unwrap_err();
        assert!(error.contains("mock engine"), "{error}");
    }

    #[test]
    fn a_missing_model_is_named() {
        let root = workspace();
        let missing = root.join("absent.gguf");
        let error = requested_model(Some(&missing.to_string_lossy()), false).unwrap_err();
        assert!(error.contains("model file not found"), "{error}");
        assert!(error.contains("absent.gguf"), "{error}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_existing_model_is_handed_to_the_manager() {
        let root = workspace();
        let model = root.join("loader.gguf");
        std::fs::write(&model, b"gguf").unwrap();
        assert_eq!(
            requested_model(Some(&model.to_string_lossy()), false),
            Ok(Some(model.clone()))
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_open_document_is_handed_over_even_when_the_message_names_none() {
        let root = workspace();
        let note = root.join("notes.txt");
        std::fs::write(&note, b"text").unwrap();
        let documents = documents_for_run("what does this say?", &root, Some(&note));
        assert_eq!(documents, vec![note.clone()]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_document_named_twice_is_handed_over_once_and_a_missing_one_is_dropped() {
        let root = workspace();
        let note = root.join("notes.txt");
        std::fs::write(&note, b"text").unwrap();
        let documents = documents_for_run("read notes.txt", &root, Some(&note));
        assert_eq!(documents, vec![note.clone()]);

        let missing = root.join("absent.txt");
        let documents = documents_for_run("nothing here", &root, Some(&missing));
        assert!(documents.is_empty(), "a path that is not a file is not handed over");
        let _ = std::fs::remove_dir_all(&root);
    }
}
