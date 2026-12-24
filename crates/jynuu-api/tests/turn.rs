//! One real socket, one real turn, and the focus the reading pane sets.
//!
//! The unit tests cover the pieces; this covers the seam they cannot: the
//! router, the upgrade, the event stream and the terminal message.

use jynuu_api::{create_app, router, AppState};
use jynuu_core::config::{AppConfig, ReasoningEffort};
use jynuu_core::{LoaderError, Result as LoaderResult};
use jynuu_llm::{
    ChatReply, ChatRequest, ChatStats, ChunkSink, CountError, EngineInfo, InferenceEngine,
    Measurement, MockEngine, PreparedRequest, Purpose, StreamChunk, WindowInfo,
};
use jynuu_protocol::{ClientEvent, MemoryAction, ServerEvent};
use futures_util::{SinkExt, StreamExt};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::net::TcpStream;
use tokio::sync::Notify;
use tokio::time::timeout;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};
use tokio_util::sync::CancellationToken;

type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;

/// Turns read process-wide environment overrides (`JYNUU_MAX_CALLS_PER_TURN`)
/// and share one mock engine slot per server. Running them one at a time keeps
/// an override scoped to the test that set it.
static TURN_SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

struct Server {
    address: String,
    workspace: PathBuf,
    state: Arc<AppState>,
    _dir: tempfile::TempDir,
    _serial: tokio::sync::MutexGuard<'static, ()>,
}

async fn start() -> Server {
    let serial = TURN_SERIAL.lock().await;
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    std::fs::write(
        workspace.join("notes.txt"),
        "Alpha\nThe shipping plan ships in May.\n",
    )
    .unwrap();

    let config = AppConfig {
        workspace: workspace.clone(),
        models_dir: dir.path().join("models"),
        data_dir: dir.path().join("data"),
        ui_dist: dir.path().join("dist"),
        llama_server: None,
        model_path: None,
        host: "127.0.0.1".into(),
        port: 0,
        context: 4096,
        gpu_layers: 0,
        cpu_only: false,
        threads: None,
        mock_model: true,
        allow_any_model: true,
        reasoning_effort: ReasoningEffort::Xhigh,
        // A mock run drafts with nothing; the engine starts without a second
        // model resident, which is the default this feature must not disturb.
        draft_model: None,
    };

    let state = create_app(config);
    // `main` is the only place that loads an engine, so without this the turn
    // answered "the mock engine failed to start" and a test that only checked
    // the terminal message was non-empty passed on that error string.
    state
        .manager
        .auto_load()
        .await
        .expect("the mock engine starts");
    let app = router(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap().to_string();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    Server {
        address,
        workspace,
        state,
        _dir: dir,
        _serial: serial,
    }
}

/// Open a socket and read what it opens with.
///
/// Every socket's first event is the model status, because startup auto-load
/// finishes after the window's first paint: a status fetched once by the UI
/// raced the load and left it saying "No model loaded" about a running engine.
/// A test that wants the *next* thing the server says has to consume it.
async fn connect(server: &Server) -> Socket {
    let (mut socket, _) = tokio_tungstenite::connect_async(format!("ws://{}/ws", server.address))
        .await
        .unwrap();
    match next_event(&mut socket).await {
        ServerEvent::ModelStatus { status } => assert!(
            status.loaded,
            "the engine was started before this socket opened, so the first \
             event has to say so"
        ),
        other => panic!("a socket opens with the model status, got {other:?}"),
    }
    // Then the tasks this install knows about, so a window that reconnects
    // after a restart draws the work that was already running. A test that
    // cares about a task reads this; the rest discard it.
    match next_event(&mut socket).await {
        ServerEvent::TasksSnapshot { .. } => {}
        other => panic!("a socket follows the model status with its tasks, got {other:?}"),
    }
    socket
}

async fn send(socket: &mut Socket, event: ClientEvent) {
    let text = serde_json::to_string(&event).unwrap();
    socket.send(Message::Text(text.into())).await.unwrap();
}

/// The next event that means something. The server keeps the socket warm with
/// heartbeats, and a test that asserted on those would be testing the clock.
async fn next_event(socket: &mut Socket) -> ServerEvent {
    loop {
        let message = timeout(Duration::from_secs(30), socket.next())
            .await
            .expect("the server went quiet")
            .expect("the socket closed")
            .expect("the socket failed");
        let event = match message {
            Message::Text(text) => serde_json::from_str::<ServerEvent>(&text).unwrap(),
            other => panic!("expected a text event, got {other:?}"),
        };
        match event {
            ServerEvent::Heartbeat { .. } | ServerEvent::Pong { .. } => continue,
            event => return event,
        }
    }
}

#[tokio::test]
async fn a_mock_turn_streams_until_message_complete() {
    let server = start().await;
    let mut socket = connect(&server).await;

    send(
        &mut socket,
        ClientEvent::AgentStart {
            message: "write a short note".into(),
            workspace: Some(server.workspace.to_string_lossy().to_string()),
            session_id: None,
            preset: Some("auto".into()),
            active_tools: None,
            tools_defaults_version: None,
            deck_type: None,
            doc_type: None,
            system_prompt: None,
            temperature: 0.6,
            max_tokens: 1024,
            reasoning_effort: None,
            model_path: None,
            full_access: false,
            resume: false,
        },
    )
    .await;

    let mut seen = 0;
    let mut working_phase = false;
    let mut planning_phase = false;
    let mut tool_calls = 0usize;
    let mut first_plan_steps: Option<usize> = None;
    let mut trace: Vec<String> = Vec::new();
    loop {
        let event = next_event(&mut socket).await;
        seen += 1;
        assert!(seen < 500, "the turn never completed");
        trace.push(format!("{event:?}").chars().take(60).collect::<String>());
        match event {
            ServerEvent::AgentCallStarted { phase, .. } => {
                if phase == "working" {
                    working_phase = true;
                }
                if phase == "planning" {
                    planning_phase = true;
                }
            }
            ServerEvent::ProgressToolCall { .. } => tool_calls += 1,
            ServerEvent::AgentPlanUpdate { plan, .. } => {
                if first_plan_steps.is_none() {
                    first_plan_steps = Some(plan.steps.len());
                }
            }
            ServerEvent::MessageComplete { content, .. } => {
                assert!(!content.is_empty(), "the terminal message carries the answer");
                break;
            }
            _ => {}
        }
    }
    assert!(working_phase, "the loop streams a working phase: {trace:#?}");
    assert!(!planning_phase, "the loop never opens a planning call: {trace:#?}");
    assert!(tool_calls > 0, "the loop runs a real tool call: {trace:#?}");
    assert_eq!(
        first_plan_steps,
        Some(1),
        "the first plan update carries one real step, not a plan written before the work: {trace:#?}"
    );
}

#[tokio::test]
async fn a_turn_keeps_workspace_memory_under_the_data_dir() {
    let server = start().await;
    let mut socket = connect(&server).await;
    send(
        &mut socket,
        ClientEvent::AgentStart {
            message: "write a short note".into(),
            workspace: Some(server.workspace.to_string_lossy().to_string()),
            session_id: None,
            preset: Some("auto".into()),
            active_tools: None,
            tools_defaults_version: None,
            deck_type: None,
            doc_type: None,
            system_prompt: None,
            temperature: 0.6,
            max_tokens: 1024,
            reasoning_effort: None,
            model_path: None,
            full_access: false,
            resume: false,
        },
    )
    .await;
    loop {
        if let ServerEvent::MessageComplete { .. } = next_event(&mut socket).await {
            break;
        }
    }
    let memory = server._dir.path().join("data").join("workspace-memory");
    assert!(memory.is_dir(), "workspace memory lives under data_dir");
    let has_index = std::fs::read_dir(&memory)
        .unwrap()
        .flatten()
        .any(|entry| entry.path().join("index.json").is_file());
    assert!(has_index, "the turn synced a memory index under data_dir");
    assert!(
        !server.workspace.join("workspace-memory").exists(),
        "the user's workspace must not hold app memory files"
    );
}

#[tokio::test]
async fn a_focused_document_is_acknowledged_and_an_escape_is_refused() {
    let server = start().await;
    let mut socket = connect(&server).await;

    send(
        &mut socket,
        ClientEvent::DocumentFocus {
            path: "notes.txt".into(),
            anchor: None,
        },
    )
    .await;
    match next_event(&mut socket).await {
        ServerEvent::DocumentFocused { path, .. } => {
            assert!(path.ends_with("notes.txt"), "{path}");
        }
        other => panic!("expected the focus acknowledgement, got {other:?}"),
    }

    send(
        &mut socket,
        ClientEvent::DocumentFocus {
            path: "../../secrets.txt".into(),
            anchor: None,
        },
    )
    .await;
    match next_event(&mut socket).await {
        ServerEvent::Error { message } => {
            assert!(message.contains("workspace"), "{message}");
        }
        other => panic!("expected the escape to be refused, got {other:?}"),
    }

    // Clearing the focus is a valid change, not an error.
    send(
        &mut socket,
        ClientEvent::DocumentFocus {
            path: String::new(),
            anchor: None,
        },
    )
    .await;
    match next_event(&mut socket).await {
        ServerEvent::DocumentFocused { path, .. } => assert!(path.is_empty(), "{path}"),
        other => panic!("expected a cleared focus, got {other:?}"),
    }
}

/// A run lives under `data_dir`, and a resume with nothing to resume is an
/// ordinary turn that says so.
///
/// The workspace assertion is the one that matters: the app's bookkeeping
/// appearing next to the user's files is the failure this guards against, and a
/// directory named `runs` is exactly what a person would mistake for their own.
#[tokio::test]
async fn a_resume_with_nothing_to_resume_is_an_ordinary_turn() {
    let server = start().await;
    let mut socket = connect(&server).await;

    send(
        &mut socket,
        ClientEvent::AgentStart {
            message: "what is in notes.txt?".into(),
            workspace: Some(server.workspace.to_string_lossy().to_string()),
            session_id: None,
            preset: Some("auto".into()),
            active_tools: None,
            tools_defaults_version: None,
            deck_type: None,
            doc_type: None,
            system_prompt: None,
            temperature: 0.6,
            max_tokens: 1024,
            reasoning_effort: None,
            model_path: None,
            full_access: false,
            resume: true,
        },
    )
    .await;

    let mut noticed = false;
    let content = loop {
        match next_event(&mut socket).await {
            ServerEvent::ProgressNotice { content, .. } => {
                if content.contains("no unfinished run") {
                    noticed = true;
                }
            }
            ServerEvent::MessageComplete { content, .. } => break content,
            _ => {}
        }
    };
    assert!(!content.trim().is_empty(), "the turn answered anyway");
    assert!(noticed, "a resume with nothing to resume says so rather than starting over");

    // The run was written, under the data directory, and not in the workspace.
    let runs = server._dir.path().join("data").join("runs");
    let entries: Vec<_> = std::fs::read_dir(&runs)
        .expect("the run directory is under data_dir")
        .flatten()
        .collect();
    assert_eq!(entries.len(), 1, "one turn, one run");
    assert!(entries[0].path().join("state.json").is_file());
    assert!(entries[0].path().join("events.jsonl").is_file());
    assert!(
        !server.workspace.join("runs").exists(),
        "the user's folder must not accumulate run state"
    );
}

/// A run that stopped at its ceiling is the run a resume is for.
///
/// The lookup used to filter on `status == Running`, so a stopped run - the one
/// status that exists precisely so a resume can pick it up - was invisible. The
/// resume then answered "there is no unfinished run in this conversation" and
/// minted a *second* run directory, orphaning the work the ceiling left behind.
/// This drives that seam over a real socket: a stopped run is on disk, the
/// client asks to continue, and the same run is what the turn works on.
#[tokio::test]
async fn a_stopped_run_is_adopted_by_a_resume() {
    let server = start().await;
    let session = create_session(&server).await;

    let runs = server._dir.path().join("data").join("runs");
    let stopped = runs.join("run_stopped");
    std::fs::create_dir_all(&stopped).unwrap();
    std::fs::write(
        stopped.join("state.json"),
        serde_json::json!({
            "run_id": "run_stopped",
            "session_id": session,
            "goal": "Append the review line to notes.txt",
            "message": "append \"Reviewed by QA.\" to notes.txt",
            "scope": [],
            "status": "stopped",
            "jobs": [{
                "number": 1,
                "description": "Append to notes.txt",
                "tool": "append_line",
                "status": "done",
                "signature": "append_line:{\"path\":\"notes.txt\"}",
                "verification": "l1"
            }],
            "updated_ms": 1
        })
        .to_string(),
    )
    .unwrap();

    let mut socket = connect(&server).await;
    send(
        &mut socket,
        ClientEvent::AgentStart {
            message: "Continue this run.".into(),
            workspace: Some(server.workspace.to_string_lossy().to_string()),
            session_id: Some(session),
            preset: Some("auto".into()),
            active_tools: None,
            tools_defaults_version: None,
            deck_type: None,
            doc_type: None,
            system_prompt: None,
            temperature: 0.6,
            max_tokens: 1024,
            reasoning_effort: None,
            model_path: None,
            full_access: false,
            resume: true,
        },
    )
    .await;

    let mut said_nothing_to_resume = false;
    loop {
        match next_event(&mut socket).await {
            ServerEvent::ProgressNotice { content, .. } => {
                if content.contains("no unfinished run") {
                    said_nothing_to_resume = true;
                }
            }
            ServerEvent::MessageComplete { .. } => break,
            _ => {}
        }
    }
    assert!(
        !said_nothing_to_resume,
        "the stopped run was there to continue, and the lookup must find it"
    );

    let mut entries: Vec<String> = std::fs::read_dir(&runs)
        .expect("the run directory is under data_dir")
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().to_string())
        .collect();
    entries.sort();
    assert_eq!(
        entries,
        vec!["run_stopped".to_string()],
        "the resume adopted the run instead of minting a second one"
    );
}

/// A turn commits the session checkpoint in its own table, and the next turn
/// reads the same view without repeating an exchange. The checkpoint covers
/// the transcript through its cursor, so the recent tail after it is empty.
#[tokio::test]
async fn a_turn_commits_a_session_checkpoint_for_the_next_turn() {
    let server = start().await;
    let session = create_session(&server).await;
    let db_path = server._dir.path().join("data").join("sessions.db");
    for (message, min_revision) in [
        ("No new dependencies. Write a short note.", 2u64),
        ("Write another short note.", 4u64),
    ] {
        let mut socket = connect(&server).await;
        send(
            &mut socket,
            ClientEvent::AgentStart {
                message: message.into(),
                workspace: Some(server.workspace.to_string_lossy().to_string()),
                session_id: Some(session.clone()),
                preset: Some("auto".into()),
                active_tools: None,
                tools_defaults_version: None,
                deck_type: None,
                doc_type: None,
                system_prompt: None,
                temperature: 0.6,
                max_tokens: 1024,
                reasoning_effort: None,
                model_path: None,
                full_access: false,
                resume: false,
            },
        )
        .await;
        loop {
            if let ServerEvent::MessageComplete { .. } = next_event(&mut socket).await {
                break;
            }
        }
        let store = jynuu_store::SessionStore::open(&db_path).unwrap();
        let stored = store
            .load_checkpoint(&session)
            .unwrap()
            .expect("the turn committed a checkpoint");
        assert!(stored.revision >= min_revision, "revision {}", stored.revision);
        assert!(!stored.covered_through.is_empty());
        let messages = store.list_messages(&session).unwrap();
        assert!(messages.len() >= min_revision as usize);
    }
    let store = jynuu_store::SessionStore::open(&db_path).unwrap();
    let stored = store.load_checkpoint(&session).unwrap().unwrap();
    let view: jynuu_agent::context::checkpoint::Checkpoint =
        serde_json::from_str(&stored.checkpoint_json).unwrap();
    let rendered = jynuu_agent::context::checkpoint::render_checkpoint(&view, 2_000)
        .unwrap()
        .text;
    assert!(
        rendered.contains("No new dependencies"),
        "the user's constraint is in the durable view: {rendered}"
    );
    assert_eq!(
        rendered.matches("No new dependencies").count(),
        1,
        "the constraint is not repeated: {rendered}"
    );
    let page = store.recent_exchanges(&session, None, 100_000).unwrap();
    assert!(
        page.messages.is_empty(),
        "the checkpoint covers the whole transcript, so the tail does not repeat it: {:?}",
        page.messages
    );
}

/// The window's own read: what a resume would continue, or nothing.
async fn create_session(server: &Server) -> String {    let response: serde_json::Value = reqwest::Client::new()
        .post(format!("http://{}/api/sessions", server.address))
        .header("origin", format!("http://{}", server.address))
        .json(&serde_json::json!({"mode": "general"}))
        .send()
        .await
        .expect("the session is created")
        .json()
        .await
        .expect("a session summary");
    response["id"].as_str().expect("an id").to_string()
}

// ---------------------------------------------------------------------------
// Task 7: one-shot input-context recovery
// ---------------------------------------------------------------------------

const APPEND_ACTION: &str = r#"{"tool":"append_line","parameters":{"path":"notes.txt","line":"Reviewed by QA."},"description":"Append the review line to notes.txt"}"#;
const FINISH_ACTION: &str = r#"{"tool":null,"parameters":{},"description":"Answer the request using what the tools found"}"#;

/// One scripted behavior for the next `Purpose::Act` dispatch. Anything not
/// consumed delegates to the mock engine, so ordinary planning and answering
/// still work after the scripted rejection.
#[derive(Clone, Copy)]
enum ActStep {
    RejectContext,
    Transport,
    Oom,
    PartialThenContext,
    Truncated,
    Reply(&'static str),
}

#[derive(Clone)]
struct RecordedCall {
    purpose: Purpose,
    chars: usize,
    messages: usize,
    text: String,
}

/// A mock engine with a scripted failure sequence and a log of every dispatched
/// request, so a turn test can count exactly what reached the engine.
struct ScriptedEngine {
    inner: MockEngine,
    script: Mutex<VecDeque<ActStep>>,
    log: Mutex<Vec<RecordedCall>>,
}

impl ScriptedEngine {
    fn new(steps: Vec<ActStep>) -> Self {
        Self {
            inner: MockEngine::with_context(32_768),
            script: Mutex::new(steps.into()),
            log: Mutex::new(Vec::new()),
        }
    }

    fn calls(&self) -> Vec<RecordedCall> {
        self.log.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    fn record(&self, request: &ChatRequest) -> Option<ActStep> {
        let text: String = request
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let chars: usize = request
            .messages
            .iter()
            .map(|message| message.content.chars().count())
            .sum();
        self.log
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(RecordedCall {
                purpose: request.purpose,
                chars,
                messages: request.messages.len(),
                text,
            });
        if request.purpose == Purpose::Act {
            self.script
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .pop_front()
        } else {
            None
        }
    }
}

#[async_trait::async_trait]
impl InferenceEngine for ScriptedEngine {
    fn name(&self) -> &'static str {
        "scripted"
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

    async fn chat(&self, request: ChatRequest) -> LoaderResult<ChatReply> {
        match self.record(&request) {
            Some(ActStep::RejectContext) | Some(ActStep::PartialThenContext) => {
                Err(LoaderError::InputContextExceeded(
                    "the prompt exceeds the available context size".into(),
                ))
            }
            Some(ActStep::Transport) => Err(LoaderError::Transport(
                "llama-server request timed out".into(),
            )),
            Some(ActStep::Oom) => Err(LoaderError::OutOfMemory(
                "failed to allocate the KV cache".into(),
            )),
            Some(ActStep::Truncated) => Ok(ChatReply {
                text: "{\"tool\": null".into(),
                reasoning: String::new(),
                stats: ChatStats {
                    tokens: 3,
                    duration_ms: 1,
                    decode_tps: None,
                    truncated: true,
                },
            }),
            Some(ActStep::Reply(text)) => Ok(ChatReply {
                text: text.to_string(),
                reasoning: String::new(),
                stats: ChatStats::default(),
            }),
            None => self.inner.chat(request).await,
        }
    }

    async fn chat_stream(
        &self,
        request: ChatRequest,
        sink: ChunkSink<'_>,
        cancel: &CancellationToken,
    ) -> LoaderResult<ChatStats> {
        match self.record(&request) {
            Some(ActStep::RejectContext) => Err(LoaderError::InputContextExceeded(
                "the prompt exceeds the available context size".into(),
            )),
            Some(ActStep::Transport) => Err(LoaderError::Transport(
                "llama-server request timed out".into(),
            )),
            Some(ActStep::Oom) => Err(LoaderError::OutOfMemory(
                "failed to allocate the KV cache".into(),
            )),
            Some(ActStep::PartialThenContext) => {
                sink(StreamChunk::Token("{\"tool\":".into()));
                Err(LoaderError::InputContextExceeded(
                    "the prompt exceeds the available context size".into(),
                ))
            }
            Some(ActStep::Truncated) => {
                sink(StreamChunk::Token("{\"tool\": null".into()));
                Ok(ChatStats {
                    tokens: 3,
                    duration_ms: 1,
                    decode_tps: None,
                    truncated: true,
                })
            }
            Some(ActStep::Reply(text)) => {
                sink(StreamChunk::Token(text.to_string()));
                Ok(ChatStats {
                    tokens: 8,
                    duration_ms: 1,
                    decode_tps: None,
                    truncated: false,
                })
            }
            None => self.inner.chat_stream(request, sink, cancel).await,
        }
    }

    async fn unload(&self) -> LoaderResult<()> {
        Ok(())
    }
}

struct TurnRecord {
    content: String,
    paused: bool,
    notices: Vec<String>,
    tool_calls: Vec<String>,
}

async fn start_agent(
    socket: &mut Socket,
    server: &Server,
    message: &str,
    session: Option<String>,
    resume: bool,
) {
    send(
        socket,
        ClientEvent::AgentStart {
            message: message.into(),
            workspace: Some(server.workspace.to_string_lossy().to_string()),
            session_id: session,
            preset: Some("auto".into()),
            active_tools: None,
            tools_defaults_version: None,
            deck_type: None,
            doc_type: None,
            system_prompt: None,
            temperature: 0.6,
            max_tokens: 1024,
            reasoning_effort: None,
            model_path: None,
            full_access: false,
            resume,
        },
    )
    .await;
}

async fn finish_turn(socket: &mut Socket) -> TurnRecord {
    let mut record = TurnRecord {
        content: String::new(),
        paused: false,
        notices: Vec::new(),
        tool_calls: Vec::new(),
    };
    let mut seen = 0;
    loop {
        seen += 1;
        assert!(seen < 2_000, "the turn never completed");
        match next_event(socket).await {
            ServerEvent::ProgressNotice { content, .. } => record.notices.push(content),
            ServerEvent::ProgressToolCall { name, .. } => record.tool_calls.push(name),
            ServerEvent::MessageComplete { content, paused, .. } => {
                record.content = content;
                record.paused = paused;
                break;
            }
            _ => {}
        }
    }
    record
}

/// Seed a prior exchange in the session so the action call carries optional
/// history the one-shot smaller rebuild can remove.
fn seed_history(server: &Server, session: &str) {
    let db_path = server._dir.path().join("data").join("sessions.db");
    let store = jynuu_store::SessionStore::open(&db_path).unwrap();
    store
        .append_message(
            session,
            "user",
            "Earlier request: keep the notes file tidy.",
            None,
            None,
            &serde_json::json!([]),
        )
        .unwrap();
    let big = "previous answer line. ".repeat(700);
    store
        .append_message(session, "assistant", &big, None, None, &serde_json::json!([]))
        .unwrap();
}

fn run_state_json(server: &Server, run_id: Option<&str>) -> serde_json::Value {
    let runs = server._dir.path().join("data").join("runs");
    let dir = match run_id {
        Some(id) => runs.join(id),
        None => {
            let mut entries: Vec<_> = std::fs::read_dir(&runs)
                .expect("a run directory")
                .flatten()
                .map(|entry| entry.path())
                .collect();
            entries.sort();
            entries.pop().expect("a run directory")
        }
    };
    let text = std::fs::read_to_string(dir.join("state.json")).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn write_stopped_run(server: &Server, session: &str, run_id: &str) {
    let dir = server._dir.path().join("data").join("runs").join(run_id);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("state.json"),
        serde_json::json!({
            "run_id": run_id,
            "session_id": session,
            "goal": "Append the review line to notes.txt",
            "message": "Append the review line to notes.txt",
            "scope": [],
            "status": "stopped",
            "jobs": [{
                "number": 1,
                "description": "Append the review line to notes.txt",
                "tool": "append_line",
                "status": "done",
                "signature": "append_line:{\"line\":\"Reviewed by QA.\",\"path\":\"notes.txt\"}",
                "verification": "l1",
                "parameters": {"path": "notes.txt", "line": "Reviewed by QA."},
                "result": "notes.txt ends with the review line"
            }],
            "updated_ms": 1
        })
        .to_string(),
    )
    .unwrap();
}

struct EnvGuard {
    key: &'static str,
}

impl EnvGuard {
    fn set(key: &'static str, value: &str) -> Self {
        std::env::set_var(key, value);
        Self { key }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        std::env::remove_var(self.key);
    }
}

#[tokio::test]
async fn context_recovery_reject_once_then_succeed_is_two_requests_and_smaller() {
    let server = start().await;
    let session = create_session(&server).await;
    seed_history(&server, &session);
    let engine = Arc::new(ScriptedEngine::new(vec![
        ActStep::RejectContext,
        ActStep::Reply(APPEND_ACTION),
        ActStep::Reply(FINISH_ACTION),
    ]));
    server.state.manager.install_engine(engine.clone()).await;

    let mut socket = connect(&server).await;
    start_agent(
        &mut socket,
        &server,
        "Append the review line to notes.txt.",
        Some(session),
        false,
    )
    .await;
    let record = finish_turn(&mut socket).await;

    assert_eq!(
        record
            .tool_calls
            .iter()
            .filter(|name| *name == "append_line")
            .count(),
        1,
        "one tool execution: {:?}",
        record.tool_calls
    );
    let calls = engine.calls();
    let acts: Vec<&RecordedCall> = calls
        .iter()
        .filter(|call| call.purpose == Purpose::Act)
        .collect();
    assert_eq!(
        acts.len(),
        3,
        "two requests for the recovered call (rejection + retry), then one finish call: {:?}",
        acts.iter().map(|call| call.chars).collect::<Vec<_>>()
    );
    assert!(
        acts[1].chars < acts[0].chars,
        "the second request is smaller: {} -> {}",
        acts[0].chars,
        acts[1].chars
    );
    assert!(
        !acts[1].text.contains("previous answer line"),
        "the optional history is absent from the retry"
    );
    assert!(
        acts[1].text.contains("[compacted assistant message") || acts[1].messages < acts[0].messages,
        "the optional history was folded or removed: {} messages",
        acts[1].messages
    );
    assert!(
        acts[1].text.contains("keep the notes file tidy"),
        "the pinned earlier request survives"
    );
    let content = std::fs::read_to_string(server.workspace.join("notes.txt")).unwrap();
    assert_eq!(content.matches("Reviewed by QA.").count(), 1);
    assert!(!record.content.trim().is_empty());
}

#[tokio::test]
async fn context_recovery_reject_twice_is_two_requests_total_and_a_resumable_stop() {
    let server = start().await;
    let session = create_session(&server).await;
    seed_history(&server, &session);
    std::fs::write(
        server.workspace.join("notes.txt"),
        "Alpha\nThe shipping plan ships in May.\nReviewed by QA.\n",
    )
    .unwrap();
    write_stopped_run(&server, &session, "run_context_stop");
    let engine = Arc::new(ScriptedEngine::new(vec![
        ActStep::RejectContext,
        ActStep::RejectContext,
    ]));
    server.state.manager.install_engine(engine.clone()).await;

    let mut socket = connect(&server).await;
    start_agent(
        &mut socket,
        &server,
        "Continue this run.",
        Some(session),
        true,
    )
    .await;
    let record = finish_turn(&mut socket).await;

    let calls = engine.calls();
    assert_eq!(
        calls.len(),
        2,
        "two requests total - the rejection and its one smaller retry; no generic repair or answer call: {:?}",
        calls.iter().map(|call| (call.purpose, call.chars)).collect::<Vec<_>>()
    );
    assert!(calls.iter().all(|call| call.purpose == Purpose::Act));
    assert!(
        calls[1].chars < calls[0].chars,
        "the retry is smaller: {} -> {}",
        calls[0].chars,
        calls[1].chars
    );
    assert!(
        record.content.contains("Stopped at:"),
        "the message reports the stop: {}",
        record.content
    );

    let state = run_state_json(&server, Some("run_context_stop"));
    assert_eq!(state["status"], "stopped");
    assert_eq!(state["jobs"][0]["status"], "done");
    let stop = &state["stop"];
    let reason = stop["reason"].as_str().expect("a saved stop reason");
    assert!(
        reason.contains("input context recovery failed"),
        "the second rejection is saved: {reason}"
    );
    assert!(stop["engine_revision"].as_u64().unwrap() > 0);
    assert_eq!(stop["per_sequence"], 32_768);
    assert_eq!(stop["requested"], 32_768);
    assert_eq!(stop["fitted"], 32_768);
}

#[tokio::test]
async fn context_recovery_no_work_retry_after_consuming_the_one_work_slot() {
    let server = start().await;
    let _env = EnvGuard::set("JYNUU_MAX_CALLS_PER_TURN", "2");
    let session = create_session(&server).await;
    seed_history(&server, &session);
    let engine = Arc::new(ScriptedEngine::new(vec![
        ActStep::RejectContext,
        ActStep::RejectContext,
        ActStep::RejectContext,
    ]));
    server.state.manager.install_engine(engine.clone()).await;

    let mut socket = connect(&server).await;
    start_agent(
        &mut socket,
        &server,
        "Append the review line to notes.txt.",
        Some(session),
        false,
    )
    .await;
    let record = finish_turn(&mut socket).await;

    let calls = engine.calls();
    assert_eq!(
        calls.len(),
        1,
        "the rejected work call consumed the only work slot; no retry and no answer call: {:?}",
        calls.iter().map(|call| (call.purpose, call.chars)).collect::<Vec<_>>()
    );
    assert_eq!(calls[0].purpose, Purpose::Act);
    assert!(
        record.content.contains("no spare work slot remains"),
        "the stop names the reserve: {}",
        record.content
    );
    let state = run_state_json(&server, None);
    assert_eq!(state["status"], "stopped");
    let reason = state["stop"]["reason"].as_str().expect("a saved stop reason");
    assert!(reason.contains("no spare work slot remains"), "{reason}");
}

#[tokio::test]
async fn context_recovery_no_compaction_retry_for_partial_stream_length_timeout_or_oom() {
    let server = start().await;
    // A truncated reply is continued (up to `TRUNCATION_CONTINUATIONS` times)
    // with the partial text, never compacted: each continuation request is
    // larger than the one before it. The other failures get one Act call.
    for (label, step, context_stop, expected_acts) in [
        ("partial stream", ActStep::PartialThenContext, true, 1),
        ("output length", ActStep::Truncated, false, 3),
        ("timeout", ActStep::Transport, false, 1),
        ("oom", ActStep::Oom, false, 1),
    ] {
        let session = create_session(&server).await;
        seed_history(&server, &session);
        let engine = Arc::new(ScriptedEngine::new(vec![
            step,
            ActStep::Reply(APPEND_ACTION),
        ]));
        server.state.manager.install_engine(engine.clone()).await;

        let mut socket = connect(&server).await;
        start_agent(
            &mut socket,
            &server,
            "Append the review line to notes.txt.",
            Some(session),
            false,
        )
        .await;
        let record = finish_turn(&mut socket).await;

        let calls = engine.calls();
        let acts: Vec<&RecordedCall> = calls
            .iter()
            .filter(|call| call.purpose == Purpose::Act)
            .collect();
        assert_eq!(
            acts.len(),
            expected_acts,
            "{label}: no input-compaction retry may be attempted: {:?}",
            acts.iter().map(|call| call.chars).collect::<Vec<_>>()
        );
        if expected_acts > 1 {
            for pair in acts.windows(2) {
                assert!(
                    pair[1].chars > pair[0].chars,
                    "{label}: a continuation adds to the prompt instead of compacting it: {:?}",
                    acts.iter().map(|call| call.chars).collect::<Vec<_>>()
                );
            }
        }
        if context_stop {
            assert!(
                record.content.contains("streamed output had already reached"),
                "{label}: {}",
                record.content
            );
            assert_eq!(
                calls.len(),
                1,
                "{label}: a context stop does not spend the reserved answer call"
            );
        } else {
            assert!(
                !record.content.contains("input context recovery failed"),
                "{label}: {}",
                record.content
            );
        }
    }
}

#[tokio::test]
async fn context_recovery_resume_after_stop_keeps_the_completed_write_count_at_one() {
    let server = start().await;
    let session = create_session(&server).await;
    seed_history(&server, &session);
    let engine = Arc::new(ScriptedEngine::new(vec![
        ActStep::Reply(APPEND_ACTION),
        ActStep::RejectContext,
        ActStep::RejectContext,
        ActStep::Reply(FINISH_ACTION),
    ]));
    server.state.manager.install_engine(engine.clone()).await;

    let mut socket = connect(&server).await;
    start_agent(
        &mut socket,
        &server,
        "Append the review line to notes.txt.",
        Some(session.clone()),
        false,
    )
    .await;
    let first = finish_turn(&mut socket).await;
    assert_eq!(
        first
            .tool_calls
            .iter()
            .filter(|name| *name == "append_line")
            .count(),
        1,
        "the write ran once before the stop: {:?}",
        first.tool_calls
    );
    assert!(
        first.content.contains("Stopped at:"),
        "the first turn stopped resumably: {}",
        first.content
    );
    assert!(
        first.paused,
        "the window is told the run paused, not only the reply text"
    );
    let runs = server._dir.path().join("data").join("runs");
    let run_id = std::fs::read_dir(&runs)
        .unwrap()
        .flatten()
        .next()
        .map(|entry| entry.file_name().to_string_lossy().to_string())
        .expect("one run directory");
    let state = run_state_json(&server, Some(&run_id));
    assert_eq!(state["status"], "stopped");
    assert_eq!(state["jobs"][0]["status"], "done");
    assert!(state["stop"]["reason"].as_str().is_some());
    let after_first = std::fs::read_to_string(server.workspace.join("notes.txt")).unwrap();
    assert_eq!(after_first.matches("Reviewed by QA.").count(), 1);

    let mut socket = connect(&server).await;
    start_agent(
        &mut socket,
        &server,
        "Continue this run.",
        Some(session.clone()),
        true,
    )
    .await;
    let second = finish_turn(&mut socket).await;
    assert!(
        !second.paused,
        "the resumed turn finished, so it is not paused"
    );
    let stored = jynuu_store::SessionStore::open(
        &server._dir.path().join("data").join("sessions.db"),
    )
    .unwrap()
    .list_messages(&session)
    .unwrap();
    let flags: Vec<bool> = stored
        .iter()
        .filter(|message| message.role == "assistant")
        .map(|message| message.paused)
        .collect();
    assert_eq!(
        flags,
        vec![false, true, false],
        "the seeded reply and the finished resume are ordinary; only the paused turn carries the tag"
    );
    assert_eq!(
        second
            .tool_calls
            .iter()
            .filter(|name| *name == "append_line")
            .count(),
        0,
        "the resumed turn did not repeat the completed write: {:?}",
        second.tool_calls
    );
    let after_resume = std::fs::read_to_string(server.workspace.join("notes.txt")).unwrap();
    assert_eq!(
        after_resume.matches("Reviewed by QA.").count(),
        1,
        "the completed write count remains one"
    );
    let acts: Vec<RecordedCall> = engine
        .calls()
        .into_iter()
        .filter(|call| call.purpose == Purpose::Act)
        .collect();
    let last = acts.last().expect("the resumed action call");
    assert!(
        last.text.contains("Earlier work in this run"),
        "the resumed prompt carries the restored step: {}",
        last.text.chars().take(400).collect::<String>()
    );
    let state = run_state_json(&server, Some(&run_id));
    assert_eq!(state["status"], "done", "the resumed turn finished: {state}");
}

// ---------------------------------------------------------------------------
// Task 8: context use and manual memory controls
// ---------------------------------------------------------------------------

/// A mock engine that holds one chosen action call open until the test
/// releases it, so a request can be queued while a turn is really decoding.
struct BlockingEngine {
    inner: MockEngine,
    act_calls: AtomicUsize,
    block_at: usize,
    entered: Notify,
    release: Notify,
    note_calls: AtomicUsize,
    note_reply: Mutex<Option<String>>,
}

impl BlockingEngine {
    fn new(block_at: usize) -> Self {
        Self {
            inner: MockEngine::with_context(32_768),
            act_calls: AtomicUsize::new(0),
            block_at,
            entered: Notify::new(),
            release: Notify::new(),
            note_calls: AtomicUsize::new(0),
            note_reply: Mutex::new(None),
        }
    }

    fn with_note_reply(self, reply: String) -> Self {
        *self
            .note_reply
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(reply);
        self
    }

    fn act_calls(&self) -> usize {
        self.act_calls.load(Ordering::Relaxed)
    }

    fn note_calls(&self) -> usize {
        self.note_calls.load(Ordering::Relaxed)
    }
}

#[async_trait::async_trait]
impl InferenceEngine for BlockingEngine {
    fn name(&self) -> &'static str {
        "blocking"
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

    async fn chat(&self, request: ChatRequest) -> LoaderResult<ChatReply> {
        if request.purpose == Purpose::Note {
            self.note_calls.fetch_add(1, Ordering::Relaxed);
            let text = self
                .note_reply
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone()
                .unwrap_or_else(|| r#"{"text":"No note.","sources":[]}"#.to_string());
            return Ok(ChatReply {
                text,
                reasoning: String::new(),
                stats: ChatStats::default(),
            });
        }
        self.inner.chat(request).await
    }

    async fn chat_stream(
        &self,
        request: ChatRequest,
        sink: ChunkSink<'_>,
        cancel: &CancellationToken,
    ) -> LoaderResult<ChatStats> {
        if request.purpose == Purpose::Act {
            let index = self.act_calls.fetch_add(1, Ordering::Relaxed) + 1;
            if index == self.block_at {
                self.entered.notify_one();
                self.release.notified().await;
            }
        }
        self.inner.chat_stream(request, sink, cancel).await
    }

    async fn unload(&self) -> LoaderResult<()> {
        Ok(())
    }
}

async fn messages_of(server: &Server, session: &str) -> Vec<serde_json::Value> {
    let response: Vec<serde_json::Value> = reqwest::get(format!(
        "http://{}/api/sessions/{}/messages",
        server.address, session
    ))
    .await
    .unwrap()
    .json()
    .await
    .unwrap();
    response
}

async fn post_workspace(server: &Server, path: &std::path::Path) -> serde_json::Value {
    reqwest::Client::new()
        .post(format!("http://{}/api/workspace", server.address))
        .header("origin", format!("http://{}", server.address))
        .json(&serde_json::json!({ "path": path.to_string_lossy() }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap()
}

fn stored_checkpoint(server: &Server, session: &str) -> jynuu_agent::context::checkpoint::Checkpoint {
    let stored = server
        .state
        .store
        .load_checkpoint(session)
        .unwrap()
        .expect("a stored checkpoint");
    serde_json::from_str(&stored.checkpoint_json).expect("a valid checkpoint")
}

#[tokio::test]
async fn context_controls_manual_compact_while_idle_makes_no_model_call_and_keeps_transcript() {
    let server = start().await;
    let session = create_session(&server).await;
    seed_history(&server, &session);
    let engine = Arc::new(ScriptedEngine::new(Vec::new()));
    server.state.manager.install_engine(engine.clone()).await;
    let before = messages_of(&server, &session).await;
    assert_eq!(before.len(), 2);

    let mut socket = connect(&server).await;
    send(
        &mut socket,
        ClientEvent::CompactContext {
            session_id: Some(session.clone()),
            reason: Some("manual".into()),
        },
    )
    .await;

    let mut compacted = None;
    let mut usage_event = None;
    let mut seen = 0;
    while compacted.is_none() {
        seen += 1;
        assert!(seen < 100, "the compaction never answered");
        match next_event(&mut socket).await {
            ServerEvent::ContextUsage { usage } => usage_event = Some(usage),
            ServerEvent::ContextCompacted { session_id, reason, message, changed, usage } => {
                assert_eq!(session_id, session);
                assert_eq!(reason, "manual");
                compacted = Some((message, changed, usage));
            }
            _ => {}
        }
    }
    let (message, changed, usage) = compacted.unwrap();
    assert!(changed, "the first compaction derives the checkpoint: {message}");
    assert!(message.contains("transcript is unchanged"), "{message}");
    assert!(message.contains("constraint"), "explains what survived: {message}");
    assert_eq!(usage.checkpoint_revision, 2, "one revision per exchange");
    assert!(usage.reason.contains("compacted"), "{}", usage.reason);
    assert_eq!(engine.calls().len(), 0, "manual compaction makes no model call");

    let after = messages_of(&server, &session).await;
    assert_eq!(after, before, "the transcript is never rewritten");
    let view = stored_checkpoint(&server, &session);
    assert_eq!(view.revision, 2);
    assert!(view.entries.iter().any(|entry| entry.text.contains("notes file tidy")));
    let usage_event = usage_event.expect("a usage event was published");
    assert_eq!(usage_event.checkpoint_revision, 2);
    assert!(usage_event.reason.contains("compacted"));
    assert!(usage_event.stale, "no call is in flight, so this is last-call use");

    // Compacting again at the same revision is idempotent.
    send(
        &mut socket,
        ClientEvent::CompactContext {
            session_id: Some(session.clone()),
            reason: Some("manual".into()),
        },
    )
    .await;
    loop {
        match next_event(&mut socket).await {
            ServerEvent::ContextCompacted { changed, message, .. } => {
                assert!(!changed, "a second compaction at the same revision changes nothing");
                assert!(message.contains("already compact"), "{message}");
                break;
            }
            _ => {}
        }
    }
    assert_eq!(messages_of(&server, &session).await, before);
}

#[tokio::test]
async fn context_controls_manual_compact_during_decode_queues_once_until_safe_boundary() {
    let server = start().await;
    let session = create_session(&server).await;
    let engine = Arc::new(BlockingEngine::new(1));
    server.state.manager.install_engine(engine.clone()).await;
    let mut socket = connect(&server).await;
    start_agent(
        &mut socket,
        &server,
        "write a short note",
        Some(session.clone()),
        false,
    )
    .await;
    timeout(Duration::from_secs(10), engine.entered.notified())
        .await
        .expect("the first action call is in flight");

    // Two requests while decoding: exactly one is queued, the second is told
    // one is already waiting.
    for _ in 0..2 {
        send(
            &mut socket,
            ClientEvent::CompactContext {
                session_id: Some(session.clone()),
                reason: Some("during decode".into()),
            },
        )
        .await;
    }
    let mut notices: Vec<String> = Vec::new();
    while notices.len() < 2 {
        if let ServerEvent::ProgressNotice { content, .. } = next_event(&mut socket).await {
            if content.contains("Queued the context request") || content.contains("already queued") {
                notices.push(content);
            }
        }
    }
    assert!(notices.iter().any(|note| note.contains("Queued the context request (compact)")));
    assert!(notices.iter().any(|note| note.contains("already queued")));
    engine.release.notify_one();

    let mut open_call: Option<String> = None;
    let mut compacted_count = 0usize;
    let mut compacted_after_tool_result = false;
    let mut tool_results = 0usize;
    let mut answered = false;
    loop {
        let event = next_event(&mut socket).await;
        match event {
            ServerEvent::AgentCallStarted { call_id, phase, .. } => {
                open_call = Some(call_id);
                if phase == "answering" {
                    answered = true;
                }
            }
            ServerEvent::AgentCallEnded { call_id } => {
                if open_call.as_deref() == Some(call_id.as_str()) {
                    open_call = None;
                }
            }
            ServerEvent::ProgressToolResult { .. } => tool_results += 1,
            ServerEvent::ContextCompacted { .. } => {
                compacted_count += 1;
                assert!(open_call.is_none(), "compaction ran mid-stream");
                assert!(tool_results >= 1, "it ran between action calls");
                compacted_after_tool_result = true;
            }
            ServerEvent::MessageComplete { .. } => break,
            _ => {}
        }
    }
    assert_eq!(compacted_count, 1, "exactly one queued request ran");
    assert!(compacted_after_tool_result);
    assert!(!answered || compacted_count == 1);
    assert_eq!(engine.act_calls(), 2, "compaction added no model call");
    assert!(server.state.pending_context.lock().unwrap().is_none());
}

#[tokio::test]
async fn context_controls_loop_safe_boundary_runs_before_the_answer_call_not_mid_stream() {
    let server = start().await;
    let session = create_session(&server).await;
    // Block the second action call (the finish action): the queued request
    // must run at the boundary before the reserved answer call.
    let engine = Arc::new(BlockingEngine::new(2));
    server.state.manager.install_engine(engine.clone()).await;
    let mut socket = connect(&server).await;
    start_agent(
        &mut socket,
        &server,
        "write a short note",
        Some(session.clone()),
        false,
    )
    .await;
    timeout(Duration::from_secs(10), engine.entered.notified())
        .await
        .expect("the second action call is in flight");
    send(
        &mut socket,
        ClientEvent::CompactContext {
            session_id: Some(session.clone()),
            reason: Some("before answer".into()),
        },
    )
    .await;
    loop {
        if let ServerEvent::ProgressNotice { content, .. } = next_event(&mut socket).await {
            if content.contains("Queued the context request") {
                break;
            }
        }
    }
    engine.release.notify_one();

    let mut open_call: Option<String> = None;
    let mut compacted_before_answer = false;
    let mut answer_started_after_compact = false;
    let mut compacted = false;
    let mut answer_started = false;
    loop {
        match next_event(&mut socket).await {
            ServerEvent::AgentCallStarted { call_id, phase, .. } => {
                open_call = Some(call_id);
                if phase == "answering" {
                    answer_started = true;
                    answer_started_after_compact = compacted;
                }
            }
            ServerEvent::AgentCallEnded { call_id } => {
                if open_call.as_deref() == Some(call_id.as_str()) {
                    open_call = None;
                }
            }
            ServerEvent::ContextCompacted { .. } => {
                assert!(open_call.is_none(), "compaction never runs mid-stream");
                assert!(!answer_started, "it runs before the reserved answer call");
                compacted = true;
                compacted_before_answer = true;
            }
            ServerEvent::MessageComplete { .. } => break,
            _ => {}
        }
    }
    assert!(compacted && compacted_before_answer);
    assert!(answer_started_after_compact, "the answer call follows the boundary");
}

#[tokio::test]
async fn context_controls_workspace_switch_discards_queued_action() {
    let server = start().await;
    let session = create_session(&server).await;
    let engine = Arc::new(BlockingEngine::new(1));
    server.state.manager.install_engine(engine.clone()).await;
    let mut socket = connect(&server).await;
    start_agent(
        &mut socket,
        &server,
        "write a short note",
        Some(session.clone()),
        false,
    )
    .await;
    timeout(Duration::from_secs(10), engine.entered.notified())
        .await
        .expect("the first action call is in flight");
    send(
        &mut socket,
        ClientEvent::CompactContext {
            session_id: Some(session.clone()),
            reason: Some("stale".into()),
        },
    )
    .await;
    loop {
        if let ServerEvent::ProgressNotice { content, .. } = next_event(&mut socket).await {
            if content.contains("Queued the context request") {
                break;
            }
        }
    }
    let other = server._dir.path().join("other-workspace");
    std::fs::create_dir_all(&other).unwrap();
    let switched = post_workspace(&server, &other).await;
    assert_eq!(switched["name"], "other-workspace", "{switched}");
    assert!(server.state.pending_context.lock().unwrap().is_none());

    engine.release.notify_one();
    let mut compacted = 0usize;
    let mut discarded_notice = false;
    loop {
        match next_event(&mut socket).await {
            ServerEvent::ContextCompacted { .. } => compacted += 1,
            ServerEvent::ProgressNotice { content, .. } => {
                if content.contains("Discarded the queued context request: the workspace changed.")
                {
                    discarded_notice = true;
                }
            }
            ServerEvent::MessageComplete { .. } => break,
            _ => {}
        }
    }
    assert_eq!(compacted, 0, "a stale queued action never runs in another workspace");
    assert!(discarded_notice, "the discard is explained on the timeline");
    assert!(server.state.pending_context.lock().unwrap().is_none());
}

#[tokio::test]
async fn context_controls_unpin_keeps_the_original_message_and_drops_priority() {
    let server = start().await;
    let session = create_session(&server).await;
    seed_history(&server, &session);
    let before = messages_of(&server, &session).await;
    let mut socket = connect(&server).await;
    send(
        &mut socket,
        ClientEvent::CompactContext {
            session_id: Some(session.clone()),
            reason: Some("manual".into()),
        },
    )
    .await;
    loop {
        if matches!(next_event(&mut socket).await, ServerEvent::ContextCompacted { .. }) {
            break;
        }
    }
    let view = stored_checkpoint(&server, &session);
    let entry = view
        .entries
        .iter()
        .find(|entry| entry.text.contains("notes file tidy"))
        .cloned()
        .expect("the constraint is derived");

    send(
        &mut socket,
        ClientEvent::MemoryAction {
            action: MemoryAction::Pin,
            session_id: Some(session.clone()),
            entry_id: entry.id.clone(),
            text: None,
        },
    )
    .await;
    let pinned_entries;
    loop {
        match next_event(&mut socket).await {
            ServerEvent::MemoryUpdated { entries, message, .. } => {
                assert!(message.contains("Pinned"), "{message}");
                pinned_entries = entries;
                break;
            }
            _ => {}
        }
    }
    let pinned = pinned_entries
        .iter()
        .find(|item| item.entry_id == entry.id)
        .expect("the entry is listed");
    assert!(pinned.pinned);
    let view = stored_checkpoint(&server, &session);
    let rendered = jynuu_agent::context::checkpoint::render_checkpoint(&view, 2_000)
        .unwrap()
        .text;
    assert!(rendered.contains("Pinned (user):"), "{rendered}");

    send(
        &mut socket,
        ClientEvent::MemoryAction {
            action: MemoryAction::Unpin,
            session_id: Some(session.clone()),
            entry_id: entry.id.clone(),
            text: None,
        },
    )
    .await;
    let unpinned_entries;
    loop {
        match next_event(&mut socket).await {
            ServerEvent::MemoryUpdated { entries, message, .. } => {
                assert!(message.contains("Unpinned"), "{message}");
                assert!(message.contains("original message is still in the transcript"), "{message}");
                unpinned_entries = entries;
                break;
            }
            _ => {}
        }
    }
    let unpinned = unpinned_entries
        .iter()
        .find(|item| item.entry_id == entry.id)
        .expect("the entry is still listed");
    assert!(!unpinned.pinned && !unpinned.forgotten);
    let view = stored_checkpoint(&server, &session);
    let stored = view.entries.iter().find(|item| item.id == entry.id).unwrap();
    assert!(!stored.pinned && stored.active, "the fact stays, it only loses priority");
    let rendered = jynuu_agent::context::checkpoint::render_checkpoint(&view, 2_000)
        .unwrap()
        .text;
    assert!(!rendered.contains("Pinned (user):"), "{rendered}");
    assert!(rendered.contains("Current constraints/decisions:"), "{rendered}");
    assert!(rendered.contains("- constraint: Earlier request: keep the notes file tidy."));
    assert_eq!(
        messages_of(&server, &session).await,
        before,
        "the original message survives in the transcript"
    );
}

#[tokio::test]
async fn context_controls_forget_invalidates_the_dependent_view() {
    let server = start().await;
    let session = create_session(&server).await;
    let db_path = server._dir.path().join("data").join("sessions.db");
    let store = jynuu_store::SessionStore::open(&db_path).unwrap();
    let message = store
        .append_message(
            &session,
            "user",
            "No new dependencies.",
            None,
            None,
            &serde_json::json!([]),
        )
        .unwrap();
    let seeded = serde_json::json!({
        "version": 1,
        "revision": 1,
        "scope": "session",
        "covered_through": message.id,
        "goal": "keep the project offline",
        "entries": [{
            "id": "msg_1#e0",
            "kind": "constraint",
            "text": "No new dependencies.",
            "source_id": message.id,
            "source_order": 1,
            "active": true
        }],
        "outcomes": [{
            "id": 1,
            "text": "No new dependencies must be respected",
            "state": "open",
            "evidence": "checked",
            "current": true
        }],
        "checks": [{
            "id": "req:1",
            "text": "No new dependencies verified",
            "status": "passed",
            "evidence": ["cargo tree"],
            "current": true
        }],
        "rolled_back": [],
        "tool_counts": []
    });
    store
        .commit_checkpoint(&session, 1, &message.id, &seeded.to_string())
        .unwrap();
    let before = messages_of(&server, &session).await;
    assert_eq!(before.len(), 1);

    let mut socket = connect(&server).await;
    send(
        &mut socket,
        ClientEvent::MemoryAction {
            action: MemoryAction::Forget,
            session_id: Some(session.clone()),
            entry_id: "msg_1#e0".into(),
            text: None,
        },
    )
    .await;
    loop {
        match next_event(&mut socket).await {
            ServerEvent::MemoryUpdated { entries, message, .. } => {
                assert!(message.contains("Forgot"), "{message}");
                let forgotten = entries
                    .iter()
                    .find(|item| item.entry_id == "msg_1#e0")
                    .expect("the entry is listed");
                assert!(forgotten.forgotten && !forgotten.pinned);
                break;
            }
            _ => {}
        }
    }
    let view = stored_checkpoint(&server, &session);
    let entry = view.entries.iter().find(|item| item.id == "msg_1#e0").unwrap();
    assert!(entry.forgotten && !entry.active);
    assert!(view.outcomes.iter().all(|item| !item.current));
    assert!(view
        .outcomes
        .iter()
        .all(|item| item.note.as_deref().unwrap_or("").contains("forgotten")));
    assert!(view
        .checks
        .iter()
        .all(|item| !item.current && item.evidence.is_empty()));
    assert!(view.invalidated.iter().any(|item| item == "forgotten:msg_1#e0"));
    let rendered = jynuu_agent::context::checkpoint::render_checkpoint(&view, 2_000)
        .unwrap()
        .text;
    assert!(!rendered.contains("- constraint: No new dependencies"), "{rendered}");
    assert!(rendered.contains("Sources unavailable (not recovered)"), "{rendered}");
    assert_eq!(
        messages_of(&server, &session).await,
        before,
        "forget never rewrites the transcript"
    );
}

#[tokio::test]
async fn context_optional_note_default_profile_skips_without_a_model_call() {
    let server = start().await;
    let session = create_session(&server).await;
    seed_history(&server, &session);
    let engine = Arc::new(BlockingEngine::new(1).with_note_reply(
        r#"{"text":"The notes file should stay tidy.","sources":["entry:msg_1#e0"]}"#
            .to_string(),
    ));
    server.state.manager.install_engine(engine.clone()).await;
    let mut socket = connect(&server).await;
    send(
        &mut socket,
        ClientEvent::AnnotateContext {
            session_id: Some(session.clone()),
        },
    )
    .await;
    let message = loop {
        if let ServerEvent::ContextNote { note, message, .. } = next_event(&mut socket).await {
            assert!(note.is_none());
            break message;
        }
    };
    assert!(message.contains("disabled"), "{message}");
    assert_eq!(engine.note_calls(), 0, "the default profile makes no model call");
    assert!(server.state.store.load_note(&session).unwrap().is_none());
}

#[tokio::test]
async fn context_optional_note_loop_request_runs_once_at_safe_boundary() {
    let server = start().await;
    let session = create_session(&server).await;
    seed_history(&server, &session);
    let mut socket = connect(&server).await;
    send(
        &mut socket,
        ClientEvent::CompactContext {
            session_id: Some(session.clone()),
            reason: Some("seed".into()),
        },
    )
    .await;
    loop {
        if let ServerEvent::ContextCompacted { .. } = next_event(&mut socket).await {
            break;
        }
    }
    let view = stored_checkpoint(&server, &session);
    let entry = view
        .entries
        .iter()
        .find(|entry| entry.active && !entry.forgotten)
        .expect("the seeded constraint")
        .clone();
    let entry_ref = format!("entry:{}", entry.id);
    *server
        .state
        .context_policy
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) =
        jynuu_core::config::ContextPolicy {
            semantic_notes: true,
            ..jynuu_core::config::ContextPolicy::default()
        };
    // Block the second action call (the finish action): the queued note must
    // run at the boundary before the reserved answer call, never mid-stream.
    let engine = Arc::new(BlockingEngine::new(2).with_note_reply(format!(
        r#"{{"text":"The notes file should stay tidy.","sources":["{entry_ref}"]}}"#
    )));
    server.state.manager.install_engine(engine.clone()).await;
    start_agent(
        &mut socket,
        &server,
        "write a short note",
        Some(session.clone()),
        false,
    )
    .await;
    timeout(Duration::from_secs(10), engine.entered.notified())
        .await
        .expect("the second action call is in flight");
    send(
        &mut socket,
        ClientEvent::AnnotateContext {
            session_id: Some(session.clone()),
        },
    )
    .await;
    loop {
        if let ServerEvent::ProgressNotice { content, .. } = next_event(&mut socket).await {
            if content.contains("Queued the context request (note)") {
                break;
            }
        }
    }
    engine.release.notify_one();

    let mut open_call: Option<String> = None;
    let mut note_events = 0usize;
    let mut note_seen = None;
    let mut answer_started = false;
    loop {
        let event = next_event(&mut socket).await;
        match event {
            ServerEvent::AgentCallStarted { call_id, phase, .. } => {
                open_call = Some(call_id);
                if phase == "answering" {
                    answer_started = true;
                }
            }
            ServerEvent::AgentCallEnded { call_id } => {
                if open_call.as_deref() == Some(call_id.as_str()) {
                    open_call = None;
                }
            }
            ServerEvent::ContextNote {
                note,
                message,
                session_id,
            } => {
                assert_eq!(session_id, session);
                assert!(open_call.is_none(), "the optional note ran mid-stream: {message}");
                assert_eq!(engine.act_calls(), 2, "it ran between the last action and the answer");
                assert!(!answer_started, "it ran before the reserved answer call");
                note_events += 1;
                note_seen = note;
            }
            ServerEvent::MessageComplete { .. } => break,
            _ => {}
        }
    }
    assert_eq!(note_events, 1, "exactly one queued note request ran");
    let note = note_seen.expect("the note event carried the note");
    assert_eq!(note.checkpoint_revision, view.revision);
    assert_eq!(note.sources, vec![entry_ref.clone()]);
    assert!(note.text.contains("notes file"), "{}", note.text);
    assert_eq!(engine.note_calls(), 1, "at most one optional note model call");
    assert_eq!(engine.act_calls(), 2, "the note added no action call");
    let stored = server
        .state
        .store
        .load_note(&session)
        .unwrap()
        .expect("the note is stored separately");
    assert_eq!(stored.checkpoint_revision, view.revision);
    let parsed: jynuu_protocol::OptionalContextNote =
        serde_json::from_str(&stored.note_json).unwrap();
    assert_eq!(parsed.text, note.text);
    let messages = messages_of(&server, &session).await;
    let joined = serde_json::to_string(&messages).unwrap();
    assert!(
        !joined.contains("The notes file should stay tidy."),
        "the note is never injected into the transcript"
    );
    assert!(server.state.pending_context.lock().unwrap().is_none());
}

// ---------------------------------------------------------------------------
// Background commands: one that outlives its turn resumes the session
// ---------------------------------------------------------------------------

/// A command that settles after the turn that started it ended does not go
/// quiet: the window is told it started and settled, and the session is resumed
/// with the result, exactly once.
#[tokio::test]
async fn a_background_command_that_settles_resumes_its_session() {
    let server = start().await;
    let session = create_session(&server).await;
    let mut socket = connect(&server).await;

    // The same process-wide registry the shell tool hands a running command to.
    let background = server.state.background.clone();
    background.start(jynuu_agent::background::BackgroundStart {
        id: "sh_test".to_string(),
        command: "cargo test".to_string(),
        workspace: server.workspace.clone(),
        session_id: Some(session.clone()),
        output_path: ".jynuu/shell-output/sh_test.out".to_string(),
        cancel: CancellationToken::new(),
    });
    let settle = background.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(150)).await;
        settle.finish(
            "sh_test",
            jynuu_agent::background::BackgroundOutcome {
                status: jynuu_agent::BackgroundStatus::Completed,
                exit_code: Some(0),
                output: "test result: ok. 12 passed".to_string(),
                summary: "`cargo test` completed in the background".to_string(),
            },
        );
    });

    let mut statuses: Vec<String> = Vec::new();
    let mut resumed = false;
    let mut seen = 0;
    while !resumed {
        seen += 1;
        assert!(seen < 500, "the session was never resumed");
        match next_event(&mut socket).await {
            ServerEvent::BackgroundCommand { id, status, .. } => {
                assert_eq!(id, "sh_test");
                statuses.push(status);
            }
            ServerEvent::AgentStarted { .. } => resumed = true,
            _ => {}
        }
    }
    assert_eq!(
        statuses,
        ["running", "completed"],
        "the window sees the command start and settle"
    );

    let messages = messages_of(&server, &session).await;
    let joined = serde_json::to_string(&messages).unwrap();
    let notifications = joined
        .matches("Background command `cargo test` finished")
        .count();
    assert_eq!(notifications, 1, "the result reaches the conversation once");
    assert!(
        joined.contains("12 passed"),
        "the notification carries the output: {joined}"
    );
    assert!(
        background.next_undelivered().is_none(),
        "nothing is left to deliver a second time"
    );
    let reopened = jynuu_agent::BackgroundCommands::open(&server._dir.path().join("data"));
    let job = reopened
        .list()
        .into_iter()
        .find(|job| job.id == "sh_test")
        .expect("the job is on disk for the next start");
    assert_eq!(job.status, jynuu_agent::BackgroundStatus::Completed);
    assert!(job.delivered, "delivered once, and the flag is stored");
    assert!(reopened.next_undelivered().is_none());
}
