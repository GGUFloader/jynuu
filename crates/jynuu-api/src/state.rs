//! Shared state: the model, the store, the tools, and the sockets.

use jynuu_agent::ToolRegistry;
use jynuu_core::config::{AppConfig, ReasoningEffort, TurnClass};
use jynuu_llm::ModelManager;
use jynuu_protocol::ServerEvent;
use jynuu_store::SessionStore;
use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use tokio::sync::{mpsc, oneshot, Mutex, RwLock};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

/// One socket's backlog. A token is one event, so this is far more than a
/// reader that is keeping up should ever be behind, and far less than a runaway
/// answer could hold.
const SOCKET_QUEUE: usize = 4096;

/// One open WebSocket. Every event goes to every socket: there is one user and
/// one window, and a second window is a mirror of the first.
#[derive(Default)]
pub struct Hub {
    /// `std::sync` rather than tokio's lock on purpose: `broadcast` is called
    /// from the agent's synchronous sink and cannot await. It previously used
    /// `try_read`, which dropped the event for every socket whenever the map
    /// was being changed; this lock can always be taken, and the critical
    /// section is a hash-map walk with no await in it.
    sockets: std::sync::RwLock<HashMap<Uuid, mpsc::Sender<ServerEvent>>>,
    approvals: Mutex<HashMap<String, oneshot::Sender<jynuu_agent::ApprovalReply>>>,
    /// The latest context usage event, kept so a window that reloads or a
    /// queued request can read the same numbers the socket last carried.
    usage: std::sync::Mutex<Option<jynuu_protocol::ContextUsage>>,
}

impl Hub {
    pub async fn register(&self) -> (Uuid, mpsc::Receiver<ServerEvent>) {
        let id = Uuid::new_v4();
        let (sender, receiver) = mpsc::channel(SOCKET_QUEUE);
        self.sockets
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(id, sender);
        (id, receiver)
    }

    pub async fn unregister(&self, id: Uuid) {
        self.sockets
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&id);
    }

    pub fn broadcast(&self, event: ServerEvent) {
        if let ServerEvent::ContextUsage { usage } = &event {
            *self.usage.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) =
                Some(usage.clone());
        }
        let mut lagged = Vec::new();
        {
            let sockets = self
                .sockets
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for (id, sender) in sockets.iter() {
                if sender.try_send(event.clone()).is_err() {
                    lagged.push(*id);
                }
            }
        }
        if lagged.is_empty() {
            return;
        }
        // A socket that cannot take the next event is not reading it. Dropping
        // it closes the channel, the outbound task ends, and the browser sees a
        // closed socket and reloads into a fresh transcript. That is a visible
        // recovery; a backlog of every token since it stalled is not.
        let mut sockets = self
            .sockets
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for id in lagged {
            sockets.remove(&id);
        }
    }

    pub async fn await_approval(&self, id: &str) -> Option<jynuu_agent::ApprovalReply> {
        let receiver = {
            let mut approvals = self.approvals.lock().await;
            let (sender, receiver) = oneshot::channel();
            approvals.insert(id.to_string(), sender);
            receiver
        };
        receiver.await.ok()
    }

    pub async fn resolve_approval(
        &self,
        id: &str,
        allowed: bool,
        edits: Vec<jynuu_protocol::RowEdit>,
    ) -> bool {
        let sender = self.approvals.lock().await.remove(id);
        match sender {
            Some(sender) => sender
                .send(jynuu_agent::ApprovalReply { allowed, edits })
                .is_ok(),
            None => false,
        }
    }

    pub fn has_sockets(&self) -> bool {
        !self
            .sockets
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_empty()
    }

    /// The latest context usage broadcast, if any.
    pub fn latest_usage(&self) -> Option<jynuu_protocol::ContextUsage> {
        self.usage.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event() -> ServerEvent {
        ServerEvent::Error { message: "probe".into() }
    }

    #[tokio::test]
    async fn a_broadcast_reaches_every_socket() {
        let hub = Hub::default();
        let (_first_id, mut first) = hub.register().await;
        let (_second_id, mut second) = hub.register().await;
        hub.broadcast(event());
        assert!(first.try_recv().is_ok());
        assert!(second.try_recv().is_ok());
    }

    #[tokio::test]
    async fn a_socket_that_stops_reading_is_dropped_instead_of_buffering() {
        let hub = Hub::default();
        let (_id, mut receiver) = hub.register().await;
        for _ in 0..=SOCKET_QUEUE {
            hub.broadcast(event());
        }
        assert!(
            !hub.has_sockets(),
            "a stalled socket is disconnected, not buffered without a bound"
        );
        // The events it did take are still readable, and then the channel ends.
        while receiver.try_recv().is_ok() {}
        assert!(receiver.try_recv().is_err());
    }
}

/// A sink that puts every event on the socket hub.
pub struct HubSink {
    pub hub: Arc<Hub>,
}

impl jynuu_agent::EventSink for HubSink {
    fn emit(&self, event: ServerEvent) {
        self.hub.broadcast(event);
    }
}

pub struct AppState {
    pub config: AppConfig,
    /// The sandbox root, chosen in the UI and remembered across restarts. It
    /// lives here rather than in `config` because a picker changes it while the
    /// process runs; the config is the boot default, not the live root.
    pub workspace: RwLock<std::path::PathBuf>,
    /// Where models are listed from, downloaded into and loaded by default.
    /// Chosen in the model menu (a folder on another drive, when the system
    /// drive is full) and remembered in `models_dir.txt`; lives here so the
    /// change takes effect without a restart.
    pub models_dir: RwLock<std::path::PathBuf>,
    pub manager: Arc<ModelManager>,
    pub store: Arc<SessionStore>,
    pub registry: RwLock<ToolRegistry>,
    /// The document open in the reading pane. It belongs to the session, not to
    /// one run: the UI opens a file, and the next turn's tools can say "this
    /// document" because of it.
    pub focused: Mutex<Option<std::path::PathBuf>>,
    pub hub: Arc<Hub>,
    /// One run at a time. A second request refuses with a message naming what is
    /// running rather than queueing invisibly behind the model lock.
    pub run: Mutex<Option<Running>>,
    /// True while the operating system's folder dialog is open. A second click
    /// would put two of them on screen with no way to tell which answer wins.
    pub picking_folder: AtomicBool,
    /// The pinned model's download, kept here so a window that reloads
    /// mid-transfer reads the same numbers the socket last carried.
    pub download: Mutex<crate::download::DownloadProgress>,
    /// The running transfer's cancel signal. `None` when nothing is
    /// downloading; `POST /api/model/download/cancel` trips it, and the
    /// transfer task stops at the next chunk boundary, keeping its `.part`
    /// file so the next `POST /api/model/download` resumes from there.
    pub download_cancel: std::sync::Mutex<Option<tokio_util::sync::CancellationToken>>,
    /// Asked to stop by `POST /api/shutdown`. The route used to unload the
    /// model and answer `{"stopping": true}` while the process kept serving, so
    /// the UI was told a lie; this is what makes the answer true. Whoever owns
    /// the server - `main.rs` or the Tauri shell - waits on it and stops.
    ///
    /// A `watch` channel rather than a `Notify`: `Notify::notify_waiters` drops
    /// the signal when no waiter is registered yet, and a request that arrives
    /// in the gap between binding the listener and awaiting the shutdown would
    /// be lost. `watch` holds the state, so the wait cannot miss it.
    pub shutdown: tokio::sync::watch::Sender<bool>,
    /// The effort the last turn asked for.
    ///
    /// It lives here because it is part of the prompt: `reasoning_effort` and
    /// `enable_thinking` reach the chat template as kwargs, so a warm at the
    /// wrong level re-reads the whole system message instead of reusing it.
    /// The config's default is the only guess available before the first
    /// message; after that the client has said what it wants and the next warm
    /// uses that.
    pub effort: std::sync::RwLock<ReasoningEffort>,
    /// What kind of turn the last message was.
    ///
    /// The class is part of the prompt too: `budget_for` picks the level a plan
    /// runs at from it, and the level reaches the chat template. So this is
    /// what the next warm reads, and `Tool` is the default because a first
    /// message that reaches for something is the common case.
    pub class: std::sync::RwLock<TurnClass>,
    /// Durable tasks: what outlives a turn, a process and a window.
    ///
    /// Held here rather than inside the agent because a task is not a property
    /// of one turn. The agent starts one; the window that watches it may be a
    /// different window, connected later, and the process that resumes it may
    /// be a different process.
    pub tasks: Arc<jynuu_agent::task::TaskService>,
    /// At most one manual context request (compaction, memory action or
    /// explicit note) queued while a turn is decoding. It runs at the loop's
    /// next safe boundary and is discarded when the workspace changed first.
    pub pending_context: std::sync::Mutex<Option<crate::context_control::PendingContext>>,
    /// Context policy in force for this process. The optional-note experiment
    /// is off by default; tests (or an explicit experiment build) may flip it.
    pub context_policy: std::sync::RwLock<jynuu_core::config::ContextPolicy>,
    /// Background commands: a command that outlives the tool call and the turn
    /// that started it.
    ///
    /// Process-wide rather than per turn, because the point is that a build
    /// keeps running after the turn ended. The registry announces every start
    /// and settle on the wire, and its finish hook resumes the session a
    /// settled command belongs to when nobody collected the result inline.
    pub background: Arc<jynuu_agent::BackgroundCommands>,
}

pub struct Running {
    pub cancel: CancellationToken,
    pub message: String,
    /// The conversation this turn belongs to, so a queued request without an
    /// explicit session id targets the running conversation.
    pub session_id: Option<String>,
}

impl AppState {
    pub fn new(config: AppConfig, store: SessionStore) -> Arc<Self> {
        let effort = config.reasoning_effort;
        // The hub is built first because the task service announces through it:
        // a task that recovers at startup has to say so, and the only listener
        // that exists at that moment is the socket hub.
        let hub = Arc::new(Hub::default());
        // Background commands announce through the hub for the same reason: a
        // command that outlives its turn has to reach a window that may not
        // have been listening when the turn started.
        let background = jynuu_agent::BackgroundCommands::open(&config.data_dir);
        {
            let hub = hub.clone();
            background.set_change_listener(Arc::new(move |job| {
                hub.broadcast(ServerEvent::BackgroundCommand {
                    id: job.id.clone(),
                    command: job.command.clone(),
                    session_id: job.session_id.clone(),
                    status: job.status.as_str().to_string(),
                    exit_code: job.exit_code,
                    output_preview: job.output.clone(),
                    output_path: Some(job.output_path.clone()),
                    message: job.summary.clone(),
                });
            }));
        }
        let registry = ToolRegistry::new(config.workspace.clone()).with_background(background.clone());
        let tasks = {
            let hub = hub.clone();
            let notify: jynuu_agent::task::Notify = Arc::new(move |view| {
                hub.broadcast(ServerEvent::TaskUpdated { task: view });
            });
            Arc::new(jynuu_agent::task::TaskService::open(
                &config.data_dir,
                config.workspace.clone(),
                notify,
            ))
        };
        Arc::new(Self {
            workspace: RwLock::new(config.workspace.clone()),
            models_dir: RwLock::new(config.models_dir.clone()),
            manager: ModelManager::new(config.clone()),
            config,
            store: Arc::new(store),
            registry: RwLock::new(registry),
            focused: Mutex::new(None),
            hub,
            run: Mutex::new(None),
            picking_folder: AtomicBool::new(false),
            download: Mutex::new(crate::download::DownloadProgress::default()),
            download_cancel: std::sync::Mutex::new(None),
            shutdown: tokio::sync::watch::channel(false).0,
            effort: std::sync::RwLock::new(effort),
            class: std::sync::RwLock::new(TurnClass::Tool),
            tasks,
            pending_context: std::sync::Mutex::new(None),
            context_policy: std::sync::RwLock::new(
                jynuu_core::config::ContextPolicy::default(),
            ),
            background,
        })
    }

    /// Install the hook that resumes a session when a background command
    /// settles and nobody collected its result.
    ///
    /// Separate from `new` because the hook needs the finished `AppState`: the
    /// resume takes the run slot, writes to the store and starts a turn.
    pub fn install_background_hooks(self: &Arc<Self>) {
        let state = self.clone();
        self.background.set_finish_hook(Arc::new(move |job| {
            let state = state.clone();
            tokio::spawn(async move {
                crate::ws::resume_for_background(state, job).await;
            });
        }));
    }

    /// Read the prefix every call in a turn shares into the engine's cache.
    ///
    /// Called as soon as a model reports ready, because the alternative is
    /// paying for it after the user pressed Enter. Best effort by design: a
    /// warm that fails leaves the first turn exactly as slow as it was, and
    /// nothing about the turn depends on this having run.
    pub async fn warm_prefix(&self) {
        let Some(engine) = self.manager.engine().await else {
            return;
        };
        let workspace = self.workspace().await;
        let prefix = {
            let registry = self.registry.read().await;
            jynuu_agent::prefix_for(&registry, &workspace)
        };
        let effort = *self
            .effort
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let class = *self
            .class
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let started = std::time::Instant::now();
        match jynuu_agent::read_into_cache(&engine, &prefix, class, effort).await {
            Ok(()) => tracing::info!(
                "warmed the prompt cache in {} ms: preset {}, {} chars of catalog, {:?} turn at \
                 ceiling {:?}",
                started.elapsed().as_millis(),
                prefix.preset.id,
                prefix.catalog.len(),
                class,
                effort
            ),
            Err(error) => tracing::warn!("could not warm the prompt cache: {error}"),
        }
    }

    /// Ask the server to stop. Called by `POST /api/shutdown`; the response is
    /// sent before the listener closes, so the UI still gets its answer.
    ///
    /// `send_replace`, not `send`: `send` refuses when no receiver exists yet
    /// and leaves the value unchanged, so a request that arrived before the
    /// server subscribed would be silently dropped. `send_replace` always
    /// stores the value.
    pub fn request_shutdown(&self) {
        self.shutdown.send_replace(true);
    }

    /// Resolves once a shutdown has been requested, and immediately if one
    /// already was - a caller that subscribes late still sees it.
    pub async fn wait_for_shutdown(&self) {
        let mut asked = self.shutdown.subscribe();
        // `borrow()` reads the current value, so a request that arrived before
        // this subscription is not missed.
        if *asked.borrow_and_update() {
            return;
        }
        while asked.changed().await.is_ok() {
            if *asked.borrow_and_update() {
                return;
            }
        }
    }

    pub async fn workspace(&self) -> std::path::PathBuf {
        self.workspace.read().await.clone()
    }

    /// The live models folder: the chosen folder when there is one, else the
    /// configured default.
    pub async fn models_dir(&self) -> std::path::PathBuf {
        self.models_dir.read().await.clone()
    }

    /// Change the live root. The caller has already checked that the path is a
    /// directory; the registry follows so a tool built before the choice cannot
    /// keep resolving against the old root.
    pub async fn set_workspace(&self, path: std::path::PathBuf) {
        let path = path.canonicalize().unwrap_or(path);
        let discarded = {
            let mut pending = self
                .pending_context
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let stale = pending
                .as_ref()
                .map(|queued| queued.workspace != path)
                .unwrap_or(false);
            if stale {
                *pending = None;
            }
            stale
        };
        *self.workspace.write().await = path.clone();
        self.registry.write().await.set_workspace(path);
        if discarded {
            self.hub.broadcast(ServerEvent::ProgressNotice {
                content: "Discarded the queued context request: the workspace changed."
                    .to_string(),
                step: None,
            });
        }
    }
}
