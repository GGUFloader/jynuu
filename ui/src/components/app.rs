//! The window: a header, a session rail, the conversation, and the panels.

use crate::api;
use crate::components::{ApprovalModal, ChatPanel, Composer, FeedbackModal, FilesPanel, Header,
    ResourcesPanel, SettingsModal, Sidebar, TasksPanel, WorkspacePicker};
use crate::store::{Message, Store};
use jynuu_protocol::{ModeInfo, ModelStatus, PresetInfo, ResourceReading, SessionSummary,
    StoredMessage, ToolInfo};
use leptos::prelude::*;
use serde_json::json;
use wasm_bindgen_futures::spawn_local;

#[derive(serde::Deserialize)]
struct ToolsResponse {
    tools: Vec<ToolInfo>,
    active: Vec<String>,
    #[serde(default)]
    forced: Vec<String>,
}

#[component]
pub fn App() -> impl IntoView {
    let store = Store::new();
    provide_context(store);

    // Boot once. `Effect` runs after mount, which is where a `window` exists.
    Effect::new(move |_| {
        if store.booted.get_untracked() {
            return;
        }
        store.booted.set(true);
        boot(store);
    });

    view! {
        <div class=move || format!("shell{}", if store.show_sidebar.get() { "" } else { " rail-closed" })>
            // The rail is full height on the left; the header and the waves
            // live in the right-hand column, so the rail's navy runs edge to
            // edge like the window's own frame.
            <Show when=move || store.show_sidebar.get()>
                <Sidebar />
            </Show>
            // On a narrow window the rail is a drawer; this scrim sits under
            // it so a click on the conversation closes it. Hidden on a wide
            // window, where the rail is a column beside the conversation.
            <Show when=move || store.show_sidebar.get()>
                <div
                    class="rail-backdrop"
                    on:click=move |_| store.show_sidebar.set(false)
                ></div>
            </Show>
            <div class="main-col">
                <div class="waves" aria-hidden="true"></div>
                <Header />
                <div class="body">
                    <div class="chat-col">
                        <ChatPanel />
                        <Composer />
                    </div>
                    <Show when=move || store.show_panel.get()>
                        // On a narrow window the panel is a drawer over the
                        // conversation, so it needs a scrim and its own close
                        // button; on a wide window both are hidden by CSS.
                        <div
                            class="panel-backdrop"
                            on:click=move |_| store.show_panel.set(false)
                        ></div>
                        <div class="side-panel">
                            <div class="tabs">
                                <button
                                    class=move || format!("tab{}", if store.panel_tab.get() == "files" { " active" } else { "" })
                                    on:click=move |_| store.panel_tab.set("files".into())
                                >"Workspace"</button>
                                <button
                                    class=move || format!("tab{}", if store.panel_tab.get() == "live" { " active" } else { "" })
                                    on:click=move |_| store.panel_tab.set("live".into())
                                >"Activity"</button>
                                <button
                                    class=move || {
                                        let open = store.tasks.get().iter().filter(|task| !matches!(task.status.as_str(), "completed" | "cancelled")).count();
                                        format!(
                                            "tab{}{}",
                                            if store.panel_tab.get() == "tasks" { " active" } else { "" },
                                            if open > 0 { " busy" } else { "" },
                                        )
                                    }
                                    on:click=move |_| store.panel_tab.set("tasks".into())
                                >"Tasks"</button>
                                <button
                                    class="icon-btn panel-close"
                                    title="Close panel"
                                    aria-label="Close panel"
                                    on:click=move |_| store.show_panel.set(false)
                                >"✕"</button>
                            </div>
                            <Show
                                when=move || store.panel_tab.get() == "tasks"
                                fallback=move || view! {
                                    <Show
                                        when=move || store.panel_tab.get() == "live"
                                        fallback=move || view! { <FilesPanel /> }
                                    >
                                        <ResourcesPanel />
                                    </Show>
                                }
                            >
                                <TasksPanel />
                            </Show>
                        </div>
                    </Show>
                </div>
            </div>
            <ApprovalModal />
            <SettingsModal />
            <FeedbackModal />
            <WorkspacePicker />
        </div>
    }
}

fn boot(store: Store) {
    // The socket first: everything after this point can stream.
    api::start_socket(move |event| {
        // A turn's end is one of the two moments a resume can appear: the run
        // either finished (nothing to continue) or stopped at its ceiling (work
        // left). Asked after the event is applied, so the answer is about the
        // state file the turn just wrote.
        let ended = matches!(event, jynuu_protocol::ServerEvent::MessageComplete { .. });
        store.apply(event);
        if ended {
            refresh_resume(store);
        }
    });

    spawn_local(async move {
        // The socket's first event is the model status, so a status read here
        // is only used when nothing has been announced yet: a request that was
        // already in flight when the announcement arrived carries an older
        // answer, and letting it land would put back the "No model loaded" this
        // app was reported for. The picker owns the list itself.
        let status = api::get::<ModelStatus>("/api/model/status").await;
        if let Ok(status) = status {
            if !store.model_known.get_untracked() {
                store.model.set(status);
            }
        }
        if let Ok(download) = api::get::<crate::store::DownloadState>("/api/model/download").await
        {
            store.download.set(download);
        }
        if let Ok(folder) = api::get::<crate::store::WorkspaceInfo>("/api/models/folder").await {
            store.models_folder.set(folder);
        }
        if let Ok(response) = api::get::<ToolsResponse>("/api/tools").await {
            store.tools.set(response.tools);
            store.active_tools.set(response.active);
            store.forced_tools.set(response.forced);
        }
        if let Ok(presets) = api::get::<Vec<PresetInfo>>("/api/presets").await {
            store.presets.set(presets);
        }
        // The thinking levels come from the server, so the menu and the engine
        // cannot disagree about which ones exist.
        crate::components::thinking_menu::restore(store);
        if let Ok(sessions) = api::get::<Vec<SessionSummary>>("/api/sessions").await {
            store.sessions.set(sessions);
        }
        if let Ok(workspace) = api::get::<crate::store::WorkspaceInfo>("/api/workspace").await {
            store.workspace.set(workspace);
        }
        refresh_mode(store).await;
        reload_files(store, String::new()).await;
    });

    // Resource meters are readings, not estimates: they keep moving while the
    // app is idle, so they poll rather than update on a run.
    spawn_local(async move {
        loop {
            if let Ok(reading) = api::get::<ResourceReading>("/api/system/resources").await {
                store.resources.set(reading);
            }
            gloo_timers::future::TimeoutFuture::new(3_000).await;
        }
    });
}

pub async fn refresh_mode(store: Store) {
    let preset = store.preset.get_untracked();
    let session = store.session_id.get_untracked();
    let mut path = String::from("/api/agent/mode");
    let mut params: Vec<String> = Vec::new();
    if preset != "auto" {
        params.push(format!("preset={}", js_sys::encode_uri_component(&preset)));
    }
    if let Some(session) = session {
        params.push(format!("session_id={}", js_sys::encode_uri_component(&session)));
    }
    if !params.is_empty() {
        path.push('?');
        path.push_str(&params.join("&"));
    }
    if let Ok(mode) = api::get::<ModeInfo>(&path).await {
        store.mode.set(Some(mode));
    }
}

/// Point the app at a folder that was just chosen. A different root means a
/// different conversation: the transcript's paths no longer describe what the
/// agent would touch, and stored sessions keep their own. The caller says
/// whether it changed because this window's own `workspace_changed` event
/// arrives before the POST reply does.
pub fn switch_workspace(
    store: Store,
    workspace: crate::store::WorkspaceInfo,
    changed: bool,
) {
    store.workspace.set(workspace);
    store.workspace_picker.set(false);
    if !changed {
        return;
    }
    // The grant is about a folder. Pointing the app at another one must not
    // carry it over: "full access" that followed the user into a folder they
    // never granted it for is exactly the surprise the toggle exists to
    // prevent.
    store.full_access.set(false);
    new_conversation(store);
    spawn_local(async move {
        reload_files(store, String::new()).await;
    });
}

pub async fn reload_files(store: Store, path: String) {
    let encoded = js_sys::encode_uri_component(&path);
    let url = if path.is_empty() {
        "/api/files".to_string()
    } else {
        format!("/api/files?path={encoded}")
    };
    if let Ok(view) = api::get::<crate::store::FilesView>(&url).await {
        store.files.set(view);
    }
}

pub fn push_user_message(store: Store, text: &str) {
    store.messages.update(|messages| {
        messages.push(Message {
            id: format!("local_{}", js_sys::Date::now() as u64),
            role: "user".into(),
            content: text.to_string(),
            plan: None,
            plan_goal: None,
            stream: Vec::new(),
            cancelled: false,
            paused: false,
            turn: 0,
        });
    });
}

pub fn submit(store: Store, text: String) {
    submit_turn(store, text, false);
}

/// Continue the conversation's unfinished run instead of starting a new one.
///
/// The message travels with it because every turn records what the reader
/// asked; the run plans from the request it was started for, not from this
/// line, so the text is a label rather than the instruction. The offer is
/// cleared before sending: one click, one resume, and no way to click twice for
/// the same run.
pub fn resume_run(store: Store) {
    let Some(offer) = store.resumable.get_untracked() else {
        return;
    };
    store.resumable.set(None);
    let text = if offer.goal.trim().is_empty() {
        "Continue this run.".to_string()
    } else {
        format!("Continue this run: {}", offer.goal.trim())
    };
    submit_turn(store, text, true);
}

pub fn submit_turn(store: Store, text: String, resume: bool) {
    let text = text.trim().to_string();
    if text.is_empty() || store.streaming() {
        return;
    }
    // `api::send` drops an event when the socket is not up, and the session is
    // created before it is sent - so a message typed while the link was down
    // left an empty session behind and showed the user nothing. Refuse here,
    // where there is still something to say about it.
    if !store.connected.get_untracked() {
        store.error.set(Some(
            "The backend is not connected yet, so that message was not sent.".to_string(),
        ));
        return;
    }
    push_user_message(store, &text);
    // A new turn starts with an empty stream: the last turn's thoughts and
    // rows belong to the last turn's message. The clock starts here rather
    // than at the first event - the wait begins the moment Enter is pressed.
    store.live.set(crate::store::Live {
        active: true,
        announce: Some("Thinking...".to_string()),
        started_at: Some(js_sys::Date::now()),
        ..Default::default()
    });
    // The user just sent a message, so they are looking at the bottom by
    // definition. This is the one place `follow` is set on their behalf.
    store.follow.set(true);
    let workspace = store.workspace.with(|current| current.path.clone());

    spawn_local(async move {
        let session_id = match store.session_id.get_untracked() {
            Some(id) => Some(id),
            None => {
                let mode = store.preset.get_untracked();
                let body = if workspace.is_empty() {
                    json!({ "mode": mode })
                } else {
                    json!({ "mode": mode, "workspace": workspace.clone() })
                };
                match api::post::<_, SessionSummary>("/api/sessions", &body).await {
                    Ok(session) => {
                        store.session_id.set(Some(session.id.clone()));
                        store.sessions.update(|list| list.insert(0, session.clone()));
                        Some(session.id)
                    }
                    Err(error) => {
                        store.error.set(Some(error));
                        store.live.update(|live| live.active = false);
                        None
                    }
                }
            }
        };

        let preset = store.preset.get_untracked();
        api::send(jynuu_protocol::ClientEvent::AgentStart {
            message: text,
            workspace: if workspace.is_empty() { None } else { Some(workspace) },
            session_id,
            preset: if preset == "auto" { None } else { Some(preset) },
            active_tools: Some(store.active_tools.get_untracked()),
            tools_defaults_version: None,
            deck_type: None,
            doc_type: None,
            system_prompt: None,
            temperature: 1.0,
            max_tokens: 16_384,
            reasoning_effort: crate::components::thinking_menu::resolve(&store),
            model_path: None,
            full_access: store.full_access.get_untracked(),
            resume,
        });
    });
}

/// Load one stored conversation. The plan rides the reply, so a reloaded turn
/// draws the same steps it drew live.
pub fn open_session(store: Store, id: String) {
    store.session_id.set(Some(id.clone()));
    // A stored conversation belongs to the folder it was started in. Reopen
    // that folder so its paths still describe what the next turn would touch.
    let workspace = store.sessions.with(|list| {
        list.iter()
            .find(|session| session.id == id)
            .map(|session| session.workspace.clone())
    });
    spawn_local(async move {
        if let Some(path) = workspace {
            let current = store.workspace.with(|workspace| workspace.path.clone());
            if !path.is_empty() && path != current {
                match api::post::<_, crate::store::WorkspaceInfo>(
                    "/api/workspace",
                    &json!({ "path": path }),
                )
                .await
                {
                    Ok(info) => store.workspace.set(info),
                    Err(error) => store.error.set(Some(error)),
                }
            }
        }
        let url = format!("/api/sessions/{id}/messages");
        match api::get::<Vec<StoredMessage>>(&url).await {
            Ok(messages) => store.hydrate(messages),
            Err(error) => store.error.set(Some(error)),
        }
        // The derived context view for this conversation: entries after any
        // manual pin/forget, the checkpoint revision and any stored note.
        if let Ok(context) =
            api::get::<crate::store::SessionContext>(&format!("/api/sessions/{id}/context")).await
        {
            store.memory.set(context.entries);
            if let Some(usage) = context.usage {
                store.context_usage.set(Some(usage));
            }
            if let Some(note) = context.note {
                store.context_note.set(Some(note.text));
            }
        }
        // A run stopped at its ceiling yesterday is still resumable today, and
        // the window that would offer it was closed in between. Opening the
        // conversation is the moment to find out.
        refresh_resume(store);
        refresh_mode(store).await;
    });
}

/// Ask the server whether this conversation has a run left to finish.
///
/// Called when a conversation is opened and when a turn ends - the only two
/// moments the answer can change. A failed read is not an answer, so it leaves
/// whatever is on screen alone rather than retracting an offer that is still
/// true.
pub fn refresh_resume(store: Store) {
    let Some(id) = store.session_id.get_untracked() else {
        store.resumable.set(None);
        return;
    };
    spawn_local(async move {
        let path = format!("/api/sessions/{id}/run");
        match api::get::<crate::store::RunOffer>(&path).await {
            Ok(offer) if offer.resumable => store.resumable.set(Some(offer)),
            // Nothing to continue: a run that finished, was cancelled, or never
            // existed are one answer here, because the composer draws the same
            // thing for all three.
            Ok(_) => store.resumable.set(None),
            Err(_) => {}
        }
    });
}

pub fn new_conversation(store: Store) {
    store.clear_conversation();
    spawn_local(async move {
        refresh_mode(store).await;
    });
}
