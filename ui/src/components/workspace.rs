//! The folder chooser: recent folders, or the operating system's own picker.

use crate::api;
use crate::components::app::switch_workspace;
use crate::store::{Store, WorkspaceInfo};
use leptos::prelude::*;
use serde_json::json;
use wasm_bindgen_futures::spawn_local;

#[component]
pub fn WorkspacePicker() -> impl IntoView {
    let store = expect_context::<Store>();
    let open = store.workspace_picker;
    let recent = RwSignal::new(Vec::<WorkspaceInfo>::new());
    let loading = RwSignal::new(false);
    let picking = RwSignal::new(false);
    let saving = RwSignal::new(None::<String>);
    let error = RwSignal::new(None::<String>);

    let load_recent = move || {
        loading.set(true);
        error.set(None);
        spawn_local(async move {
            match api::get::<Vec<WorkspaceInfo>>("/api/workspace/recent").await {
                Ok(folders) => recent.set(folders),
                Err(message) => error.set(Some(message)),
            }
            loading.set(false);
        });
    };

    // Every opening shows the folders as they are now, newest first.
    Effect::new(move |was_open: Option<bool>| {
        let now = open.get();
        if now && was_open != Some(true) {
            load_recent();
        }
        now
    });

    // Adopt one folder. `changed` is measured before the request because the
    // server's own `workspace_changed` event can arrive before the reply.
    let adopt = move |path: String| {
        if saving.get_untracked().is_some() || picking.get_untracked() {
            return;
        }
        let before = store.workspace.with(|current| current.path.clone());
        let changed = path != before;
        saving.set(Some(path.clone()));
        error.set(None);
        spawn_local(async move {
            let result =
                api::post::<_, WorkspaceInfo>("/api/workspace", &json!({ "path": path })).await;
            saving.set(None);
            match result {
                Ok(workspace) => {
                    open.set(false);
                    switch_workspace(store, workspace, changed);
                }
                Err(message) => error.set(Some(message)),
            }
        });
    };

    // The operating system dialog runs in the server process, so the same
    // button works in the desktop window and in a browser tab.
    let browse = move |_| {
        if picking.get_untracked() || saving.get_untracked().is_some() {
            return;
        }
        let before = store.workspace.with(|current| current.path.clone());
        picking.set(true);
        error.set(None);
        spawn_local(async move {
            let result =
                api::post::<_, Option<WorkspaceInfo>>("/api/workspace/pick", &json!({})).await;
            picking.set(false);
            match result {
                Ok(Some(workspace)) => {
                    let changed = workspace.path != before;
                    open.set(false);
                    switch_workspace(store, workspace, changed);
                }
                // Canceling the dialog leaves the chooser open on its list.
                Ok(None) => {}
                Err(message) => error.set(Some(message)),
            }
        });
    };

    view! {
        <Show when=move || open.get()>
            <div class="backdrop" on:click=move |_| open.set(false)>
                <div
                    class="modal workspace-modal"
                    on:click=|event| event.stop_propagation()
                >
                    <div class="modal-head">
                        <b>"Choose a workspace"</b>
                        <div style="flex:1"></div>
                        <button class="icon-btn" title="Close" on:click=move |_| open.set(false)>"✕"</button>
                    </div>
                    <div class="modal-body">
                        <button
                            class="btn primary picker-native"
                            disabled=move || picking.get() || saving.get().is_some()
                            on:click=browse
                        >
                            {move || if picking.get() { "Waiting for File Explorer..." } else { "Open File Explorer" }}
                        </button>
                        <div class="picker-hint">
                            "Pick any folder in the system folder dialog; it becomes the workspace."
                        </div>
                        <Show when=move || picking.get() || saving.get().is_some()>
                            <div class="picker-status">
                                {move || if picking.get() {
                                    "File Explorer is open - choose a folder there."
                                } else {
                                    "Opening the folder..."
                                }}
                            </div>
                        </Show>
                        <Show when=move || error.get().is_some()>
                            <div class="notice err">{move || error.get().unwrap_or_default()}</div>
                        </Show>

                        <div class="picker-section-label">"Recent folders"</div>
                        <Show when=move || loading.get()>
                            <div class="picker-empty">"Reading recent folders..."</div>
                        </Show>
                        <Show when=move || !loading.get() && recent.get().is_empty()>
                            <div class="picker-empty">
                                "No recent folders yet. Open File Explorer to choose one."
                            </div>
                        </Show>
                        <div class="recent-list">
                            {move || {
                                let current = store.workspace.get().path;
                                recent.get().into_iter().map(|folder| {
                                    let path = folder.path.clone();
                                    let title = folder.path.clone();
                                    let text = folder.path.clone();
                                    let name = folder.name.clone();
                                    let is_current = folder.path == current;
                                    view! {
                                        <button
                                            class="recent-item"
                                            disabled=move || saving.get().is_some() || picking.get()
                                            title=title
                                            on:click=move |_| adopt(path.clone())
                                        >
                                            <span class="recent-name">{name}</span>
                                            <Show when=move || is_current>
                                                <span class="recent-badge">"Current"</span>
                                            </Show>
                                            <span class="recent-path">{text}</span>
                                        </button>
                                    }
                                }).collect::<Vec<_>>()
                            }}
                        </div>
                    </div>
                    <div class="modal-foot">
                        <span class="picker-foot-note">
                            "The folder becomes the root the agent reads and writes in. Picking a different folder starts a new conversation."
                        </span>
                        <button class="btn" on:click=move |_| open.set(false)>"Cancel"</button>
                    </div>
                </div>
            </div>
        </Show>
    }
}
