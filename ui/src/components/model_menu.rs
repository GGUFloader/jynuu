//! The model picker: a menu with a container of its own.
//!
//! This replaced a bare `<select>` inside a status chip. That control had no
//! chevron and no border, so it read as a label, and with the one model this
//! app pins already loaded, choosing it again fired no `change` event - the
//! click did nothing at all. A menu states what it is, shows the whole list
//! whether or not there is anything to switch to, and marks the running model.
//!
//! The menu owns loading, unloading and downloading. Settings no longer
//! duplicates any of it.
//!
//! Two things it must not do, both of which it used to:
//!
//! * **Answer a click with nothing.** A load takes minutes on a CPU-bound model
//!   and the menu used to close and say nothing at all until it finished, so a
//!   working switch was indistinguishable from a broken one. The row now says
//!   "Loading…" and the trigger names the file being started.
//! * **Trust the list it drew.** Which row is running comes from the server
//!   (`/api/models`), and the server now says when that changes; the list is
//!   re-read on that event rather than assumed to be current.

use crate::api;
use crate::store::{ModelChoice, RowAction, Store};
use leptos::prelude::*;
use serde_json::json;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::spawn_local;

/// A model operation in flight.
///
/// The engine reports no progress while it starts - llama.cpp prints to its own
/// log - so the honest thing the UI can say is which file it is working on and
/// that it is working. Without it a click looked like a no-op.
#[derive(Clone, PartialEq, Eq)]
enum Busy {
    /// Starting this file. The path is the row's, so the row can say so.
    Loading(String),
    /// Stopping the engine; nothing is loading.
    Unloading,
}

/// A byte count in the units a transfer is watched in. Two decimals above a
/// gigabyte, so a 35 GB download visibly moves between frames, and one below
/// it so a small shard still shows progress.
fn bytes_label(bytes: u64) -> String {
    if bytes >= 1_000_000_000 {
        format!("{:.2} GB", bytes as f64 / 1e9)
    } else if bytes >= 1_000_000 {
        format!("{:.1} MB", bytes as f64 / 1e6)
    } else if bytes >= 1_000 {
        format!("{:.0} KB", bytes as f64 / 1e3)
    } else {
        format!("{bytes} B")
    }
}

/// How much of a transfer is done, 0-100.
///
/// A total the server has not reported yet reads as 0%: the bar has nowhere to
/// fill to, and the byte counts still say what is happening.
fn percent(downloaded: u64, total: Option<u64>) -> u64 {
    match total {
        Some(total) if total > 0 => {
            ((downloaded as f64 / total as f64) * 100.0)
                .floor()
                .clamp(0.0, 100.0) as u64
        }
        _ => 0,
    }
}

/// The inline style that fills a progress bar to `percent` of its track.
fn bar_width(percent: u64) -> String {
    format!("width: {}%", percent.min(100))
}

#[component]
pub fn ModelMenu() -> impl IntoView {
    let store = expect_context::<Store>();
    let open = RwSignal::new(false);
    let busy = RwSignal::new(None::<Busy>);

    // Escape closes the menu wherever the focus is. One listener for the
    // component's life, removed with it; the callback does nothing while the
    // menu is shut.
    let handle = window_event_listener_untyped("keydown", move |event| {
        if !open.get_untracked() {
            return;
        }
        let key = event.unchecked_into::<web_sys::KeyboardEvent>().key();
        if key == "Escape" {
            open.set(false);
        }
    });
    on_cleanup(move || handle.remove());

    // A finished load changes which file is the selection, so the list is read
    // again rather than guessing the answer from the status alone.
    let refresh = move || {
        spawn_local(async move {
            if let Ok(list) = api::get::<Vec<ModelChoice>>("/api/models").await {
                store.models.set(list);
            }
        });
    };

    // The status after a refusal, read rather than assumed: a launch that fails
    // before it starts leaves the running engine alone, and one that fails
    // after it was stopped leaves nothing running. The two are different
    // screens and only the server knows which happened.
    let reread_status = move || {
        spawn_local(async move {
            if let Ok(status) = api::get::<jynuu_protocol::ModelStatus>("/api/model/status").await {
                store.model.set(status);
            }
        });
    };

    // Choosing a file is the whole selection: the manager unloads the running
    // engine and loads this one under its own lock.
    let load_path = move |path: String| {
        if busy.get_untracked().is_some() || path.is_empty() {
            return;
        }
        busy.set(Some(Busy::Loading(path.clone())));
        spawn_local(async move {
            let result = api::post::<_, jynuu_protocol::ModelStatus>(
                "/api/model/load",
                &json!({ "path": path }),
            )
            .await;
            busy.set(None);
            match result {
                Ok(status) => {
                    store.error.set(None);
                    store.model.set(status);
                }
                Err(error) => {
                    store.error.set(Some(error));
                    reread_status();
                }
            }
            refresh();
        });
    };

    // Load the preferred file. A finished download uses this too.
    let load_default = move || {
        if busy.get_untracked().is_some() {
            return;
        }
        busy.set(Some(Busy::Loading(String::new())));
        spawn_local(async move {
            let result =
                api::post::<_, jynuu_protocol::ModelStatus>("/api/model/load", &json!({})).await;
            busy.set(None);
            match result {
                Ok(status) => {
                    store.error.set(None);
                    store.model.set(status);
                }
                Err(error) => {
                    store.error.set(Some(error));
                    reread_status();
                }
            }
            refresh();
        });
    };

    let unload = move || {
        if busy.get_untracked().is_some() {
            return;
        }
        busy.set(Some(Busy::Unloading));
        spawn_local(async move {
            let result =
                api::post::<_, jynuu_protocol::ModelStatus>("/api/model/unload", &json!({}))
                    .await;
            busy.set(None);
            match result {
                Ok(status) => store.model.set(status),
                Err(error) => {
                    store.error.set(Some(error));
                    reread_status();
                }
            }
            refresh();
        });
    };

    // The row for a file that is not on disk asks for it; progress arrives on
    // the socket, because a 35 GB body outlives any request. The catalogue id
    // goes with the request: there is more than one model to fetch now, and a
    // download that does not say which one is a download of the wrong file.
    let download_model = move |model: Option<String>| {
        spawn_local(async move {
            let result = api::post::<_, serde_json::Value>(
                "/api/model/download",
                &json!({ "model": model }),
            )
            .await;
            if let Err(error) = result {
                store.error.set(Some(error));
            }
        });
    };

    // The folder picker for the models folder: the default lives under
    // %APPDATA% on C:, so a folder on another drive is how a full system drive
    // is avoided. Choosing a folder swaps the live folder and re-reads the rows.
    let select_models_folder = move || {
        spawn_local(async move {
            match api::post::<_, Option<crate::store::WorkspaceInfo>>(
                "/api/models/pick-folder",
                &json!({ "title": "Select the models folder" }),
            )
            .await
            {
                Ok(Some(folder)) => {
                    store.models_folder.set(folder);
                    if let Ok(list) = api::get::<Vec<ModelChoice>>("/api/models").await {
                        store.models.set(list);
                    }
                }
                Ok(None) => {}
                Err(error) => store.error.set(Some(error)),
            }
        });
    };

    // A download asks where to put the weights first, because 35 GB on the
    // system drive is often the difference between a download and a full disk.
    // The chosen folder becomes the live models folder, then the transfer
    // starts into it. Cancelling the dialog starts nothing.
    let pick_and_download = move |model: Option<String>| {
        spawn_local(async move {
            match api::post::<_, Option<crate::store::WorkspaceInfo>>(
                "/api/models/pick-folder",
                &json!({ "title": "Choose where to download the model" }),
            )
            .await
            {
                Ok(Some(folder)) => {
                    store.models_folder.set(folder);
                    if let Ok(list) = api::get::<Vec<ModelChoice>>("/api/models").await {
                        store.models.set(list);
                    }
                    let result = api::post::<_, serde_json::Value>(
                        "/api/model/download",
                        &json!({ "model": model }),
                    )
                    .await;
                    if let Err(error) = result {
                        store.error.set(Some(error));
                    }
                }
                Ok(None) => {}
                Err(error) => store.error.set(Some(error)),
            }
        });
    };

    // Cancel stops the running transfer and keeps the bytes already on disk;
    // Resume starts the same model again, and the server continues from its
    // `.part` file with a Range request.
    let cancel_download = move || {
        spawn_local(async move {
            let result = api::post::<_, serde_json::Value>(
                "/api/model/download/cancel",
                &json!({}),
            )
            .await;
            if let Err(error) = result {
                store.error.set(Some(error));
            }
        });
    };
    let resume_download = move || {
        let model = store.download.with(|state| state.model.clone());
        download_model(model);
    };

    // Every row answers the click. The row that is already running closes the
    // menu, which is the visible proof the click landed; the row that has to be
    // loaded keeps the menu open and says so, because a load is minutes of
    // nothing to watch.
    let choose = move |path: String| {
        if busy.get_untracked().is_some() || store.download.with(|state| state.downloading) {
            return;
        }
        // The row as it is now, not as it was when the list was drawn: a
        // finished download turns the same path from "Download" into "Load".
        let Some(choice) = store
            .models
            .with(|list| list.iter().find(|row| row.path == path).cloned())
        else {
            return;
        };
        match choice.row_action() {
            RowAction::Nothing => open.set(false),
            RowAction::Download => {
                open.set(false);
                pick_and_download(choice.model.clone());
            }
            RowAction::Load => load_path(choice.path),
        }
    };

    // A finished transfer is a file that now exists: re-read the list and load
    // *that* model, not the default one. The download says which model it was
    // for, so a person who asked for a model does not end up running another
    // they already had.
    Effect::new(move |previous: Option<String>| {
        let state = store.download.with(|state| state.state.clone());
        if state == "done" && previous.as_deref() != Some("done") {
            let wanted = store.download.with(|state| state.model.clone());
            spawn_local(async move {
                // Re-read first: the file just landed in the live models
                // folder, which may be a folder chosen for this download.
                if let Ok(list) = api::get::<Vec<ModelChoice>>("/api/models").await {
                    store.models.set(list);
                }
                let path = wanted.and_then(|id| {
                    store.models.with(|list| {
                        list.iter()
                            .find(|row| row.model.as_deref() == Some(id.as_str()))
                            .map(|row| row.path.clone())
                    })
                });
                match path {
                    Some(path) => load_path(path),
                    None => load_default(),
                }
            });
        }
        state
    });

    // Which row is running is the server's answer, so the list is re-read
    // whenever that answer changes - not only when this menu changed it.
    // Startup auto-load finishes after first paint, and a second window can
    // load too; either way the mark on the list has to move with the engine.
    let drawn = StoredValue::new(None::<Option<String>>);
    Effect::new(move |_| {
        let running = store
            .model
            .with(|status| status.path.clone().filter(|_| status.loaded));
        if drawn.get_value() != Some(running.clone()) {
            drawn.set_value(Some(running));
            refresh();
        }
    });

    let loaded = move || store.model.with(|status| status.loaded);
    let downloading = move || store.download.with(|state| state.downloading);
    let paused = move || store.download.with(|state| state.state == "cancelled");
    let has_total = move || store.download.with(|state| state.total.is_some_and(|total| total > 0));
    let pct = move || store.download.with(|state| percent(state.downloaded, state.total));
    let present = move || {
        store
            .models
            .with(|list| list.iter().any(|choice| !choice.downloadable))
    };

    // The name of the file being started, if one is.
    let loading_name = move || {
        let Some(Busy::Loading(path)) = busy.get() else {
            return None;
        };
        if path.is_empty() {
            return Some(String::new());
        }
        store.models.with(|list| {
            list.iter()
                .find(|row| row.path == path)
                .map(|row| row.name.clone())
        })
    };

    // What the trigger says. A loaded model is named; a download or a load in
    // flight says so; anything else says there is nothing running.
    let current = move || {
        if downloading() {
            return if has_total() {
                format!("Downloading… {}%", pct())
            } else {
                "Downloading…".to_string()
            };
        }
        if paused() {
            return if has_total() {
                format!("Download paused · {}%", pct())
            } else {
                "Download paused".to_string()
            };
        }
        match busy.get() {
            Some(Busy::Loading(_)) => {
                return match loading_name() {
                    Some(name) if !name.is_empty() => format!("Loading {name}…"),
                    _ => "Loading model…".to_string(),
                }
            }
            Some(Busy::Unloading) => return "Unloading…".to_string(),
            None => {}
        }
        store.model.with(|status| {
            if status.loaded {
                status
                    .label
                    .clone()
                    .or_else(|| status.path.clone())
                    .unwrap_or_else(|| "model loaded".to_string())
            } else {
                "No model loaded".to_string()
            }
        })
    };

    let dot = move || {
        if store.model.with(|status| status.error.is_some()) {
            "dot err"
        } else if paused() {
            "dot warn"
        } else if busy.get().is_some() {
            "dot busy"
        } else if loaded() {
            "dot ok"
        } else {
            "dot"
        }
    };

    // What is being fetched, so a bar in a menu says which model it belongs to
    // and, for a split model, which file is being written. The name is kept
    // apart from the numbers below: a long name may be ellipsized, the counts
    // never are.
    let progress_name = move || {
        let (model, file) = store.download.with(|state| (state.model.clone(), state.file.clone()));
        let name = store.models.with(|list| {
            model.as_ref().and_then(|id| {
                list.iter()
                    .find(|row| row.model.as_ref() == Some(id))
                    .map(|row| row.name.clone())
            })
        });
        match (name, file) {
            (Some(name), Some(file)) => format!("{name} · {file}"),
            (Some(name), None) => name,
            (None, Some(file)) => file,
            (None, None) => "Model download".to_string(),
        }
    };

    // The three numbers a transfer is watched by: how much has arrived, how
    // much is left and how big the file is. They wrap rather than clip, so a
    // narrow menu still shows every one of them.
    let downloaded_label = move || store.download.with(|state| bytes_label(state.downloaded));
    let remaining_label = move || {
        store.download.with(|state| match state.total {
            Some(total) => bytes_label(total.saturating_sub(state.downloaded)),
            None => "—".to_string(),
        })
    };
    let total_label = move || {
        store.download.with(|state| match state.total {
            Some(total) if total > 0 => format!("of {}", bytes_label(total)),
            _ => String::new(),
        })
    };

    let progress_state = move || {
        if paused() {
            "Paused — resume to continue".to_string()
        } else {
            "Downloading".to_string()
        }
    };

    let trigger_title = move || {
        if !downloading() && !paused() {
            return "Choose which model is loaded".to_string();
        }
        let (downloaded, total) = store.download.with(|state| (state.downloaded, state.total));
        match total {
            Some(total) if total > 0 => format!(
                "{}% · {} downloaded · {} left",
                percent(downloaded, Some(total)),
                bytes_label(downloaded),
                bytes_label(total.saturating_sub(downloaded))
            ),
            _ => format!("{} downloaded", bytes_label(downloaded)),
        }
    };

    // The style attribute is the whole declaration, not just a value: a bare
    // "52%" is not valid CSS, the browser drops it and the fill falls back to
    // auto width - a full bar at 52% downloaded.
    let progress_width = move || bar_width(pct());

    view! {
        <div class="model-menu-wrap">
            <button
                class=move || format!("model-trigger{}", if open.get() { " open" } else { "" })
                aria-haspopup="menu"
                aria-expanded=move || open.get()
                title=trigger_title
                on:click=move |_| open.update(|value| *value = !*value)
            >
                <span class=dot></span>
                <span class="model-trigger-name">{current}</span>
                <span class="model-trigger-caret" aria-hidden="true">"▾"</span>
            </button>

            <Show when=move || open.get()>
                // A click anywhere outside the menu closes it. The backdrop
                // sits under the menu, so a click on a row reaches the row.
                <div class="menu-backdrop" on:click=move |_| open.set(false)></div>
                <div class="model-menu" role="menu">
                    <div class="model-menu-head">
                        <b>"Model"</b>
                        <div style="flex:1"></div>
                        <span>{move || {
                            if loaded() { "loaded" } else { "not loaded" }
                        }}</span>
                    </div>

                    <div class="model-menu-folder">
                        <span class="model-menu-folder-label">"Models folder"</span>
                        <div class="model-menu-folder-row">
                            <span
                                class="model-menu-folder-path"
                                title=move || store.models_folder.with(|folder| folder.path.clone())
                            >
                                {move || {
                                    let folder = store.models_folder.get();
                                    if folder.path.is_empty() { "default".to_string() } else { folder.path }
                                }}
                            </span>
                            <button
                                class="btn"
                                disabled=move || downloading()
                                title="Choose a folder on another drive for your models"
                                on:click=move |_| select_models_folder()
                            >"Select folder…"</button>
                        </div>
                    </div>

                    <Show
                        when=move || !store.models.with(|list| list.is_empty())
                        fallback=move || view! {
                            <div class="model-menu-empty">
                                "No models are offered yet."
                            </div>
                        }
                    >
                        <div class="model-menu-list">
                            <For
                                each=move || store.models.get()
                                key=|choice| choice.path.clone()
                                let:choice
                            >
                                {
                                    let path = choice.path.clone();
                                    let title = choice.path.clone();
                                    let click_path = choice.path.clone();
                                    // `For` keeps a row whose key has not
                                    // changed, so this row outlives the list
                                    // it was built from. Reading the snapshot
                                    // would leave a finished download still
                                    // offering "Download" for a file that is
                                    // now on disk. The row reads itself from
                                    // the signal instead.
                                    let live = Signal::derive(move || {
                                        store.models.with(|list| {
                                            list.iter()
                                                .find(|candidate| candidate.path == path)
                                                .cloned()
                                        })
                                    });
                                    let starting_path = click_path.clone();
                                    // A row that is starting says so, in place
                                    // of the action it would otherwise offer:
                                    // "Load" on a row that is already loading is
                                    // a button that lies about what a click did.
                                    let starting = Signal::derive(move || {
                                        matches!(
                                            busy.get(),
                                            Some(Busy::Loading(path)) if !path.is_empty() && path == starting_path
                                        )
                                    });
                                    view! {
                                        <button
                                            class=move || {
                                                let row = live.get();
                                                format!(
                                                    "model-row{}{}{}",
                                                    if row.as_ref().is_some_and(|row| row.selected) { " selected" } else { "" },
                                                    if row.as_ref().is_some_and(|row| row.downloadable) { " downloadable" } else { "" },
                                                    if starting.get() { " loading" } else { "" }
                                                )
                                            }
                                            role="menuitem"
                                            title=title
                                            on:click=move |_| choose(click_path.clone())
                                        >
                                            <span class="model-row-check" aria-hidden="true">
                                                {move || if live.get().is_some_and(|row| row.selected) { "✓" } else { "" }}
                                            </span>
                                            <span class="model-row-text">
                                                <span class="model-row-name">
                                                    {move || live.get().map(|row| row.name).unwrap_or_default()}
                                                </span>
                                                <span class="model-row-meta">
                                                    {move || match live.get() {
                                                        Some(row) if row.downloadable => {
                                                            let size = row.size_label();
                                                            if size.is_empty() {
                                                                "not on disk yet".to_string()
                                                            } else {
                                                                format!("not on disk yet · {size}")
                                                            }
                                                        }
                                                        Some(row) => row.quant.unwrap_or_default(),
                                                        None => String::new(),
                                                    }}
                                                </span>
                                            </span>
                                            <span class="model-row-action">
                                                {move || {
                                                    if starting.get() {
                                                        "Loading…".to_string()
                                                    } else {
                                                        live.get().map(|row| row.action()).unwrap_or("Load").to_string()
                                                    }
                                                }}
                                            </span>
                                        </button>
                                    }
                                }
                            </For>
                        </div>
                    </Show>

                    <Show when=move || downloading() || paused()>
                        <div class="model-menu-progress">
                            <div class="model-menu-progress-head">
                                <span
                                    class="model-menu-progress-name"
                                    title=move || progress_name()
                                >{progress_name}</span>
                                <span class="model-menu-progress-pct">
                                    {move || if has_total() { format!("{}%", pct()) } else { String::new() }}
                                </span>
                            </div>
                            <div class=move || format!("model-menu-bar{}", if paused() { " paused" } else { "" })>
                                <div style=progress_width></div>
                            </div>
                            <div class="model-menu-progress-stats">
                                <span class="model-menu-stat">
                                    <b>{downloaded_label}</b>" downloaded"
                                </span>
                                <span class="model-menu-stat">
                                    <b>{remaining_label}</b>" left"
                                </span>
                                <span class="model-menu-stat total">{total_label}</span>
                            </div>
                            <div class="model-menu-progress-row">
                                <span class="model-menu-progress-text">{progress_state}</span>
                                <Show
                                    when=downloading
                                    fallback=move || view! {
                                        <button
                                            class="btn primary"
                                            on:click=move |_| resume_download()
                                        >"Resume"</button>
                                    }
                                >
                                    <button
                                        class="btn"
                                        on:click=move |_| cancel_download()
                                    >"Cancel"</button>
                                </Show>
                            </div>
                        </div>
                    </Show>

                    <Show when=move || store.error.get().is_some()>
                        <div class="model-error" role="alert">
                            <span class="dot err"></span>
                            <div class="model-error-text">
                                {move || store.error.get().unwrap_or_default()}
                            </div>
                        </div>
                    </Show>

                    <div class="model-menu-foot">
                        <Show when=move || !loaded() && present()>
                            <button
                                class="btn primary"
                                disabled=move || busy.get().is_some() || downloading()
                                on:click=move |_| {
                                    open.set(false);
                                    load_default();
                                }
                            >"Load model"</button>
                        </Show>
                        <Show when=loaded>
                            <button
                                class="btn"
                                disabled=move || busy.get().is_some()
                                on:click=move |_| {
                                    open.set(false);
                                    unload();
                                }
                            >"Unload"</button>
                        </Show>
                        <div style="flex:1"></div>
                        <button class="btn" on:click=move |_| open.set(false)>"Close"</button>
                    </div>
                </div>
            </Show>
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_transfer_reports_percentage_downloaded_and_remaining() {
        let total = Some(35_200_000_000);
        assert_eq!(percent(0, total), 0);
        assert_eq!(percent(8_800_000_000, total), 25);
        assert_eq!(percent(35_200_000_000, total), 100);
        assert_eq!(percent(40_000_000_000, total), 100, "never above 100%");
        assert_eq!(percent(4_000, Some(0)), 0, "a zero total has no percentage");
        assert_eq!(percent(4_000, None), 0, "an unknown total has no percentage");
    }

    #[test]
    fn a_progress_bar_style_carries_the_property_not_only_the_number() {
        // "52%" alone is not CSS: the fill ignored it and drew a full bar.
        assert_eq!(bar_width(52), "width: 52%");
        assert_eq!(bar_width(140), "width: 100%");
    }

    #[test]
    fn byte_counts_are_shown_in_the_unit_they_are_read_in() {
        assert_eq!(bytes_label(0), "0 B");
        assert_eq!(bytes_label(512), "512 B");
        assert_eq!(bytes_label(1_500_000), "1.5 MB");
        assert_eq!(bytes_label(35_200_000_000), "35.20 GB");
    }
}
