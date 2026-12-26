//! The workspace column: a real tree over the same `/api/files` the agent's
//! tools use. A file opens its own text - nothing here renders a page.

use crate::api;
use crate::components::app::reload_files;
use crate::store::{Entry, Store};
use leptos::prelude::*;
use std::time::Duration;
use wasm_bindgen_futures::spawn_local;

#[component]
pub fn FilesPanel() -> impl IntoView {
    let store = expect_context::<Store>();
    let files = store.files;
    let preview = RwSignal::new(None::<(String, String)>);

    // The chooser in the header can change the root while this panel is open;
    // show the new folder's top level instead of the previous root's contents.
    Effect::new(move |previous: Option<String>| {
        let path = store.workspace.with(|workspace| workspace.path.clone());
        if previous.as_deref().is_some_and(|last| last != path) {
            spawn_local(async move { reload_files(store, String::new()).await });
        }
        path
    });

    // While `organize_files` is running, copies land in `organized/` one by
    // one. Refresh the visible folder periodically so the tree itself shows
    // folders and files arriving, and once more right after it finishes.
    let was_organizing = RwSignal::new(false);
    let refreshing = RwSignal::new(false);
    let interval = set_interval_with_handle(
        move || {
            let organizing = store.live.with(|live| {
                live.active
                    && live.stream.iter().any(|entry| {
                        matches!(
                            &entry.entry,
                            Entry::Row(row)
                                if row.tool.as_deref() == Some("organize_files")
                                    && row.activity.as_ref().is_some_and(|feed| !feed.finished)
                        )
                    })
            });
            let finished_now = was_organizing.get_untracked() && !organizing;
            was_organizing.set(organizing);
            if (organizing || finished_now) && !refreshing.get_untracked() {
                let path = files.with_untracked(|view| view.path.clone());
                refreshing.set(true);
                spawn_local(async move {
                    let encoded = js_sys::encode_uri_component(&path);
                    let url = if path.is_empty() {
                        "/api/files".to_string()
                    } else {
                        format!("/api/files?path={encoded}")
                    };
                    if let Ok(view) = api::get::<crate::store::FilesView>(&url).await {
                        if files.with_untracked(|current| current.path.clone()) == path {
                            store.files.set(view);
                        }
                    }
                    refreshing.set(false);
                });
            }
        },
        Duration::from_millis(800),
    )
    .ok();
    on_cleanup(move || {
        if let Some(handle) = interval {
            handle.clear();
        }
    });

    let current = move || files.with(|view| view.path.clone());

    let crumbs = move || {
        let path = current();
        let mut parts: Vec<(String, String)> = vec![("workspace".into(), String::new())];
        let mut accumulated = String::new();
        for segment in path.split(['/', '\\']).filter(|segment| !segment.is_empty()) {
            if !accumulated.is_empty() {
                accumulated.push('/');
            }
            accumulated.push_str(segment);
            parts.push((segment.to_string(), accumulated.clone()));
        }
        parts
    };

    let open = move |path: String| {
        preview.set(None);
        spawn_local(async move {
            reload_files(store, path).await;
        });
    };

    let read = move |path: String| {
        api::focus_document(&path);
        spawn_local(async move {
            let encoded = js_sys::encode_uri_component(&path);
            let url = format!("/api/files/raw?path={encoded}");
            match api::get_text(&url).await {
                Ok(text) => preview.set(Some((path, text))),
                Err(error) => preview.set(Some((path, error))),
            }
        });
    };

    view! {
        <div class="side-scroll">
            <div class="panel">
                <div class="panel-head">
                    <b>"Workspace"</b>
                    <div style="flex:1"></div>
                    <button class="btn" style="height:24px;padding:0 9px;font-size:11.4px" title="Choose another folder" on:click=move |_| store.workspace_picker.set(true)>"Folder"</button>
                    <button class="icon-btn" title="Refresh" on:click=move |_| {
                        let path = current();
                        spawn_local(async move { reload_files(store, path).await });
                    }>"⟳"</button>
                </div>
                <div style="padding:8px 10px 10px">
                    <div class="crumbs">
                        {move || crumbs().into_iter().map(|(label, path)| {
                            view! {
                                <button on:click=move |_| open(path.clone())>{label}</button>
                                <span>"/"</span>
                            }
                        }).collect::<Vec<_>>()}
                    </div>
                    <div class="tree">
                        {move || {
                            let entries = files.with(|view| view.entries.clone());
                            if entries.is_empty() {
                                return view! {
                                    <div class="meter-none" style="padding:8px 4px">
                                        "This folder is empty."
                                    </div>
                                }.into_any();
                            }
                            entries.into_iter().map(|entry| {
                                let name = entry.name.clone();
                                let path = entry.path.clone();
                                let directory = entry.directory;
                                let size = if directory { String::new() } else { human_size(entry.size) };
                                let glyph = if directory { "▸" } else { "·" };
                                view! {
                                    <button
                                        class="tree-item"
                                        title=path.clone()
                                        on:click=move |_| {
                                            if directory {
                                                open(path.clone());
                                            } else {
                                                read(path.clone());
                                            }
                                        }
                                    >
                                        <span class="glyph">{glyph}</span>
                                        <span>{name}</span>
                                        <span class="size">{size}</span>
                                    </button>
                                }
                            }).collect::<Vec<_>>().into_any()
                        }}
                    </div>
                </div>
            </div>

            <Show when=move || preview.get().is_some()>
                <div class="panel">
                    <div class="panel-head">
                        <b>{move || preview.with(|value| value.as_ref().map(|(path, _)| {
                            path.rsplit(['/', '\\']).next().unwrap_or(path).to_string()
                        }).unwrap_or_default())}</b>
                        <div style="flex:1"></div>
                        <button class="icon-btn" title="Close" on:click=move |_| preview.set(None)>"✕"</button>
                    </div>
                    <pre class="diff" style="max-height:340px;border:none;border-radius:0;margin:0">{move || {
                        preview.with(|value| value.as_ref().map(|(_, text)| clip(text, 6000)).unwrap_or_default())
                    }}</pre>
                </div>
            </Show>
        </div>
    }
}

fn human_size(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["B", "KB", "MB", "GB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

fn clip(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max).collect();
    out.push_str("\n… (truncated)");
    out
}
