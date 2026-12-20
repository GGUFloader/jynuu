//! Settings: the model, the tool switches, and what this build is.

use crate::api;
use crate::store::Store;
use leptos::prelude::*;
use serde_json::json;
use wasm_bindgen_futures::spawn_local;

#[derive(serde::Deserialize)]
struct ToggleResponse {
    active: Vec<String>,
}

#[component]
pub fn SettingsModal() -> impl IntoView {
    let store = expect_context::<Store>();

    view! {
        <Show when=move || store.settings_open.get()>
            <div class="backdrop" on:click=move |_| store.settings_open.set(false)>
                <div class="modal" on:click=|event| event.stop_propagation()>
                    <div class="modal-head">
                        <b>"Settings"</b>
                        <div style="flex:1"></div>
                        <button class="icon-btn" on:click=move |_| store.settings_open.set(false)>"✕"</button>
                    </div>
                    <div class="tabs" style="padding:8px 14px 0">
                        {["general", "tools", "about"].into_iter().map(|tab| view! {
                            <button
                                class=move || format!(
                                    "tab{}",
                                    if store.settings_tab.get() == tab { " active" } else { "" }
                                )
                                on:click=move |_| store.settings_tab.set(tab.to_string())
                            >{title(tab)}</button>
                        }).collect::<Vec<_>>()}
                    </div>
                    <div class="modal-body">
                        {move || match store.settings_tab.get().as_str() {
                            "tools" => view! { <ToolsTab /> }.into_any(),
                            "about" => view! { <AboutTab /> }.into_any(),
                            _ => view! { <GeneralTab /> }.into_any(),
                        }}
                    </div>
                </div>
            </div>
        </Show>
    }
}

fn title(tab: &str) -> &'static str {
    match tab {
        "tools" => "Tools",
        "about" => "About",
        _ => "General",
    }
}

#[component]
fn GeneralTab() -> impl IntoView {
    let store = expect_context::<Store>();
    let model = store.model;

    // This tab states what is true; it changes nothing. Loading, unloading and
    // downloading belong to the model menu in the header, and the mode belongs
    // to the picker in the composer. Two controls for one job meant two
    // places to look and no way to tell which one was in charge.
    view! {
        <div class="panel">
            <div class="panel-head">
                <b>"Model"</b>
                <div style="flex:1"></div>
                <span>{move || if model.with(|status| status.loaded) { "loaded" } else { "not loaded" }}</span>
            </div>
            <div style="padding:12px;display:flex;flex-direction:column;gap:9px">
                <div class="field">
                    <label>"File"</label>
                    <input readonly prop:value=move || model.with(|status| {
                        status.path.clone().unwrap_or_else(|| "none yet".to_string())
                    }) />
                </div>
                <div class="meter-none">
                    "Change which model is loaded from the Model menu in the top bar."
                </div>
                <Show when=move || model.with(|status| status.error.is_some())>
                    <div class="notice err">
                        {move || model.with(|status| status.error.clone().unwrap_or_default())}
                    </div>
                </Show>
            </div>
        </div>

        <div class="panel">
            <div class="panel-head"><b>"Mode"</b></div>
            <div style="padding:12px;display:flex;flex-direction:column;gap:9px">
                <div class="field">
                    <label>"This run will use"</label>
                    <input readonly prop:value=move || {
                        let preset = store.preset.get();
                        if preset == "auto" {
                            store
                                .mode
                                .get()
                                .map(|mode| format!("Auto - reading the request, now {}", mode.preset))
                                .unwrap_or_else(|| "Auto".to_string())
                        } else {
                            store
                                .presets
                                .with(|presets| {
                                    presets
                                        .iter()
                                        .find(|candidate| candidate.id == preset)
                                        .map(|candidate| candidate.name.clone())
                                })
                                .unwrap_or(preset)
                        }
                    } />
                </div>
                <div class="meter-none">
                    "Pick the mode with the strip under the message box. Auto reads the "
                    "workspace's own files first, then the words of your message, then the "
                    "mode this conversation already used."
                </div>
            </div>
        </div>
    }
}

#[component]
fn ToolsTab() -> impl IntoView {
    let store = expect_context::<Store>();

    let toggle = move |name: String, active: bool| {
        spawn_local(async move {
            let body = json!({ "name": name, "active": active });
            match api::post::<_, ToggleResponse>("/api/tools/toggle", &body).await {
                Ok(response) => store.active_tools.set(response.active),
                Err(error) => store.error.set(Some(error)),
            }
        });
    };

    let tools = store.tools;
    let forced = store.forced_tools;
    let active = store.active_tools;

    view! {
        <div class="notice">
            "Reads are always on. Everything else can be switched off for this workspace, and "
            "the agent is told what it may reach for on every run."
        </div>
        <div class="tool-list">
            <For each=move || tools.get() key=|tool| tool.name.clone() let:tool>
                {
                    let name = tool.name.clone();
                    let name_for_check = name.clone();
                    let name_for_click = name.clone();
                    let forced_name = name.clone();
                    let unavailable = !tool.available;
                    let locked = unavailable || forced.with(|list| list.contains(&forced_name));
                    let on = Signal::derive(move || {
                        active.with(|list| list.contains(&name_for_check))
                    });
                    let click_name = name_for_click.clone();
                    view! {
                        <div class="tool-row">
                            <div class="grow">
                                <div class="name">{name.clone()}</div>
                                <div class="desc">
                                    {tool.description.clone()}
                                    <Show when=move || unavailable>
                                        <span class="tag replaced">"not in this build"</span>
                                    </Show>
                                </div>
                            </div>
                            <span class="tag">{tool.category.clone()}</span>
                            <button
                                class=move || format!(
                                    "switch{}{}",
                                    if on.get() { " on" } else { "" },
                                    if locked { " locked" } else { "" }
                                )
                                title=move || if locked {
                                    "Always on".to_string()
                                } else if on.get() {
                                    "Switch off".to_string()
                                } else {
                                    "Switch on".to_string()
                                }
                                disabled=locked
                                on:click=move |_| {
                                    let next = !active.with(|list| list.contains(&click_name));
                                    toggle(click_name.clone(), next);
                                }
                            ></button>
                        </div>
                    }
                }
            </For>
        </div>
    }
}

#[component]
fn AboutTab() -> impl IntoView {
    view! {
        <div class="panel">
            <div style="padding:14px;display:flex;flex-direction:column;gap:8px;font-size:12.8px">
                <img src="/jynuu-logo.png" alt="Jynuu" style="width:200px;height:auto;display:block" />
                <div class="meter-none">
                    "A local-first desktop agent, optimized for exactly one model: "
                    "Qwen4 35B A3B. It plans before it acts, and every step it took is on the "
                    "transcript beside the answer."
                </div>
                <div style="display:flex;gap:9px;margin-top:4px">
                    <span class="chip">"protocol v" {jynuu_protocol::PROTOCOL_VERSION}</span>
                    <span class="chip">"UD-Q4_K_M · llama.cpp"</span>
                    <span class="chip">"Rust + Leptos"</span>
                </div>
            </div>
        </div>
        <div class="panel">
            <div class="panel-head"><b>"Privacy"</b></div>
            <div style="padding:12px;font-size:12.5px;color:var(--text-dim)">
                "Nothing leaves this machine. The model runs locally, the workspace is read "
                "from disk, and the only network call this app makes is the download you "
                "start yourself."
            </div>
        </div>
    }
}
