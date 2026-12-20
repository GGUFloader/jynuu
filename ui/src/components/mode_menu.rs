//! The mode picker: one control in the composer that names the mode and lists
//! every preset with what it is for.
//!
//! This replaced a strip of eleven segments under the message box. The strip
//! put every preset on screen at once, which made the composer three rows tall
//! and mixed three different axes - documents, general work, code - into one
//! undifferentiated run of names. A new reader could not tell what "Refactor"
//! would do to a spreadsheet question, and a narrow window cut the row off
//! behind a fade.
//!
//! A menu states the current choice on the trigger, explains each option in
//! its own row, and groups them by what they are for.

use crate::components::app::refresh_mode;
use crate::store::{preset_section, Store};
use leptos::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::spawn_local;

/// What "Auto" is, in the one place a reader meets it.
const AUTO_DESCRIPTION: &str =
    "Reads the mode from your message, this conversation and the workspace's files.";

#[component]
pub fn ModeMenu() -> impl IntoView {
    let store = expect_context::<Store>();
    let open = RwSignal::new(false);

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

    // Every row answers the click, including the one already chosen: the menu
    // closes, which is the visible proof the click landed.
    let choose = move |id: String| {
        open.set(false);
        if id == store.preset.get_untracked() {
            return;
        }
        store.preset.set(id);
        spawn_local(async move { refresh_mode(store).await });
    };

    let current = move || {
        let pinned = store.preset.get();
        if pinned == "auto" {
            return "Auto".to_string();
        }
        store.presets.with(|presets| {
            presets
                .iter()
                .find(|preset| preset.id == pinned)
                .map(|preset| preset.name.clone())
                .unwrap_or(pinned)
        })
    };

    // What Auto resolves to right now, so the trigger can say more than
    // "Auto" and a reader can see the mode their next message would get.
    let resolved = move || {
        store.mode.get().and_then(|mode| {
            store.presets.with(|presets| {
                presets
                    .iter()
                    .find(|preset| preset.id == mode.preset)
                    .map(|preset| preset.name.clone())
            })
        })
    };

    view! {
        <div class="mode-menu-wrap">
            <button
                class=move || format!("mode-trigger{}", if open.get() { " open" } else { "" })
                aria-haspopup="menu"
                aria-expanded=move || open.get()
                title="Choose how the agent works on this message"
                on:click=move |_| open.update(|value| *value = !*value)
            >
                <span class="mode-trigger-name">{current}</span>
                <span class="mode-trigger-caret" aria-hidden="true">"▾"</span>
            </button>

            <Show when=move || open.get()>
                // A click anywhere outside the menu closes it. The backdrop
                // sits under the menu, so a click on a row reaches the row.
                <div class="menu-backdrop" on:click=move |_| open.set(false)></div>
                <div class="mode-menu" role="menu">
                    <div class="mode-menu-head">
                        <b>"Mode"</b>
                        <div style="flex:1"></div>
                        <span>{move || {
                            if store.preset.get() == "auto" {
                                match resolved() {
                                    Some(name) => format!("auto picks {name}"),
                                    None => "auto".to_string(),
                                }
                            } else {
                                "pinned".to_string()
                            }
                        }}</span>
                    </div>

                    <div class="mode-menu-list">
                        <button
                            class=move || format!(
                                "mode-item{}",
                                if store.preset.get() == "auto" { " selected" } else { "" }
                            )
                            role="menuitem"
                            on:click=move |_| choose("auto".to_string())
                        >
                            <span class="mode-item-check" aria-hidden="true">
                                {move || if store.preset.get() == "auto" { "✓" } else { "" }}
                            </span>
                            <span class="mode-item-text">
                                <span class="mode-item-name">"Auto"</span>
                                <span class="mode-item-meta">{AUTO_DESCRIPTION}</span>
                            </span>
                        </button>

                        // One row per preset, read from the presets the server
                        // ships, so a mode added there appears here without a
                        // second list to keep in step.
                        <For each=move || store.presets.get() key=|preset| preset.id.clone() let:preset>
                            {
                                let click_id = preset.id.clone();
                                let name = preset.name.clone();
                                let description = preset.description.clone();
                                let section = preset_section(&preset.id);
                                // `For` keeps a row whose key has not changed,
                                // so the row reads whether it is chosen from
                                // the signal rather than from a snapshot.
                                let selected = {
                                    let id = preset.id.clone();
                                    Signal::derive(move || store.preset.get() == id)
                                };
                                view! {
                                    <Show when=move || !section.is_empty()>
                                        <div class="mode-section">{section}</div>
                                    </Show>
                                    <button
                                        class=move || format!(
                                            "mode-item{}",
                                            if selected.get() { " selected" } else { "" }
                                        )
                                        role="menuitem"
                                        on:click=move |_| choose(click_id.clone())
                                    >
                                        <span class="mode-item-check" aria-hidden="true">
                                            {move || if selected.get() { "✓" } else { "" }}
                                        </span>
                                        <span class="mode-item-text">
                                            <span class="mode-item-name">{name}</span>
                                            <span class="mode-item-meta">{description}</span>
                                        </span>
                                    </button>
                                }
                            }
                        </For>
                    </div>
                </div>
            </Show>
        </div>
    }
}
