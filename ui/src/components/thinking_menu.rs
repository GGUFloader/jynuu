//! The thinking picker: one control in the composer that says how hard the
//! model should think on the next message.
//!
//! It sits beside the mode picker because the two answer different questions
//! about the same message - *what* the agent does, and *how much* it thinks
//! before doing it - and a reader choosing a fast answer wants both in one
//! place rather than three clicks apart in Settings.
//!
//! The levels are read from `/api/thinking`, not listed here. `ReasoningEffort`
//! owns the set the model's chat template actually accepts, so a level added
//! there appears in this menu without a second list to keep in step.
//!
//! The server also narrows that list to what the *loaded model* can tell apart,
//! and an empty list is its way of saying this model has no thinking switch at
//! all. Then this component draws nothing: a control that moves nothing is
//! worse than no control, because the user reads it as the app being broken
//! rather than the model being different.

use crate::store::{thinking_id, thinking_label, Store};
use leptos::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::spawn_local;

#[component]
pub fn ThinkingMenu() -> impl IntoView {
    let store = expect_context::<Store>();
    let open = RwSignal::new(false);

    // Escape closes the menu wherever the focus is, as it does for the mode
    // menu. One listener for the component's life, removed with it.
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
        store.thinking.set(id);
        persist(&store.thinking.get_untracked());
    };

    let current = move || {
        store
            .thinking_levels
            .with(|levels| thinking_label(levels, &store.thinking.get()))
    };

    view! {
        <Show when=move || !store.thinking_levels.with(|levels| levels.is_empty())>
            <div class="mode-menu-wrap">
            <button
                class=move || format!("mode-trigger{}", if open.get() { " open" } else { "" })
                aria-haspopup="menu"
                aria-expanded=move || open.get()
                title="Choose how hard the model thinks before it answers"
                on:click=move |_| open.update(|value| *value = !*value)
            >
                <span class="mode-trigger-name">{current}</span>
                <span class="mode-trigger-caret" aria-hidden="true">"▾"</span>
            </button>

            <Show when=move || open.get()>
                // A click anywhere outside the menu closes it. The backdrop
                // sits under the menu, so a click on a row reaches the row.
                <div class="menu-backdrop" on:click=move |_| open.set(false)></div>
                <div class="mode-menu thinking-menu" role="menu">
                    <div class="mode-menu-head">
                        <b>"Thinking"</b>
                        <div style="flex:1"></div>
                        <span>"applies to every call this turn makes"</span>
                    </div>

                    <div class="mode-menu-list">
                        <For
                            each=move || store.thinking_levels.get()
                            key=|level| level.id.clone()
                            let:level
                        >
                            {
                                let click_id = level.id.clone();
                                let name = level.name.clone();
                                let description = level.description.clone();
                                // `For` keeps a row whose key has not changed,
                                // so the row reads whether it is chosen from
                                // the signal rather than from a snapshot.
                                let selected = {
                                    let id = level.id.clone();
                                    Signal::derive(move || store.thinking.get() == id)
                                };
                                view! {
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
        </Show>
    }
}

/// Remember the choice across reloads. A thinking level is a preference, not a
/// per-message instruction like the mode is, so losing it on every restart would
/// make the control feel broken.
pub fn persist(id: &str) {
    if let Some(storage) = storage() {
        let _ = storage.set_item(STORAGE_KEY, id);
    }
}

/// The level this window used last, if the server still offers it.
pub fn remembered() -> Option<String> {
    let stored = storage()?.get_item(STORAGE_KEY).ok()??;
    (!stored.is_empty()).then_some(stored)
}

const STORAGE_KEY: &str = "jynuu.thinking";

fn storage() -> Option<web_sys::Storage> {
    web_sys::window()?.local_storage().ok()?
}

/// The level to send: what the user chose, or the server's default when this
/// window has not chosen yet.
pub fn resolve(store: &Store) -> Option<String> {
    store
        .thinking_levels
        .with(|levels| thinking_id(levels, &store.thinking.get_untracked()))
}

/// Adopt a remembered level at boot, once the server's list is known.
pub fn restore(store: Store) {
    spawn_local(async move {
        let Ok(levels) = crate::api::get::<Vec<jynuu_protocol::ThinkingLevel>>("/api/thinking").await
        else {
            return;
        };
        let chosen = remembered()
            .filter(|id| levels.iter().any(|level| &level.id == id))
            .or_else(|| {
                levels
                    .iter()
                    .find(|level| level.default)
                    .map(|level| level.id.clone())
            });
        store.thinking_levels.set(levels);
        if let Some(id) = chosen {
            store.thinking.set(id);
        }
    });
}
