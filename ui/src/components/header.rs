//! The floating top row of the workspace: the model, the folder, and the
//! panel switch, all as white glass pills over the waves.
//!
//! The rail owns the brand and the rail switch while it is open; when it is
//! closed, the hamburger and the small brand reappear here so there is always
//! one way back to the history and one way to Settings and feedback.

use crate::components::ModelMenu;
use crate::store::Store;
use leptos::prelude::*;

/// A one-line gist of the last error for the chip. A pill that only said
/// "Error" told the reader something broke and nothing about what; the full
/// text stays one click away in the panel the chip opens.
fn error_gist(message: &str) -> String {
    let text = message.trim();
    let first = text.lines().next().unwrap_or(text).trim();
    let mut chars = first.chars();
    let head: String = chars.by_ref().take(56).collect();
    if chars.next().is_some() {
        format!("{head}…")
    } else {
        head
    }
}

#[component]
pub fn Header() -> impl IntoView {
    let store = expect_context::<Store>();
    let error_open = RwSignal::new(false);

    view! {
        <header class="topbar">
            // Rendered always; CSS shows it when the rail is closed
            // (`.shell.rail-closed`) or when the window is too narrow for the
            // rail to be a column (≤900px, where it becomes an overlay).
            <div class="rail-reopen">
                <button
                    class="icon-btn rail-toggle"
                    title="Show conversations"
                    aria-label="Show conversations"
                    aria-pressed=move || store.show_sidebar.get()
                    on:click=move |_| store.show_sidebar.update(|open| *open = !*open)
                >
                    <svg width="18" height="18" viewBox="0 0 18 18" fill="none" aria-hidden="true">
                        <path d="M2.5 4.5h13M2.5 9h13M2.5 13.5h13" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"></path>
                    </svg>
                </button>
                <div class="brand">
                    <img class="brand-mark" src="/jynuu-mark.png" alt="" />
                    <span>"Jynuu"</span>
                </div>
            </div>
            <div class="topbar-spacer"></div>

            <ModelMenu />

            <button
                class="chip workspace-chip"
                title=move || {
                    let path = store.workspace.with(|workspace| workspace.path.clone());
                    if path.is_empty() { "Choose the folder the agent works in".to_string() } else { path }
                }
                on:click=move |_| store.workspace_picker.set(true)
            >
                <svg width="15" height="15" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                    <path
                        d="M1.5 4.2h4l1.3 1.6h7.7v6.9h-13z"
                        stroke="currentColor"
                        stroke-width="1.4"
                        stroke-linejoin="round"
                    ></path>
                </svg>
                <span class="workspace-name">
                    {move || {
                        let name = store.workspace.with(|workspace| workspace.name.clone());
                        if name.is_empty() { "Choose folder".to_string() } else { name }
                    }}
                </span>
                <svg class="chip-caret" width="12" height="12" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                    <path d="M4 6.2l4 3.8 4-3.8" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"></path>
                </svg>
            </button>

            // Shown only when it is wrong. A permanent "Connected" in the top
            // bar is a reading nobody acts on; a dropped link is the one case
            // where the reader needs to know before they type.
            <Show when=move || !store.connected.get()>
                <span class="status warn" title="The backend is not answering yet">
                    <span class="dot warn"></span>
                    <span>"Reconnecting"</span>
                </span>
            </Show>

            <Show when=move || store.error.get().is_some()>
                <button
                    class="chip error-chip"
                    aria-expanded=move || error_open.get()
                    title="Show what went wrong"
                    on:click=move |_| error_open.update(|open| *open = !*open)
                >
                    <span class="dot err"></span>
                    <span class="error-chip-title">"Error"</span>
                    <span class="error-chip-gist">
                        {move || error_gist(&store.error.get().unwrap_or_default())}
                    </span>
                </button>
            </Show>

            <button
                class=move || format!("panel-toggle{}", if store.show_panel.get() { " on" } else { "" })
                title="Show or hide the workspace panel"
                aria-pressed=move || store.show_panel.get()
                on:click=move |_| store.show_panel.update(|open| *open = !*open)
            >
                <svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                    <path d="M2 4h12M2 8h12M2 12h12" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"></path>
                </svg>
                <span class="panel-toggle-label">"Panel"</span>
            </button>
            // Settings is a labelled row at the foot of the rail, which is
            // where a reader looks for it. The glyph stays here only while the
            // rail is hidden, so there is one way in on screen at a time.
            // Feedback stays reachable when the rail is hidden, the same way
            // Settings does: one way to it on screen at a time, and never none.
            <div class="rail-reopen">
                <button
                    class="icon-btn"
                    title="Send feedback"
                    aria-label="Send feedback"
                    on:click=move |_| store.feedback_open.set(true)
                >
                    <svg width="16" height="16" viewBox="0 0 18 18" fill="none" aria-hidden="true">
                        <rect x="2" y="4" width="14" height="10" rx="2" stroke="currentColor" stroke-width="1.4"></rect>
                        <path d="M2.8 5l6.2 4.6L15.2 5" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"></path>
                    </svg>
                </button>
                <button
                    class="icon-btn"
                    title="Settings"
                    aria-label="Settings"
                    on:click=move |_| store.settings_open.set(true)
                >
                    <svg width="16" height="16" viewBox="0 0 18 18" fill="none" aria-hidden="true">
                        <circle cx="9" cy="9" r="2.4" stroke="currentColor" stroke-width="1.4"></circle>
                        <path
                            d="M9 1.8v2M9 14.2v2M1.8 9h2M14.2 9h2M3.9 3.9l1.4 1.4M12.7 12.7l1.4 1.4M14.1 3.9l-1.4 1.4M5.3 12.7l-1.4 1.4"
                            stroke="currentColor"
                            stroke-width="1.4"
                            stroke-linecap="round"
                        ></path>
                    </svg>
                </button>
            </div>

            // The full reason, not a tooltip: a hover title is invisible to a
            // touch screen and easy to miss, and "Error" alone never said
            // what to do about it.
            <Show when=move || error_open.get() && store.error.get().is_some()>
                <div class="error-detail" role="alert">
                    <div class="error-detail-head">
                        <span class="dot err"></span>
                        <b>"What went wrong"</b>
                        <div style="flex:1"></div>
                        <button
                            class="error-detail-close"
                            title="Dismiss"
                            aria-label="Dismiss error"
                            on:click=move |_| {
                                error_open.set(false);
                                store.error.set(None);
                            }
                        >"✕"</button>
                    </div>
                    <div class="error-detail-body">
                        {move || store.error.get().unwrap_or_default()}
                    </div>
                </div>
            </Show>
        </header>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_error_gist_keeps_the_first_line_and_clips_a_long_one() {
        assert_eq!(error_gist("plain failure"), "plain failure");
        assert_eq!(error_gist("first line\nsecond line"), "first line");
        let long = "x".repeat(80);
        let gist = error_gist(&long);
        assert_eq!(gist.chars().count(), 57, "56 characters plus the ellipsis");
        assert!(gist.ends_with('…'));
    }
}
