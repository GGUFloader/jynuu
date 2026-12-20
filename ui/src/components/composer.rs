//! The composer: the message, the mode, the tools, and stop.

use crate::components::app::{resume_run, submit};
use crate::components::{ContextPanel, ModeMenu, ThinkingMenu};
use crate::store::Store;
use leptos::html;
use leptos::prelude::*;

#[component]
pub fn Composer() -> impl IntoView {
    let store = expect_context::<Store>();
    let text = RwSignal::new(String::new());
    let area: NodeRef<html::Textarea> = NodeRef::new();
    // The confirmation is a step, not a checkbox. Turning full access on is the
    // one control in this composer that changes what the agent may do without
    // being asked, so it costs one deliberate click on a sentence that says so.
    let confirming = RwSignal::new(false);
    let full_access = move || store.full_access.get();

    let resize = move || {
        if let Some(element) = area.get() {
            element.set_attribute("style", "height:auto").ok();
            let height = element.scroll_height().min(220);
            element
                .set_attribute("style", &format!("height:{height}px"))
                .ok();
        }
    };

    let send = move || {
        let value = text.get_untracked();
        if value.trim().is_empty() {
            return;
        }
        submit(store, value);
        text.set(String::new());
        // Clear the element before measuring. `prop:value` updates after the
        // signal, so calling `resize()` here would still read the sent text and
        // leave an empty box stretched to the 220px ceiling.
        if let Some(element) = area.get() {
            element.set_value("");
            element.set_attribute("style", "height:auto").ok();
        }
    };

    let stop = move |_| {
        crate::api::send(jynuu_protocol::ClientEvent::Stop {});
    };

    let streaming = move || store.streaming();

    // "Jump to latest" belongs to the composer, not the transcript: a reader
    // who scrolled up is looking at the bottom of the input box, so that is
    // where the way back sits, and it moves with the dock when the context
    // drawer or the textarea grows. The transcript is found by class because
    // it lives in the sibling `ChatPanel`.
    let jump = move |_| {
        store.follow.set(true);
        if let Some(transcript) = web_sys::window()
            .and_then(|window| window.document())
            .and_then(|document| document.query_selector(".transcript").ok().flatten())
        {
            transcript.set_scroll_top(transcript.scroll_height());
        }
    };

    view! {
        <div class="composer-wrap">
            // A run that hit its ceiling is not a failure: the work it finished
            // is on disk and its report says so. It is also not finished. This
            // bar is the one control that turns "the run stays resumable" from a
            // sentence into something the reader can act on - the server could
            // continue such a run long before the window could ask it to.
            <Show when=move || store.resumable.get().is_some() && !store.streaming()>
                {move || {
                    store
                        .resumable
                        .get()
                        .map(|offer| {
                            let summary = offer.summary();
                            view! {
                                <div class="resume-bar" role="status">
                                    <div class="resume-copy">
                                        <b>"This run did not finish."</b>
                                        <span>{summary}</span>
                                    </div>
                                    <div class="resume-actions">
                                        <button
                                            class="resume-dismiss"
                                            title="Hide this. The run stays on disk either way."
                                            on:click=move |_| store.resumable.set(None)
                                        >
                                            "Dismiss"
                                        </button>
                                        <button
                                            class="resume-go"
                                            title="Continue from the steps that are already done"
                                            on:click=move |_| resume_run(store)
                                        >
                                            "Resume"
                                        </button>
                                    </div>
                                </div>
                            }
                        })
                }}
            </Show>
            <div class="composer-dock">
                <ContextPanel />
                <div class="composer">
                    <div class="composer-row">
                        <textarea
                            node_ref=area
                            rows="1"
                            placeholder="Ask for anything in this workspace…"
                            title="Enter sends · Shift+Enter adds a new line"
                            prop:value=move || text.get()
                            on:input=move |event| {
                                text.set(event_target_value(&event));
                                resize();
                            }
                            on:keydown=move |event| {
                                if event.key() == "Enter" && !event.shift_key() {
                                    event.prevent_default();
                                    send();
                                }
                            }
                        ></textarea>
                        <Show
                            when=streaming
                            fallback=move || view! {
                                <button
                                    class="send"
                                    title="Send (Enter)"
                                    aria-label="Send"
                                    disabled=move || text.with(|value| value.trim().is_empty())
                                    on:click=move |_| send()
                                >
                                    <svg width="19" height="19" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                                        <path
                                            d="M21 3L10.5 13.5M21 3l-6.6 18-3.9-7.5L3 9.6 21 3z"
                                            stroke="currentColor"
                                            stroke-width="1.9"
                                            stroke-linejoin="round"
                                            stroke-linecap="round"
                                        ></path>
                                    </svg>
                                </button>
                            }
                        >
                            <button class="send stop" title="Stop" aria-label="Stop" on:click=stop>
                                <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true">
                                    <rect x="3.5" y="3.5" width="9" height="9" rx="1.6" fill="currentColor"></rect>
                                </svg>
                            </button>
                        </Show>
                    </div>
                    // Three controls, all named. The mode strip that used to sit
                    // here is `ModeMenu`; the tool switches were three Settings
                    // clicks away and are one button away now. Thinking joins them
                    // because it answers the same question about the same message:
                    // how much work the model does before it answers.
                    <div class="composer-foot">
                        <ModeMenu />
                        <ThinkingMenu />
                        <button
                            class="foot-btn"
                            title="Choose which tools the agent may use"
                            on:click=move |_| {
                                store.settings_tab.set("tools".to_string());
                                store.settings_open.set(true);
                            }
                        >
                            <svg width="14" height="14" viewBox="0 0 18 18" fill="none" aria-hidden="true">
                                <path
                                    d="M11.6 2.2a4 4 0 00-4.9 5.2L2.4 11.7a1.7 1.7 0 002.4 2.4l4.3-4.3a4 4 0 005.2-4.9l-2.4 2.4-2.2-.5-.5-2.2 2.4-2.4z"
                                    stroke="currentColor"
                                    stroke-width="1.4"
                                    stroke-linejoin="round"
                                ></path>
                            </svg>
                            <span>"Tools"</span>
                            <span class="foot-count">
                                {move || store.active_tools.with(|list| list.len())}
                            </span>
                        </button>
                        // The gate's own switch. Off, it is one more quiet button;
                        // on, it is red and says so on every message, because a
                        // grant that is not visible is a grant that gets forgotten.
                        <Show
                            when=full_access
                            fallback=move || view! {
                                <button
                                    class="foot-btn"
                                    title="Let the agent run any command in this folder without asking"
                                    on:click=move |_| confirming.set(true)
                                >
                                    <span>"Full access"</span>
                                </button>
                            }
                        >
                            <button
                                class="foot-btn danger"
                                title="Full access is on: commands run without asking. Click to turn it off."
                                on:click=move |_| store.full_access.set(false)
                            >
                                <span>"⚠ Full access"</span>
                            </button>
                        </Show>
                    </div>
                </div>
            </div>
            // Anchored to this wrap, so it floats directly above the context
            // strip and the input box instead of over the transcript text.
            <Show when=move || !store.follow.get()>
                <button class="pill jump" on:click=jump>"Jump to latest ↓"</button>
            </Show>
            // The alarm. It sits above the composer where it cannot be missed,
            // names the folder it applies to, and says what it actually means:
            // commands run unasked, in this folder, until it is turned off.
            <Show when=move || confirming.get() && !full_access()>
                <div class="full-access-warn" role="alert">
                    <div class="full-access-copy">
                        <b>"Give the agent full access to this folder?"</b>
                        <span>
                            " It will run commands, git changes and deletions in "
                            {move || store.workspace.with(|workspace| workspace.name.clone())}
                            " without asking first. Everything else about the sandbox stays: \
                             paths are still resolved against this folder. Turn it on only for \
                             a folder you would let someone else work in."
                        </span>
                    </div>
                    <div class="full-access-actions">
                        <button
                            class="warn-cancel"
                            on:click=move |_| confirming.set(false)
                        >"Cancel"</button>
                        <button
                            class="warn-enable"
                            on:click=move |_| {
                                store.full_access.set(true);
                                confirming.set(false);
                            }
                        >"Enable for this folder"</button>
                    </div>
                </div>
            </Show>
        </div>
    }
}
