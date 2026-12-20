//! The feedback form: write it here, file it as a GitHub issue.
//!
//! Two things make this form different from a `mailto:` link. It shows what the
//! app is about to say about itself, so a report never carries a machine's
//! paths without the reporter having seen them; and it always ends somewhere -
//! either the issue the server filed, or a prefilled form open in the browser,
//! or a copy on the clipboard. A report that vanishes into a failed request is
//! worse than no form at all.

use crate::api;
use crate::store::Store;
use leptos::prelude::*;
use serde::Deserialize;
use serde_json::json;
use wasm_bindgen_futures::spawn_local;

#[derive(Deserialize, Clone)]
struct Version {
    version: String,
    protocol: u32,
    #[serde(default)]
    os: String,
    #[serde(default)]
    arch: String,
}

#[derive(Deserialize, Clone)]
struct Delivery {
    /// `github_issue` or `browser`.
    delivery: String,
    url: String,
    #[serde(default)]
    number: Option<u64>,
    #[serde(default)]
    note: Option<String>,
}

/// What the form is doing, in one value rather than four flags that can
/// disagree - a button that says "Sending" while an old error is still on
/// screen is the kind of thing four flags produce.
#[derive(Clone)]
enum Outcome {
    Editing,
    Sending,
    Filed(Delivery),
    Failed(String),
}

impl Outcome {
    /// The error to show, when the form is in the failed state.
    fn failure(&self) -> Option<String> {
        match self {
            Outcome::Failed(error) => Some(error.clone()),
            _ => None,
        }
    }

    fn is_sending(&self) -> bool {
        matches!(self, Outcome::Sending)
    }
}

#[component]
pub fn FeedbackModal() -> impl IntoView {
    let store = expect_context::<Store>();
    let kind = RwSignal::new("bug".to_string());
    let message = RwSignal::new(String::new());
    let include = RwSignal::new(true);
    let outcome = RwSignal::new(Outcome::Editing);
    let version = RwSignal::new(None::<Version>);

    // Read when the form opens rather than at boot: the version is only needed
    // by a report, and a request nobody asked for is a request to explain.
    Effect::new(move |_| {
        if !store.feedback_open.get() || version.get_untracked().is_some() {
            return;
        }
        spawn_local(async move {
            if let Ok(found) = api::get::<Version>("/api/version").await {
                version.set(Some(found));
            }
        });
    });

    let details = move || -> String {
        let mut lines = Vec::new();
        if let Some(found) = version.get() {
            lines.push(format!("App: {} (protocol {})", found.version, found.protocol));
            if !found.os.is_empty() {
                lines.push(format!("OS: {} {}", found.os, found.arch));
            }
        }
        let model = store.model.with(|status| {
            status
                .path
                .clone()
                .and_then(|path| {
                    path.rsplit(['/', '\\']).next().map(|name| name.to_string())
                })
                .unwrap_or_else(|| "none loaded".to_string())
        });
        lines.push(format!("Model: {model}"));
        let preset = store.preset.get();
        let mode = store.mode.get().map(|mode| mode.preset).unwrap_or_default();
        lines.push(format!(
            "Mode: {}",
            if preset == "auto" {
                if mode.is_empty() { "auto".to_string() } else { format!("auto ({mode})") }
            } else {
                preset
            }
        ));
        let effort = crate::components::thinking_menu::resolve(&store);
        if let Some(effort) = effort {
            lines.push(format!("Thinking: {effort}"));
        }
        if let Some(error) = store.error.get() {
            lines.push(format!("Last error: {error}"));
        }
        lines.join("\n")
    };

    let send = move |_| {
        let text = message.get_untracked();
        if text.trim().is_empty() {
            outcome.set(Outcome::Failed("Write something first.".to_string()));
            return;
        }
        outcome.set(Outcome::Sending);
        let body = json!({
            "kind": kind.get_untracked(),
            "message": text,
            "details": if include.get_untracked() { Some(details()) } else { None },
        });
        spawn_local(async move {
            match api::post::<_, Delivery>("/api/feedback", &body).await {
                Ok(delivery) => {
                    // The browser form is the whole point of that path, so it
                    // opens without a second click. The pop-up blocker sees a
                    // click handler on the stack only if this runs synchronously,
                    // which it cannot - so the URL is also on screen as a link
                    // for the case where the tab never appears.
                    if delivery.delivery == "browser" {
                        open(&delivery.url);
                    }
                    outcome.set(Outcome::Filed(delivery));
                }
                Err(error) => outcome.set(Outcome::Failed(error)),
            }
        });
    };

    let close = move |_| store.feedback_open.set(false);

    view! {
        <Show when=move || store.feedback_open.get()>
            <div class="backdrop" on:click=close>
                <div class="modal feedback-modal" on:click=|event| event.stop_propagation()>
                    <div class="modal-head">
                        <b>"Send feedback"</b>
                        <div style="flex:1"></div>
                        <button class="icon-btn" title="Close" on:click=close>"✕"</button>
                    </div>
                    <div class="modal-body">
                        {move || match outcome.get() {
                            Outcome::Filed(delivery) => {
                                view! { <Filed delivery=delivery /> }.into_any()
                            }
                            other => view! {
                                <Editing
                                    kind=kind
                                    message=message
                                    include=include
                                    details=Signal::derive(details)
                                    failure={other.failure().unwrap_or_default()}
                                    sending={other.is_sending()}
                                />
                            }
                            .into_any(),
                        }}
                    </div>
                    <div class="modal-foot">
                        {move || match outcome.get() {
                            Outcome::Filed(_) => view! {
                                <button class="btn" on:click=move |_| {
                                    message.set(String::new());
                                    outcome.set(Outcome::Editing);
                                }>"Write another"</button>
                                <div style="flex:1"></div>
                                <button class="btn primary" on:click=close>"Done"</button>
                            }
                            .into_any(),
                            Outcome::Sending => view! {
                                <div style="flex:1"></div>
                                <button class="btn primary" disabled=true>"Sending…"</button>
                            }
                            .into_any(),
                            _ => view! {
                                <button
                                    class="btn"
                                    title="Copy the report to the clipboard"
                                    on:click=move |_| {
                                        let text = format!(
                                            "{}\n\n---\n\n{}",
                                            message.get_untracked().trim(),
                                            details()
                                        );
                                        copy(&text);
                                    }
                                >"Copy"</button>
                                <div style="flex:1"></div>
                                <button class="btn" on:click=close>"Cancel"</button>
                                <button
                                    class="btn primary"
                                    disabled=move || message.get().trim().is_empty()
                                    on:click=send
                                >"Send"</button>
                            }
                            .into_any(),
                        }}
                    </div>
                </div>
            </div>
        </Show>
    }
}

#[component]
fn Editing(
    kind: RwSignal<String>,
    message: RwSignal<String>,
    include: RwSignal<bool>,
    details: Signal<String>,
    #[prop(optional)] failure: String,
    sending: bool,
) -> impl IntoView {
    let _ = sending;
    view! {
        <div class="field">
            <label>"What kind of feedback is this?"</label>
            <div class="segmented">
                {[
                    ("bug", "Something is broken"),
                    ("idea", "An idea"),
                    ("other", "Something else"),
                ]
                .into_iter()
                .map(|(value, label)| {
                    let id = value.to_string();
                    let for_click = id.clone();
                    view! {
                        <button
                            class=move || format!(
                                "segment{}",
                                if kind.get() == for_click { " active" } else { "" }
                            )
                            on:click=move |_| kind.set(id.clone())
                        >{label}</button>
                    }
                })
                .collect::<Vec<_>>()}
            </div>
        </div>

        <div class="field">
            <label>"Tell us what happened"</label>
            <textarea
                class="feedback-text"
                rows="6"
                placeholder="What were you doing, what did you expect, and what happened instead?"
                prop:value=move || message.get()
                on:input=move |event| message.set(event_target_value(&event))
            ></textarea>
        </div>

        <label class="check">
            <input
                type="checkbox"
                prop:checked=move || include.get()
                on:change=move |event| include.set(event_target_checked(&event))
            />
            <span>"Include details about this machine"</span>
        </label>

        <Show when=move || include.get()>
            <details class="feedback-details">
                <summary>"What will be sent"</summary>
                <pre>{move || details.get()}</pre>
            </details>
        </Show>

        <div class="meter-none">
            "This opens a new issue on GitHub. Nothing is sent until you press Send, and on "
            "GitHub you get the last word before it is filed."
        </div>

        {if failure.is_empty() { None } else { Some(view! { <div class="notice err">{failure}</div> }) }}
    }
}

#[component]
fn Filed(delivery: Delivery) -> impl IntoView {
    let url = delivery.url.clone();
    let filed_here = delivery.delivery == "github_issue";
    let number = delivery.number;
    let note = delivery.note.clone();
    view! {
        <div class="notice ok">
            {if filed_here {
                match number {
                    Some(number) => format!("Filed as issue #{number}."),
                    None => "Filed on GitHub.".to_string(),
                }
            } else {
                "A prefilled issue is open in your browser - press Submit there to file it."
                    .to_string()
            }}
        </div>
        {note.map(|note| view! { <div class="notice warn">{note}</div> })}
        <div class="field">
            <label>"The issue"</label>
            <a class="feedback-link" href=url.clone() target="_blank" rel="noreferrer">
                {url.clone()}
            </a>
        </div>
        <div style="display:flex;gap:8px">
            <button class="btn" on:click={
                let url = url.clone();
                move |_| open(&url)
            }>"Open it again"</button>
        </div>
    }
}

/// Open a URL in a new tab.
///
/// `noopener` matters: the page this opens is not this app, and without it the
/// new tab holds a `window.opener` handle on the app's origin.
fn open(url: &str) {
    if let Some(window) = web_sys::window() {
        let _ = window.open_with_url_and_target_and_features(url, "_blank", "noopener");
    }
}

/// Put the report on the clipboard, for a reporter who would rather paste it
/// into a chat than file an issue.
fn copy(text: &str) {
    let Some(window) = web_sys::window() else {
        return;
    };
    let _ = window.navigator().clipboard().write_text(text);
}
