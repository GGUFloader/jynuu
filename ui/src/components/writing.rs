//! Proof that a call whose text is not typed into the reply is still writing.
//!
//! A drafted file body and a call's JSON never reach the transcript - typing a
//! whole HTML file into the reply bubble shows the reader the wrong thing. But
//! hiding it with no other trace is how a five-minute write looked like a hung
//! app: the thinking had finished, the panel stopped moving, and nothing said
//! the model was still producing. This panel is the trace - the tokens, the
//! rate and the clock in the header, a moving bar, and the latest lines in a
//! disclosure the reader can open.

use crate::components::thinking::format_elapsed;
use crate::markdown;
use crate::store::Store;
use leptos::html;
use leptos::prelude::*;
use std::time::Duration;

#[component]
pub fn WritingProgress() -> impl IntoView {
    let store = expect_context::<Store>();
    let live = store.live;
    let open = RwSignal::new(false);
    let preview: NodeRef<html::Div> = NodeRef::new();

    // A clock, not an event: the model reports at most a few times a second,
    // and between reports the elapsed time is what says the wait is still
    // moving.
    let now = RwSignal::new(js_sys::Date::now());
    let interval = set_interval_with_handle(
        move || now.set(js_sys::Date::now()),
        Duration::from_millis(500),
    )
    .ok();
    on_cleanup(move || {
        if let Some(handle) = interval {
            handle.clear();
        }
    });

    let progress = move || live.with(|live| live.output.clone());

    let title = Signal::derive(move || {
        progress()
            .map(|progress| format!("Writing {}", progress.target))
            .unwrap_or_default()
    });
    let counter = Signal::derive(move || match progress() {
        Some(progress) => {
            let elapsed = (now.get() - progress.started_at).max(0.0) / 1000.0;
            let rate = if elapsed >= 1.0 {
                progress.tokens as f64 / elapsed
            } else {
                0.0
            };
            if rate > 0.0 {
                format!("{} tokens · {:.1} tok/s", thousands(progress.tokens), rate)
            } else {
                format!("{} tokens", thousands(progress.tokens))
            }
        }
        None => String::new(),
    });
    let clock = Signal::derive(move || {
        let progress = progress()?;
        Some(format_elapsed((now.get() - progress.started_at).max(0.0)))
    });
    let tail = Signal::derive(move || progress().map(|progress| progress.tail).unwrap_or_default());
    // The preview is code or a call's JSON in flight, so it is shown in the
    // same labelled code panel as a fenced block in the reply - never as one
    // continuous line of raw monospace. JSON is indented as it arrives.
    let draft_html = Signal::derive(move || {
        let Some(progress) = progress() else { return String::new() };
        let info = target_language(&progress.target);
        let body = if info == "json" {
            markdown::pretty_json_lenient(&progress.tail)
        } else {
            progress.tail.clone()
        };
        markdown::code_panel_html(info, &body)
    });

    // Keep the newest line in view while the preview is open: the tail slides
    // as text arrives, and a window left at the top would show the oldest
    // lines it happens to hold.
    Effect::new(move |_| {
        let _ = tail.get();
        if open.get() {
            if let Some(element) = preview.get() {
                element.set_scroll_top(element.scroll_height());
            }
        }
    });

    view! {
        <Show when=move || progress().is_some()>
            <div class="panel writing-panel">
                <button
                    class="disclosure"
                    on:click=move |_| open.update(|value| *value = !*value)
                >
                    <span class=move || format!("caret{}", if open.get() { " open" } else { "" })>
                        "▶"
                    </span>
                    <span class="dot busy"></span>
                    <b style="color:var(--text);font-weight:600">{move || title.get()}</b>
                    <div style="flex:1"></div>
                    <span class="thinking-count">{move || counter.get()}</span>
                    <span class="thinking-clock">
                        {move || clock.get().unwrap_or_default()}
                    </span>
                </button>
                <div class="writing-track">
                    <div class="writing-fill"></div>
                </div>
                <Show when=move || open.get()>
                    <div class="writing-draft" node_ref=preview inner_html=move || draft_html.get()></div>
                </Show>
            </div>
        </Show>
    }
}

/// The language a hidden call is writing, from the target the transport names:
/// a file extension (`index.html` -> html) or `the call` / `the plan`, which
/// are always JSON.
fn target_language(target: &str) -> &'static str {
    let name = target.trim();
    if name.eq_ignore_ascii_case("the call") || name.eq_ignore_ascii_case("the plan") {
        return "json";
    }
    let ext = name.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "html" | "htm" => "html",
        "rs" => "rust",
        "ts" | "tsx" => "typescript",
        "js" | "jsx" => "javascript",
        "py" => "python",
        "json" => "json",
        "toml" => "toml",
        "yaml" | "yml" => "yaml",
        "md" | "markdown" => "markdown",
        "css" => "css",
        "sh" | "bash" | "zsh" => "bash",
        "ps1" => "powershell",
        "sql" => "sql",
        "xml" => "xml",
        _ => "",
    }
}

/// `3892` -> `3,892`, so a four-digit token count is read at a glance.
fn thousands(count: usize) -> String {
    let digits = count.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, ch) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_counts_group_in_threes() {
        assert_eq!(thousands(0), "0");
        assert_eq!(thousands(999), "999");
        assert_eq!(thousands(3_892), "3,892");
        assert_eq!(thousands(12_000), "12,000");
        assert_eq!(thousands(1_234_567), "1,234,567");
    }

    #[test]
    fn a_hidden_call_is_previewed_in_its_own_language() {
        assert_eq!(target_language("the call"), "json");
        assert_eq!(target_language("the plan"), "json");
        assert_eq!(target_language("index.html"), "html");
        assert_eq!(target_language("src\\main.rs"), "rust");
        assert_eq!(target_language("data.json"), "json");
        assert_eq!(target_language("README"), "");
    }
}
