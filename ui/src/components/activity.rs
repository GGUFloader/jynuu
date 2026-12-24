//! Live step-by-step activity from inside a running tool call.
//!
//! A single tool call like `organize_files` can take several minutes while the
//! model names hundreds of files and code groups and copies them. The tool
//! streams `ToolProgress` events; this card draws them in place — stage, live
//! progress bar, a scrolling feed of concrete actions and decisions, and the
//! model's JSON reply arriving token by token. After the tool finishes the card
//! stays in the timeline as the compact record of what happened.

use crate::markdown;
use crate::store::{ActivityFeed, ActivityLine, Entry, Row, RowKind, Store};
use leptos::html;
use leptos::prelude::*;
use std::time::Duration;

#[component]
pub fn LiveActivity(id: u64) -> impl IntoView {
    let store = expect_context::<Store>();
    let feed = Signal::derive(move || {
        store.live.with(|live| {
            live.stream.iter().find_map(|entry| match &entry.entry {
                Entry::Row(row) if entry.id == id && row.kind == RowKind::Activity => {
                    row.activity.clone()
                }
                _ => None,
            })
        })
    });
    view! { <ActivityBody feed=feed /> }
}

#[component]
pub fn ActivityCard(row: Row) -> impl IntoView {
    let feed = Signal::derive(move || row.activity.clone());
    view! { <ActivityBody feed=feed /> }
}

#[component]
fn ActivityBody(feed: Signal<Option<ActivityFeed>>) -> impl IntoView {
    let log_ref: NodeRef<html::Div> = NodeRef::new();
    let tail_ref: NodeRef<html::Div> = NodeRef::new();
    let first_scroll = RwSignal::new(true);
    let started_at = js_sys::Date::now();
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

    // Follow the newest line unless the reader scrolled up to read older ones.
    Effect::new(move |_| {
        let current = feed.get();
        if let Some(current) = current {
            let log_lines = current.lines.len();
            let log_first = current.lines.first().map(|line| line.seq).unwrap_or(0);
            let tail_len = current.tail.len();
            let _ = (log_lines, log_first, tail_len);
            if let Some(element) = log_ref.get_untracked() {
                let near_bottom = element.scroll_height()
                    - element.scroll_top()
                    - element.client_height()
                    < 90;
                if first_scroll.get_untracked() || near_bottom || !current.finished {
                    element.set_scroll_top(element.scroll_height());
                }
                first_scroll.set(false);
            }
            if !current.finished {
                if let Some(element) = tail_ref.get_untracked() {
                    element.set_scroll_top(element.scroll_height());
                }
            }
        }
    });

    let exists = move || feed.with(|feed| feed.is_some());
    let card_class = move || match feed.with(|feed| feed.as_ref().map(|f| (f.finished, f.failed))) {
        Some((true, true)) => "act-card failed",
        Some((true, false)) => "act-card done",
        _ => "act-card running",
    };
    let head_title = move || feed.with(|feed| {
        feed.as_ref()
            .map(|f| {
                if f.finished && f.failed {
                    format!("Stopped · {}", f.stage)
                } else if f.finished {
                    format!("Completed · {}", f.stage)
                } else {
                    f.stage.clone()
                }
            })
            .unwrap_or_default()
    });
    let badge = move || feed.with(|feed| {
        let Some(f) = feed.as_ref() else { return String::new() };
        if f.finished {
            if f.lines.is_empty() { "done".to_string() } else { format!("{} steps logged", f.lines.len()) }
        } else if f.total > 0 {
            format!("{}/{}", f.done.min(f.total), f.total)
        } else {
            "working…".to_string()
        }
    });
    let track_class = move || feed.with(|feed| {
        match feed.as_ref() {
            Some(f) if f.total == 0 && !f.finished => "act-track indeterminate",
            _ => "act-track",
        }
    });
    let fill_style = move || feed.with(|feed| {
        let pct = feed
            .as_ref()
            .map(|f| {
                if f.finished {
                    100.0
                } else if f.total > 0 {
                    (f.done as f64 / f.total as f64 * 100.0).clamp(0.0, 100.0)
                } else {
                    0.0
                }
            })
            .unwrap_or(0.0);
        format!("width: {pct:.1}%")
    });
    let meta_text = move || feed.with(|feed| {
        let Some(f) = feed.as_ref() else { return String::new() };
        let mut parts: Vec<String> = Vec::new();
        if !f.finished {
            if f.tokens > 0 {
                parts.push(format!("{} tokens", f.tokens));
            }
            let secs = ((now.get() - started_at).max(0.0) / 1000.0).round() as u64;
            if secs > 0 {
                parts.push(format!("{secs}s"));
            }
        }
        parts.join(" · ")
    });
    let lines = move || feed.with(|feed| {
        feed.as_ref().map(|f| f.lines.clone()).unwrap_or_default()
    });
    let show_tail = move || feed.with(|feed| {
        feed.as_ref().is_some_and(|f| !f.finished && !f.tail.trim().is_empty())
    });
    let tail_html = Signal::derive(move || {
        let tail = feed.with(|feed| {
            feed.as_ref().map(|f| f.tail.clone()).unwrap_or_default()
        });
        if tail.trim().is_empty() {
            String::new()
        } else {
            markdown::code_panel_html("json", &markdown::pretty_json_lenient(&tail))
        }
    });

    view! {
        <Show when=exists>
            <div class=card_class>
                <div class="act-head">
                    <span class="act-dot" aria-hidden="true"></span>
                    <span class="act-title">{head_title}</span>
                    <span class="act-badge">{badge}</span>
                    <span class="act-meta">{meta_text}</span>
                </div>
                <div class=track_class>
                    <div class="act-fill" style=fill_style></div>
                </div>
                <div class="act-log" node_ref=log_ref>
                    <For each=lines key=|line: &ActivityLine| line.seq let:line>
                        {line_view(line)}
                    </For>
                </div>
                <Show when=show_tail>
                    <div class="act-tail">
                        <div class="act-tail-label">"Model JSON reply — streaming live"</div>
                        <div class="act-tail-body" node_ref=tail_ref>
                            <div inner_html=tail_html></div>
                        </div>
                    </div>
                </Show>
            </div>
        </Show>
    }
}

fn line_view(line: ActivityLine) -> AnyView {
    let kind = if line.kind.is_empty() { "info".to_string() } else { line.kind.clone() };
    let class = format!("act-line kind-{kind}");
    if kind == "rename" || kind == "copy" {
        if let Some((left, right)) = line.text.split_once("  ->  ") {
            let mark = if kind == "rename" { "↳" } else { "→" };
            let left = left.to_string();
            let right = right.to_string();
            return view! {
                <div class=class>
                    <span class="act-mark">{mark}</span>
                    <span class="act-pair">
                        <span class="act-from">{left}</span>
                        <span class="act-arrow">" → "</span>
                        <span class="act-to">{right}</span>
                    </span>
                </div>
            }
            .into_any();
        }
    }
    let mark = match kind.as_str() {
        "step" => "▸",
        "warn" => "!",
        _ => "·",
    };
    view! {
        <div class=class>
            <span class="act-mark">{mark}</span>
            <span class="act-text">{line.text}</span>
        </div>
    }
    .into_any()
}
