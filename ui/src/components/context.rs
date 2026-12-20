//! The context drawer: how much of the window the last call used, why the
//! derived memory was compacted, and the manual controls for it.
//!
//! It is a small expandable area under the composer, not a dashboard: the
//! numbers are the server's own measurements, the controls send the same
//! events a script would, and nothing here edits the transcript.

use crate::store::Store;
use leptos::prelude::*;
use jynuu_protocol::{ClientEvent, MemoryAction};

/// Thousands separators, so "Input 8,192 + reserved 6,144 + margin 2,048 /
/// 32,768" reads as one sum instead of six numbers.
pub fn format_count(value: usize) -> String {
    let digits = value.to_string();
    let mut out = String::new();
    for (index, ch) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// The usage sentence shown in the drawer: fitted capacity, measured input,
/// reserved generation, margin and remaining headroom.
pub fn usage_line(usage: &jynuu_protocol::ContextUsage) -> String {
    let window = usage.window as usize;
    let state = if usage.stale { "last call" } else { "measured now" };
    let count = if usage.count_method.is_empty() {
        "estimated"
    } else {
        usage.count_method.as_str()
    };
    format!(
        "Input {} + reserved {} + margin {} / {} · headroom {} · {} ({count})",
        format_count(usage.input),
        format_count(usage.generation_reserved),
        format_count(usage.margin),
        format_count(window),
        format_count(usage.headroom),
        state,
    )
}

#[component]
pub fn ContextPanel() -> impl IntoView {
    let store = expect_context::<Store>();

    let compact = move |_| {
        crate::api::send(ClientEvent::CompactContext {
            session_id: store.session_id.get_untracked(),
            reason: Some("manual".into()),
        });
    };
    let annotate = move |_| {
        crate::api::send(ClientEvent::AnnotateContext {
            session_id: store.session_id.get_untracked(),
        });
    };

    view! {
        <details class="context-drawer">
            <summary>
                <span class="context-dot" aria-hidden="true"></span>
                <span class="context-title">"Context"</span>
                <span class="context-brief">
                    {move || {
                        store
                            .context_usage
                            .with(|usage| match usage {
                                Some(usage) => format!(
                                    "{} / {}",
                                    format_count(usage.input),
                                    format_count(usage.window as usize)
                                ),
                                None => "not measured".to_string(),
                            })
                    }}
                </span>
                <Show when=move || store.context_usage.with(|usage| {
                    usage.as_ref().map(|usage| usage.pending.is_some()).unwrap_or(false)
                })>
                    <span class="context-pending">"queued"</span>
                </Show>
            </summary>
            <div class="context-body">
                <div class="context-line">
                    {move || {
                        store
                            .context_usage
                            .with(|usage| match usage {
                                Some(usage) => usage_line(usage),
                                None => "No context measurement yet. The first call reports one."
                                    .to_string(),
                            })
                    }}
                </div>
                <Show when=move || store.context_usage.with(|usage| {
                    usage.as_ref().map(|usage| !usage.reason.is_empty()).unwrap_or(false)
                })>
                    <div class="context-reason">
                        {move || {
                            store
                                .context_usage
                                .with(|usage| usage.as_ref().map(|u| u.reason.clone()).unwrap_or_default())
                        }}
                    </div>
                </Show>
                <div class="context-actions">
                    <button
                        class="foot-btn"
                        title="Rebuild the derived memory now. No model call; the transcript is unchanged."
                        on:click=compact
                    >"Compact now"</button>
                    <button
                        class="foot-btn"
                        title="Ask for one bounded, source-linked optional note"
                        on:click=annotate
                    >"Request note"</button>
                </div>
                <Show when=move || store.last_compaction.with(|message| message.is_some())>
                    <div class="context-survived">
                        {move || store.last_compaction.get().unwrap_or_default()}
                    </div>
                </Show>
                <Show when=move || store.context_note.with(|note| note.is_some())>
                    <div class="context-note">{move || store.context_note.get().unwrap_or_default()}</div>
                </Show>
                <div class="context-memory">
                    {move || {
                        let entries = store.memory.get();
                        if entries.is_empty() {
                            view! {
                                <div class="context-empty">
                                    "No derived memory entries yet. Compaction derives them from your own messages."
                                </div>
                            }
                            .into_any()
                        } else {
                            let session = store.session_id.get_untracked();
                            entries
                                .into_iter()
                                .map(|entry| {
                                    let pinned = entry.pinned;
                                    let session_pin = session.clone();
                                    let session_unpin = session.clone();
                                    let session_forget = session.clone();
                                    let pin_id = entry.entry_id.clone();
                                    let unpin_id = entry.entry_id.clone();
                                    let forget_id = entry.entry_id.clone();
                                    view! {
                                        <div class="context-entry">
                                            <span class="context-entry-text">{entry.text}</span>
                                            <span class="context-entry-kind">{entry.kind}</span>
                                            <Show when=move || pinned>
                                                <span class="tag">"pinned"</span>
                                            </Show>
                                            <button
                                                class="context-mini"
                                                disabled=move || pinned
                                                title="Show this fact first in the derived memory"
                                                on:click=move |_| {
                                                    crate::api::send(ClientEvent::MemoryAction {
                                                        action: MemoryAction::Pin,
                                                        session_id: session_pin.clone(),
                                                        entry_id: pin_id.clone(),
                                                        text: None,
                                                    });
                                                }
                                            >"Pin"</button>
                                            <button
                                                class="context-mini"
                                                title="Remove the priority; the original message stays"
                                                on:click=move |_| {
                                                    crate::api::send(ClientEvent::MemoryAction {
                                                        action: MemoryAction::Unpin,
                                                        session_id: session_unpin.clone(),
                                                        entry_id: unpin_id.clone(),
                                                        text: None,
                                                    });
                                                }
                                            >"Unpin"</button>
                                            <button
                                                class="context-mini"
                                                title="Remove this fact from the derived view; the transcript is unchanged"
                                                on:click=move |_| {
                                                    crate::api::send(ClientEvent::MemoryAction {
                                                        action: MemoryAction::Forget,
                                                        session_id: session_forget.clone(),
                                                        entry_id: forget_id.clone(),
                                                        text: None,
                                                    });
                                                }
                                            >"Forget"</button>
                                        </div>
                                    }
                                })
                                .collect::<Vec<_>>()
                                .into_any()
                        }
                    }}
                </div>
            </div>
        </details>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_controls_usage_line_formats_the_sum_and_headroom() {
        let usage = jynuu_protocol::ContextUsage {
            window: 32_768,
            input: 8_192,
            generation_reserved: 6_144,
            margin: 2_048,
            headroom: 16_384,
            count_method: "exact".into(),
            stale: false,
            ..jynuu_protocol::ContextUsage::default()
        };
        let line = usage_line(&usage);
        assert!(
            line.contains("Input 8,192 + reserved 6,144 + margin 2,048 / 32,768"),
            "{line}"
        );
        assert!(line.contains("headroom 16,384"), "{line}");
        assert!(line.contains("measured now"), "{line}");
        let stale = jynuu_protocol::ContextUsage { stale: true, ..usage };
        assert!(usage_line(&stale).contains("last call"));
        assert_eq!(format_count(0), "0");
        assert_eq!(format_count(1_234_567), "1,234,567");
    }
}
