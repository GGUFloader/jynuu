//! Inline thinking disclosures.
//!
//! A thought is drawn where it happened: under the plan step it was thinking
//! for, in the chronological stream. It is never collected into one pile at the
//! top of the turn, because with a hundred steps a reader could not tell which
//! thought belonged to which step.
//!
//! Collapsed by default. What a reader waiting on a CPU-bound model needs is
//! three numbers - how far along, how far it may go, how long it has been going
//! - and the raw thought only when they open it. The live view reads the store
//! by entry id so a disclosure that was opened stays open while tokens stream.

use crate::markdown;
use crate::store::{thinking_label, Entry, Store, Thought};
use leptos::prelude::*;
use std::time::Duration;

/// The human name of a call phase, as the disclosure title.
///
/// The tool loop's call phase is `working` on the wire; a reader waiting on
/// the model is watching it think, so that is the label they see.
pub fn phase_label(phase: &str) -> &'static str {
    match phase {
        "planning" => "Planning",
        "drafting" => "Drafting",
        "repairing" => "Repairing",
        "replanning" => "Re-planning",
        "working" => "Thinking",
        "answering" => "Answering",
        _ => "Thinking",
    }
}

/// The thinking of the call that is still running, read from the store by its
/// stream entry id.
#[component]
pub fn LiveThought(id: u64) -> impl IntoView {
    let store = expect_context::<Store>();
    let live = store.live;
    let open = RwSignal::new(false);

    // A clock, not an event: nothing streams while the prompt is being read, so
    // a label that only moved when a token arrived would be frozen exactly when
    // the user is deciding whether the app has hung.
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

    let thought = move || {
        live.with(|live| {
            live.stream.iter().find_map(|entry| match &entry.entry {
                Entry::Thought(thought) if entry.id == id => Some(thought.clone()),
                _ => None,
            })
        })
    };

    let title = Signal::derive(move || {
        thought()
            .and_then(|thought| thought.phase.as_deref().map(phase_label))
            .unwrap_or("Thinking")
            .to_string()
    });
    let level = Signal::derive(move || {
        let id = thought().and_then(|thought| thought.effort)?;
        Some(store.thinking_levels.with(|levels| thinking_label(levels, &id)))
    });
    let counter = Signal::derive(move || match thought() {
        Some(thought) => match thought.budget {
            Some(budget) if budget > 0 => format!("{} / {budget} tokens", thought.tokens),
            _ if thought.tokens > 0 => format!("{} tokens", thought.tokens),
            _ => String::new(),
        },
        None => String::new(),
    });
    let clock = Signal::derive(move || {
        let thought = thought()?;
        let started = thought.started_at?;
        let ended = thought.ended_at.unwrap_or_else(|| now.get());
        Some(format_elapsed((ended - started).max(0.0)))
    });
    let share = Signal::derive(move || match thought() {
        Some(thought) => match thought.budget {
            Some(budget) if budget > 0 => {
                thought.tokens.min(budget) as f64 / budget as f64 * 100.0
            }
            _ => 0.0,
        },
        None => 0.0,
    });
    let text = Signal::derive(move || thought().map(|thought| thought.text).unwrap_or_default());
    let streaming = move || thought().map(|thought| thought.open).unwrap_or(false);

    view! {
        <Disclosure
            open=open
            title=title
            level=level
            counter=counter
            clock=clock
            share=share
            text=text
            streaming=Signal::derive(streaming)
        />
    }
}

/// A thought that has already finished, drawn from the message it belongs to.
/// Static: a historical turn must not re-render while the next turn streams.
#[component]
pub fn StoredThought(thought: Thought) -> impl IntoView {
    let open = RwSignal::new(false);
    let title = StoredValue::new(
        thought
            .phase
            .as_deref()
            .map(phase_label)
            .unwrap_or("Thought")
            .to_string(),
    );
    let text = StoredValue::new(thought.text.clone());
    let clock = StoredValue::new(match (thought.started_at, thought.ended_at) {
        (Some(started), Some(ended)) => Some(format_elapsed((ended - started).max(0.0))),
        _ => None,
    });
    let counter = StoredValue::new(if thought.tokens > 0 {
        match thought.budget {
            Some(budget) if budget > 0 => format!("{} / {budget} tokens", thought.tokens),
            _ => format!("{} tokens", thought.tokens),
        }
    } else {
        String::new()
    });
    let share = StoredValue::new(match thought.budget {
        Some(budget) if budget > 0 => thought.tokens.min(budget) as f64 / budget as f64 * 100.0,
        _ => 0.0,
    });

    view! {
        <Disclosure
            open=open
            title=Signal::derive(move || title.get_value())
            level=Signal::derive(|| None)
            counter=Signal::derive(move || counter.get_value())
            clock=Signal::derive(move || clock.get_value())
            share=Signal::derive(move || share.get_value())
            text=Signal::derive(move || text.get_value())
            streaming=Signal::derive(|| false)
        />
    }
}

/// One body for the live and stored thought, so the two views cannot disagree
/// about what a thought looks like.
#[component]
fn Disclosure(
    open: RwSignal<bool>,
    title: Signal<String>,
    level: Signal<Option<String>>,
    counter: Signal<String>,
    clock: Signal<Option<String>>,
    share: Signal<f64>,
    text: Signal<String>,
    streaming: Signal<bool>,
) -> impl IntoView {
    let waiting = move || streaming.get() && text.get().is_empty();
    view! {
        <div class="panel thinking-panel">
            <button
                class="disclosure"
                on:click=move |_| open.update(|value| *value = !*value)
            >
                <span class=move || {
                    format!("caret{}", if open.get() { " open" } else { "" })
                }>"▶"</span>
                <b
                    class=move || if streaming.get() { "think-title working" } else { "think-title" }
                    style="color:var(--text);font-weight:600"
                >{move || title.get()}</b>
                {move || level.get().map(|level| view! { <span class="tag">{level}</span> })}
                <div style="flex:1"></div>
                <span class="thinking-count">{move || counter.get()}</span>
                <span class="thinking-clock">
                    {move || clock.get().unwrap_or_default()}
                </span>
            </button>
            <Show when=move || { share.get() > 0.0 }>
                <div class="budget-track">
                    <div
                        class="budget-fill"
                        style=move || format!("width:{:.1}%", share.get())
                    ></div>
                </div>
            </Show>
            <Show when=move || open.get()>
                <Show
                    when=move || !waiting()
                    fallback=|| view! {
                        <div class="reasoning reasoning-wait">
                            <span class="pulse"></span>
                            <span>"Waiting for the model to think…"</span>
                        </div>
                    }
                >
                    <div class="reasoning md" inner_html=move || markdown::thought_to_html(&text.get())></div>
                </Show>
            </Show>
        </div>
    }
}

/// Elapsed time in the coarsest unit that still says something: a thought that
/// took 90 seconds is "1:30", not "90s", and one that took 5 seconds is not
/// "0:05".
pub(crate) fn format_elapsed(millis: f64) -> String {
    let seconds = (millis / 1000.0).max(0.0) as u64;
    if seconds < 60 {
        format!("{seconds}s")
    } else {
        format!("{}:{:02}", seconds / 60, seconds % 60)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rule the format exists for: under a minute is seconds, over it is
    /// minutes, so a two-minute thought is not "120s" and a five-second one is
    /// not "0:05".
    #[test]
    fn elapsed_time_uses_the_coarsest_useful_unit() {
        assert_eq!(format_elapsed(0.0), "0s");
        assert_eq!(format_elapsed(5_000.0), "5s");
        assert_eq!(format_elapsed(59_000.0), "59s");
        assert_eq!(format_elapsed(60_000.0), "1:00");
        assert_eq!(format_elapsed(90_000.0), "1:30");
        assert_eq!(format_elapsed(3_601_000.0), "60:01");
    }

    /// A clock skew that puts the end before the start must not print a
    /// negative duration.
    #[test]
    fn a_negative_interval_is_zero_rather_than_a_negative_number() {
        assert_eq!(format_elapsed(-5_000.0), "0s");
    }

    #[test]
    fn every_call_phase_has_a_readable_label() {
        assert_eq!(phase_label("planning"), "Planning");
        assert_eq!(phase_label("drafting"), "Drafting");
        assert_eq!(phase_label("working"), "Thinking");
        assert_eq!(phase_label("answering"), "Answering");
        assert_eq!(phase_label("something_new"), "Thinking");
    }
}
