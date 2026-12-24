//! The conversation column: the transcript, the live turn, and the scroll.

use crate::components::{LiveProcess, PlanDraft, Process, TodoDock, WritingProgress};
use crate::store::{Message, Store};
use leptos::html;
use leptos::prelude::*;

/// How far from the bottom still counts as "at the bottom".
///
/// Generous enough that a reader who nudged the wheel does not lose following,
/// and small enough that scrolling up by one message does end it.
const BOTTOM_SLOP_PX: i32 = 80;

#[component]
pub fn ChatPanel() -> impl IntoView {
    let store = expect_context::<Store>();
    let scroller: NodeRef<html::Div> = NodeRef::new();

    // The position this component last scrolled to, so the scroll event its own
    // `set_scroll_top` raises is not read as "the reader left the bottom".
    let self_scrolled_to = RwSignal::new(None::<i32>);

    // Following is explicit state, not an inference. It starts on, turns off
    // when the reader scrolls up, and turns on again when they come back.
    let user_scrolled = move |_| {
        if let Some(element) = scroller.get_untracked() {
            let top = element.scroll_top();
            if self_scrolled_to.get_untracked() == Some(top) {
                self_scrolled_to.set(None);
                return;
            }
            let distance = element.scroll_height() - element.client_height() - top;
            store.follow.set(distance <= BOTTOM_SLOP_PX);
        }
    };

    // Follow real content growth. This is the only place that scrolls, and it
    // scrolls instantly: the smooth behaviour that used to be on `.transcript`
    // restarted an animation on every token, which is a transcript that shakes
    // for as long as the model streams.
    Effect::new(move |_| {
        let _ = store
            .live
            .with(|live| live.content.len() + live.stream.len());
        let _ = store.messages.with(|messages| messages.len());
        // Untracked: flipping `follow` is not itself a reason to scroll, and
        // tracking it here made every toggle re-enter this effect.
        if store.follow.get_untracked() {
            if let Some(element) = scroller.get_untracked() {
                element.set_scroll_top(element.scroll_height());
                // Read back rather than assumed: the browser clamps the value
                // to what is actually scrollable, and the echo carries the
                // clamped one.
                self_scrolled_to.set(Some(element.scroll_top()));
            }
        }
    });

    // A scroll event is too late to learn that the reader has left the bottom.
    // A wheel or a key that scrolls up happens before the browser moves
    // anything, so the intent is read there.
    let wheel = move |event: web_sys::WheelEvent| {
        if event.delta_y() < 0.0 {
            store.follow.set(false);
        }
    };
    let key = move |event: web_sys::KeyboardEvent| {
        if matches!(
            event.key().as_str(),
            "PageUp" | "Home" | "ArrowUp" | "ArrowLeft"
        ) {
            store.follow.set(false);
        }
    };

    let has_content = move || {
        !store.messages.with(|messages| messages.is_empty())
            || store.live.with(|live| live.active)
    };

    view! {
        <div class="chat-panel">
            <div
                class="transcript"
                node_ref=scroller
                on:scroll=user_scrolled
                on:wheel=wheel
                on:keydown=key
                tabindex="0"
            >
                <div class="transcript-inner">
                    <Show when=has_content fallback=move || view! { <EmptyState /> }>
                        <For
                            each=move || store.messages.get()
                            key=|message| message.id.clone()
                            let:message
                        >
                            <Turn message=message />
                        </For>
                        <LiveTurn />
                    </Show>
                </div>
            </div>
            // The to-do dock floats over the transcript column, above the
            // composer: minimized it is a `1/4` button, and clicking it opens
            // the full checklist of the agent's plan.
            <TodoDock />
        </div>
    }
}

#[component]
fn Turn(message: Message) -> impl IntoView {
    if message.role == "user" {
        return view! {
            <div class="msg msg-user">
                <div class="bubble">{message.content}</div>
            </div>
        }
        .into_any();
    }

    let plan = message.plan.clone();
    let stream = message.stream.clone();
    let cancelled = message.cancelled;
    let paused = message.paused;
    view! {
        <div class="msg">
            <div class="msg-role">
                <span>"Assistant"</span>
                {turn_tag(cancelled, paused).map(|(class, label, title)| view! {
                    <span class=class title=title>{label}</span>
                })}
            </div>
            // The whole turn in one ordered stream: each step's thinking,
            // tool parts and, at the end, the answer text.
            <Process plan=plan.clone() stream=stream.clone() />
        </div>
    }
    .into_any()
}

#[component]
fn LiveTurn() -> impl IntoView {
    let store = expect_context::<Store>();
    let live = store.live;

    let plan = move || live.with(|live| live.plan.clone());
    let announce = move || live.with(|live| live.announce.clone());
    let active = move || live.with(|live| live.active);
    let mode = move || live.with(|live| live.mode.clone());
    let has_stream = move || live.with(|live| !live.stream.is_empty());
    let has_draft = move || live.with(|live| !live.plan_draft.is_empty());
    let has_output = move || live.with(|live| live.output.is_some());

    view! {
        <Show when=active>
            <div class="msg">
                <div class="msg-role">
                    <span>"Assistant"</span>
                    {move || mode().map(|mode| view! { <span class="tag">{mode}</span> })}
                </div>

                // The work so far, in the order it happened: every step header
                // with its own thinking, calls, results and notes directly
                // underneath it. A thought streams inside the step it belongs
                // to instead of in a separate panel at the top of the turn.
                <LiveProcess />

                // The plan while it is still being written, drawn where it is
                // happening: after the planning thought, before the plan lands.
                <PlanDraft />

                // A call whose text stays out of the reply (a drafted file body
                // or a call's JSON) still shows tokens, rate, clock and its
                // latest lines while it writes, instead of a frozen panel.
                <WritingProgress />

                <Show when=move || {
                    !has_stream() && plan().is_none() && !has_draft() && !has_output()
                }>
                    <div class="wait">
                        <span class="pulse"></span>
                        <span>{move || announce().unwrap_or_else(|| "Thinking…".to_string())}</span>
                    </div>
                </Show>
            </div>
        </Show>
    }
}

/// One glyph per starter card, drawn in the same stroke style as the rest of
/// the window's icons. The label stays plain text beside it.
fn starter_icon(kind: &str) -> AnyView {
    match kind {
        "sparkle" => view! {
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <path
                    d="M11 3l1.9 5.6L18.5 10.5l-5.6 1.9L11 18l-1.9-5.6L3.5 10.5l5.6-1.9L11 3z"
                    fill="currentColor"
                ></path>
                <path d="M19 14l.9 2.3 2.3.9-2.3.9L19 20.4l-.9-2.3-2.3-.9 2.3-.9L19 14z" fill="currentColor" opacity="0.8"></path>
            </svg>
        }
        .into_any(),
        "doc" => view! {
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <path
                    d="M7 3h7l4 4v14H7V3z"
                    stroke="currentColor"
                    stroke-width="1.8"
                    stroke-linejoin="round"
                ></path>
                <path
                    d="M14 3v4h4M10 12h5M10 16h5"
                    stroke="currentColor"
                    stroke-width="1.8"
                    stroke-linecap="round"
                ></path>
            </svg>
        }
        .into_any(),
        "calc" => view! {
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <rect x="5" y="3" width="14" height="18" rx="2.4" stroke="currentColor" stroke-width="1.8"></rect>
                <path d="M8.5 7.5h7" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"></path>
                <path
                    d="M8.5 12h.01M12 12h.01M15.5 12h.01M8.5 16h.01M12 16h.01M15.5 16h.01"
                    stroke="currentColor"
                    stroke-width="2.2"
                    stroke-linecap="round"
                ></path>
            </svg>
        }
        .into_any(),
        _ => view! {
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <rect x="3.5" y="4.5" width="17" height="15" rx="2.2" stroke="currentColor" stroke-width="1.8"></rect>
                <path
                    d="M3.5 9.5h17M9.5 9.5v10M15 9.5v10"
                    stroke="currentColor"
                    stroke-width="1.8"
                    stroke-linecap="round"
                ></path>
            </svg>
        }
        .into_any(),
    }
}

#[component]
fn EmptyState() -> impl IntoView {
    let store = expect_context::<Store>();
    // (icon, label). The labels are the four things a first-time reader most
    // often wants; each one submits as-is.
    let starters: [(&str, &str); 4] = [
        ("sparkle", "What is in this workspace?"),
        ("doc", "Read NOTES.md and summarise it"),
        ("calc", "Find the file about pricing"),
        ("table", "Make a spreadsheet of my files"),
    ];
    view! {
        <div class="empty">
            <div class="hero">
                // The official logo already carries the wordmark, so the
                // caption below is the heading, not a second "Jynuu".
                <img class="hero-art" src="/jynuu-hero.png" alt="" />
                <span class="hero-sparkles" aria-hidden="true">
                    <svg class="spark s1" viewBox="0 0 24 24">
                        <path d="M12 1.5l2.4 8.1 8.1 2.4-8.1 2.4L12 22.5l-2.4-8.1L1.5 12l8.1-2.4L12 1.5z" fill="currentColor"></path>
                    </svg>
                    <svg class="spark s2" viewBox="0 0 24 24">
                        <path d="M12 1.5l2.4 8.1 8.1 2.4-8.1 2.4L12 22.5l-2.4-8.1L1.5 12l8.1-2.4L12 1.5z" fill="currentColor"></path>
                    </svg>
                    <svg class="spark s3" viewBox="0 0 24 24">
                        <path d="M12 1.5l2.4 8.1 8.1 2.4-8.1 2.4L12 22.5l-2.4-8.1L1.5 12l8.1-2.4L12 1.5z" fill="currentColor"></path>
                    </svg>
                </span>
            </div>
            <h1>"What would you like to do?"</h1>
            <p>
                "I plan before I act, work on the files in this workspace, and show you "
                "every step. Nothing leaves this machine."
            </p>
            <div class="starters">
                {starters.into_iter().map(|(icon, label)| view! {
                    <button class="starter" on:click=move |_| {
                        crate::components::app::submit(store, label.to_string());
                    }>
                        <span class="starter-icon" aria-hidden="true">{starter_icon(icon)}</span>
                        <span class="starter-label">{label}</span>
                    </button>
                }).collect::<Vec<_>>()}
            </div>
        </div>
    }
}

/// The status tag a finished turn carries beside "Assistant".
///
/// A turn the reader stopped is "stopped". A turn that paused at a limit
/// (model calls, time or context) is not a failure and not finished: it is
/// "paused". The reply says the same in a sentence, but the header is where a
/// reader looks for status, and the stored flag keeps the tag after a reload.
fn turn_tag(
    cancelled: bool,
    paused: bool,
) -> Option<(&'static str, &'static str, &'static str)> {
    if cancelled {
        Some(("tag replaced", "stopped", "You stopped this turn."))
    } else if paused {
        Some((
            "tag paused",
            "paused",
            "Stopped before it finished. The work is kept and the run can be resumed.",
        ))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::turn_tag;

    #[test]
    fn a_paused_turn_shows_its_status_beside_the_assistant_label() {
        let (class, label, title) = turn_tag(false, true).expect("a paused turn has a tag");
        assert_eq!(label, "paused");
        assert_eq!(class, "tag paused");
        assert!(title.contains("resumed"), "{title}");
    }

    #[test]
    fn a_stopped_turn_keeps_its_own_tag_and_a_finished_one_has_none() {
        assert_eq!(
            turn_tag(true, false).map(|(_, label, _)| label),
            Some("stopped")
        );
        assert!(turn_tag(false, false).is_none());
    }
}
