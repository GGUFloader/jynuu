//! The session rail: the conversations, a search over them, and Settings.

use crate::api;
use crate::components::app::{new_conversation, open_session};
use crate::store::{bucket_for, relative_time, session_matches, Store};
use leptos::prelude::*;
use wasm_bindgen_futures::spawn_local;

/// A session and the heading it belongs under. The list arrives newest-first,
/// so a heading appears once and the rows that follow it belong to it.
struct Group {
    heading: &'static str,
    sessions: Vec<jynuu_protocol::SessionSummary>,
}

#[component]
pub fn Sidebar() -> impl IntoView {
    let store = expect_context::<Store>();
    let sessions = store.sessions;
    let query = RwSignal::new(String::new());

    // The clock is read when the list is read, not on a timer: a rail that
    // re-renders every second to keep "2m ago" honest is a rail that eats the
    // transcript's scroll.
    let groups = move || {
        let now = js_sys::Date::new_0();
        let now_ms = now.get_time();
        let start_of_today = js_sys::Date::new_with_year_month_day_hr_min_sec(
            now.get_full_year(),
            now.get_month() as i32,
            now.get_date() as i32,
            0,
            0,
            0,
        )
        .get_time();

        let needle = query.get();
        let mut out: Vec<Group> = Vec::new();
        for session in sessions.get() {
            if !session_matches(&session.title, &needle) {
                continue;
            }
            let stamp = js_sys::Date::new(&wasm_bindgen::JsValue::from_str(&session.updated_at))
                .get_time();
            let heading = bucket_for(stamp, start_of_today);
            match out.last_mut() {
                Some(group) if group.heading == heading => group.sessions.push(session),
                _ => out.push(Group {
                    heading,
                    sessions: vec![session],
                }),
            }
        }
        (out, now_ms)
    };

    let remove = move |id: String| {
        // The row leaves at once; a failed delete puts it back with the reason.
        let previous = sessions.get_untracked();
        sessions.update(|list| list.retain(|session| session.id != id));
        spawn_local(async move {
            match api::delete::<serde_json::Value>(&format!("/api/sessions/{id}")).await {
                Ok(_) => {
                    if store.session_id.get_untracked().as_deref() == Some(id.as_str()) {
                        new_conversation(store);
                    }
                }
                Err(error) => {
                    sessions.set(previous);
                    store.error.set(Some(error));
                }
            }
        });
    };

    view! {
        <aside class="sidebar">
            // Two ribbon layers at the foot of the rail. Decorative only: they
            // sit behind the list and the footer and take no clicks.
            <div class="rail-wave" aria-hidden="true"></div>
            <div class="sidebar-head">
                <div class="rail-brand">
                    <button
                        class="icon-btn rail-toggle"
                        title=move || if store.show_sidebar.get() { "Hide conversations" } else { "Show conversations" }
                        aria-label="Hide conversations"
                        aria-pressed=move || store.show_sidebar.get()
                        on:click=move |_| store.show_sidebar.update(|open| *open = !*open)
                    >
                        <svg width="18" height="18" viewBox="0 0 18 18" fill="none" aria-hidden="true">
                            <path d="M2.5 4.5h13M2.5 9h13M2.5 13.5h13" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"></path>
                        </svg>
                    </button>
                    <img class="rail-mark" src="/jynuu-mark.png" alt="" />
                    <span class="rail-name">"Jynuu"</span>
                </div>
                <button class="new-chat" on:click=move |_| new_conversation(store)>
                    <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                        <path d="M8 2.5v11M2.5 8h11" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"></path>
                    </svg>
                    <span>"New conversation"</span>
                </button>
                // The list is the only way back to an old conversation, so it
                // gets a search. Every client that has more than a handful of
                // conversations has one, and without it the rail is a scroll.
                <div class="rail-search">
                    <svg width="15" height="15" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                        <circle cx="7" cy="7" r="4.6" stroke="currentColor" stroke-width="1.4"></circle>
                        <path
                            d="M10.6 10.6L14 14"
                            stroke="currentColor"
                            stroke-width="1.4"
                            stroke-linecap="round"
                        ></path>
                    </svg>
                    <input
                        type="search"
                        placeholder="Search conversations"
                        aria-label="Search conversations"
                        prop:value=move || query.get()
                        on:input=move |event| query.set(event_target_value(&event))
                    />
                    <Show when=move || !query.get().is_empty()>
                        <button
                            class="rail-search-clear"
                            title="Clear the search"
                            aria-label="Clear the search"
                            on:click=move |_| query.set(String::new())
                        >"✕"</button>
                    </Show>
                </div>
            </div>
            <div class="sidebar-scroll">
                <Show
                    when=move || !sessions.with(|list| list.is_empty())
                    fallback=move || view! {
                        <div class="side-empty">
                            "Nothing yet. Your first message starts one."
                        </div>
                    }
                >
                    {move || {
                        let (groups, now_ms) = groups();
                        if groups.is_empty() {
                            // The rail has conversations, the search just does
                            // not reach them. Saying "nothing yet" here would be
                            // a lie about the list.
                            return view! {
                                <div class="side-empty">
                                    {format!("No conversation matches “{}”.", query.get())}
                                </div>
                            }.into_any();
                        }
                        groups.into_iter().map(|group| {
                            view! {
                                <div class="side-group">
                                    <div class="side-label">{group.heading}</div>
                                    {group.sessions.into_iter().map(|session| {
                                        let id_class = session.id.clone();
                                        let id_click = session.id.clone();
                                        let id_remove = session.id.clone();
                                        let title_attr = session.title.clone();
                                        let title = session.title.clone();
                                        let stamp = js_sys::Date::new(
                                            &wasm_bindgen::JsValue::from_str(&session.updated_at)
                                        ).get_time();
                                        let when = relative_time(stamp, now_ms);
                                        view! {
                                            <div class="session-row">
                                                <button
                                                    class=move || format!(
                                                        "session{}",
                                                        if store.session_id.get().as_deref() == Some(id_class.as_str()) { " active" } else { "" }
                                                    )
                                                    title=title_attr
                                                    on:click=move |_| open_session(store, id_click.clone())
                                                >
                                                    <span class="session-title">{title}</span>
                                                    <span class="session-when">{when}</span>
                                                </button>
                                                <button
                                                    class="session-delete"
                                                    title="Delete this conversation"
                                                    aria-label="Delete this conversation"
                                                    on:click=move |_| remove(id_remove.clone())
                                                >"✕"</button>
                                            </div>
                                        }
                                    }).collect::<Vec<_>>()}
                                </div>
                            }
                        }).collect::<Vec<_>>().into_any()
                    }}
                </Show>
            </div>
            // Settings was a glyph in the header, beside four other controls.
            // A labelled row at the foot of the rail is where people look.
            // Feedback sits beside it: a report is written in the same sitting
            // as the thing that went wrong, and a button nobody can find is a
            // report nobody files.
            <div class="sidebar-foot">
                <button
                    class="rail-foot-btn"
                    on:click=move |_| store.feedback_open.set(true)
                >
                    <svg width="16" height="16" viewBox="0 0 18 18" fill="none" aria-hidden="true">
                        <rect x="2" y="4" width="14" height="10" rx="2" stroke="currentColor" stroke-width="1.4"></rect>
                        <path d="M2.8 5l6.2 4.6L15.2 5" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"></path>
                    </svg>
                    <span>"Send feedback"</span>
                </button>
                <button
                    class="rail-foot-btn"
                    on:click=move |_| {
                        store.settings_tab.set("general".to_string());
                        store.settings_open.set(true);
                    }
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
                    <span>"Settings"</span>
                </button>
            </div>
        </aside>
    }
}
