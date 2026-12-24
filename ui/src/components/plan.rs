//! The plan while the model is still writing it.
//!
//! The plan itself is drawn by the to-do dock (`todo.rs`); this is only the
//! drafting panel - proof that a slow plan call is producing rather than stuck,
//! in a place a curious reader can open and everyone else can ignore.

use crate::markdown;
use crate::store::Store;
use leptos::prelude::*;

/// Collapsed, and deliberately not the reply: the model writes JSON, and JSON
/// arriving in the answer bubble shows a reader braces instead of progress.
///
/// It reads the store rather than taking the draft as a prop: a prop would be a
/// new value on every token, and a component rebuilt per token loses the
/// disclosure's open state - the panel would snap shut while being read.
#[component]
pub fn PlanDraft() -> impl IntoView {
    let store = expect_context::<Store>();
    let live = store.live;
    let open = RwSignal::new(false);
    let draft = move || live.with(|live| live.plan_draft.clone());
    let size = move || draft().chars().count();
    let draft_html = move || {
        let text = draft();
        markdown::code_panel_html("json", &markdown::pretty_json_lenient(&text))
    };
    view! {
        <Show when=move || !draft().is_empty()>
            <div class="panel">
                <button class="disclosure" on:click=move |_| open.update(|value| *value = !*value)>
                    <span class=move || format!("caret{}", if open.get() { " open" } else { "" })>
                        "▶"
                    </span>
                    <span class="dot"></span>
                    <b style="color:var(--text);font-weight:600">"Drafting plan"</b>
                    <div style="flex:1"></div>
                    <span class="thinking-count">{move || format!("{} chars", size())}</span>
                </button>
                <Show when=move || open.get()>
                    <div class="plan-draft" inner_html=draft_html></div>
                </Show>
            </div>
        </Show>
    }
}
