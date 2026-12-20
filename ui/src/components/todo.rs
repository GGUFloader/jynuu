//! The to-do dock: a minimizeable button showing `done/total` that opens into
//! the full checklist of the agent's plan.
//!
//! Minimized, it is one small button reading `1/4`, `2/4`, ... so the reader
//! can see how far the run has got without giving the plan a column of its own.
//! Clicking it opens the full list - every step with its checkmark, grouped
//! under its task when the plan is a tree - and clicking again minimizes it.
//!
//! The list follows the live plan while a turn runs and the newest plan in the
//! conversation once it finishes, so the dock does not vanish when the turn
//! completes.

use crate::store::{active_plan, todo_progress, todo_rows, Store, TodoRow};
use leptos::prelude::*;
use jynuu_protocol::{NodeKind, StepStatus};

#[component]
pub fn TodoDock() -> impl IntoView {
    let store = expect_context::<Store>();
    let open = RwSignal::new(false);

    let plan = Signal::derive(move || active_plan(&store));
    let rows = Signal::derive(move || plan.get().map(|plan| todo_rows(&plan)).unwrap_or_default());
    let progress = Signal::derive(move || plan.get().map(|plan| todo_progress(&plan)).unwrap_or_default());
    let visible = move || plan.get().is_some() && progress.get().total > 0;

    view! {
        <Show when=visible>
            <div class="todo-dock">
                <Show when=move || open.get()>
                    <div class="todo-panel" role="dialog" aria-label="To-dos">
                        <div class="todo-head">
                            <span class="todo-title">"TO-DOS"</span>
                            <span class="todo-count">
                                {move || {
                                    let progress = progress.get();
                                    if progress.failed > 0 {
                                        format!("{}/{} · {} failed", progress.done, progress.total, progress.failed)
                                    } else {
                                        format!("{}/{}", progress.done, progress.total)
                                    }
                                }}
                            </span>
                            <div class="todo-spacer"></div>
                            <button
                                class="todo-min"
                                title="Minimize"
                                aria-label="Minimize to-dos"
                                on:click=move |_| open.set(false)
                            >"–"</button>
                        </div>
                        <div class="todo-list">
                            <For
                                each=move || rows.get()
                                key=|row| todo_key(row)
                                let:row
                            >
                                {todo_row_view(row)}
                            </For>
                        </div>
                    </div>
                </Show>
                <button
                    class=move || {
                        let progress = progress.get();
                        let mut class = String::from("todo-button");
                        if progress.total > 0 && progress.done >= progress.total && progress.failed == 0 {
                            class.push_str(" complete");
                        } else if progress.failed > 0 {
                            class.push_str(" has-fail");
                        }
                        if open.get() {
                            class.push_str(" open");
                        }
                        class
                    }
                    title=move || if open.get() { "Minimize the to-do list" } else { "Show the to-do list" }
                    aria-expanded=move || open.get()
                    on:click=move |_| open.update(|value| *value = !*value)
                >
                    <span class="todo-icon" aria-hidden="true">
                        {move || {
                            let progress = progress.get();
                            if progress.total > 0 && progress.done >= progress.total && progress.failed == 0 {
                                "✓"
                            } else {
                                "☑"
                            }
                        }}
                    </span>
                    <span class="todo-progress">
                        {move || {
                            let progress = progress.get();
                            format!("{}/{}", progress.done, progress.total)
                        }}
                    </span>
                </button>
            </div>
        </Show>
    }
}

/// A key that changes when anything the row draws changes: the keyed list
/// keeps the DOM node while the step is unchanged and replaces it when its
/// status or evidence moves.
fn todo_key(row: &TodoRow) -> String {
    format!(
        "{}:{:?}:{}:{}:{}",
        row.step.number,
        row.step.status,
        row.step.attempts,
        row.step.error.as_deref().unwrap_or(""),
        row.step.evidence.as_deref().unwrap_or(""),
    )
}

fn todo_row_view(row: TodoRow) -> AnyView {
    let status = row.step.status;
    let mark = match status {
        StepStatus::Done => "✓",
        StepStatus::Failed => "✕",
        StepStatus::Running => "•",
        StepStatus::Skipped | StepStatus::Superseded => "–",
        StepStatus::Pending => "○",
    };
    let mut class = String::from("todo-item");
    match status {
        StepStatus::Done => class.push_str(" done"),
        StepStatus::Failed => class.push_str(" failed"),
        StepStatus::Running => class.push_str(" running"),
        StepStatus::Skipped | StepStatus::Superseded => class.push_str(" retired"),
        StepStatus::Pending => {}
    }
    if row.group {
        class.push_str(" group");
    }
    let style = format!("padding-left:{}px", 12 + row.depth * 16);
    let tool = row.step.tool.clone().filter(|tool| !tool.trim().is_empty());
    let kind_tag = match row.step.kind {
        NodeKind::Branch => Some("task"),
        NodeKind::Loop => Some("loop"),
        NodeKind::Call => None,
    };
    let replan = row.step.added_in_replan.map(|round| format!("re-plan {round}"));
    let error = row.step.error.clone();
    let evidence = row.step.evidence.clone();

    view! {
        <div class=class style=style>
            <span class="todo-mark">{mark}</span>
            <div class="todo-body">
                <div class="todo-line">
                    <span class="todo-text">{row.step.description.clone()}</span>
                    {tool.map(|tool| view! { <span class="step-tool">{tool}</span> })}
                    {kind_tag.map(|tag| view! { <span class="tag task">{tag}</span> })}
                    {replan.map(|round| view! { <span class="tag replan">{round}</span> })}
                </div>
                {error.map(|error| view! { <div class="todo-sub error">{error}</div> })}
                {evidence.map(|evidence| view! { <div class="todo-sub evidence">{evidence}</div> })}
            </div>
        </div>
    }
    .into_any()
}
