//! The task panel: what is running, what is stuck, and the three buttons that
//! change it.
//!
//! The rule this panel is built to respect is that a task is not a message. The
//! transcript shows what a turn *said*; this shows what the work *is*. A reader
//! who closes the window and comes back needs the second one, because the first
//! one ends.
//!
//! So the panel is deliberately small. It answers four questions and offers four
//! actions, and nothing else:
//!
//! * what is this task trying to do;
//! * how much of it is done;
//! * what is stopping it, if anything;
//! * and can I pause, resume, cancel or approve it.
//!
//! There is no graph editor, no dependency canvas and no job reordering. Those
//! belong to the controller, and a reader who could edit a dependency graph by
//! hand could put it in a state the scheduler would refuse.

use crate::api;
use crate::store::Store;
use leptos::prelude::*;
use jynuu_protocol::{JobView, TaskAction, TaskView};
use wasm_bindgen_futures::spawn_local;

/// A status as a reader reads it, and the class the stylesheet colours it with.
fn status_text(status: &str) -> &'static str {
    match status {
        "created" => "Not started",
        "running" => "Running",
        "waiting_for_approval" => "Needs approval",
        "waiting_for_user" => "Needs a decision",
        "paused" => "Paused",
        "verifying" => "Checking the result",
        "completed" => "Done",
        "failed" => "Failed",
        "cancelled" => "Cancelled",
        _ => "Unknown",
    }
}

fn status_class(status: &str) -> &'static str {
    match status {
        "completed" => "task-status done",
        "failed" => "task-status failed",
        "cancelled" => "task-status stopped",
        "running" | "verifying" => "task-status live",
        "waiting_for_approval" | "waiting_for_user" => "task-status asking",
        _ => "task-status",
    }
}

fn job_class(status: &str) -> &'static str {
    match status {
        "succeeded" => "job done",
        "failed" => "job failed",
        "running" => "job live",
        "waiting_for_approval" | "interrupted" => "job asking",
        "skipped" | "cancelled" => "job skipped",
        _ => "job",
    }
}

#[component]
pub fn TasksPanel() -> impl IntoView {
    let store = expect_context::<Store>();

    view! {
        <div class="tasks">
            <Show
                when=move || !store.tasks.get().is_empty()
                fallback=|| view! {
                    <p class="tasks-empty">
                        "No tasks yet. A task appears here as soon as a turn drafts a plan, \
                         and it stays after the turn ends."
                    </p>
                }
            >
                <For
                    each=move || store.tasks.get()
                    key=|task| (task.id.clone(), task.updated_at)
                    children=move |task| view! { <TaskCard task=task /> }
                />
            </Show>
        </div>
    }
}

#[component]
fn TaskCard(task: TaskView) -> impl IntoView {
    let store = expect_context::<Store>();
    let open = RwSignal::new(task.status == "running" || task.status == "waiting_for_approval");

    let id = task.id.clone();
    let running = task.status == "running";
    let terminal = matches!(task.status.as_str(), "completed" | "cancelled");
    let paused = task.status == "paused";

    let control = {
        let id = id.clone();
        move |action: TaskAction| {
            let id = id.clone();
            spawn_local(async move {
                let body = serde_json::json!({ "action": action });
                if let Err(error) =
                    api::post::<_, serde_json::Value>(&format!("/api/tasks/{id}/control"), &body)
                        .await
                {
                    store.error.set(Some(error));
                }
            });
        }
    };
    let pause = control.clone();
    let resume = control.clone();
    let cancel = control;

    let done = task.counts.succeeded + task.counts.skipped;
    let total = task.counts.total.max(1);
    let percent = (done * 100 / total).min(100);

    // Built before the view so nothing is moved out of `task`: the macro's
    // closures borrow it more than once, and a list consumed inside one of them
    // makes the whole component `FnOnce`.
    let requirements: Vec<_> = task
        .requirements
        .iter()
        .map(|requirement| {
            let mark = if requirement.met { "\u{2713}" } else { "\u{2022}" };
            let met = requirement.met;
            let text = format!("{mark} {}", requirement.text);
            view! { <li class:met=met>{text}</li> }
        })
        .collect_view();
    let has_requirements = !task.requirements.is_empty();
    let blocked_on = task.blocked_on.clone();
    let has_blocked_on = !blocked_on.is_empty();
    // `StoredValue` because a `move` closure cannot hand its captured `Vec` to
    // another `move` closure: the second one would take ownership out of the
    // first, and the component would become `FnOnce`. A stored value is `Copy`,
    // so every closure copies the handle and the data stays where it was put.
    let jobs = StoredValue::new(task.jobs.clone());
    let requirements = StoredValue::new(requirements);

    view! {
        <div class="task">
            <div class="task-head">
                <button class="task-toggle" on:click=move |_| open.update(|value| *value = !*value)>
                    {move || if open.get() { "\u{25be}" } else { "\u{25b8}" }}
                </button>
                <div class="task-title">
                    <div class="task-request">{task.request.clone()}</div>
                    <div class="task-meta">
                        <span class=status_class(&task.status)>{status_text(&task.status)}</span>
                        <span class="task-counts">
                            {format!("{} of {} jobs", done, task.counts.total)}
                        </span>
                        <Show when=move || has_blocked_on>
                            <span class="task-blocked">{blocked_on.clone()}</span>
                        </Show>
                    </div>
                </div>
            </div>

            <div class="task-bar">
                <div class="task-bar-fill" style=format!("width: {percent}%")></div>
            </div>

            <div class="task-actions">
                <button
                    class="task-button"
                    disabled=move || !running && !paused
                    on:click=move |_| {
                        if paused { resume(TaskAction::Resume) } else { pause(TaskAction::Pause) }
                    }
                >
                    {move || if paused { "Resume" } else { "Pause" }}
                </button>
                <button
                    class="task-button danger"
                    disabled=move || terminal
                    on:click=move |_| cancel(TaskAction::Cancel)
                >
                    "Cancel"
                </button>
            </div>

            <Show when=move || open.get()>
                <div class="task-jobs">
                    <For
                        each=move || jobs.get_value()
                        key=|job| job.id.clone()
                        children=move |job| view! { <JobRow job=job /> }
                    />
                </div>
                <Show when=move || has_requirements>
                    <ul class="task-requirements">{requirements.get_value()}</ul>
                </Show>
            </Show>
        </div>
    }
}

#[component]
fn JobRow(job: JobView) -> impl IntoView {
    let label = job.tool.clone().unwrap_or_else(|| job.description.clone());
    let note = job.error.clone().or_else(|| job.evidence.clone()).unwrap_or_default();
    let class = job_class(&job.status).to_string();
    let retried = job.attempts > 1;
    let attempts = format!("attempt {} of {}", job.attempts, job.max_attempts);
    let depends = !job.depends_on.is_empty();
    let depends_on = format!("after {}", job.depends_on.len());
    let has_note = !note.is_empty();

    view! {
        <div class=class>
            <span class="job-dot"></span>
            <div class="job-body">
                <div class="job-line">
                    <span class="job-tool">{label}</span>
                    <Show when=move || retried>
                        <span class="job-attempts">{attempts.clone()}</span>
                    </Show>
                    <Show when=move || depends>
                        <span class="job-depends">{depends_on.clone()}</span>
                    </Show>
                </div>
                <Show when=move || has_note>
                    <div class="job-note">{note.clone()}</div>
                </Show>
            </div>
        </div>
    }
}
