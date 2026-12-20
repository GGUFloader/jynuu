//! The turn as a chronological agent stream.
//!
//! Every item is drawn in the order it arrived: a step header when work for a
//! step begins, then that step's thinking, tool calls, results, notes and
//! notices interleaved exactly as they streamed. A thought therefore sits under
//! the step it was thinking for, never in a separate pile at the top of the
//! turn - which is what made a hundred-step run impossible to follow.
//!
//! Items are keyed so Leptos reuses rows that did not change. That keying is
//! not an optimisation: a disclosure rebuilt on every token snaps shut while it
//! is being read.

use crate::components::thinking::{LiveThought, StoredThought};
use crate::components::timeline::{row_view, tool_label};
use crate::markdown;
use crate::store::{Entry, Row, RowKind, Store, StreamEntry, Thought};
use leptos::prelude::*;
use jynuu_protocol::{NodeKind, Plan, StepStatus};

/// What a step header adds beside its title: the tool, its kind, and what the
/// verification ladder said about the step.
#[derive(Clone, Debug, Default)]
pub struct HeadDetail {
    pub tool: Option<String>,
    pub kind: Option<NodeKind>,
    pub added_in_replan: Option<u32>,
    pub superseded: bool,
    pub attempts: u32,
    pub error: Option<String>,
    pub verification: Option<String>,
    pub evidence: Option<String>,
}

#[derive(Clone, Debug)]
pub enum Item {
    Head {
        key: String,
        step: Option<usize>,
        title: String,
        status: Option<StepStatus>,
        detail: HeadDetail,
    },
    Thought {
        key: String,
        id: u64,
        /// `Some` in a finished turn, `None` in the live one (which reads the
        /// thought from the store by id so streaming deltas reach it).
        thought: Option<Thought>,
    },
    Row {
        key: String,
        row: Row,
    },
    Text {
        key: String,
        id: u64,
        /// `Some` in a finished turn, `None` in the live one (which reads the
        /// text part from the store by id so every token reaches it).
        text: Option<String>,
    },
}

impl Item {
    fn key(&self) -> String {
        match self {
            Item::Head { key, .. }
            | Item::Thought { key, .. }
            | Item::Row { key, .. }
            | Item::Text { key, .. } => key.clone(),
        }
    }
}

/// Flatten a turn's stream into the items the reader sees.
///
/// A header is emitted whenever the entry's step changes from the previous
/// entry's step, so the stream follows arrival order rather than the plan's
/// numbering - a plan that re-plans renumbers its steps, and matching on the
/// final plan would file work done under step 3's old number under whatever
/// step 3 became.
pub fn items(plan: Option<&Plan>, stream: &[StreamEntry], live: bool) -> Vec<Item> {
    let mut out: Vec<Item> = Vec::new();
    let mut current: Option<Option<usize>> = None;
    // What the last tool row said, so a notice that only repeats it (the
    // shell's "`cmd` exited with code 1" arrives both as the row's summary
    // and as a notice) is not drawn twice.
    let mut last_tool: Option<(String, Option<String>)> = None;
    let mut step_title: Option<String> = None;
    for entry in stream {
        if let Entry::Text(text) = &entry.entry {
            out.push(Item::Text {
                key: format!("x{}", entry.id),
                id: entry.id,
                text: (!live).then(|| text.text.clone()),
            });
            continue;
        }
        let step = entry.step();
        if current != Some(step) {
            current = Some(step);
            let planned = step.and_then(|number| {
                plan.and_then(|plan| plan.steps.iter().find(|planned| planned.number == number))
            });
            let title = match (planned, step) {
                (Some(planned), _) => planned.description.clone(),
                (None, Some(number)) => format!("Step {number}"),
                (None, None) => match &entry.entry {
                    Entry::Thought(thought) => thought
                        .phase
                        .as_deref()
                        .map(crate::components::thinking::phase_label)
                        .unwrap_or("Thinking")
                        .to_string(),
                    _ => "Thinking".to_string(),
                },
            };
            step_title = planned.map(|planned| planned.description.trim().to_string());
            let detail = match planned {
                Some(planned) => HeadDetail {
                    tool: planned.tool.clone().filter(|tool| !tool.trim().is_empty()),
                    kind: (planned.kind != NodeKind::Call).then_some(planned.kind),
                    added_in_replan: planned.added_in_replan,
                    superseded: planned.superseded_in_replan,
                    attempts: planned.attempts,
                    error: planned.error.clone(),
                    verification: planned.verification.clone(),
                    evidence: planned.evidence.clone(),
                },
                None => HeadDetail::default(),
            };
            out.push(Item::Head {
                key: format!("h{}:{step:?}", entry.id),
                step,
                title,
                status: planned.map(|planned| planned.status),
                detail,
            });
        }
        match &entry.entry {
            Entry::Thought(thought) => out.push(Item::Thought {
                key: format!("t{}", entry.id),
                id: entry.id,
                thought: (!live).then(|| thought.clone()),
            }),
            Entry::Row(row) => {
                match row.kind {
                    RowKind::Tool => {
                        last_tool = Some((row.content.trim().to_string(), row.detail.clone()));
                    }
                    RowKind::Notice => {
                        let content = row.content.trim();
                        let repeats = last_tool.as_ref().is_some_and(|(call, detail)| {
                            let same = |other: &str| other.trim() == content;
                            same(call) || detail.as_deref().is_some_and(same)
                        });
                        if repeats {
                            continue;
                        }
                    }
                    RowKind::Note => {
                        // The model often narrates the step with the step's own
                        // sentence. The header already says it; a second copy
                        // under the actions is noise.
                        let content = row.content.trim();
                        if content.is_empty()
                            || step_title.as_deref().is_some_and(|title| title == content)
                        {
                            continue;
                        }
                    }
                    _ => {}
                }
                // The length is part of the key on purpose: a note grows as the
                // model writes it, and a row whose key never changes would keep
                // drawing the first few characters of a sentence. A tool row
                // keys on its state too: when the result lands the same entry
                // changes from running to done and the row has to redraw.
                let key = match row.kind {
                    RowKind::Tool => format!(
                        "r{}:{}:{:?}:{}:{}",
                        entry.id,
                        row.content.len(),
                        row.success,
                        row.detail.as_ref().map(String::len).unwrap_or(0),
                        row.result.as_ref().map(String::len).unwrap_or(0),
                    ),
                    _ => format!("r{}:{}", entry.id, row.content.len()),
                };
                out.push(Item::Row { key, row: row.clone() });
            }
            Entry::Text(_) => unreachable!("text parts are handled before the step header"),
        }
    }
    out
}

/// The process of a finished turn. Static props, so nothing here re-renders.
#[component]
pub fn Process(plan: Option<Plan>, stream: Vec<StreamEntry>) -> impl IntoView {
    let built = items(plan.as_ref(), &stream, false);
    view! { <Stream items=Signal::derive(move || built.clone()) /> }
}

/// The process of the turn still running. It reads the store rather than taking
/// props so a disclosure the reader opened survives every streaming event.
#[component]
pub fn LiveProcess() -> impl IntoView {
    let store = expect_context::<Store>();
    let live = store.live;
    let items = Signal::derive(move || {
        live.with(|live| items(live.plan.as_ref(), &live.stream, true))
    });
    view! { <Stream items=items /> }
}

#[component]
fn Stream(items: Signal<Vec<Item>>) -> impl IntoView {
    view! {
        <div class="process">
            <For each=move || items.get() key=|item| item.key() let:item>
                {item_view(item)}
            </For>
        </div>
    }
}

fn mark_for(status: Option<StepStatus>) -> &'static str {
    match status {
        Some(StepStatus::Done) => "✓",
        Some(StepStatus::Failed) => "✕",
        Some(StepStatus::Running) => "•",
        Some(StepStatus::Skipped) | Some(StepStatus::Superseded) => "–",
        Some(StepStatus::Pending) | None => "·",
    }
}

fn head_class(status: Option<StepStatus>) -> &'static str {
    match status {
        Some(StepStatus::Done) => "proc-head done",
        Some(StepStatus::Failed) => "proc-head failed",
        Some(StepStatus::Running) => "proc-head running",
        Some(StepStatus::Skipped) | Some(StepStatus::Superseded) => "proc-head retired",
        _ => "proc-head",
    }
}

fn item_view(item: Item) -> AnyView {
    match item {
        Item::Head { step, title, status, detail, .. } => {
            let mark = mark_for(status);
            let class = head_class(status);
            let running = status == Some(StepStatus::Running);
            let kind_tag = match detail.kind {
                Some(NodeKind::Branch) => Some("task"),
                Some(NodeKind::Loop) => Some("loop"),
                _ => None,
            };
            let attempts = (detail.attempts > 1).then(|| format!("×{}", detail.attempts));
            let verification = detail.verification.clone().filter(|value| value == "l1");
            let evidence = detail.evidence.clone();
            view! {
                <div class="proc-block">
                    <div class=class>
                        <span class="proc-mark">{mark}</span>
                        {step.map(|step| view! { <span class="proc-num">{format!("{step}")}</span> })}
                        <span class=move || if running { "proc-title working" } else { "proc-title" }>{title}</span>
                        {detail.tool.map(|tool| view! { <span class="step-tool">{tool_label(&tool)}</span> })}
                        {kind_tag.map(|tag| view! { <span class="tag task">{tag}</span> })}
                        {detail.added_in_replan.map(|round| view! {
                            <span class="tag replan">{format!("re-plan {round}")}</span>
                        })}
                        {detail.superseded.then(|| view! { <span class="tag replaced">"replaced"</span> })}
                        {attempts.map(|text| view! { <span class="proc-attempts">{text}</span> })}
                        {verification.map(|_| view! { <span class="proc-verified">"verified"</span> })}
                    </div>
                    {detail.error.map(|error| view! {
                        <div class="proc-sub error">{error}</div>
                    })}
                    {evidence.map(|evidence| view! {
                        <div class="proc-sub evidence">{evidence}</div>
                    })}
                </div>
            }
            .into_any()
        }
        Item::Thought { id, thought, .. } => match thought {
            Some(thought) => view! { <StoredThought thought=thought /> }.into_any(),
            None => view! { <LiveThought id=id /> }.into_any(),
        },
        Item::Row { row, .. } => view! { <div class="proc-row">{row_view(&row)}</div> }.into_any(),
        Item::Text { id, text, .. } => match text {
            Some(text) => view! {
                <div class="reply part-text md" inner_html=markdown::to_html(&text)></div>
            }
            .into_any(),
            None => view! { <LiveText id=id /> }.into_any(),
        },
    }
}

/// Assistant text that is still arriving. It reads its part from the store by
/// id, so only this part re-renders when the next token lands; finished parts
/// stay untouched.
#[component]
fn LiveText(id: u64) -> impl IntoView {
    let store = expect_context::<Store>();
    let text = move || {
        store.live.with(|live| {
            live.stream
                .iter()
                .find_map(|entry| match &entry.entry {
                    Entry::Text(part) if entry.id == id => Some(part.text.clone()),
                    _ => None,
                })
                .unwrap_or_default()
        })
    };
    view! {
        <div class="reply part-text md" inner_html=move || markdown::to_html(&text())></div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::{RowKind, TextPart};

    /// Assistant text is a part in the stream, not a new step: it must not
    /// open a "Planning" header after the last tool row.
    #[test]
    fn answer_text_follows_the_work_without_a_new_step_header() {
        let stream = vec![
            StreamEntry {
                id: 0,
                entry: Entry::Row(Row {
                    kind: RowKind::Tool,
                    content: "read a".into(),
                    detail: Some("ok".into()),
                    tool: Some("read".into()),
                    success: Some(true),
                    step: Some(1),
                    document: None,
                    args: None,
                    result: None,
                    error: None,
                }),
            },
            StreamEntry {
                id: 1,
                entry: Entry::Text(TextPart {
                    text: "answer".into(),
                    ..Default::default()
                }),
            },
        ];
        let built = items(None, &stream, false);
        assert_eq!(built.len(), 3);
        assert!(matches!(&built[0], Item::Head { step: Some(1), .. }));
        assert!(matches!(&built[1], Item::Row { .. }));
        assert!(matches!(
            &built[2],
            Item::Text { text: Some(text), .. } if text == "answer"
        ));
    }

    /// The shell summary arrives twice - as the tool row's result and as a
    /// notice - and the transcript drew both. The notice is the duplicate.
    #[test]
    fn a_notice_that_only_repeats_the_tool_result_is_not_drawn_twice() {
        let stream = vec![
            StreamEntry {
                id: 0,
                entry: Entry::Row(Row {
                    kind: RowKind::Tool,
                    content: "Run command: dir".into(),
                    detail: Some("`dir` exited with code 1".into()),
                    tool: Some("shell".into()),
                    success: Some(false),
                    step: Some(1),
                    document: None,
                    args: None,
                    result: None,
                    error: None,
                }),
            },
            StreamEntry {
                id: 1,
                entry: Entry::Row(Row {
                    kind: RowKind::Notice,
                    content: "`dir` exited with code 1".into(),
                    detail: None,
                    tool: None,
                    success: None,
                    step: Some(1),
                    document: None,
                    args: None,
                    result: None,
                    error: None,
                }),
            },
        ];
        let built = items(None, &stream, false);
        let rows = built.iter().filter(|item| matches!(item, Item::Row { .. })).count();
        assert_eq!(rows, 1, "the notice repeats the tool result and is dropped");
    }
}
