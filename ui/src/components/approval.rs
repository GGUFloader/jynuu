//! The approval card. A command asks before it runs; edits do not.
//!
//! A bulk file organization shows its plan as an editable table: every row is
//! a file, its destination folder, the new name (editable) and a Remove box.
//! Approved edits travel back with the approval so the tool applies the plan
//! the person actually saw.

use crate::store::Store;
use jynuu_protocol::{DiffPreview, PreviewRow, RowEdit};
use leptos::prelude::*;

#[component]
pub fn ApprovalModal() -> impl IntoView {
    let store = expect_context::<Store>();
    let card = store.approval;
    // Per-row edits made on the card; `None` means "run the planned row as is".
    let edits = RwSignal::new(Vec::<Option<RowEdit>>::new());

    Effect::new(move |_| {
        let count = card
            .get()
            .and_then(|card| card.preview)
            .map(|preview| preview.rows.len())
            .unwrap_or(0);
        edits.set(vec![None; count]);
    });

    let decide = move |allowed: bool| {
        if let Some(card) = card.get_untracked() {
            let collected = if allowed {
                edits.get_untracked().into_iter().flatten().collect::<Vec<RowEdit>>()
            } else {
                Vec::new()
            };
            crate::api::send(jynuu_protocol::ClientEvent::ApprovalResponse {
                id: card.id,
                allowed,
                edits: collected,
            });
        }
        card.set(None);
    };

    view! {
        <Show when=move || card.get().is_some()>
            {move || card.get().map(|card| {
                let preview = card.preview.clone();
                let description = card
                    .description
                    .clone()
                    .unwrap_or_else(|| format!("Run {}", card.tool));
                let editable = preview.as_ref().map(|p| !p.rows.is_empty()).unwrap_or(false);
                let modal_class = if editable { "modal plan-modal" } else { "modal" };
                view! {
                    <div class="backdrop">
                        <div class=modal_class>
                            <div class="modal-head">
                                <span class="dot warn"></span>
                                <b>{if card.tool == "shell" { "Approve this command?" } else { "Approve this action?" }}</b>
                                <div style="flex:1"></div>
                                <span class="tag">{card.tool.clone()}</span>
                            </div>
                            <div class="modal-body">
                                <div>{description}</div>
                                {preview.map(|preview| render_preview(preview, edits))}
                                <div class="notice">
                                    {if card.tool == "shell" {
                                        "Reads never ask. Commands and mutating git calls do, so nothing changes this workspace without you seeing it first."
                                    } else {
                                        "Review the preview above. Bulk moves never overwrite an existing file and save an undo manifest so they can be reversed."
                                    }}
                                </div>
                            </div>
                            <div class="modal-foot">
                                <button class="btn" on:click=move |_| decide(false)>"Deny"</button>
                                <button class="btn primary" on:click=move |_| decide(true)>"Allow"</button>
                            </div>
                        </div>
                    </div>
                }
            })}
        </Show>
    }
}

fn render_preview(preview: DiffPreview, edits: RwSignal<Vec<Option<RowEdit>>>) -> AnyView {
    if preview.rows.is_empty() {
        let body = render_diff(&preview.diff);
        return view! {
            <div class="field">
                <label>{format!("{} · +{} / -{}", preview.path, preview.added, preview.removed)}</label>
                <pre class="diff">{body}</pre>
            </div>
        }
        .into_any();
    }
    // The diff starts with the summary (counts, folders, notes) and then lists
    // rows; the table below shows the rows, so only the summary stays above it.
    let header = preview
        .diff
        .lines()
        .take_while(|line| !line.starts_with("- "))
        .collect::<Vec<_>>()
        .join("\n");
    let summary = format!(
        "{} · {} change(s) · edit a name, or tick Remove to leave that file untouched",
        preview.path,
        preview.rows.len()
    );
    let rows: Vec<AnyView> = preview
        .rows
        .into_iter()
        .enumerate()
        .map(|(index, row)| view! { <PlanRow index=index row=row edits=edits /> }.into_any())
        .collect();
    view! {
        <div class="field">
            <label>{summary}</label>
            <pre class="diff plan-head">{header}</pre>
            <div class="plan-table-wrap">
                <table class="plan-table">
                    <thead>
                        <tr>
                            <th>"File now"</th>
                            <th>"Folder"</th>
                            <th>"New name"</th>
                            <th>"Action"</th>
                            <th>"Remove"</th>
                        </tr>
                    </thead>
                    <tbody>{rows}</tbody>
                </table>
            </div>
        </div>
    }
    .into_any()
}

#[component]
fn PlanRow(index: usize, row: PreviewRow, edits: RwSignal<Vec<Option<RowEdit>>>) -> impl IntoView {
    let from = row.from.clone();
    let (folder, original_name) = split_destination(&row.to);
    let action = match row.action.as_str() {
        "rename" => "rename",
        "move" => "move",
        _ => "rename + move",
    };
    let typed = RwSignal::new(String::new());
    let skipped = RwSignal::new(false);
    let record = {
        let from = from.clone();
        let original_name = original_name.clone();
        move |value: String, skip: bool| {
            let trimmed = value.trim().to_string();
            let edit = if skip {
                Some(RowEdit { from: from.clone(), name: None, skip: true })
            } else if !trimmed.is_empty() && trimmed != original_name {
                Some(RowEdit { from: from.clone(), name: Some(trimmed), skip: false })
            } else {
                None
            };
            edits.update(|slots| {
                if let Some(slot) = slots.get_mut(index) {
                    *slot = edit;
                }
            });
        }
    };
    let record_input = record.clone();
    let label_from = from.clone();
    view! {
        <tr>
            <td class="plan-from" title=from.clone()>{from.clone()}</td>
            <td class="plan-folder">{folder}</td>
            <td>
                <input
                    type="text"
                    class="plan-name"
                    prop:value=original_name.clone()
                    placeholder=original_name.clone()
                    aria-label=format!("New name for {label_from}")
                    on:input=move |event| {
                        let value = event_target_value(&event);
                        typed.set(value.clone());
                        record_input(value, skipped.get_untracked());
                    }
                />
            </td>
            <td class="plan-action">{action}</td>
            <td class="plan-remove">
                <input
                    type="checkbox"
                    aria-label=format!("Leave {} where it is", row.from)
                    prop:checked=move || skipped.get()
                    on:change=move |event| {
                        let skip = event_target_checked(&event);
                        skipped.set(skip);
                        record(typed.get_untracked(), skip);
                    }
                />
            </td>
        </tr>
    }
}

/// Split a planned destination into (folder, file name).
fn split_destination(to: &str) -> (String, String) {
    match to.rsplit_once('/') {
        Some((folder, name)) => (folder.to_string(), name.to_string()),
        None => (".".to_string(), to.to_string()),
    }
}

/// Colour a unified diff by line prefix. The text is the file's own, so it is
/// rendered as characters, never as HTML.
fn render_diff(diff: &str) -> Vec<AnyView> {
    diff.lines()
        .map(|line| {
            let class = if line.starts_with("+++") || line.starts_with("---") {
                "hunk"
            } else if line.starts_with('+') {
                "add"
            } else if line.starts_with('-') {
                "del"
            } else if line.starts_with("@@") {
                "hunk"
            } else {
                ""
            };
            view! { <div class=class>{line.to_string()}</div> }.into_any()
        })
        .collect()
}
