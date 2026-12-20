//! The approval card. A command asks before it runs; edits do not.

use crate::store::Store;
use leptos::prelude::*;

#[component]
pub fn ApprovalModal() -> impl IntoView {
    let store = expect_context::<Store>();
    let card = store.approval;

    let decide = move |allowed: bool| {
        if let Some(card) = card.get_untracked() {
            crate::api::send(jynuu_protocol::ClientEvent::ApprovalResponse {
                id: card.id,
                allowed,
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
                view! {
                    <div class="backdrop">
                        <div class="modal">
                            <div class="modal-head">
                                <span class="dot warn"></span>
                                <b>"Approve this command?"</b>
                                <div style="flex:1"></div>
                                <span class="tag">{card.tool.clone()}</span>
                            </div>
                            <div class="modal-body">
                                <div>{description}</div>
                                {preview.map(|preview| {
                                    let body = render_diff(&preview.diff);
                                    view! {
                                        <div class="field">
                                            <label>{format!(
                                                "{} · +{} / -{}",
                                                preview.path, preview.added, preview.removed
                                            )}</label>
                                            <pre class="diff">{body}</pre>
                                        </div>
                                    }
                                })}
                                <div class="notice">
                                    "Reads never ask. Commands and mutating git calls do, so "
                                    "nothing changes this workspace without you seeing it first."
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
