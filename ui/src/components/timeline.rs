//! The rows the process view draws: one action, result, note or notice.
//!
//! Grouping them is `process.rs`'s job. A run of actions used to be collapsed
//! into a `Worked · N` disclosure, which is exactly what a reader who wants to
//! see what was done in which part of the work did not want: the answer to
//! "what happened here" was one click away, and every click was a different
//! place to look.
//!
//! A tool row is a disclosure now, like the thinking panel: the header says
//! what the call is in words, with an icon for its kind, and the command it
//! ran and the output it produced are one click away. A raw shell line in the
//! transcript is noise to everyone except the one person who wants to check
//! it; the header names the work, the body shows the work.

use crate::store::{Row, RowKind};
use jynuu_protocol::StepStatus;
use leptos::prelude::*;

/// What a step header adds to the merged tool row: the plan's status marks,
/// attempts, verification and any error. Kept in one struct so the plain head
/// and the merged tool head draw the same facts.
#[derive(Clone, Debug, Default)]
pub(crate) struct HeadMeta {
    pub status: Option<StepStatus>,
    pub attempts: u32,
    pub verified: bool,
    pub added_in_replan: Option<u32>,
    pub superseded: bool,
    pub kind_tag: Option<&'static str>,
    pub error: Option<String>,
    pub evidence: Option<String>,
}

/// The icon a tool row carries, one per kind of work.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ToolIcon {
    Command,
    Search,
    Read,
    Write,
    Folder,
    Globe,
    Generic,
}

fn tool_icon(tool: &str) -> ToolIcon {
    match tool {
        "shell" | "run_tests" | "git" | "wait" | "cancel" => ToolIcon::Command,
        "grep" | "glob" | "find_in_document" | "find_file" | "search" | "web_search" => {
            ToolIcon::Search
        }
        "read" | "open_document" | "read_file" => ToolIcon::Read,
        "write" | "edit" | "patch" | "move_file" | "delete_file" | "append_line" | "replace" => {
            ToolIcon::Write
        }
        "list_directory" | "cd" => ToolIcon::Folder,
        "web_fetch" | "fetch" | "read_web_content" => ToolIcon::Globe,
        _ => ToolIcon::Generic,
    }
}

fn humanize(tool: &str) -> String {
    let text = tool.trim().replace(['_', '-'], " ");
    if text.is_empty() {
        return "Tool".to_string();
    }
    let mut chars = text.chars();
    let first = chars.next().map(|ch| ch.to_ascii_uppercase()).unwrap_or_default();
    format!("{first}{}", chars.as_str())
}

pub(crate) fn tool_label(tool: &str) -> String {
    match tool {
        "shell" => "Run command",
        "run_tests" => "Run tests",
        "git" => "Run git",
        "wait" => "Wait",
        "cancel" => "Cancel",
        "read" => "Read file",
        "open_document" => "Open document",
        "write" => "Write file",
        "edit" => "Edit file",
        "patch" => "Apply patch",
        "grep" => "Search files",
        "glob" => "Find files",
        "find_in_document" => "Find in document",
        "find_file" => "Find file",
        "list_directory" => "List folder",
        "move_file" => "Move file",
        "organize_files" => "Organize files",
        "delete_file" => "Delete file",
        "append_line" => "Append to file",
        "web_search" => "Web search",
        "web_fetch" | "fetch" | "read_web_content" => "Read web page",
        "todowrite" => "Update todos",
        other => return humanize(other),
    }
    .to_string()
}

fn basename(path: &str) -> String {
    let trimmed = path.trim_end_matches(['/', '\\']);
    trimmed
        .rsplit(['/', '\\'])
        .find(|part| !part.is_empty())
        .unwrap_or(trimmed)
        .to_string()
}

fn arg_str<'a>(args: &'a serde_json::Value, key: &str) -> Option<&'a str> {
    args.get(key)
        .and_then(|value| value.as_str())
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

/// The short target beside the title: a file name, a pattern, a query. The
/// command itself is not here - it belongs to the expanded body, not to the
/// line a reader scans.
fn tool_target(tool: &str, args: Option<&serde_json::Value>, content: &str) -> String {
    if let Some(args) = args {
        let target = match tool {
            "shell" | "run_tests" | "git" | "wait" | "cancel" => String::new(),
            "grep" | "glob" => arg_str(args, "pattern").map(|value| clip(value, 52)).unwrap_or_default(),
            "find_in_document" => arg_str(args, "query").map(|value| clip(value, 52)).unwrap_or_default(),
            "find_file" => arg_str(args, "description").map(|value| clip(value, 52)).unwrap_or_default(),
            "read" | "write" | "edit" | "list_directory" | "open_document" | "delete_file"
            | "append_line" | "replace" => {
                arg_str(args, "path").or_else(|| arg_str(args, "source")).map(basename).unwrap_or_default()
            }
            "move_file" => match (arg_str(args, "source"), arg_str(args, "destination")) {
                (Some(from), Some(to)) => format!("{} → {}", basename(from), basename(to)),
                _ => String::new(),
            },
            "web_search" => arg_str(args, "query").map(|value| clip(value, 52)).unwrap_or_default(),
            "web_fetch" | "fetch" | "read_web_content" => {
                arg_str(args, "url").map(|value| clip(value, 52)).unwrap_or_default()
            }
            _ => arg_str(args, "path")
                .or_else(|| arg_str(args, "pattern"))
                .or_else(|| arg_str(args, "query"))
                .map(|value| clip(value, 52))
                .unwrap_or_default(),
        };
        if !target.is_empty() {
            return target;
        }
    }
    // A stored row carries the call's description, not its arguments:
    // "Search for foo", "Find files matching **/*.md", "Read NOTES.md".
    let text = content.trim();
    let strip = |prefix: &str| {
        text.strip_prefix(prefix)
            .map(|rest| rest.trim().to_string())
            .filter(|rest| !rest.is_empty())
    };
    match tool {
        "shell" | "run_tests" | "git" | "wait" | "cancel" => String::new(),
        "grep" | "search" => strip("Search for ").map(|v| clip(&v, 52)).unwrap_or_default(),
        "glob" => strip("Find files matching ").map(|v| clip(&v, 52)).unwrap_or_default(),
        "find_in_document" => strip("Find ").map(|v| clip(&v, 52)).unwrap_or_default(),
        "find_file" => strip("Find the file described as ").map(|v| clip(&v, 52)).unwrap_or_default(),
        "read" | "write" | "edit" | "open_document" | "list_directory" | "delete_file" => {
            strip("Read ")
                .or_else(|| strip("Write "))
                .or_else(|| strip("Edit "))
                .or_else(|| strip("Open "))
                .or_else(|| strip("List "))
                .map(|path| basename(&path))
                .unwrap_or_default()
        }
        _ => String::new(),
    }
}

/// What the call ran: the command, the code, or its arguments as written.
fn tool_command(tool: &str, row: &Row) -> String {
    if let Some(args) = &row.args {
        if let Some(command) = arg_str(args, "command") {
            return command.to_string();
        }
        if let Some(code) = arg_str(args, "code") {
            return clip(code, 4_000);
        }
        if let Ok(text) = serde_json::to_string_pretty(args) {
            return clip(&text, 4_000);
        }
    }
    let content = row.content.trim();
    if tool == "shell" || tool == "git" {
        if let Some(rest) = content
            .strip_prefix("Run command: ")
            .or_else(|| content.strip_prefix("Run git: "))
        {
            return rest.to_string();
        }
    }
    content.to_string()
}

/// What the call produced: the full output when the server sent it, else the
/// one-line summary. An edit's body shows its diff and summary instead of the
/// whole file it wrote.
fn tool_output(row: &Row) -> Option<(String, bool)> {
    if let Some(error) = row.error.as_ref().filter(|text| !text.trim().is_empty()) {
        return Some((clip(error, 12_000), true));
    }
    if row.change.is_some() {
        return row
            .detail
            .as_ref()
            .filter(|text| !text.trim().is_empty())
            .map(|text| (clip(text, 12_000), row.success == Some(false)));
    }
    if let Some(result) = row.result.as_ref().filter(|text| !text.trim().is_empty()) {
        return Some((clip(result, 12_000), false));
    }
    if let Some(detail) = row.detail.as_ref().filter(|text| !text.trim().is_empty()) {
        return Some((clip(detail, 12_000), row.success == Some(false)));
    }
    None
}

fn is_edit_tool(tool: &str) -> bool {
    matches!(tool, "write" | "edit" | "append_line" | "replace" | "patch" | "delete_file")
}

/// The full path an edit wrote, from the change when the server sent one and
/// from the call's arguments otherwise.
fn edit_path(tool: &str, row: &Row) -> Option<String> {
    if !is_edit_tool(tool) {
        return None;
    }
    if let Some(change) = &row.change {
        if !change.path.trim().is_empty() {
            return Some(change.path.clone());
        }
    }
    if let Some(args) = &row.args {
        if let Some(path) = arg_str(args, "path").or_else(|| arg_str(args, "source")) {
            return Some(path.to_string());
        }
    }
    let content = row.content.trim();
    for prefix in ["Edit ", "Write ", "Append to ", "Delete "] {
        if let Some(rest) = content.strip_prefix(prefix) {
            if !rest.trim().is_empty() {
                return Some(rest.trim().to_string());
            }
        }
    }
    None
}

/// The language label on the body's code panel, the way an editor names it.
fn body_language(tool: &str, row: &Row) -> String {
    if row.change.as_ref().is_some_and(|change| !change.diff.trim().is_empty()) {
        return "diff".to_string();
    }
    match tool {
        "shell" | "run_tests" | "git" => "bash".to_string(),
        "edit" | "write" | "patch" | "append_line" | "replace" => "edit".to_string(),
        "" => "tool".to_string(),
        other => other.to_string(),
    }
}

fn diff_lines(diff: &str) -> Vec<AnyView> {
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

fn icon_svg(icon: ToolIcon) -> AnyView {
    match icon {
        ToolIcon::Command => view! {
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <rect x="3" y="4.5" width="18" height="15" rx="2.6" stroke="currentColor" stroke-width="1.8"></rect>
                <path
                    d="M7 9.5l3 2.5-3 2.5M12.5 15h4.5"
                    stroke="currentColor"
                    stroke-width="1.8"
                    stroke-linecap="round"
                    stroke-linejoin="round"
                ></path>
            </svg>
        }
        .into_any(),
        ToolIcon::Search => view! {
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <circle cx="11" cy="11" r="6.5" stroke="currentColor" stroke-width="1.8"></circle>
                <path d="M16 16l4.5 4.5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"></path>
            </svg>
        }
        .into_any(),
        ToolIcon::Read => view! {
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <path
                    d="M2.5 12s3.5-6.5 9.5-6.5S21.5 12 21.5 12s-3.5 6.5-9.5 6.5S2.5 12 2.5 12z"
                    stroke="currentColor"
                    stroke-width="1.8"
                    stroke-linejoin="round"
                ></path>
                <circle cx="12" cy="12" r="2.6" stroke="currentColor" stroke-width="1.8"></circle>
            </svg>
        }
        .into_any(),
        ToolIcon::Write => view! {
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <path
                    d="M4 20l4.2-1 10-10-3.2-3.2-10 10L4 20z"
                    stroke="currentColor"
                    stroke-width="1.8"
                    stroke-linejoin="round"
                ></path>
                <path d="M13.8 6.8l3.2 3.2" stroke="currentColor" stroke-width="1.8"></path>
            </svg>
        }
        .into_any(),
        ToolIcon::Folder => view! {
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <path
                    d="M3 7.2A2.2 2.2 0 015.2 5h4l2 2.2h7.6A2.2 2.2 0 0121 9.4v7.4a2.2 2.2 0 01-2.2 2.2H5.2A2.2 2.2 0 013 16.8V7.2z"
                    stroke="currentColor"
                    stroke-width="1.8"
                    stroke-linejoin="round"
                ></path>
            </svg>
        }
        .into_any(),
        ToolIcon::Globe => view! {
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <circle cx="12" cy="12" r="8.5" stroke="currentColor" stroke-width="1.8"></circle>
                <path
                    d="M3.5 12h17M12 3.5c2.6 2.4 3.9 5.2 3.9 8.5s-1.3 6.1-3.9 8.5c-2.6-2.4-3.9-5.2-3.9-8.5S9.4 5.9 12 3.5z"
                    stroke="currentColor"
                    stroke-width="1.8"
                ></path>
            </svg>
        }
        .into_any(),
        ToolIcon::Generic => view! {
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <circle cx="12" cy="12" r="8.5" stroke="currentColor" stroke-width="1.8"></circle>
                <path d="M8.5 12h7" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"></path>
            </svg>
        }
        .into_any(),
    }
}

fn tool_disclosure(row: &Row, title: Option<&str>, meta: Option<HeadMeta>) -> AnyView {
    let tool = row.tool.clone().unwrap_or_default();
    let icon = tool_icon(&tool);
    let label = title
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| tool_label(&tool));
    let path = edit_path(&tool, row);
    let target = if path.is_some() {
        String::new()
    } else {
        tool_target(&tool, row.args.as_ref(), &row.content)
    };
    let change = row.change.clone();
    let running = row.success.is_none();
    let failed = row.success == Some(false);
    let has_diff = change.as_ref().is_some_and(|change| !change.diff.trim().is_empty());
    let command = StoredValue::new(if has_diff {
        String::new()
    } else {
        tool_command(&tool, row)
    });
    let output = StoredValue::new(tool_output(row));
    let language = StoredValue::new(body_language(&tool, row));
    let diff = StoredValue::new(change.as_ref().map(|c| c.diff.clone()).unwrap_or_default());
    let open = RwSignal::new(false);
    let state = if running { "running" } else if failed { "fail" } else { "done" };
    let row_class = format!("tool-row {state}");
    let title_class = if running { "tool-title working" } else { "tool-title" };
    let has_command = !command.get_value().trim().is_empty();
    let head = meta.is_some();
    let attempts = meta
        .as_ref()
        .filter(|meta| meta.attempts > 1)
        .map(|meta| format!("×{}", meta.attempts));
    let verified = meta.as_ref().is_some_and(|meta| meta.verified);
    let added_in_replan = meta.as_ref().and_then(|meta| meta.added_in_replan);
    let superseded = meta.as_ref().is_some_and(|meta| meta.superseded);
    let kind_tag = meta.as_ref().and_then(|meta| meta.kind_tag);
    let error = meta.as_ref().and_then(|meta| meta.error.clone());
    let evidence = meta.as_ref().and_then(|meta| meta.evidence.clone());
    view! {
        <div class=format!("tool-block {state}")>
            <button
                class=move || {
                    format!(
                        "{row_class}{}{}",
                        if head { " head" } else { "" },
                        if open.get() { " open" } else { "" },
                    )
                }
                aria-expanded=move || open.get().to_string()
                title="Show what this call ran and what it returned"
                on:click=move |_| open.update(|value| *value = !*value)
            >
                <span class="tool-icon">{icon_svg(icon)}</span>
                <span class="tool-text">
                    <span class=title_class>{label}</span>
                    {path.map(|path| view! { <span class="tool-path">{path}</span> })}
                    {(!target.is_empty()).then(|| view! { <span class="tool-target">{target}</span> })}
                    {change.map(|change| view! {
                        <span class="tool-diffstat">
                            <span class="diff-add">{format!("+{}", change.added)}</span>
                            <span class="diff-del">{format!("-{}", change.removed)}</span>
                        </span>
                    })}
                    {kind_tag.map(|tag| view! { <span class="tag task">{tag}</span> })}
                    {added_in_replan.map(|round| view! { <span class="tag replan">{format!("re-plan {round}")}</span> })}
                    {superseded.then(|| view! { <span class="tag replaced">"replaced"</span> })}
                    {attempts.map(|text| view! { <span class="proc-attempts">{text}</span> })}
                    {verified.then(|| view! { <span class="proc-verified">"verified"</span> })}
                </span>
                <span class="tool-state" aria-hidden="true">
                    {if running { "" } else if failed { "✕" } else { "✓" }}
                </span>
                <span class=move || format!("tool-caret{}", if open.get() { " open" } else { "" })>"▾"</span>
            </button>
            {error.map(|error| view! { <div class="proc-sub error">{error}</div> })}
            {evidence.map(|evidence| view! { <div class="proc-sub evidence">{evidence}</div> })}
            <Show when=move || open.get()>
                <div class="tool-body">
                    <div class="tool-body-head">
                        <span class="tool-name">{move || language.get_value()}</span>
                        <span class="tool-body-state">
                            {if running { "Running" } else if failed { "Failed" } else { "Done" }}
                        </span>
                    </div>
                    <Show when=move || has_command>
                        <pre class="tool-cmd"><code>{move || command.get_value()}</code></pre>
                    </Show>
                    {move || if has_diff {
                        let lines = diff_lines(&diff.get_value());
                        view! { <div class="diff tool-diff">{lines}</div> }.into_any()
                    } else {
                        ().into_any()
                    }}
                    {move || match output.get_value() {
                        Some((text, error)) => {
                            let class = if error { "tool-out error" } else { "tool-out" };
                            view! { <pre class=class>{text}</pre> }.into_any()
                        }
                        None if running => view! {
                            <div class="tool-wait">
                                <span class="pulse"></span>
                                <span>"Waiting for output…"</span>
                            </div>
                        }
                        .into_any(),
                        None => ().into_any(),
                    }}
                </div>
            </Show>
        </div>
    }
    .into_any()
}

/// A step's tool row: the step description is the title, the icon names the
/// kind of work, and the command or diff lives in the body.
pub(crate) fn head_tool_view(row: &Row, title: &str, meta: HeadMeta) -> AnyView {
    tool_disclosure(row, Some(title), Some(meta))
}

/// A standalone tool row (a second call in the same step, or a stream without
/// a plan): the step's description when known, else the tool's plain label.
pub(crate) fn tool_view(row: &Row, title: Option<&str>) -> AnyView {
    tool_disclosure(row, title, None)
}

pub fn row_view(row: &Row) -> AnyView {
    if row.kind == RowKind::Activity {
        return view! { <crate::components::activity::ActivityCard row=row.clone() /> }.into_any();
    }
    if row.kind == RowKind::Tool {
        return tool_view(row, None);
    }
    if row.kind == RowKind::Change {
        let path = row
            .change
            .as_ref()
            .map(|change| change.path.clone())
            .unwrap_or_else(|| row.content.clone());
        let counts = row.change.as_ref().map(|change| (change.added, change.removed));
        return view! {
            <div class="row row-change">
                <span class="row-icon">{icon_svg(ToolIcon::Write)}</span>
                <span class="row-text">
                    <span class="tool-path">{path}</span>
                    {counts.map(|(added, removed)| view! {
                        <span class="tool-diffstat">
                            <span class="diff-add">{format!("+{added}")}</span>
                            <span class="diff-del">{format!("-{removed}")}</span>
                        </span>
                    })}
                </span>
            </div>
        }
        .into_any();
    }
    let class = match row.kind {
        RowKind::Activity => unreachable!("activity rows take the activity card path"),
        RowKind::Tool => unreachable!("tool rows take the disclosure path"),
        RowKind::ToolCall => "row row-action",
        RowKind::ToolResult => {
            if row.success.unwrap_or(true) {
                "row row-result"
            } else {
                "row row-fail"
            }
        }
        RowKind::Change => unreachable!("change rows take the edit path"),
        RowKind::Notice => "row row-notice",
        RowKind::Note => "row row-note",
    };
    let icon = match row.kind {
        RowKind::Activity => unreachable!("activity rows take the activity card path"),
        RowKind::Tool => unreachable!("tool rows take the disclosure path"),
        RowKind::ToolCall => "→",
        RowKind::ToolResult => {
            if row.success.unwrap_or(true) {
                "✓"
            } else {
                "✕"
            }
        }
        RowKind::Change => unreachable!("change rows take the edit path"),
        RowKind::Notice => "·",
        RowKind::Note => "“",
    };
    let content = row.content.clone();
    let detail = row
        .detail
        .clone()
        .filter(|detail| !detail.is_empty() && *detail != content);
    let document = row.document.clone();
    view! {
        <div class=class>
            <span class="row-icon">{icon}</span>
            <span class="row-text">
                <span class="row-main">{content}</span>
                {detail.map(|detail| view! { <span class="row-tool-detail">{detail}</span> })}
            </span>
        </div>
        {document.map(|document| {
            let name = document
                .path
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or(&document.path)
                .to_string();
            let anchor = match (document.anchor, document.anchor_name.as_str()) {
                (Some(number), name) if !name.is_empty() => format!("{name} {number}"),
                (None, name) if !name.is_empty() => format!("{name} unknown"),
                _ => String::new(),
            };
            view! {
                <div class="doc-row">
                    <span class="glyph">"▤"</span>
                    <span class="doc-name">{name}</span>
                    <span class="doc-anchor">{anchor}</span>
                    <div class="spacer"></div>
                    <span class="doc-anchor" title=document.quote.clone()>
                        {format!("\u{201c}{}\u{201d}", clip(&document.quote, 90))}
                    </span>
                </div>
            }
        })}
    }
    .into_any()
}

fn clip(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max).collect();
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kind_of_tool_gets_its_own_icon_and_a_plain_label() {
        assert_eq!(tool_icon("shell"), ToolIcon::Command);
        assert_eq!(tool_icon("run_tests"), ToolIcon::Command);
        assert_eq!(tool_icon("grep"), ToolIcon::Search);
        assert_eq!(tool_icon("glob"), ToolIcon::Search);
        assert_eq!(tool_icon("read"), ToolIcon::Read);
        assert_eq!(tool_icon("write"), ToolIcon::Write);
        assert_eq!(tool_icon("edit"), ToolIcon::Write);
        assert_eq!(tool_icon("list_directory"), ToolIcon::Folder);
        assert_eq!(tool_icon("web_search"), ToolIcon::Search);
        assert_eq!(tool_icon("web_fetch"), ToolIcon::Globe);
        assert_eq!(tool_icon("something_new"), ToolIcon::Generic);
        assert_eq!(tool_label("shell"), "Run command");
        assert_eq!(tool_label("glob"), "Find files");
        assert_eq!(tool_label("something_new"), "Something new");
    }

    #[test]
    fn a_shell_row_keeps_its_command_out_of_the_header() {
        let args = serde_json::json!({ "command": "dir /s /b *notes*" });
        assert_eq!(tool_target("shell", Some(&args), "Run command: dir /s /b *notes*"), "");
        assert_eq!(
            tool_target("shell", None, "Run command: dir /s /b *notes*"),
            "",
            "a stored row hides the command too"
        );
        let row = Row {
            kind: RowKind::Tool,
            content: "Run command: dir /s /b *notes*".into(),
            detail: Some("`dir /s /b *notes*` exited with code 1".into()),
            tool: Some("shell".into()),
            success: Some(false),
            step: Some(1),
            document: None,
            args: Some(args),
            result: Some("no output".into()),
            error: None,
            change: None,
            activity: None,
        };
        assert_eq!(tool_command("shell", &row), "dir /s /b *notes*");
        assert_eq!(tool_output(&row), Some(("no output".into(), false)));
    }

    #[test]
    fn a_search_row_names_the_pattern_and_a_file_row_the_file() {
        let glob = serde_json::json!({ "pattern": "**/*.md" });
        assert_eq!(tool_target("glob", Some(&glob), ""), "**/*.md");
        assert_eq!(tool_target("glob", None, "Find files matching **/*.md"), "**/*.md");
        let read = serde_json::json!({ "path": "C:\\work\\NOTES.md" });
        assert_eq!(tool_target("read", Some(&read), ""), "NOTES.md");
        assert_eq!(tool_target("read", None, "Read C:\\work\\NOTES.md"), "NOTES.md");
    }
}
