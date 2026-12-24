//! File tools: read, write, edit, move, search, and the reading helpers.
//!
//! Every path goes through `sandbox::resolve_*` first. The tools never trust a
//! path the model wrote, and a write keeps a backup so `restore_file` can undo
//! it - the undo path is what makes an unattended edit safe to offer.

use super::documents;
use super::sandbox;
use super::{arg_bool, arg_str, arg_string, required, Tool, ToolCategory, ToolContext};
use super::{ToolError, ToolOutput, ToolResult};
use async_trait::async_trait;
use jynuu_protocol::DocumentRef;
use regex::RegexBuilder;
use serde_json::{json, Value};
use std::io::Read;
use std::path::Path;

const MAX_READ_BYTES: usize = 1_000_000;
const MAX_LIST_ENTRIES: usize = 500;
const MAX_SEARCH_HITS: usize = 60;

fn is_probably_binary(bytes: &[u8]) -> bool {
    bytes.iter().take(8192).any(|byte| *byte == 0)
}

fn read_text(path: &Path) -> std::result::Result<String, ToolError> {
    // Read the cap, not the file. The answer is clipped to 200k characters
    // below, so pulling a multi-gigabyte log into a String only to throw it
    // away is exactly the spike this app cannot afford beside the model.
    let mut file = std::fs::File::open(path).map_err(|error| {
        ToolError::Message(format!("could not read {}: {error}", path.display()))
    })?;
    let mut bytes = Vec::new();
    file.by_ref()
        .take(MAX_READ_BYTES as u64)
        .read_to_end(&mut bytes)
        .map_err(|error| {
            ToolError::Message(format!("could not read {}: {error}", path.display()))
        })?;
    if is_probably_binary(&bytes) {
        return Err(ToolError::Message(format!(
            "{} looks binary, so it has no text to read",
            path.display()
        )));
    }
    let text = String::from_utf8_lossy(&bytes).to_string();
    Ok(text)
}

// ---------------------------------------------------------------------------
// read_file
// ---------------------------------------------------------------------------

pub struct ReadFile;

#[async_trait]
impl Tool for ReadFile {
    fn name(&self) -> &'static str {
        "read_file"
    }

    fn description(&self) -> &'static str {
        "Read a text file from the workspace."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Workspace-relative path"},
                "start_line": {"type": "integer", "description": "Optional 1-based first line"},
                "end_line": {"type": "integer", "description": "Optional 1-based last line"}
            },
            "required": ["path"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Read
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let raw = required(&args, "path", self.name())?;
        let path = sandbox::resolve_workspace(&ctx.workspace, &raw)?;
        if !path.is_file() {
            return Err(ToolError::Message(format!("file not found: {raw}")));
        }
        let text = read_text(&path)?;
        let lines: Vec<&str> = text.lines().collect();
        let total = lines.len();
        let display = sandbox::display_path(&ctx.workspace, &path);
        let requested_start = args.get("start_line").and_then(Value::as_u64);
        let requested_end = args.get("end_line").and_then(Value::as_u64);
        let explicit = requested_start.is_some() || requested_end.is_some();
        // A whole file that fits one page keeps its raw text, so a binding to
        // this result is the exact anchor on disk and a small file is not
        // padded with line numbers. A page is numbered so the summary and the
        // continue line name the lines the model sees.
        let fits_whole = !explicit
            && total > 0
            && total <= jynuu_core::config::READ_PAGE_LINES
            && text.chars().count() <= jynuu_core::config::READ_PAGE_CHARS;
        let (body, summary, range) = if total == 0 {
            (String::new(), format!("Read {display} (0 lines)"), None)
        } else if fits_whole {
            (
                text.clone(),
                format!("Read {display} ({total} lines)"),
                Some((1u64, total as u64)),
            )
        } else {
            let first = requested_start.unwrap_or(1).max(1) as usize;
            let want_last = requested_end
                .map(|value| (value as usize).max(first))
                .unwrap_or(usize::MAX);
            let mut numbered: Vec<String> = Vec::new();
            let mut chars = 0usize;
            let mut last_line = first.saturating_sub(1);
            for (index, line) in lines.iter().enumerate() {
                let number = index + 1;
                if number < first {
                    continue;
                }
                if number > want_last || numbered.len() >= jynuu_core::config::READ_PAGE_LINES {
                    break;
                }
                let rendered = format!("{:>4}  {line}", number);
                let extra = rendered.chars().count() + usize::from(!numbered.is_empty());
                if chars + extra > jynuu_core::config::READ_PAGE_CHARS {
                    if numbered.is_empty() {
                        // One line longer than a whole page still fits the cap.
                        numbered.push(jynuu_core::json::clip(
                            &rendered,
                            jynuu_core::config::READ_PAGE_CHARS,
                        ));
                        last_line = number;
                    }
                    break;
                }
                chars += extra;
                numbered.push(rendered);
                last_line = number;
            }
            let shown = numbered.len();
            let body = numbered.join("\n");
            // A page says exactly which lines it returned. The model gets a
            // range and a line to continue from, never a silent cut whose
            // pointer would be wrong for the next call.
            let summary = if shown == 0 {
                format!("Read {display}: no lines at {first} (file has {total} lines)")
            } else {
                let mut summary = format!("Read {display} lines {first}-{last_line} of {total}");
                if last_line < total {
                    summary.push_str(&format!("; continue at start_line={}", last_line + 1));
                }
                summary
            };
            let range = if shown > 0 {
                Some((first as u64, last_line as u64))
            } else {
                None
            };
            (body, summary, range)
        };
        // Keep the producer's stream beside the clipped body so the artifact
        // capture sees bytes past MAX_EXTRACT_CHARS before they are cut.
        let (body, full) = if body.chars().count() > jynuu_core::config::MAX_EXTRACT_CHARS {
            (
                jynuu_core::json::clip(&body, jynuu_core::config::MAX_EXTRACT_CHARS),
                Some(body),
            )
        } else {
            (body, None)
        };
        let mut output = ToolOutput::text(summary, body).with_full(full);
        if let Some((first, last)) = range {
            output = output.with_read_range(first, last, total as u64);
        }
        Ok(output)
    }
}

// ---------------------------------------------------------------------------
// list_directory
// ---------------------------------------------------------------------------

pub struct ListDirectory;

#[async_trait]
impl Tool for ListDirectory {
    fn name(&self) -> &'static str {
        "list_directory"
    }

    fn description(&self) -> &'static str {
        "List the files and folders in a directory."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Workspace-relative directory, default ."},
                "recursive": {"type": "boolean", "description": "Walk subdirectories too"}
            }
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Read
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let raw = arg_string(&args, "path", ".");
        let root = sandbox::resolve_workspace(&ctx.workspace, &raw)?;
        if !root.is_dir() {
            return Err(ToolError::Message(format!("not a directory: {raw}")));
        }
        let recursive = arg_bool(&args, "recursive");
        let mut lines = Vec::new();
        let mut truncated = false;
        let walker = walkdir::WalkDir::new(&root)
            .max_depth(if recursive { 6 } else { 1 })
            .sort_by_file_name();
        for entry in walker.into_iter().filter_map(|entry| entry.ok()) {
            if entry.path() == root {
                continue;
            }
            let relative = sandbox::display_path(&ctx.workspace, entry.path());
            if entry.file_type().is_dir() {
                lines.push(format!("{relative}/"));
            } else {
                let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
                lines.push(format!("{relative}  ({size} bytes)"));
            }
            if lines.len() >= MAX_LIST_ENTRIES {
                truncated = true;
                break;
            }
        }
        lines.sort();
        let count = lines.len();
        let mut body = lines.join("\n");
        if truncated {
            body.push_str(&format!("\n...[stopped after {MAX_LIST_ENTRIES} entries]"));
        }
        if body.is_empty() {
            body = "(empty directory)".to_string();
        }
        Ok(ToolOutput::text(
            format!("Listed {count} entries in {}", if raw.is_empty() { "." } else { &raw }),
            body,
        ))
    }
}

// ---------------------------------------------------------------------------
// search_files
// ---------------------------------------------------------------------------

pub struct SearchFiles;

#[async_trait]
impl Tool for SearchFiles {
    fn name(&self) -> &'static str {
        "search_files"
    }

    fn description(&self) -> &'static str {
        "Search the workspace for a literal string or regex, with optional context lines around each match."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Text or regex to find"},
                "path": {"type": "string", "description": "Directory to search in, default ."},
                "regex": {"type": "boolean", "description": "Treat pattern as a regex"},
                "ignore_case": {"type": "boolean"},
                "context_lines": {
                    "type": "integer",
                    "description": "Lines to show before and after each match, 0-10, default 0"
                }
            },
            "required": ["pattern"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Read
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let pattern = required(&args, "pattern", self.name())?;
        let root = sandbox::resolve_workspace(&ctx.workspace, &arg_string(&args, "path", "."))?;
        let ignore_case = arg_bool(&args, "ignore_case");
        // A match with no context is a line number and a fragment, which is
        // enough to find something and not enough to understand it. Capped at
        // ten so one call cannot turn into a file dump.
        let context = args
            .get("context_lines")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            .min(10) as usize;
        let matcher = if arg_bool(&args, "regex") {
            RegexBuilder::new(&pattern)
                .case_insensitive(ignore_case)
                .build()
                .map_err(|error| ToolError::Message(format!("bad regex: {error}")))?
                .into()
        } else {
            Matcher::Literal(if ignore_case {
                pattern.to_lowercase()
            } else {
                pattern.clone()
            })
        };
        let mut hits = Vec::new();
        let mut files_with_hits = 0usize;
        for entry in walkdir::WalkDir::new(&root)
            .max_depth(8)
            .sort_by_file_name()
            .into_iter()
            .filter_map(|entry| entry.ok())
        {
            if !entry.file_type().is_file() {
                continue;
            }
            let path = entry.path();
            if path
                .extension()
                .map(|ext| {
                    matches!(
                        ext.to_string_lossy().to_ascii_lowercase().as_str(),
                        "pdf" | "docx" | "xlsx" | "pptx" | "png" | "jpg" | "jpeg" | "gif" | "zip"
                    )
                })
                .unwrap_or(false)
            {
                continue;
            }
            let Ok(meta) = std::fs::metadata(path) else {
                continue;
            };
            if meta.len() > MAX_READ_BYTES as u64 {
                continue;
            }
            let Ok(bytes) = std::fs::read(path) else {
                continue;
            };
            if is_probably_binary(&bytes) {
                continue;
            }
            let text = String::from_utf8_lossy(&bytes);
            let lines: Vec<&str> = text.lines().collect();
            let mut file_hit = false;
            for (index, line) in lines.iter().enumerate() {
                if matcher.is_match(line) {
                    file_hit = true;
                    let display = sandbox::display_path(&ctx.workspace, path);
                    if context == 0 {
                        hits.push(format!(
                            "{display}:{}: {}",
                            index + 1,
                            jynuu_core::json::clip(line.trim(), 200)
                        ));
                    } else {
                        let first = index.saturating_sub(context);
                        let last = (index + context).min(lines.len().saturating_sub(1));
                        let mut block = String::new();
                        for (offset, context_line) in lines[first..=last].iter().enumerate() {
                            let number = first + offset + 1;
                            // The matching line is marked, so a reader can see
                            // which line the search actually found.
                            let marker = if number == index + 1 { ">" } else { " " };
                            block.push_str(&format!(
                                "{marker} {number}: {}\n",
                                jynuu_core::json::clip(context_line.trim_end(), 200)
                            ));
                        }
                        hits.push(format!("{display}:\n{}", block.trim_end()));
                    }
                    if hits.len() >= MAX_SEARCH_HITS {
                        break;
                    }
                }
            }
            if file_hit {
                files_with_hits += 1;
            }
            if hits.len() >= MAX_SEARCH_HITS {
                break;
            }
        }
        if hits.is_empty() {
            return Ok(ToolOutput::text(
                format!("No matches for \"{pattern}\""),
                String::new(),
            ));
        }
        Ok(ToolOutput::text(
            format!(
                "Found {} matches in {} files for \"{pattern}\"",
                hits.len(),
                files_with_hits
            ),
            hits.join("\n"),
        ))
    }
}

enum Matcher {
    Literal(String),
    Regex(regex::Regex),
}

impl Matcher {
    fn is_match(&self, line: &str) -> bool {
        match self {
            Matcher::Literal(needle) => {
                if needle.chars().any(char::is_uppercase) {
                    line.contains(needle)
                } else {
                    line.to_lowercase().contains(needle)
                }
            }
            Matcher::Regex(regex) => regex.is_match(line),
        }
    }
}

impl From<regex::Regex> for Matcher {
    fn from(regex: regex::Regex) -> Self {
        Matcher::Regex(regex)
    }
}

// ---------------------------------------------------------------------------
// glob
// ---------------------------------------------------------------------------

pub struct Glob;

#[async_trait]
impl Tool for Glob {
    fn name(&self) -> &'static str {
        "glob"
    }

    fn description(&self) -> &'static str {
        "Find files by glob pattern (for example **/*.rs)."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string", "description": "Directory to search in, default ."}
            },
            "required": ["pattern"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Read
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let pattern = required(&args, "pattern", self.name())?;
        let root = sandbox::resolve_workspace(&ctx.workspace, &arg_string(&args, "path", "."))?;
        let glob = globset::GlobBuilder::new(&pattern)
            .literal_separator(false)
            .build()
            .map_err(|error| ToolError::Message(format!("bad glob: {error}")))?
            .compile_matcher();
        let mut found = Vec::new();
        for entry in walkdir::WalkDir::new(&root)
            .max_depth(10)
            .sort_by_file_name()
            .into_iter()
            .filter_map(|entry| entry.ok())
        {
            if !entry.file_type().is_file() {
                continue;
            }
            let relative = sandbox::display_path(&ctx.workspace, entry.path());
            if glob.is_match(&relative) || glob.is_match(entry.path()) {
                found.push(relative);
            }
            if found.len() >= MAX_LIST_ENTRIES {
                break;
            }
        }
        if found.is_empty() {
            return Ok(ToolOutput::text(
                format!("No files match {pattern}"),
                String::new(),
            ));
        }
        let count = found.len();
        Ok(ToolOutput::text(
            format!("Found {count} files matching {pattern}"),
            found.join("\n"),
        ))
    }
}

// ---------------------------------------------------------------------------
// write_file
// ---------------------------------------------------------------------------

pub struct WriteFile;

#[async_trait]
impl Tool for WriteFile {
    fn name(&self) -> &'static str {
        "write_file"
    }

    fn description(&self) -> &'static str {
        "Create or overwrite a file with the given content."
    }

    fn drafted_parameter(&self) -> Option<&'static str> {
        // The whole file. A plan cannot carry it, so the agent writes it at
        // execution - which is also why a step may name a path and nothing
        // else and still be a valid step.
        Some("content")
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"}
            },
            "required": ["path", "content"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Write
    }

    /// Edits run; commands ask. This is the shipped rule, and it is the gate's
    /// own definition, not a preference per tool.
    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    fn approval_preview(
        &self,
        root: &std::path::Path,
        args: &Value,
    ) -> Option<jynuu_protocol::DiffPreview> {
        // The card must not become a read outside the workspace: resolve the
        // path the tool would actually write, and describe it by its
        // workspace-relative name rather than the model's raw string.
        let path = sandbox::resolve_workspace(root, &arg_str(args, "path")?).ok()?;
        let after = arg_str(args, "content").unwrap_or_default();
        let before = std::fs::read_to_string(&path).unwrap_or_default();
        let display = sandbox::display_path(root, &path);
        super::diff_of(&display, &before, &after)
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let raw = required(&args, "path", self.name())?;
        let content = args
            .get("content")
            .and_then(Value::as_str)
            .ok_or_else(|| ToolError::Message("write_file requires `content`".to_string()))?
            .to_string();
        let path = sandbox::resolve_workspace(&ctx.workspace, &raw)?;
        let existed = path.is_file();
        let before = if existed {
            std::fs::read_to_string(&path).unwrap_or_default()
        } else {
            String::new()
        };
        if existed {
            sandbox::backup_existing(&ctx.workspace, &path)
                .map_err(|error| ToolError::Message(format!("could not back up: {error}")))?;
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|error| ToolError::Message(format!("could not create folder: {error}")))?;
        }
        std::fs::write(&path, content.as_bytes())
            .map_err(|error| ToolError::Message(format!("could not write: {error}")))?;
        let display = sandbox::display_path(&ctx.workspace, &path);
        let lines = content.lines().count();
        let changed = super::diff_of(&display, &before, &content).map(|preview| {
            super::ChangedFile {
                path: display.clone(),
                added: preview.added,
                removed: preview.removed,
                diff: preview.diff,
            }
        });
        let mut output = ToolOutput::text(
            format!(
                "{} {display} ({lines} lines)",
                if existed { "Updated" } else { "Created" }
            ),
            content,
        );
        output.changed = changed;
        Ok(output)
    }
}

// ---------------------------------------------------------------------------
// edit_file
// ---------------------------------------------------------------------------

pub struct EditFile;

#[async_trait]
impl Tool for EditFile {
    fn name(&self) -> &'static str {
        "edit_file"
    }

    fn description(&self) -> &'static str {
        "Replace exact text in a file. `old_string` must match once."
    }

    fn drafted_parameter(&self) -> Option<&'static str> {
        // The replacement, not the whole file: `old_string` is short enough to
        // plan and has to match what the model actually read, while the text
        // that replaces it is the part that grows.
        Some("new_string")
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
                "replace_all": {"type": "boolean"}
            },
            "required": ["path", "old_string", "new_string"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Write
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    fn approval_preview(
        &self,
        root: &std::path::Path,
        args: &Value,
    ) -> Option<jynuu_protocol::DiffPreview> {
        let path = sandbox::resolve_workspace(root, &arg_str(args, "path")?).ok()?;
        let before = std::fs::read_to_string(&path).ok()?;
        let old = arg_str(args, "old_string")?;
        let new = args
            .get("new_string")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let after = super::replace::apply_edit(&before, &old, new, arg_bool(args, "replace_all"))
            .ok()?
            .after;
        let display = sandbox::display_path(root, &path);
        super::diff_of(&display, &before, &after)
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let raw = required(&args, "path", self.name())?;
        let old = args
            .get("old_string")
            .and_then(Value::as_str)
            .ok_or_else(|| ToolError::Message("edit_file requires `old_string`".to_string()))?
            .to_string();
        let new = args
            .get("new_string")
            .and_then(Value::as_str)
            .ok_or_else(|| ToolError::Message("edit_file requires `new_string`".to_string()))?
            .to_string();
        let path = sandbox::resolve_workspace(&ctx.workspace, &raw)?;
        if !path.is_file() {
            return Err(ToolError::Message(format!("file not found: {raw}")));
        }
        let before = std::fs::read_to_string(&path)
            .map_err(|error| ToolError::Message(format!("could not read: {error}")))?;
        let replace_all = arg_bool(&args, "replace_all");
        let replacement = match super::replace::apply_edit(&before, &old, &new, replace_all) {
            Ok(replacement) => replacement,
            Err(super::replace::EditError::NotFound) => {
                let nearest = nearest_lines(&before, &old);
                let hint = if nearest.is_empty() {
                    String::new()
                } else {
                    format!("\nNearest lines in the file:\n{nearest}")
                };
                return Err(ToolError::Message(format!(
                    "`old_string` was not found in {raw}. Read the file and copy the exact text.{hint}"
                )));
            }
            Err(super::replace::EditError::Ambiguous { count }) => {
                return Err(ToolError::Message(format!(
                    "`old_string` appears {count} times in {raw}. Add surrounding context, or set \
                     replace_all."
                )));
            }
            Err(super::replace::EditError::Identical) => {
                return Err(ToolError::Message(format!(
                    "`old_string` and `new_string` are the same in {raw}; nothing to change."
                )));
            }
            Err(super::replace::EditError::EmptyOld) => {
                return Err(ToolError::Message(format!(
                    "`old_string` is empty; use write_file to create or rewrite {raw}."
                )));
            }
            Err(super::replace::EditError::Disproportionate {
                matched_lines,
                old_lines,
            }) => {
                return Err(ToolError::Message(format!(
                    "the matched text in {raw} spans {matched_lines} lines while `old_string` \
                     names {old_lines}; copy the exact text you want to replace."
                )));
            }
        };
        let after = replacement.after;
        sandbox::backup_existing(&ctx.workspace, &path)
            .map_err(|error| ToolError::Message(format!("could not back up: {error}")))?;
        std::fs::write(&path, after.as_bytes())
            .map_err(|error| ToolError::Message(format!("could not write: {error}")))?;
        let display = sandbox::display_path(&ctx.workspace, &path);
        let changed = super::diff_of(&display, &before, &after).map(|preview| {
            super::ChangedFile {
                path: display.clone(),
                added: preview.added,
                removed: preview.removed,
                diff: preview.diff,
            }
        });
        let strategy = if replacement.strategy == "exact" {
            String::new()
        } else {
            format!(", matched {}", replacement.strategy)
        };
        let mut output = ToolOutput::text(
            format!(
                "Edited {display} ({} replacement(s){strategy})",
                replacement.replacements
            ),
            after,
        );
        output.changed = changed;
        Ok(output)
    }
}

// ---------------------------------------------------------------------------
// append_line
// ---------------------------------------------------------------------------

/// Append one line to the end of a file - the operation a fan-out plan runs
/// once per item.
///
/// It exists so that "add this line to these 24 files" costs no model call per
/// file. Three properties make it safe to run unattended:
///
/// - **Idempotent.** A file already ending with the line is left alone, so a
///   retry, a replay, or a second message cannot append it twice.
/// - **Verified.** The file is read back after the write, and the call fails if
///   the line is not the last one. `StepStatus::Done` therefore means the line
///   is on disk, not that a write returned `Ok`.
/// - **One line.** A literal with a newline in it is refused: a multi-line
///   append is an edit, and belongs to `edit_file` where the reader can see the
///   replacement.
pub struct AppendLine;

/// The last line of a text that is not blank, trimmed at the end.
fn last_line(text: &str) -> Option<&str> {
    text.lines().rev().find(|line| !line.trim().is_empty()).map(str::trim_end)
}

/// The text with `line` appended as its own final line.
fn appended(text: &str, line: &str) -> String {
    let mut out = text.to_string();
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(line);
    out.push('\n');
    out
}

#[async_trait]
impl Tool for AppendLine {
    fn name(&self) -> &'static str {
        "append_line"
    }

    fn description(&self) -> &'static str {
        "Append a line to the end of a text file unless it is already the last line. Reads the \
         file back and fails if the line did not land."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "line": {"type": "string"}
            },
            "required": ["path", "line"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Write
    }

    /// Edits run; commands ask. The same rule `write_file` and `edit_file`
    /// follow, and the reason a fan-out of 24 steps is not 24 cards.
    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    fn approval_preview(
        &self,
        root: &std::path::Path,
        args: &Value,
    ) -> Option<jynuu_protocol::DiffPreview> {
        let path = sandbox::resolve_workspace(root, &arg_str(args, "path")?).ok()?;
        let line = arg_str(args, "line")?;
        let before = std::fs::read_to_string(&path).ok()?;
        let after = appended(&before, &line);
        let display = sandbox::display_path(root, &path);
        super::diff_of(&display, &before, &after)
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let raw = required(&args, "path", self.name())?;
        let line = required(&args, "line", self.name())?;
        if line.contains('\n') {
            return Err(ToolError::Message(
                "append_line adds one line, and `line` has a newline in it. Use edit_file for a \
                 multi-line change."
                    .to_string(),
            ));
        }
        let path = sandbox::resolve_workspace(&ctx.workspace, &raw)?;
        if !path.is_file() {
            return Err(ToolError::Message(format!("file not found: {raw}")));
        }
        let before = std::fs::read_to_string(&path)
            .map_err(|error| ToolError::Message(format!("could not read {raw} as text: {error}")))?;
        let display = sandbox::display_path(&ctx.workspace, &path);
        let wanted = line.trim_end();

        // The acceptance check, before the side effect: a file that already
        // ends with the line is already correct.
        if last_line(&before) == Some(wanted) {
            return Ok(ToolOutput::text(
                format!("{display} already ends with \"{wanted}\""),
                format!("unchanged: {display}"),
            ));
        }

        let after = appended(&before, &line);
        sandbox::backup_existing(&ctx.workspace, &path)
            .map_err(|error| ToolError::Message(format!("could not back up: {error}")))?;
        std::fs::write(&path, after.as_bytes())
            .map_err(|error| ToolError::Message(format!("could not write: {error}")))?;

        // The verifier, in the one place it can be honest: the file as it is
        // now on disk, not the string that was written.
        let landed = std::fs::read_to_string(&path)
            .ok()
            .and_then(|text| last_line(&text).map(|last| last == wanted))
            .unwrap_or(false);
        if !landed {
            return Err(ToolError::Message(format!(
                "wrote {display} but \"{wanted}\" is not its last line; the file changed while it \
                 was being written"
            )));
        }

        let changed = super::diff_of(&display, &before, &after).map(|preview| super::ChangedFile {
            path: display.clone(),
            added: preview.added,
            removed: preview.removed,
            diff: preview.diff,
        });
        let mut output =
            ToolOutput::text(format!("Appended \"{wanted}\" to {display}"), format!("appended: {display}"));
        output.changed = changed;
        Ok(output)
    }
}

// ---------------------------------------------------------------------------
// move_file
// ---------------------------------------------------------------------------

pub struct MoveFile;

#[async_trait]
impl Tool for MoveFile {
    fn name(&self) -> &'static str {
        "move_file"
    }

    fn description(&self) -> &'static str {
        "Move or rename a file inside the workspace."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "source": {"type": "string"},
                "destination": {"type": "string"}
            },
            "required": ["source", "destination"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Write
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let source_raw = required(&args, "source", self.name())?;
        let destination_raw = required(&args, "destination", self.name())?;
        let source = sandbox::resolve_workspace(&ctx.workspace, &source_raw)?;
        let destination = sandbox::resolve_workspace(&ctx.workspace, &destination_raw)?;
        if !source.is_file() {
            return Err(ToolError::Message(format!("file not found: {source_raw}")));
        }
        if destination.exists() {
            return Err(ToolError::Message(format!(
                "destination already exists: {destination_raw}"
            )));
        }
        if let Some(parent) = destination.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|error| ToolError::Message(format!("could not create folder: {error}")))?;
        }
        std::fs::rename(&source, &destination)
            .map_err(|error| ToolError::Message(format!("could not move: {error}")))?;
        Ok(ToolOutput::text(
            format!(
                "Moved {} to {}",
                sandbox::display_path(&ctx.workspace, &source),
                sandbox::display_path(&ctx.workspace, &destination)
            ),
            String::new(),
        ))
    }
}

// ---------------------------------------------------------------------------
// find_in_document / open_document
// ---------------------------------------------------------------------------

/// The document a call is about: the path it names, or the one open in the
/// reading pane when it names none. A pane that shows nothing is reported as
/// such - guessing a file would answer a question nobody asked about it.
fn resolve_target(ctx: &ToolContext, args: &Value) -> Result<std::path::PathBuf, ToolError> {
    let named = arg_str(args, "path").filter(|path| !path.trim().is_empty());
    let raw = match named {
        Some(raw) => raw,
        None => {
            let focused = ctx.focused_document.clone().ok_or_else(|| {
                ToolError::Message(
                    "no document is open: give the file's path, or open one first".to_string(),
                )
            })?;
            focused.to_string_lossy().to_string()
        }
    };
    let path = sandbox::resolve_document(&ctx.workspace, &ctx.handed_over, &raw)?;
    if !path.is_file() {
        return Err(ToolError::Message(format!("file not found: {raw}")));
    }
    Ok(path)
}

pub struct FindInDocument;

#[async_trait]
impl Tool for FindInDocument {
    fn name(&self) -> &'static str {
        "find_in_document"
    }

    fn description(&self) -> &'static str {
        "Locate a passage in a document and report its page or paragraph."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "The file's path; omit it to search the document open in the reading pane"
                },
                "query": {"type": "string", "description": "What to look for"}
            },
            "required": ["query"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Document
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let query = required(&args, "query", self.name())?;
        let path = resolve_target(ctx, &args)?;
        let extracted = documents::extract(&path)?;
        let passage = documents::find_passage(&extracted.units, &extracted.anchor_name, &query)
            .ok_or_else(|| {
                ToolError::Message(format!(
                    "no passage in {} matches \"{query}\"",
                    sandbox::display_path(&ctx.workspace, &path)
                ))
            })?;
        let display = sandbox::display_path(&ctx.workspace, &path);
        let anchor = match (passage.anchor, passage.anchor_name.as_str()) {
            (Some(number), "page") => format!("page {number}"),
            (Some(number), "paragraph") => format!("paragraph {number}"),
            (Some(number), name) if !name.is_empty() => format!("{name} {number}"),
            _ => "anchor unknown".to_string(),
        };
        Ok(ToolOutput {
            summary: format!("Found the passage in {display} ({anchor})"),
            content: passage.quote.clone(),
            full: None,
            read_range: None,
            document: Some(DocumentRef {
                path: display,
                anchor: passage.anchor,
                anchor_name: passage.anchor_name,
                quote: passage.quote,
            }),
            changed: None,
        })
    }
}

pub struct OpenDocument;

#[async_trait]
impl Tool for OpenDocument {
    fn name(&self) -> &'static str {
        "open_document"
    }

    fn description(&self) -> &'static str {
        "Show a document on the in-app reading pane."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "The file's path; omit it for the document open in the reading pane"
                },
                "query": {"type": "string", "description": "Optional passage to locate"}
            }
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Document
    }

    /// Showing a file on this app's own pane starts no program and reaches no
    /// further than the workspace rules already allow, so there is no window to
    /// consent to.
    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let path = resolve_target(ctx, &args)?;
        let display = sandbox::display_path(&ctx.workspace, &path);
        let query = arg_str(&args, "query");
        let (anchor, anchor_name, quote, note) = match documents::extract(&path) {
            Ok(extracted) => match query
                .as_deref()
                .and_then(|query| documents::find_passage(&extracted.units, &extracted.anchor_name, query))
            {
                Some(passage) => (
                    passage.anchor,
                    passage.anchor_name,
                    passage.quote,
                    String::new(),
                ),
                None => (
                    extracted.units.first().and_then(|unit| unit.anchor),
                    extracted.anchor_name,
                    extracted
                        .units
                        .first()
                        .map(|unit| jynuu_core::json::clip(&unit.text, 600))
                        .unwrap_or_default(),
                    " (opened at the start; no passage matched)".to_string(),
                ),
            },
            Err(error) => (
                None,
                String::new(),
                String::new(),
                format!(" (text layer unavailable: {error})"),
            ),
        };
        Ok(ToolOutput {
            summary: format!("Opened {display}{note}"),
            content: quote.clone(),
            full: None,
            read_range: None,
            document: Some(DocumentRef {
                path: display,
                anchor,
                anchor_name,
                quote,
            }),
            changed: None,
        })
    }
}

// ---------------------------------------------------------------------------
// find_file
// ---------------------------------------------------------------------------

pub struct FindFile;

#[async_trait]
impl Tool for FindFile {
    fn name(&self) -> &'static str {
        "find_file"
    }

    fn description(&self) -> &'static str {
        "Match a described file against the workspace's file names."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "description": {"type": "string"},
                "path": {"type": "string", "description": "Folder to search, default ."}
            },
            "required": ["description"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Read
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let description = required(&args, "description", self.name())?;
        let root = sandbox::resolve_workspace(&ctx.workspace, &arg_string(&args, "path", "."))?;
        let mut names: Vec<String> = walkdir::WalkDir::new(&root)
            .max_depth(8)
            .into_iter()
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.file_type().is_file())
            .map(|entry| sandbox::display_path(&ctx.workspace, entry.path()))
            .take(800)
            .collect();
        names.sort();
        if names.is_empty() {
            return Ok(ToolOutput::text("No files in this folder", String::new()));
        }

        // With no model, refuse rather than degrade into the word matching this
        // tool exists to improve on.
        let Some(model) = ctx.model.clone() else {
            return Err(ToolError::Message(
                "find_file needs the loaded model to compare a description with file names; \
                 no model is attached to this run."
                    .to_string(),
            ));
        };

        let listing = names
            .iter()
            .enumerate()
            .map(|(index, name)| format!("{}. {name}", index + 1))
            .collect::<Vec<_>>()
            .join("\n");
        let budget = jynuu_llm::budget_for(
            jynuu_llm::Purpose::Chat,
            ctx.reasoning_effort,
            jynuu_core::config::MAX_TOKENS,
        );
        let request = budget.apply(jynuu_llm::ChatRequest::new(
            jynuu_llm::Purpose::Chat,
            vec![
                jynuu_llm::ChatMessage::system(
                    "You match a user's description of a file to one of the file names you are \
                     shown. Reply with the exact name from the list and nothing else. If two \
                     files fit equally, reply with both names on separate lines. If none fit, \
                     reply exactly: NO MATCH",
                ),
                jynuu_llm::ChatMessage::user(format!(
                    "Description: {description}\n\nFiles:\n{listing}"
                )),
            ],
        ));
        let reply = model
            .chat(request)
            .await
            .map_err(|error| ToolError::Message(error.to_string()))?;
        let answer = jynuu_core::token_cleaner::clean("qwen4exp", &reply.text);

        // Resolve the reply back against the names that exist. An invented name
        // is no match, never a guess.
        let matched: Vec<&String> = names
            .iter()
            .filter(|name| {
                answer
                    .lines()
                    .any(|line| line.trim().trim_matches('"').eq_ignore_ascii_case(name.trim_start_matches("./")))
            })
            .collect();
        if matched.is_empty() {
            return Ok(ToolOutput::text(
                format!("No file matches \"{description}\""),
                String::new(),
            ));
        }
        if matched.len() > 1 {
            return Ok(ToolOutput::text(
                format!(
                    "{} files fit \"{description}\" equally; say which one",
                    matched.len()
                ),
                matched
                    .iter()
                    .map(|name| name.to_string())
                    .collect::<Vec<_>>()
                    .join("\n"),
            ));
        }
        let chosen = matched[0];
        Ok(ToolOutput::text(
            format!("Matched {chosen} to \"{description}\""),
            chosen.clone(),
        ))
    }
}

// ---------------------------------------------------------------------------
// Undo path and small conveniences
// ---------------------------------------------------------------------------

pub struct RestoreFile;

#[async_trait]
impl Tool for RestoreFile {
    fn name(&self) -> &'static str {
        "restore_file"
    }

    fn description(&self) -> &'static str {
        "Restore a file from its most recent backup."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Write
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let raw = required(&args, "path", self.name())?;
        let path = sandbox::resolve_workspace(&ctx.workspace, &raw)?;
        let backup = sandbox::newest_backup(&ctx.workspace, &path).ok_or_else(|| {
            ToolError::Message(format!("no backup for {raw}; nothing to restore"))
        })?;
        std::fs::copy(&backup, &path)
            .map_err(|error| ToolError::Message(format!("could not restore: {error}")))?;
        Ok(ToolOutput::text(
            format!("Restored {raw} from {}", backup.file_name().unwrap_or_default().to_string_lossy()),
            String::new(),
        ))
    }
}

pub struct ListBackups;

#[async_trait]
impl Tool for ListBackups {
    fn name(&self) -> &'static str {
        "list_backups"
    }

    fn description(&self) -> &'static str {
        "List the backups kept for a file."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Read
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let raw = required(&args, "path", self.name())?;
        let path = sandbox::resolve_workspace(&ctx.workspace, &raw)?;
        let backups = sandbox::list_backups(&ctx.workspace, &path);
        if backups.is_empty() {
            return Ok(ToolOutput::text(format!("No backups for {raw}"), String::new()));
        }
        let lines = backups
            .iter()
            .map(|backup| backup.file_name().unwrap_or_default().to_string_lossy().to_string())
            .collect::<Vec<_>>()
            .join("\n");
        Ok(ToolOutput::text(
            format!("{} backups for {raw}", backups.len()),
            lines,
        ))
    }
}

pub struct SaveACopy;

#[async_trait]
impl Tool for SaveACopy {
    fn name(&self) -> &'static str {
        "save_a_copy"
    }

    fn description(&self) -> &'static str {
        "Save a copy of a file beside it."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "suffix": {"type": "string", "description": "Added before the extension, default -copy"}
            },
            "required": ["path"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Write
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let raw = required(&args, "path", self.name())?;
        let path = sandbox::resolve_workspace(&ctx.workspace, &raw)?;
        if !path.is_file() {
            return Err(ToolError::Message(format!("file not found: {raw}")));
        }
        let suffix = arg_string(&args, "suffix", "-copy");
        let stem = path
            .file_stem()
            .map(|stem| stem.to_string_lossy().to_string())
            .unwrap_or_else(|| "file".to_string());
        let extension = path
            .extension()
            .map(|ext| format!(".{}", ext.to_string_lossy()))
            .unwrap_or_default();
        let mut target = path.with_file_name(format!("{stem}{suffix}{extension}"));
        let mut counter = 2;
        while target.exists() {
            target = path.with_file_name(format!("{stem}{suffix}-{counter}{extension}"));
            counter += 1;
        }
        std::fs::copy(&path, &target)
            .map_err(|error| ToolError::Message(format!("could not copy: {error}")))?;
        Ok(ToolOutput::text(
            format!("Saved a copy at {}", sandbox::display_path(&ctx.workspace, &target)),
            String::new(),
        ))
    }
}

pub struct RevealFile;

#[async_trait]
impl Tool for RevealFile {
    fn name(&self) -> &'static str {
        "reveal_file"
    }

    fn description(&self) -> &'static str {
        "Reveal a file in the system file manager."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Document
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let raw = required(&args, "path", self.name())?;
        let path = sandbox::resolve_document(&ctx.workspace, &ctx.handed_over, &raw)?;
        if !path.exists() {
            return Err(ToolError::Message(format!("file not found: {raw}")));
        }
        let result = if cfg!(windows) {
            std::process::Command::new("explorer")
                .arg("/select,")
                .arg(&path)
                .spawn()
        } else if cfg!(target_os = "macos") {
            std::process::Command::new("open").arg("-R").arg(&path).spawn()
        } else {
            std::process::Command::new("xdg-open")
                .arg(path.parent().unwrap_or(Path::new(".")))
                .spawn()
        };
        result.map_err(|error| ToolError::Message(format!("could not reveal: {error}")))?;
        Ok(ToolOutput::text(
            format!("Revealed {raw} in the file manager"),
            String::new(),
        ))
    }
}

/// The read tools, which cannot be switched off in a fresh workspace.
pub fn default_tools() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(ReadFile),
        Box::new(ListDirectory),
        Box::new(SearchFiles),
        Box::new(Glob),
        Box::new(FindInDocument),
        Box::new(FindFile),
        Box::new(OpenDocument),
    ]
}

/// The tools that act, on by default in a fresh workspace and switchable off.
pub fn acting_tools() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(WriteFile),
        Box::new(EditFile),
        Box::new(AppendLine),
        Box::new(MoveFile),
        Box::new(RestoreFile),
        Box::new(ListBackups),
        Box::new(SaveACopy),
        Box::new(RevealFile),
    ]
}

/// A few numbered lines around the closest match for an `old_string` that was
/// not found, so the next edit can copy the exact text instead of guessing.
pub(crate) fn nearest_lines(before: &str, old: &str) -> String {
    let first = old
        .lines()
        .find(|line| !line.trim().is_empty())
        .unwrap_or("")
        .trim();
    if first.is_empty() {
        return String::new();
    }
    let lines: Vec<&str> = before.lines().collect();
    let mut best = (0usize, 0usize);
    for (index, line) in lines.iter().enumerate() {
        let text = line.trim();
        let common = text
            .chars()
            .zip(first.chars())
            .take_while(|(a, b)| a == b)
            .count();
        let contains = if text.contains(first) || (first.contains(text) && text.len() > 6) {
            first.len().max(text.len())
        } else {
            0
        };
        let score = common.max(contains);
        if score > best.0 {
            best = (score, index);
        }
    }
    if best.0 < 4 {
        return String::new();
    }
    let start = best.1.saturating_sub(2);
    let end = (best.1 + 3).min(lines.len());
    lines[start..end]
        .iter()
        .enumerate()
        .map(|(offset, line)| format!("{:>4}  {}", start + offset + 1, line))
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::ReadRange;
    use jynuu_core::config::ReasoningEffort;
    use tokio_util::sync::CancellationToken;

    fn context(focused: Option<std::path::PathBuf>) -> (ToolContext, std::path::PathBuf) {
        let root = std::env::temp_dir().join(format!("jynuu-files-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(
            root.join("notes.txt"),
            "Alpha\nThe shipping plan ships in May.\n",
        )
        .unwrap();
        (
            ToolContext {
                workspace: root.clone(),
                handed_over: Vec::new(),
                focused_document: focused,
                model: None,
                reasoning_effort: ReasoningEffort::default(),
                background: crate::background::BackgroundCommands::new(),
                session_id: None,
                cancel: CancellationToken::new(),
                transport: None,
            },
            root,
        )
    }

    fn block() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
    }

    #[test]
    fn an_approval_preview_never_reads_outside_the_workspace() {
        let (_ctx, root) = context(None);
        let outside = std::env::temp_dir().join(format!(
            "jynuu-outside-{}.txt",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(&outside, "secret\n").unwrap();
        let raw = outside.to_string_lossy().to_string();

        let write = json!({"path": raw, "content": "leaked\n"});
        assert!(
            WriteFile.approval_preview(&root, &write).is_none(),
            "write_file must not diff a file outside the workspace"
        );
        let edit = json!({"path": raw, "old_string": "secret", "new_string": "leaked"});
        assert!(
            EditFile.approval_preview(&root, &edit).is_none(),
            "edit_file must not diff a file outside the workspace"
        );

        let _ = std::fs::remove_file(&outside);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_approval_preview_inside_the_workspace_shows_the_change() {
        let (_ctx, root) = context(None);
        let args = json!({"path": "notes.txt", "content": "Alpha\nchanged\n"});
        let preview = WriteFile
            .approval_preview(&root, &args)
            .expect("a change inside the workspace has a diff");
        assert!(preview.diff.contains("changed"), "{}", preview.diff);
        assert!(
            !preview.diff.contains(&root.to_string_lossy().to_string()),
            "the card names the file relatively, not by its absolute path"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn find_in_document_uses_the_open_document_when_no_path_is_given() {
        let (ctx, root) = context(None);
        let mut ctx = ctx;
        ctx.focused_document = Some(root.join("notes.txt"));
        block().block_on(async {
            let output = FindInDocument
                .execute(&ctx, json!({"query": "shipping"}))
                .await
                .unwrap();
            assert!(output.summary.contains("notes.txt"), "{}", output.summary);
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn without_a_path_or_an_open_document_the_tool_says_so() {
        let (ctx, root) = context(None);
        block().block_on(async {
            let error = FindInDocument
                .execute(&ctx, json!({"query": "shipping"}))
                .await
                .unwrap_err();
            assert!(
                error.to_string().contains("no document is open"),
                "{error}"
            );
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn open_document_without_a_path_opens_the_focused_file() {
        let (ctx, root) = context(None);
        let mut ctx = ctx;
        ctx.focused_document = Some(root.join("notes.txt"));
        block().block_on(async {
            let output = OpenDocument.execute(&ctx, json!({})).await.unwrap();
            assert!(output.summary.contains("notes.txt"), "{}", output.summary);
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A hit with no context is a line number and a fragment. For code that is
    /// not enough to know what the match is inside of, which is the reason
    /// `context_lines` exists.
    #[test]
    fn search_files_shows_the_lines_around_a_match_when_asked() {
        let (ctx, root) = context(None);
        std::fs::write(
            root.join("code.rs"),
            "fn before() {}\n\nfn target() {\n    body();\n}\n\nfn after() {}\n",
        )
        .unwrap();
        block().block_on(async {
            let plain = SearchFiles
                .execute(&ctx, json!({"pattern": "target", "path": "."}))
                .await
                .unwrap();
            assert!(plain.content.contains("code.rs:3:"), "{}", plain.content);
            assert!(!plain.content.contains("before"), "{}", plain.content);

            let with_context = SearchFiles
                .execute(&ctx, json!({"pattern": "target", "path": ".", "context_lines": 1}))
                .await
                .unwrap();
            let body = with_context.content;
            // The line before, the match (marked), and the line after.
            assert!(body.contains("  2: "), "{body}");
            assert!(body.contains("> 3: fn target() {"), "{body}");
            assert!(body.contains("  4:     body();"), "{body}");
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Context is capped, so one search cannot turn into a file dump.
    #[test]
    fn search_context_is_capped_at_ten_lines() {
        let (ctx, root) = context(None);
        let text: String = (1..=40).map(|line| format!("line {line}\n")).collect();
        std::fs::write(root.join("long.txt"), text).unwrap();
        block().block_on(async {
            let output = SearchFiles
                .execute(
                    &ctx,
                    json!({"pattern": "line 20", "path": ".", "context_lines": 500}),
                )
                .await
                .unwrap();
            assert!(
                !output.content.contains("line 9\n") && !output.content.contains("line 9"),
                "ten lines of context must not reach line 9: {}",
                output.content
            );
            assert!(output.content.contains("line 10"), "{}", output.content);
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A fan-out step runs once per file, and a retry, a replay or a second
    /// message must not put the line there twice. The check is the file's own
    /// last line, which is what makes it idempotent without extra state.
    #[test]
    fn appending_the_same_line_twice_leaves_one_copy() {
        let (ctx, root) = context(None);
        block().block_on(async {
            let first = AppendLine
                .execute(&ctx, json!({"path": "notes.txt", "line": "reviewed"}))
                .await
                .expect("the first append lands");
            assert!(first.summary.contains("Appended"), "{}", first.summary);

            let second = AppendLine
                .execute(&ctx, json!({"path": "notes.txt", "line": "reviewed"}))
                .await
                .expect("the second append is a no-op, not an error");
            assert!(second.summary.contains("already"), "{}", second.summary);
            assert!(second.changed.is_none(), "a no-op must not report a change");

            let text = std::fs::read_to_string(root.join("notes.txt")).unwrap();
            assert_eq!(text.matches("reviewed").count(), 1, "{text:?}");
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The write is checked by reading the file back, not by trusting the
    /// write. A file with no trailing newline still gets the line as its own
    /// last line rather than glued to the previous one.
    #[test]
    fn the_line_becomes_the_last_line_of_a_file_with_no_newline() {
        let (ctx, root) = context(None);
        std::fs::write(root.join("tight.txt"), "last body line").unwrap();
        block().block_on(async {
            AppendLine
                .execute(&ctx, json!({"path": "tight.txt", "line": "reviewed"}))
                .await
                .expect("the append lands");
            let text = std::fs::read_to_string(root.join("tight.txt")).unwrap();
            assert_eq!(text, "last body line\nreviewed\n");
            assert_eq!(last_line(&text), Some("reviewed"));
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    /// One line means one line. A multi-line append is an edit, and `edit_file`
    /// is where the reader can see the replacement.
    #[test]
    fn a_literal_with_a_newline_is_refused() {
        let (ctx, root) = context(None);
        block().block_on(async {
            let error = AppendLine
                .execute(&ctx, json!({"path": "notes.txt", "line": "one\ntwo"}))
                .await
                .expect_err("a two-line append is not a line");
            assert!(error.to_string().contains("one line"), "{error}");
            let text = std::fs::read_to_string(root.join("notes.txt")).unwrap();
            assert_eq!(text, "Alpha\nThe shipping plan ships in May.\n");
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The change row a reader sees names the file and the line, and the
    /// preview a card would show is the diff that was applied.
    #[test]
    fn the_preview_is_the_line_that_was_added() {
        let (ctx, root) = context(None);
        let preview = AppendLine
            .approval_preview(&root, &json!({"path": "notes.txt", "line": "reviewed"}))
            .expect("a preview for an existing file");
        assert_eq!(preview.added, 1);
        assert_eq!(preview.removed, 0);
        assert!(preview.diff.contains("+reviewed"), "{}", preview.diff);
        let _ = ctx;
        let _ = std::fs::remove_dir_all(&root);
    }

    /// An `old_string` that does not match used to return only "not found", so
    /// the next edit guessed again. The failure now carries the nearest lines
    /// numbered, so the next call can copy the exact text.
    #[test]
    fn a_missing_old_string_returns_the_nearest_lines() {
        let (ctx, root) = context(None);
        let body: String = (1..=30)
            .map(|n| {
                if n == 15 {
                    "    def test_data_survives_a_restart(self):\n".to_string()
                } else {
                    format!("line {n}\n")
                }
            })
            .collect();
        std::fs::write(root.join("tests.py"), &body).unwrap();
        block().block_on(async {
            let error = EditFile
                .execute(
                    &ctx,
                    json!({
                        "path": "tests.py",
                        "old_string": "    def test_data_survives_a_new_service(self):",
                        "new_string": "    def test_data_survives_a_restart(self):"
                    }),
                )
                .await
                .expect_err("the old string is not in the file");
            let message = error.to_string();
            assert!(message.contains("Nearest lines in the file:"), "{message}");
            assert!(message.contains("15  "), "{message}");
            assert!(message.contains("test_data_survives_a_restart"), "{message}");
            // The nearest window is around line 15, not the whole file.
            assert!(!message.contains("line 30"), "{message}");
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_edit_that_only_differs_by_indentation_lands() {
        let (ctx, root) = context(None);
        std::fs::write(
            root.join("src.rs"),
            "fn a() {\n    let x = 1;\n    let y = 2;\n}\n",
        )
        .unwrap();
        block().block_on(async {
            let output = EditFile
                .execute(
                    &ctx,
                    json!({
                        "path": "src.rs",
                        "old_string": "  let x = 1;\n  let y = 2;",
                        "new_string": "    let x = 10;\n    let y = 20;"
                    }),
                )
                .await
                .expect("an edit that only differs by indentation lands");
            assert!(output.summary.contains("matched line-trimmed"), "{}", output.summary);
            assert_eq!(
                std::fs::read_to_string(root.join("src.rs")).unwrap(),
                "fn a() {\n    let x = 10;\n    let y = 20;\n}\n"
            );
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_crlf_file_is_edited_by_an_lf_old_string() {
        let (ctx, root) = context(None);
        std::fs::write(root.join("win.txt"), "line one\r\nline two\r\nline three\r\n").unwrap();
        block().block_on(async {
            EditFile
                .execute(
                    &ctx,
                    json!({
                        "path": "win.txt",
                        "old_string": "line one\nline two",
                        "new_string": "line one\nline 2"
                    }),
                )
                .await
                .expect("an LF old_string edits a CRLF file");
            let text = std::fs::read_to_string(root.join("win.txt")).unwrap();
            assert_eq!(text, "line one\r\nline 2\r\nline three\r\n");
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_identical_old_and_new_string_writes_nothing() {
        let (ctx, root) = context(None);
        let before = std::fs::read_to_string(root.join("notes.txt")).unwrap();
        block().block_on(async {
            let error = EditFile
                .execute(
                    &ctx,
                    json!({"path": "notes.txt", "old_string": "Alpha", "new_string": "Alpha"}),
                )
                .await
                .expect_err("an edit to the same text is refused");
            assert!(error.to_string().contains("same"), "{error}");
        });
        assert_eq!(std::fs::read_to_string(root.join("notes.txt")).unwrap(), before);
        assert!(sandbox::list_backups(&root, &root.join("notes.txt")).is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_empty_old_string_is_refused_even_with_replace_all() {
        let (ctx, root) = context(None);
        block().block_on(async {
            let error = EditFile
                .execute(
                    &ctx,
                    json!({
                        "path": "notes.txt",
                        "old_string": "",
                        "new_string": "x",
                        "replace_all": true
                    }),
                )
                .await
                .expect_err("an empty old_string is refused");
            assert!(error.to_string().contains("empty"), "{error}");
        });
        assert_eq!(
            std::fs::read_to_string(root.join("notes.txt")).unwrap(),
            "Alpha\nThe shipping plan ships in May.\n"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_preview_matches_the_edit_that_runs() {
        let (ctx, root) = context(None);
        std::fs::write(
            root.join("src.rs"),
            "fn a() {\n    let x = 1;\n    let y = 2;\n}\n",
        )
        .unwrap();
        let args = json!({
            "path": "src.rs",
            "old_string": "  let x = 1;\n  let y = 2;",
            "new_string": "    let x = 2;\n    let y = 3;"
        });
        let preview = EditFile
            .approval_preview(&root, &args)
            .expect("a tolerant match has a preview");
        assert!(preview.diff.contains("-    let x = 1;"), "{}", preview.diff);
        assert!(preview.diff.contains("+    let x = 2;"), "{}", preview.diff);
        block().block_on(async {
            EditFile.execute(&ctx, args).await.expect("the edit lands");
        });
        assert_eq!(
            std::fs::read_to_string(root.join("src.rs")).unwrap(),
            "fn a() {\n    let x = 2;\n    let y = 3;\n}\n"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A read page shows numbered lines (`"   2      return a + 1"`). A model
    /// that copies the numbers into `old_string` still edits the file.
    #[test]
    fn an_edit_copied_from_a_numbered_page_lands() {
        let (ctx, root) = context(None);
        std::fs::write(
            root.join("app.py"),
            "def total(a):\n    return a + 1\n",
        )
        .unwrap();
        block().block_on(async {
            let output = EditFile
                .execute(
                    &ctx,
                    json!({
                        "path": "app.py",
                        "old_string": "   1  def total(a):\n   2      return a + 1",
                        "new_string": "   1  def total(a):\n   2      return a + 2"
                    }),
                )
                .await
                .expect("numbered old_string still edits the file");
            assert!(
                output.summary.contains("line-number-stripped"),
                "{}",
                output.summary
            );
        });
        assert_eq!(
            std::fs::read_to_string(root.join("app.py")).unwrap(),
            "def total(a):\n    return a + 2\n"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A read returns a whole page (up to `READ_PAGE_LINES` lines or
    /// `READ_PAGE_CHARS` characters) and reports the range it actually showed,
    /// so the ledger records the page and not the requested end of the file.
    #[test]
    fn read_file_pages_by_lines_and_reports_the_actual_range() {
        let (ctx, root) = context(None);
        let text: String = (1..=2050).map(|n| format!("line {n}\n")).collect();
        std::fs::write(root.join("big.txt"), text).unwrap();
        block().block_on(async {
            let first = ReadFile
                .execute(&ctx, json!({"path": "big.txt"}))
                .await
                .unwrap();
            assert!(
                first
                    .summary
                    .contains("Read big.txt lines 1-2000 of 2050; continue at start_line=2001"),
                "{}",
                first.summary
            );
            assert_eq!(
                first.read_range,
                Some(ReadRange { first: 1, last: 2000, total: 2050 })
            );

            let second = ReadFile
                .execute(&ctx, json!({"path": "big.txt", "start_line": 2001}))
                .await
                .unwrap();
            assert!(
                second.summary.contains("Read big.txt lines 2001-2050 of 2050"),
                "{}",
                second.summary
            );
            assert!(!second.summary.contains("continue"), "{}", second.summary);
            assert!(second.content.contains("2050  line 2050"), "{}", second.content);
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn read_file_pages_by_characters_as_well_as_lines() {
        let (ctx, root) = context(None);
        let text: String = (1..=800)
            .map(|n| format!("row {n:04} padding padding padding padding padding padding\n"))
            .collect();
        std::fs::write(root.join("wide.txt"), text).unwrap();
        block().block_on(async {
            let page = ReadFile
                .execute(&ctx, json!({"path": "wide.txt"}))
                .await
                .unwrap();
            assert!(
                page.content.chars().count() <= jynuu_core::config::READ_PAGE_CHARS,
                "the page stays inside its character cap: {}",
                page.content.chars().count()
            );
            let range = page.read_range.expect("a paged read names its range");
            assert!(range.last < range.total, "the page did not swallow the file");
            assert!(
                page.summary
                    .contains(&format!("; continue at start_line={}", range.last + 1)),
                "{}",
                page.summary
            );
        });
        let _ = std::fs::remove_dir_all(&root);
    }
}
