//! Port of OpenCode `tool/plugin/edit.ts`.
//!
//! Exact-edit leaf: `oldString` must match once unless `replaceAll` is true.
//! Matching runs against the LF view Read shows the model, then maps offsets
//! back to the source so CRLF and mixed line endings neither block matches nor
//! leak into untouched regions. If there is no exact match the edit retries
//! while ignoring typographic quote, dash and space variants, then trailing
//! whitespace on each line. A miss returns the closest lines when reading the
//! file is allowed.

use super::support::permission::edit_preview;
use super::support::text::{count_before, has_bare_lf, line_ending};
use super::write::{
    lock_file, read_editable_text, resolve_target, write_text_preserving_bom, DecodedText,
};
use crate::tools::{arg_str, Tool, ToolCategory, ToolContext, ToolError, ToolOutput, ToolResult};
use async_trait::async_trait;
use jynuu_protocol::DiffPreview;
use serde_json::{json, Value};
use std::path::Path;

const HINT_LINES: usize = 12;
const HINT_LINE_LENGTH: usize = 200;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Match {
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditError {
    Identical,
    EmptyOld,
    NotFound { hint: Option<String> },
    Multiple { count: usize },
    Unchanged { endings_only: bool },
}

impl EditError {
    /// The model-facing message, with the input path the way the tool spells it.
    pub fn message(&self, input_path: &str) -> String {
        match self {
            Self::Identical => "No changes to apply: oldString and newString are identical.".to_string(),
            Self::EmptyOld => "oldString must not be empty. Use write to create or overwrite a file.".to_string(),
            Self::NotFound { hint } => format!(
                "Could not find oldString in {input_path}. It must match exactly, including whitespace and indentation.{}",
                hint.as_ref().map(|hint| format!("\n\n{hint}")).unwrap_or_default()
            ),
            Self::Multiple { count } => format!(
                "Found {count} matches for oldString, but expected exactly one. Add more surrounding context to make oldString unique, or set replaceAll to true to replace every occurrence."
            ),
            Self::Unchanged { endings_only } => {
                if *endings_only {
                    format!("No changes to apply: {input_path} already has those line endings.")
                } else {
                    format!(
                        "No changes to apply: the edit leaves {input_path} unchanged. Line endings follow the file; to change them, write \\r explicitly in oldString or newString."
                    )
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Matching helpers
// ---------------------------------------------------------------------------

/// `normalizeForMatch`: look-alike quotes, dashes and spaces become ASCII.
pub fn normalize_for_match(value: &str) -> String {
    value
        .chars()
        .map(|c| match c {
            '\u{2018}' | '\u{2019}' | '\u{201a}' | '\u{201b}' => '\'',
            '\u{201c}' | '\u{201d}' | '\u{201e}' | '\u{201f}' => '"',
            '\u{2010}' | '\u{2011}' | '\u{2012}' | '\u{2013}' | '\u{2014}' | '\u{2015}' | '\u{2212}' => '-',
            '\u{00a0}' | '\u{2002}'..='\u{200a}' | '\u{202f}' | '\u{205f}' | '\u{3000}' => ' ',
            other => other,
        })
        .collect()
}

fn char_offsets(text: &str) -> (Vec<char>, Vec<usize>) {
    let mut chars = Vec::new();
    let mut offsets = Vec::new();
    for (index, ch) in text.char_indices() {
        chars.push(ch);
        offsets.push(index);
    }
    offsets.push(text.len());
    (chars, offsets)
}

/// `findOccurrences`: non-overlapping exact occurrences, byte offsets.
pub fn find_occurrences(content: &str, search: &str) -> Vec<Match> {
    let mut result = Vec::new();
    if search.is_empty() {
        return result;
    }
    let mut offset = 0;
    while let Some(found) = content[offset..].find(search) {
        let start = offset + found;
        let end = start + search.len();
        result.push(Match { start, end });
        offset = end;
    }
    result
}

/// `findOccurrences(normalizeForMatch(content), normalizeForMatch(search))`
/// mapped back to byte offsets of `content`; normalization is one character
/// per character so offsets stay exact.
fn find_normalized_occurrences(content: &str, search: &str) -> Vec<Match> {
    let (content_chars, content_offsets) = char_offsets(content);
    let (search_chars, _) = char_offsets(search);
    let normalized_content: Vec<char> = content_chars
        .iter()
        .map(|c| normalize_for_match(&c.to_string()).chars().next().unwrap_or(*c))
        .collect();
    let normalized_search: Vec<char> = search_chars
        .iter()
        .map(|c| normalize_for_match(&c.to_string()).chars().next().unwrap_or(*c))
        .collect();
    let mut result = Vec::new();
    if normalized_search.is_empty() {
        return result;
    }
    let mut index = 0;
    while index + normalized_search.len() <= normalized_content.len() {
        if normalized_content[index..index + normalized_search.len()] == normalized_search[..] {
            result.push(Match {
                start: content_offsets[index],
                end: content_offsets[index + normalized_search.len()],
            });
            index += normalized_search.len();
        } else {
            index += 1;
        }
    }
    result
}

struct SourceLine<'a> {
    start: usize,
    end: usize,
    text: &'a str,
    content_end: usize,
    newline: bool,
}

fn source_lines(content: &str) -> Vec<SourceLine<'_>> {
    let mut lines = Vec::new();
    let mut position = 0usize;
    while position < content.len() {
        let newline_at = content[position..].find('\n').map(|index| position + index);
        let (end, newline) = match newline_at {
            Some(index) => (index + 1, true),
            None => (content.len(), false),
        };
        let raw = &content[position..end];
        let text = if newline { &raw[..raw.len() - 1] } else { raw };
        let content_end = position + text.len() - usize::from(text.ends_with('\r'));
        lines.push(SourceLine { start: position, end, text, content_end, newline });
        position = end;
    }
    lines
}

/// `findLineOccurrences`: match whole lines ignoring trailing whitespace and
/// look-alike characters.
pub fn find_line_occurrences(content: &str, search: &str) -> Vec<Match> {
    let trailing_newline = search.ends_with('\n');
    let mut expected: Vec<&str> = search.split('\n').collect();
    if trailing_newline {
        expected.pop();
    }
    let lines = source_lines(content);
    let mut candidates: Vec<Match> = Vec::new();
    for index in 0..lines.len() {
        if index + expected.len() > lines.len() {
            continue;
        }
        let actual = &lines[index..index + expected.len()];
        let all_match = actual.iter().zip(expected.iter()).all(|(item, want)| {
            normalize_for_match(item.text.trim_end()) == normalize_for_match(want.trim_end())
        });
        if !all_match {
            continue;
        }
        let last = actual.last().expect("expected is non-empty");
        if trailing_newline && !last.newline {
            continue;
        }
        let start = lines[index].start;
        let end = if trailing_newline { last.end } else { last.content_end };
        candidates.push(Match { start, end });
    }
    let mut result: Vec<Match> = Vec::new();
    for candidate in candidates {
        if result
            .iter()
            .any(|existing| existing.end > candidate.start && existing.start < candidate.end)
        {
            continue;
        }
        result.push(candidate);
    }
    result
}

/// `withRegionEndings`: join the replacement's lines with line endings taken
/// from the matched source region.
pub fn with_region_endings(region: &str, replacement: &str, fallback: &str) -> String {
    if !replacement.contains('\n') {
        return replacement.to_string();
    }
    if !region.contains('\n') {
        return if fallback == "\n" {
            replacement.to_string()
        } else {
            replacement.replace('\n', fallback)
        };
    }
    if fallback == "\n" && !region.contains("\r\n") {
        return replacement.to_string();
    }
    if fallback == "\r\n" && !has_bare_lf(region) {
        return replacement.replace('\n', "\r\n");
    }
    // split(/\r?\n/) and matchAll(/\r?\n/g)
    let mut before: Vec<String> = Vec::new();
    let mut endings: Vec<String> = Vec::new();
    let mut start = 0usize;
    let bytes = region.as_bytes();
    let mut index = 0usize;
    while index < bytes.len() {
        if bytes[index] == b'\n' {
            let line_start = if index > start && bytes[index - 1] == b'\r' { index - 1 } else { index };
            before.push(region[start..line_start].to_string());
            endings.push(region[line_start..=index].to_string());
            start = index + 1;
        }
        index += 1;
    }
    before.push(region[start..].to_string());
    let after: Vec<&str> = replacement.split('\n').collect();
    let key = |line: &str| normalize_for_match(line.trim_end());
    let before_keys: Vec<String> = before.iter().map(|line| key(line)).collect();
    let after_keys: Vec<String> = after.iter().map(|line| key(line)).collect();
    let source = align_lines(&before_keys, &after_keys);
    let mut out = String::new();
    for (index, line) in after.iter().enumerate() {
        out.push_str(line);
        if index != after.len() - 1 {
            let ending = source[index]
                .and_then(|position| endings.get(position))
                .map(String::as_str)
                .unwrap_or(fallback);
            out.push_str(ending);
        }
    }
    out
}

/// `alignLines`: for each line of `after`, the index of the `before` line it
/// keeps (longest common subsequence) or the line it takes the place of.
pub fn align_lines(before: &[String], after: &[String]) -> Vec<Option<usize>> {
    let width = after.len() + 1;
    let mut table = vec![0u32; (before.len() + 1) * width];
    for i in (0..before.len()).rev() {
        for j in (0..after.len()).rev() {
            table[i * width + j] = if before[i] == after[j] {
                table[(i + 1) * width + j + 1] + 1
            } else {
                table[(i + 1) * width + j].max(table[i * width + j + 1])
            };
        }
    }
    let mut result: Vec<Option<usize>> = vec![None; after.len()];
    let mut gap_before: Vec<usize> = Vec::new();
    let mut gap_after: Vec<usize> = Vec::new();
    fn flush(result: &mut [Option<usize>], gap_before: &mut Vec<usize>, gap_after: &mut Vec<usize>) {
        for (k, j) in gap_after.iter().enumerate() {
            result[*j] = gap_before.get(k).copied();
        }
        gap_before.clear();
        gap_after.clear();
    }
    let mut i = 0usize;
    let mut j = 0usize;
    while i < before.len() && j < after.len() {
        if before[i] == after[j] {
            flush(&mut result, &mut gap_before, &mut gap_after);
            result[j] = Some(i);
            i += 1;
            j += 1;
            continue;
        }
        if table[(i + 1) * width + j] >= table[i * width + j + 1] {
            gap_before.push(i);
            i += 1;
        } else {
            gap_after.push(j);
            j += 1;
        }
    }
    while i < before.len() {
        gap_before.push(i);
        i += 1;
    }
    while j < after.len() {
        gap_after.push(j);
        j += 1;
    }
    flush(&mut result, &mut gap_before, &mut gap_after);
    result
}

struct MatchedView {
    matches: Vec<Match>,
    has_cr: bool,
    replacement: String,
    file_ending: String,
    removed: Vec<usize>,
}

impl MatchedView {
    fn replace(&self, source: &str, matched: &Match) -> String {
        if !self.has_cr {
            return self.replacement.clone();
        }
        let region = &source[matched.start..matched.end];
        with_region_endings(region, &self.replacement, &line_ending(region, &self.file_ending))
    }
}

/// `matchView`: match against the LF view, map offsets back to the source.
fn match_view(source: &str, old_string: &str, new_string: &str) -> MatchedView {
    let has_cr = source.contains('\r');
    let view = if has_cr { source.replace("\r\n", "\n") } else { source.to_string() };
    let search = old_string.replace("\r\n", "\n");
    let replacement = new_string.replace("\r\n", "\n");
    let exact = find_occurrences(&view, &search);
    let unicode = if exact.is_empty() {
        find_normalized_occurrences(&view, &search)
    } else {
        Vec::new()
    };
    let trailing = if exact.is_empty() && unicode.is_empty() {
        find_line_occurrences(&view, &search)
    } else {
        Vec::new()
    };
    let found = if !exact.is_empty() {
        exact
    } else if !unicode.is_empty() {
        unicode
    } else {
        trailing
    };
    if !has_cr {
        return MatchedView {
            matches: found,
            has_cr: false,
            replacement,
            file_ending: "\n".to_string(),
            removed: Vec::new(),
        };
    }
    let mut removed = Vec::new();
    let mut ordinal = 0usize;
    let bytes = source.as_bytes();
    for index in 0..bytes.len().saturating_sub(1) {
        if bytes[index] == b'\r' && bytes[index + 1] == b'\n' {
            removed.push(index - ordinal);
            ordinal += 1;
        }
    }
    let file_ending = line_ending(source, "\n");
    let matches = found
        .into_iter()
        .map(|matched| Match {
            start: matched.start + count_before(&removed, matched.start),
            end: matched.end + count_before(&removed, matched.end),
        })
        .collect();
    MatchedView { matches, has_cr: true, replacement, file_ending, removed }
}

// ---------------------------------------------------------------------------
// missHint
// ---------------------------------------------------------------------------

fn has_letter_or_number(text: &str) -> bool {
    text.chars().any(|c| c.is_alphanumeric())
}

/// `key` in missHint: normalized, whitespace collapsed, trimmed.
fn hint_key(line: &str) -> String {
    normalize_for_match(line)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// `missHint`: newString is already there, or the lines closest to oldString.
pub fn miss_hint(source: &str, old_string: &str, new_string: &str) -> Option<String> {
    let view = source.replace("\r\n", "\n");
    let replacement = new_string.replace("\r\n", "\n");
    if replacement.trim().chars().count() >= 20
        && normalize_for_match(&view).contains(&normalize_for_match(&replacement))
    {
        return Some("newString is already in the file, so this edit may already be applied.".to_string());
    }
    let lines: Vec<&str> = view.split('\n').collect();
    let search_text = old_string.replace("\r\n", "\n");
    let search: Vec<&str> = search_text.split('\n').collect();
    let mut positions: std::collections::HashMap<String, Vec<usize>> = std::collections::HashMap::new();
    for (index, line) in lines.iter().enumerate() {
        let value = hint_key(line);
        if !has_letter_or_number(&value) {
            continue;
        }
        positions.entry(value).or_default().push(index);
    }
    // Insertion-ordered votes, like JS Map: first line reaching a count wins ties.
    let mut votes: Vec<(i64, usize)> = Vec::new();
    let mut wanted = 0usize;
    for (offset, line) in search.iter().enumerate() {
        let value = hint_key(line);
        if !has_letter_or_number(&value) {
            continue;
        }
        wanted += 1;
        if let Some(found) = positions.get(&value) {
            for index in found {
                let start = *index as i64 - offset as i64;
                if let Some(vote) = votes.iter_mut().find(|(candidate, _)| *candidate == start) {
                    vote.1 += 1;
                } else {
                    votes.push((start, 1));
                }
            }
        }
    }
    let mut start = 0i64;
    let mut count = 0usize;
    for (candidate, tally) in &votes {
        if *tally > count {
            start = *candidate;
            count = *tally;
        }
    }
    if count == 0 || count * 2 < wanted {
        return None;
    }
    let mut matched: Vec<usize> = Vec::new();
    for (offset, line) in search.iter().enumerate() {
        let value = hint_key(line);
        let index = start + offset as i64;
        if !value.is_empty() && index >= 0 && (index as usize) < lines.len() && hint_key(lines[index as usize]) == value {
            matched.push(index as usize);
        }
    }
    let from = *matched.first()?;
    let to = (matched.last().copied().unwrap_or(from) + 1).min(from + HINT_LINES);
    let mut out = vec!["The closest lines in the file:".to_string()];
    for (index, line) in lines[from..to.min(lines.len())].iter().enumerate() {
        let number = from + index + 1;
        let rendered = if line.chars().count() > HINT_LINE_LENGTH {
            format!("{}…", line.chars().take(HINT_LINE_LENGTH).collect::<String>())
        } else {
            line.to_string()
        };
        out.push(format!("{number}: {rendered}"));
    }
    Some(out.join("\n"))
}

// ---------------------------------------------------------------------------
// Edit transaction
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EditResult {
    pub resource: String,
    pub replacements: usize,
    pub before: String,
    pub after: String,
}

fn apply_to_source(
    source: &str,
    old_string: &str,
    new_string: &str,
    replace_all: bool,
) -> Result<(String, usize, bool), EditError> {
    let endings_only = old_string.replace('\r', "") == new_string.replace('\r', "");
    let (matches, replacement_of) = if endings_only {
        let matches = find_occurrences(source, old_string);
        (matches, None)
    } else {
        let view = match_view(source, old_string, new_string);
        (view.matches.clone(), Some(view))
    };
    let replace = |matched: &Match| -> String {
        match &replacement_of {
            Some(view) => view.replace(source, matched),
            None => new_string.to_string(),
        }
    };
    let replacements = matches.len();
    if replacements == 0 {
        return Err(EditError::NotFound { hint: miss_hint(source, old_string, new_string) });
    }
    if replacements > 1 && !replace_all {
        return Err(EditError::Multiple { count: replacements });
    }
    let selected: Vec<&Match> = if replace_all { matches.iter().collect() } else { matches.iter().take(1).collect() };
    let mut replaced = String::new();
    let mut previous_end = 0usize;
    for matched in &selected {
        replaced.push_str(&source[previous_end..matched.start]);
        replaced.push_str(&replace(matched));
        previous_end = matched.end;
    }
    replaced.push_str(&source[previous_end..]);
    if replaced == source {
        return Err(EditError::Unchanged { endings_only });
    }
    Ok((replaced, replacements, endings_only))
}

/// Pure edit over text, used by the tool and its tests.
pub fn edit_text(
    source: &str,
    old_string: &str,
    new_string: &str,
    replace_all: bool,
) -> Result<(String, usize), EditError> {
    if old_string == new_string {
        return Err(EditError::Identical);
    }
    if old_string.is_empty() {
        return Err(EditError::EmptyOld);
    }
    let (replaced, replacements, _) = apply_to_source(source, old_string, new_string, replace_all)?;
    Ok((replaced, replacements))
}

/// Resolve, read, compute and commit one edit. Returns the diff preview too.
pub async fn edit_file(
    workspace: &Path,
    input_path: &str,
    old_string: &str,
    new_string: &str,
    replace_all: bool,
) -> Result<(EditResult, Option<DiffPreview>), String> {
    if old_string == new_string {
        return Err(EditError::Identical.message(input_path));
    }
    if old_string.is_empty() {
        return Err(EditError::EmptyOld.message(input_path));
    }
    let (target, resource) =
        resolve_target(workspace, input_path).map_err(|_| format!("Unable to edit {input_path}"))?;
    let _guard = lock_file(&target).await;
    if target.is_dir() {
        return Err(format!("Path is a directory, not a file: {input_path}"));
    }
    let original: DecodedText = match read_editable_text(&target) {
        Ok(text) => text,
        Err(super::write::MutationError::NotFound) => return Err(format!("File not found: {input_path}")),
        Err(super::write::MutationError::InvalidUtf8 { .. }) => {
            return Err(format!(
                "Unable to edit {input_path}: {}",
                super::write::INVALID_UTF8_MESSAGE
            ));
        }
        Err(_) => return Err(format!("Unable to edit {input_path}")),
    };
    let source = original.text;
    let (replaced, replacements, _) = match apply_to_source(&source, old_string, new_string, replace_all) {
        Ok(result) => result,
        Err(error) => return Err(error.message(input_path)),
    };
    let preview = if replacements == 1 || replace_all {
        Some(edit_preview(&resource, &source, &replaced, "modified"))
    } else {
        None
    };
    write_text_preserving_bom(&target, &resource, &replaced)
        .map_err(|_| format!("Unable to edit {input_path}"))?;
    Ok((
        EditResult { resource, replacements, before: source, after: replaced },
        preview,
    ))
}

// ---------------------------------------------------------------------------
// Tool
// ---------------------------------------------------------------------------

pub struct EditTool;

pub const DESCRIPTION: &str = "Edit the contents of a file by finding and replacing exact text. When editing text from Read output, preserve the exact indentation (tabs or spaces) and omit the line-number prefix, such as `1: `. Never include the prefix in oldString or newString. Write line breaks as \\n; the file's existing CRLF or LF line endings are matched and preserved. To change line endings themselves, make oldString and newString differ only in \\r; that edit applies to the exact bytes. If there is no exact match, the edit retries while ignoring typographic quote, dash, and space variants, then trailing whitespace on each line. The edit fails if oldString is not found. By default, oldString must identify a UNIQUE location. Multiple matches FAIL unless replaceAll is true. Add more surrounding context to disambiguate, or set replaceAll to true to replace every occurrence. Use replaceAll when the change should apply to every occurrence, such as renaming a variable.";

#[async_trait]
impl Tool for EditTool {
    fn name(&self) -> &'static str {
        "edit"
    }

    fn description(&self) -> &'static str {
        DESCRIPTION
    }

    fn drafted_parameter(&self) -> Option<&'static str> {
        // The replacement, not the whole file: `oldString` is short enough to
        // plan and has to match what the model actually read, while the text
        // that replaces it is the part that grows.
        Some("newString")
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File to edit"},
                "oldString": {"type": "string", "description": "Exact text to find and replace"},
                "newString": {"type": "string", "description": "Text to replace oldString with (must differ from oldString)"},
                "replaceAll": {"type": "boolean", "description": "Whether to replace every occurrence of oldString. When false, oldString must match exactly once. Defaults to false."}
            },
            "required": ["path", "oldString", "newString"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Write
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    fn approval_preview(&self, root: &Path, args: &Value) -> Option<DiffPreview> {
        let raw = arg_str(args, "path")?;
        let old_string = args.get("oldString").and_then(Value::as_str)?;
        let new_string = args.get("newString").and_then(Value::as_str)?;
        let replace_all = args.get("replaceAll").and_then(Value::as_bool).unwrap_or(false);
        if old_string == new_string || old_string.is_empty() {
            return None;
        }
        let (target, resource) = resolve_target(root, &raw).ok()?;
        if target.is_dir() {
            return None;
        }
        let source = read_editable_text(&target).ok()?.text;
        let (replaced, replacements, _) = apply_to_source(&source, old_string, new_string, replace_all).ok()?;
        if replacements == 0 || (replacements > 1 && !replace_all) {
            return None;
        }
        Some(edit_preview(&resource, &source, &replaced, "modified"))
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let input_path = arg_str(&args, "path")
            .ok_or_else(|| ToolError::Message("edit requires a non-empty `path` argument".to_string()))?;
        let old_string = args
            .get("oldString")
            .and_then(Value::as_str)
            .ok_or_else(|| ToolError::Message("edit requires an `oldString` argument".to_string()))?;
        let new_string = args
            .get("newString")
            .and_then(Value::as_str)
            .ok_or_else(|| ToolError::Message("edit requires a `newString` argument".to_string()))?;
        let replace_all = args.get("replaceAll").and_then(Value::as_bool).unwrap_or(false);
        let (result, preview) = edit_file(&ctx.workspace, &input_path, old_string, new_string, replace_all)
            .await
            .map_err(ToolError::Message)?;
        let message = format!(
            "Edited {} ({} replacement{})",
            result.resource,
            result.replacements,
            if result.replacements == 1 { "" } else { "s" }
        );
        let mut output = ToolOutput::text(message.clone(), message);
        if let Some(preview) = preview {
            output.changed = Some(crate::tools::ChangedFile {
                path: preview.path,
                added: preview.added,
                removed: preview.removed,
                diff: preview.diff,
            });
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn workspace(tag: &str) -> std::path::PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("opencode-edit-{tag}-{}-{id}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn context(workspace: std::path::PathBuf) -> ToolContext {
        ToolContext {
            workspace,
            handed_over: Vec::new(),
            focused_document: None,
            model: None,
            reasoning_effort: Default::default(),
            background: crate::background::BackgroundCommands::new(),
            session_id: None,
            cancel: tokio_util::sync::CancellationToken::new(),
            transport: None,
        }
    }

    #[test]
    fn identical_and_empty_old_strings_are_refused() {
        assert_eq!(edit_text("a", "x", "x", false), Err(EditError::Identical));
        assert_eq!(edit_text("a", "", "y", false), Err(EditError::EmptyOld));
    }

    #[test]
    fn a_unique_match_is_replaced() {
        let (after, count) = edit_text("hello world\n", "world", "rust", false).unwrap();
        assert_eq!(after, "hello rust\n");
        assert_eq!(count, 1);
    }

    #[test]
    fn multiple_matches_fail_unless_replace_all_is_set() {
        let source = "a b a b a";
        assert_eq!(edit_text(source, "a", "x", false), Err(EditError::Multiple { count: 3 }));
        let (after, count) = edit_text(source, "a", "x", true).unwrap();
        assert_eq!(after, "x b x b x");
        assert_eq!(count, 3);
    }

    #[test]
    fn typographic_variants_are_matched_when_exact_fails() {
        let source = "say \u{201c}hi\u{201d} \u{2013} done\n";
        let (after, _) = edit_text(source, "say \"hi\" - done", "bye", false).unwrap();
        assert_eq!(after, "bye\n");
    }

    #[test]
    fn trailing_whitespace_differences_match_by_line() {
        let source = "line one   \nline two\t\n";
        let (after, _) = edit_text(source, "line one\nline two", "x\ny", false).unwrap();
        assert_eq!(after, "x\ny\n");
    }

    #[test]
    fn crlf_file_matches_lf_old_string_and_keeps_its_endings() {
        let source = "a\r\nb\r\nc\r\n";
        let (after, _) = edit_text(source, "b\nc", "B\nC", false).unwrap();
        assert_eq!(after, "a\r\nB\r\nC\r\n");
    }

    #[test]
    fn mixed_endings_keep_unchanged_context_bytes() {
        let source = "one\r\ntwo\nthree\r\n";
        let (after, _) = edit_text(source, "two\nthree", "TWO\nTHREE", false).unwrap();
        assert_eq!(after, "one\r\nTWO\nTHREE\r\n");
    }

    #[test]
    fn endings_only_edit_changes_the_exact_bytes() {
        let source = "a\nb\n";
        let (after, _) = edit_text(source, "a\nb", "a\r\nb", false).unwrap();
        assert_eq!(after, "a\r\nb\n");
    }

    #[test]
    fn unchanged_result_is_refused_with_the_right_message() {
        // Matched by line ignoring trailing whitespace, so the replacement can
        // restore the exact bytes the file already had.
        let error = edit_text("a  \nb\n", "a\nb", "a  \nb", false).unwrap_err();
        assert_eq!(
            error.message("f.txt"),
            "No changes to apply: the edit leaves f.txt unchanged. Line endings follow the file; to change them, write \\r explicitly in oldString or newString."
        );
        // Strings that differ only in \r apply to the exact bytes; an exact
        // match of oldString always differs from newString at that region.
        let (after, _) = edit_text("a\r\nb\r\n", "a\r\nb", "a\nb", false).unwrap();
        assert_eq!(after, "a\nb\r\n");
    }

    #[test]
    fn a_miss_hints_that_new_string_is_already_present() {
        let source = "const total = computeTotal(items);\n";
        let hint = miss_hint(source, "const total = computeSum(items);", "const total = computeTotal(items);").unwrap();
        assert_eq!(hint, "newString is already in the file, so this edit may already be applied.");
    }

    #[test]
    fn a_miss_hints_the_closest_lines_numbered_like_read() {
        let source = "fn main() {\n    let alpha = 1;\n    let beta = 2;\n    let gamma = 3;\n}\n";
        // Two of three lines vote for start = 1; the span shown runs from the
        // first matched line to the last, numbered like Read output.
        let hint = miss_hint(
            source,
            "let alpha = 1;\nlet beta = 20;\nlet gamma = 3;",
            "let alpha = 1;\nlet beta = 200;\nlet gamma = 3;",
        )
        .unwrap();
        assert_eq!(
            hint,
            "The closest lines in the file:\n2:     let alpha = 1;\n3:     let beta = 2;\n4:     let gamma = 3;"
        );
    }

    #[test]
    fn a_miss_without_a_vote_has_no_hint() {
        assert_eq!(miss_hint("alpha\nbeta\n", "zzz", "yyy"), None);
    }

    #[test]
    fn align_lines_maps_kept_and_replaced_lines() {
        let before: Vec<String> = vec!["a", "b", "c"].iter().map(|s| s.to_string()).collect();
        let after: Vec<String> = vec!["a", "B", "c", "d"].iter().map(|s| s.to_string()).collect();
        let aligned = align_lines(&before, &after);
        assert_eq!(aligned[0], Some(0));
        assert_eq!(aligned[2], Some(2));
    }

    #[tokio::test]
    async fn tool_edits_a_file_and_reports_the_count() {
        let ws = workspace("tool");
        std::fs::write(ws.join("a.txt"), "hello world\n").unwrap();
        let ctx = context(ws.clone());
        let result = EditTool
            .execute(&ctx, json!({"path": "a.txt", "oldString": "world", "newString": "there"}))
            .await
            .unwrap();
        assert_eq!(result.content, "Edited a.txt (1 replacement)");
        assert_eq!(std::fs::read_to_string(ws.join("a.txt")).unwrap(), "hello there\n");
    }

    #[tokio::test]
    async fn tool_reports_missing_file_and_multiple_matches() {
        let ws = workspace("errors");
        let ctx = context(ws.clone());
        let missing = EditTool
            .execute(&ctx, json!({"path": "nope.txt", "oldString": "a", "newString": "b"}))
            .await
            .unwrap_err();
        assert_eq!(missing.to_string(), "File not found: nope.txt");

        std::fs::write(ws.join("m.txt"), "a\na\n").unwrap();
        let multiple = EditTool
            .execute(&ctx, json!({"path": "m.txt", "oldString": "a", "newString": "b"}))
            .await
            .unwrap_err();
        assert!(multiple.to_string().starts_with("Found 2 matches for oldString, but expected exactly one."));

        let identical = EditTool
            .execute(&ctx, json!({"path": "m.txt", "oldString": "a", "newString": "a"}))
            .await
            .unwrap_err();
        assert_eq!(identical.to_string(), "No changes to apply: oldString and newString are identical.");
    }

    #[tokio::test]
    async fn tool_refuses_a_directory_and_binary_file() {
        let ws = workspace("kinds");
        let ctx = context(ws.clone());
        let dir = EditTool
            .execute(&ctx, json!({"path": ".", "oldString": "a", "newString": "b"}))
            .await
            .unwrap_err();
        assert_eq!(dir.to_string(), "Path is a directory, not a file: .");

        std::fs::write(ws.join("bad.bin"), [0xff, 0xfe]).unwrap();
        let binary = EditTool
            .execute(&ctx, json!({"path": "bad.bin", "oldString": "a", "newString": "b"}))
            .await
            .unwrap_err();
        assert!(binary.to_string().starts_with("Unable to edit bad.bin: file is not valid UTF-8."));
    }

    #[tokio::test]
    async fn tool_keeps_a_bom_and_reports_plural_replacements() {
        let ws = workspace("bom");
        std::fs::write(ws.join("b.txt"), "\u{feff}a a\n").unwrap();
        let ctx = context(ws.clone());
        let result = EditTool
            .execute(&ctx, json!({"path": "b.txt", "oldString": "a", "newString": "x", "replaceAll": true}))
            .await
            .unwrap();
        assert_eq!(result.content, "Edited b.txt (2 replacements)");
        assert_eq!(std::fs::read_to_string(ws.join("b.txt")).unwrap(), "\u{feff}x x\n");
    }

    #[test]
    fn approval_preview_shows_the_resulting_patch() {
        let ws = workspace("preview");
        std::fs::write(ws.join("p.txt"), "one\ntwo\n").unwrap();
        let preview = EditTool
            .approval_preview(&ws, &json!({"path": "p.txt", "oldString": "two", "newString": "three"}))
            .unwrap();
        assert_eq!(preview.path, "p.txt");
        assert_eq!((preview.added, preview.removed), (1, 1));
        assert!(preview.diff.contains("-two"));
        assert!(preview.diff.contains("+three"));
    }
}
