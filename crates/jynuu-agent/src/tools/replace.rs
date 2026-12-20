//! Finding and replacing the part of a file an edit names.
//!
//! `edit_file` and `edit_files` used to accept a byte-exact match only: one
//! extra space, a tab instead of four spaces, or an `old_string` written with
//! `\n` against a CRLF file was a hard failure. The model had read the file and
//! meant the right lines; the edit still did not apply.
//!
//! This module is the matching layer both tools share. It tries the strategies
//! in the order OpenCode's edit tool uses, from exact text to anchored blocks
//! scored by similarity, and accepts the first candidate that occurs exactly
//! once in the file. Ambiguity is never guessed: an ambiguous candidate moves
//! on to the next strategy, and a match far larger than `old_string` is
//! refused rather than swallowing the file. Line endings and a UTF-8 BOM are
//! preserved around the match, so a `\n` edit lands in a CRLF file cleanly.

/// Why an edit cannot be applied as written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum EditError {
    /// `old_string` and `new_string` are the same: nothing to change.
    Identical,
    /// `old_string` is empty; a whole-file replacement is `write_file`'s job.
    EmptyOld,
    /// No strategy found `old_string` in the file.
    NotFound,
    /// Every candidate occurred more than once without `replace_all`.
    Ambiguous { count: usize },
    /// A candidate spanned far more lines or characters than `old_string`.
    Disproportionate { matched_lines: usize, old_lines: usize },
}

/// What a successful edit produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Replacement {
    /// The whole file after the edit, with its original line endings and BOM.
    pub after: String,
    pub replacements: usize,
    /// Which strategy matched: `"exact"`, `"line-trimmed"`, ...
    pub strategy: &'static str,
}

/// The block-anchor and context-aware similarity threshold, as in OpenCode's
/// edit tool.
const SIMILARITY_THRESHOLD: f64 = 0.65;

/// Apply one edit to one file's text.
///
/// The file's line ending (`\r\n` if it uses it, else `\n`) and a leading BOM
/// are preserved: the match runs on `\n`-normalized text and the result is
/// converted back. `old` and `new` may use either ending.
pub(crate) fn apply_edit(
    content: &str,
    old: &str,
    new: &str,
    replace_all: bool,
) -> Result<Replacement, EditError> {
    let (bom, body) = match content.strip_prefix('\u{feff}') {
        Some(rest) => (true, rest),
        None => (false, content),
    };
    let crlf = body.contains("\r\n");
    let normalized_content = if crlf {
        body.replace("\r\n", "\n")
    } else {
        body.to_string()
    };
    let normalized_old = old.replace("\r\n", "\n");
    let normalized_new = new.replace("\r\n", "\n");
    let mut result = match apply_core(
        &normalized_content,
        &normalized_old,
        &normalized_new,
        replace_all,
    ) {
        Err(EditError::NotFound) => {
            match strip_line_number_prefixes(&normalized_old, &normalized_new) {
                Some((old, new)) => {
                    let mut stripped = apply_core(&normalized_content, &old, &new, replace_all)?;
                    stripped.strategy = "line-number-stripped";
                    stripped
                }
                None => return Err(EditError::NotFound),
            }
        }
        other => other?,
    };
    if crlf {
        result.after = result.after.replace('\n', "\r\n");
    }
    if bom {
        result.after = format!("\u{feff}{}", result.after);
    }
    Ok(result)
}

fn apply_core(
    content: &str,
    old: &str,
    new: &str,
    replace_all: bool,
) -> Result<Replacement, EditError> {
    if old == new {
        return Err(EditError::Identical);
    }
    if old.is_empty() {
        return Err(EditError::EmptyOld);
    }
    let strategies: [(&'static str, fn(&str, &str) -> Vec<String>); 9] = [
        ("exact", simple),
        ("line-trimmed", line_trimmed),
        ("block-anchor", block_anchor),
        ("whitespace-normalized", whitespace_normalized),
        ("indentation-flexible", indentation_flexible),
        ("escape-normalized", escape_normalized),
        ("trimmed-boundary", trimmed_boundary),
        ("context-aware", context_aware),
        ("multi-occurrence", multi_occurrence),
    ];
    let mut not_found = true;
    let mut ambiguous = 0usize;
    for (name, replacer) in strategies {
        for search in replacer(content, old) {
            if search.is_empty() {
                continue;
            }
            let Some(index) = content.find(&search) else {
                continue;
            };
            not_found = false;
            if is_disproportionate(&search, old) {
                return Err(EditError::Disproportionate {
                    matched_lines: search.split('\n').count(),
                    old_lines: old.split('\n').count(),
                });
            }
            if replace_all {
                let count = content.matches(&search).count();
                return Ok(Replacement {
                    after: content.replace(&search, new),
                    replacements: count.max(1),
                    strategy: name,
                });
            }
            let last = content.rfind(&search);
            if last != Some(index) {
                ambiguous = ambiguous.max(content.matches(&search).count());
                continue;
            }
            let after = format!(
                "{}{}{}",
                &content[..index],
                new,
                &content[index + search.len()..]
            );
            return Ok(Replacement {
                after,
                replacements: 1,
                strategy: name,
            });
        }
    }
    if not_found {
        Err(EditError::NotFound)
    } else {
        Err(EditError::Ambiguous {
            count: ambiguous.max(2),
        })
    }
}

/// A match much larger than what the model asked to replace is refused rather
/// than written: a fuzzy strategy that swallows half the file is worse than a
/// failed edit.
/// The read page numbers its lines (`" 140  code"`). A small model copies that
/// prefix into `old_string`, and the edit then misses a file that has the line
/// without the number. When every non-empty line of `old` carries the page's
/// prefix, strip it (and the same prefix from `new`) and retry.
fn strip_line_number_prefixes(old: &str, new: &str) -> Option<(String, String)> {
    let mut stripped_any = false;
    let mut out_old = Vec::new();
    for line in old.split('\n') {
        if line.trim().is_empty() {
            out_old.push(line.to_string());
            continue;
        }
        let rest = strip_line_number_prefix(line)?;
        stripped_any = true;
        out_old.push(rest.to_string());
    }
    if !stripped_any {
        return None;
    }
    let out_new = new
        .split('\n')
        .map(|line| strip_line_number_prefix(line).unwrap_or(line).to_string())
        .collect::<Vec<_>>()
        .join("\n");
    Some((out_old.join("\n"), out_new))
}

/// One page line's prefix: leading padding, the line number, then two spaces
/// (the read page format) or a tab, colon or pipe separator.
fn strip_line_number_prefix(line: &str) -> Option<&str> {
    let rest = line.trim_start_matches(' ');
    let digits = rest.len() - rest.trim_start_matches(|ch: char| ch.is_ascii_digit()).len();
    if digits == 0 || digits > 6 {
        return None;
    }
    let after = &rest[digits..];
    for separator in ["  ", "\t", ": ", "| "] {
        if let Some(tail) = after.strip_prefix(separator) {
            return Some(tail);
        }
    }
    None
}

fn is_disproportionate(search: &str, old: &str) -> bool {
    let old_lines = old.split('\n').count();
    let search_lines = search.split('\n').count();
    if search_lines >= (old_lines + 3).max(old_lines * 2) {
        return true;
    }
    if old_lines == 1 {
        return false;
    }
    let matched = search.trim().chars().count();
    let asked = old.trim().chars().count();
    matched > (asked + 500).max(asked * 4)
}

// ---------------------------------------------------------------------------
// The strategies, tried in order
// ---------------------------------------------------------------------------

fn simple(_content: &str, find: &str) -> Vec<String> {
    vec![find.to_string()]
}

fn line_trimmed(content: &str, find: &str) -> Vec<String> {
    let original_lines: Vec<&str> = content.split('\n').collect();
    let mut search_lines: Vec<&str> = find.split('\n').collect();
    if search_lines.last() == Some(&"") {
        search_lines.pop();
    }
    if search_lines.is_empty() || original_lines.len() < search_lines.len() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for i in 0..=(original_lines.len() - search_lines.len()) {
        let matches = (0..search_lines.len()).all(|j| {
            original_lines[i + j].trim() == search_lines[j].trim()
        });
        if !matches {
            continue;
        }
        let start = line_start(&original_lines, i);
        let mut end = start;
        for k in 0..search_lines.len() {
            end += original_lines[i + k].len();
            if k + 1 < search_lines.len() {
                end += 1;
            }
        }
        if let Some(span) = content.get(start..end) {
            out.push(span.to_string());
        }
    }
    out
}

fn block_anchor(content: &str, find: &str) -> Vec<String> {
    let original_lines: Vec<&str> = content.split('\n').collect();
    let mut search_lines: Vec<&str> = find.split('\n').collect();
    if search_lines.len() < 3 {
        return Vec::new();
    }
    if search_lines.last() == Some(&"") {
        search_lines.pop();
    }
    if search_lines.len() < 2 {
        return Vec::new();
    }
    let first = search_lines[0].trim();
    let last = search_lines[search_lines.len() - 1].trim();
    let search_block_size = search_lines.len();
    let max_line_delta = (search_block_size / 4).max(1);
    let mut candidates: Vec<(usize, usize)> = Vec::new();
    for i in 0..original_lines.len() {
        if original_lines[i].trim() != first {
            continue;
        }
        for j in (i + 2)..original_lines.len() {
            if original_lines[j].trim() == last {
                let actual = j - i + 1;
                if actual.abs_diff(search_block_size) <= max_line_delta {
                    candidates.push((i, j));
                }
                break;
            }
        }
    }
    if candidates.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    if candidates.len() == 1 {
        let (start, end) = candidates[0];
        let actual = end - start + 1;
        let lines_to_check = search_block_size.saturating_sub(2).min(actual.saturating_sub(2));
        let similarity = if lines_to_check == 0 {
            1.0
        } else {
            let mut sum = 0.0;
            let mut j = 1;
            while j + 1 < search_block_size && j + 1 < actual {
                let original_line = original_lines[start + j].trim();
                let search_line = search_lines[j].trim();
                let max_len = original_line.chars().count().max(search_line.chars().count());
                if max_len > 0 {
                    let distance = levenshtein(original_line, search_line);
                    sum += (1.0 - distance as f64 / max_len as f64) / lines_to_check as f64;
                    if sum >= SIMILARITY_THRESHOLD {
                        break;
                    }
                }
                j += 1;
            }
            sum
        };
        if similarity >= SIMILARITY_THRESHOLD {
            if let Some(span) = span_of_lines(content, &original_lines, start, end) {
                out.push(span);
            }
        }
        return out;
    }
    let mut best: Option<(usize, usize)> = None;
    let mut best_similarity = -1.0f64;
    for &(start, end) in &candidates {
        let actual = end - start + 1;
        let lines_to_check = search_block_size.saturating_sub(2).min(actual.saturating_sub(2));
        let similarity = if lines_to_check == 0 {
            1.0
        } else {
            let mut sum = 0.0;
            let mut j = 1;
            while j + 1 < search_block_size && j + 1 < actual {
                let original_line = original_lines[start + j].trim();
                let search_line = search_lines[j].trim();
                let max_len = original_line.chars().count().max(search_line.chars().count());
                if max_len > 0 {
                    let distance = levenshtein(original_line, search_line);
                    sum += 1.0 - distance as f64 / max_len as f64;
                }
                j += 1;
            }
            sum / lines_to_check as f64
        };
        if similarity > best_similarity {
            best_similarity = similarity;
            best = Some((start, end));
        }
    }
    if best_similarity >= SIMILARITY_THRESHOLD {
        if let Some((start, end)) = best {
            if let Some(span) = span_of_lines(content, &original_lines, start, end) {
                out.push(span);
            }
        }
    }
    out
}

fn whitespace_normalized(content: &str, find: &str) -> Vec<String> {
    let normalized_find = normalize_whitespace(find);
    if normalized_find.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let lines: Vec<&str> = content.split('\n').collect();
    let words: Vec<&str> = find.split_whitespace().collect();
    for line in &lines {
        let normalized_line = normalize_whitespace(line);
        if normalized_line == normalized_find {
            out.push((*line).to_string());
        } else if normalized_line.contains(&normalized_find) && !words.is_empty() {
            if let Some(found) = match_words(line, &words) {
                out.push(found);
            }
        }
    }
    let find_lines: Vec<&str> = find.split('\n').collect();
    if find_lines.len() > 1 && lines.len() >= find_lines.len() {
        for i in 0..=(lines.len() - find_lines.len()) {
            let block = lines[i..i + find_lines.len()].join("\n");
            if normalize_whitespace(&block) == normalized_find {
                out.push(block);
            }
        }
    }
    out
}

fn indentation_flexible(content: &str, find: &str) -> Vec<String> {
    let normalized_find = remove_indentation(find);
    let content_lines: Vec<&str> = content.split('\n').collect();
    let find_lines: Vec<&str> = find.split('\n').collect();
    if find_lines.is_empty() || content_lines.len() < find_lines.len() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for i in 0..=(content_lines.len() - find_lines.len()) {
        let block = content_lines[i..i + find_lines.len()].join("\n");
        if remove_indentation(&block) == normalized_find {
            out.push(block);
        }
    }
    out
}

fn escape_normalized(content: &str, find: &str) -> Vec<String> {
    let unescaped_find = unescape(find);
    if unescaped_find.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    if content.contains(&unescaped_find) {
        out.push(unescaped_find.clone());
    }
    let lines: Vec<&str> = content.split('\n').collect();
    let find_lines: Vec<&str> = unescaped_find.split('\n').collect();
    if lines.len() >= find_lines.len() {
        for i in 0..=(lines.len() - find_lines.len()) {
            let block = lines[i..i + find_lines.len()].join("\n");
            if unescape(&block) == unescaped_find {
                out.push(block);
            }
        }
    }
    out
}

fn trimmed_boundary(content: &str, find: &str) -> Vec<String> {
    let trimmed = find.trim();
    if trimmed.is_empty() || trimmed == find {
        return Vec::new();
    }
    let mut out = Vec::new();
    if content.contains(trimmed) {
        out.push(trimmed.to_string());
    }
    let lines: Vec<&str> = content.split('\n').collect();
    let find_lines: Vec<&str> = find.split('\n').collect();
    if lines.len() >= find_lines.len() {
        for i in 0..=(lines.len() - find_lines.len()) {
            let block = lines[i..i + find_lines.len()].join("\n");
            if block.trim() == trimmed {
                out.push(block);
            }
        }
    }
    out
}

fn context_aware(content: &str, find: &str) -> Vec<String> {
    let mut find_lines: Vec<&str> = find.split('\n').collect();
    if find_lines.len() < 3 {
        return Vec::new();
    }
    if find_lines.last() == Some(&"") {
        find_lines.pop();
    }
    if find_lines.len() < 2 {
        return Vec::new();
    }
    let first = find_lines[0].trim();
    let last = find_lines[find_lines.len() - 1].trim();
    let content_lines: Vec<&str> = content.split('\n').collect();
    let mut out = Vec::new();
    for i in 0..content_lines.len() {
        if content_lines[i].trim() != first {
            continue;
        }
        for j in (i + 2)..content_lines.len() {
            if content_lines[j].trim() == last {
                let block_lines = &content_lines[i..=j];
                if block_lines.len() == find_lines.len() {
                    let mut matching = 0usize;
                    let mut total = 0usize;
                    for k in 1..block_lines.len() - 1 {
                        let block_line = block_lines[k].trim();
                        let find_line = find_lines[k].trim();
                        if !block_line.is_empty() || !find_line.is_empty() {
                            total += 1;
                            if block_line == find_line {
                                matching += 1;
                            }
                        }
                    }
                    if total == 0 || matching * 2 >= total {
                        out.push(block_lines.join("\n"));
                    }
                }
                break;
            }
        }
    }
    out
}

fn multi_occurrence(content: &str, find: &str) -> Vec<String> {
    if find.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut start = 0usize;
    while let Some(offset) = content[start..].find(find) {
        out.push(find.to_string());
        start += offset + find.len();
    }
    out
}

// ---------------------------------------------------------------------------
// Text helpers
// ---------------------------------------------------------------------------

fn normalize_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn remove_indentation(text: &str) -> String {
    let lines: Vec<&str> = text.split('\n').collect();
    let min_indent = lines
        .iter()
        .filter(|line| !line.trim().is_empty())
        .map(|line| line.chars().take_while(|ch| ch.is_whitespace()).count())
        .min();
    let Some(min_indent) = min_indent else {
        return text.to_string();
    };
    if min_indent == 0 {
        return text.to_string();
    }
    lines
        .iter()
        .map(|line| {
            if line.trim().is_empty() {
                (*line).to_string()
            } else {
                let cut = line
                    .char_indices()
                    .nth(min_indent)
                    .map(|(index, _)| index)
                    .unwrap_or(line.len());
                line[cut..].to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn unescape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some('\'') => out.push('\''),
            Some('"') => out.push('"'),
            Some('`') => out.push('`'),
            Some('\\') => out.push('\\'),
            Some('\n') => out.push('\n'),
            Some('$') => out.push('$'),
            Some(other) => {
                out.push('\\');
                out.push(other);
            }
            None => out.push('\\'),
        }
    }
    out
}

/// The words of `find` separated by any whitespace, as a slice of `line`.
fn match_words(line: &str, words: &[&str]) -> Option<String> {
    for (start, _) in line.char_indices().chain(std::iter::once((line.len(), ' '))) {
        if !line[start..].starts_with(words[0]) {
            continue;
        }
        let mut pos = start + words[0].len();
        let mut matched = true;
        for word in &words[1..] {
            let rest = &line[pos..];
            let trimmed = rest.trim_start();
            if trimmed.len() == rest.len() {
                matched = false;
                break;
            }
            pos += rest.len() - trimmed.len();
            if !line[pos..].starts_with(word) {
                matched = false;
                break;
            }
            pos += word.len();
        }
        if matched {
            return Some(line[start..pos].to_string());
        }
    }
    None
}

fn line_start(lines: &[&str], index: usize) -> usize {
    lines[..index].iter().map(|line| line.len() + 1).sum()
}

fn span_of_lines(content: &str, lines: &[&str], start: usize, end: usize) -> Option<String> {
    if start > end || end >= lines.len() {
        return None;
    }
    let start_index = line_start(lines, start);
    let mut end_index = start_index;
    for k in start..=end {
        end_index += lines[k].len();
        if k < end {
            end_index += 1;
        }
    }
    content.get(start_index..end_index).map(str::to_string)
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for i in 1..=a.len() {
        cur[0] = i;
        for j in 1..=b.len() {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            cur[j] = (prev[j] + 1)
                .min(cur[j - 1] + 1)
                .min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_match_replaces_only_the_requested_span() {
        let content = "fn main() {\n    let x = 1;\n}\n";
        let result = apply_edit(content, "let x = 1;", "let x = 2;", false).unwrap();
        assert_eq!(result.strategy, "exact");
        assert_eq!(result.replacements, 1);
        assert_eq!(result.after, "fn main() {\n    let x = 2;\n}\n");
    }

    #[test]
    fn line_trimmed_match_tolerates_edge_whitespace() {
        let content = "fn a() {\n    let x = 1;\n    let y = 2;\n}\n";
        let old = "  let x = 1;\n  let y = 2;";
        let new = "  let x = 10;\n  let y = 20;";
        let result = apply_edit(content, old, new, false).unwrap();
        assert_eq!(result.strategy, "line-trimmed");
        assert_eq!(result.after, "fn a() {\n  let x = 10;\n  let y = 20;\n}\n");
    }

    #[test]
    fn block_anchor_match_accepts_a_fuzzy_middle_above_the_threshold() {
        let content =
            "fn compute() {\n    let a = 1;\n    let b = 2;\n    let c = 3;\n    return a + b + c;\n}\n";
        let old =
            "fn compute() {\n    let a = 1;\n    let b = 22;\n    let c = 3;\n    return a + b + c;\n}";
        let new =
            "fn compute() {\n    let a = 1;\n    let b = 2;\n    let c = 3;\n    return a + b + c;\n}";
        let result = apply_edit(content, old, new, false).unwrap();
        assert_eq!(result.strategy, "block-anchor");
        assert_eq!(result.after, content);
    }

    #[test]
    fn block_anchor_match_rejects_a_block_below_the_threshold() {
        let content = "fn compute() {\n    let alpha = 1;\n    let beta = 2;\n    let gamma = 3;\n    let delta = 4;\n    return alpha + beta + gamma + delta;\n}\n";
        let old = "fn compute() {\n    // step one\n    // step two\n    // step three\n    // step four\n    return alpha + beta + gamma + delta;\n}";
        let result = apply_edit(content, old, "changed", false);
        assert_eq!(result.unwrap_err(), EditError::NotFound);
    }

    #[test]
    fn whitespace_normalized_match_collapses_runs_of_spaces() {
        let content = "let total = a   +   b;\n";
        let result = apply_edit(content, "let total = a + b;", "let total = a - b;", false).unwrap();
        assert_eq!(result.strategy, "whitespace-normalized");
        assert_eq!(result.after, "let total = a - b;\n");
    }

    #[test]
    fn escape_normalized_match_unescapes_the_search_text() {
        let content = "fn a() {\n    let x = 1;\n    let y = 2;\n}\n";
        let old = "let x = 1;\\n    let y = 2;";
        let result = apply_edit(content, old, "let x = 1;\n    let y = 3;", false).unwrap();
        assert_eq!(result.strategy, "escape-normalized");
        assert_eq!(result.after, "fn a() {\n    let x = 1;\n    let y = 3;\n}\n");
    }

    #[test]
    fn context_aware_match_requires_half_the_middle_lines() {
        let content = "fn work() {\n    let a = 1;\n    let b = 2;\n    let c = 3;\n    let d = 4;\n    done();\n}\n";
        let old = "fn work() {\n    let a = 1;\n    let b = 2;\n    zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz\n    qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq\n    done();\n}";
        let new = "fn work() {\n    let a = 1;\n    let b = 2;\n    let c = 3;\n    let d = 4;\n    finished();\n}";
        let result = apply_edit(content, old, new, false).unwrap();
        assert_eq!(result.strategy, "context-aware");
        assert_eq!(result.after, "fn work() {\n    let a = 1;\n    let b = 2;\n    let c = 3;\n    let d = 4;\n    finished();\n}\n");
    }

    /// LineTrimmed and WhitespaceNormalized shadow the indentation and
    /// boundary strategies for most inputs; pin those two directly so a change
    /// to the earlier strategies cannot silently drop them.
    #[test]
    fn indentation_flexible_match_ignores_common_indent() {
        let content = "fn a() {\n        let x = 1;\n        let y = 2;\n}\n";
        let find = "    let x = 1;\n    let y = 2;";
        let candidates = indentation_flexible(content, find);
        assert_eq!(
            candidates,
            vec!["        let x = 1;\n        let y = 2;".to_string()]
        );
    }

    #[test]
    fn trimmed_boundary_match_ignores_outer_whitespace() {
        let content = "let x = 1;\nlet y = 2;\n";
        let find = "  let x = 1;\nlet y = 2;  ";
        let candidates = trimmed_boundary(content, find);
        assert!(candidates.contains(&"let x = 1;\nlet y = 2;".to_string()), "{candidates:?}");
    }

    #[test]
    fn multi_occurrence_is_only_used_with_replace_all() {
        let content = "let x = 1;\nlet x = 1;\n";
        let result = apply_edit(content, "let x = 1;", "let x = 2;", true).unwrap();
        assert_eq!(result.replacements, 2);
        assert_eq!(result.after, "let x = 2;\nlet x = 2;\n");

        let error = apply_edit(content, "let x = 1;", "let x = 2;", false).unwrap_err();
        assert_eq!(error, EditError::Ambiguous { count: 2 });
    }

    /// An exact candidate that appears twice falls through to the next
    /// strategy: LineTrimmed yields the whole lines, and the indented one is
    /// unique, so the edit lands there instead of guessing.
    #[test]
    fn an_ambiguous_exact_match_falls_through_to_the_line_trimmed_span() {
        let content = "  foo\n    foo\n";
        let result = apply_edit(content, "  foo", "bar", false).unwrap();
        assert_eq!(result.strategy, "line-trimmed");
        assert_eq!(result.after, "  foo\nbar\n");
    }

    #[test]
    fn a_disproportionate_match_is_refused_rather_than_swallowing_the_file() {
        let old = "a\nb\nc\nd";
        let search = "a\nb\nc\nd\ne\nf\ng\nh";
        assert!(is_disproportionate(search, old));
        assert!(!is_disproportionate("a\nb\nc\nd", old));
        // A single-line oldString is judged by line count only.
        assert!(!is_disproportionate("a much longer single line than asked", "line"));
        assert!(is_disproportionate("a\nb\nc\nd", "line"));
    }

    #[test]
    fn identical_and_empty_old_string_are_refused_before_any_work() {
        let content = "let x = 1;\n";
        assert_eq!(
            apply_edit(content, "let x = 1;", "let x = 1;", false).unwrap_err(),
            EditError::Identical
        );
        assert_eq!(
            apply_edit(content, "", "let x = 2;", false).unwrap_err(),
            EditError::EmptyOld
        );
        assert_eq!(
            apply_edit(content, "", "let x = 2;", true).unwrap_err(),
            EditError::EmptyOld
        );
    }

    #[test]
    fn crlf_file_is_matched_with_lf_old_string_and_keeps_crlf() {
        let content = "line one\r\nline two\r\nline three\r\n";
        let result = apply_edit(content, "line one\nline two", "line one\nline 2", false).unwrap();
        assert_eq!(result.after, "line one\r\nline 2\r\nline three\r\n");

        let content = "line one\nline two\n";
        let result = apply_edit(content, "line one\r\nline two", "x\ny", false).unwrap();
        assert_eq!(result.after, "x\ny\n");
    }

    #[test]
    fn a_utf8_bom_is_preserved_across_the_edit() {
        let content = "\u{feff}hello\n";
        let result = apply_edit(content, "hello", "world", false).unwrap();
        assert_eq!(result.after, "\u{feff}world\n");
    }

    #[test]
    fn numbered_read_lines_are_stripped_when_old_string_is_not_found() {
        let content = "fn a() {\n    let x = 1;\n    let y = 2;\n}\n";
        let old = "   2      let x = 1;\n   3      let y = 2;";
        let new = "   2      let x = 10;\n   3      let y = 20;";
        let result = apply_edit(content, old, new, false).unwrap();
        assert_eq!(result.strategy, "line-number-stripped");
        assert_eq!(result.after, "fn a() {\n    let x = 10;\n    let y = 20;\n}\n");
    }

    #[test]
    fn the_first_matching_strategy_wins_and_is_reported() {
        // Indented old text: Simple fails (the content is indented less, so
        // the exact substring is absent), LineTrimmed matches the real span.
        let content = "  let x = 1;\n  let y = 2;\n";
        let result = apply_edit(
            content,
            "    let x = 1;\n    let y = 2;",
            "  let x = 2;\n  let y = 3;",
            false,
        )
        .unwrap();
        assert_eq!(result.strategy, "line-trimmed");
        assert_eq!(result.after, "  let x = 2;\n  let y = 3;\n");
    }
}
