//! Port of OpenCode `packages/util/src/patch.ts`.
//!
//! The patch language: a `*** Begin Patch` ... `*** End Patch` envelope with
//! `*** Add File:`, `*** Delete File:` and `*** Update File:` hunks. Parsing
//! produces hunks; `derive` applies update chunks to a file's text with
//! fuzzy line matching (exact, right-stripped, trimmed, then NFC + typographic
//! punctuation normalization), preserving the BOM and trailing newlines.

use super::text::{bom_join, bom_split};
use crate::tools::opencode::edit::normalize_for_match;
use unicode_normalization::UnicodeNormalization;

/// JS `String.prototype.trim` also strips U+FEFF; Rust's `trim` does not.
fn js_trim(text: &str) -> &str {
    text.trim_matches(|c: char| c.is_whitespace() || c == '\u{FEFF}')
}

fn js_trim_end(text: &str) -> &str {
    text.trim_end_matches(|c: char| c.is_whitespace() || c == '\u{FEFF}')
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Boundary {
    First,
    Last,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseError {
    Boundary { boundary: Boundary },
    InvalidHunk { line: String, line_number: usize, reason: Option<String> },
}

impl ParseError {
    /// `BoundaryError.message` / `InvalidHunkError.message`.
    pub fn message(&self) -> String {
        match self {
            Self::Boundary { boundary } => {
                let (which, marker) = match boundary {
                    Boundary::First => ("first", "*** Begin Patch"),
                    Boundary::Last => ("last", "*** End Patch"),
                };
                format!("The {which} line of the patch must be '{marker}'")
            }
            Self::InvalidHunk { line_number, reason: Some(reason), .. } => {
                format!("Invalid hunk at line {line_number}: {reason}")
            }
            Self::InvalidHunk { line, line_number, reason: None } => format!(
                "Invalid hunk at line {line_number}: '{line}' is not a valid hunk header. Valid hunk headers: '*** Add File: {{path}}', '*** Delete File: {{path}}', '*** Update File: {{path}}'"
            ),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UpdateFileChunk {
    pub old_lines: Vec<String>,
    pub new_lines: Vec<String>,
    pub change_context: Option<String>,
    pub end_of_file: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Hunk {
    Add { path: String, contents: String },
    Delete { path: String },
    Update { path: String, move_path: Option<String>, chunks: Vec<UpdateFileChunk> },
}

impl Hunk {
    pub fn path(&self) -> &str {
        match self {
            Self::Add { path, .. } | Self::Delete { path } | Self::Update { path, .. } => path,
        }
    }

    pub fn move_path(&self) -> Option<&str> {
        match self {
            Self::Update { move_path, .. } => move_path.as_deref(),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileUpdate {
    pub content: String,
    pub bom: bool,
}

/// `Patch.parse`.
pub fn parse(patch_text: &str) -> Result<Vec<Hunk>, ParseError> {
    let stripped = strip_heredoc(js_trim(patch_text));
    let lines: Vec<String> = stripped
        .split('\n')
        .map(|line| line.strip_suffix('\r').unwrap_or(line).to_string())
        .collect();
    let begin = lines.first().is_some_and(|line| js_trim(line) == "*** Begin Patch");
    let end = lines.last().is_some_and(|line| js_trim(line) == "*** End Patch");
    if !begin {
        return Err(ParseError::Boundary { boundary: Boundary::First });
    }
    if !end || lines.len() <= 1 {
        return Err(ParseError::Boundary { boundary: Boundary::Last });
    }
    let end = lines.len() - 1;

    let mut hunks: Vec<Hunk> = Vec::new();
    let mut index = 1usize;
    while index < end {
        let line = &lines[index];
        let header = js_trim(line);
        if index == 1
            && header.starts_with("*** Environment ID:")
            && !js_trim(&header["*** Environment ID:".len()..]).is_empty()
        {
            index += 1;
            continue;
        }
        if let Some(rest) = header.strip_prefix("*** Add File: ") {
            let path = js_trim(rest).to_string();
            let (contents, next) = parse_add(&lines, index + 1, end, &path)?;
            hunks.push(Hunk::Add { path, contents });
            index = next;
            continue;
        }
        if let Some(rest) = header.strip_prefix("*** Delete File: ") {
            let path = js_trim(rest).to_string();
            if index + 1 < end {
                let next = js_trim(&lines[index + 1]);
                if !is_boundary(next) {
                    if next.starts_with("*** ") {
                        return Err(ParseError::InvalidHunk {
                            line: next.to_string(),
                            line_number: index + 2,
                            reason: None,
                        });
                    }
                    return Err(ParseError::InvalidHunk {
                        line: next.to_string(),
                        line_number: index + 2,
                        reason: Some(format!(
                            "Unexpected line after Delete File '{path}': '{next}'. Delete hunks do not contain body lines"
                        )),
                    });
                }
            }
            hunks.push(Hunk::Delete { path });
            index += 1;
            continue;
        }
        if let Some(rest) = header.strip_prefix("*** Update File: ") {
            let path = js_trim(rest).to_string();
            let mut next = index + 1;
            let mut move_path: Option<String> = None;
            while next < lines.len() && js_trim_end(&lines[next]) == "*** End of File" {
                next += 1;
            }
            let move_line = lines.get(next).map(|line| js_trim_end(line));
            if move_line == Some("*** Move to:") || move_line.is_some_and(|line| line.starts_with("*** Move to: ")) {
                let move_text = move_line.unwrap_or("");
                let destination = if move_text == "*** Move to:" {
                    ""
                } else {
                    js_trim(&move_text["*** Move to: ".len()..])
                };
                if destination.is_empty() {
                    return Err(ParseError::InvalidHunk {
                        line: js_trim(&lines[next]).to_string(),
                        line_number: next + 1,
                        reason: Some(format!("Move destination for '{path}' must not be empty")),
                    });
                }
                move_path = Some(destination.to_string());
                next += 1;
            }
            let (chunks, next) = parse_update(&lines, next, end, &path, index)?;
            hunks.push(Hunk::Update { path, move_path, chunks });
            index = next;
            continue;
        }
        return Err(ParseError::InvalidHunk {
            line: header.to_string(),
            line_number: index + 1,
            reason: None,
        });
    }
    Ok(hunks)
}

fn parse_add(
    lines: &[String],
    start: usize,
    end: usize,
    path: &str,
) -> Result<(String, usize), ParseError> {
    let mut content = String::new();
    let mut index = start;
    while index < end && !is_boundary(js_trim(&lines[index])) {
        if !lines[index].starts_with('+') {
            let line = js_trim(&lines[index]).to_string();
            return Err(ParseError::InvalidHunk {
                line: line.clone(),
                line_number: index + 1,
                reason: Some(format!(
                    "Invalid Add File line for '{path}': expected a line starting with '+', got '{line}'"
                )),
            });
        }
        // Every + line is a whole line of the file, as in Codex, so a final
        // empty + line is a blank last line.
        content.push_str(&lines[index][1..]);
        content.push('\n');
        index += 1;
    }
    Ok((content, index))
}

fn parse_update(
    lines: &[String],
    start: usize,
    end: usize,
    path: &str,
    hunk: usize,
) -> Result<(Vec<UpdateFileChunk>, usize), ParseError> {
    let mut chunks: Vec<UpdateFileChunk> = Vec::new();
    let mut index = start;
    let mut after_end_of_file = false;
    while index < end {
        let line = &lines[index];
        let update_line = js_trim_end(line);
        if after_end_of_file {
            if update_line.is_empty() {
                index += 1;
                continue;
            }
            if update_line == "@@" || update_line.starts_with("@@ ") {
                after_end_of_file = false;
            } else if is_boundary(update_line) {
                break;
            } else {
                return Err(ParseError::InvalidHunk {
                    line: line.clone(),
                    line_number: index + 1,
                    reason: Some(format!(
                        "Expected update hunk to start with a @@ context marker, got: '{line}'"
                    )),
                });
            }
        }
        if update_line == "*** End of File" {
            if let Some(chunk) = chunks.last_mut() {
                if chunk.old_lines.is_empty() && chunk.new_lines.is_empty() {
                    return Err(ParseError::InvalidHunk {
                        line: update_line.to_string(),
                        line_number: index + 1,
                        reason: Some("Update hunk does not contain any lines".to_string()),
                    });
                }
                chunk.end_of_file = true;
                after_end_of_file = true;
            }
            index += 1;
            continue;
        }
        if is_boundary(update_line) {
            break;
        }
        if update_line == "@@" || update_line.starts_with("@@ ") {
            if let Some(previous) = chunks.last() {
                if previous.old_lines.is_empty() && previous.new_lines.is_empty() {
                    return Err(ParseError::InvalidHunk {
                        line: line.clone(),
                        line_number: index + 1,
                        reason: Some(format!(
                            "Unexpected line found in update hunk: '{line}'. Every line should start with ' ' (context line), '+' (added line), or '-' (removed line)"
                        )),
                    });
                }
            }
            chunks.push(UpdateFileChunk {
                old_lines: Vec::new(),
                new_lines: Vec::new(),
                change_context: if update_line == "@@" {
                    None
                } else {
                    Some(update_line["@@ ".len()..].to_string())
                },
                end_of_file: false,
            });
            index += 1;
            continue;
        }
        if chunks.is_empty() {
            chunks.push(UpdateFileChunk::default());
        }
        let chunk = chunks.last_mut().expect("chunks is non-empty");
        if line.is_empty() {
            chunk.old_lines.push(String::new());
            chunk.new_lines.push(String::new());
            index += 1;
            continue;
        }
        if let Some(rest) = line.strip_prefix(' ') {
            chunk.old_lines.push(rest.to_string());
            chunk.new_lines.push(rest.to_string());
            index += 1;
            continue;
        }
        if let Some(rest) = line.strip_prefix('-') {
            chunk.old_lines.push(rest.to_string());
            index += 1;
            continue;
        }
        if let Some(rest) = line.strip_prefix('+') {
            chunk.new_lines.push(rest.to_string());
            index += 1;
            continue;
        }
        let populated = !chunk.old_lines.is_empty() || !chunk.new_lines.is_empty();
        return Err(ParseError::InvalidHunk {
            line: line.clone(),
            line_number: index + 1,
            reason: Some(if populated {
                format!("Expected update hunk to start with a @@ context marker, got: '{line}'")
            } else {
                format!(
                    "Unexpected line found in update hunk: '{line}'. Every line should start with ' ' (context line), '+' (added line), or '-' (removed line)"
                )
            }),
        });
    }
    if chunks.is_empty() {
        return Err(ParseError::InvalidHunk {
            line: js_trim(&lines[hunk]).to_string(),
            line_number: hunk + 1,
            reason: Some(format!("Update file hunk for path '{path}' is empty")),
        });
    }
    let last = chunks.last().expect("chunks is non-empty");
    if last.old_lines.is_empty() && last.new_lines.is_empty() {
        let line = js_trim(lines.get(index).map(String::as_str).unwrap_or("")).to_string();
        return Err(ParseError::InvalidHunk {
            line: line.clone(),
            line_number: index + 1,
            reason: Some(if line == "*** End Patch" {
                "Update hunk does not contain any lines".to_string()
            } else {
                format!(
                    "Unexpected line found in update hunk: '{line}'. Every line should start with ' ' (context line), '+' (added line), or '-' (removed line)"
                )
            }),
        });
    }
    Ok((chunks, index))
}

fn is_boundary(line: &str) -> bool {
    line == "*** End Patch"
        || line.starts_with("*** Add File: ")
        || line.starts_with("*** Delete File: ")
        || line.starts_with("*** Update File: ")
}

/// `Patch.derive`: apply update chunks to the original file text.
pub fn derive(path: &str, chunks: &[UpdateFileChunk], original: &str) -> Result<FileUpdate, String> {
    let source = bom_split(original);
    let mut lines: Vec<String> = source.1.split('\n').map(str::to_string).collect();
    if lines.last().is_some_and(|line| line.is_empty()) {
        lines.pop();
    }
    let replacements = compute_replacements(&lines, path, chunks)?;
    for (start, remove, insert) in replacements.into_iter().rev() {
        lines.splice(start..start + remove, insert);
    }
    // The split removed the file's terminating newline, so restore exactly one
    // and keep any trailing blank line.
    lines.push(String::new());
    let joined = lines.join("\n");
    let next = bom_split(&joined);
    Ok(FileUpdate { content: next.1.to_string(), bom: source.0 || next.0 })
}

/// `Patch.joinBom`.
pub fn join_bom(text: &str, bom: bool) -> String {
    bom_join(text, bom)
}

type Replacement = (usize, usize, Vec<String>);

fn compute_replacements(
    lines: &[String],
    path: &str,
    chunks: &[UpdateFileChunk],
) -> Result<Vec<Replacement>, String> {
    let mut replacements: Vec<Replacement> = Vec::new();
    let mut line_index = 0usize;
    for chunk in chunks {
        if let Some(context) = &chunk.change_context {
            if !context.is_empty() {
                let context_index = seek(lines, &[context.clone()], line_index, false);
                if context_index == -1 {
                    return Err(format!("Failed to find context '{context}' in {path}"));
                }
                line_index = (context_index + 1) as usize;
            }
        }
        if chunk.old_lines.is_empty() {
            replacements.push((lines.len(), 0, chunk.new_lines.clone()));
            continue;
        }
        let mut old_lines = chunk.old_lines.clone();
        let mut new_lines = chunk.new_lines.clone();
        let mut found = seek(lines, &old_lines, line_index, chunk.end_of_file);
        if found == -1 && old_lines.last().is_some_and(|line| line.is_empty()) {
            old_lines.pop();
            if new_lines.last().is_some_and(|line| line.is_empty()) {
                new_lines.pop();
            }
            found = seek(lines, &old_lines, line_index, chunk.end_of_file);
        }
        if found == -1 && chunk.old_lines.iter().all(|line| line.is_empty()) {
            let expected = if chunk.old_lines.len() == 1 {
                "an expected blank line".to_string()
            } else {
                format!("{} consecutive blank lines", chunk.old_lines.len())
            };
            return Err(format!("Failed to find {expected} in {path}"));
        }
        if found == -1 {
            return Err(format!(
                "Failed to find expected lines in {path}:\n{}",
                chunk.old_lines.join("\n")
            ));
        }
        let found = found as usize;
        replacements.push((found, old_lines.len(), new_lines));
        line_index = found + old_lines.len();
    }
    replacements.sort_by_key(|replacement| replacement.0);
    Ok(replacements)
}

fn seek(lines: &[String], pattern: &[String], start: usize, eof: bool) -> isize {
    if pattern.is_empty() {
        return -1;
    }
    if eof {
        let offset = lines.len() as isize - pattern.len() as isize;
        if offset < start as isize {
            return -1;
        }
        let offset = offset as usize;
        for compare in [exact as fn(&str, &str) -> bool, rstrip, trim, normalized] {
            if matches(lines, pattern, offset, compare) {
                return offset as isize;
            }
        }
        return -1;
    }
    for compare in [exact as fn(&str, &str) -> bool, rstrip, trim, normalized] {
        if lines.len() < pattern.len() {
            continue;
        }
        for offset in start..=(lines.len() - pattern.len()) {
            if matches(lines, pattern, offset, compare) {
                return offset as isize;
            }
        }
    }
    -1
}

fn matches(
    lines: &[String],
    pattern: &[String],
    offset: usize,
    compare: fn(&str, &str) -> bool,
) -> bool {
    pattern
        .iter()
        .enumerate()
        .all(|(index, line)| compare(&lines[offset + index], line))
}

fn exact(left: &str, right: &str) -> bool {
    left == right
}

fn rstrip(left: &str, right: &str) -> bool {
    js_trim_end(left) == js_trim_end(right)
}

fn trim(left: &str, right: &str) -> bool {
    js_trim(left) == js_trim(right)
}

fn normalized(left: &str, right: &str) -> bool {
    normalize(js_trim(left)) == normalize(js_trim(right))
}

fn normalize(value: &str) -> String {
    let nfc: String = value.nfc().collect();
    normalize_for_match(&nfc)
}

/// `stripHeredoc`: unwrap `cat <<'EOF' ... EOF` (or `<<EOF ... EOF`) wrappers.
fn strip_heredoc(input: &str) -> String {
    heredoc_body(input).unwrap_or(input).to_string()
}

fn heredoc_body(input: &str) -> Option<&str> {
    let mut rest = input;
    if let Some(after_cat) = rest.strip_prefix("cat") {
        let ws: usize = after_cat
            .chars()
            .take_while(|c| c.is_whitespace())
            .map(char::len_utf8)
            .sum();
        if ws > 0 {
            rest = &after_cat[ws..];
        }
    }
    let after_arrow = rest.strip_prefix("<<")?;
    let quote = match after_arrow.chars().next()? {
        '\'' | '"' => Some(after_arrow.chars().next()?),
        _ => None,
    };
    let after_quote = match quote {
        Some(q) => &after_arrow[q.len_utf8()..],
        None => after_arrow,
    };
    let name_len: usize = after_quote
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .map(char::len_utf8)
        .sum();
    if name_len == 0 {
        return None;
    }
    let name = &after_quote[..name_len];
    let mut after_name = &after_quote[name_len..];
    if let Some(q) = quote {
        after_name = after_name.strip_prefix(q)?;
    }
    // `\s*\n`: trailing horizontal whitespace before the header's newline.
    let after_ws = after_name.trim_start_matches(|c: char| c.is_whitespace() && c != '\n');
    let body_region = after_ws.strip_prefix('\n')?;
    let suffix = format!("\n{name}");
    let body = body_region.strip_suffix(&suffix)?;
    Some(body)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_ok(input: &str) -> Vec<Hunk> {
        parse(input).unwrap_or_else(|error| panic!("{}", error.message()))
    }

    fn chunk(old: &[&str], new: &[&str]) -> UpdateFileChunk {
        UpdateFileChunk {
            old_lines: old.iter().map(|line| line.to_string()).collect(),
            new_lines: new.iter().map(|line| line.to_string()).collect(),
            change_context: None,
            end_of_file: false,
        }
    }

    #[test]
    fn parses_add_update_and_delete_hunks() {
        let hunks = parse_ok(
            "*** Begin Patch\n*** Add File: add.txt\n+added\n*** Update File: update.txt\n@@ section\n-old\n+new\n*** Delete File: delete.txt\n*** End Patch",
        );
        assert_eq!(
            hunks,
            vec![
                Hunk::Add { path: "add.txt".into(), contents: "added\n".into() },
                Hunk::Update {
                    path: "update.txt".into(),
                    move_path: None,
                    chunks: vec![UpdateFileChunk {
                        old_lines: vec!["old".into()],
                        new_lines: vec!["new".into()],
                        change_context: Some("section".into()),
                        end_of_file: false,
                    }],
                },
                Hunk::Delete { path: "delete.txt".into() },
            ]
        );
    }

    #[test]
    fn parses_an_empty_patch() {
        assert_eq!(parse_ok("*** Begin Patch\n*** End Patch"), Vec::<Hunk>::new());
    }

    #[test]
    fn keeps_a_final_empty_plus_line_of_an_added_file() {
        let add = |lines: &str| parse_ok(&format!("*** Begin Patch\n*** Add File: a.md\n{lines}*** End Patch"));
        assert_eq!(add("+# Title\n+\n"), vec![Hunk::Add { path: "a.md".into(), contents: "# Title\n\n".into() }]);
        assert_eq!(add("+\n"), vec![Hunk::Add { path: "a.md".into(), contents: "\n".into() }]);
        assert_eq!(add(""), vec![Hunk::Add { path: "a.md".into(), contents: String::new() }]);
    }

    #[test]
    fn ignores_a_codex_environment_preamble() {
        assert_eq!(
            parse_ok("*** Begin Patch\n*** Environment ID: remote\n*** Add File: file.txt\n+content\n*** End Patch"),
            vec![Hunk::Add { path: "file.txt".into(), contents: "content\n".into() }]
        );
    }

    #[test]
    fn parses_a_file_move() {
        assert_eq!(
            parse_ok("*** Begin Patch\n*** Update File: old.txt\n*** Move to: new.txt\n@@\n-old\n+new\n*** End Patch"),
            vec![Hunk::Update {
                path: "old.txt".into(),
                move_path: Some("new.txt".into()),
                chunks: vec![chunk(&["old"], &["new"])],
            }]
        );
    }

    #[test]
    fn identifies_the_missing_patch_boundary() {
        assert_eq!(
            parse("This is not a valid patch").unwrap_err().message(),
            "The first line of the patch must be '*** Begin Patch'"
        );
        assert_eq!(
            parse("*** Begin Patch\n*** Add File: add.txt\n+added").unwrap_err().message(),
            "The last line of the patch must be '*** End Patch'"
        );
        assert_eq!(
            parse("extra\n*** Begin Patch\n*** End Patch").unwrap_err().message(),
            "The first line of the patch must be '*** Begin Patch'"
        );
        assert_eq!(
            parse("*** Begin Patch\n*** Add File: add.txt\n+added\n*** End Patch\nextra").unwrap_err().message(),
            "The last line of the patch must be '*** End Patch'"
        );
    }

    #[test]
    fn allows_whitespace_around_markers_and_crlf() {
        assert_eq!(
            parse_ok("*** Begin Patch\n*** Add File: add.txt\n+added\n*** End Patch\n \t\n"),
            vec![Hunk::Add { path: "add.txt".into(), contents: "added\n".into() }]
        );
        assert_eq!(
            parse_ok(" *** Begin Patch\n  *** Update File: foo.txt\n@@\n-old\n+new\n*** End Patch "),
            vec![Hunk::Update { path: "foo.txt".into(), move_path: None, chunks: vec![chunk(&["old"], &["new"])] }]
        );
        assert_eq!(
            parse_ok("*** Begin Patch\r\n*** Update File: file.txt\r\n@@\r\n-old\r\n+new\r\n*** End Patch\r\n"),
            vec![Hunk::Update { path: "file.txt".into(), move_path: None, chunks: vec![chunk(&["old"], &["new"])] }]
        );
        // An extra carriage return is kept.
        assert_eq!(
            parse_ok("*** Begin Patch\r\n*** Update File: file.txt\r\n@@\r\n-old\r\r\n+new\r\n*** End Patch\r\n"),
            vec![Hunk::Update {
                path: "file.txt".into(),
                move_path: None,
                chunks: vec![chunk(&["old\r"], &["new"])],
            }]
        );
    }

    #[test]
    fn strips_heredoc_wrappers_and_rejects_malformed_ones() {
        let patch = "*** Begin Patch\n*** Add File: add.txt\n+added\n*** End Patch";
        let expected = vec![Hunk::Add { path: "add.txt".into(), contents: "added\n".into() }];
        assert_eq!(parse_ok(&format!("cat <<'EOF'\n{patch}\nEOF")), expected);
        assert_eq!(parse_ok(&format!("<<EOF\n{patch}\nEOF")), expected);
        assert_eq!(parse_ok(&format!("<<'EOF'\n{patch}\nEOF")), expected);
        assert_eq!(parse_ok(&format!("<<\"EOF\"\n{patch}\nEOF")), expected);
        assert_eq!(
            parse(&format!("<<\"EOF'\n{patch}\nEOF")).unwrap_err().message(),
            "The first line of the patch must be '*** Begin Patch'"
        );
        assert_eq!(
            parse("<<EOF\n*** Begin Patch\n*** Add File: add.txt\n+added\nEOF").unwrap_err().message(),
            "The last line of the patch must be '*** End Patch'"
        );
    }

    #[test]
    fn preserves_the_end_of_file_marker() {
        assert_eq!(
            parse_ok("*** Begin Patch\n*** Update File: file.txt\n@@\n+quux\n*** End of File\n\n*** End Patch"),
            vec![Hunk::Update {
                path: "file.txt".into(),
                move_path: None,
                chunks: vec![UpdateFileChunk {
                    old_lines: vec![],
                    new_lines: vec!["quux".into()],
                    change_context: None,
                    end_of_file: true,
                }],
            }]
        );
        assert_eq!(
            parse_ok("*** Begin Patch\n*** Update File: file.txt\n*** End of File\n@@\n-old\n+new\n*** End Patch"),
            vec![Hunk::Update { path: "file.txt".into(), move_path: None, chunks: vec![chunk(&["old"], &["new"])] }]
        );
        assert_eq!(
            parse_ok("*** Begin Patch\n*** Update File: old.txt\n*** End of File\n*** Move to: new.txt\n@@\n-old\n+new\n*** End Patch"),
            vec![Hunk::Update {
                path: "old.txt".into(),
                move_path: Some("new.txt".into()),
                chunks: vec![chunk(&["old"], &["new"])],
            }]
        );
    }

    #[test]
    fn keeps_indented_markers_as_context_and_bare_empty_lines() {
        let hunks = parse_ok(
            "*** Begin Patch\n*** Update File: a.txt\n@@\n-old a\n+new a\n *** Update File: b.txt\n@@\n-old b\n+new b\n*** End Patch",
        );
        assert_eq!(
            hunks,
            vec![Hunk::Update {
                path: "a.txt".into(),
                move_path: None,
                chunks: vec![
                    chunk(&["old a", "*** Update File: b.txt"], &["new a", "*** Update File: b.txt"]),
                    chunk(&["old b"], &["new b"]),
                ],
            }]
        );
        let hunks = parse_ok(
            "*** Begin Patch\n*** Update File: file.txt\n@@\n context before\n\n context after\n*** End Patch",
        );
        assert_eq!(
            hunks,
            vec![Hunk::Update {
                path: "file.txt".into(),
                move_path: None,
                chunks: vec![chunk(&["context before", "", "context after"], &["context before", "", "context after"])],
            }]
        );
        assert_eq!(
            parse_ok("*** Begin Patch\n*** Update File: file.txt\n@@   section\n-old\n+new\n*** End Patch"),
            vec![Hunk::Update {
                path: "file.txt".into(),
                move_path: None,
                chunks: vec![UpdateFileChunk {
                    old_lines: vec!["old".into()],
                    new_lines: vec!["new".into()],
                    change_context: Some("  section".into()),
                    end_of_file: false,
                }],
            }]
        );
    }

    #[test]
    fn rejects_invalid_add_delete_and_update_lines() {
        assert_eq!(
            parse("*** Begin Patch\n*** Add File: file.txt\nbad\n*** End Patch").unwrap_err().message(),
            "Invalid hunk at line 3: Invalid Add File line for 'file.txt': expected a line starting with '+', got 'bad'"
        );
        assert_eq!(
            parse("*** Begin Patch\n*** Delete File: file.txt\nbad\n*** End Patch").unwrap_err().message(),
            "Invalid hunk at line 3: Unexpected line after Delete File 'file.txt': 'bad'. Delete hunks do not contain body lines"
        );
        assert!(parse("*** Begin Patch\n*** Delete File: file.txt\n*** Frobnicate File: next.txt\n*** End Patch")
            .unwrap_err()
            .message()
            .starts_with("Invalid hunk at line 3: '*** Frobnicate File: next.txt' is not a valid hunk header"));
        assert_eq!(
            parse("*** Begin Patch\n*** Update File: file.txt\n@@\n-old\nbad\n*** End Patch").unwrap_err().message(),
            "Invalid hunk at line 5: Expected update hunk to start with a @@ context marker, got: 'bad'"
        );
        assert!(parse("*** Begin Patch\n*** Update File: file.txt\n@@foo\n*** End Patch")
            .unwrap_err()
            .message()
            .starts_with("Invalid hunk at line 3: Unexpected line found in update hunk: '@@foo'"));
    }

    #[test]
    fn rejects_empty_update_hunks_and_chunks() {
        assert_eq!(
            parse("*** Begin Patch\n*** Update File: file.txt\n*** End Patch").unwrap_err().message(),
            "Invalid hunk at line 2: Update file hunk for path 'file.txt' is empty"
        );
        assert_eq!(
            parse("*** Begin Patch\n*** Update File: old.txt\n*** Move to: new.txt\n*** Delete File: other.txt\n*** End Patch")
                .unwrap_err()
                .message(),
            "Invalid hunk at line 2: Update file hunk for path 'old.txt' is empty"
        );
        assert_eq!(
            parse("*** Begin Patch\n*** Update File: file.txt\n@@\n*** End Patch").unwrap_err().message(),
            "Invalid hunk at line 4: Update hunk does not contain any lines"
        );
        assert!(parse("*** Begin Patch\n*** Update File: file.txt\n@@\n@@\n-old\n+new\n*** End Patch")
            .unwrap_err()
            .message()
            .starts_with("Invalid hunk at line 4: Unexpected line found in update hunk: '@@'"));
        assert!(parse("*** Begin Patch\n*** Update File: file.txt\n@@\n*** Update File: other.txt\n@@\n-old\n+new\n*** End Patch")
            .unwrap_err()
            .message()
            .starts_with("Invalid hunk at line 4: Unexpected line found in update hunk: '*** Update File: other.txt'"));
    }

    #[test]
    fn rejects_invalid_and_pathless_headers() {
        assert_eq!(
            parse("*** Begin Patch\n*** Frobnicate File: foo\n*** End Patch").unwrap_err().message(),
            "Invalid hunk at line 2: '*** Frobnicate File: foo' is not a valid hunk header. Valid hunk headers: '*** Add File: {path}', '*** Delete File: {path}', '*** Update File: {path}'"
        );
        assert_eq!(
            parse("*** Begin Patch\n*** Add File:\n*** End Patch").unwrap_err().message(),
            "Invalid hunk at line 2: '*** Add File:' is not a valid hunk header. Valid hunk headers: '*** Add File: {path}', '*** Delete File: {path}', '*** Update File: {path}'"
        );
        assert_eq!(
            parse("*** Begin Patch\n*** Update File: old.txt\n*** Move to: \n@@\n-old\n+new\n*** End Patch")
                .unwrap_err()
                .message(),
            "Invalid hunk at line 3: Move destination for 'old.txt' must not be empty"
        );
    }

    #[test]
    fn derive_matches_the_ts_behaviour() {
        // Fuzzy line update preserving BOM.
        let update = derive("update.txt", &[chunk(&["  old   "], &["new"])], "\u{FEFF}old\n").unwrap();
        assert_eq!(update, FileUpdate { content: "new\n".into(), bom: true });
        assert_eq!(join_bom(&update.content, update.bom), "\u{FEFF}new\n");

        // Multiple chunks.
        assert_eq!(
            derive(
                "update.txt",
                &[chunk(&["line 2"], &["LINE 2"]), chunk(&["line 4"], &["LINE 4"])],
                "line 1\nline 2\nline 3\nline 4\n"
            )
            .unwrap()
            .content,
            "line 1\nLINE 2\nline 3\nLINE 4\n"
        );

        // Equal-offset insertions keep order.
        for original in ["", "original\n"] {
            let chunks = vec![chunk(&[], &["first"]), chunk(&[], &["second", "third"])];
            let expected = FileUpdate { content: format!("{original}first\nsecond\nthird\n"), bom: false };
            assert_eq!(derive("update.txt", &chunks, original).unwrap(), expected);
            assert_eq!(derive("update.txt", &chunks, original).unwrap(), expected);
        }

        // Pure addition after an earlier replacement.
        assert_eq!(
            derive(
                "update.txt",
                &[chunk(&[], &["after-context", "second-line"]), chunk(&["line1", "line2", "line3"], &["line1", "line2-replacement"])],
                "line1\nline2\nline3\n"
            )
            .unwrap()
            .content,
            "line1\nline2-replacement\nafter-context\nsecond-line\n"
        );

        // Empty files get a trailing newline; trailing blank lines are kept.
        assert_eq!(derive("empty.txt", &[chunk(&[], &["First line"])], "").unwrap().content, "First line\n");
        assert_eq!(derive("no-newline.txt", &[chunk(&["old"], &["new"])], "old").unwrap().content, "new\n");
        assert_eq!(derive("untouched.txt", &[], "a\n\n").unwrap().content, "a\n\n");
        assert_eq!(derive("update.txt", &[chunk(&["a"], &["b"])], "a\n\n").unwrap().content, "b\n\n");
        assert_eq!(derive("multiple.txt", &[chunk(&["a"], &["b"])], "a\n\n\n").unwrap().content, "b\n\n\n");
    }

    #[test]
    fn derive_uses_change_context_and_fuzzy_matching() {
        let mut with_context = chunk(&["x=10"], &["x=11"]);
        with_context.change_context = Some("fn b".into());
        assert_eq!(
            derive("update.txt", &[with_context], "fn a\nx=10\nfn b\nx=10\n").unwrap().content,
            "fn a\nx=10\nfn b\nx=11\n"
        );
        assert_eq!(derive("leading.txt", &[chunk(&["line"], &["next"])], "  line\n").unwrap().content, "next\n");
        assert_eq!(derive("trailing.txt", &[chunk(&["line"], &["next"])], "line  \n").unwrap().content, "next\n");
        assert_eq!(
            derive("unicode.txt", &[chunk(&["He said \"hello\""], &["He said \"hi\""])], "He said \u{201c}hello\u{201d}\n")
                .unwrap()
                .content,
            "He said \"hi\"\n"
        );
        assert_eq!(
            derive("minus.txt", &[chunk(&["value - 1"], &["value - 2"])], "value \u{2212} 1\n").unwrap().content,
            "value - 2\n"
        );
        assert_eq!(
            derive("spaces.txt", &[chunk(&["hello world"], &["hello there"])], "hello\u{00A0}world\n").unwrap().content,
            "hello there\n"
        );
        assert!(derive("ellipsis.txt", &[chunk(&["wait..."], &["done"])], "wait\u{2026}\n")
            .unwrap_err()
            .contains("Failed to find expected lines"));

        // NFC canonical equivalence without rewriting the rest of the file.
        let mut nfc = chunk(&["the\u{0301}"], &["tea"]);
        nfc.change_context = Some("café".into());
        assert_eq!(
            derive("coffee.txt", &[nfc], "cafe\u{0301}\nthé\n").unwrap().content,
            "cafe\u{0301}\ntea\n"
        );

        // A later exact match beats an earlier normalized match.
        assert_eq!(
            derive(
                "quotes.txt",
                &[chunk(&["He said \"hello\""], &["He said \"goodbye\""])],
                "He said \u{201c}hello\u{201d}\nmiddle\nHe said \"hello\"\n"
            )
            .unwrap()
            .content,
            "He said \u{201c}hello\u{201d}\nmiddle\nHe said \"goodbye\"\n"
        );
    }

    #[test]
    fn derive_anchors_end_of_file_and_reports_misses() {
        let mut eof = chunk(&["marker", "end"], &["marker changed", "end"]);
        eof.end_of_file = true;
        assert_eq!(
            derive("update.txt", &[eof], "marker\nmiddle\nmarker\nend\n").unwrap().content,
            "marker\nmiddle\nmarker changed\nend\n"
        );
        let mut no_fallback = chunk(&["marker", "end"], &["changed", "end"]);
        no_fallback.end_of_file = true;
        assert!(derive("update.txt", &[no_fallback], "marker\nend\nmiddle\n")
            .unwrap_err()
            .contains("Failed to find expected lines"));
        assert_eq!(
            derive("update.txt", &[chunk(&[""], &["added"])], "content\n").unwrap_err(),
            "Failed to find an expected blank line in update.txt"
        );
    }
}
