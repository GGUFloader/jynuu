//! Small text helpers shared by the planner and the tools.
//!
//! The planner is the only gate to tool execution, and a 12B model asked for
//! JSON sometimes wraps it in prose or a code fence. Extracting the first
//! balanced object is more forgiving than a regex and still deterministic.

use serde_json::Value;

/// The first balanced JSON object in `text`, ignoring braces inside strings.
pub fn extract_json_str(text: &str) -> Option<&str> {
    let bytes = text.as_bytes();
    let start = text.find('{')?;
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for (offset, byte) in bytes.iter().enumerate().skip(start) {
        let ch = *byte as char;
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => depth += 1,
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(&text[start..=offset]);
                }
            }
            _ => {}
        }
    }
    None
}

pub fn extract_json(text: &str) -> Option<Value> {
    extract_json_str(text).and_then(|json| serde_json::from_str(json).ok())
}

/// Remove a ```json fence, if the whole reply is one.
pub fn strip_code_fence(text: &str) -> String {
    let trimmed = text.trim();
    if !trimmed.starts_with("```") {
        return trimmed.to_string();
    }
    let body = trimmed.trim_start_matches("```");
    let body = body.split_once('\n').map(|(_, rest)| rest).unwrap_or(body);
    body.trim_end_matches("```").trim().to_string()
}

/// Clip to a character budget on a word boundary where possible.
pub fn clip(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max_chars).collect();
    if let Some(at) = out.rfind(char::is_whitespace) {
        if at > max_chars / 2 {
            out.truncate(at);
        }
    }
    out.push_str("\n...[truncated]");
    out
}

/// Keep the start and the end of a long text, marking the middle that was cut.
///
/// A command that fails usually says why on its last lines. Clipping only the
/// start loses the one line the model needs, so this keeps about half the
/// budget at each end. The marker names the cut so the reader knows the middle
/// is missing rather than continuous.
pub fn clip_ends(text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars {
        return text.to_string();
    }
    let marker = "\n...[truncated]...\n";
    let budget = max_chars.saturating_sub(marker.chars().count());
    if budget == 0 {
        return text.chars().take(max_chars).collect();
    }
    let head_budget = budget / 2;
    let tail_budget = budget - head_budget;

    let mut head: Vec<char> = text.chars().take(head_budget).collect();
    if let Some(at) = head.iter().rposition(|ch| ch.is_whitespace()) {
        if at > head.len() / 2 {
            head.truncate(at);
        }
    }
    let mut tail: Vec<char> = text.chars().skip(total - tail_budget).collect();
    if let Some(at) = tail.iter().position(|ch| ch.is_whitespace()) {
        if at < tail.len() / 2 {
            tail.drain(..=at);
        }
    }
    let head: String = head.into_iter().collect();
    let tail: String = tail.into_iter().collect();
    format!("{head}{marker}{tail}")
}

/// The first `limit` lines, with a note saying how many were left out.
pub fn head_lines(text: &str, limit: usize) -> String {
    let mut out = String::new();
    for (index, line) in text.lines().enumerate() {
        if index >= limit {
            out.push_str(&format!("\n...[{} more lines]", text.lines().count() - limit));
            break;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_is_found_inside_prose_and_fences() {
        let text = "Sure.\n```json\n{\"goal\":\"g\",\"steps\":[{\"description\":\"d\"}]}\n```";
        let value = extract_json(text).unwrap();
        assert_eq!(value["goal"], "g");
    }

    #[test]
    fn braces_in_strings_do_not_close_the_object() {
        let text = r#"{"goal":"use {braces}","steps":[]}"#;
        assert_eq!(extract_json_str(text), Some(text));
    }

    #[test]
    fn an_unbalanced_reply_is_not_json() {
        assert!(extract_json("{\"goal\": \"unfinished\"").is_none());
    }

    #[test]
    fn clip_ends_keeps_both_ends_within_the_budget() {
        let text = (1..=500)
            .map(|n| format!("line {n}"))
            .collect::<Vec<_>>()
            .join("\n");
        let clipped = clip_ends(&text, 400);
        assert!(clipped.chars().count() <= 400, "{}", clipped.chars().count());
        assert!(clipped.starts_with("line 1\n"), "{clipped}");
        assert!(clipped.contains("line 500"), "the tail survives: {clipped}");
        assert!(clipped.contains("[truncated]"), "{clipped}");
        assert!(!clipped.contains("line 250"), "the middle is cut: {clipped}");
        assert_eq!(clip_ends("short", 400), "short");
    }
}
