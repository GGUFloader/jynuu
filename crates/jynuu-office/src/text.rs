//! Typography: what a word processor does to typed text on the way in.
//!
//! Straight quotes to curly ones, `--` to an em dash, `...` to an ellipsis.
//! Conservative on purpose: only conventions that are unambiguous in English
//! prose, and nothing that would touch a number, a path or a piece of code.

/// Typeset a run of prose.
pub fn typeset(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut double_open = true;
    let mut single_open = true;
    let mut index = 0;
    while index < chars.len() {
        let ch = chars[index];
        if ch == '-' && chars.get(index + 1) == Some(&'-') {
            out.push('\u{2014}');
            index += 2;
            continue;
        }
        if ch == '.' && chars.get(index + 1) == Some(&'.') && chars.get(index + 2) == Some(&'.') {
            out.push('\u{2026}');
            index += 3;
            continue;
        }
        match ch {
            '"' => {
                out.push(if double_open { '\u{201c}' } else { '\u{201d}' });
                double_open = !double_open;
            }
            '\'' => {
                let previous = if index == 0 { ' ' } else { chars[index - 1] };
                if previous.is_alphanumeric() {
                    out.push('\u{2019}');
                } else {
                    out.push(if single_open { '\u{2018}' } else { '\u{2019}' });
                    single_open = !single_open;
                }
            }
            other => out.push(other),
        }
        index += 1;
    }
    out
}

/// `1.`, `2)`, `3:` at the start of a line: how a model writes a numbered list
/// inside one string.
pub fn strip_number_marker(line: &str) -> Option<&str> {
    let trimmed = line.trim_start();
    let digits: String = trimmed.chars().take_while(|ch| ch.is_ascii_digit()).collect();
    if digits.is_empty() {
        return None;
    }
    let rest = trimmed[digits.len()..].trim_start();
    let rest = rest.strip_prefix(['.', ')', ']', ':'])?;
    Some(rest.trim_start())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quotes_become_curly_and_apostrophes_close() {
        assert_eq!(typeset("don't say \"hi\""), "don\u{2019}t say \u{201c}hi\u{201d}");
    }

    #[test]
    fn a_double_hyphen_is_an_em_dash() {
        assert_eq!(typeset("one -- two"), "one \u{2014} two");
    }

    #[test]
    fn a_list_marker_is_stripped_only_when_it_is_one() {
        assert_eq!(strip_number_marker("1. First"), Some("First"));
        assert_eq!(strip_number_marker("2026 was good"), None);
    }
}
