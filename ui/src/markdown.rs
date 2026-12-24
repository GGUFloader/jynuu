//! Markdown to HTML, for the reply body and a thought.
//!
//! The model writes Markdown, so rendering it as plain text loses lists and
//! code blocks. `pulldown-cmark` is used with tables, strikethrough and task
//! lists enabled.
//!
//! Two renderings exist because two kinds of text arrive. A reply is ordinary
//! Markdown: a single newline is a space. A thought is written one line at a
//! time, so a single newline there is a real line break. Both wrap a fenced
//! code block in a labelled panel (`.code-panel` with a `.code-lang` header)
//! and turn an inline code span that names a file into a file chip, because a
//! reader scanning a wall of thought needs to see where the code starts.
//!
//! Raw HTML is *not* passed through, and that takes an explicit filter.
//! `pulldown-cmark` has no option that turns it off: `Options::empty()` still
//! emits `Event::Html` for anything that looks like a tag, and the reply is
//! inserted with `inner_html`, so a `<script>` in a model's answer - or in a
//! file the model read and quoted - ran in this app's origin. This module used
//! to claim the opposite in a comment while doing nothing about it.

use pulldown_cmark::{html, CodeBlockKind, Event, Options, Parser, Tag, TagEnd};

/// Render a reply: ordinary Markdown, soft line breaks stay spaces.
pub fn to_html(markdown: &str) -> String {
    render(markdown, Breaks::Soft)
}

/// Render a thought: a single newline is a line break, and the result keeps
/// the same labels (code panels, inline code, file chips) as a reply.
pub fn thought_to_html(markdown: &str) -> String {
    render(markdown, Breaks::Hard)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Breaks {
    Soft,
    Hard,
}

fn render(markdown: &str, breaks: Breaks) -> String {
    let mut options = Options::empty();
    options.insert(Options::ENABLE_TABLES);
    options.insert(Options::ENABLE_STRIKETHROUGH);
    options.insert(Options::ENABLE_TASKLISTS);
    let mut events: Vec<Event> = Vec::new();
    // A code block is buffered until its end so a JSON block can be indented
    // for the reader. The block is still emitted through pulldown's own
    // renderer, so escaping and `<pre><code class="language-...">` stay its job.
    let mut pending: Option<(CodeBlockKind, String)> = None;
    for event in Parser::new_ext(markdown, options) {
        if let Some((_, body)) = pending.as_mut() {
            match event {
                Event::Text(text) => {
                    body.push_str(&text);
                    continue;
                }
                Event::End(TagEnd::CodeBlock) => {
                    let (kind, body) = pending.take().unwrap_or((CodeBlockKind::Indented, String::new()));
                    let info = match &kind {
                        CodeBlockKind::Fenced(info) => info.as_ref(),
                        CodeBlockKind::Indented => "",
                    };
                    events.push(Event::Html(code_panel_open(info).into()));
                    let display = pretty_code_body(info, body);
                    events.push(Event::Start(Tag::CodeBlock(kind)));
                    events.push(Event::Text(display.into()));
                    events.push(Event::End(TagEnd::CodeBlock));
                    events.push(Event::Html("</div>".into()));
                    continue;
                }
                _ => continue,
            }
        }
        let event = match event {
            // Raw HTML becomes text, so it renders as the characters the model
            // wrote. Markdown's own output - `<em>`, `<code>`, `<table>` - is
            // emitted by the renderer and is unaffected.
            Event::Html(raw) | Event::InlineHtml(raw) => Event::Text(raw),
            Event::SoftBreak if breaks == Breaks::Hard => Event::HardBreak,
            Event::Start(Tag::CodeBlock(kind)) => {
                pending = Some((kind, String::new()));
                continue;
            }
            Event::Code(code) if is_file_ref(&code) => {
                events.push(Event::Html(
                    format!(
                        "<code class=\"file-ref\"><svg class=\"file-ref-icon\" width=\"12\" height=\"12\" viewBox=\"0 0 24 24\" fill=\"none\" aria-hidden=\"true\"><path d=\"M7 3h7l4 4v14H7V3z\" stroke=\"currentColor\" stroke-width=\"2\" stroke-linejoin=\"round\"></path><path d=\"M14 3v4h4\" stroke=\"currentColor\" stroke-width=\"2\" stroke-linecap=\"round\"></path></svg>{}</code>",
                        escape(&code)
                    )
                    .into(),
                ));
                continue;
            }
            other => other,
        };
        events.push(event);
    }
    if let Some((kind, body)) = pending {
        // A stream that ends mid-fence: render what arrived as a panel too.
        let info = match &kind {
            CodeBlockKind::Fenced(info) => info.as_ref(),
            CodeBlockKind::Indented => "",
        };
        events.push(Event::Html(code_panel_open(info).into()));
        events.push(Event::Start(Tag::CodeBlock(kind)));
        events.push(Event::Text(body.into()));
        events.push(Event::End(TagEnd::CodeBlock));
        events.push(Event::Html("</div>".into()));
    }
    let mut output = String::with_capacity(markdown.len() + 128);
    html::push_html(&mut output, events.into_iter());
    output
}

/// The opening of a code panel: a labelled header that wraps the `<pre>`.
fn code_panel_open(info: &str) -> String {
    format!(
        "<div class=\"code-panel\"><div class=\"code-head\"><span class=\"code-lang\">{}</span></div>",
        escape(&language_label(info))
    )
}

/// A fenced block as a complete, escaped code panel. The live "Writing"
/// panel and the plan draft use this directly: their text is code or JSON in
/// flight, not Markdown, so it must never be parsed as prose.
pub fn code_panel_html(info: &str, code: &str) -> String {
    let token = info
        .split(|c: char| c.is_whitespace() || c == ',')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    let class = if !token.is_empty()
        && token.len() <= 20
        && token.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '#' | '.'))
    {
        format!(" class=\"language-{}\"", escape(&token))
    } else {
        String::new()
    };
    format!(
        "<div class=\"code-panel\"><div class=\"code-head\"><span class=\"code-lang\">{}</span></div><pre><code{}>{}</code></pre></div>",
        escape(&language_label(info)),
        class,
        escape(code)
    )
}

/// Indent a JSON fence for the reader (one long minified line becomes readable
/// structure, key order kept); leave every other block alone.
fn pretty_code_body(info: &str, body: String) -> String {
    let token = info
        .split(|c: char| c.is_whitespace() || c == ',')
        .next()
        .unwrap_or("");
    if !token.eq_ignore_ascii_case("json") {
        return body;
    }
    let trimmed = body.trim();
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        pretty_json_lenient(trimmed)
    } else {
        body
    }
}

/// Indent JSON-like text even while it is still streaming and not valid JSON
/// yet: each brace, bracket and comma starts a new line, strings are copied
/// verbatim. Used for the live "Writing" panel and the plan draft so a call's
/// JSON reads as a structure instead of one continuous line.
pub fn pretty_json_lenient(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + text.len() / 2);
    let mut indent = 0usize;
    let mut in_string = false;
    let mut escape_next = false;
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_string {
            out.push(ch);
            if escape_next {
                escape_next = false;
            } else if ch == '\\' {
                escape_next = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => {
                in_string = true;
                out.push(ch);
            }
            '{' | '[' => {
                out.push(ch);
                let closing = if ch == '{' { '}' } else { ']' };
                // `{}` and `[]` stay on one line, even with whitespace between.
                let mut look = chars.clone();
                let mut empty = false;
                while let Some(&next) = look.peek() {
                    if next.is_whitespace() {
                        look.next();
                    } else if next == closing {
                        empty = true;
                        break;
                    } else {
                        break;
                    }
                }
                if empty {
                    while let Some(next) = chars.next() {
                        if next == closing {
                            break;
                        }
                    }
                    out.push(closing);
                } else {
                    indent += 1;
                    out.push('\n');
                    push_indent(&mut out, indent);
                }
            }
            '}' | ']' => {
                indent = indent.saturating_sub(1);
                while out.ends_with(' ') || out.ends_with('\n') {
                    out.pop();
                }
                out.push('\n');
                push_indent(&mut out, indent);
                out.push(ch);
            }
            ',' => {
                out.push(',');
                out.push('\n');
                push_indent(&mut out, indent);
            }
            ':' => {
                out.push(':');
                out.push(' ');
            }
            c if c.is_whitespace() => {}
            other => out.push(other),
        }
    }
    out.trim().to_string()
}

fn push_indent(out: &mut String, indent: usize) {
    for _ in 0..indent {
        out.push_str("  ");
    }
}

/// Escape text that is inserted as raw HTML by this module.
fn escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for c in value.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            other => out.push(other),
        }
    }
    out
}

/// The label a code panel shows for a fence's info string.
///
/// The token is the first word of the fence (```` ```rust ````, or
/// ```` ```ts title ````); common languages get their proper spelling and an
/// unknown one is capitalised. No fence language means the panel says "Code".
fn language_label(info: &str) -> String {
    let token = info
        .split(|c: char| c.is_whitespace() || c == ',' || c == '{')
        .next()
        .unwrap_or("")
        .trim();
    if token.is_empty() {
        return "Code".to_string();
    }
    match token.to_ascii_lowercase().as_str() {
        "rs" | "rust" => "Rust".to_string(),
        "ts" | "typescript" => "TypeScript".to_string(),
        "tsx" => "TSX".to_string(),
        "js" | "javascript" => "JavaScript".to_string(),
        "jsx" => "JSX".to_string(),
        "py" | "python" => "Python".to_string(),
        "sh" | "bash" | "shell" | "zsh" => "Shell".to_string(),
        "ps1" | "powershell" => "PowerShell".to_string(),
        "json" => "JSON".to_string(),
        "jsonc" => "JSONC".to_string(),
        "toml" => "TOML".to_string(),
        "yaml" | "yml" => "YAML".to_string(),
        "md" | "markdown" => "Markdown".to_string(),
        "html" => "HTML".to_string(),
        "css" => "CSS".to_string(),
        "sql" => "SQL".to_string(),
        "c" => "C".to_string(),
        "cpp" | "c++" => "C++".to_string(),
        "go" => "Go".to_string(),
        "java" => "Java".to_string(),
        "text" | "txt" | "plain" => "Text".to_string(),
        other => {
            let mut chars = other.chars();
            match chars.next() {
                Some(first) => format!("{}{}", first.to_ascii_uppercase(), chars.as_str()),
                None => "Code".to_string(),
            }
        }
    }
}

/// Whether an inline code span names a file rather than a symbol or a value.
///
/// A path with a slash, or a bare name with a file extension, is a file; a
/// command, a flag or an expression is not. The rule is narrow on purpose:
/// `state.rs` and `crates/jynuu-api/src/main.rs` are files, while
/// `jynuu-server`, `[[bin]]` and `2 + 2` stay plain code chips.
fn is_file_ref(code: &str) -> bool {
    if code.is_empty()
        || code.len() > 200
        || code.contains("://")
        || code.chars().any(|c| c.is_whitespace())
    {
        return false;
    }
    if code.contains('/') || code.contains('\\') {
        return true;
    }
    let Some((stem, ext)) = code.rsplit_once('.') else {
        return false;
    };
    if stem.is_empty() || ext.is_empty() {
        return false;
    }
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "rs" | "ts"
            | "tsx"
            | "js"
            | "jsx"
            | "py"
            | "md"
            | "json"
            | "toml"
            | "yaml"
            | "yml"
            | "css"
            | "html"
            | "sh"
            | "ps1"
            | "txt"
            | "lock"
            | "csv"
            | "xml"
            | "sql"
            | "go"
            | "java"
            | "c"
            | "h"
            | "cpp"
            | "hpp"
            | "docx"
            | "xlsx"
            | "pptx"
            | "pdf"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reply is untrusted text from a model, so raw HTML is off. A script
    /// in the reply has to render as characters, not run.
    #[test]
    fn raw_html_in_a_reply_is_escaped_not_executed() {
        let html = to_html("<script>alert(1)</script>");
        assert!(!html.contains("<script>"), "{html}");
        assert!(html.contains("&lt;script&gt;"), "{html}");
    }

    /// An `onerror` attribute on an `img` is the other way in. The escaped text
    /// still *contains* the characters `onerror=alert`, so the assertion is on
    /// the tag, not the substring: what matters is that no element was emitted.
    #[test]
    fn an_event_handler_attribute_is_escaped() {
        let html = to_html("<img src=x onerror=alert(1)>");
        assert!(!html.contains("<img"), "no element was emitted: {html}");
        assert!(html.contains("&lt;img"), "it renders as text: {html}");
    }

    #[test]
    fn markdown_still_renders() {
        let html = to_html("# Title\n\n- one\n- two\n\n**bold**");
        assert!(html.contains("<h1>Title</h1>"), "{html}");
        assert!(html.contains("<li>one</li>"), "{html}");
        assert!(html.contains("<strong>bold</strong>"), "{html}");
    }

    #[test]
    fn tables_and_tasklists_are_enabled() {
        let table = to_html("| a | b |\n|---|---|\n| 1 | 2 |");
        assert!(table.contains("<table>"), "{table}");
        let task = to_html("- [x] done");
        assert!(task.contains("checkbox"), "{task}");
    }

    #[test]
    fn empty_input_is_empty_output() {
        assert_eq!(to_html(""), "");
    }

    /// A fenced block is a panel with a language label, not a bare `<pre>`.
    #[test]
    fn a_fenced_code_block_becomes_a_labelled_panel() {
        let html = to_html("```rust\nfn main() {}\n```");
        assert!(html.contains("class=\"code-panel\""), "{html}");
        assert!(html.contains("class=\"code-lang\">Rust<"), "{html}");
        assert!(html.contains("class=\"language-rust\""), "{html}");
        assert!(html.ends_with("</div>"), "the panel wraps the pre: {html}");
    }

    #[test]
    fn a_fence_without_a_language_is_labelled_code() {
        let html = to_html("```\nplain\n```");
        assert!(html.contains("class=\"code-lang\">Code<"), "{html}");
        assert!(html.contains("<pre><code>"), "{html}");
    }

    #[test]
    fn an_unknown_language_is_capitalised_not_dropped() {
        let html = to_html("```dockerfile\nFROM scratch\n```");
        assert!(html.contains("class=\"code-lang\">Dockerfile<"), "{html}");
    }

    /// A thought is written one line at a time: its single newlines are real
    /// line breaks, while a reply's stay spaces.
    #[test]
    fn a_thought_keeps_its_line_breaks() {
        let thought = thought_to_html("first line\nsecond line");
        assert!(thought.contains("<br />"), "{thought}");
        let reply = to_html("first line\nsecond line");
        assert!(!reply.contains("<br />"), "{reply}");
    }

    /// A code fence inside a thought renders the same labelled panel as in a
    /// reply, between the paragraphs around it.
    #[test]
    fn a_code_block_inside_a_thought_is_a_panel() {
        let html = thought_to_html("Read the file:\n\n```toml\n[package]\nname = \"jynuu-ui\"\n```\n\nThen edit it.");
        assert!(html.contains("<p>Read the file:</p>"), "{html}");
        assert!(html.contains("class=\"code-panel\""), "{html}");
        assert!(html.contains("class=\"code-lang\">TOML<"), "{html}");
        assert!(html.contains("<p>Then edit it.</p>"), "{html}");
    }

    /// A file name in backticks becomes a chip with an icon; a command or a
    /// flag stays a plain code span.
    #[test]
    fn an_inline_code_span_naming_a_file_becomes_a_file_chip() {
        let file = to_html("see `state.rs` and `crates/jynuu-api/src/main.rs`");
        assert!(file.contains("class=\"file-ref\""), "{file}");
        assert!(file.contains("state.rs</code>"), "{file}");
        let plain = to_html("run `jynuu-server` with `[[bin]]`");
        assert!(!plain.contains("file-ref"), "{plain}");
        assert!(plain.contains("<code>jynuu-server</code>"), "{plain}");
    }

    /// The file chip inserts its text as raw HTML, so the span's own text has
    /// to be escaped, not trusted.
    #[test]
    fn a_file_chip_escapes_its_text() {
        let html = to_html("see `a/<img>.rs`");
        assert!(!html.contains("<img"), "{html}");
        assert!(html.contains("a/&lt;img&gt;.rs"), "{html}");
    }

    /// Raw HTML inside a fence is code, not markup.
    #[test]
    fn raw_html_inside_a_code_block_stays_code() {
        let html = to_html("```html\n<script>alert(1)</script>\n```");
        assert!(!html.contains("<script>"), "{html}");
        assert!(html.contains("&lt;script&gt;"), "{html}");
    }

    /// A JSON fence written as one minified line is indented, so the reader
    /// sees keys and braces on separate lines instead of a wall of text.
    #[test]
    fn a_fenced_json_block_is_indented_for_reading() {
        let html = to_html("```json\n{\"tool\":\"shell\",\"parameters\":{\"command\":\"dir\"}}\n```");
        assert!(html.contains("class=\"code-lang\">JSON<"), "{html}");
        assert!(html.contains("class=\"language-json\""), "{html}");
        assert!(html.contains("{\n  \"tool\": \"shell\",\n  \"parameters\": {\n    \"command\": \"dir\"\n  }\n}"), "{html}");
    }

    /// The live preview formatter must survive a partial stream: a cut-off
    /// value still gets line breaks and never panics.
    #[test]
    fn lenient_json_indents_complete_and_partial_text() {
        let complete = pretty_json_lenient("{\"a\":1,\"b\":[2,3],\"c\":{}}");
        assert_eq!(complete, "{\n  \"a\": 1,\n  \"b\": [\n    2,\n    3\n  ],\n  \"c\": {}\n}");
        let partial = pretty_json_lenient("{\"tool\":\"shell\",\"parameters\":{\"command\":\"Get-Child");
        assert!(partial.starts_with("{\n  \"tool\": \"shell\",\n  \"parameters\": {\n    \"command\": \"Get-Child"), "{partial}");
    }

    /// Braces and commas inside a string are text, not structure.
    #[test]
    fn lenient_json_leaves_string_contents_alone() {
        let text = pretty_json_lenient("{\"text\":\"a, b } { \\\"quoted\\\"\"}");
        assert!(text.contains("\"a, b } { \\\"quoted\\\"\""), "{text}");
        assert!(text.lines().count() >= 3, "{text}");
    }

    #[test]
    fn code_panel_html_escapes_and_labels_the_code() {
        let html = code_panel_html("html", "<div onclick=\"x\">hi</div>");
        assert!(html.contains("class=\"code-panel\""), "{html}");
        assert!(html.contains("class=\"code-lang\">HTML<"), "{html}");
        assert!(html.contains("class=\"language-html\""), "{html}");
        assert!(!html.contains("<div onclick"), "the code is escaped: {html}");
        assert!(html.contains("&lt;div onclick=&quot;x&quot;&gt;"), "{html}");
        let plain = code_panel_html("", "fn main() {}");
        assert!(plain.contains("class=\"code-lang\">Code<"), "{plain}");
    }
}
