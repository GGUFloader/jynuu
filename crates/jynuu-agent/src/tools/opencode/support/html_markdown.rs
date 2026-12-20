//! Port of OpenCode `tool/html-markdown.ts`: converts HTML into Markdown with
//! bounded output, the same escaping, whitespace, link, table, list and code
//! fence rules as the TypeScript source.

use super::html::{parse_html, Attrs, HtmlSink};

pub const MAX_MARKDOWN_BYTES: usize = 5 * 1024 * 1024;
const CONTENT_BYTES: usize = MAX_MARKDOWN_BYTES - 64 * 1024;

const OMITTED: &[&str] = &[
    "script", "style", "noscript", "iframe", "object", "embed", "meta", "link", "template",
];

const BLOCKS: &[&str] = &[
    "address",
    "article",
    "aside",
    "details",
    "dialog",
    "div",
    "dl",
    "fieldset",
    "figcaption",
    "figure",
    "footer",
    "form",
    "header",
    "main",
    "nav",
    "p",
    "section",
    "summary",
];

#[derive(Debug, Clone)]
enum Chunk {
    Text(String),
    Raw(String),
}

impl Chunk {
    fn text(&self) -> &str {
        match self {
            Chunk::Text(value) | Chunk::Raw(value) => value,
        }
    }
}

#[derive(Debug, Clone, Default)]
struct Frame {
    suppressed: bool,
    link: Option<usize>,
    suspended_link: Option<usize>,
    marker: Option<usize>,
    code: Option<usize>,
    link_code: Option<usize>,
    resumed_code: Option<usize>,
    list: Option<usize>,
    item: Option<usize>,
    table: Option<usize>,
    cell: Option<usize>,
    caption: Option<usize>,
    details: Option<usize>,
}

#[derive(Debug, Clone)]
struct Link {
    href: String,
    title: Option<String>,
}

#[derive(Debug, Clone)]
struct Marker {
    index: isize,
    block: usize,
    leading_space: bool,
    previous: Option<usize>,
}

#[derive(Debug, Clone)]
struct Code {
    inline: bool,
    text: String,
    language: Option<String>,
}

#[derive(Debug, Clone)]
struct List {
    ordered: bool,
    next: i64,
    previous: Option<usize>,
}

#[derive(Debug, Clone)]
struct Item {
    indent: String,
    previous: Option<usize>,
}

#[derive(Debug, Clone)]
struct Table {
    start: usize,
    rows: Vec<Vec<String>>,
    row: Option<Vec<String>>,
    caption: Option<String>,
    fallback: bool,
    previous: Option<usize>,
}

#[derive(Debug, Clone)]
struct Cell {
    start: usize,
}

#[derive(Debug, Clone)]
struct Caption {
    start: usize,
}

#[derive(Debug, Clone)]
struct Details {
    open: bool,
    summary: bool,
    previous: Option<usize>,
}

fn is_omitted(name: &str) -> bool {
    OMITTED.contains(&name)
}

fn is_block(name: &str) -> bool {
    BLOCKS.contains(&name)
}

fn is_heading(name: &str) -> bool {
    let bytes = name.as_bytes();
    bytes.len() == 2 && bytes[0] == b'h' && (b'1'..=b'6').contains(&bytes[1])
}

fn inline_marker(name: &str) -> Option<&'static str> {
    match name {
        "strong" | "b" => Some("**"),
        "em" | "i" => Some("*"),
        "s" | "strike" | "del" => Some("~~"),
        _ => None,
    }
}

fn slice_bytes(value: &str, bytes: isize) -> &str {
    if bytes <= 0 {
        return "";
    }
    let bytes = bytes as usize;
    if value.len() <= bytes {
        return value;
    }
    // Encode only what fits, stopping at a whole Unicode scalar value.
    let mut end = 0;
    for (index, ch) in value.char_indices() {
        let next = index + ch.len_utf8();
        if next > bytes {
            break;
        }
        end = next;
    }
    &value[..end]
}

/// `Number.parseInt(value, 10)`: leading whitespace, optional sign, digits.
/// Returns `None` where JavaScript returns `NaN`.
fn parse_int_prefix(value: &str) -> Option<i64> {
    let trimmed = value.trim_start();
    let mut chars = trimmed.chars().peekable();
    let mut sign = 1i64;
    match chars.peek() {
        Some('-') => {
            sign = -1;
            chars.next();
        }
        Some('+') => {
            chars.next();
        }
        _ => {}
    }
    let mut digits = String::new();
    while let Some(&ch) = chars.peek() {
        if ch.is_ascii_digit() {
            digits.push(ch);
            chars.next();
        } else {
            break;
        }
    }
    if digits.is_empty() {
        return None;
    }
    Some(digits.parse::<i64>().unwrap_or(i64::MAX).saturating_mul(sign))
}

/// `value.replace(/[\t\n\r ]+/g, " ")` — the whitespace normalizer shared by
/// link titles, table cells, captions and loose table text.
fn collapse_ws(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut in_ws = false;
    for ch in value.chars() {
        if matches!(ch, '\t' | '\n' | '\r' | ' ') {
            if !in_ws {
                out.push(' ');
                in_ws = true;
            }
        } else {
            out.push(ch);
            in_ws = false;
        }
    }
    out
}

fn destination(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for ch in value.chars() {
        if matches!(ch, '\\' | '(' | ')') {
            escaped.push('\\');
        }
        escaped.push(ch);
    }
    let mut out = String::with_capacity(escaped.len());
    let mut in_ws = false;
    for ch in escaped.chars() {
        if matches!(ch, '\t' | '\n' | '\r' | ' ') {
            if !in_ws {
                out.push_str("%20");
                in_ws = true;
            }
        } else {
            out.push(ch);
            in_ws = false;
        }
    }
    out
}

fn title(value: Option<&str>) -> String {
    let Some(value) = value else {
        return String::new();
    };
    if value.is_empty() {
        return String::new();
    }
    let collapsed = collapse_ws(value);
    let trimmed = collapsed.trim();
    let mut escaped = String::with_capacity(trimmed.len());
    for ch in trimmed.chars() {
        if ch == '\\' || ch == '"' {
            escaped.push('\\');
        }
        escaped.push(ch);
    }
    format!(" \"{}\"", escaped)
}

fn escape_text(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 8);
    for ch in value.chars() {
        if matches!(ch, '\\' | '`' | '*' | '_' | '[' | ']' | '<' | '>' | '|' | '~') {
            out.push('\\');
        }
        out.push(ch);
    }
    if matches!(out.chars().next(), Some('#' | '+' | '-')) {
        out.insert(0, '\\');
    }
    let bytes = out.as_bytes();
    let mut digits = 0;
    while digits < bytes.len() && bytes[digits].is_ascii_digit() {
        digits += 1;
    }
    if digits > 0 && bytes.get(digits) == Some(&b'.') {
        out.insert(digits, '\\');
    }
    out
}

fn escape_alt(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        if ch == '\\' || ch == ']' {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

fn normalize_cell(value: &str) -> String {
    let collapsed = collapse_ws(value);
    let trimmed = collapsed.trim();
    let mut out = String::with_capacity(trimmed.len());
    let mut previous: Option<char> = None;
    for ch in trimmed.chars() {
        if ch == '|' && previous != Some('\\') {
            out.push('\\');
        }
        out.push(ch);
        previous = Some(ch);
    }
    out
}

fn normalize_caption(value: &str) -> String {
    collapse_ws(value).trim().to_string()
}

fn match_language(class: &str) -> Option<String> {
    for (index, _) in class.char_indices() {
        let rest = &class[index..];
        let start = if let Some(rest) = rest.strip_prefix("language-") {
            rest
        } else if let Some(rest) = rest.strip_prefix("lang-") {
            rest
        } else {
            continue;
        };
        let run: String = start.chars().take_while(|ch| !ch.is_whitespace()).collect();
        if !run.is_empty() {
            return Some(run);
        }
    }
    None
}

fn prefix_lines(value: &str, quote: &str) -> String {
    let mut out = String::with_capacity(value.len() + quote.len());
    out.push_str(quote);
    for ch in value.chars() {
        out.push(ch);
        if ch == '\n' {
            out.push_str(quote);
        }
    }
    out
}

fn quote_prefix_for(depth: usize) -> String {
    "> ".repeat(depth.min(8))
}

fn split_whitespace_parts(value: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0;
    let mut in_ws: Option<bool> = None;
    for (index, ch) in value.char_indices() {
        let ws = matches!(ch, '\t' | '\n' | '\x0c' | '\r' | ' ');
        match in_ws {
            Some(current) if current != ws => {
                parts.push(&value[start..index]);
                start = index;
                in_ws = Some(ws);
            }
            None => in_ws = Some(ws),
            _ => {}
        }
    }
    if start < value.len() {
        parts.push(&value[start..]);
    }
    parts
}

struct Converter {
    output: Vec<Chunk>,
    output_bytes: usize,
    stack: Vec<Frame>,
    pending_space: bool,
    pending_indent: String,
    last: String,
    quote_depth: usize,
    needs_quote_prefix: bool,
    block_count: usize,
    depth: isize,
    stopped: bool,
    active_code: Option<usize>,
    active_link: Option<usize>,
    link_open: bool,
    active_marker: Option<usize>,
    active_list: Option<usize>,
    active_item: Option<usize>,
    active_table: Option<usize>,
    active_cell: Option<usize>,
    table_depth: usize,
    fallback_suppressed_depth: isize,
    fallback_omitted_depth: usize,
    active_details: Option<usize>,
    links: Vec<Link>,
    markers: Vec<Marker>,
    codes: Vec<Code>,
    lists: Vec<List>,
    items: Vec<Item>,
    tables: Vec<Table>,
    cells: Vec<Cell>,
    captions: Vec<Caption>,
    details: Vec<Details>,
}

impl Converter {
    fn new() -> Self {
        Self {
            output: Vec::new(),
            output_bytes: 0,
            stack: Vec::new(),
            pending_space: false,
            pending_indent: String::new(),
            last: String::new(),
            quote_depth: 0,
            needs_quote_prefix: false,
            block_count: 0,
            depth: 0,
            stopped: false,
            active_code: None,
            active_link: None,
            link_open: false,
            active_marker: None,
            active_list: None,
            active_item: None,
            active_table: None,
            active_cell: None,
            table_depth: 0,
            fallback_suppressed_depth: 0,
            fallback_omitted_depth: 0,
            active_details: None,
            links: Vec::new(),
            markers: Vec::new(),
            codes: Vec::new(),
            lists: Vec::new(),
            items: Vec::new(),
            tables: Vec::new(),
            cells: Vec::new(),
            captions: Vec::new(),
            details: Vec::new(),
        }
    }

    fn append(&mut self, value: &str, content: bool) {
        let limit = if content { CONTENT_BYTES } else { MAX_MARKDOWN_BYTES };
        if value.is_empty() || self.output_bytes >= limit {
            return;
        }
        let bytes = value.len();
        let remaining = limit - self.output_bytes;
        if bytes <= remaining {
            self.output.push(Chunk::Text(value.to_string()));
            self.output_bytes += bytes;
            if let Some(ch) = value.chars().last() {
                self.last = ch.to_string();
            }
            return;
        }
        let next = slice_bytes(value, remaining as isize).to_string();
        self.output.push(Chunk::Text(next.clone()));
        self.output_bytes += next.len();
        if let Some(ch) = next.chars().last() {
            self.last = ch.to_string();
        }
    }

    fn append_raw(&mut self, value: &str) {
        let before = self.output.len();
        self.append(value, false);
        if self.output.len() > before {
            let index = self.output.len() - 1;
            if let Chunk::Text(text) = &self.output[index] {
                let raw = text.clone();
                self.output[index] = Chunk::Raw(raw);
            }
        }
    }

    fn take(&mut self, start: usize) -> String {
        if start >= self.output.len() {
            return String::new();
        }
        let chunks: Vec<Chunk> = self.output.drain(start..).collect();
        let value: String = chunks.iter().map(Chunk::text).collect();
        self.output_bytes = self.output_bytes.saturating_sub(value.len());
        value
    }

    fn quote_prefix(&self) -> String {
        quote_prefix_for(self.quote_depth)
    }

    fn prefix_quote(&mut self) {
        if !self.needs_quote_prefix || self.quote_depth == 0 || self.active_cell.is_some() {
            return;
        }
        let prefix = self.quote_prefix();
        self.append(&prefix, false);
        self.needs_quote_prefix = false;
    }

    fn flush_space(&mut self) {
        if !self.pending_space {
            return;
        }
        if let Some(marker_id) = self.active_marker {
            let index = self.markers[marker_id].index;
            if self.output.len() as isize == index + 1 && self.last != " " && self.last != "\n" {
                if index >= 0 && (index as usize) < self.output.len() {
                    if let Chunk::Text(value) = &self.output[index as usize] {
                        let prefixed = format!(" {}", value);
                        self.output[index as usize] = Chunk::Text(prefixed);
                    }
                }
                self.output_bytes += 1;
                self.markers[marker_id].leading_space = true;
                self.pending_space = false;
                return;
            }
        }
        if !self.last.is_empty() && self.last != "\n" && self.last != " " {
            self.append(" ", false);
        }
        self.pending_space = false;
    }

    fn inline(&mut self, value: &str, open: bool, content: bool) {
        if open {
            self.flush_space();
        }
        self.prefix_quote();
        if !self.pending_indent.is_empty() {
            let indent = std::mem::take(&mut self.pending_indent);
            self.append(&indent, false);
        }
        if self.active_link.is_some() && !self.link_open {
            self.append("[", false);
            self.link_open = true;
        }
        self.append(value, content);
    }

    fn block(&mut self) {
        if self.active_link.is_some() && self.link_open {
            let link = self.active_link.unwrap_or(0);
            self.close_link(link);
            self.link_open = false;
        }
        self.pending_space = false;
        self.append("\n\n", false);
        self.block_count += 1;
        self.needs_quote_prefix = self.quote_depth > 0;
        self.pending_indent = self
            .active_item
            .map(|item| self.items[item].indent.clone())
            .unwrap_or_default();
    }

    fn suspend_link(&mut self, frame_index: usize) {
        let Some(link) = self.active_link else {
            return;
        };
        self.stack[frame_index].suspended_link = Some(link);
        self.block();
        self.active_link = None;
        self.link_open = false;
    }

    fn text(&mut self, value: &str) {
        if let Some(code_id) = self.active_code {
            self.codes[code_id].text.push_str(value);
            return;
        }
        for part in split_whitespace_parts(value) {
            if part.is_empty() {
                continue;
            }
            if part.chars().all(|ch| matches!(ch, '\t' | '\n' | '\x0c' | '\r' | ' ')) {
                self.pending_space = true;
                continue;
            }
            let escaped = escape_text(part);
            self.inline(&escaped, true, true);
        }
    }

    fn close_link(&mut self, link_id: usize) {
        let href = destination(&self.links[link_id].href);
        let title = title(self.links[link_id].title.as_deref());
        let value = format!("]({}{})", href, title);
        self.append(&value, false);
    }

    fn finish_code(&mut self, code_id: usize) {
        let inline = self.codes[code_id].inline;
        let code_text = self.codes[code_id].text.clone();
        if inline && code_text.is_empty() {
            return;
        }
        let mut backticks = 0usize;
        let mut tildes = 0usize;
        let mut current_backticks = 0usize;
        let mut current_tildes = 0usize;
        for ch in code_text.chars() {
            current_backticks = if ch == '`' { current_backticks + 1 } else { 0 };
            current_tildes = if ch == '~' { current_tildes + 1 } else { 0 };
            backticks = backticks.max(current_backticks);
            tildes = tildes.max(current_tildes);
        }
        if inline {
            let fence = "`".repeat(backticks + 1);
            self.flush_space();
            self.prefix_quote();
            let available = CONTENT_BYTES
                .saturating_sub(self.output_bytes)
                .saturating_sub(fence.len() * 2);
            let mut payload = slice_bytes(&code_text, available as isize).to_string();
            while !payload.is_empty() {
                let boundary = payload.starts_with(' ')
                    || payload.starts_with('`')
                    || payload.ends_with(' ')
                    || payload.ends_with('`');
                let all_spaces = payload.chars().all(|ch| ch == ' ');
                let padding = if boundary && !all_spaces { " " } else { "" };
                let bytes = payload.len();
                if bytes + padding.len() * 2 <= available {
                    let value = format!("{}{}{}{}{}", fence, padding, payload, padding, fence);
                    self.append_raw(&value);
                    return;
                }
                // Padding costs at most two bytes, so at most two whole-code-point trims are needed.
                payload = slice_bytes(&payload, (bytes - 1) as isize).to_string();
            }
            return;
        }
        if self.active_cell.is_some() {
            self.text(&code_text);
            return;
        }
        let marker = if backticks <= tildes { '`' } else { '~' };
        let run = if marker == '`' { backticks } else { tildes };
        let length = 3usize.max(run + 1);
        let fence: String = std::iter::repeat(marker).take(length).collect();
        self.block();
        let language = self.codes[code_id].language.clone().unwrap_or_default();
        let prefix = format!("{}{}\n", fence, language);
        let quote = if self.quote_depth > 0 { self.quote_prefix() } else { String::new() };
        let mut payload = code_text;
        loop {
            let candidate = format!(
                "{}{}{}{}",
                prefix,
                payload,
                if payload.ends_with('\n') { "" } else { "\n" },
                fence
            );
            let value = if !quote.is_empty() {
                prefix_lines(&candidate, &quote)
            } else {
                candidate
            };
            let value_bytes = value.len();
            if self.output_bytes + value_bytes <= CONTENT_BYTES {
                self.append_raw(&value);
                self.block();
                return;
            }
            // No amount of trimming can make the empty fenced block fit.
            if payload.is_empty() {
                return;
            }
            let available = CONTENT_BYTES.saturating_sub(self.output_bytes);
            let excess = value_bytes.saturating_sub(available);
            let keep = payload.len().saturating_sub(excess);
            payload = slice_bytes(&payload, keep as isize).to_string();
        }
    }

    fn inline_marker_open(&mut self, frame_index: usize, marker: &'static str) {
        self.inline(marker, true, false);
        let id = self.markers.len();
        self.markers.push(Marker {
            index: self.output.len() as isize - 1,
            block: self.block_count,
            leading_space: false,
            previous: self.active_marker,
        });
        self.stack[frame_index].marker = Some(id);
        self.active_marker = Some(id);
    }

    fn open_link(&mut self, frame_index: usize, attributes: &Attrs) {
        let id = self.links.len();
        self.links.push(Link {
            href: attributes.get("href").unwrap_or("").to_string(),
            title: attributes.get("title").map(str::to_string),
        });
        self.stack[frame_index].link = Some(id);
        self.active_link = Some(id);
        self.link_open = true;
    }
}

impl HtmlSink for Converter {
    fn on_open_tag(&mut self, name: &str, attributes: &Attrs) {
        self.depth += 1;
        if self.depth > 10_000 {
            if self.stack.last().map(|frame| frame.suppressed).unwrap_or(false) {
                let visible_parent = self
                    .stack
                    .iter()
                    .rposition(|frame| !frame.suppressed)
                    .map(|index| index as isize)
                    .unwrap_or(-1);
                self.fallback_suppressed_depth = visible_parent + 2;
            }
            self.active_code = None;
            self.stopped = true;
        }
        if self.stopped {
            if is_omitted(name) {
                self.fallback_omitted_depth += 1;
            } else {
                self.pending_space = true;
            }
            return;
        }
        let suppressed =
            self.stack.last().map(|frame| frame.suppressed).unwrap_or(false) || is_omitted(name);
        let mut frame = Frame { suppressed, ..Frame::default() };
        let hidden = attributes.contains("hidden")
            || attributes
                .get("aria-hidden")
                .map(|value| value.to_ascii_lowercase() == "true")
                .unwrap_or(false)
            || name == "head";
        let details = self.active_details;
        if hidden
            || details
                .map(|id| {
                    !self.details[id].open && !self.details[id].summary && name != "summary"
                })
                .unwrap_or(false)
        {
            frame.suppressed = true;
        }
        let frame_index = self.stack.len();
        self.stack.push(frame);
        if self.stack[frame_index].suppressed {
            return;
        }

        if let Some(code_id) = self.active_code {
            if !self.codes[code_id].inline {
                if name == "br" {
                    self.codes[code_id].text.push('\n');
                }
                if name == "code" {
                    if let Some(class) = attributes.get("class") {
                        self.codes[code_id].language = match_language(class);
                    }
                }
                return;
            }
        }
        if name == "details" {
            let id = self.details.len();
            self.details.push(Details {
                open: attributes.contains("open"),
                summary: false,
                previous: self.active_details,
            });
            self.active_details = Some(id);
            self.stack[frame_index].details = Some(id);
            self.block();
            return;
        }
        if name == "summary" {
            if let Some(details) = details {
                self.details[details].summary = true;
            }
            self.block();
            return;
        }
        if name == "pre" {
            self.suspend_link(frame_index);
            let id = self.codes.len();
            self.codes.push(Code { inline: false, text: String::new(), language: None });
            self.stack[frame_index].code = Some(id);
            self.active_code = Some(id);
            return;
        }
        if name == "code" {
            if let Some(code_id) = self.active_code {
                if self.codes[code_id].inline {
                    return;
                }
            }
            let id = self.codes.len();
            self.codes.push(Code { inline: true, text: String::new(), language: None });
            self.stack[frame_index].code = Some(id);
            self.active_code = Some(id);
            return;
        }
        if is_heading(name) {
            self.block();
            let level = (name.as_bytes()[1] - b'0') as usize;
            let heading = format!("{} ", "#".repeat(level));
            self.inline(&heading, false, false);
            return;
        }
        if is_block(name) {
            self.suspend_link(frame_index);
            if name == "p" && self.last == " " {
                return;
            }
            self.block();
            return;
        }
        if name == "br" {
            self.pending_space = false;
            self.inline("  \n", false, false);
            self.needs_quote_prefix = self.quote_depth > 0;
            return;
        }
        if name == "hr" {
            self.block();
            self.inline("---", false, false);
            self.block();
            return;
        }
        if let Some(marker) = inline_marker(name) {
            self.inline_marker_open(frame_index, marker);
            return;
        }
        if name == "a" {
            if let (Some(link), Some(code_id)) = (self.active_link, self.active_code) {
                if self.codes[code_id].inline {
                    let parent = self.stack.iter().rposition(|candidate| {
                        candidate.link == Some(link) && candidate.link_code == Some(code_id)
                    });
                    if let Some(parent) = parent {
                        self.finish_code(code_id);
                        if self.link_open {
                            self.close_link(link);
                        }
                        let resumed = self.stack[parent].resumed_code;
                        self.active_code = resumed;
                        self.stack[parent].link = None;
                        self.stack[parent].link_code = None;
                        self.active_link = None;
                        self.link_open = false;
                    }
                }
            }
            if let Some(code_id) = self.active_code {
                if self.codes[code_id].inline {
                    self.stack[frame_index].resumed_code = Some(code_id);
                    if !self.codes[code_id].text.is_empty() {
                        self.finish_code(code_id);
                    }
                    self.codes[code_id].text.clear();
                    self.active_code = None;
                    self.open_link(frame_index, attributes);
                    self.inline("[", true, false);
                    let link_code = self.codes.len();
                    self.codes.push(Code { inline: true, text: String::new(), language: None });
                    self.stack[frame_index].link_code = Some(link_code);
                    self.active_code = Some(link_code);
                    return;
                }
            }
            if let Some(link) = self.active_link {
                if self.link_open {
                    self.close_link(link);
                }
                let parent = self.stack.iter().rposition(|candidate| candidate.link == Some(link));
                if let Some(parent) = parent {
                    self.stack[parent].link = None;
                }
                self.active_link = None;
                self.link_open = false;
            }
            self.open_link(frame_index, attributes);
            self.link_open = true;
            self.inline("[", true, false);
            return;
        }
        if name == "img" {
            let alt = escape_alt(attributes.get("alt").unwrap_or(""));
            let close = format!(
                "]({}{})",
                destination(attributes.get("src").unwrap_or("")),
                title(attributes.get("title"))
            );
            let open = "![";
            let available = CONTENT_BYTES as isize
                - self.output_bytes as isize
                - (open.len() + close.len()) as isize;
            let sliced = slice_bytes(&alt, available);
            let value = format!("{}{}{}", open, sliced, close);
            self.inline(&value, true, false);
            return;
        }
        if name == "blockquote" {
            self.suspend_link(frame_index);
            self.block();
            self.quote_depth += 1;
            self.needs_quote_prefix = true;
            return;
        }
        if name == "ul" || name == "ol" {
            self.suspend_link(frame_index);
            let start = parse_int_prefix(attributes.get("start").unwrap_or("1")).unwrap_or(1);
            let id = self.lists.len();
            self.lists.push(List { ordered: name == "ol", next: start, previous: self.active_list });
            self.stack[frame_index].list = Some(id);
            self.active_list = Some(id);
            self.block();
            return;
        }
        if name == "li" {
            self.block();
            let value = attributes.get("value").and_then(parse_int_prefix);
            if let Some(list_id) = self.active_list {
                if self.lists[list_id].ordered {
                    if let Some(value) = value {
                        self.lists[list_id].next = value;
                    }
                }
            }
            let marker = match self.active_list {
                Some(list_id) if self.lists[list_id].ordered => {
                    let next = self.lists[list_id].next;
                    self.lists[list_id].next = next.wrapping_add(1);
                    format!("{}.", next)
                }
                _ => "-".to_string(),
            };
            let parent_indent = self
                .active_item
                .map(|item| self.items[item].indent.clone())
                .unwrap_or_default();
            let parent_prefix: String = parent_indent.chars().take(24).collect();
            let prefix = format!("{}{} ", parent_prefix, marker);
            let indent = " ".repeat(prefix.len());
            let id = self.items.len();
            self.items.push(Item { indent, previous: self.active_item });
            self.stack[frame_index].item = Some(id);
            self.active_item = Some(id);
            self.pending_indent.clear();
            self.inline(&prefix, false, false);
            return;
        }
        if name == "table" {
            self.suspend_link(frame_index);
            self.table_depth += 1;
            if self.table_depth == 1 {
                self.block();
                let id = self.tables.len();
                self.tables.push(Table {
                    start: self.output.len(),
                    rows: Vec::new(),
                    row: None,
                    caption: None,
                    fallback: false,
                    previous: self.active_table,
                });
                self.stack[frame_index].table = Some(id);
                self.active_table = Some(id);
            } else {
                self.pending_space = true;
            }
            return;
        }
        if name == "tr" {
            if self.table_depth != 1 {
                self.pending_space = true;
                return;
            }
            if let Some(table_id) = self.active_table {
                self.tables[table_id].row = Some(Vec::new());
            }
            return;
        }
        if name == "th" || name == "td" {
            if self.table_depth != 1 {
                self.pending_space = true;
                return;
            }
            let spans = ["colspan", "rowspan"]
                .iter()
                .any(|key| attributes.get(key).map(|value| !value.is_empty()).unwrap_or(false));
            if spans {
                if let Some(table_id) = self.active_table {
                    self.tables[table_id].fallback = true;
                }
            }
            let id = self.cells.len();
            self.cells.push(Cell { start: self.output.len() });
            self.stack[frame_index].cell = Some(id);
            self.active_cell = Some(id);
            return;
        }
        if name == "caption" {
            let id = self.captions.len();
            self.captions.push(Caption { start: self.output.len() });
            self.stack[frame_index].caption = Some(id);
            return;
        }
        if name == "dt" {
            self.block();
            self.inline("**", false, false);
            return;
        }
        if name == "dd" {
            self.inline("\n: ", false, false);
            return;
        }
    }

    fn on_text(&mut self, value: &str) {
        if self.stopped {
            if self.fallback_suppressed_depth == 0 && self.fallback_omitted_depth == 0 {
                self.text(value);
            }
            return;
        }
        if self.stack.last().map(|frame| frame.suppressed).unwrap_or(false) {
            return;
        }
        self.text(value);
    }

    fn on_close_tag(&mut self, name: &str, _implied: bool) {
        self.depth -= 1;
        if self.stopped {
            if self.fallback_omitted_depth > 0 && is_omitted(name) {
                self.fallback_omitted_depth -= 1;
            }
            if self.fallback_suppressed_depth > 0 && self.depth < self.fallback_suppressed_depth {
                self.fallback_suppressed_depth = 0;
            }
            return;
        }
        let Some(frame) = self.stack.pop() else {
            return;
        };
        if frame.suppressed {
            return;
        }
        if let Some(link_code) = frame.link_code {
            if self.active_link != frame.link || !self.link_open {
                if let Some(resumed) = frame.resumed_code {
                    let text = self.codes[link_code].text.clone();
                    self.codes[resumed].text.push_str(&text);
                    self.active_code = Some(resumed);
                }
                if self.active_link == frame.link {
                    self.active_link = None;
                }
                self.link_open = false;
                return;
            }
            self.active_code = None;
            self.finish_code(link_code);
            if let Some(link) = frame.link {
                if self.link_open {
                    self.close_link(link);
                }
            }
            self.active_link = None;
            self.link_open = false;
            self.active_code = frame.resumed_code;
            return;
        }
        if let Some(code_id) = self.active_code {
            if !self.codes[code_id].inline && frame.code.is_none() {
                return;
            }
        }
        if let Some(code_id) = frame.code {
            self.active_code = None;
            self.finish_code(code_id);
            if let Some(link) = frame.suspended_link {
                self.active_link = Some(link);
            }
            return;
        }
        if name == "summary" {
            if let Some(details) = self.active_details {
                self.details[details].summary = false;
            }
            self.block();
            return;
        }
        if name == "details" {
            self.active_details = frame
                .details
                .and_then(|details| self.details[details].previous);
            self.block();
            return;
        }
        if name == "dt" {
            self.inline("**", false, false);
            return;
        }
        if name == "dd" {
            self.block();
            return;
        }
        if let Some(marker) = inline_marker(name) {
            let trailing_space = self.pending_space;
            self.pending_space = false;
            if let Some(marker_id) = frame.marker {
                self.active_marker = self.markers[marker_id].previous;
            }
            if let Some(marker_id) = frame.marker {
                let block = self.markers[marker_id].block;
                let index = self.markers[marker_id].index;
                if block != self.block_count || self.output.len() as isize == index + 1 {
                    if index >= 0 && (index as usize) < self.output.len() {
                        self.output[index as usize] = Chunk::Text(String::new());
                    }
                    self.pending_space =
                        trailing_space || self.markers[marker_id].leading_space;
                    return;
                }
            }
            self.inline(marker, false, false);
            self.pending_space = trailing_space
                || frame
                    .marker
                    .map(|marker_id| self.markers[marker_id].leading_space)
                    .unwrap_or(false);
            return;
        }
        if name == "a" {
            if let Some(link) = frame.link {
                if self.active_link == Some(link) || self.active_link.is_none() {
                    self.active_link = Some(link);
                    if self.link_open || (!self.last.is_empty() && self.last != "\n") {
                        self.close_link(link);
                    }
                    self.link_open = false;
                    self.active_link = None;
                }
            }
            return;
        }
        if is_heading(name) || is_block(name) {
            self.block();
            if let Some(link) = frame.suspended_link {
                self.active_link = Some(link);
            }
            return;
        }
        if name == "blockquote" {
            self.quote_depth -= 1;
            self.block();
            if let Some(link) = frame.suspended_link {
                self.active_link = Some(link);
            }
            return;
        }
        if name == "li" {
            self.active_item = frame.item.and_then(|item| self.items[item].previous);
            self.block();
            return;
        }
        if name == "ul" || name == "ol" {
            self.active_list = frame.list.and_then(|list| self.lists[list].previous);
            self.block();
            if let Some(link) = frame.suspended_link {
                self.active_link = Some(link);
            }
            return;
        }
        if (name == "th" || name == "td") && self.table_depth == 1 {
            self.active_cell = None;
            if let Some(cell) = frame.cell {
                let raw = self.take(self.cells[cell].start);
                let value = normalize_cell(&raw);
                if let Some(table_id) = self.active_table {
                    if let Some(row) = self.tables[table_id].row.as_mut() {
                        row.push(value);
                    }
                }
            }
            return;
        }
        if name == "tr" {
            if self.table_depth != 1 {
                return;
            }
            if let Some(table_id) = self.active_table {
                if let Some(row) = self.tables[table_id].row.take() {
                    self.tables[table_id].rows.push(row);
                }
            }
            self.pending_space = true;
            return;
        }
        if name == "caption" {
            if let (Some(caption), Some(table_id)) = (frame.caption, self.active_table) {
                let raw = self.take(self.captions[caption].start);
                self.tables[table_id].caption = Some(normalize_caption(&raw));
            }
            return;
        }
        if name == "table" {
            self.table_depth -= 1;
            if self.table_depth == 0 {
                let table_id = frame.table;
                if let Some(id) = table_id {
                    self.active_table = self.tables[id].previous;
                }
                if let Some(id) = table_id {
                    let loose_raw = self.take(self.tables[id].start);
                    let loose = normalize_caption(&loose_raw);
                    let width = self.tables[id].rows.first().map(|row| row.len()).unwrap_or(0);
                    let rectangular =
                        width > 0 && self.tables[id].rows.iter().all(|row| row.len() == width);
                    if !loose.is_empty() {
                        self.append(&loose, false);
                        self.block();
                    }
                    if let Some(caption) = self.tables[id].caption.clone() {
                        if !caption.is_empty() {
                            self.append(&caption, false);
                            self.block();
                        }
                    }
                    let fallback = self.tables[id].fallback;
                    if !fallback && rectangular {
                        let quote = if self.quote_depth > 0 { self.quote_prefix() } else { String::new() };
                        let prefix = format!("{}{}", quote, self.pending_indent);
                        self.pending_indent.clear();
                        let rows = self.tables[id].rows.clone();
                        let head = format!(
                            "{}| {} |\n{}|{}",
                            prefix,
                            rows[0].join(" | "),
                            prefix,
                            " --- |".repeat(width)
                        );
                        self.append(&head, false);
                        for row in rows.iter().skip(1) {
                            let line = format!("\n{}| {} |", prefix, row.join(" | "));
                            self.append(&line, false);
                        }
                    } else {
                        let rows = self.tables[id].rows.clone();
                        for (index, row) in rows.iter().enumerate() {
                            if index > 0 {
                                self.block();
                            }
                            let line = row.join(" | ");
                            self.append(&line, false);
                        }
                    }
                }
                self.block();
                if let Some(link) = frame.suspended_link {
                    self.active_link = Some(link);
                }
                return;
            }
            self.pending_space = true;
        }
    }
}

fn flush_text(pending: &mut String, normalized: &mut Vec<String>) {
    if pending.is_empty() {
        return;
    }
    // .replace(/[ \t]+\n/g, (space) => (space.startsWith("  ") ? "  \n" : "\n"))
    let mut collapsed = String::with_capacity(pending.len());
    let mut run = String::new();
    for ch in pending.chars() {
        if ch == ' ' || ch == '\t' {
            run.push(ch);
        } else if ch == '\n' {
            if run.starts_with("  ") {
                collapsed.push_str("  ");
            }
            collapsed.push('\n');
            run.clear();
        } else {
            if !run.is_empty() {
                collapsed.push_str(&run);
                run.clear();
            }
            collapsed.push(ch);
        }
    }
    if !run.is_empty() {
        collapsed.push_str(&run);
    }
    // .replace(/\n{3,}/g, "\n\n")
    let mut squeezed = String::with_capacity(collapsed.len());
    let mut newlines = 0usize;
    for ch in collapsed.chars() {
        if ch == '\n' {
            newlines += 1;
        } else {
            if newlines >= 3 {
                squeezed.push_str("\n\n");
            } else {
                for _ in 0..newlines {
                    squeezed.push('\n');
                }
            }
            newlines = 0;
            squeezed.push(ch);
        }
    }
    if newlines >= 3 {
        squeezed.push_str("\n\n");
    } else {
        for _ in 0..newlines {
            squeezed.push('\n');
        }
    }
    let lines: Vec<&str> = squeezed.split('\n').collect();
    let mut out_lines: Vec<String> = Vec::with_capacity(lines.len());
    for (index, line) in lines.iter().enumerate() {
        if !line.is_empty() {
            out_lines.push((*line).to_string());
            continue;
        }
        let before = lines
            .get(index.wrapping_sub(1))
            .and_then(|previous| quote_marker_len(previous));
        let after = lines.get(index + 1).and_then(|next| quote_marker_len(next));
        match (before, after) {
            (Some(before), Some(after)) if before != after => {
                let depth = before.min(after) / 2;
                let value = "> ".repeat(depth);
                out_lines.push(value.trim_end().to_string());
            }
            _ => out_lines.push(String::new()),
        }
    }
    normalized.push(out_lines.join("\n"));
    pending.clear();
}

/// Length of the leading `(?:> )+` run of a line, in characters.
fn quote_marker_len(line: &str) -> Option<usize> {
    let mut len = 0usize;
    let mut chars = line.chars();
    loop {
        let mut look = chars.clone();
        if look.next() == Some('>') && look.next() == Some(' ') {
            chars = look;
            len += 2;
        } else {
            break;
        }
    }
    if len == 0 {
        None
    } else {
        Some(len)
    }
}

fn normalize_output(output: Vec<Chunk>) -> String {
    let mut normalized: Vec<String> = Vec::new();
    let mut pending = String::new();
    for chunk in output {
        match chunk {
            Chunk::Text(text) => pending.push_str(&text),
            Chunk::Raw(raw) => {
                flush_text(&mut pending, &mut normalized);
                normalized.push(raw);
            }
        }
    }
    flush_text(&mut pending, &mut normalized);
    let joined: String = normalized.concat();
    slice_bytes(joined.trim(), MAX_MARKDOWN_BYTES as isize).to_string()
}

/// `convertHTMLToMarkdown` from OpenCode's `html-markdown.ts`.
pub fn convert_html_to_markdown(html: &str) -> String {
    let mut converter = Converter::new();
    parse_html(html, &mut converter);
    normalize_output(std::mem::take(&mut converter.output))
}

/// `extractTextFromHTML` from OpenCode's `webfetch.ts`.
pub fn extract_text_from_html(html: &str) -> String {
    struct TextExtractor {
        text: String,
        skip_depth: usize,
    }
    impl HtmlSink for TextExtractor {
        fn on_open_tag(&mut self, name: &str, _attrs: &Attrs) {
            if self.skip_depth > 0
                || matches!(name, "script" | "style" | "noscript" | "iframe" | "object" | "embed")
            {
                self.skip_depth += 1;
            }
        }

        fn on_text(&mut self, text: &str) {
            if self.skip_depth == 0 {
                self.text.push_str(text);
            }
        }

        fn on_close_tag(&mut self, _name: &str, _implied: bool) {
            if self.skip_depth > 0 {
                self.skip_depth -= 1;
            }
        }
    }
    let mut extractor = TextExtractor { text: String::new(), skip_depth: 0 };
    parse_html(html, &mut extractor);
    extractor.text.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn md(html: &str) -> String {
        convert_html_to_markdown(html)
    }

    #[test]
    fn converts_text_and_markdown_without_active_content() {
        let html =
            "<h1>Hello</h1><script>bad()</script><p>world <strong>wide</strong> <product-name>today</product-name></p><style>.bad {}</style>";
        assert_eq!(extract_text_from_html(html), "Helloworld wide today");
        assert_eq!(md(html), "# Hello\n\nworld **wide** today");
    }

    #[test]
    fn renders_headings_inline_links_images_breaks_and_rules() {
        let html = r#"<h2>Read <em>this</em></h2><p><a href="https://example.com/a (b)" title="Example">docs</a><br><img src="diagram.png" alt="a ] b"></p><hr><p><del>old</del></p>"#;
        assert_eq!(
            md(html),
            "## Read *this*\n\n[docs](https://example.com/a%20\\(b\\) \"Example\")  \n![a \\] b](diagram.png)\n\n---\n\n~~old~~"
        );
    }

    #[test]
    fn preserves_inline_and_preformatted_code_verbatim() {
        let html = "<p>Use <code>say(`hello`)</code> now.</p><pre><code class=\"language-ts\">const fence = ```\n&amp; stays decoded</code></pre>";
        assert_eq!(
            md(html),
            "Use ``say(`hello`)`` now.\n\n~~~ts\nconst fence = ```\n& stays decoded\n~~~"
        );
    }

    #[test]
    fn preserves_inline_code_boundaries() {
        let cases = [
            ("`x`", "`` `x` ``"),
            ("`x", "`` `x ``"),
            ("x`", "`` x` ``"),
            ("`", "`` ` ``"),
            ("``", "``` `` ```"),
            ("``x`", "``` ``x` ```"),
            ("say(`x`)", "``say(`x`)``"),
            ("a``b`c", "```a``b`c```"),
            ("x", "`x`"),
            (" x ", "`  x  `"),
            (" x", "`  x `"),
            ("x ", "` x  `"),
            ("   ", "`   `"),
            (" ` ", "``  `  ``"),
        ];
        for (content, expected) in cases {
            assert_eq!(
                md(&format!("<p>Use <code>{}</code>.</p>", content)),
                format!("Use {}.", expected),
                "content {:?}",
                content
            );
        }
    }

    #[test]
    fn keeps_nested_lists_readable() {
        let html = r#"<ol start="3"><li>alpha<ul><li>nested <strong>item</strong></li></ul></li><li><p>beta first</p><p>beta second</p></li></ol>"#;
        assert_eq!(
            md(html),
            "3. alpha\n\n   - nested **item**\n\n4. beta first\n\n   beta second"
        );
    }

    #[test]
    fn renders_blockquotes_and_tables() {
        let html = "<blockquote><p>quoted <em>text</em></p><ul><li>point</li></ul></blockquote><table><thead><tr><th>Name</th><th>Value</th></tr></thead><tbody><tr><td>one</td><td><code>1</code></td></tr></tbody></table>";
        assert_eq!(
            md(html),
            "> quoted *text*\n\n> - point\n\n| Name | Value |\n| --- | --- |\n| one | `1` |"
        );
    }

    #[test]
    fn decodes_entities_and_normalizes_prose_whitespace() {
        let html = "<p>alpha\n  <span>&amp; beta</span> <unknown>caf&eacute;</unknown>&nbsp;gamma 😀</p><p>delta</p>";
        assert_eq!(md(html), "alpha & beta café\u{a0}gamma 😀\n\ndelta");
    }

    #[test]
    fn omits_active_and_fallback_content() {
        let html = r#"<p>before <script><b>bad</b></script><style>bad</style><noscript>bad</noscript><iframe>bad</iframe><object>bad</object><embed src="bad"><meta content="bad"><link href="bad"><template>bad</template> after</p>"#;
        assert_eq!(md(html), "before after");
    }

    #[test]
    fn is_deterministic_and_bounded_for_malformed_input() {
        let html = format!("<main><p>{}</main></p></unknown>", "visible &amp; text ".repeat(4_096));
        let first = md(&html);
        assert_eq!(md(&html), first);
        assert!(first.starts_with("visible & text visible & text"));
        assert!(first.len() <= html.len());
    }

    #[test]
    fn defaults_to_production_byte_budget_with_room_for_closing_syntax() {
        let output = md(&"x".repeat(MAX_MARKDOWN_BYTES));
        assert_eq!(MAX_MARKDOWN_BYTES, 5 * 1024 * 1024);
        assert_eq!(output.len(), MAX_MARKDOWN_BYTES - 64 * 1024);
    }

    #[test]
    fn preserves_utf8_boundaries_at_content_limit() {
        let budget = MAX_MARKDOWN_BYTES - 64 * 1024;
        for character in ["\u{e9}", "\u{1f600}"] {
            let char_len = character.len();
            let count = (budget - 2) / char_len;
            let fitting = format!("aa{}", character.repeat(count));
            assert_eq!(md(&fitting), fitting);
            let truncated = md(&format!("{}{}", fitting, character));
            assert_eq!(truncated, fitting);
            assert_eq!(truncated.len(), fitting.len());
        }
    }

    #[test]
    fn bounds_deeply_nested_list_quotes_and_code() {
        let lists = format!("{}{}", "<ul><li>item".repeat(2_000), "</li></ul>".repeat(2_000));
        let quotes = format!("{}{}", "<blockquote><p>item".repeat(2_000), "</p></blockquote>".repeat(2_000));
        let code = format!("<pre>{}</pre>", "` x ".repeat(4_096));
        assert!(md(&lists).len() < lists.len() * 4);
        assert!(md(&quotes).len() < quotes.len() * 4);
        let _ = md(&code);
        let deep = format!(
            "{}safe<script><b>bad</b>&amp;</script><p>tail &amp;</p>",
            "<div>".repeat(20_000)
        );
        assert_eq!(md(&deep), "safe tail &");
    }

    #[test]
    fn escapes_prose_that_would_become_markdown_structure() {
        assert_eq!(
            md("<p># heading</p><p>1. item</p><p>---</p><p>a | b</p>"),
            "\\# heading\n\n1\\. item\n\n\\---\n\na \\| b"
        );
    }

    #[test]
    fn preserves_code_whitespace_and_quotes_multiline_blocks() {
        let html = "<blockquote><pre>line  \n\n\nnext</pre><table><tr><td>a|b</td><td>c</td></tr></table></blockquote>";
        assert_eq!(
            md(html),
            "> ```\n> line  \n> \n> \n> next\n> ```\n\n> | a\\|b | c |\n> | --- | --- |"
        );
    }

    #[test]
    fn keeps_nested_blockquotes_inside_their_outer_quote() {
        let html = "<blockquote><p>outer</p><blockquote><p>inner</p></blockquote><p>end</p></blockquote>";
        assert_eq!(md(html), "> outer\n>\n> > inner\n>\n> end");
    }

    #[test]
    fn keeps_visible_whitespace_around_inline_emphasis() {
        assert_eq!(md("<p>a<strong> b</strong> c a <em>b </em>c</p>"), "a **b** c a *b* c");
        assert_eq!(md("a<strong> </strong>b a<em> </em>b"), "a b a b");
    }

    #[test]
    fn captures_formatting_inside_pre_as_code_only() {
        assert_eq!(md("<pre><b>x</b><i>y</i><del>z</del></pre>"), "```\nxyz\n```");
    }

    #[test]
    fn normalizes_multiline_table_cells() {
        let html = "<table><tr><td>x<br>y</td><td><code>a|b</code></td><td><p>first</p><p>second</p></td></tr></table>";
        assert_eq!(md(html), "| x y | `a\\|b` | first second |\n| --- | --- | --- |");
    }

    #[test]
    fn flattens_nested_tables() {
        let html = "<table><tr><th>Parent</th><th>Sibling</th></tr><tr><td>Before<table><tr><th>Key</th><th>Value</th></tr><tr><td>A</td><td>1</td></tr></table>After</td><td>Tail</td></tr></table>";
        assert_eq!(
            md(html),
            "| Parent | Sibling |\n| --- | --- |\n| Before Key Value A 1 After | Tail |"
        );
    }

    #[test]
    fn preserves_loose_text_around_malformed_table_rows() {
        assert_eq!(
            md("<table>before<tr><td>cell</td></tr>after</table>"),
            "before after\n\n| cell |\n| --- |"
        );
        assert_eq!(md("<table>alpha</table>"), "alpha");
    }

    #[test]
    fn escapes_tilde_fences_and_removes_empty_emphasis() {
        assert_eq!(
            md("<p>~~~</p><p><strong></strong>content</p><p>~~~</p>"),
            "\\~\\~\\~\n\ncontent\n\n\\~\\~\\~"
        );
    }

    #[test]
    fn does_not_confuse_source_nul_with_buffered_code() {
        assert_eq!(
            md("<p>before \u{0}0\u{0} after</p><pre>code</pre>"),
            "before \u{0}0\u{0} after\n\n```\ncode\n```"
        );
    }

    #[test]
    fn preserves_multiline_inline_code_verbatim() {
        assert_eq!(md("<p><code>first\n\n\nsecond  </code></p>"), "` first\n\n\nsecond   `");
    }

    #[test]
    fn prefixes_inline_code_at_start_of_blockquote_line() {
        assert_eq!(md("<blockquote><code>x</code> y</blockquote>"), "> `x` y");
    }

    #[test]
    fn keeps_links_nested_in_inline_code_associated_with_text() {
        let html = "<dl><dt><code>socket = new <a href=\"#constructor\">WebSocket</a>(url)</code><dd>Creates one.</dl>";
        assert_eq!(
            md(html),
            "**` socket = new  `[`WebSocket`](#constructor)`(url)`**\n: Creates one."
        );
        assert_eq!(md("<code><a href=\"#x\">x</a></code> after"), "[`x`](#x) after");
        assert_eq!(
            md("<dl><dt><code><var>socket</var> = new <code><a href=\"#constructor\">WebSocket</a></code>(<var>url</var>)</code><dd>Creates one.</dl>"),
            "**` socket = new  `[`WebSocket`](#constructor)`(url)`**\n: Creates one."
        );
        assert_eq!(
            md("<code>a<a href=\"/x\">b<a href=\"/y\">c</a>d</a>e</code>"),
            "`a`[`b`](/x)[`c`](/y)`de`"
        );
        assert_eq!(md("<code>a<a href=\"/x\">b</code>c"), "`a`[`b`](/x)c");
        assert_eq!(
            md("<code>a<a href=\"/x\"><div>b</div>c</a>d</code>"),
            "`a`[](/x)\n\n`bcd`"
        );
    }

    #[test]
    fn indents_nested_list_continuations_and_preserves_ordered_numbering() {
        let html = "<ol start=\"0\"><li value=\"4\"><p>first</p><p>continued</p><ul><li><p>nested</p><p>continued nested</p></li></ul></li><li>next</li></ol>";
        assert_eq!(
            md(html),
            "4. first\n\n   continued\n\n   - nested\n\n     continued nested\n\n5. next"
        );
    }

    #[test]
    fn renders_block_content_outside_link_syntax() {
        assert_eq!(
            md("<a href=\"/docs\">before<div>block</div>after</a>"),
            "[before](/docs)\n\nblock\n\n[after](/docs)"
        );
    }

    #[test]
    fn recovers_nested_anchors_without_unmatched_markdown() {
        assert_eq!(md("<a href=\"/a\">x<a href=\"/b\">y</a>z</a>"), "[x](/a)[y](/b)z");
    }

    #[test]
    fn keeps_emphasis_whitespace_through_neutral_wrappers() {
        assert_eq!(md("<p>a<strong><span> bold</span></strong>c</p>"), "a **bold** c");
    }

    #[test]
    fn flattens_preformatted_content_inside_table_cells() {
        let html = "<table><tr><td><pre>a|b\nnext</pre></td><td><code>x|y</code></td></tr></table>";
        assert_eq!(md(html), "| a\\|b next | `x\\|y` |\n| --- | --- |");
    }

    #[test]
    fn preserves_unicode_in_inline_constructs() {
        let payload = "😀".repeat(16);
        assert_eq!(md(&format!("<strong>{}</strong>", payload)), format!("**{}**", payload));
        assert_eq!(
            md(&format!("<a href=\"/docs\">{}</a>", payload)),
            format!("[{}](/docs)", payload)
        );
        assert_eq!(
            md(&format!("<img src=\"image.png\" alt=\"{}\">", payload)),
            format!("![{}](image.png)", payload)
        );
        assert_eq!(md(&format!("<code>{}</code>", payload)), format!("`{}`", payload));
    }

    #[test]
    fn preserves_block_content_and_following_lists() {
        let payload = "x".repeat(256);
        assert_eq!(
            md(&format!("<table><tr><th>Name</th></tr><tr><td>{}</td></tr></table>", payload)),
            format!("| Name |\n| --- |\n| {} |", payload)
        );
        assert_eq!(
            md(&format!("<ul><li>{}</li></ul><ul><li>next</li></ul>", payload)),
            format!("- {}\n\n- next", payload)
        );
        assert_eq!(
            md(&format!("<pre>{}</pre>", payload)),
            format!("```\n{}\n```", payload)
        );
    }

    #[test]
    fn keeps_quoted_code_with_long_delimiters_in_safe_closed_fence() {
        let payload = format!("{}{}{}", "`".repeat(32), "~".repeat(32), "x".repeat(64));
        let fence = "`".repeat(33);
        assert_eq!(
            md(&format!("<blockquote><pre>{}</pre></blockquote>", payload)),
            format!("> {}\n> {}\n> {}", fence, payload, fence)
        );
    }

    #[test]
    fn separates_reconstructed_tables_from_adjacent_inline_and_quoted_content() {
        let html = "intro<table><tr><td>x</td></tr></table>outro<blockquote>quote<table><tr><td>cell</td></tr></table></blockquote><ul><li>item<table><tr><td>cell</td></tr></table></li></ul>";
        assert_eq!(
            md(html),
            "intro\n\n| x |\n| --- |\n\noutro\n\n> quote\n\n> | cell |\n> | --- |\n\n- item\n\n| cell |\n| --- |"
        );
    }

    #[test]
    fn keeps_multiline_quoted_code_closed_before_following_prose() {
        let html = format!("<blockquote><pre>{}</pre></blockquote><p>tail</p>", "x\n".repeat(16));
        assert_eq!(md(&html), format!("> ```\n{}> ```\n\ntail", "> x\n".repeat(16)));
    }

    #[test]
    fn keeps_active_content_suppressed_when_depth_fallback_begins() {
        let html = format!(
            "<object>{}LEAK{}</object><p>visible</p>",
            "<div>".repeat(10_001),
            "</div>".repeat(10_001)
        );
        assert_eq!(md(&html), "visible");
    }

    #[test]
    fn keeps_visible_text_after_depth_fallback_inside_preformatted_content() {
        let html = format!(
            "<pre>{}visible{}</pre><p>after</p>",
            "<i>".repeat(10_001),
            "</i>".repeat(10_001)
        );
        assert_eq!(md(&html), "visible after");
    }

    #[test]
    fn resumes_links_around_every_block_structure() {
        let html = "<a href=\"/x\">before<blockquote><p>quote</p></blockquote><ul><li>item</li></ul><pre>code</pre><table><tr><td>cell</td></tr></table>after</a>";
        assert_eq!(
            md(html),
            "[before](/x)\n\n> quote\n\n- item\n\n```\ncode\n```\n\n| cell |\n| --- |\n\n[after](/x)"
        );
    }

    #[test]
    fn indents_child_lists_from_actual_parent_marker_width() {
        assert_eq!(
            md("<ol start=\"100\"><li>outer<ul><li>inner</li></ul></li></ol>"),
            "100. outer\n\n     - inner"
        );
    }

    #[test]
    fn renders_captions_and_definition_lists() {
        let html = "<table><caption>Cache modes</caption><tr><th>Name</th><th>Meaning</th></tr><tr><td>A</td><td>Local</td></tr></table><dl><dt>Cache</dt><dd>A local store</dd><dt>Origin</dt><dd>The remote source</dd></dl>";
        assert_eq!(
            md(html),
            "Cache modes\n\n| Name | Meaning |\n| --- | --- |\n| A | Local |\n\n**Cache**\n: A local store\n\n**Origin**\n: The remote source"
        );
    }

    #[test]
    fn falls_back_to_row_oriented_text_for_table_spans() {
        let html = "<table><tr><th colspan=\"2\">Group</th></tr><tr><td>A</td><td rowspan=\"2\">Shared</td></tr><tr><td>B</td></tr></table>";
        assert_eq!(md(html), "Group\n\nA | Shared\n\nB");
    }

    #[test]
    fn suppresses_head_and_hidden_subtrees() {
        let html = "<head><title>noise</title></head><body><p>visible</p><div hidden>hidden</div><div aria-hidden=\"true\">aria</div><div aria-hidden=\"false\">shown</div></body>";
        assert_eq!(md(html), "visible\n\nshown");
    }

    #[test]
    fn preserves_pre_breaks_and_normalizes_link_titles() {
        let html = "<pre>first<br>second</pre><p><a href=\"/x\" title=\"line one\n  line two\">link</a></p>";
        assert_eq!(
            md(html),
            "```\nfirst\nsecond\n```\n\n[link](/x \"line one line two\")"
        );
    }

    #[test]
    fn renders_closed_and_open_details() {
        let html = "<details><summary>Closed</summary><p>secret</p></details><details open><summary>Open</summary><p>visible</p></details>";
        assert_eq!(md(html), "Closed\n\nOpen\n\nvisible");
    }

    #[test]
    fn fits_inline_code_to_emitted_boundaries() {
        let cases = [
            ("discarded trailing backtick after ASCII", "x`", 7, "``x``"),
            ("discarded trailing backtick after Unicode", "😀`", 10, "``😀``"),
            ("discarded trailing backtick with spare room", "x`", 9, "``x``"),
            ("retained trailing backtick", "x`", 10, "`` x` ``"),
            ("new trailing backtick from an internal run", "x`y", 8, "``x``"),
            ("leading backtick without padding room", "`x", 8, ""),
            ("leading backtick alone fits", "`x", 9, "`` ` ``"),
            ("leading backtick with payload fits", "`x", 10, "`` `x ``"),
            ("all backticks truncated", "``", 11, "``` ` ```"),
            ("all backticks fit", "``", 12, "``` `` ```"),
            ("mixed internal runs truncated", "a``b`c", 11, "```a```"),
            ("Unicode code point cannot fit", "😀`", 9, ""),
            ("ordinary payload cannot fit", "x", 3, ""),
            ("spaces cannot fit", "   ", 4, ""),
            ("space-only prefix fits", "   ", 5, "` `"),
            ("truncated prefix becomes space-only", " x", 6, "` `"),
            ("discarded trailing space", "x ", 5, "`x`"),
        ];
        for (name, content, spare, expected) in cases {
            let prefix = "x".repeat(MAX_MARKDOWN_BYTES - 64 * 1024 - spare);
            let html = format!("<p>{}<code>{}</code></p>", prefix, content);
            assert!(html.len() <= MAX_MARKDOWN_BYTES, "{name}");
            let output = md(&html);
            assert_eq!(&output[..prefix.len()], prefix, "{name}");
            assert_eq!(&output[prefix.len()..], expected, "{name}");
            assert!(output.len() <= MAX_MARKDOWN_BYTES, "{name}");
        }
    }

    #[test]
    fn finishes_bounded_code_conversion() {
        let budget = MAX_MARKDOWN_BYTES - 64 * 1024;
        let cases: [(&str, usize, &str, &str, bool); 8] = [
            ("exhausted budget", budget, "x", "", false),
            ("one byte short of an empty fence", budget - 13, "x", "", false),
            ("last payload byte fits", budget - 15, "x", "\n\n```\nx\n```", false),
            ("only an empty fence fits", budget - 14, "x", "\n\n```\n\n```", false),
            ("Unicode payload truncates at a code point", budget - 18, "😀é", "\n\n```\n😀\n```", false),
            ("quoted payload fits", budget - 23, "x", "\n\n> ```\n> x\n> ```", true),
            ("only an empty quoted fence fits", budget - 22, "x", "\n\n> ```\n> \n> ```", true),
            ("one byte short of an empty quoted fence", budget - 21, "x", "", true),
        ];
        for (name, count, payload, suffix, quoted) in cases {
            let code = format!("<pre>{}</pre>", payload);
            let html = if quoted {
                format!("<p>{}</p><blockquote>{}</blockquote>", "x".repeat(count), code)
            } else {
                format!("<p>{}</p>{}", "x".repeat(count), code)
            };
            assert!(html.len() <= MAX_MARKDOWN_BYTES, "{name}");
            let output = md(&html);
            assert!(output.len() <= MAX_MARKDOWN_BYTES, "{name}");
            let expected = format!("{}{}", "x".repeat(count.min(budget - 2)), suffix);
            assert_eq!(output, expected, "{name}");
        }
    }
}
