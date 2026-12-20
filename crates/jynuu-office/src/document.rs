//! The document spec and the `.docx` writer.
//!
//! The difference from the deck spec is that a document is prose: long text is
//! allowed, caps are editorial limits that are *reported* rather than clipped
//! (silently cutting a sentence out of a document is worse than a long
//! paragraph), and nothing is a layout. A heading, a paragraph, a list, a table,
//! a quote and a callout are all blocks in one flow.

use crate::ooxml::{
    escape, rel, write_checked, Package, CT_APP, CT_CORE, CT_DOCUMENT, CT_FOOTER, CT_NUMBERING,
    CT_STYLES,
};
use crate::props;
use crate::text::typeset;
use serde_json::Value;
use std::path::Path;

const MAX_BLOCKS: usize = 400;
const MAX_TABLE_COLUMNS: usize = 6;
const MAX_TABLE_ROWS: usize = 60;
const MAX_HEADING_LEVEL: usize = 3;
const LONG_PARAGRAPH_CHARS: usize = 1400;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Kind {
    Heading,
    Paragraph,
    Bullets,
    Numbers,
    Table,
    Quote,
    Callout,
    PageBreak,
    /// A picture, by the path it was read from: `text` is the file, `caption`
    /// the alt text, `width` the share of the column it takes.
    Image,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    pub kind: Kind,
    pub text: String,
    pub level: usize,
    pub items: Vec<String>,
    pub headers: Vec<String>,
    pub rows: Vec<Vec<String>>,
    pub caption: String,
    pub attribution: String,
    /// For an image, the share of the column's width it fills (10-100).
    pub width: usize,
}

impl Block {
    fn new(kind: Kind) -> Self {
        Self {
            kind,
            text: String::new(),
            level: 0,
            items: Vec::new(),
            headers: Vec::new(),
            rows: Vec::new(),
            caption: String::new(),
            attribution: String::new(),
            width: 100,
        }
    }

    fn is_empty(&self) -> bool {
        self.text.trim().is_empty()
            && self.items.is_empty()
            && self.headers.is_empty()
            && self.rows.is_empty()
    }

    /// The blocks a tool composes directly (a merged folder, a daily report)
    /// rather than parses from a model's JSON. They are the same writer model
    /// either way, so those tools get the same validation for free.
    pub fn heading(level: usize, text: impl Into<String>) -> Self {
        let mut block = Self::new(Kind::Heading);
        block.level = level.clamp(1, MAX_HEADING_LEVEL);
        block.text = text.into();
        block
    }

    pub fn paragraph(text: impl Into<String>) -> Self {
        let mut block = Self::new(Kind::Paragraph);
        block.text = text.into();
        block
    }

    pub fn bullets(items: Vec<String>) -> Self {
        let mut block = Self::new(Kind::Bullets);
        block.items = items;
        block
    }

    pub fn numbers(items: Vec<String>) -> Self {
        let mut block = Self::new(Kind::Numbers);
        block.items = items;
        block
    }

    pub fn table(headers: Vec<String>, rows: Vec<Vec<String>>) -> Self {
        let mut block = Self::new(Kind::Table);
        block.headers = headers;
        block.rows = rows;
        block
    }

    pub fn callout(heading: impl Into<String>, text: impl Into<String>) -> Self {
        let mut block = Self::new(Kind::Callout);
        block.caption = heading.into();
        block.text = text.into();
        block
    }
}

#[derive(Debug, Clone)]
pub struct Doc {
    pub title: String,
    pub subtitle: String,
    pub author: String,
    pub date: String,
    pub blocks: Vec<Block>,
    pub cover: bool,
    pub contents: bool,
    pub numbered_headings: bool,
    pub page: String,
    /// `page_numbers`, `page_numbers_of`, literal text, or empty for none.
    pub footer: String,
    pub warnings: Vec<String>,
}

impl Doc {
    pub fn word_count(&self) -> usize {
        let head = format!("{} {}", self.title, self.subtitle).split_whitespace().count();
        let body: usize = self
            .blocks
            .iter()
            .map(|block| match block.kind {
                Kind::Table => {
                    block.headers.iter().map(|cell| cell.split_whitespace().count()).sum::<usize>()
                        + block
                            .rows
                            .iter()
                            .flat_map(|row| row.iter())
                            .map(|cell| cell.split_whitespace().count())
                            .sum::<usize>()
                }
                Kind::Bullets | Kind::Numbers => {
                    block.items.iter().map(|item| item.split_whitespace().count()).sum()
                }
                // A caption is drawn with the picture, not printed as prose.
                Kind::Image => 0,
                _ => block.text.split_whitespace().count(),
            })
            .sum();
        head + body
    }

    /// `(level, title)` for every heading, numbered when asked for.
    pub fn contents_entries(&self) -> Vec<(usize, String)> {
        let mut counters = [0usize; 3];
        let mut out = Vec::new();
        for block in self.blocks.iter().filter(|block| block.kind == Kind::Heading) {
            let level = block.level.clamp(1, MAX_HEADING_LEVEL);
            let mut text = block.text.clone();
            if self.numbered_headings {
                counters[level - 1] += 1;
                for deeper in level..MAX_HEADING_LEVEL {
                    counters[deeper] = 0;
                }
                let prefix: Vec<String> = counters[..level].iter().map(|n| n.to_string()).collect();
                text = format!("{}. {text}", prefix.join("."));
            }
            out.push((level, text));
        }
        out
    }

    pub fn outline_text(&self) -> String {
        let mut rows = Vec::new();
        if !self.title.is_empty() {
            rows.push(format!("# {}", self.title));
        }
        for (level, text) in self.contents_entries() {
            rows.push(format!("{}{text}", "  ".repeat(level.saturating_sub(1))));
        }
        let body = self.blocks.iter().filter(|b| b.kind != Kind::Heading).count();
        rows.push(format!("({body} body block{})", if body == 1 { "" } else { "s" }));
        rows.join("\n")
    }
}

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

fn text_of(value: &Value) -> String {
    match value {
        Value::Null => String::new(),
        Value::Bool(true) => "Yes".to_string(),
        Value::Bool(false) => "No".to_string(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => text.trim().to_string(),
        other => other.to_string(),
    }
}

/// One line of text, typeset. Long text is reported, never cut.
fn line(value: &Value, limit: usize, warnings: &mut Vec<String>, label: &str) -> String {
    let text = typeset(&text_of(value).split_whitespace().collect::<Vec<_>>().join(" "));
    if text.chars().count() > limit {
        warnings.push(format!(
            "a {label} of {} characters is longer than a document wants ({limit}) - it reads as a section that was not split",
            text.chars().count()
        ));
    }
    text
}

/// Whether two header lines would print the same words twice.
fn same_line(a: &str, b: &str) -> bool {
    let (a, b) = (a.trim(), b.trim());
    !a.is_empty() && a.eq_ignore_ascii_case(b)
}

fn strip_marker(line: &str) -> &str {
    let trimmed = line.trim_start();
    for marker in ["- ", "* ", "• ", "– ", "— "] {
        if let Some(rest) = trimmed.strip_prefix(marker) {
            return rest.trim_start();
        }
    }
    trimmed
}

fn items_from(value: &Value, warnings: &mut Vec<String>) -> Vec<String> {
    let items: Vec<Value> = match value {
        Value::String(text) => text.lines().map(|l| Value::String(l.to_string())).collect(),
        Value::Array(items) => items.clone(),
        Value::Null => Vec::new(),
        other => vec![other.clone()],
    };
    let mut out = Vec::new();
    for item in items {
        let text = match &item {
            Value::Object(map) => line(map.get("text").or_else(|| map.get("item")).unwrap_or(&Value::Null), 400, warnings, "list item"),
            Value::String(text) => line(&Value::String(strip_marker(text).to_string()), 400, warnings, "list item"),
            other => line(other, 400, warnings, "list item"),
        };
        if !text.is_empty() {
            out.push(text);
        }
    }
    out
}

fn table_from(map: &serde_json::Map<String, Value>, warnings: &mut Vec<String>) -> Option<Block> {
    let mut headers = map
        .get("headers")
        .or_else(|| map.get("columns"))
        .map(|value| items_from(value, warnings))
        .unwrap_or_default();
    let mut body: Vec<Value> = map
        .get("rows")
        .or_else(|| map.get("data"))
        .or_else(|| map.get("values"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if headers.is_empty() && !body.is_empty() {
        if let Value::Array(first) = &body[0] {
            headers = first
                .iter()
                .map(|cell| line(cell, 400, warnings, "table cell"))
                .collect();
            body.remove(0);
        }
    }
    if headers.is_empty() {
        return None;
    }
    if headers.len() > MAX_TABLE_COLUMNS {
        warnings.push(format!(
            "a table had {} columns and was cut to {MAX_TABLE_COLUMNS}: past that a table on paper stops being readable",
            headers.len()
        ));
        headers.truncate(MAX_TABLE_COLUMNS);
    }
    let width = headers.len();
    let mut rows = Vec::new();
    let mut saw_object = false;
    for row in body.into_iter().take(MAX_TABLE_ROWS) {
        let cells: Vec<Value> = match row {
            Value::Object(map) => {
                saw_object = true;
                map.values().cloned().collect()
            }
            Value::Array(cells) => cells,
            other => vec![other],
        };
        let mut values: Vec<String> = cells
            .iter()
            .take(width)
            .map(|cell| line(cell, 400, warnings, "table cell"))
            .collect();
        while values.len() < width {
            values.push(String::new());
        }
        rows.push(values);
    }
    if saw_object {
        warnings.push(
            "a table was written as objects, so its column order came from the keys - check the headers line up"
                .to_string(),
        );
    }
    if rows.is_empty() {
        return None;
    }
    let mut block = Block::new(Kind::Table);
    block.headers = headers;
    block.rows = rows;
    block.caption = line(
        map.get("caption").or_else(|| map.get("title")).unwrap_or(&Value::Null),
        140,
        warnings,
        "caption",
    );
    Some(block)
}

fn block_from(raw: &Value, warnings: &mut Vec<String>) -> Option<Block> {
    let raw = match raw {
        Value::String(_) => return Some({
            let mut block = Block::new(Kind::Paragraph);
            block.text = line(raw, 6000, warnings, "paragraph");
            block
        }),
        Value::Object(_) => raw,
        _ => return None,
    };
    let map = raw.as_object()?;
    let mut kind = text_of(map.get("kind").or_else(|| map.get("type")).unwrap_or(&Value::Null))
        .to_lowercase()
        .replace(' ', "_");
    kind = match kind.as_str() {
        "" | "text" | "body" => "paragraph".to_string(),
        "h" | "head" | "section" | "subheading" | "title" => "heading".to_string(),
        "ul" | "bullet_list" | "unordered_list" | "list" => "bullets".to_string(),
        "ol" | "numbered_list" | "ordered_list" | "steps" => "numbers".to_string(),
        "pagebreak" | "page-break" | "break" => "page_break".to_string(),
        "toc" | "table_of_contents" | "outline" => "contents".to_string(),
        "note" | "box" | "callout_box" | "call-out" => "callout".to_string(),
        "image" | "picture" | "photo" | "figure" => "image".to_string(),
        other => other.to_string(),
    };
    if kind == "table" {
        return table_from(map, warnings);
    }
    match kind.as_str() {
        "page_break" => Some(Block::new(Kind::PageBreak)),
        "heading" => {
            let mut level = map
                .get("level")
                .or_else(|| map.get("depth"))
                .and_then(Value::as_u64)
                .unwrap_or(1) as usize;
            level = level.max(1);
            if level > MAX_HEADING_LEVEL {
                warnings.push(
                    "a heading was deeper than three levels and was set as a level-3 heading".to_string(),
                );
                level = MAX_HEADING_LEVEL;
            }
            let text = line(
                map.get("text").or_else(|| map.get("heading")).or_else(|| map.get("title")).unwrap_or(&Value::Null),
                140,
                warnings,
                "heading",
            );
            if text.is_empty() {
                return None;
            }
            let mut block = Block::new(Kind::Heading);
            block.text = text;
            block.level = level;
            Some(block)
        }
        "bullets" | "numbers" => {
            let items = items_from(
                map.get("items").or_else(|| map.get("list")).or_else(|| map.get("text")).unwrap_or(&Value::Null),
                warnings,
            );
            if items.is_empty() {
                return None;
            }
            let mut block = Block::new(if kind == "numbers" { Kind::Numbers } else { Kind::Bullets });
            block.items = items;
            block.caption = line(map.get("caption").unwrap_or(&Value::Null), 140, warnings, "caption");
            Some(block)
        }
        "quote" => {
            let text = line(
                map.get("text").or_else(|| map.get("quote")).unwrap_or(&Value::Null),
                6000,
                warnings,
                "quotation",
            );
            if text.is_empty() {
                return None;
            }
            let mut block = Block::new(Kind::Quote);
            block.text = text;
            block.attribution = line(
                map.get("attribution").or_else(|| map.get("source")).unwrap_or(&Value::Null),
                140,
                warnings,
                "attribution",
            );
            Some(block)
        }
        "image" => {
            let path = text_of(
                map.get("path")
                    .or_else(|| map.get("src"))
                    .or_else(|| map.get("file"))
                    .or_else(|| map.get("text"))
                    .unwrap_or(&Value::Null),
            );
            if path.is_empty() {
                warnings.push("an image without a path was left out".to_string());
                return None;
            }
            let mut block = Block::new(Kind::Image);
            block.text = path;
            block.caption = line(
                map.get("alt")
                    .or_else(|| map.get("description"))
                    .or_else(|| map.get("caption"))
                    .unwrap_or(&Value::Null),
                300,
                warnings,
                "alt text",
            );
            block.width = map
                .get("width")
                .and_then(Value::as_u64)
                .unwrap_or(100)
                .clamp(10, 100) as usize;
            if block.caption.is_empty() {
                warnings.push(format!(
                    "the image \"{}\" has no alt text, so a reader who cannot see it gets nothing",
                    block.text
                ));
            }
            Some(block)
        }
        "callout" => {
            let text = line(map.get("text").or_else(|| map.get("body")).unwrap_or(&Value::Null), 6000, warnings, "callout");
            let lead = line(
                map.get("heading").or_else(|| map.get("title")).or_else(|| map.get("caption")).unwrap_or(&Value::Null),
                140,
                warnings,
                "callout heading",
            );
            if text.is_empty() && lead.is_empty() {
                return None;
            }
            let mut block = Block::new(Kind::Callout);
            block.text = text;
            block.caption = lead;
            Some(block)
        }
        _ => {
            let text = line(
                map.get("text").or_else(|| map.get("body")).or_else(|| map.get("content")).unwrap_or(&Value::Null),
                6000,
                warnings,
                "paragraph",
            );
            if text.is_empty() {
                let items = items_from(map.get("items").or_else(|| map.get("list")).unwrap_or(&Value::Null), warnings);
                if items.is_empty() {
                    return None;
                }
                let mut block = Block::new(Kind::Bullets);
                block.items = items;
                return Some(block);
            }
            let mut block = Block::new(Kind::Paragraph);
            block.text = text;
            Some(block)
        }
    }
}

fn section_blocks(section: &Value, warnings: &mut Vec<String>) -> Vec<Block> {
    let Some(map) = section.as_object() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let heading = map.get("heading").or_else(|| map.get("title")).or_else(|| map.get("name"));
    if let Some(heading) = heading {
        let level = map.get("level").and_then(Value::as_u64).unwrap_or(1);
        let mut payload = serde_json::Map::new();
        payload.insert("kind".into(), Value::String("heading".into()));
        payload.insert("level".into(), Value::Number(level.into()));
        payload.insert("text".into(), heading.clone());
        if let Some(block) = block_from(&Value::Object(payload), warnings) {
            out.push(block);
        }
    }
    let body = map.get("paragraphs").or_else(|| map.get("body")).or_else(|| map.get("text"));
    match body {
        Some(Value::Array(paragraphs)) => {
            for paragraph in paragraphs {
                if let Some(block) = block_from(paragraph, warnings) {
                    out.push(block);
                }
            }
        }
        Some(other) if !other.is_null() => {
            let mut payload = serde_json::Map::new();
            payload.insert("kind".into(), Value::String("paragraph".into()));
            payload.insert("text".into(), other.clone());
            if let Some(block) = block_from(&Value::Object(payload), warnings) {
                out.push(block);
            }
        }
        _ => {}
    }
    for (key, kind) in [("bullets", "bullets"), ("numbers", "numbers"), ("items", "bullets")] {
        if let Some(items) = map.get(key).filter(|value| !value.is_null()) {
            let mut payload = serde_json::Map::new();
            payload.insert("kind".into(), Value::String(kind.into()));
            payload.insert("items".into(), items.clone());
            if let Some(block) = block_from(&Value::Object(payload), warnings) {
                out.push(block);
            }
        }
    }
    if let Some(table) = map.get("table").filter(|value| !value.is_null()) {
        let mut payload = table.as_object().cloned().unwrap_or_default();
        payload.insert("kind".into(), Value::String("table".into()));
        if let Some(block) = block_from(&Value::Object(payload), warnings) {
            out.push(block);
        }
    }
    if let Some(callout) = map.get("callout").filter(|value| !value.is_null()) {
        let mut payload = callout.as_object().cloned().unwrap_or_default();
        payload.insert("kind".into(), Value::String("callout".into()));
        if !payload.contains_key("text") {
            payload.insert("text".into(), callout.clone());
        }
        if let Some(block) = block_from(&Value::Object(payload), warnings) {
            out.push(block);
        }
    }
    if let Some(quote) = map.get("quote").filter(|value| !value.is_null()) {
        let mut payload = serde_json::Map::new();
        payload.insert("kind".into(), Value::String("quote".into()));
        payload.insert("text".into(), quote.clone());
        if let Some(block) = block_from(&Value::Object(payload), warnings) {
            out.push(block);
        }
    }
    out
}

pub fn parse(raw: &Value) -> Result<Doc, String> {
    let map = raw
        .as_object()
        .ok_or_else(|| "the document must be an object with a title and blocks".to_string())?;
    let blocks_raw = map.get("blocks").or_else(|| map.get("body")).or_else(|| map.get("content"));
    let sections = map.get("sections");
    if blocks_raw.is_none() && sections.is_none() {
        return Err("a document needs a blocks (or sections) list".to_string());
    }
    if let Some(value) = blocks_raw {
        if !value.is_array() {
            return Err("blocks must be a list of block objects".to_string());
        }
    }
    if let Some(value) = sections {
        if !value.is_array() {
            return Err("sections must be a list of section objects".to_string());
        }
    }

    let mut warnings = Vec::new();
    let mut blocks: Vec<Block> = Vec::new();
    if let Some(Value::Array(list)) = blocks_raw {
        if list.len() > MAX_BLOCKS {
            warnings.push(format!(
                "this document asked for {} blocks and {MAX_BLOCKS} is the most the writer will set, so the last {} were dropped - write the rest as a second document, or make these blocks longer",
                list.len(),
                list.len() - MAX_BLOCKS
            ));
        }
        for item in list.iter().take(MAX_BLOCKS) {
            if let Some(block) = block_from(item, &mut warnings) {
                if !block.is_empty() {
                    blocks.push(block);
                }
            }
        }
    }
    if let Some(Value::Array(list)) = sections {
        for section in list.iter().take(MAX_BLOCKS) {
            if section.is_object() {
                blocks.extend(section_blocks(section, &mut warnings));
            } else {
                let mut payload = serde_json::Map::new();
                payload.insert("kind".into(), Value::String("heading".into()));
                payload.insert("text".into(), section.clone());
                if let Some(block) = block_from(&Value::Object(payload), &mut warnings) {
                    blocks.push(block);
                }
            }
        }
    }

    // A page break can only follow something, and two in a row is a blank page.
    while blocks.first().map(|block| block.kind == Kind::PageBreak).unwrap_or(false) {
        blocks.remove(0);
    }
    let mut cleaned: Vec<Block> = Vec::new();
    for block in blocks {
        let last_break = cleaned
            .last()
            .map(|previous| previous.kind == Kind::PageBreak)
            .unwrap_or(true);
        if block.kind == Kind::PageBreak && last_break {
            continue;
        }
        cleaned.push(block);
    }
    if cleaned.is_empty() {
        return Err("every block was empty - a document needs at least one line of text".to_string());
    }

    let mut title = line(map.get("title").or_else(|| map.get("name")).unwrap_or(&Value::Null), 140, &mut warnings, "title");
    if title.is_empty() {
        title = "Document".to_string();
    }
    let mut subtitle = line(map.get("subtitle").or_else(|| map.get("description")).unwrap_or(&Value::Null), 140, &mut warnings, "subtitle");
    let author = line(map.get("author").or_else(|| map.get("by")).unwrap_or(&Value::Null), 140, &mut warnings, "author");
    let mut date = line(map.get("date").or_else(|| map.get("period")).unwrap_or(&Value::Null), 140, &mut warnings, "date");

    // The title, subtitle and date are three lines under one another on the
    // first page, so a value that repeats one above it prints that line twice.
    if same_line(&subtitle, &title) {
        subtitle.clear();
        warnings.push("the subtitle repeated the title, so it was left out".to_string());
    }
    if same_line(&date, &title) || same_line(&date, &subtitle) {
        date.clear();
        warnings.push("the date repeated the title, so it was left out".to_string());
    }

    let longest = cleaned.iter().map(|block| block.text.chars().count()).max().unwrap_or(0);
    if longest > LONG_PARAGRAPH_CHARS {
        warnings.push(format!(
            "the longest paragraph is {longest} characters; a paragraph past {LONG_PARAGRAPH_CHARS} is a section that has not been split"
        ));
    }
    if !cleaned.iter().any(|block| block.kind == Kind::Heading) {
        warnings.push(
            "the document has no headings, so it has no outline - Word's navigation pane and any table of contents will be empty"
                .to_string(),
        );
    }

    let cover = map.get("cover").and_then(Value::as_bool).unwrap_or(false);
    let contents = map
        .get("contents")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    // A document with a title page or a contents list is long enough that a
    // page number is expected; anything shorter is left clean.
    let footer = match map.get("footer") {
        None | Some(Value::Null) => {
            if cover || contents {
                "page_numbers".to_string()
            } else {
                String::new()
            }
        }
        Some(Value::Bool(true)) => "page_numbers".to_string(),
        Some(Value::Bool(false)) => String::new(),
        Some(other) => {
            let text = text_of(other);
            match text.to_ascii_lowercase().as_str() {
                "page_numbers" | "page" | "numbers" => "page_numbers".to_string(),
                "page_numbers_of" | "page_of" | "n_of_m" => "page_numbers_of".to_string(),
                "none" | "no" => String::new(),
                _ => text,
            }
        }
    };

    let mut doc = Doc {
        title,
        subtitle,
        author,
        date,
        blocks: cleaned,
        cover,
        contents,
        numbered_headings: map
            .get("numbered_headings")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        page: text_of(map.get("page_size").or_else(|| map.get("page")).unwrap_or(&Value::Null)),
        footer,
        warnings,
    };

    // A heading that repeats the title, or one named "Contents" beside the
    // generated list, prints the same words twice on one page.
    if doc.blocks.len() > 1 {
        let repeats_title = doc.blocks.first().is_some_and(|block| {
            block.kind == Kind::Heading && block.text.trim().eq_ignore_ascii_case(doc.title.trim())
        });
        if repeats_title {
            doc.blocks.remove(0);
            doc.warnings.push(
                "the first heading repeated the title, so it was left out".to_string(),
            );
        }
    }
    if doc.contents {
        let label = doc.blocks.iter().position(|block| {
            block.kind == Kind::Heading && block.text.trim().eq_ignore_ascii_case("Contents")
        });
        if let Some(index) = label {
            doc.blocks.remove(index);
            doc.warnings.push(
                "a heading named \"Contents\" was left out: the contents list carries that label"
                    .to_string(),
            );
        }
    }

    doc.warnings.dedup();
    Ok(doc)
}

// ---------------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------------

fn page_size(name: &str) -> (u32, u32) {
    match name.to_ascii_lowercase().as_str() {
        "letter" => (12240, 15840),
        _ => (11906, 16838),
    }
}

fn runs(text: &str) -> String {
    // `**bold**` and `` `code` `` are the two markers a model writes.
    let mut xml = String::new();
    let mut bold = false;
    let mut code = false;
    let mut buffer = String::new();
    let mut flush = |buffer: &mut String, bold: bool, code: bool| {
        if buffer.is_empty() {
            return;
        }
        let mut props = String::new();
        if bold {
            props.push_str("<w:b/>");
        }
        if code {
            props.push_str("<w:rFonts w:ascii=\"Consolas\" w:hAnsi=\"Consolas\"/>");
        }
        xml.push_str(&format!(
            "<w:r><w:rPr>{props}</w:rPr><w:t xml:space=\"preserve\">{}</w:t></w:r>",
            escape(buffer)
        ));
        buffer.clear();
    };
    let chars: Vec<char> = text.chars().collect();
    let mut index = 0;
    while index < chars.len() {
        if chars[index] == '*' && index + 1 < chars.len() && chars[index + 1] == '*' {
            flush(&mut buffer, bold, code);
            bold = !bold;
            index += 2;
            continue;
        }
        if chars[index] == '`' {
            flush(&mut buffer, bold, code);
            code = !code;
            index += 1;
            continue;
        }
        buffer.push(chars[index]);
        index += 1;
    }
    flush(&mut buffer, bold, code);
    xml
}

fn paragraph(text: &str, style: &str) -> String {
    format!("<w:p><w:pPr><w:pStyle w:val=\"{style}\"/></w:pPr>{}</w:p>", runs(text))
}

fn list_paragraph(text: &str, num_id: u32) -> String {
    format!(
        "<w:p><w:pPr><w:pStyle w:val=\"ListParagraph\"/><w:numPr><w:ilvl w:val=\"0\"/><w:numId w:val=\"{num_id}\"/></w:numPr></w:pPr>{}</w:p>",
        runs(text)
    )
}

fn table_xml(block: &Block, content_width: u32, warnings: &[String]) -> String {
    let _ = warnings;
    let columns = block.headers.len().max(1) as u32;
    let width = content_width / columns;
    let mut xml = String::from("<w:tbl><w:tblPr><w:tblW w:type=\"pct\" w:w=\"5000\"/><w:tblBorders>");
    for edge in ["top", "left", "bottom", "right", "insideH", "insideV"] {
        xml.push_str(&format!(
            "<w:{edge} w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"D9E2EC\"/>"
        ));
    }
    xml.push_str("</w:tblBorders><w:tblLayout w:type=\"fixed\"/></w:tblPr><w:tblGrid>");
    for _ in 0..columns {
        xml.push_str(&format!("<w:gridCol w:w=\"{width}\"/>"));
    }
    xml.push_str("</w:tblGrid>");
    let mut header = String::from("<w:tr><w:trPr><w:tblHeader/></w:trPr>");
    for cell in &block.headers {
        header.push_str(&format!(
            "<w:tc><w:tcPr><w:tcW w:type=\"dxa\" w:w=\"{width}\"/><w:shd w:val=\"clear\" w:color=\"auto\" w:fill=\"EEF2F6\"/></w:tcPr><w:p><w:pPr><w:pStyle w:val=\"TableCell\"/></w:pPr><w:r><w:rPr><w:b/></w:rPr><w:t xml:space=\"preserve\">{}</w:t></w:r></w:p></w:tc>",
            escape(cell)
        ));
    }
    header.push_str("</w:tr>");
    xml.push_str(&header);
    for row in &block.rows {
        xml.push_str("<w:tr>");
        for cell in row {
            xml.push_str(&format!(
                "<w:tc><w:tcPr><w:tcW w:type=\"dxa\" w:w=\"{width}\"/></w:tcPr><w:p><w:pPr><w:pStyle w:val=\"TableCell\"/></w:pPr>{}</w:p></w:tc>",
                runs(cell)
            ));
        }
        xml.push_str("</w:tr>");
    }
    xml.push_str("</w:tbl>");
    if !block.caption.is_empty() {
        xml.push_str(&paragraph(&block.caption, "Caption"));
    }
    xml
}

fn callout_xml(block: &Block, content_width: u32) -> String {
    let mut inner = String::new();
    if !block.caption.is_empty() {
        inner.push_str(&format!(
            "<w:p><w:pPr><w:pStyle w:val=\"CalloutHeading\"/></w:pPr>{}</w:p>",
            runs(&block.caption)
        ));
    }
    if !block.text.is_empty() {
        inner.push_str(&format!(
            "<w:p><w:pPr><w:pStyle w:val=\"Callout\"/></w:pPr>{}</w:p>",
            runs(&block.text)
        ));
    }
    format!(
        "<w:tbl><w:tblPr><w:tblW w:type=\"dxa\" w:w=\"{content_width}\"/><w:tblBorders>\
         <w:top w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"CBD2D9\"/>\
         <w:left w:val=\"single\" w:sz=\"18\" w:space=\"0\" w:color=\"0E7C7B\"/>\
         <w:bottom w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"CBD2D9\"/>\
         <w:right w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"CBD2D9\"/>\
         </w:tblBorders></w:tblPr><w:tblGrid><w:gridCol w:w=\"{content_width}\"/></w:tblGrid>\
         <w:tr><w:tc><w:tcPr><w:tcW w:type=\"dxa\" w:w=\"{content_width}\"/>\
         <w:shd w:val=\"clear\" w:color=\"auto\" w:fill=\"F5F7FA\"/></w:tcPr>{inner}</w:tc></w:tr></w:tbl>"
    )
}

/// The contents list: its own heading, then one line per heading in the body.
fn contents_xml(doc: &Doc) -> String {
    let mut xml = paragraph("Contents", "Heading1");
    for (level, text) in doc.contents_entries() {
        xml.push_str(&paragraph(&text, &format!("TOC{}", level.min(3))));
    }
    xml
}

fn document_xml(doc: &Doc, content_width: u32, drawings: &[Option<String>]) -> String {
    let mut body = String::new();
    if doc.cover {
        body.push_str(&paragraph(&doc.title, "Title"));
        if !doc.subtitle.is_empty() {
            body.push_str(&paragraph(&doc.subtitle, "Subtitle"));
        }
        if !doc.author.is_empty() || !doc.date.is_empty() {
            let line = [doc.author.as_str(), doc.date.as_str()]
                .iter()
                .filter(|part| !part.is_empty())
                .cloned()
                .collect::<Vec<_>>()
                .join("  \u{00b7}  ");
            body.push_str(&paragraph(&line, "Subtitle"));
        }
        body.push_str("<w:p><w:r><w:br w:type=\"page\"/></w:r></w:p>");
        if doc.contents {
            body.push_str(&contents_xml(doc));
            body.push_str("<w:p><w:r><w:br w:type=\"page\"/></w:r></w:p>");
        }
    } else {
        body.push_str(&paragraph(&doc.title, "Title"));
        if !doc.subtitle.is_empty() {
            body.push_str(&paragraph(&doc.subtitle, "Subtitle"));
        }
        if !doc.author.is_empty() || !doc.date.is_empty() {
            let line = [doc.author.as_str(), doc.date.as_str()]
                .iter()
                .filter(|part| !part.is_empty())
                .cloned()
                .collect::<Vec<_>>()
                .join("  \u{00b7}  ");
            body.push_str(&paragraph(&line, "Subtitle"));
        }
        // A contents list is worth having without a cover page, so it is not
        // tied to one.
        if doc.contents {
            body.push_str(&contents_xml(doc));
        }
    }

    for (index, block) in doc.blocks.iter().enumerate() {
        match block.kind {
            Kind::Image => {
                if let Some(Some(drawing)) = drawings.get(index) {
                    body.push_str(drawing);
                }
            }
            Kind::Heading => {
                let style = format!("Heading{}", block.level.clamp(1, 3));
                body.push_str(&paragraph(&block.text, &style));
            }
            Kind::Paragraph => body.push_str(&paragraph(&block.text, "Normal")),
            Kind::Bullets => {
                for item in &block.items {
                    body.push_str(&list_paragraph(item, 1));
                }
            }
            Kind::Numbers => {
                for item in &block.items {
                    body.push_str(&list_paragraph(item, 2));
                }
            }
            Kind::Quote => {
                body.push_str(&paragraph(&block.text, "Quote"));
                if !block.attribution.is_empty() {
                    body.push_str(&paragraph(&format!("\u{2014} {}", block.attribution), "Caption"));
                }
            }
            Kind::Table => body.push_str(&table_xml(block, content_width, &doc.warnings)),
            Kind::Callout => body.push_str(&callout_xml(block, content_width)),
            Kind::PageBreak => body.push_str("<w:p><w:r><w:br w:type=\"page\"/></w:r></w:p>"),
        }
    }

    let (page_w, page_h) = page_size(&doc.page);
    let margin = 1440u32;
    let footer = !doc.footer.trim().is_empty();
    // References come before the page setup, and `titlePg` after it: the order
    // is the schema's, and a viewer is strict about it.
    let mut references = String::new();
    if footer {
        references.push_str("<w:footerReference w:type=\"default\" r:id=\"rId3\"/>");
        if doc.cover {
            references.push_str("<w:footerReference w:type=\"first\" r:id=\"rId4\"/>");
        }
    }
    let title_page = if footer && doc.cover { "<w:titlePg/>" } else { "" };
    let sect = format!(
        "<w:sectPr>{references}<w:pgSz w:w=\"{page_w}\" w:h=\"{page_h}\"/>\
         <w:pgMar w:top=\"{margin}\" w:right=\"{margin}\" w:bottom=\"{margin}\" w:left=\"{margin}\" \
         w:header=\"720\" w:footer=\"720\" w:gutter=\"0\"/>{title_page}</w:sectPr>"
    );
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
         <w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\" \
         xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" \
         xmlns:wp=\"http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing\">\
         <w:body>{body}{sect}</w:body></w:document>"
    )
}

/// The page-number footer, or the words the document asked for.
fn footer_xml(doc: &Doc) -> String {
    let page = "<w:fldSimple w:instr=\" PAGE \"><w:r><w:t>1</w:t></w:r></w:fldSimple>";
    let mut inner = String::new();
    match doc.footer.trim().to_ascii_lowercase().as_str() {
        "page_numbers" => inner.push_str(page),
        "page_numbers_of" => {
            inner.push_str("<w:r><w:t xml:space=\"preserve\">Page </w:t></w:r>");
            inner.push_str(page);
            inner.push_str("<w:r><w:t xml:space=\"preserve\"> of </w:t></w:r>");
            inner.push_str(
                "<w:fldSimple w:instr=\" NUMPAGES \"><w:r><w:t>1</w:t></w:r></w:fldSimple>",
            );
        }
        _ => inner.push_str(&runs(&doc.footer)),
    }
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
         <w:ftr xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\">\
         <w:p><w:pPr><w:pStyle w:val=\"Footer\"/></w:pPr>{inner}</w:p></w:ftr>"
    )
}

/// A title page carries no number, so it needs a footer of its own that is
/// blank rather than none at all: a missing "first" footer falls back to the
/// default one.
fn empty_footer_xml() -> String {
    "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
     <w:ftr xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\">\
     <w:p><w:pPr><w:pStyle w:val=\"Footer\"/></w:pPr></w:p></w:ftr>"
        .to_string()
}

/// A PNG or a JPEG, told apart by the bytes rather than by the extension: a
/// file named `.png` that is a GIF is refused, not embedded as a broken one.
pub(crate) fn image_kind(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        Some("png")
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("jpeg")
    } else {
        None
    }
}

/// The picture's own size, so the box it is drawn in keeps its shape.
pub(crate) fn image_size(bytes: &[u8]) -> Option<(u32, u32)> {
    if image_kind(bytes) == Some("png") {
        if bytes.len() < 24 {
            return None;
        }
        let width = u32::from_be_bytes(bytes[16..20].try_into().ok()?);
        let height = u32::from_be_bytes(bytes[20..24].try_into().ok()?);
        return (width > 0 && height > 0).then_some((width, height));
    }
    let mut at = 2usize;
    while at + 9 < bytes.len() {
        if bytes[at] != 0xFF {
            at += 1;
            continue;
        }
        let marker = bytes[at + 1];
        if marker == 0xD8 || marker == 0xD9 || (0xD0..=0xD7).contains(&marker) {
            at += 2;
            continue;
        }
        let length = u16::from_be_bytes([bytes[at + 2], bytes[at + 3]]) as usize;
        if matches!(
            marker,
            0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
        ) {
            let height = u16::from_be_bytes([bytes[at + 5], bytes[at + 6]]) as u32;
            let width = u16::from_be_bytes([bytes[at + 7], bytes[at + 8]]) as u32;
            return (width > 0 && height > 0).then_some((width, height));
        }
        at += 2 + length;
    }
    None
}

/// The box an image is drawn in, in EMU, from the column width and the
/// picture's own proportions. A tall picture is capped by height, not stretched
/// off the page.
fn image_extent(column_twips: u32, percent: usize, natural: (u32, u32)) -> (i64, i64) {
    const EMU_PER_TWIP: i64 = 635;
    const MAX_CY: i64 = 914_400 * 7;
    let mut cx = (column_twips as i64 * EMU_PER_TWIP * percent.clamp(10, 100) as i64) / 100;
    let mut cy = cx * natural.1 as i64 / natural.0 as i64;
    if cy > MAX_CY {
        cx = cx * MAX_CY / cy;
        cy = MAX_CY;
    }
    (cx.max(1), cy.max(1))
}

fn drawing_xml(rid: &str, name: &str, alt: &str, cx: i64, cy: i64, id: usize) -> String {
    let alt = escape(alt);
    format!(
        "<w:p><w:pPr><w:pStyle w:val=\"Figure\"/></w:pPr><w:r><w:drawing>\
         <wp:inline distT=\"0\" distB=\"0\" distL=\"0\" distR=\"0\">\
         <wp:extent cx=\"{cx}\" cy=\"{cy}\"/>\
         <wp:docPr id=\"{id}\" name=\"Picture {id}\" descr=\"{alt}\"/>\
         <a:graphic xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\">\
         <a:graphicData uri=\"http://schemas.openxmlformats.org/drawingml/2006/picture\">\
         <pic:pic xmlns:pic=\"http://schemas.openxmlformats.org/drawingml/2006/picture\">\
         <pic:nvPicPr><pic:cNvPr id=\"{id}\" name=\"{}\" descr=\"{alt}\"/><pic:cNvPicPr/></pic:nvPicPr>\
         <pic:blipFill><a:blip r:embed=\"{rid}\"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>\
         <pic:spPr><a:xfrm><a:off x=\"0\" y=\"0\"/><a:ext cx=\"{cx}\" cy=\"{cy}\"/></a:xfrm>\
         <a:prstGeom prst=\"rect\"><a:avLst/></a:prstGeom></pic:spPr>\
         </pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>",
        escape(name)
    )
}

fn styles_xml() -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
         <w:styles xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\">\
         <w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii=\"Calibri\" w:hAnsi=\"Calibri\" w:cs=\"Calibri\"/>\
         <w:sz w:val=\"22\"/><w:szCs w:val=\"22\"/></w:rPr></w:rPrDefault>\
         <w:pPrDefault><w:pPr><w:spacing w:after=\"140\" w:line=\"276\" w:lineRule=\"auto\"/></w:pPr></w:pPrDefault>\
         </w:docDefaults>\
         {normal}{title}{subtitle}{h1}{h2}{h3}{quote}{caption}{list}{tablecell}{figure}{footer}{toc1}{toc2}{toc3}\
         </w:styles>",
        normal = style("Normal", "Normal", "<w:spacing w:after=\"140\" w:line=\"276\" w:lineRule=\"auto\"/>", ""),
        title = style("Title", "Title", "<w:spacing w:before=\"0\" w:after=\"120\"/>", "<w:b/><w:sz w:val=\"44\"/><w:color w:val=\"1F2933\"/>"),
        subtitle = style("Subtitle", "Subtitle", "<w:spacing w:after=\"240\"/>", "<w:sz w:val=\"26\"/><w:color w:val=\"7B8794\"/>"),
        h1 = style("Heading1", "Heading 1", "<w:keepNext/><w:spacing w:before=\"320\" w:after=\"120\"/><w:outlineLvl w:val=\"0\"/>", "<w:b/><w:sz w:val=\"32\"/><w:color w:val=\"1F2933\"/>"),
        h2 = style("Heading2", "Heading 2", "<w:keepNext/><w:spacing w:before=\"260\" w:after=\"100\"/><w:outlineLvl w:val=\"1\"/>", "<w:b/><w:sz w:val=\"26\"/><w:color w:val=\"334E68\"/>"),
        h3 = style("Heading3", "Heading 3", "<w:keepNext/><w:spacing w:before=\"220\" w:after=\"80\"/><w:outlineLvl w:val=\"2\"/>", "<w:b/><w:sz w:val=\"22\"/><w:color w:val=\"3E4C59\"/>"),
        quote = style("Quote", "Quote", "<w:ind w:left=\"720\" w:right=\"720\"/><w:spacing w:before=\"120\" w:after=\"160\"/>", "<w:i/><w:color w:val=\"52606D\"/>"),
        caption = style("Caption", "Caption", "<w:spacing w:before=\"60\" w:after=\"180\"/>", "<w:i/><w:sz w:val=\"18\"/><w:color w:val=\"7B8794\"/>"),
        list = style("ListParagraph", "List Paragraph", "<w:ind w:left=\"720\" w:hanging=\"360\"/>", ""),
        tablecell = style("TableCell", "Table Cell", "<w:spacing w:before=\"40\" w:after=\"40\"/>", "<w:sz w:val=\"20\"/>"),
        figure = style("Figure", "Figure", "<w:jc w:val=\"center\"/>", ""),
        footer = style("Footer", "Footer", "<w:jc w:val=\"center\"/>", "<w:sz w:val=\"18\"/><w:color w:val=\"7B8794\"/>"),
        toc1 = style("TOC1", "toc 1", "<w:spacing w:after=\"60\"/>", ""),
        toc2 = style("TOC2", "toc 2", "<w:spacing w:after=\"60\"/><w:ind w:left=\"360\"/>", ""),
        toc3 = style("TOC3", "toc 3", "<w:spacing w:after=\"60\"/><w:ind w:left=\"720\"/>", ""),
    )
}

fn style(id: &str, name: &str, ppr: &str, rpr: &str) -> String {
    format!(
        "<w:style w:type=\"paragraph\" w:styleId=\"{id}\"><w:name w:val=\"{name}\"/><w:qFormat/>\
         <w:pPr>{ppr}</w:pPr><w:rPr>{rpr}</w:rPr></w:style>"
    )
}

fn callout_styles() -> String {
    format!(
        "{}{}",
        style("Callout", "Callout", "<w:spacing w:after=\"80\"/>", "<w:color w:val=\"3E4C59\"/>"),
        style("CalloutHeading", "Callout Heading", "<w:spacing w:after=\"60\"/>", "<w:b/><w:color w:val=\"0E7C7B\"/>"),
    )
}

fn numbering_xml() -> String {
    "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
     <w:numbering xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\">\
     <w:abstractNum w:abstractNumId=\"0\"><w:lvl w:ilvl=\"0\"><w:start w:val=\"1\"/>\
     <w:numFmt w:val=\"bullet\"/><w:lvlText w:val=\"\u{2022}\"/><w:lvlJc w:val=\"left\"/>\
     <w:pPr><w:ind w:left=\"720\" w:hanging=\"360\"/></w:pPr></w:lvl></w:abstractNum>\
     <w:abstractNum w:abstractNumId=\"1\"><w:lvl w:ilvl=\"0\"><w:start w:val=\"1\"/>\
     <w:numFmt w:val=\"decimal\"/><w:lvlText w:val=\"%1.\"/><w:lvlJc w:val=\"left\"/>\
     <w:pPr><w:ind w:left=\"720\" w:hanging=\"360\"/></w:pPr></w:lvl></w:abstractNum>\
     <w:num w:numId=\"1\"><w:abstractNumId w:val=\"0\"/></w:num>\
     <w:num w:numId=\"2\"><w:abstractNumId w:val=\"1\"/></w:num></w:numbering>"
        .to_string()
}

/// Read a `.docx` back into this block model. Refuses a document that has
/// parts the writer cannot carry (images, content controls), because rewriting
/// it without those parts would quietly change the user's file.
pub fn read(path: &Path) -> Result<Doc, String> {
    crate::docx_read::read(path)
}

pub fn build(doc: &Doc) -> Result<Package, String> {
    let mut package = Package::new();
    let (page_w, _page_h) = page_size(&doc.page);
    let content_width = page_w - 2880;

    // Pictures are read here, at the moment of writing: the spec carries the
    // path, and a path that is not a PNG or a JPEG is refused by name rather
    // than embedded as a file a viewer cannot draw.
    let mut drawings: Vec<Option<String>> = vec![None; doc.blocks.len()];
    let mut media: Vec<(String, &'static str, Vec<u8>)> = Vec::new();
    let mut media_rels: Vec<(String, String, String)> = Vec::new();
    for (index, block) in doc.blocks.iter().enumerate() {
        if block.kind != Kind::Image {
            continue;
        }
        let bytes = std::fs::read(&block.text).map_err(|error| {
            format!("could not read the image \"{}\": {error}", block.text)
        })?;
        let Some(kind) = image_kind(&bytes) else {
            return Err(format!(
                "\"{}\" is not a PNG or a JPEG, so it cannot be put in the document",
                block.text
            ));
        };
        let Some(natural) = image_size(&bytes) else {
            return Err(format!(
                "\"{}\" is a {kind} with no readable size, so it cannot be laid out",
                block.text
            ));
        };
        let number = media.len() + 1;
        let part = format!("word/media/image{number}.{kind}");
        let rid = format!("rId{}", 100 + number);
        let name = block
            .text
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or("image")
            .to_string();
        let (cx, cy) = image_extent(content_width, block.width, natural);
        drawings[index] = Some(drawing_xml(&rid, &name, &block.caption, cx, cy, index + 10));
        media_rels.push((rid, rel::IMAGE.to_string(), format!("media/image{number}.{kind}")));
        media.push((part, if kind == "png" { "image/png" } else { "image/jpeg" }, bytes));
    }
    package.add_rels(
        "",
        &[
            ("rId1".into(), rel::OFFICE_DOCUMENT.into(), "word/document.xml".into()),
            ("rId2".into(), rel::CORE_PROPERTIES.into(), "docProps/core.xml".into()),
            ("rId3".into(), rel::EXTENDED_PROPERTIES.into(), "docProps/app.xml".into()),
        ],
    );
    package.add_part("docProps/core.xml", CT_CORE, props::core_xml(&doc.title, &doc.author));
    package.add_part(
        "docProps/app.xml",
        CT_APP,
        props::app_xml("Microsoft Office Word", doc.blocks.len()),
    );
    package.add_part(
        "word/document.xml",
        CT_DOCUMENT,
        document_xml(doc, content_width, &drawings),
    );
    for (part, content_type, bytes) in media {
        package.add_part(&part, content_type, bytes);
    }
    package.add_part(
        "word/styles.xml",
        CT_STYLES,
        styles_xml().replace("</w:styles>", &format!("{}</w:styles>", callout_styles())),
    );
    package.add_part("word/numbering.xml", CT_NUMBERING, numbering_xml());
    let mut rels = vec![
        ("rId1".to_string(), rel::STYLES.to_string(), "styles.xml".to_string()),
        ("rId2".to_string(), rel::NUMBERING.to_string(), "numbering.xml".to_string()),
    ];
    if !doc.footer.trim().is_empty() {
        package.add_part("word/footer1.xml", CT_FOOTER, footer_xml(doc));
        rels.push(("rId3".to_string(), rel::FOOTER.to_string(), "footer1.xml".to_string()));
        if doc.cover {
            package.add_part("word/footer2.xml", CT_FOOTER, empty_footer_xml());
            rels.push(("rId4".to_string(), rel::FOOTER.to_string(), "footer2.xml".to_string()));
        }
    }
    rels.extend(media_rels);
    package.add_rels("word/document.xml", &rels);
    Ok(package)
}

pub fn write(doc: &Doc, path: &Path) -> Result<u64, String> {
    let package = build(doc)?;
    write_checked(&package, path, "document")?;
    Ok(std::fs::metadata(path).map(|meta| meta.len()).unwrap_or(0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_ragged_table_is_padded_to_its_headers() {
        let doc = parse(&json!({
            "title": "Report",
            "blocks": [
                {"kind": "heading", "level": 1, "text": "Findings"},
                {"kind": "table", "headers": ["A", "B", "C"], "rows": [["1"], ["2", "3"]], "caption": "Figures"}
            ]
        }))
        .unwrap();
        let table = doc.blocks.iter().find(|block| block.kind == Kind::Table).unwrap();
        assert_eq!(table.rows[0], vec!["1", "", ""]);
        assert_eq!(table.rows[1], vec!["2", "3", ""]);
    }

    #[test]
    fn a_header_line_that_repeats_the_title_is_left_out() {
        let doc = parse(&json!({
            "title": "Daily report: 2026-11-27",
            "subtitle": "daily report: 2026-11-27",
            "date": "Daily report: 2026-11-27",
            "blocks": [{"kind": "paragraph", "text": "Body"}]
        }))
        .unwrap();
        assert!(doc.subtitle.is_empty());
        assert!(doc.date.is_empty());
    }

    #[test]
    fn a_first_heading_that_repeats_the_title_is_left_out() {
        let doc = parse(&json!({
            "title": "Scope",
            "blocks": [
                {"kind": "heading", "level": 1, "text": "Scope"},
                {"kind": "paragraph", "text": "Body."}
            ]
        }))
        .unwrap();
        assert_eq!(doc.blocks.len(), 1);
        assert!(
            doc.warnings.iter().any(|warning| warning.contains("repeated the title")),
            "the writer says what it left out: {:?}",
            doc.warnings
        );
    }

    #[test]
    fn a_heading_named_contents_is_left_out_when_the_list_is_generated() {
        let doc = parse(&json!({
            "title": "Guide",
            "contents": true,
            "blocks": [
                {"kind": "heading", "level": 1, "text": "Contents"},
                {"kind": "heading", "level": 1, "text": "Start"}
            ]
        }))
        .unwrap();
        assert!(
            doc.blocks.iter().all(|block| block.text != "Contents"),
            "the contents list carries the label, not the body"
        );
    }

    #[test]
    fn a_cover_page_carries_no_page_number_and_the_rest_do() {
        let doc = parse(&json!({
            "title": "Report",
            "cover": true,
            "contents": true,
            "blocks": [{"kind": "paragraph", "text": "Body."}]
        }))
        .unwrap();
        assert_eq!(doc.footer, "page_numbers", "a long document is numbered");
        let root = std::env::temp_dir().join(format!("jynuu-footer-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("report.docx");
        write(&doc, &path).unwrap();
        assert!(crate::ooxml::problems(&path).is_empty());
        let read = read(&path).unwrap();
        assert_eq!(read.footer, "page_numbers", "the footer comes back as a rule");

        use std::io::Read;
        let file = std::fs::File::open(&path).unwrap();
        let mut archive = zip::ZipArchive::new(file).unwrap();
        let mut page = String::new();
        archive
            .by_name("word/footer1.xml")
            .unwrap()
            .read_to_string(&mut page)
            .unwrap();
        assert!(page.contains("PAGE"), "the default footer numbers the pages");
        let mut first = String::new();
        archive
            .by_name("word/footer2.xml")
            .unwrap()
            .read_to_string(&mut first)
            .unwrap();
        assert!(!first.contains("PAGE"), "the title page has a blank footer");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_document_with_nothing_in_it_is_an_error() {
        assert!(parse(&json!({"title": "x", "blocks": []})).is_err());
    }

    #[test]
    fn the_contents_entries_are_numbered_when_asked() {
        let doc = parse(&json!({
            "title": "Report",
            "numbered_headings": true,
            "blocks": [
                {"kind": "heading", "level": 1, "text": "One"},
                {"kind": "heading", "level": 2, "text": "One A"},
                {"kind": "heading", "level": 1, "text": "Two"}
            ]
        }))
        .unwrap();
        let entries = doc.contents_entries();
        assert_eq!(entries[0].1, "1. One");
        assert_eq!(entries[1].1, "1.1. One A");
        assert_eq!(entries[2].1, "2. Two");
    }

    #[test]
    fn the_written_package_holds_together() {
        let root = std::env::temp_dir().join(format!("jynuu-doc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("memo.docx");
        let doc = parse(&json!({
            "title": "Memo",
            "subtitle": "To the board",
            "cover": true,
            "blocks": [
                {"kind": "heading", "level": 1, "text": "Recommendation"},
                {"kind": "paragraph", "text": "We should **stop** spending."},
                {"kind": "bullets", "items": ["One", "Two"]},
                {"kind": "numbers", "items": ["First", "Second"]},
                {"kind": "table", "headers": ["Item", "Cost"], "rows": [["Hosting", "120"]]},
                {"kind": "quote", "text": "Less is more", "attribution": "Mies"},
                {"kind": "callout", "heading": "Note", "text": "Figures are estimates"},
                {"kind": "page_break"},
                {"kind": "paragraph", "text": "Appendix"}
            ]
        }))
        .unwrap();
        write(&doc, &path).unwrap();
        assert!(crate::ooxml::problems(&path).is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }
}
