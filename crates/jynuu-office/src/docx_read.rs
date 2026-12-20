//! Reading a `.docx` back into the same block model the writer emits.
//!
//! `revise_document` has to change a document the user already has, so this is
//! the inverse of the writer rather than a general Word reader. It reads what
//! the writer can represent — headings, paragraphs, bullet and numbered lists,
//! quotes, callouts, tables and page breaks — and **refuses** a document that
//! has anything it cannot name (images, content controls) instead of rewriting
//! it without those parts. Losing a picture silently is worse than saying no.

use crate::document::{Block, Doc, Kind};
use quick_xml::events::{BytesStart, Event};
use quick_xml::Reader;
use std::io::Read;
use std::path::Path;

/// What one paragraph contributed before it is classified.
#[derive(Default)]
struct Pending {
    style: String,
    number_id: String,
    text: String,
    page_break: bool,
}

impl Pending {
    fn is_empty(&self) -> bool {
        self.text.trim().is_empty() && !self.page_break
    }
}

pub fn read(path: &Path) -> Result<Doc, String> {
    let xml = part(path, "word/document.xml")?;
    let body = body_blocks(&xml)?;

    let title = body
        .title
        .clone()
        .or_else(|| {
            body.blocks
                .iter()
                .find(|block| block.kind == Kind::Heading)
                .map(|block| block.text.clone())
        })
        .unwrap_or_else(|| "Document".to_string());

    if body.blocks.is_empty() {
        return Err(
            "this document has no body text this build can read, so there is nothing to revise"
                .to_string(),
        );
    }

    Ok(Doc {
        title,
        subtitle: body.subtitle,
        author: String::new(),
        date: body.date,
        blocks: body.blocks,
        cover: body.cover,
        contents: body.contents,
        numbered_headings: body.numbered,
        page: body.page,
        footer: footer_kind(path),
        warnings: Vec::new(),
    })
}

struct Body {
    title: Option<String>,
    subtitle: String,
    date: String,
    blocks: Vec<Block>,
    /// A title page is the writer's title paragraph followed by a page break
    /// with nothing between it and the body.
    cover: bool,
    /// A generated contents list is TOC-styled paragraphs; it is regenerated,
    /// never carried across as body text.
    contents: bool,
    numbered: bool,
    page: String,
}

/// The writer draws a callout as a one-cell bordered table, so its `<w:tbl>` is
/// not a table to read. This classifies every table in the body in document
/// order: `true` for a callout, `false` for a table with content.
fn table_kinds(xml: &str) -> Vec<bool> {
    let mut kinds = Vec::new();
    let mut rest = xml;
    while let Some(start) = rest.find("<w:tbl>") {
        let after = &rest[start..];
        let Some(end) = after.find("</w:tbl>") else {
            break;
        };
        let table = &after[..end];
        kinds.push(
            table.matches("<w:tc>").count() == 1
                && table.matches("<w:gridCol").count() == 1
                && table.contains("w:val=\"Callout\""),
        );
        rest = &after[end + "</w:tbl>".len()..];
    }
    kinds
}

/// The cells of one table, collected as its rows arrive.
#[derive(Default)]
struct Capture {
    rows: Vec<Vec<String>>,
    row: Vec<String>,
    cell: String,
}

fn body_blocks(xml: &str) -> Result<Body, String> {
    let kinds = table_kinds(xml);
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(false);

    let mut body = Body {
        title: None,
        subtitle: String::new(),
        date: String::new(),
        blocks: Vec::new(),
        cover: false,
        contents: false,
        numbered: false,
        page: "a4".to_string(),
    };
    let mut pending: Option<Pending> = None;
    let mut in_text = false;
    let mut tables_seen = 0usize;
    let mut table: Option<Capture> = None;

    loop {
        let event = reader
            .read_event()
            .map_err(|error| format!("this .docx's text is not well-formed XML: {error}"))?;
        match event {
            Event::Eof => break,
            Event::Start(element) | Event::Empty(element) => {
                match local(&element).as_slice() {
                    b"tbl" => {
                        let callout = kinds.get(tables_seen).copied().unwrap_or(false);
                        tables_seen += 1;
                        if !callout {
                            table = Some(Capture::default());
                        }
                    }
                    b"drawing" | b"pict" | b"object" | b"AlternateContent" => {
                        return Err(
                            "this document contains an image or embedded object, which \
                             revise_document cannot carry across a rewrite"
                                .to_string(),
                        )
                    }
                    b"sdt" => {
                        return Err(
                            "this document contains a content control, which revise_document does \
                             not rewrite"
                                .to_string(),
                        )
                    }
                    b"tc" if table.is_some() => {
                        if let Some(found) = table.as_mut() {
                            found.cell.clear();
                        }
                    }
                    b"p" if table.is_none() => pending = Some(Pending::default()),
                    b"pStyle" if table.is_none() => {
                        if let Some(found) = pending.as_mut() {
                            if let Some(value) = attribute(&element, "val") {
                                found.style = value;
                            }
                        }
                    }
                    b"numId" if table.is_none() => {
                        if let Some(found) = pending.as_mut() {
                            if let Some(value) = attribute(&element, "val") {
                                found.number_id = value;
                            }
                        }
                    }
                    b"br" if table.is_none() => {
                        if attribute(&element, "type").as_deref() == Some("page") {
                            if let Some(found) = pending.as_mut() {
                                found.page_break = true;
                            }
                        }
                    }
                    b"tab" if table.is_none() => {
                        if let Some(found) = pending.as_mut() {
                            found.text.push('\t');
                        }
                    }
                    b"pgSz" => {
                        if attribute(&element, "w").as_deref() == Some("12240") {
                            body.page = "letter".to_string();
                        }
                    }
                    b"t" => in_text = true,
                    _ => {}
                }
            }
            Event::Text(text) => {
                if in_text {
                    let value = text
                        .unescape()
                        .map(|value| value.to_string())
                        .unwrap_or_default();
                    if let Some(found) = table.as_mut() {
                        found.cell.push_str(&value);
                    } else if let Some(found) = pending.as_mut() {
                        found.text.push_str(&value);
                    }
                }
            }
            Event::End(element) => match local_end(&element).as_slice() {
                b"t" => in_text = false,
                b"tc" => {
                    if let Some(found) = table.as_mut() {
                        let cell = found.cell.trim().to_string();
                        found.cell.clear();
                        found.row.push(cell);
                    }
                }
                b"tr" => {
                    if let Some(found) = table.as_mut() {
                        let row = std::mem::take(&mut found.row);
                        found.rows.push(row);
                    }
                }
                b"tbl" => {
                    if let Some(found) = table.take() {
                        if let Some(block) = table_block(found) {
                            body.blocks.push(block);
                        }
                    }
                }
                b"p" if table.is_none() => {
                    if let Some(found) = pending.take() {
                        push(&mut body, found);
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }

    Ok(body)
}

/// What the footer says, so a rewrite keeps it: the two page-number shapes the
/// writer emits, or its literal words.
fn footer_kind(path: &Path) -> String {
    let Ok(xml) = part(path, "word/footer1.xml") else {
        return String::new();
    };
    if xml.contains("NUMPAGES") {
        return "page_numbers_of".to_string();
    }
    if xml.contains("PAGE") {
        return "page_numbers".to_string();
    }
    let mut text = String::new();
    let mut rest = xml.as_str();
    while let Some(start) = rest.find("<w:t") {
        let after = &rest[start..];
        let Some(open) = after.find('>') else { break };
        let body = &after[open + 1..];
        let Some(end) = body.find("</w:t>") else { break };
        text.push_str(&unescape(&body[..end]));
        rest = &body[end + "</w:t>".len()..];
    }
    text.trim().to_string()
}

fn unescape(text: &str) -> String {
    text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

/// The first row of a table is its header row: that is the shape the writer
/// emits, and the shape it can write back.
fn table_block(capture: Capture) -> Option<Block> {
    let mut rows: Vec<Vec<String>> = capture.rows.into_iter().filter(|row| !row.is_empty()).collect();
    if rows.is_empty() {
        return None;
    }
    let mut block = Block::table(Vec::new(), Vec::new());
    let headers = rows.remove(0);
    let columns = headers.len();
    block.headers = headers;
    for mut row in rows {
        row.resize(columns, String::new());
        block.rows.push(row);
    }
    block.rows.retain(|row| row.iter().any(|cell| !cell.trim().is_empty()));
    Some(block)
}

fn push(body: &mut Body, pending: Pending) {
    if pending.is_empty() {
        return;
    }
    let text = pending.text.trim().to_string();
    let style = pending.style.as_str();

    if style == "Title" {
        if body.title.is_none() {
            body.title = Some(text);
        }
        return;
    }
    if style == "Subtitle" {
        // The first is the document's subtitle; a second subtitle line is the
        // writer's author/date line, and its text is the date it can carry.
        if body.subtitle.is_empty() {
            body.subtitle = text;
        } else if body.date.is_empty() {
            body.date = text;
        }
        return;
    }
    if pending.page_break && text.is_empty() {
        if body.blocks.is_empty() && body.title.is_some() {
            body.cover = true;
            return;
        }
        if !matches!(body.blocks.last().map(|block| &block.kind), Some(Kind::PageBreak)) {
            body.blocks.push(block(Kind::PageBreak));
        }
        return;
    }

    if style.starts_with("TOC") {
        // The list opens with the writer's own "Contents" heading. It is the
        // list's label, not a section, so it is dropped here; keeping it would
        // write a second one on the next save and list it in the contents.
        if !body.contents {
            let label = body.blocks.last().is_some_and(|block| {
                block.kind == Kind::Heading && block.text.eq_ignore_ascii_case("Contents")
            });
            if label {
                body.blocks.pop();
            }
        }
        body.contents = true;
        return;
    }

    let kind = if style.starts_with("Heading") {
        let level = style
            .trim_start_matches("Heading")
            .parse::<usize>()
            .unwrap_or(1);
        let (text, numbered) = strip_numbering(&text);
        if numbered {
            body.numbered = true;
        }
        let mut found = block(Kind::Heading);
        found.level = level.clamp(1, 3);
        found.text = text;
        body.blocks.push(found);
        return;
    } else if style == "Quote" {
        Kind::Quote
    } else if style == "CalloutHeading" {
        // A callout's heading and its body are two paragraphs in the file and
        // one block here.
        let found = match body.blocks.last_mut() {
            Some(previous) if previous.kind == Kind::Callout && previous.caption.is_empty() => previous,
            _ => {
                body.blocks.push(block(Kind::Callout));
                body.blocks.last_mut().unwrap()
            }
        };
        found.caption = text;
        return;
    } else if style == "Callout" {
        Kind::Callout
    } else if style == "Caption" {
        // A caption under a quote is its attribution; a caption under a table is
        // the table's own.
        if text.starts_with('\u{2014}') {
            if let Some(previous) = body.blocks.last_mut() {
                if previous.kind == Kind::Quote {
                    previous.attribution = text
                        .trim_start_matches('\u{2014}')
                        .trim()
                        .to_string();
                    return;
                }
            }
        }
        if let Some(previous) = body.blocks.last_mut() {
            if previous.kind == Kind::Table && previous.caption.is_empty() {
                previous.caption = text;
            }
        }
        return;
    } else if !pending.number_id.is_empty() || style == "ListParagraph" {
        if pending.number_id == "2" {
            Kind::Numbers
        } else {
            Kind::Bullets
        }
    } else {
        Kind::Paragraph
    };

    // Lists arrive one paragraph at a time and belong in one block; a callout
    // body joins the callout its heading opened.
    if let Some(previous) = body.blocks.last_mut() {
        if previous.kind == kind && matches!(kind, Kind::Bullets | Kind::Numbers | Kind::Callout) {
            if matches!(kind, Kind::Bullets | Kind::Numbers) {
                previous.items.push(text);
            } else {
                if !previous.text.is_empty() {
                    previous.text.push(' ');
                }
                previous.text.push_str(&text);
            }
            return;
        }
    }

    match kind {
        Kind::Bullets | Kind::Numbers => {
            let mut found = block(kind);
            found.items.push(text);
            body.blocks.push(found);
        }
        Kind::Callout => {
            let mut found = block(Kind::Callout);
            found.text = text;
            body.blocks.push(found);
        }
        Kind::Quote => {
            let mut found = block(Kind::Quote);
            found.text = text;
            body.blocks.push(found);
        }
        _ => {
            let mut found = block(Kind::Paragraph);
            found.text = text;
            body.blocks.push(found);
        }
    }
}

/// A numbered heading is written as `1.2. Title`; the writer regenerates the
/// number from the outline, so it is read back as plain text.
fn strip_numbering(text: &str) -> (String, bool) {
    let trimmed = text.trim_start();
    let mut seen_digit = false;
    for (index, ch) in trimmed.char_indices() {
        match ch {
            '0'..='9' => seen_digit = true,
            '.' if seen_digit => {}
            ' ' if seen_digit => {
                if trimmed[..index].ends_with('.') {
                    return (trimmed[index..].trim_start().to_string(), true);
                }
                break;
            }
            _ => break,
        }
    }
    (text.to_string(), false)
}

fn block(kind: Kind) -> Block {
    Block {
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

fn part(path: &Path, name: &str) -> Result<String, String> {
    let file = std::fs::File::open(path)
        .map_err(|error| format!("cannot open {}: {error}", path.display()))?;
    let mut archive = zip::ZipArchive::new(file)
        .map_err(|error| format!("{} is not a .docx package: {error}", path.display()))?;
    let mut entry = archive
        .by_name(name)
        .map_err(|_| format!("{} has no {name}, so it is not a Word document", path.display()))?;
    let mut bytes = Vec::new();
    entry
        .read_to_end(&mut bytes)
        .map_err(|error| format!("{} is truncated: {error}", path.display()))?;
    Ok(String::from_utf8_lossy(&bytes).to_string())
}

fn local(element: &BytesStart) -> Vec<u8> {
    let name = element.name();
    let bytes = name.as_ref();
    let start = bytes
        .iter()
        .rposition(|byte| *byte == b':')
        .map(|index| index + 1)
        .unwrap_or(0);
    bytes[start..].to_vec()
}

fn local_end(element: &quick_xml::events::BytesEnd) -> Vec<u8> {
    let name = element.name();
    let bytes = name.as_ref();
    let start = bytes
        .iter()
        .rposition(|byte| *byte == b':')
        .map(|index| index + 1)
        .unwrap_or(0);
    bytes[start..].to_vec()
}

fn attribute(element: &BytesStart, key: &str) -> Option<String> {
    for attribute in element.attributes().flatten() {
        let name = attribute.key;
        let bytes = name.as_ref();
        let local = match bytes.iter().rposition(|byte| *byte == b':') {
            Some(index) => &bytes[index + 1..],
            None => bytes,
        };
        if local == key.as_bytes() {
            return Some(String::from_utf8_lossy(&attribute.value).to_string());
        }
    }
    None
}
