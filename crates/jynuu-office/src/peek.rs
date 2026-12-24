//! Reading just enough of a file to name it.
//!
//! `peek` is the lenient opposite of the format readers: it never validates a
//! package, never refuses a document for a part it does not model, and never
//! fails a folder sort because one file is odd. It answers one question - what
//! is this file about? - with the titles the file itself states (core
//! properties, the first heading, the first slide, the first sheet, EXIF
//! description, ID3/MP4 tags, a PDF `/Title` or first-page text) and a bounded
//! plain-text excerpt a caller can use to ground the name it picks.
//!
//! Every extractor is best-effort and bounded: no full parse, no network, no
//! error path that stops the walk. A file it cannot read yields `None`, and the
//! caller falls back to cleaning the file's own name.

use std::io::Read;
use std::path::Path;

/// Characters of plain text kept in `Peek::text`.
pub const PEEK_TEXT_CHARS: usize = 4_000;
const MAX_TEXT_FILE: u64 = 8 * 1024 * 1024;
const MAX_PACKAGE_FILE: u64 = 64 * 1024 * 1024;
const MAX_HEADING_CANDIDATES: usize = 4;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Peek {
    /// Title candidates in priority order, as the file states them.
    pub titles: Vec<String>,
    /// The first few thousand characters of plain text from the content.
    pub text: String,
}

impl Peek {
    fn title(&mut self, raw: &str) {
        let clean = raw.split_whitespace().collect::<Vec<_>>().join(" ");
        let clean = clean
            .trim_matches(|c: char| c == '\u{feff}' || c == '\u{200b}' || c.is_control())
            .trim();
        let len = clean.chars().count();
        if len < 2 || len > 160 || !clean.chars().any(|c| c.is_alphabetic()) {
            return;
        }
        if self.titles.iter().any(|t| t.eq_ignore_ascii_case(clean)) {
            return;
        }
        self.titles.push(clean.to_string());
    }

    fn text(&mut self, raw: &str) {
        let used = self.text.chars().count();
        if used >= PEEK_TEXT_CHARS {
            return;
        }
        let piece: String = raw.chars().take(PEEK_TEXT_CHARS - used).collect();
        self.text.push_str(&piece);
        if !self.text.ends_with('\n') {
            self.text.push('\n');
        }
    }

    fn has_content(&self) -> bool {
        !self.titles.is_empty() || !self.text.trim().is_empty()
    }
}

/// What the file itself says about its content, or `None` when nothing can be
/// read (binary formats without a reader, empty files, missing files).
pub fn peek(path: &Path) -> Option<Peek> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() == 0 {
        return None;
    }
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    let result = match ext.as_str() {
        "docx" if meta.len() <= MAX_PACKAGE_FILE => ooxml(path, Ooxml::Docx),
        "pptx" if meta.len() <= MAX_PACKAGE_FILE => ooxml(path, Ooxml::Pptx),
        "xlsx" if meta.len() <= MAX_PACKAGE_FILE => ooxml(path, Ooxml::Xlsx),
        "pdf" if meta.len() <= MAX_PACKAGE_FILE => pdf(path),
        "md" | "markdown" => markdown(path),
        "html" | "htm" => html(path),
        "json" => json(path),
        "toml" | "yaml" | "yml" | "ini" | "cfg" | "conf" => keyed(path),
        "txt" | "log" | "csv" | "tsv" => plain(path, &ext),
        "rs" | "py" | "js" | "ts" | "tsx" | "jsx" | "go" | "java" | "c" | "cc" | "cpp" | "h"
        | "hpp" | "cs" | "rb" | "php" | "swift" | "kt" | "sh" | "bash" | "ps1" | "sql" => {
            code(path)
        }
        "jpg" | "jpeg" => jpeg(path),
        "png" => png(path),
        "mp3" => id3(path),
        "mp4" | "m4v" | "m4a" | "mov" => mp4(path),
        _ => None,
    }?;
    result.has_content().then_some(result)
}

fn read_limited(path: &Path, max: u64) -> Option<Vec<u8>> {
    let file = std::fs::File::open(path).ok()?;
    let mut buf = Vec::new();
    file.take(max).read_to_end(&mut buf).ok()?;
    Some(buf)
}

fn decode_text(bytes: &[u8]) -> Option<String> {
    if bytes.iter().take(8192).any(|b| *b == 0) {
        return None;
    }
    let bytes = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    Some(String::from_utf8_lossy(bytes).to_string())
}

fn inflate(raw: &[u8], limit: u64) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let zlib = flate2::read::ZlibDecoder::new(raw);
    if zlib.take(limit).read_to_end(&mut out).is_ok() && !out.is_empty() {
        return Some(out);
    }
    out.clear();
    let deflate = flate2::read::DeflateDecoder::new(raw);
    if deflate.take(limit).read_to_end(&mut out).is_ok() && !out.is_empty() {
        return Some(out);
    }
    None
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn xml_unescape(text: &str) -> String {
    if !text.contains('&') {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find('&') {
        out.push_str(&rest[..start]);
        rest = &rest[start..];
        let Some(end) = rest.find(';').filter(|end| *end <= 10) else {
            out.push('&');
            rest = &rest[1..];
            continue;
        };
        let entity = &rest[1..end];
        let decoded = match entity {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            "nbsp" => Some(' '),
            other => {
                let code = other
                    .strip_prefix("#x")
                    .or_else(|| other.strip_prefix("#X"))
                    .and_then(|hex| u32::from_str_radix(hex, 16).ok())
                    .or_else(|| other.strip_prefix('#').and_then(|dec| dec.parse::<u32>().ok()));
                code.and_then(char::from_u32)
            }
        };
        match decoded {
            Some(ch) => {
                out.push(ch);
                rest = &rest[end + 1..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

fn local_bytes<'a>(name: &'a [u8]) -> &'a [u8] {
    match name.iter().rposition(|byte| *byte == b':') {
        Some(index) => &name[index + 1..],
        None => name,
    }
}

fn attr_of(element: &quick_xml::events::BytesStart, key: &str) -> Option<String> {
    for attribute in element.attributes().flatten() {
        if local_bytes(attribute.key.as_ref()) == key.as_bytes() {
            if let Ok(value) = attribute.unescape_value() {
                return Some(value.into_owned());
            }
            return Some(String::from_utf8_lossy(&attribute.value).to_string());
        }
    }
    None
}

// ---------------------------------------------------------------------------
// OOXML: .docx, .pptx, .xlsx
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Ooxml {
    Docx,
    Pptx,
    Xlsx,
}

#[derive(Default)]
struct Core {
    title: Option<String>,
    subject: Option<String>,
    description: Option<String>,
}

fn zip_part(path: &Path, name: &str, max: u64) -> Option<Vec<u8>> {
    let file = std::fs::File::open(path).ok()?;
    let mut archive = zip::ZipArchive::new(file).ok()?;
    let entry = archive.by_name(name).ok()?;
    let mut buf = Vec::new();
    entry.take(max).read_to_end(&mut buf).ok()?;
    (!buf.is_empty()).then_some(buf)
}

fn ooxml(path: &Path, kind: Ooxml) -> Option<Peek> {
    let core = zip_part(path, "docProps/core.xml", 256 * 1024)
        .map(|bytes| core_props(&String::from_utf8_lossy(&bytes)))
        .unwrap_or_default();
    let mut peek = Peek::default();
    match kind {
        Ooxml::Docx => docx_body(path, &core, &mut peek),
        Ooxml::Pptx => pptx_body(path, &core, &mut peek),
        Ooxml::Xlsx => xlsx_body(path, &core, &mut peek),
    }
    Some(peek)
}

fn core_props(xml: &str) -> Core {
    let mut core = Core::default();
    let mut reader = quick_xml::Reader::from_str(xml);
    let mut field: Option<&'static str> = None;
    loop {
        match reader.read_event() {
            Ok(quick_xml::events::Event::Start(element)) => {
                field = match local_bytes(element.name().as_ref()) {
                    b"title" => Some("title"),
                    b"subject" => Some("subject"),
                    b"description" => Some("description"),
                    _ => None,
                };
            }
            Ok(quick_xml::events::Event::Text(text)) => {
                if let Some(which) = field {
                    let value = text
                        .unescape()
                        .map(|c| c.into_owned())
                        .unwrap_or_else(|_| String::from_utf8_lossy(text.as_ref()).to_string());
                    let slot = match which {
                        "title" => &mut core.title,
                        "subject" => &mut core.subject,
                        _ => &mut core.description,
                    };
                    if let Some(existing) = slot.as_mut() {
                        existing.push_str(&value);
                    } else {
                        *slot = Some(value);
                    }
                }
            }
            Ok(quick_xml::events::Event::End(_)) => field = None,
            Ok(quick_xml::events::Event::Eof) | Err(_) => break,
            _ => {}
        }
    }
    core
}

fn docx_body(path: &Path, core: &Core, peek: &mut Peek) {
    let Some(xml) = zip_part(path, "word/document.xml", 4 * 1024 * 1024) else {
        return;
    };
    let xml = String::from_utf8_lossy(&xml);
    let mut reader = quick_xml::Reader::from_str(&xml);
    let mut headings: Vec<String> = Vec::new();
    let mut first_para: Option<String> = None;
    let mut paragraphs: Vec<String> = Vec::new();
    let mut para = String::new();
    let mut style = String::new();
    let mut in_text = false;
    let mut run = String::new();
    loop {
        match reader.read_event() {
            Ok(quick_xml::events::Event::Start(element)) => {
                match local_bytes(element.name().as_ref()) {
                    b"pStyle" => style = attr_of(&element, "val").unwrap_or_default(),
                    b"t" => in_text = true,
                    _ => {}
                }
            }
            Ok(quick_xml::events::Event::Empty(element)) => {
                if local_bytes(element.name().as_ref()) == b"pStyle" {
                    style = attr_of(&element, "val").unwrap_or_default();
                }
            }
            Ok(quick_xml::events::Event::Text(text)) => {
                if in_text {
                    run.push_str(
                        &text
                            .unescape()
                            .map(|c| c.into_owned())
                            .unwrap_or_else(|_| String::from_utf8_lossy(text.as_ref()).to_string()),
                    );
                }
            }
            Ok(quick_xml::events::Event::End(element)) => {
                match local_bytes(element.name().as_ref()) {
                    b"t" => {
                        in_text = false;
                        para.push_str(&run);
                        run.clear();
                    }
                    b"p" => {
                        let text = para.trim().to_string();
                        if !text.is_empty() {
                            let is_heading = style == "Title" || style.starts_with("Heading");
                            if is_heading {
                                if headings.len() < MAX_HEADING_CANDIDATES {
                                    headings.push(text.clone());
                                }
                            } else if first_para.is_none() {
                                first_para = Some(text.clone());
                            }
                            if paragraphs.len() < 60 {
                                paragraphs.push(text);
                            }
                        }
                        para.clear();
                        style.clear();
                    }
                    _ => {}
                }
            }
            Ok(quick_xml::events::Event::Eof) | Err(_) => break,
            _ => {}
        }
    }
    for text in &headings {
        peek.title(text);
    }
    if let Some(text) = &core.title {
        peek.title(text);
    }
    if let Some(text) = &first_para {
        peek.title(text);
    }
    for text in &paragraphs {
        peek.text(text);
    }
    for extra in [&core.subject, &core.description].into_iter().flatten() {
        peek.text(extra);
    }
}

fn pptx_body(path: &Path, core: &Core, peek: &mut Peek) {
    let mut headings: Vec<String> = Vec::new();
    let mut paragraphs: Vec<String> = Vec::new();
    for number in 1..=4 {
        let Some(bytes) = zip_part(path, &format!("ppt/slides/slide{number}.xml"), 4 * 1024 * 1024) else {
            break;
        };
        let text = String::from_utf8_lossy(&bytes);
        let mut reader = quick_xml::Reader::from_str(&text);
        let mut slide_title: Option<String> = None;
        let mut para = String::new();
        let mut in_text = false;
        let mut run = String::new();
        loop {
            match reader.read_event() {
                Ok(quick_xml::events::Event::Start(element)) => {
                    if local_bytes(element.name().as_ref()) == b"t" {
                        in_text = true;
                    }
                }
                Ok(quick_xml::events::Event::Text(t)) => {
                    if in_text {
                        run.push_str(
                            &t.unescape()
                                .map(|c| c.into_owned())
                                .unwrap_or_else(|_| String::from_utf8_lossy(t.as_ref()).to_string()),
                        );
                    }
                }
                Ok(quick_xml::events::Event::End(element)) => match local_bytes(element.name().as_ref()) {
                    b"t" => {
                        in_text = false;
                        para.push_str(&run);
                        run.clear();
                    }
                    b"p" => {
                        let text = para.trim().to_string();
                        if !text.is_empty() {
                            if slide_title.is_none() {
                                slide_title = Some(text.clone());
                            }
                            if paragraphs.len() < 60 {
                                paragraphs.push(text);
                            }
                        }
                        para.clear();
                    }
                    _ => {}
                },
                Ok(quick_xml::events::Event::Eof) | Err(_) => break,
                _ => {}
            }
        }
        if let Some(title) = slide_title {
            if headings.len() < MAX_HEADING_CANDIDATES {
                headings.push(title);
            }
        }
    }
    for text in &headings {
        peek.title(text);
    }
    if let Some(text) = &core.title {
        peek.title(text);
    }
    for text in &paragraphs {
        peek.text(text);
    }
    for extra in [&core.subject, &core.description].into_iter().flatten() {
        peek.text(extra);
    }
}

fn xlsx_body(path: &Path, core: &Core, peek: &mut Peek) {
    let mut sheet: Option<String> = None;
    if let Some(bytes) = zip_part(path, "xl/workbook.xml", 1024 * 1024) {
        let text = String::from_utf8_lossy(&bytes);
        let mut reader = quick_xml::Reader::from_str(&text);
        loop {
            match reader.read_event() {
                Ok(quick_xml::events::Event::Start(element))
                | Ok(quick_xml::events::Event::Empty(element)) => {
                    if local_bytes(element.name().as_ref()) == b"sheet" {
                        if let Some(name) = attr_of(&element, "name") {
                            sheet = Some(name);
                            break;
                        }
                    }
                }
                Ok(quick_xml::events::Event::Eof) | Err(_) => break,
                _ => {}
            }
        }
    }
    let mut strings: Vec<String> = Vec::new();
    if let Some(bytes) = zip_part(path, "xl/sharedStrings.xml", 2 * 1024 * 1024) {
        let text = String::from_utf8_lossy(&bytes);
        let mut reader = quick_xml::Reader::from_str(&text);
        let mut in_text = false;
        let mut current = String::new();
        loop {
            match reader.read_event() {
                Ok(quick_xml::events::Event::Start(element)) => {
                    if local_bytes(element.name().as_ref()) == b"t" {
                        in_text = true;
                        current.clear();
                    }
                }
                Ok(quick_xml::events::Event::Text(t)) => {
                    if in_text {
                        current.push_str(
                            &t.unescape()
                                .map(|c| c.into_owned())
                                .unwrap_or_else(|_| String::from_utf8_lossy(t.as_ref()).to_string()),
                        );
                    }
                }
                Ok(quick_xml::events::Event::End(element)) => {
                    if local_bytes(element.name().as_ref()) == b"t" {
                        in_text = false;
                        let value = current.trim().to_string();
                        if !value.is_empty() && strings.len() < 40 {
                            strings.push(value);
                        }
                    }
                }
                Ok(quick_xml::events::Event::Eof) | Err(_) => break,
                _ => {}
            }
        }
    }
    if strings.is_empty() {
        if let Some(bytes) = zip_part(path, "xl/worksheets/sheet1.xml", 2 * 1024 * 1024) {
            let text = String::from_utf8_lossy(&bytes);
            let mut reader = quick_xml::Reader::from_str(&text);
            let mut in_text = false;
            let mut current = String::new();
            loop {
                match reader.read_event() {
                    Ok(quick_xml::events::Event::Start(element)) => {
                        if local_bytes(element.name().as_ref()) == b"t" {
                            in_text = true;
                            current.clear();
                        }
                    }
                    Ok(quick_xml::events::Event::Text(t)) => {
                        if in_text {
                            current.push_str(
                                &t.unescape()
                                    .map(|c| c.into_owned())
                                    .unwrap_or_else(|_| String::from_utf8_lossy(t.as_ref()).to_string()),
                            );
                        }
                    }
                    Ok(quick_xml::events::Event::End(element)) => {
                        if local_bytes(element.name().as_ref()) == b"t" {
                            in_text = false;
                            let value = current.trim().to_string();
                            if !value.is_empty() && strings.len() < 40 {
                                strings.push(value);
                            }
                        }
                    }
                    Ok(quick_xml::events::Event::Eof) | Err(_) => break,
                    _ => {}
                }
            }
        }
    }
    if let Some(text) = &core.title {
        peek.title(text);
    }
    if let Some(text) = &sheet {
        peek.title(text);
    }
    for text in &strings {
        peek.text(text);
    }
    for extra in [&core.subject, &core.description].into_iter().flatten() {
        peek.text(extra);
    }
}

// ---------------------------------------------------------------------------
// PDF: /Title in the Info dictionary, then the first page's text operators
// ---------------------------------------------------------------------------

fn pdf(path: &Path) -> Option<Peek> {
    let bytes = read_limited(path, MAX_PACKAGE_FILE)?;
    if !bytes.starts_with(b"%PDF") {
        return None;
    }
    let mut peek = Peek::default();
    if let Some(title) = pdf_info_title(&bytes) {
        peek.title(&title);
    }
    let text = pdf_text(&bytes);
    if !text.trim().is_empty() {
        peek.text(&text);
    }
    Some(peek)
}

fn pdf_info_title(bytes: &[u8]) -> Option<String> {
    let mut pos = 0usize;
    while let Some(found) = find(&bytes[pos..], b"/Title") {
        let after = pos + found + 6;
        let mut cursor = after;
        while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        let decoded = match bytes.get(cursor)? {
            b'(' => pdf_literal_string(bytes, cursor).map(|(text, _)| text),
            b'<' => pdf_hex_string(bytes, cursor).map(|(text, _)| text),
            _ => None,
        };
        if let Some(text) = decoded {
            let clean = text.trim_matches(|c: char| c == '\u{feff}' || c.is_control()).trim().to_string();
            if clean.chars().count() >= 2 {
                return Some(clean);
            }
        }
        pos = after;
        if pos >= bytes.len() {
            break;
        }
    }
    None
}

fn pdf_literal_string(bytes: &[u8], open: usize) -> Option<(String, usize)> {
    let mut out: Vec<u8> = Vec::new();
    let mut depth = 1usize;
    let mut i = open + 1;
    while i < bytes.len() && out.len() < 512 {
        match bytes[i] {
            b'\\' => {
                i += 1;
                let next = *bytes.get(i)?;
                match next {
                    b'n' => out.push(b'\n'),
                    b'r' => out.push(b'\r'),
                    b't' => out.push(b'\t'),
                    b'b' => out.push(8),
                    b'f' => out.push(12),
                    b'(' | b')' | b'\\' => out.push(next),
                    b'\r' => {
                        if bytes.get(i + 1) == Some(&b'\n') {
                            i += 1;
                        }
                    }
                    b'\n' => {}
                    b'0'..=b'7' => {
                        let mut value = (next - b'0') as u32;
                        for _ in 0..2 {
                            match bytes.get(i + 1) {
                                Some(d @ b'0'..=b'7') => {
                                    value = value * 8 + (d - b'0') as u32;
                                    i += 1;
                                }
                                _ => break,
                            }
                        }
                        out.push((value & 0xFF) as u8);
                    }
                    other => out.push(other),
                }
            }
            b'(' => {
                depth += 1;
                out.push(b'(');
            }
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Some((decode_pdf_bytes(&out), i + 1));
                }
                out.push(b')');
            }
            other => out.push(other),
        }
        i += 1;
    }
    None
}

fn pdf_hex_string(bytes: &[u8], open: usize) -> Option<(String, usize)> {
    let mut hex = Vec::new();
    let mut i = open + 1;
    while i < bytes.len() && hex.len() < 1024 {
        match bytes[i] {
            b'>' => {
                if hex.len() % 2 == 1 {
                    hex.push(b'0');
                }
                let mut raw = Vec::with_capacity(hex.len() / 2);
                for pair in hex.chunks(2) {
                    let high = (pair[0] as char).to_digit(16)?;
                    let low = (pair[1] as char).to_digit(16)?;
                    raw.push((high * 16 + low) as u8);
                }
                return Some((decode_pdf_bytes(&raw), i + 1));
            }
            c if c.is_ascii_hexdigit() => hex.push(c),
            c if c.is_ascii_whitespace() => {}
            _ => return None,
        }
        i += 1;
    }
    None
}

fn decode_pdf_bytes(raw: &[u8]) -> String {
    if raw.starts_with(&[0xFE, 0xFF]) {
        let units: Vec<u16> = raw[2..]
            .chunks(2)
            .filter(|c| c.len() == 2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        String::from_utf16_lossy(&units)
    } else {
        raw.iter().map(|b| *b as char).collect()
    }
}

fn pdf_text(bytes: &[u8]) -> String {
    let mut out = String::new();
    let mut pos = 0usize;
    let mut streams = 0usize;
    while out.chars().count() < PEEK_TEXT_CHARS && streams < 24 && pos < bytes.len() {
        let Some(found) = find(&bytes[pos..], b"stream") else {
            break;
        };
        let keyword = pos + found;
        let mut data_start = keyword + 6;
        if bytes.get(data_start) == Some(&b'\r') {
            data_start += 1;
        }
        if bytes.get(data_start) != Some(&b'\n') {
            pos = keyword + 6;
            continue;
        }
        data_start += 1;
        let Some(end_rel) = find(&bytes[data_start..], b"endstream") else {
            break;
        };
        let data_end = data_start + end_rel;
        let dict_start = keyword.saturating_sub(400);
        let dict = &bytes[dict_start..keyword];
        let raw = &bytes[data_start..data_end];
        pos = data_end + 9;
        if find(dict, b"/Image").is_some()
            || find(dict, b"/DCTDecode").is_some()
            || find(dict, b"/JPXDecode").is_some()
        {
            continue;
        }
        streams += 1;
        let decoded = if find(dict, b"FlateDecode").is_some() {
            inflate(raw, 4 * 1024 * 1024)
        } else if find(dict, b"/Length").is_some() {
            Some(raw.to_vec())
        } else {
            None
        };
        if let Some(content) = decoded {
            pdf_content_text(&content, &mut out);
        }
    }
    out
}

fn pdf_content_text(content: &[u8], out: &mut String) {
    let mut i = 0usize;
    let mut pending_space = false;
    while i < content.len() && out.chars().count() < PEEK_TEXT_CHARS {
        match content[i] {
            b'(' => {
                if let Some((text, next)) = pdf_literal_string(content, i) {
                    push_pdf_piece(out, &text, &mut pending_space);
                    i = next;
                    continue;
                }
            }
            b'<' if content.get(i + 1) != Some(&b'<') => {
                if let Some((text, next)) = pdf_hex_string(content, i) {
                    push_pdf_piece(out, &text, &mut pending_space);
                    i = next;
                    continue;
                }
            }
            b'T' if matches!(content.get(i + 1), Some(&b'd') | Some(&b'D') | Some(&b'*')) => {
                pending_space = true;
            }
            _ => {}
        }
        i += 1;
    }
}

fn push_pdf_piece(out: &mut String, piece: &str, pending_space: &mut bool) {
    let clean: String = piece
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let clean = clean.trim();
    if clean.is_empty() {
        return;
    }
    if (*pending_space || !out.is_empty()) && !out.ends_with(' ') && !out.ends_with('\n') {
        out.push(' ');
    }
    out.push_str(clean);
    *pending_space = false;
}

// ---------------------------------------------------------------------------
// Text formats
// ---------------------------------------------------------------------------

fn markdown(path: &Path) -> Option<Peek> {
    let bytes = read_limited(path, MAX_TEXT_FILE)?;
    let text = decode_text(&bytes)?;
    let mut peek = Peek::default();
    let mut in_front = false;
    for (index, line) in text.lines().take(200).enumerate() {
        let line = line.trim();
        if index == 0 && line == "---" {
            in_front = true;
            continue;
        }
        if in_front {
            if line == "---" {
                in_front = false;
                continue;
            }
            if let Some((key, value)) = key_value(line) {
                if matches!(key.as_str(), "title" | "name" | "subject") {
                    peek.title(&value);
                }
            }
            continue;
        }
        if line.starts_with("```") {
            continue;
        }
        if let Some(heading) = line.strip_prefix("# ") {
            peek.title(heading);
        } else if let Some(heading) = line.strip_prefix("## ") {
            peek.title(heading);
        }
    }
    peek.text(&text);
    Some(peek)
}

fn tag_inner<'a>(html: &'a str, tag: &str) -> Option<String> {
    let lower = html.to_ascii_lowercase();
    let open_prefix = format!("<{tag}");
    let mut from = 0usize;
    while let Some(found) = lower[from..].find(&open_prefix) {
        let start = from + found;
        let after = start + open_prefix.len();
        let next = lower.as_bytes().get(after).copied();
        if matches!(next, Some(b' ' | b'>' | b'\n' | b'\r' | b'\t' | b'/')) {
            let open_end = lower[after..].find('>').map(|i| after + i)?;
            let close = format!("</{tag}>");
            let close_at = lower[open_end..].find(&close).map(|i| open_end + i)?;
            return Some(html[open_end + 1..close_at].to_string());
        }
        from = after;
    }
    None
}

fn strip_tags(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut in_tag = false;
    for ch in html.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => {
                in_tag = false;
                out.push(' ');
            }
            c if !in_tag => out.push(c),
            _ => {}
        }
    }
    xml_unescape(&out)
}

fn html(path: &Path) -> Option<Peek> {
    let bytes = read_limited(path, 512 * 1024)?;
    let text = decode_text(&bytes)?;
    let mut peek = Peek::default();
    if let Some(title) = tag_inner(&text, "title") {
        peek.title(&strip_tags(&title));
    }
    if let Some(heading) = tag_inner(&text, "h1") {
        peek.title(&strip_tags(&heading));
    }
    peek.text(&strip_tags(&text));
    Some(peek)
}

fn json(path: &Path) -> Option<Peek> {
    let bytes = read_limited(path, 1024 * 1024)?;
    let text = decode_text(&bytes)?;
    let mut peek = Peek::default();
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) {
        for key in ["title", "name", "subject", "heading"] {
            if let Some(found) = value.get(key).and_then(|v| v.as_str()) {
                peek.title(found);
            }
        }
        for key in ["description", "summary", "about"] {
            if let Some(found) = value.get(key).and_then(|v| v.as_str()) {
                peek.text(found);
            }
        }
        let mut strings = Vec::new();
        collect_json_strings(&value, &mut strings, 60);
        peek.text(&strings.join(" "));
    } else {
        peek.text(&text);
    }
    Some(peek)
}

fn collect_json_strings(value: &serde_json::Value, out: &mut Vec<String>, limit: usize) {
    if out.len() >= limit {
        return;
    }
    match value {
        serde_json::Value::String(text) => out.push(text.clone()),
        serde_json::Value::Array(items) => {
            for item in items {
                collect_json_strings(item, out, limit);
            }
        }
        serde_json::Value::Object(map) => {
            for (key, item) in map {
                out.push(key.clone());
                collect_json_strings(item, out, limit);
            }
        }
        _ => {}
    }
}

fn key_value(line: &str) -> Option<(String, String)> {
    let (key, value) = line.split_once(':').or_else(|| line.split_once('='))?;
    let key = key.trim().trim_matches('"').to_ascii_lowercase();
    if key.is_empty()
        || key.len() > 24
        || !key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == ' ')
    {
        return None;
    }
    let value = value.trim().trim_matches(|c| c == '"' || c == '\'' || c == ',').trim();
    if value.is_empty() {
        return None;
    }
    Some((key, value.to_string()))
}

fn keyed(path: &Path) -> Option<Peek> {
    let bytes = read_limited(path, MAX_TEXT_FILE)?;
    let text = decode_text(&bytes)?;
    let mut peek = Peek::default();
    for line in text.lines().take(120) {
        let line = line.trim().trim_start_matches('#');
        let Some((key, value)) = key_value(line) else {
            continue;
        };
        match key.as_str() {
            "title" | "name" | "subject" | "heading" => peek.title(&value),
            "description" | "summary" => peek.text(&value),
            _ => {}
        }
        if peek.titles.len() >= MAX_HEADING_CANDIDATES {
            break;
        }
    }
    peek.text(&text);
    Some(peek)
}

fn plain(path: &Path, ext: &str) -> Option<Peek> {
    let bytes = read_limited(path, MAX_TEXT_FILE)?;
    let text = decode_text(&bytes)?;
    let mut peek = Peek::default();
    if !matches!(ext, "csv" | "tsv") {
        for line in text.lines().filter(|l| !l.trim().is_empty()).take(3) {
            let line = line.trim();
            let candidate = match line.split_once(':') {
                Some((key, value))
                    if key.len() <= 20
                        && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ' ') =>
                {
                    value.trim()
                }
                _ => line,
            };
            if !candidate.is_empty() {
                peek.title(candidate);
            }
        }
    }
    peek.text(&text);
    Some(peek)
}

const COMMENT_SKIP: &[&str] = &[
    "todo", "fixme", "note", "notes", "xxx", "hack", "bug", "copyright", "license", "spdx",
    "author", "created", "modified", "date", "email", "warning", "deprecated", "example",
    "synthetic",
];

fn code(path: &Path) -> Option<Peek> {
    let bytes = read_limited(path, MAX_TEXT_FILE)?;
    let text = decode_text(&bytes)?;
    let mut peek = Peek::default();
    for line in text.lines().take(40) {
        let line = line.trim();
        if line.is_empty() || line.starts_with("#!") {
            continue;
        }
        let comment = line
            .strip_prefix("//")
            .or_else(|| line.strip_prefix('#'))
            .or_else(|| line.strip_prefix("--"))
            .or_else(|| line.strip_prefix('*'))
            .or_else(|| line.strip_prefix("/*"))
            .map(|rest| rest.trim_start_matches('/').trim())
            .map(|rest| rest.trim_end_matches("*/").trim());
        if let Some(comment) = comment {
            if comment.is_empty() {
                continue;
            }
            let first_word = comment
                .split(|c: char| !c.is_alphanumeric())
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            if COMMENT_SKIP.contains(&first_word.as_str()) || comment.starts_with('@') {
                continue;
            }
            if comment.split_whitespace().count() >= 2 {
                peek.title(comment);
            }
            continue;
        }
        // A declaration names the module: `fn invoice_parser`, `class Ledger`.
        for keyword in ["fn ", "def ", "function ", "class ", "struct ", "interface ", "trait "] {
            if let Some(rest) = line
                .strip_prefix(keyword)
                .or_else(|| line.strip_prefix("pub ").and_then(|r| r.strip_prefix(keyword)))
            {
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_' || *c == '-')
                    .collect();
                if name.chars().count() >= 4 {
                    let words = split_identifier(&name);
                    if words.len() >= 2 || name.chars().count() >= 6 {
                        peek.title(&words.join(" "));
                    }
                }
                break;
            }
        }
        if !peek.titles.is_empty() {
            break;
        }
    }
    peek.text(&text);
    Some(peek)
}

fn split_identifier(name: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut current = String::new();
    for ch in name.chars() {
        if ch == '_' || ch == '-' || ch == ' ' {
            if !current.is_empty() {
                words.push(std::mem::take(&mut current));
            }
        } else if ch.is_uppercase() && !current.is_empty() {
            words.push(std::mem::take(&mut current));
            current.push(ch);
        } else {
            current.push(ch);
        }
    }
    if !current.is_empty() {
        words.push(current);
    }
    words
}

// ---------------------------------------------------------------------------
// Images: JPEG EXIF, PNG text chunks
// ---------------------------------------------------------------------------

fn jpeg(path: &Path) -> Option<Peek> {
    let bytes = read_limited(path, 8 * 1024 * 1024)?;
    if !bytes.starts_with(&[0xFF, 0xD8]) {
        return None;
    }
    let mut peek = Peek::default();
    let mut pos = 2usize;
    while pos + 4 <= bytes.len() {
        if bytes[pos] != 0xFF {
            break;
        }
        let marker = bytes[pos + 1];
        if marker == 0xD9 || marker == 0xDA {
            break;
        }
        if marker == 0x01 || (0xD0..=0xD8).contains(&marker) {
            pos += 2;
            continue;
        }
        let length = u16::from_be_bytes([bytes[pos + 2], bytes[pos + 3]]) as usize;
        if length < 2 || pos + 2 + length > bytes.len() {
            break;
        }
        let payload = &bytes[pos + 4..pos + 2 + length];
        if marker == 0xE1 && payload.starts_with(b"Exif\0\0") {
            exif_fields(&payload[6..], &mut peek);
            break;
        }
        pos += 2 + length;
    }
    Some(peek)
}

fn exif_fields(tiff: &[u8], peek: &mut Peek) {
    if tiff.len() < 8 {
        return;
    }
    let little = match &tiff[..2] {
        b"II" => true,
        b"MM" => false,
        _ => return,
    };
    if exif_u16(tiff, little, 2) != Some(42) {
        return;
    }
    let Some(ifd0) = exif_u32(tiff, little, 4).map(|v| v as usize) else {
        return;
    };
    let main = parse_exif_ifd(tiff, little, ifd0);
    let mut date = main.date.clone();
    let mut xp_keywords = main.xp_keywords.clone();
    if let Some(exif_offset) = main.exif_ifd {
        let sub = parse_exif_ifd(tiff, little, exif_offset);
        if let Some(found) = sub.date {
            date = Some(found);
        }
        if sub.xp_keywords.is_some() {
            xp_keywords = sub.xp_keywords;
        }
    }
    if let Some(title) = main.xp_title.as_deref().or(main.description.as_deref()) {
        peek.title(title);
    }
    if let Some(subject) = main.xp_subject.as_deref() {
        peek.title(subject);
    }
    if let Some(keywords) = xp_keywords.as_deref() {
        peek.title(keywords);
    }
    if peek.titles.is_empty() {
        if let Some(date) = date.as_deref() {
            // 2024:03:05 14:23:11 -> Photo 2024-03-05
            let day: String = date.chars().take(10).map(|c| if c == ':' { '-' } else { c }).collect();
            if day.len() == 10 && day.chars().all(|c| c.is_ascii_digit() || c == '-') {
                peek.title(&format!("Photo {day}"));
            }
        }
    }
}

fn exif_u16(tiff: &[u8], little: bool, at: usize) -> Option<u16> {
    let b = tiff.get(at..at + 2)?;
    Some(if little { u16::from_le_bytes([b[0], b[1]]) } else { u16::from_be_bytes([b[0], b[1]]) })
}

fn exif_u32(tiff: &[u8], little: bool, at: usize) -> Option<u32> {
    let b = tiff.get(at..at + 4)?;
    Some(if little {
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    } else {
        u32::from_be_bytes([b[0], b[1], b[2], b[3]])
    })
}

#[derive(Default)]
struct ExifIfd {
    description: Option<String>,
    date: Option<String>,
    xp_title: Option<String>,
    xp_subject: Option<String>,
    xp_keywords: Option<String>,
    exif_ifd: Option<usize>,
}

fn parse_exif_ifd(tiff: &[u8], little: bool, offset: usize) -> ExifIfd {
    let mut found = ExifIfd::default();
    let Some(count) = exif_u16(tiff, little, offset).map(|v| v as usize) else {
        return found;
    };
    for index in 0..count.min(128) {
        let entry = offset + 2 + index * 12;
        let Some(tag) = exif_u16(tiff, little, entry) else {
            break;
        };
        let kind = exif_u16(tiff, little, entry + 2).unwrap_or(0);
        let count = exif_u32(tiff, little, entry + 4).unwrap_or(0) as usize;
        let value_at = entry + 8;
        let ascii = |limit: usize| -> Option<String> {
            let start = if count <= 4 { value_at } else { exif_u32(tiff, little, value_at)? as usize };
            let end = start.checked_add(count.min(limit))?.min(tiff.len());
            let raw = tiff.get(start..end)?;
            let raw = raw.split(|b| *b == 0).next().unwrap_or(raw);
            let text = String::from_utf8_lossy(raw).trim().to_string();
            (!text.is_empty()).then_some(text)
        };
        let utf16 = |limit: usize| -> Option<String> {
            let start = if count <= 4 { value_at } else { exif_u32(tiff, little, value_at)? as usize };
            let end = start.checked_add(count.min(limit))?.min(tiff.len());
            let raw = tiff.get(start..end)?;
            let units: Vec<u16> = raw
                .chunks_exact(2)
                .map(|c| if little { u16::from_le_bytes([c[0], c[1]]) } else { u16::from_be_bytes([c[0], c[1]]) })
                .take_while(|u| *u != 0)
                .collect();
            let text = String::from_utf16_lossy(&units).trim().to_string();
            (!text.is_empty()).then_some(text)
        };
        match tag {
            0x010E => found.description = ascii(400),
            0x0132 => found.date = ascii(40),
            0x9003 => found.date = ascii(40),
            0x8769 => found.exif_ifd = exif_u32(tiff, little, value_at).map(|v| v as usize),
            0x9C9B if kind == 1 => found.xp_title = utf16(400),
            0x9C9F if kind == 1 => found.xp_subject = utf16(400),
            0x9C9E if kind == 1 => found.xp_keywords = utf16(400),
            _ => {}
        }
    }
    found
}

fn png(path: &Path) -> Option<Peek> {
    let bytes = read_limited(path, 8 * 1024 * 1024)?;
    if !bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        return None;
    }
    let mut peek = Peek::default();
    let mut pos = 8usize;
    while pos + 12 <= bytes.len() {
        let length = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]) as usize;
        let kind = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let Some(data_end) = data_start
            .checked_add(length)
            .filter(|end| end.checked_add(4).is_some_and(|after| after <= bytes.len()))
        else {
            break;
        };
        let data = &bytes[data_start..data_end];
        match kind {
            b"tEXt" => {
                if let Some(split) = data.iter().position(|b| *b == 0) {
                    let keyword = String::from_utf8_lossy(&data[..split]).to_ascii_lowercase();
                    let value = String::from_utf8_lossy(&data[split + 1..]).to_string();
                    if matches!(keyword.as_str(), "title" | "description" | "comment" | "subject") {
                        peek.title(&value);
                    } else {
                        peek.text(&value);
                    }
                }
            }
            b"zTXt" => {
                if let Some(split) = data.iter().position(|b| *b == 0) {
                    let keyword = String::from_utf8_lossy(&data[..split]).to_ascii_lowercase();
                    if let Some(inflated) = inflate(&data[split + 2..], 64 * 1024) {
                        let value = String::from_utf8_lossy(&inflated).to_string();
                        if matches!(keyword.as_str(), "title" | "description" | "comment") {
                            peek.title(&value);
                        } else {
                            peek.text(&value);
                        }
                    }
                }
            }
            b"iTXt" => {
                let mut parts = data.splitn(6, |b| *b == 0);
                let keyword = parts.next().map(|k| String::from_utf8_lossy(k).to_ascii_lowercase()).unwrap_or_default();
                let compressed = parts.next().and_then(|b| b.first().copied()).unwrap_or(0) == 1;
                let _language = parts.next();
                let _translated = parts.next();
                if let Some(rest) = parts.next() {
                    let value = if compressed {
                        inflate(rest, 64 * 1024).map(|b| String::from_utf8_lossy(&b).to_string()).unwrap_or_default()
                    } else {
                        String::from_utf8_lossy(rest).to_string()
                    };
                    if matches!(keyword.as_str(), "title" | "description" | "comment") {
                        peek.title(&value);
                    } else {
                        peek.text(&value);
                    }
                }
            }
            b"IEND" => break,
            _ => {}
        }
        pos = data_end + 4;
    }
    Some(peek)
}

// ---------------------------------------------------------------------------
// Audio / video tags
// ---------------------------------------------------------------------------

fn syncsafe(bytes: &[u8]) -> usize {
    bytes
        .iter()
        .take(4)
        .fold(0usize, |acc, b| (acc << 7) | (*b as usize & 0x7F))
}

fn id3_text(data: &[u8]) -> String {
    let Some((&encoding, rest)) = data.split_first() else {
        return String::new();
    };
    let text = match encoding {
        1 | 2 => {
            let (little, body) = if rest.starts_with(&[0xFF, 0xFE]) {
                (true, &rest[2..])
            } else if rest.starts_with(&[0xFE, 0xFF]) {
                (false, &rest[2..])
            } else {
                (encoding == 1, rest)
            };
            let units: Vec<u16> = body
                .chunks_exact(2)
                .map(|c| if little { u16::from_le_bytes([c[0], c[1]]) } else { u16::from_be_bytes([c[0], c[1]]) })
                .take_while(|u| *u != 0)
                .collect();
            String::from_utf16_lossy(&units)
        }
        3 => String::from_utf8_lossy(rest).to_string(),
        _ => rest.iter().map(|b| *b as char).collect(),
    };
    text.trim_matches('\0').trim().to_string()
}

fn id3(path: &Path) -> Option<Peek> {
    let bytes = read_limited(path, 2 * 1024 * 1024)?;
    if bytes.len() < 10 || !bytes.starts_with(b"ID3") {
        return None;
    }
    let version = bytes[3];
    let end = (10 + syncsafe(&bytes[6..10])).min(bytes.len());
    let mut pos = 10usize;
    let mut peek = Peek::default();
    while pos + 10 <= end {
        let id = &bytes[pos..pos + 4];
        if id[0] == 0 {
            break;
        }
        let size = if version == 4 {
            syncsafe(&bytes[pos + 4..pos + 8])
        } else {
            u32::from_be_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]]) as usize
        };
        let start = pos + 10;
        let stop = start.saturating_add(size).min(end);
        if stop <= start {
            break;
        }
        let data = &bytes[start..stop];
        match id {
            b"TIT2" => peek.title(&id3_text(data)),
            b"TALB" | b"TPE1" | b"TCON" => {
                let text = id3_text(data);
                if !text.is_empty() {
                    peek.text(&text);
                }
            }
            _ => {}
        }
        pos = stop;
    }
    Some(peek)
}

fn mp4(path: &Path) -> Option<Peek> {
    // `moov` can sit at either end of a recording; scan both without reading
    // the whole file.
    let meta = std::fs::metadata(path).ok()?;
    let head = read_limited(path, 1024 * 1024)?;
    let mut bytes = head.clone();
    if meta.len() > 1024 * 1024 {
        let mut file = std::fs::File::open(path).ok()?;
        use std::io::{Seek, SeekFrom};
        let tail_len = 4 * 1024 * 1024u64.min(meta.len());
        file.seek(SeekFrom::End(-(tail_len as i64))).ok()?;
        let mut tail = Vec::new();
        file.take(tail_len).read_to_end(&mut tail).ok()?;
        bytes.extend_from_slice(&tail);
    }
    let mut peek = Peek::default();
    for tag in [b"\xa9nam", b"\xa9cmt", b"desc", b"\xa9alb", b"aART", b"\xa9day"] {
        if let Some(value) = mp4_tag(&bytes, tag) {
            if tag == b"\xa9nam" || tag == b"\xa9cmt" || tag == b"desc" {
                peek.title(&value);
            } else {
                peek.text(&value);
            }
        }
    }
    Some(peek)
}

fn mp4_tag(bytes: &[u8], tag: &[u8]) -> Option<String> {
    let mut from = 0usize;
    while let Some(found) = find(&bytes[from..], tag) {
        let after = from + found + 4;
        let window_end = (after + 64).min(bytes.len());
        if let Some(data_at) = find(&bytes[after..window_end], b"data") {
            if data_at < 4 {
                from = after;
                continue;
            }
            let payload = after + data_at + 12; // "data"(4) + type(4) + locale(4)
            let Some(len_bytes) = bytes.get(after + data_at - 4..after + data_at) else {
                from = after;
                continue;
            };
            let box_len = u32::from_be_bytes([len_bytes[0], len_bytes[1], len_bytes[2], len_bytes[3]]) as usize;
            if box_len >= 16 {
                let len = (box_len - 16).min(bytes.len().saturating_sub(payload));
                if len > 0 {
                    let text = String::from_utf8_lossy(&bytes[payload..payload + len])
                        .trim_matches('\0')
                        .trim()
                        .to_string();
                    if !text.is_empty() {
                        return Some(text);
                    }
                }
            }
        }
        from = after;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn temp(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("jynuu-peek-{}", uuid_like()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    fn uuid_like() -> String {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        format!("{nanos}-{:?}", std::thread::current().id()).replace(['(', ')', ' '], "")
    }

    fn doc_fixture(title: &str, heading: &str, paragraph: &str) -> crate::document::Doc {
        crate::document::Doc {
            title: title.to_string(),
            subtitle: String::new(),
            author: String::new(),
            date: String::new(),
            blocks: vec![
                crate::document::Block::heading(1, heading),
                crate::document::Block::paragraph(paragraph),
            ],
            cover: false,
            contents: false,
            numbered_headings: false,
            page: "a4".to_string(),
            footer: String::new(),
            warnings: Vec::new(),
        }
    }

    #[test]
    fn docx_titles_come_from_the_heading_and_core_properties() {
        let path = temp("checklist.docx");
        let doc = doc_fixture("Vendor Onboarding Checklist", "Welcome Packet", "Steps for new suppliers.");
        crate::document::write(&doc, &path).unwrap();
        let got = peek(&path).expect("docx is readable");
        assert!(got.titles.iter().any(|t| t == "Welcome Packet"), "{:?}", got.titles);
        assert!(got.titles.iter().any(|t| t == "Vendor Onboarding Checklist"), "{:?}", got.titles);
        assert!(got.text.contains("Steps for new suppliers"), "{}", got.text);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn pptx_titles_come_from_the_first_slide_and_deck_properties() {
        let path = temp("launch.pptx");
        let deck = crate::deck::parse(&serde_json::json!({
            "title": "Launch Plan 2025",
            "slides": [{"title": "Timeline", "bullets": ["Beta in March", "Ship in May"]}]
        }))
        .unwrap();
        crate::deck::write(&deck, &path).unwrap();
        let got = peek(&path).expect("pptx is readable");
        assert!(got.titles.iter().any(|t| t == "Launch Plan 2025"), "{:?}", got.titles);
        assert!(got.titles.iter().any(|t| t == "Timeline"), "{:?}", got.titles);
        assert!(got.text.contains("Beta in March"), "{}", got.text);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn xlsx_titles_come_from_the_workbook_title_and_first_sheet() {
        let path = temp("cashflow.xlsx");
        let book = crate::workbook::parse(&serde_json::json!({
            "title": "Q3 Cash Flow",
            "sheets": [{"name": "Summary", "columns": ["Month", "Amount"], "rows": [["July", 1200]]}]
        }))
        .unwrap();
        crate::workbook::write(&book, &path).unwrap();
        let got = peek(&path).expect("xlsx is readable");
        assert!(got.titles.iter().any(|t| t == "Q3 Cash Flow"), "{:?}", got.titles);
        assert!(got.titles.iter().any(|t| t == "Summary"), "{:?}", got.titles);
        assert!(got.text.contains("Month"), "{}", got.text);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn pdf_info_title_and_first_page_text_are_read() {
        let path = temp("lease.pdf");
        let page = "BT /F1 12 Tf (This lease covers the warehouse unit) Tj ET";
        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.4\n");
        pdf.extend_from_slice(b"1 0 obj\n<< /Title (Quarterly Lease Agreement) >>\nendobj\n");
        pdf.extend_from_slice(format!("2 0 obj\n<< /Length {} >>\nstream\n", page.len()).as_bytes());
        pdf.extend_from_slice(page.as_bytes());
        pdf.extend_from_slice(b"\nendstream\nendobj\n%%EOF\n");
        std::fs::write(&path, &pdf).unwrap();
        let got = peek(&path).expect("pdf is readable");
        assert_eq!(got.titles.first().map(String::as_str), Some("Quarterly Lease Agreement"), "{:?}", got.titles);
        assert!(got.text.contains("This lease covers the warehouse unit"), "{}", got.text);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn pdf_flate_compressed_page_text_is_inflated() {
        let path = temp("compressed.pdf");
        let page = "BT (Compressed Page Text) Tj ET";
        let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(page.as_bytes()).unwrap();
        let compressed = encoder.finish().unwrap();
        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.4\n1 0 obj\n");
        pdf.extend_from_slice(format!("<< /Length {} /Filter /FlateDecode >>\nstream\n", compressed.len()).as_bytes());
        pdf.extend_from_slice(&compressed);
        pdf.extend_from_slice(b"\nendstream\nendobj\n%%EOF\n");
        std::fs::write(&path, &pdf).unwrap();
        let got = peek(&path).expect("pdf is readable");
        assert!(got.text.contains("Compressed Page Text"), "{}", got.text);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    fn exif_jpeg(description: &str, date: &str) -> Vec<u8> {
        // Little-endian TIFF with two IFD0 entries: ImageDescription and DateTime.
        let mut tiff = Vec::new();
        tiff.extend_from_slice(b"II\x2a\x00\x08\x00\x00\x00");
        tiff.extend_from_slice(&2u16.to_le_bytes());
        let desc_bytes = description.as_bytes().to_vec();
        let date_bytes = date.as_bytes().to_vec();
        let desc_len = desc_bytes.len() + 1;
        let date_len = date_bytes.len() + 1;
        let ifd_size = 2 + 2 * 12 + 4;
        let desc_offset = 8 + ifd_size;
        let date_offset = desc_offset + desc_len;
        // Entry 1: 0x010E ASCII count offset
        tiff.extend_from_slice(&0x010Eu16.to_le_bytes());
        tiff.extend_from_slice(&2u16.to_le_bytes());
        tiff.extend_from_slice(&(desc_len as u32).to_le_bytes());
        tiff.extend_from_slice(&(desc_offset as u32).to_le_bytes());
        // Entry 2: 0x0132 ASCII count offset
        tiff.extend_from_slice(&0x0132u16.to_le_bytes());
        tiff.extend_from_slice(&2u16.to_le_bytes());
        tiff.extend_from_slice(&(date_len as u32).to_le_bytes());
        tiff.extend_from_slice(&(date_offset as u32).to_le_bytes());
        tiff.extend_from_slice(&0u32.to_le_bytes());
        tiff.extend_from_slice(&desc_bytes);
        tiff.push(0);
        tiff.extend_from_slice(&date_bytes);
        tiff.push(0);

        let mut jpeg = vec![0xFF, 0xD8];
        let payload_len = 6 + tiff.len();
        jpeg.extend_from_slice(&[0xFF, 0xE1]);
        jpeg.extend_from_slice(&((payload_len + 2) as u16).to_be_bytes());
        jpeg.extend_from_slice(b"Exif\0\0");
        jpeg.extend_from_slice(&tiff);
        jpeg.extend_from_slice(&[0xFF, 0xD9]);
        jpeg
    }

    #[test]
    fn jpeg_exif_description_or_date_names_the_photo() {
        let with_desc = temp("a.jpg");
        std::fs::write(&with_desc, exif_jpeg("Harbour Bridge at Dusk", "2024:03:05 14:23:11")).unwrap();
        let got = peek(&with_desc).expect("jpeg is readable");
        assert_eq!(got.titles.first().map(String::as_str), Some("Harbour Bridge at Dusk"), "{:?}", got.titles);

        let date_only = temp("b.jpg");
        std::fs::write(&date_only, exif_jpeg("", "2024:03:05 14:23:11")).unwrap();
        let got = peek(&date_only).expect("jpeg is readable");
        assert_eq!(got.titles.first().map(String::as_str), Some("Photo 2024-03-05"), "{:?}", got.titles);
        let _ = std::fs::remove_dir_all(with_desc.parent().unwrap());
    }

    #[test]
    fn png_text_chunks_and_audio_video_tags_are_read() {
        let png = temp("plan.png");
        let mut bytes = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let mut chunk = |kind: &[u8; 4], data: &[u8]| {
            bytes.extend_from_slice(&(data.len() as u32).to_be_bytes());
            bytes.extend_from_slice(kind);
            bytes.extend_from_slice(data);
            bytes.extend_from_slice(&[0, 0, 0, 0]);
        };
        chunk(b"tEXt", b"Title\0Warehouse Floor Plan");
        chunk(b"IEND", b"");
        std::fs::write(&png, &bytes).unwrap();
        let got = peek(&png).expect("png is readable");
        assert_eq!(got.titles.first().map(String::as_str), Some("Warehouse Floor Plan"), "{:?}", got.titles);

        let mp3 = temp("track.mp3");
        let title = b"Midnight Drive";
        let mut frame = vec![0x03];
        frame.extend_from_slice(title);
        let mut tag = Vec::new();
        tag.extend_from_slice(b"ID3\x03\x00\x00");
        tag.extend_from_slice(&[0, 0, 0, (10 + frame.len()) as u8]);
        tag.extend_from_slice(b"TIT2");
        tag.extend_from_slice(&(frame.len() as u32).to_be_bytes());
        tag.extend_from_slice(&[0, 0]);
        tag.extend_from_slice(&frame);
        std::fs::write(&mp3, &tag).unwrap();
        let got = peek(&mp3).expect("mp3 is readable");
        assert_eq!(got.titles.first().map(String::as_str), Some("Midnight Drive"), "{:?}", got.titles);

        let mp4 = temp("clip.mp4");
        let name = b"Product Demo Cut";
        let mut data_box = Vec::new();
        data_box.extend_from_slice(&((16 + name.len()) as u32).to_be_bytes());
        data_box.extend_from_slice(b"data");
        data_box.extend_from_slice(&1u32.to_be_bytes());
        data_box.extend_from_slice(&0u32.to_be_bytes());
        data_box.extend_from_slice(name);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&[0, 0, 0, 16]);
        bytes.extend_from_slice(b"ftyp");
        bytes.extend_from_slice(b"isom\0\0\0\0");
        bytes.extend_from_slice(b"\xa9nam");
        bytes.extend_from_slice(&data_box);
        std::fs::write(&mp4, &bytes).unwrap();
        let got = peek(&mp4).expect("mp4 is readable");
        assert_eq!(got.titles.first().map(String::as_str), Some("Product Demo Cut"), "{:?}", got.titles);
        let _ = std::fs::remove_dir_all(png.parent().unwrap());
    }

    #[test]
    fn text_formats_offer_their_own_titles_and_grounding_text() {
        let md = temp("notes.md");
        std::fs::write(&md, "---\ntitle: Ignored Front Matter\n---\n\n# Release Checklist\n\nSteps.\n").unwrap();
        let got = peek(&md).unwrap();
        assert!(got.titles.iter().any(|t| t == "Release Checklist"), "{:?}", got.titles);
        assert!(got.text.contains("Steps."));

        let html = temp("page.html");
        std::fs::write(&html, "<html><head><title>Vendor FAQ</title></head><body><h1>Billing</h1><p>Answers.</p></body></html>").unwrap();
        let got = peek(&html).unwrap();
        assert!(got.titles.iter().any(|t| t == "Vendor FAQ"), "{:?}", got.titles);
        assert!(got.text.contains("Billing"), "{}", got.text);

        let json = temp("flags.json");
        std::fs::write(&json, r#"{"title":"Feature Flags","items":["checkout","search"]}"#).unwrap();
        let got = peek(&json).unwrap();
        assert_eq!(got.titles.first().map(String::as_str), Some("Feature Flags"));

        let toml = temp("config.toml");
        std::fs::write(&toml, "title = \"Deployment Settings\"\nport = 8080\n").unwrap();
        let got = peek(&toml).unwrap();
        assert_eq!(got.titles.first().map(String::as_str), Some("Deployment Settings"), "{:?}", got.titles);

        let txt = temp("readme.txt");
        std::fs::write(&txt, "\n\nProject Kickoff Notes\nOwner: Priya\n").unwrap();
        let got = peek(&txt).unwrap();
        assert_eq!(got.titles.first().map(String::as_str), Some("Project Kickoff Notes"), "{:?}", got.titles);

        let csv = temp("prices.csv");
        std::fs::write(&csv, "Vendor,Item,Price\nAcme,Widget,12\n").unwrap();
        let got = peek(&csv).unwrap();
        assert!(got.titles.is_empty(), "a header row is not a title: {:?}", got.titles);
        assert!(got.text.contains("Widget"));

        let rs = temp("parser.rs");
        std::fs::write(&rs, "// TODO: tidy later\n// Invoice parser for vendor bills\npub fn parse_invoice() {}\n").unwrap();
        let got = peek(&rs).unwrap();
        assert_eq!(got.titles.first().map(String::as_str), Some("Invoice parser for vendor bills"), "{:?}", got.titles);

        let py = temp("ledger.py");
        std::fs::write(&py, "def monthly_ledger_report():\n    pass\n").unwrap();
        let got = peek(&py).unwrap();
        assert_eq!(got.titles.first().map(String::as_str), Some("monthly ledger report"), "{:?}", got.titles);

        let junk = temp("broken.pdf");
        std::fs::write(&junk, b"\x00\x01\x02\x03").unwrap();
        assert!(peek(&junk).is_none());
        let _ = std::fs::remove_dir_all(md.parent().unwrap());
    }
}
