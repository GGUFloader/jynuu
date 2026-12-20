//! Reading a document's own text, and locating a passage in it.
//!
//! The rule that matters is the same one the Python `core/documents.py`
//! enforces: a quote is a substring of the file's own text, and an anchor is
//! the file's own page or paragraph number or it is absent. A confident wrong
//! page sends the reader to check, find nothing, and stop trusting the feature.
//!
//! PDF text is read out of the page content streams: literal strings inside
//! `BT`/`ET`, flate-decoded when the stream asks for it, and numbered by the
//! stream that drew them. A PDF with no text layer — a scan, or text drawn as
//! curves — is refused by name rather than answered with an empty quote.

use super::ToolError;
use regex::Regex;
use std::io::Read;
use std::path::Path;
use std::sync::OnceLock;

#[derive(Debug, Clone)]
pub struct TextUnit {
    pub anchor: Option<u32>,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct ExtractedText {
    pub units: Vec<TextUnit>,
    /// "page", "paragraph", or "" when the file has no anchor concept.
    pub anchor_name: String,
}

#[derive(Debug, Clone)]
pub struct Passage {
    pub anchor: Option<u32>,
    pub anchor_name: String,
    pub quote: String,
}

pub fn extract(path: &Path) -> Result<ExtractedText, ToolError> {
    let extension = path
        .extension()
        .map(|ext| ext.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    match extension.as_str() {
        "docx" => docx_units(path),
        "pdf" => pdf_units(path),
        _ => text_units(path),
    }
}

fn text_units(path: &Path) -> Result<ExtractedText, ToolError> {
    // The extractor keeps the first `SEARCH_CHARS` characters, so the read is
    // capped rather than repeated: a plain-text file beside this model cannot
    // be allowed to decide the app's peak memory.
    let mut file =
        std::fs::File::open(path).map_err(|error| ToolError::Message(error.to_string()))?;
    let mut bytes = Vec::new();
    file.by_ref()
        .take((jynuu_core::config::SEARCH_CHARS * 4) as u64)
        .read_to_end(&mut bytes)
        .map_err(|error| ToolError::Message(error.to_string()))?;
    if bytes.iter().take(8192).any(|byte| *byte == 0) {
        return Err(ToolError::Message(format!(
            "{} looks binary, so it has no text layer to read",
            path.display()
        )));
    }
    let text = String::from_utf8_lossy(&bytes).replace("\r\n", "\n");
    let text = text.replace('\r', "\n");
    let text = text.chars().take(jynuu_core::config::SEARCH_CHARS).collect::<String>();
    let mut units = Vec::new();
    for paragraph in split_paragraphs(&text) {
        units.push(TextUnit { anchor: None, text: paragraph });
    }
    Ok(ExtractedText { units, anchor_name: String::new() })
}

fn docx_units(path: &Path) -> Result<ExtractedText, ToolError> {
    let file = std::fs::File::open(path).map_err(|error| ToolError::Message(error.to_string()))?;
    let mut archive =
        zip::ZipArchive::new(file).map_err(|error| ToolError::Message(error.to_string()))?;
    let mut xml = String::new();
    {
        let mut entry = archive
            .by_name("word/document.xml")
            .map_err(|_| ToolError::Message("the DOCX has no word/document.xml".to_string()))?;
        entry
            .read_to_string(&mut xml)
            .map_err(|error| ToolError::Message(error.to_string()))?;
    }
    // A paragraph is the file's own `w:p` order. Empty paragraphs are kept:
    // skipping them would shift every number after the first blank line, and
    // "paragraph 30" would stop matching the document.
    let mut units = Vec::new();
    let paragraphs: Vec<&str> = xml.split("</w:p>").collect();
    let total = paragraphs.len();
    for (index, paragraph) in paragraphs.iter().enumerate() {
        if index + 1 == total && paragraph.trim().is_empty() {
            continue;
        }
        let mut text = String::new();
        for capture in w_t_text().captures_iter(paragraph) {
            text.push_str(&unescape_xml(&capture[1]));
        }
        text = text.replace('\u{00a0}', " ");
        units.push(TextUnit { anchor: Some((index + 1) as u32), text });
    }
    Ok(ExtractedText { units, anchor_name: "paragraph".to_string() })
}

fn w_t_text() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?is)<w:t(?:\s[^>]*)?>(.*?)</w:t>").expect("valid regex"))
}

fn split_paragraphs(text: &str) -> Vec<String> {
    let mut units = Vec::new();
    let mut current = String::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            if !current.trim().is_empty() {
                units.push(std::mem::take(&mut current).trim().to_string());
            }
            continue;
        }
        if !current.is_empty() {
            current.push('\n');
        }
        current.push_str(line);
    }
    if !current.trim().is_empty() {
        units.push(current.trim().to_string());
    }
    units
}

fn unescape_xml(text: &str) -> String {
    text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&#39;", "'")
        .replace("&amp;", "&")
}

/// Locate the passage that best answers `query`. The quote is always a
/// substring of the unit's own text.
pub fn find_passage(units: &[TextUnit], anchor_name: &str, query: &str) -> Option<Passage> {
    let query = query.trim();
    if query.is_empty() {
        let first = units.iter().find(|unit| !unit.text.trim().is_empty())?;
        return Some(Passage {
            anchor: first.anchor,
            anchor_name: anchor_name.to_string(),
            quote: quote_around(&first.text, ""),
        });
    }
    let phrase = query.to_lowercase();
    let terms: Vec<String> = query
        .split(|ch: char| !ch.is_alphanumeric())
        .map(|term| term.to_lowercase())
        .filter(|term| term.chars().count() > 1)
        .collect();
    let mut best: Option<(i32, &TextUnit)> = None;
    for unit in units {
        let lower = unit.text.to_lowercase();
        let mut score = 0;
        if lower.contains(&phrase) {
            score += 100;
        }
        for term in &terms {
            if lower.contains(term) {
                score += 10;
            }
        }
        if score == 0 {
            continue;
        }
        if best.map(|(best_score, _)| score > best_score).unwrap_or(true) {
            best = Some((score, unit));
        }
    }
    best.map(|(_, unit)| Passage {
        anchor: unit.anchor,
        anchor_name: anchor_name.to_string(),
        quote: quote_around(&unit.text, query),
    })
}

fn quote_around(text: &str, needle: &str) -> String {
    let lower = text.to_lowercase();
    let position = needle
        .to_lowercase()
        .split_whitespace()
        .filter_map(|term| lower.find(term))
        .min()
        .unwrap_or(0);
    // Map a byte offset in the lowercased text back to a char offset in the
    // original. For ASCII this is exact; for anything else, clamp to a char
    // boundary so the slice never panics.
    let mut byte = position.min(text.len());
    while byte > 0 && !text.is_char_boundary(byte) {
        byte -= 1;
    }
    let chars_before = text[..byte].chars().count();
    let chars: Vec<char> = text.chars().collect();
    let start = chars_before.saturating_sub(140);
    let end = (chars_before + 520).min(chars.len());
    // No ellipsis: the quote must stay a substring of the file's own text.
    chars[start..end].iter().collect()
}

/// Text from a PDF's page content streams.
///
/// This reads the text layer, it does not render: literal and hex strings inside
/// `BT`/`ET` are joined, a flate-compressed stream is inflated, and each stream
/// that drew text counts as one page. Nothing is guessed, so a scan is refused.
fn pdf_units(path: &Path) -> Result<ExtractedText, ToolError> {
    let bytes = std::fs::read(path).map_err(|error| ToolError::Message(error.to_string()))?;
    if !bytes.starts_with(b"%PDF-") {
        return Err(ToolError::Message("this file is not a PDF".to_string()));
    }

    let mut units = Vec::new();
    let mut page = 0u32;
    for (dictionary, data) in pdf_streams(&bytes) {
        let decoded = if dictionary.contains("FlateDecode") {
            inflate(data)?
        } else {
            data.to_vec()
        };
        if find(&decoded, 0, b"BT").is_none() {
            continue;
        }
        page += 1;
        let text = pdf_text(&decoded);
        if text.trim().is_empty() {
            continue;
        }
        units.push(TextUnit {
            anchor: Some(page),
            text,
        });
    }

    if units.is_empty() {
        return Err(ToolError::Message(
            "this PDF has no text layer: it is a scan, or its text is drawn as curves, so there \
             is no passage to quote"
                .to_string(),
        ));
    }
    Ok(ExtractedText {
        units,
        anchor_name: "page".to_string(),
    })
}

/// Every `stream … endstream` with the dictionary that precedes it. The
/// dictionary is kept as text because one flag is all that is read from it.
fn pdf_streams(bytes: &[u8]) -> Vec<(String, &[u8])> {
    let mut streams = Vec::new();
    let mut cursor = 0;
    while let Some(at) = find(bytes, cursor, b"stream") {
        let mut start = at + b"stream".len();
        if bytes.get(start) == Some(&b'\r') {
            start += 1;
        }
        if bytes.get(start) == Some(&b'\n') {
            start += 1;
        }
        let Some(end) = find(bytes, start, b"endstream") else {
            break;
        };
        let dict_start = bytes[..at]
            .windows(2)
            .rposition(|pair| pair == b"<<")
            .unwrap_or(0);
        streams.push((
            String::from_utf8_lossy(&bytes[dict_start..at]).to_string(),
            &bytes[start..end],
        ));
        cursor = end + b"endstream".len();
    }
    streams
}

fn inflate(data: &[u8]) -> Result<Vec<u8>, ToolError> {
    let mut out = Vec::new();
    flate2::read::ZlibDecoder::new(data)
        .read_to_end(&mut out)
        .map_err(|error| {
            ToolError::Message(format!(
                "this PDF's text stream could not be decompressed: {error}"
            ))
        })?;
    Ok(out)
}

/// The strings a content stream draws, with `BT`/`ET` becoming line breaks.
fn pdf_text(data: &[u8]) -> String {
    let mut text = String::new();
    let mut index = 0;
    while index < data.len() {
        match data[index] {
            b'(' => {
                let (literal, next) = pdf_string(data, index + 1);
                text.push_str(&literal);
                index = next;
            }
            b'<' if data.get(index + 1) != Some(&b'<') => {
                let (hex, next) = pdf_hex_string(data, index + 1);
                text.push_str(&hex);
                index = next;
            }
            b'B' if data.get(index..index + 2) == Some(b"BT") => {
                text.push('\n');
                index += 2;
            }
            b'E' if data.get(index..index + 2) == Some(b"ET") => {
                text.push('\n');
                index += 2;
            }
            _ => index += 1,
        }
    }
    text.trim().to_string()
}

/// One `( … )` string, with the escapes the format defines.
fn pdf_string(data: &[u8], mut index: usize) -> (String, usize) {
    let mut out = String::new();
    let mut depth = 0usize;
    while index < data.len() {
        match data[index] {
            b'\\' => {
                index += 1;
                let Some(&next) = data.get(index) else { break };
                match next {
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\u{8}'),
                    b'f' => out.push('\u{c}'),
                    b'(' | b')' | b'\\' => out.push(next as char),
                    b'\r' => {
                        if data.get(index + 1) == Some(&b'\n') {
                            index += 1;
                        }
                    }
                    b'\n' => {}
                    b'0'..=b'7' => {
                        let mut value = (next - b'0') as u32;
                        for _ in 0..2 {
                            match data.get(index + 1) {
                                Some(byte @ b'0'..=b'7') => {
                                    value = value * 8 + (byte - b'0') as u32;
                                    index += 1;
                                }
                                _ => break,
                            }
                        }
                        out.push(char::from_u32(value).unwrap_or('\u{fffd}'));
                    }
                    other => out.push(other as char),
                }
                index += 1;
            }
            b'(' => {
                depth += 1;
                out.push('(');
                index += 1;
            }
            b')' => {
                if depth == 0 {
                    return (out, index + 1);
                }
                depth -= 1;
                out.push(')');
                index += 1;
            }
            other => {
                out.push(other as char);
                index += 1;
            }
        }
    }
    (out, index)
}

fn pdf_hex_string(data: &[u8], mut index: usize) -> (String, usize) {
    let mut digits = String::new();
    while index < data.len() {
        let byte = data[index];
        index += 1;
        if byte == b'>' {
            break;
        }
        if (byte as char).is_ascii_hexdigit() {
            digits.push(byte as char);
        }
    }
    if digits.len() % 2 == 1 {
        digits.push('0');
    }
    let mut out = String::new();
    for pair in digits.as_bytes().chunks(2) {
        if let Ok(text) = std::str::from_utf8(pair) {
            if let Ok(value) = u8::from_str_radix(text, 16) {
                out.push(value as char);
            }
        }
    }
    (out, index)
}

fn find(haystack: &[u8], from: usize, needle: &[u8]) -> Option<usize> {
    haystack
        .get(from..)?
        .windows(needle.len())
        .position(|window| window == needle)
        .map(|offset| from + offset)
}

#[cfg(test)]
mod pdf_tests {
    use super::*;

    fn sample(content: &str) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!("jynuu-pdf-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("sample.pdf");
        let body = format!(
            "%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\n\
             4 0 obj << /Length {} >>\nstream\n{content}\nendstream\nendobj\n%%EOF\n",
            content.len()
        );
        std::fs::write(&path, body).unwrap();
        path
    }

    #[test]
    fn a_page_of_text_is_read_with_its_page_number() {
        let path = sample("BT /F1 12 Tf 72 720 Td (The shipping plan ships in May.) Tj ET");
        let extracted = extract(&path).unwrap();
        assert_eq!(extracted.anchor_name, "page");
        assert_eq!(extracted.units[0].anchor, Some(1));
        assert!(
            extracted.units[0].text.contains("shipping plan"),
            "{}",
            extracted.units[0].text
        );
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn each_text_stream_is_a_page() {
        let root = std::env::temp_dir().join(format!("jynuu-pdf-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("pages.pdf");
        let body = "%PDF-1.4\n\
                    1 0 obj << /Length 22 >>\nstream\nBT (First page) Tj ET\nendstream\nendobj\n\
                    2 0 obj << /Length 23 >>\nstream\nBT (Second page) Tj ET\nendstream\nendobj\n\
                    %%EOF\n";
        std::fs::write(&path, body).unwrap();
        let extracted = extract(&path).unwrap();
        assert_eq!(extracted.units.len(), 2);
        assert!(extracted.units[0].text.contains("First"));
        assert_eq!(extracted.units[1].anchor, Some(2));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn escaped_parentheses_stay_in_the_quote() {
        let path = sample("BT (a \\(quoted\\) line) Tj ET");
        let extracted = extract(&path).unwrap();
        assert_eq!(extracted.units[0].text, "a (quoted) line");
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn a_scan_without_a_text_layer_is_refused() {
        let path = sample("q 612 0 0 792 0 0 cm /Im1 Do Q");
        let error = extract(&path).unwrap_err();
        assert!(error.to_string().contains("no text layer"), "{error}");
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn units() -> Vec<TextUnit> {
        vec![
            TextUnit { anchor: None, text: "The introduction is short.".into() },
            TextUnit {
                anchor: None,
                text: "Negotiation starts with listening. Ask what the other side needs."
                    .into(),
            },
            TextUnit { anchor: None, text: "Closing notes.".into() },
        ]
    }

    #[test]
    fn the_quote_is_a_substring_of_the_file() {
        let passage = find_passage(&units(), "", "negotiation").unwrap();
        assert!(passage.quote.contains("Negotiation starts with listening"));
        assert!(passage.anchor.is_none(), "a text file has no page number");
    }

    #[test]
    fn nothing_matching_returns_nothing_rather_than_the_first_paragraph() {
        assert!(find_passage(&units(), "", "pricing table").is_none());
    }

    #[test]
    fn xml_entities_are_decoded() {
        assert_eq!(unescape_xml("a &amp; b &lt;c&gt;"), "a & b <c>");
    }

    #[test]
    fn paragraphs_are_split_on_blank_lines() {
        let paragraphs = split_paragraphs("one\n\n two\nthree \n\n\nfour");
        assert_eq!(paragraphs, vec!["one", "two\nthree", "four"]);
    }
}
