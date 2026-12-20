//! Changing words in place, without rebuilding the document around them.
//!
//! `revise_document` normally rewrites the body through the block model, so it
//! has to refuse the parts the model cannot name. Replacing a phrase does not
//! need that trip: the runs keep their properties and only the characters
//! change, so an image three paragraphs down is never touched. The one rule is
//! ambiguity: a phrase that appears twice is refused and both places are
//! listed, because guessing which one the writer meant is how a document gets
//! changed in the wrong place.

use crate::ooxml::escape;
use std::collections::BTreeMap;
use std::io::{Cursor, Read, Write};
use std::path::Path;

/// One `<w:t>` run's text, with the byte range it occupies in the part.
struct Piece {
    raw_start: usize,
    raw_end: usize,
    /// Where this run's decoded text starts in the paragraph's text.
    text_start: usize,
    text: String,
}

/// Replace `find` with `replacement` in `word/document.xml`, once.
pub fn replace_text(path: &Path, find: &str, replacement: &str) -> Result<String, String> {
    let find = find.trim();
    if find.is_empty() {
        return Err("the text to find is empty, so nothing was replaced".to_string());
    }
    let original = std::fs::read(path)
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    let mut parts = parts(&original, path)?;
    let xml = parts
        .get("word/document.xml")
        .ok_or_else(|| format!("{} has no word/document.xml", path.display()))?;
    let xml = String::from_utf8_lossy(xml).to_string();

    let mut found: Vec<(usize, usize, usize, String)> = Vec::new();
    let mut number = 0usize;
    for (start, end) in paragraphs(&xml) {
        number += 1;
        let pieces = pieces(&xml, start, end);
        let text: String = pieces.iter().map(|piece| piece.text.as_str()).collect();
        let mut from = 0usize;
        while let Some(offset) = text[from..].find(find) {
            let at = from + offset;
            let context: String = text.chars().skip(text[..at].chars().count().saturating_sub(20)).take(60).collect();
            found.push((number, at, at + find.len(), context));
            from = at + find.len().max(1);
        }
    }

    match found.len() {
        0 => {
            return Err(format!(
                "no text in {} matches \"{find}\", so nothing was replaced",
                path.display()
            ))
        }
        1 => {}
        count => {
            let places: Vec<String> = found
                .iter()
                .take(5)
                .map(|(number, _, _, context)| format!("paragraph {number}: ...{context}..."))
                .collect();
            return Err(format!(
                "\"{find}\" appears {count} times, so which one was meant is not known. \
                 The places are: {}. Use a longer phrase that occurs once.",
                places.join("; ")
            ));
        }
    }

    let (number, at, until, _) = found.remove(0);
    let (start, end) = paragraphs(&xml)[number - 1];
    let pieces = pieces(&xml, start, end);
    let mut body = String::new();
    let mut cursor = start;
    let mut inserted = false;
    for piece in &pieces {
        body.push_str(&xml[cursor..piece.raw_start]);
        let piece_end = piece.text_start + piece.text.len();
        let from = at.max(piece.text_start).min(piece_end);
        let to = until.max(piece.text_start).min(piece_end);
        let in_piece = at >= piece.text_start && at <= piece_end && !inserted;
        let mut text = String::new();
        if from > piece.text_start {
            text.push_str(&piece.text[..from - piece.text_start]);
        }
        if in_piece {
            text.push_str(replacement);
            inserted = true;
        }
        if to < piece_end {
            text.push_str(&piece.text[to - piece.text_start..]);
        }
        body.push_str(&escape(&text));
        cursor = piece.raw_end;
    }
    body.push_str(&xml[cursor..end]);

    let updated = format!("{}{}{}", &xml[..start], body, &xml[end..]);
    parts.insert("word/document.xml".to_string(), updated.into_bytes());
    write_checked(&parts, path, &original)?;

    Ok(format!(
        "Replaced \"{find}\" with \"{replacement}\" once, in paragraph {number}. \
         The rest of the document is untouched."
    ))
}

/// The byte ranges of every paragraph, in document order.
fn paragraphs(xml: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut rest = 0usize;
    while let Some(offset) = xml[rest..].find("<w:p>") {
        let start = rest + offset;
        let Some(close) = xml[start..].find("</w:p>") else {
            break;
        };
        let end = start + close + "</w:p>".len();
        out.push((start, end));
        rest = end;
    }
    out
}

/// The text runs inside one paragraph.
fn pieces(xml: &str, start: usize, end: usize) -> Vec<Piece> {
    let mut out: Vec<Piece> = Vec::new();
    let mut rest = start;
    while let Some(offset) = xml[rest..end].find("<w:t") {
        let open = rest + offset;
        let Some(tag_end) = xml[open..end].find('>') else {
            break;
        };
        let raw_start = open + tag_end + 1;
        let Some(close) = xml[raw_start..end].find("</w:t>") else {
            break;
        };
        let raw_end = raw_start + close;
        let raw = &xml[raw_start..raw_end];
        let text_start = out
            .last()
            .map(|piece| piece.text_start + piece.text.len())
            .unwrap_or(0);
        out.push(Piece {
            raw_start,
            raw_end,
            text_start,
            text: unescape(raw),
        });
        rest = raw_end + "</w:t>".len();
    }
    out
}

fn unescape(text: &str) -> String {
    if !text.contains('&') {
        return text.to_string();
    }
    text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

fn parts(original: &[u8], path: &Path) -> Result<BTreeMap<String, Vec<u8>>, String> {
    let mut archive = zip::ZipArchive::new(Cursor::new(original.to_vec()))
        .map_err(|error| format!("{} is not a .docx package: {error}", path.display()))?;
    let mut parts = BTreeMap::new();
    for index in 0..archive.len() {
        let mut entry = archive
            .by_index(index)
            .map_err(|error| format!("unreadable zip entry: {error}"))?;
        if entry.name().ends_with('/') {
            continue;
        }
        let mut data = Vec::new();
        entry
            .read_to_end(&mut data)
            .map_err(|error| format!("{} is truncated: {error}", path.display()))?;
        parts.insert(entry.name().to_string(), data);
    }
    Ok(parts)
}

/// Write the package beside the original and keep it only if it would open.
fn write_checked(
    parts: &BTreeMap<String, Vec<u8>>,
    path: &Path,
    original: &[u8],
) -> Result<(), String> {
    let mut buffer = Cursor::new(Vec::new());
    {
        let mut zip = zip::ZipWriter::new(&mut buffer);
        let options =
            zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
        for (name, data) in parts {
            zip.start_file(name.as_str(), options)
                .map_err(|error| error.to_string())?;
            zip.write_all(data).map_err(|error| error.to_string())?;
        }
        zip.finish().map_err(|error| error.to_string())?;
    }
    let temp = path.with_extension("docx.tmp");
    std::fs::write(&temp, buffer.into_inner()).map_err(|error| error.to_string())?;
    let problems = crate::ooxml::problems(&temp);
    if let Some(summary) = crate::ooxml::problems_summary(&problems) {
        let _ = std::fs::remove_file(&temp);
        std::fs::write(path, original).map_err(|error| error.to_string())?;
        return Err(format!("the change did not leave a document a viewer accepts: {summary}"));
    }
    std::fs::rename(&temp, path).map_err(|error| error.to_string())
}
