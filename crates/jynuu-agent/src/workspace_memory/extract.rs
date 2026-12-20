//! Text out of a file, split into bounded chunks that name their own place.
//!
//! The readers are the app's own: `.docx` through `jynuu_office::document`,
//! `.xlsx` through `workbook`, `.pptx` through `deck_read`, `.pdf` through the
//! page reader `tools::documents` already uses to answer a quote request.
//! Nothing is decoded that the app cannot already open, and a format with no
//! reader is refused instead of being run through a byte-to-text lossy
//! conversion that would put nonsense into the index and then into a prompt.
//!
//! A chunk is the unit of retrieval, so its anchor has to be something a reader
//! can open: a line range, a document heading, a sheet and its rows, a slide, a
//! page. A PDF whose text is a scan is refused by name rather than indexed as
//! empty, because an empty chunk is indistinguishable from a missing file.

use super::knowledge::Anchor;
use jynuu_core::config::{MEMORY_CHUNK_CHARS, MEMORY_MAX_CHUNKS_PER_FILE};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Format {
    Markdown,
    Text,
    Source,
    Data,
    Docx,
    Xlsx,
    Pptx,
    Pdf,
    Unsupported,
}

impl Format {
    pub fn of(path: &Path) -> Self {
        let extension = path
            .extension()
            .map(|ext| ext.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        match extension.as_str() {
            "md" | "markdown" | "mdx" => Self::Markdown,
            "txt" | "log" | "text" => Self::Text,
            "rs" | "py" | "js" | "jsx" | "ts" | "tsx" | "go" | "java" | "c" | "h" | "cc"
            | "cpp" | "hpp" | "cs" | "rb" | "php" | "swift" | "kt" | "sh" | "bash" | "ps1"
            | "sql" | "html" | "css" | "scss" | "toml" | "yaml" | "yml" | "json" | "xml" => {
                Self::Source
            }
            "csv" | "tsv" | "ini" | "conf" | "cfg" | "properties" => Self::Data,
            "docx" => Self::Docx,
            "xlsx" => Self::Xlsx,
            "pptx" => Self::Pptx,
            "pdf" => Self::Pdf,
            _ => Self::Unsupported,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Markdown => "markdown",
            Self::Text => "text",
            Self::Source => "source",
            Self::Data => "data",
            Self::Docx => "docx",
            Self::Xlsx => "xlsx",
            Self::Pptx => "pptx",
            Self::Pdf => "pdf",
            Self::Unsupported => "unsupported",
        }
    }

    /// A document whose structure is read, as opposed to prose or code.
    pub fn is_document(self) -> bool {
        matches!(self, Self::Docx | Self::Xlsx | Self::Pptx | Self::Pdf)
    }

    /// True when `extract` can return text for it in this build.
    pub fn is_readable(self) -> bool {
        !matches!(self, Self::Unsupported)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub anchor: Anchor,
    pub text: String,
}

/// A body that is a key, not prose. Refused even when the name looked ordinary.
const KEY_MARKERS: &[&str] = &[
    "-----BEGIN RSA PRIVATE KEY-----",
    "-----BEGIN PRIVATE KEY-----",
    "-----BEGIN OPENSSH PRIVATE KEY-----",
    "-----BEGIN EC PRIVATE KEY-----",
    "-----BEGIN PGP PRIVATE KEY BLOCK-----",
];

fn looks_like_a_key(text: &str) -> bool {
    KEY_MARKERS.iter().any(|marker| text.contains(marker))
}

pub fn extract(path: &Path, format: Format) -> Result<Vec<Segment>, String> {
    match format {
        Format::Markdown | Format::Text | Format::Source | Format::Data => text_segments(path),
        Format::Docx => docx_segments(path),
        Format::Xlsx => xlsx_segments(path),
        Format::Pptx => pptx_segments(path),
        Format::Pdf => pdf_segments(path),
        Format::Unsupported => Err("no reader for this format".into()),
    }
}

/// Split on line boundaries into chunks no longer than `MEMORY_CHUNK_CHARS`,
/// and stop after the per-file cap. The cap is what keeps a 40,000-line log
/// from becoming the whole index.
fn push_text(segments: &mut Vec<Segment>, text: &str, anchor_of: impl Fn(u32, u32) -> Anchor) {
    let mut start = 1u32;
    let mut current = String::new();
    let mut line_number = 0u32;
    for line in text.lines() {
        line_number += 1;
        if !current.is_empty() && current.chars().count() + line.chars().count() + 1 > MEMORY_CHUNK_CHARS
        {
            segments.push(Segment {
                anchor: anchor_of(start, line_number - 1),
                text: std::mem::take(&mut current),
            });
            start = line_number;
            if segments.len() >= MEMORY_MAX_CHUNKS_PER_FILE {
                return;
            }
        }
        if current.is_empty() {
            if line.trim().is_empty() {
                start = line_number + 1;
                continue;
            }
        }
        current.push_str(line);
        current.push('\n');
    }
    if !current.trim().is_empty() && segments.len() < MEMORY_MAX_CHUNKS_PER_FILE {
        segments.push(Segment {
            anchor: anchor_of(start, line_number.max(start)),
            text: current.trim_end().to_string(),
        });
    }
}

fn text_segments(path: &Path) -> Result<Vec<Segment>, String> {
    let bytes = std::fs::read(path).map_err(|error| error.to_string())?;
    if bytes.iter().take(8192).any(|byte| *byte == 0) {
        return Err("the file is binary".into());
    }
    let text = String::from_utf8(bytes).map_err(|_| "the file is not UTF-8 text".to_string())?;
    if looks_like_a_key(&text) {
        return Err("the body is a private key".into());
    }
    let mut segments = Vec::new();
    push_text(&mut segments, &text, |start, end| Anchor::Lines { start, end });
    Ok(segments)
}

fn block_text(block: &jynuu_office::document::Block) -> String {
    let mut out = block.text.clone();
    for item in &block.items {
        out.push('\n');
        out.push_str("- ");
        out.push_str(item);
    }
    for row in &block.rows {
        out.push('\n');
        out.push_str(&row.join(" | "));
    }
    out.trim().to_string()
}

fn docx_segments(path: &Path) -> Result<Vec<Segment>, String> {
    let doc = jynuu_office::document::read(path)?;
    let mut segments: Vec<Segment> = Vec::new();
    let mut heading = doc.title.clone();
    let mut body = String::new();
    for block in &doc.blocks {
        let text = block_text(block);
        if text.is_empty() {
            continue;
        }
        if block.kind == jynuu_office::document::Kind::Heading {
            if !body.trim().is_empty() {
                segments.push(Segment {
                    anchor: Anchor::Section { heading: heading.clone() },
                    text: std::mem::take(&mut body).trim().to_string(),
                });
            }
            heading = text;
            continue;
        }
        if body.chars().count() + text.chars().count() + 1 > MEMORY_CHUNK_CHARS {
            segments.push(Segment {
                anchor: Anchor::Section { heading: heading.clone() },
                text: std::mem::take(&mut body).trim().to_string(),
            });
            if segments.len() >= MEMORY_MAX_CHUNKS_PER_FILE {
                return Ok(segments);
            }
        }
        body.push_str(&text);
        body.push('\n');
    }
    if !body.trim().is_empty() {
        segments.push(Segment {
            anchor: Anchor::Section { heading },
            text: body.trim().to_string(),
        });
    }
    Ok(segments)
}

fn cell_text(value: &jynuu_office::workbook::CellValue) -> String {
    use jynuu_office::workbook::CellValue;
    match value {
        CellValue::Empty => String::new(),
        CellValue::Text(text) => text.clone(),
        CellValue::Number(number) => {
            if number.fract() == 0.0 {
                format!("{}", *number as i64)
            } else {
                format!("{number}")
            }
        }
        CellValue::Bool(value) => value.to_string(),
    }
}

fn xlsx_segments(path: &Path) -> Result<Vec<Segment>, String> {
    let book = jynuu_office::workbook::read(path)?;
    let mut segments = Vec::new();
    for sheet in &book.sheets {
        let mut lines: Vec<String> = Vec::new();
        let mut first_row = 0u32;
        let mut last_row = 0u32;
        for (index, row) in sheet.rows.iter().enumerate() {
            let line = row
                .cells
                .iter()
                .map(|cell| cell_text(&cell.value))
                .collect::<Vec<_>>()
                .join(" | ");
            if line.trim().is_empty() {
                continue;
            }
            let number = index as u32 + 1;
            if lines.is_empty() {
                first_row = number;
            }
            last_row = number;
            lines.push(line);
            let size: usize = lines.iter().map(|line| line.chars().count() + 1).sum();
            if size >= MEMORY_CHUNK_CHARS {
                segments.push(Segment {
                    anchor: Anchor::Sheet {
                        sheet: sheet.name.clone(),
                        start_row: first_row,
                        end_row: last_row,
                    },
                    text: lines.join("\n"),
                });
                lines.clear();
                if segments.len() >= MEMORY_MAX_CHUNKS_PER_FILE {
                    return Ok(segments);
                }
            }
        }
        if !lines.is_empty() {
            segments.push(Segment {
                anchor: Anchor::Sheet {
                    sheet: sheet.name.clone(),
                    start_row: first_row,
                    end_row: last_row,
                },
                text: lines.join("\n"),
            });
        }
    }
    Ok(segments)
}

fn pptx_segments(path: &Path) -> Result<Vec<Segment>, String> {
    let deck = jynuu_office::deck_read::read(path)?;
    let mut segments = Vec::new();
    for (index, slide) in deck.slides.iter().enumerate() {
        let mut text = String::new();
        for line in [&slide.title, &slide.subtitle, &slide.kicker] {
            if !line.trim().is_empty() {
                text.push_str(line.trim());
                text.push('\n');
            }
        }
        for bullet in &slide.bullets {
            text.push_str("- ");
            text.push_str(bullet.text.trim());
            text.push('\n');
        }
        for column in &slide.columns {
            if !column.heading.trim().is_empty() {
                text.push_str(&column.heading);
                text.push('\n');
            }
            for bullet in &column.bullets {
                text.push_str("- ");
                text.push_str(bullet.text.trim());
                text.push('\n');
            }
        }
        if text.trim().is_empty() {
            continue;
        }
        let clipped: String = text.chars().take(MEMORY_CHUNK_CHARS).collect();
        segments.push(Segment {
            anchor: Anchor::Slide(index as u32 + 1),
            text: clipped.trim_end().to_string(),
        });
        if segments.len() >= MEMORY_MAX_CHUNKS_PER_FILE {
            break;
        }
    }
    Ok(segments)
}

/// PDF text, one chunk per page, numbered by the page the reader counted.
///
/// The reader is the one `tools::documents` already trusts to answer a quote
/// request, so the number in the anchor is the same number a quote would be
/// checked against - which is the only reason an anchor is worth having. A page
/// is clipped to the chunk cap rather than merged into its neighbour, because
/// "page 7" has to stay page 7 to be checkable.
///
/// A PDF with no text layer is refused rather than indexed as empty: an empty
/// chunk is indistinguishable from a missing file, and the difference matters
/// to anything that later asks whether a source still holds.
fn pdf_segments(path: &Path) -> Result<Vec<Segment>, String> {
    let extracted = crate::tools::documents::extract(path).map_err(|error| error.to_string())?;
    let mut segments = Vec::new();
    for unit in extracted.units {
        if unit.text.trim().is_empty() {
            continue;
        }
        let clipped: String = unit.text.chars().take(MEMORY_CHUNK_CHARS).collect();
        segments.push(Segment {
            anchor: unit.anchor.map(Anchor::Page).unwrap_or(Anchor::Whole),
            text: clipped.trim().to_string(),
        });
        if segments.len() >= MEMORY_MAX_CHUNKS_PER_FILE {
            break;
        }
    }
    if segments.is_empty() {
        return Err("the PDF parsed but produced no text".to_string());
    }
    Ok(segments)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!("jynuu-extract-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        root.join(name)
    }

    #[test]
    fn a_markdown_file_is_chunked_with_its_line_range() {
        let path = temp("notes.md");
        // Long enough to exceed `MEMORY_CHUNK_CHARS` several times over; a
        // fixture shorter than one chunk cannot show that splitting works.
        let body = (1..=200)
            .map(|n| format!("line {n} of the fixture, with enough words to be a real line"))
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(&path, body).unwrap();
        let segments = extract(&path, Format::Markdown).unwrap();
        assert!(segments.len() >= 2, "a long file is split, not one giant chunk");
        for segment in &segments {
            match segment.anchor {
                Anchor::Lines { start, end } => assert!(start >= 1 && end >= start),
                _ => panic!("a text chunk carries a line range"),
            }
        }
        assert!(segments[0].text.contains("line 1"));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn a_binary_file_is_refused_rather_than_decoded() {
        let path = temp("blob.txt");
        std::fs::write(&path, [0u8, 1, 2, 3]).unwrap();
        assert!(extract(&path, Format::Text).is_err());
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn a_private_key_pasted_into_an_ordinary_file_is_refused() {
        let path = temp("notes.txt");
        std::fs::write(&path, "-----BEGIN PRIVATE KEY-----\nMIIE...").unwrap();
        let error = extract(&path, Format::Text).unwrap_err();
        assert!(error.contains("private key"), "{error}");
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn a_workbook_yields_rows_with_their_sheet_and_range() {
        let path = temp("sales.xlsx");
        let spec = serde_json::json!({
            "path": "sales.xlsx",
            "title": "Sales",
            "sheets": [{
                "name": "Q1",
                "columns": [{"header": "Region"}, {"header": "Revenue"}],
                "rows": [["North", 100], ["South", 200]]
            }]
        });
        let book = jynuu_office::workbook::parse(&spec).unwrap();
        jynuu_office::workbook::write(&book, &path).unwrap();
        let segments = extract(&path, Format::Xlsx).unwrap();
        assert_eq!(segments.len(), 1);
        assert_eq!(
            segments[0].anchor,
            Anchor::Sheet { sheet: "Q1".into(), start_row: 1, end_row: 2 }
        );
        assert!(segments[0].text.contains("North"));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// A page content stream with a text layer, uncompressed so the fixture is
    /// readable in the test and does not depend on the writer's encoder.
    fn pdf_with_text(body: &str) -> Vec<u8> {
        format!(
            "%PDF-1.4\n1 0 obj\n<< /Length {} >>\nstream\nBT /F1 12 Tf ({body}) Tj ET\nendstream\nendobj\n",
            body.len() + 20
        )
        .into_bytes()
    }

    #[test]
    fn a_pdf_page_is_indexed_under_its_own_page_number() {
        let path = temp("report.pdf");
        std::fs::write(&path, pdf_with_text("Quarterly revenue rose")).unwrap();
        assert_eq!(Format::of(&path), Format::Pdf);
        assert!(Format::Pdf.is_readable());
        let segments = extract(&path, Format::Pdf).unwrap();
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].anchor, Anchor::Page(1));
        assert!(segments[0].text.contains("Quarterly revenue rose"));
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn a_pdf_with_no_text_layer_is_refused_rather_than_indexed_as_empty() {
        let path = temp("scan.pdf");
        std::fs::write(&path, b"%PDF-1.4\n1 0 obj\n<< >>\nstream\n\nendstream\nendobj\n").unwrap();
        let error = extract(&path, Format::Pdf).unwrap_err();
        assert!(error.contains("no text layer"), "{error}");
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn a_format_is_read_from_the_extension_without_reading_the_file() {
        assert_eq!(Format::of(Path::new("a/b/c.rs")), Format::Source);
        assert_eq!(Format::of(Path::new("a/b/c.docx")), Format::Docx);
        assert_eq!(Format::of(Path::new("a/b/c.exe")), Format::Unsupported);
        assert!(Format::Docx.is_document());
        assert!(!Format::Source.is_document());
    }
}
