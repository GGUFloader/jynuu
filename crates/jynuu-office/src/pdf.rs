//! A PDF of a document or a workbook this app already wrote.
//!
//! This is not a converter: it reads the model back out of the `.docx` or
//! `.xlsx` and lays the same content out for a page. A deck is refused - a
//! `.pptx` is laid out as slides, not as a page, so printing it here would be a
//! different document rather than a worse copy.
//!
//! Text is drawn in the standard Helvetica faces with WinAnsi encoding, so a
//! script those fonts cannot draw is refused with the characters named rather
//! than written as mojibake. The text stays searchable and copyable because it
//! is text, not an image.

use regex::Regex;
use std::io::Read;
use std::path::Path;

#[derive(Debug, Clone)]
pub enum PdfBlock {
    Heading(u32, String),
    Para(String),
    Bullet(String),
    Table { headers: Vec<String>, rows: Vec<Vec<String>> },
    Space,
}

#[derive(Debug, Clone)]
pub struct Written {
    pub pages: usize,
    pub bytes: u64,
}

struct PageSize {
    width: f64,
    height: f64,
}

fn page_size(name: &str) -> PageSize {
    match name.trim().to_ascii_lowercase().as_str() {
        "letter" | "us-letter" => PageSize { width: 612.0, height: 792.0 },
        _ => PageSize { width: 595.28, height: 841.89 },
    }
}

fn not_drawable(blocks: &[PdfBlock]) -> Vec<char> {
    let mut found = Vec::new();
    let mut visit = |text: &str| {
        for ch in text.chars() {
            let code = ch as u32;
            if code > 0xFF || (code < 0x20 && ch != '\n' && ch != '\t') {
                if !found.contains(&ch) {
                    found.push(ch);
                }
            }
        }
    };
    for block in blocks {
        match block {
            PdfBlock::Heading(_, text) | PdfBlock::Para(text) | PdfBlock::Bullet(text) => visit(text),
            PdfBlock::Table { headers, rows } => {
                for cell in headers {
                    visit(cell);
                }
                for row in rows {
                    for cell in row {
                        visit(cell);
                    }
                }
            }
            PdfBlock::Space => {}
        }
    }
    found
}

/// Helvetica's widths are not linear in the character, but a generated
/// document's wrapping only has to be defensible; 0.52 em is the average of
/// the lowercase alphabet and errs wide.
fn text_width(text: &str, size: f64) -> f64 {
    let narrow = text
        .chars()
        .filter(|ch| matches!(ch, 'i' | 'l' | 'j' | 't' | 'f' | 'r' | ' ' | '.' | ',' | '\'' | '|'))
        .count() as f64;
    let wide = text
        .chars()
        .filter(|ch| matches!(ch, 'M' | 'W' | 'm' | 'w' | '@'))
        .count() as f64;
    let rest = (text.chars().count() as f64 - narrow - wide).max(0.0);
    (narrow * 0.28 + rest * 0.53 + wide * 0.86) * size
}

fn wrap(text: &str, size: f64, width: f64) -> Vec<String> {
    let mut lines = Vec::new();
    for paragraph in text.split('\n') {
        let mut line = String::new();
        for word in paragraph.split_whitespace() {
            let candidate = if line.is_empty() {
                word.to_string()
            } else {
                format!("{line} {word}")
            };
            if text_width(&candidate, size) > width && !line.is_empty() {
                lines.push(std::mem::take(&mut line));
                line = word.to_string();
            } else {
                line = candidate;
            }
        }
        lines.push(line);
    }
    lines
}

fn pdf_string(text: &str) -> String {
    let mut out = String::from("(");
    for ch in text.chars() {
        match ch {
            '(' => out.push_str("\\("),
            ')' => out.push_str("\\)"),
            '\\' => out.push_str("\\\\"),
            '\n' | '\r' => out.push(' '),
            ch if (ch as u32) < 128 => out.push(ch),
            ch => {
                let code = ch as u32;
                out.push_str(&format!("\\{code:03o}"));
            }
        }
    }
    out.push(')');
    out
}

struct Canvas {
    content: String,
    y: f64,
    margin: f64,
    width: f64,
}

impl Canvas {
    fn new(size: &PageSize) -> Self {
        Self {
            content: String::new(),
            y: size.height - 64.0,
            margin: 56.0,
            width: size.width,
        }
    }

    fn usable(&self) -> f64 {
        self.width - self.margin * 2.0
    }

    fn needs(&self, height: f64) -> bool {
        self.y - height < 64.0
    }

    fn text(&mut self, text: &str, font: &str, size: f64, grey: f64) {
        self.content.push_str(&format!(
            "BT {grey} g /{font} {size} Tf 1 0 0 1 {:.2} {:.2} Tm {} Tj ET\n",
            self.margin,
            self.y,
            pdf_string(text)
        ));
    }

    fn rule(&mut self, x: f64, y: f64, width: f64, colour: f64) {
        self.content.push_str(&format!(
            "{colour} G 0.6 w {x:.2} {y:.2} m {:.2} {y:.2} l S\n",
            x + width
        ));
    }
}

fn layout(blocks: &[PdfBlock], size: &PageSize) -> Vec<String> {
    let mut pages = Vec::new();
    let mut canvas = Canvas::new(size);
    let flush = |canvas: &mut Canvas, pages: &mut Vec<String>| {
        pages.push(std::mem::take(&mut canvas.content));
        *canvas = Canvas::new(size);
    };
    let usable = canvas.usable();

    for block in blocks {
        match block {
            PdfBlock::Heading(level, text) => {
                let point = match level {
                    1 => 18.0,
                    2 => 14.0,
                    _ => 12.0,
                };
                canvas.y -= point * 1.6;
                for line in wrap(text, point, usable) {
                    if canvas.needs(point * 1.4) {
                        flush(&mut canvas, &mut pages);
                    }
                    canvas.text(&line, "F2", point, 0.15);
                    canvas.y -= point * 1.3;
                }
                canvas.y -= 4.0;
            }
            PdfBlock::Para(text) => {
                for line in wrap(text, 10.5, usable) {
                    if canvas.needs(16.0) {
                        flush(&mut canvas, &mut pages);
                    }
                    canvas.text(&line, "F1", 10.5, 0.25);
                    canvas.y -= 15.0;
                }
                canvas.y -= 3.0;
            }
            PdfBlock::Bullet(text) => {
                for (index, line) in wrap(text, 10.5, usable - 18.0).into_iter().enumerate() {
                    if canvas.needs(16.0) {
                        flush(&mut canvas, &mut pages);
                    }
                    if index == 0 {
                        canvas.text("\u{2022}", "F1", 10.5, 0.25);
                    }
                    let saved = canvas.margin;
                    canvas.margin += 16.0;
                    canvas.text(&line, "F1", 10.5, 0.25);
                    canvas.margin = saved;
                    canvas.y -= 15.0;
                }
            }
            PdfBlock::Space => {
                canvas.y -= 10.0;
            }
            PdfBlock::Table { headers, rows } => {
                let columns = headers.len().max(1);
                let width = usable / columns as f64;
                let draw_row = |canvas: &mut Canvas,
                                pages: &mut Vec<String>,
                                cells: &[String],
                                bold: bool| {
                    let font = if bold { "F2" } else { "F1" };
                    let wrapped: Vec<Vec<String>> = cells
                        .iter()
                        .map(|cell| wrap(cell, 9.5, width - 8.0))
                        .collect();
                    let height = wrapped.iter().map(Vec::len).max().unwrap_or(1) as f64 * 12.0 + 6.0;
                    if canvas.needs(height) {
                        flush(canvas, pages);
                    }
                    let top = canvas.y + 3.0;
                    for (index, lines) in wrapped.iter().enumerate() {
                        let x = canvas.margin + width * index as f64;
                        canvas.rule(x, top, width, 0.75);
                        let mut y = canvas.y - 9.0;
                        for line in lines {
                            canvas.content.push_str(&format!(
                                "BT 0.2 g /{font} 9.5 Tf 1 0 0 1 {:.2} {:.2} Tm {} Tj ET\n",
                                x + 4.0,
                                y,
                                pdf_string(line)
                            ));
                            y -= 12.0;
                        }
                    }
                    canvas.y -= height;
                };
                canvas.y -= 4.0;
                draw_row(&mut canvas, &mut pages, headers, true);
                canvas.rule(canvas.margin, canvas.y + 3.0, usable, 0.75);
                for row in rows {
                    draw_row(&mut canvas, &mut pages, row, false);
                }
                canvas.y -= 8.0;
            }
        }
    }
    if !canvas.content.trim().is_empty() || pages.is_empty() {
        pages.push(canvas.content);
    }
    pages
}

/// Assemble the PDF. The xref offsets are byte offsets, so the file is built as
/// bytes from the start rather than as a string that is later measured.
fn assemble(pages: &[String], size: &PageSize, title: &str) -> Vec<u8> {
    let mut objects: Vec<Vec<u8>> = Vec::new();
    objects.push(b"<< /Type /Catalog /Pages 2 0 R >>".to_vec());
    let page_ids: Vec<usize> = (0..pages.len()).map(|index| 5 + index * 2).collect();
    let kids: Vec<String> = page_ids.iter().map(|id| format!("{id} 0 R")).collect();
    objects.push(
        format!(
            "<< /Type /Pages /Kids [{}] /Count {} >>",
            kids.join(" "),
            pages.len()
        )
        .into_bytes(),
    );
    objects.push(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    );
    objects.push(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    );
    for (index, content) in pages.iter().enumerate() {
        let page_id = 5 + index * 2;
        let content_id = page_id + 1;
        objects.push(
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {:.2} {:.2}] \
                 /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {content_id} 0 R >>",
                size.width, size.height
            )
            .into_bytes(),
        );
        objects.push(
            format!(
                "<< /Length {} >>\nstream\n{}\nendstream",
                content.len() + 1,
                content
            )
            .into_bytes(),
        );
    }

    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");
    let mut offsets = Vec::new();
    for (index, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", index + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objects.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for offset in &offsets {
        out.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R /Info << /Title {} /Producer (Loader) >> >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1,
            pdf_string(title)
        )
        .as_bytes(),
    );
    out
}

fn write_pdf(blocks: &[PdfBlock], title: &str, page: &str, path: &Path) -> Result<Written, String> {
    let undrawable = not_drawable(blocks);
    if !undrawable.is_empty() {
        let shown: String = undrawable.iter().take(12).collect();
        return Err(format!(
            "the standard PDF fonts cannot draw {shown:?}, so no PDF was written - the .docx is unchanged. \
             A PDF of this document needs a font embedded for that script."
        ));
    }
    let size = page_size(page);
    let pages = layout(blocks, &size);
    let bytes = assemble(&pages, &size, title);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    std::fs::write(path, &bytes).map_err(|error| error.to_string())?;
    Ok(Written { pages: pages.len(), bytes: bytes.len() as u64 })
}

// ---------------------------------------------------------------------------
// Reading a document back out
// ---------------------------------------------------------------------------

fn read_zip_part(path: &Path, name: &str) -> Result<String, String> {
    let file = std::fs::File::open(path).map_err(|error| error.to_string())?;
    let mut archive = zip::ZipArchive::new(file).map_err(|error| error.to_string())?;
    let mut entry = archive
        .by_name(name)
        .map_err(|_| format!("{} has no {name}", path.display()))?;
    let mut text = String::new();
    entry
        .read_to_string(&mut text)
        .map_err(|error| error.to_string())?;
    Ok(text)
}

fn zip_names(path: &Path) -> Result<Vec<String>, String> {
    let file = std::fs::File::open(path).map_err(|error| error.to_string())?;
    let archive = zip::ZipArchive::new(file).map_err(|error| error.to_string())?;
    Ok(archive.file_names().map(str::to_string).collect())
}

fn re(pattern: &str) -> Regex {
    Regex::new(pattern).expect("valid regex")
}

fn unescape_xml(text: &str) -> String {
    text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

/// The first `key="value"` in the text, unescaped.
fn first_attribute(xml: &str, key: &str) -> Option<String> {
    let needle = format!("{key}=\"");
    let start = xml.find(&needle)? + needle.len();
    let after = &xml[start..];
    let end = after.find('"')?;
    Some(unescape_xml(&after[..end]))
}

/// The file name of the picture itself, which is the name a reader can act on
/// when the alt text is empty.
fn picture_name(xml: &str) -> Option<String> {
    let start = xml.find("<pic:cNvPr")?;
    let after = &xml[start..];
    let end = after.find(">")?;
    first_attribute(&after[..end], "name")
}

fn docx_blocks(path: &Path) -> Result<Vec<PdfBlock>, String> {
    let xml = read_zip_part(path, "word/document.xml")?;
    let paragraph = re(r"(?is)<w:p(?:\s[^>]*)?>(.*?)</w:p>");
    let style = re(r#"w:pStyle w:val="([^"]+)""#);
    let run_text = re(r"(?is)<w:t(?:\s[^>]*)?>(.*?)</w:t>");
    let mut blocks = Vec::new();
    for capture in paragraph.captures_iter(&xml) {
        let body = &capture[1];
        let mut text = String::new();
        for run in run_text.captures_iter(body) {
            text.push_str(&unescape_xml(&run[1]));
        }
        let text = text.trim().to_string();
        if text.is_empty() {
            // A picture is named rather than dropped: a page that silently
            // loses the figure reads as if the figure was never there.
            if body.contains("<w:drawing") {
                let alt = first_attribute(body, "descr").unwrap_or_default();
                let name = picture_name(body).unwrap_or_else(|| "image".to_string());
                blocks.push(PdfBlock::Para(if alt.trim().is_empty() {
                    format!("Image: {name}")
                } else {
                    format!("Image: {alt} ({name})")
                }));
            }
            continue;
        }
        let name = style
            .captures(body)
            .map(|tags| tags[1].to_string())
            .unwrap_or_default();
        let block = match name.as_str() {
            "Heading1" => PdfBlock::Heading(1, text),
            "Heading2" => PdfBlock::Heading(2, text),
            "Heading3" => PdfBlock::Heading(3, text),
            "Title" => PdfBlock::Heading(1, text),
            "Subtitle" => PdfBlock::Para(text),
            "ListParagraph" => PdfBlock::Bullet(text),
            "Caption" => PdfBlock::Para(text),
            _ => PdfBlock::Para(text),
        };
        blocks.push(block);
    }
    if blocks.is_empty() {
        return Err("this document has no text to print".to_string());
    }
    Ok(blocks)
}

fn xlsx_blocks(path: &Path) -> Result<Vec<PdfBlock>, String> {
    let workbook = read_zip_part(path, "xl/workbook.xml")?;
    let sheet_name = re(r#"<sheet[^>]*name="([^"]*)"[^>]*r:id="([^"]*)""#);
    let mut names: Vec<(String, String)> = sheet_name
        .captures_iter(&workbook)
        .map(|tags| (unescape_xml(&tags[1]), tags[2].to_string()))
        .collect();
    if names.is_empty() {
        names = vec![("Sheet 1".to_string(), "rId1".to_string())];
    }
    let archive_names = zip_names(path)?;
    let row_pattern = re(r"(?is)<row(?:\s[^>]*)?>(.*?)</row>");
    let cell_pattern = re(r#"(?is)<c(?:\s[^>]*?)?r="([A-Z]+)\d+"(?:\s[^>]*)?>(.*?)</c>"#);
    let inline = re(r"(?is)<is><t[^>]*>(.*?)</t></is>");
    let value_pattern = re(r"(?is)<v>(.*?)</v>");
    let mut blocks = Vec::new();
    for (index, (name, _)) in names.iter().enumerate() {
        let part = format!("xl/worksheets/sheet{}.xml", index + 1);
        if !archive_names.contains(&part) {
            continue;
        }
        let xml = read_zip_part(path, &part)?;
        let mut grid: Vec<Vec<String>> = Vec::new();
        for row in row_pattern.captures_iter(&xml) {
            let mut cells: Vec<(usize, String)> = Vec::new();
            for cell in cell_pattern.captures_iter(&row[1]) {
                let column = column_index(&cell[1]);
                let body = &cell[2];
                let text = if let Some(found) = inline.captures(body) {
                    unescape_xml(&found[1])
                } else if let Some(found) = value_pattern.captures(body) {
                    found[1].to_string()
                } else {
                    String::new()
                };
                cells.push((column, text));
            }
            if cells.is_empty() {
                continue;
            }
            cells.sort_by_key(|(column, _)| *column);
            let mut row_values: Vec<String> = Vec::new();
            for (column, text) in cells {
                while row_values.len() < column {
                    row_values.push(String::new());
                }
                row_values.push(text);
            }
            grid.push(row_values);
        }
        if grid.is_empty() {
            continue;
        }
        blocks.push(PdfBlock::Heading(1, name.clone()));
        let headers = grid.remove(0);
        let width = headers.len().max(grid.iter().map(Vec::len).max().unwrap_or(0));
        let pad = |row: &mut Vec<String>| {
            while row.len() < width {
                row.push(String::new());
            }
            row.truncate(width);
        };
        let mut headers = headers;
        pad(&mut headers);
        for row in grid.iter_mut() {
            pad(row);
        }
        blocks.push(PdfBlock::Table { headers, rows: grid });
        blocks.push(PdfBlock::Space);
    }
    if blocks.is_empty() {
        return Err("this workbook has no rows to print".to_string());
    }
    Ok(blocks)
}

fn column_index(letters: &str) -> usize {
    let mut value = 0usize;
    for ch in letters.chars() {
        value = value * 26 + (ch as usize - 'A' as usize + 1);
    }
    value.saturating_sub(1)
}

fn title_of(path: &Path) -> String {
    path.file_stem()
        .map(|stem| stem.to_string_lossy().to_string())
        .unwrap_or_else(|| "Document".to_string())
}

/// Print a `.docx` or `.xlsx` beside itself, or to `out`.
pub fn export(source: &Path, out: Option<&Path>, page: &str) -> Result<Written, String> {
    let extension = source
        .extension()
        .map(|ext| ext.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    let blocks = match extension.as_str() {
        "docx" => docx_blocks(source)?,
        "xlsx" => xlsx_blocks(source)?,
        "pptx" => {
            return Err(
                "a .pptx is laid out as slides, not as a page - printing it here would be a \
                 different document rather than a worse copy"
                    .to_string(),
            )
        }
        other => {
            return Err(format!(
                "cannot print a .{other}: export_pdf takes a .docx or an .xlsx"
            ))
        }
    };
    let target = out
        .map(Path::to_path_buf)
        .unwrap_or_else(|| source.with_extension("pdf"));
    let title = title_of(source);
    write_pdf(&blocks, &title, page, &target)
}

/// Print blocks directly. The tools that make a document use this so the PDF is
/// of the same model the `.docx` was set from.
pub fn export_blocks(
    blocks: &[PdfBlock],
    title: &str,
    page: &str,
    path: &Path,
) -> Result<Written, String> {
    write_pdf(blocks, title, page, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_heading_and_a_paragraph_make_a_readable_pdf() {
        let root = std::env::temp_dir().join(format!("jynuu-pdf-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("memo.pdf");
        let blocks = vec![
            PdfBlock::Heading(1, "Memo".into()),
            PdfBlock::Para("We should stop spending on the old stack.".into()),
            PdfBlock::Bullet("One reason".into()),
            PdfBlock::Table {
                headers: vec!["Item".into(), "Cost".into()],
                rows: vec![vec!["Hosting".into(), "120".into()]],
            },
        ];
        let written = write_pdf(&blocks, "Memo", "a4", &path).unwrap();
        assert!(written.pages >= 1);
        let bytes = std::fs::read(&path).unwrap();
        assert!(bytes.starts_with(b"%PDF-1.4"));
        assert!(bytes.ends_with(b"%%EOF\n"));
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.contains("We should stop spending"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_script_the_standard_fonts_cannot_draw_is_refused() {
        let root = std::env::temp_dir().join(format!("jynuu-pdf2-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("x.pdf");
        let blocks = vec![PdfBlock::Para("السلام عليكم".into())];
        assert!(write_pdf(&blocks, "x", "a4", &path).is_err());
        assert!(!path.exists(), "nothing may be left behind");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn escaping_keeps_parentheses_inside_the_string() {
        assert_eq!(pdf_string("a (b)"), "(a \\(b\\))");
    }

    #[test]
    fn a_pdf_of_more_than_one_page_counts_them() {
        let root = std::env::temp_dir().join(format!("jynuu-pdf3-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("long.pdf");
        let blocks: Vec<PdfBlock> = (0..120)
            .map(|index| PdfBlock::Para(format!("Paragraph {index} of a long document.")))
            .collect();
        let written = write_pdf(&blocks, "Long", "a4", &path).unwrap();
        assert!(written.pages > 1);
        let _ = std::fs::remove_dir_all(&root);
    }
}
