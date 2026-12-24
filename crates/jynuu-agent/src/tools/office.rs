//! The office tools: a deck, a document, a workbook and a PDF, each one call.
//!
//! These are plain writes rather than scripts to approve, because a machine
//! with this app and nothing else has to be able to make one. A `run_python`
//! call with a slide library would need a package installed, an approval card
//! per file and a script only this app can read; this writes the OOXML itself
//! (see `jynuu-office`), so "make me a deck about X" is a write and nothing
//! else.
//!
//! The description carries the craft on purpose. The one text a local model
//! definitely reads is the tool's own description, and a slide of prose is the
//! failure that advice prevents.

use super::{arg_str, arg_string, required, sandbox, Tool, ToolCategory, ToolContext};
use super::{ToolError, ToolOutput, ToolResult};
use async_trait::async_trait;
use jynuu_office::document::{Block, Kind};
use jynuu_office::workbook::{Cell, CellValue, Row, RowKind};
use serde_json::{json, Value};
use std::path::Path;

fn target(ctx: &ToolContext, raw: &str, extension: &str) -> Result<std::path::PathBuf, ToolError> {
    let raw = if raw.to_ascii_lowercase().ends_with(extension) {
        raw.to_string()
    } else {
        format!("{raw}{extension}")
    };
    let path = sandbox::resolve_workspace(&ctx.workspace, &raw)?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| ToolError::Message(format!("could not create folder: {error}")))?;
    }
    let _ = sandbox::backup_existing(&ctx.workspace, &path);
    Ok(path)
}

fn describe_path(ctx: &ToolContext, path: &std::path::Path) -> String {
    sandbox::display_path(&ctx.workspace, path)
}

// ---------------------------------------------------------------------------
// create_presentation
// ---------------------------------------------------------------------------

pub struct CreatePresentation;

#[async_trait]
impl Tool for CreatePresentation {
    fn name(&self) -> &'static str {
        "create_presentation"
    }

    fn description(&self) -> &'static str {
        "Create a PowerPoint deck (.pptx) from an outline and save it in the workspace. \
         This is the way to make a presentation - do not write a script or raw XML for one. \
         Give the 'path', the 'title', a 'subtitle', a 'theme' (slate, sand, plum, ink) and a \
         'slides' list; each slide has a 'layout' (title, section, bullets, columns, stats, \
         steps, quote, closing), a 'kicker' for its role on the arc (PROBLEM, TRACTION, THE ASK), \
         a 'title' written as the claim, and the body for that layout: 'bullets', 'metrics' \
         ({value, label}), 'steps' ({title, detail}), 'columns' ({heading, bullets}) or, for the \
         'image' layout, 'image' (a path inside the workspace) with 'alt' text. 'notes' \
         is what you would say out loud."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Where to save the .pptx, relative to the workspace"},
                "deck_type": {"type": "string", "description": "What kind of deck this is, which sets its arc"},
                "title": {"type": "string"},
                "subtitle": {"type": "string"},
                "theme": {"type": "string", "description": "slate, sand, plum or ink"},
                "design": {"type": "object", "description": "background, title, body, accent, muted"},
                "slides": {
                    "type": "array",
                    "description": "The deck, in order, one object per slide",
                    "items": {"type": "object"}
                }
            },
            "required": ["path", "slides"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Office
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let raw = required(&args, "path", self.name())?;
        let path = target(ctx, &raw, ".pptx")?;
        let mut deck = jynuu_office::deck::parse(&args).map_err(ToolError::Message)?;
        for slide in deck.slides.iter_mut() {
            if slide.image.is_empty() {
                continue;
            }
            let raw = slide.image.clone();
            let path = sandbox::resolve_workspace(&ctx.workspace, &raw)?;
            if !path.is_file() {
                return Err(ToolError::Message(format!(
                    "no image at \"{raw}\": give a path inside the workspace, relative to it"
                )));
            }
            slide.image = path.to_string_lossy().to_string();
        }
        let written = jynuu_office::deck::write(&deck, &path).map_err(ToolError::Message)?;
        let display = describe_path(ctx, &path);
        let mut summary = format!(
            "Wrote {display}: {} slides, {} KB",
            written.slides,
            (written.bytes + 512) / 1024
        );
        if deck.title_slide_added {
            summary.push_str(" (added a title slide)");
        }
        if !deck.clipped.is_empty() {
            summary.push_str(&format!("; {} lines were shortened to fit", deck.clipped.len()));
        }
        for note in &deck.design_notes {
            summary.push_str(&format!("; {note}"));
        }
        Ok(ToolOutput::text(summary, written.outline.join("\n")))
    }
}

// ---------------------------------------------------------------------------
// create_document
// ---------------------------------------------------------------------------

pub struct CreateDocument;

#[async_trait]
impl Tool for CreateDocument {
    fn name(&self) -> &'static str {
        "create_document"
    }

    fn description(&self) -> &'static str {
        "Write a Word document (.docx) from a specification and save it in the workspace. \
         This is the way to write a document, report, memo, proposal, spec or guide - do not \
         write a script or raw OOXML for one. Give the 'path', the 'doc_type', a 'title', and \
         'blocks': each block has a 'kind' - heading (with 'level' 1-3 and 'text'), paragraph \
         ('text'), bullets or numbers ('items'),          table ('headers' and 'rows', with a 'caption'), \
         quote, callout, image ('path' inside the workspace, 'alt' text, optional 'width' as a \
         percentage), page_break or contents. 'sections' is accepted too: each section has a \
         'heading' and then 'paragraphs', 'bullets', 'table', 'callout' or 'quote'. In text, \
         **bold** marks a key phrase and `code` sets a term in monospace."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Where to save the .docx, relative to the workspace"},
                "doc_type": {"type": "string", "description": "memo, report, proposal, spec, guide or letter"},
                "title": {"type": "string"},
                "subtitle": {"type": "string"},
                "author": {"type": "string"},
                "date": {"type": "string"},
                "page_size": {"type": "string", "description": "a4 (default) or letter"},
                "cover": {"type": "boolean", "description": "Put the title on its own page"},
                "contents": {"type": "boolean", "description": "Add a contents list"},
                "footer": {"type": "string", "description": "page_numbers (default when the document has a cover or contents), page_numbers_of, or the words to print; none for no footer"},
                "numbered_headings": {"type": "boolean"},
                "blocks": {
                    "type": "array",
                    "description": "The document, in order, one object per block",
                    "items": {"type": "object"}
                },
                "sections": {
                    "type": "array",
                    "description": "Alternative shape: heading plus paragraphs/bullets/table",
                    "items": {"type": "object"}
                }
            },
            "required": ["path"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Office
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let raw = required(&args, "path", self.name())?;
        let path = target(ctx, &raw, ".docx")?;
        let mut doc = jynuu_office::document::parse(&args).map_err(ToolError::Message)?;
        resolve_images(ctx, &mut doc)?;
        let bytes = jynuu_office::document::write(&doc, &path).map_err(ToolError::Message)?;
        let display = describe_path(ctx, &path);
        let mut summary = format!(
            "Wrote {display}: {} words, {} blocks, {} KB",
            doc.word_count(),
            doc.blocks.len(),
            (bytes + 512) / 1024
        );
        for warning in doc.warnings.iter().take(3) {
            summary.push_str(&format!("; {warning}"));
        }
        Ok(ToolOutput::text(summary, doc.outline_text()))
    }
}

/// A document's image paths are resolved against the workspace before the
/// writer sees them: the writer reads the bytes, so it is given a path it can
/// actually open.
fn resolve_images(
    ctx: &ToolContext,
    doc: &mut jynuu_office::document::Doc,
) -> std::result::Result<(), ToolError> {
    for block in doc.blocks.iter_mut() {
        if block.kind != jynuu_office::document::Kind::Image {
            continue;
        }
        let raw = block.text.clone();
        let path = sandbox::resolve_workspace(&ctx.workspace, &raw)?;
        if !path.is_file() {
            return Err(ToolError::Message(format!(
                "no image at \"{raw}\": give a path inside the workspace, relative to it"
            )));
        }
        block.text = path.to_string_lossy().to_string();
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// create_spreadsheet
// ---------------------------------------------------------------------------

pub struct CreateSpreadsheet;

#[async_trait]
impl Tool for CreateSpreadsheet {
    fn name(&self) -> &'static str {
        "create_spreadsheet"
    }

    fn description(&self) -> &'static str {
        "Write an Excel workbook (.xlsx) from a specification and save it in the workspace - a \
         budget, expense log, forecast, ledger, invoice, tracker or any table. This is the way to \
         make a spreadsheet: do not write a script or raw OOXML for one. Give the 'path', the \
         'workbook_type' and a 'sheets' list; each sheet has a 'name', 'columns' and 'rows', and \
         may take 'total', 'note', 'freeze', 'filter' and 'banded'. A column is a header string, \
         or an object with 'header', 'format' (money, percent, date, integer, number, text), \
         'width' and a 'formula' template with {r} for the row. A sheet may also take a 'chart' \
         - {'kind': 'bar', 'line' or 'pie', 'title', 'series'} - which plots the named columns \
         against the first column as the labels."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Where to save the .xlsx, relative to the workspace"},
                "workbook_type": {"type": "string", "description": "budget, expense, forecast, ledger, invoice or tracker"},
                "title": {"type": "string"},
                "author": {"type": "string"},
                "currency": {"type": "string", "description": "The symbol money columns are shown with, default £"},
                "sources": {"type": "array", "items": {"type": "string"}},
                "sheets": {
                    "type": "array",
                    "description": "One object per sheet: name, columns, rows",
                    "items": {"type": "object"}
                }
            },
            "required": ["path", "sheets"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Office
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let raw = required(&args, "path", self.name())?;
        let path = target(ctx, &raw, ".xlsx")?;
        let args = with_style(args, &load_style(&ctx.workspace));
        let book = jynuu_office::workbook::parse(&args).map_err(ToolError::Message)?;
        let written = jynuu_office::workbook::write(&book, &path).map_err(ToolError::Message)?;
        let display = describe_path(ctx, &path);
        let mut summary = format!(
            "Wrote {display}: {} sheet(s), {} rows, {} KB",
            written.sheets.len(),
            written.rows,
            (written.bytes + 512) / 1024
        );
        for warning in book.warnings.iter().take(3) {
            summary.push_str(&format!("; {warning}"));
        }
        Ok(ToolOutput::text(summary, written.outline.join("\n")))
    }
}

// ---------------------------------------------------------------------------
// export_pdf
// ---------------------------------------------------------------------------

pub struct ExportPdf;

#[async_trait]
impl Tool for ExportPdf {
    fn name(&self) -> &'static str {
        "export_pdf"
    }

    fn description(&self) -> &'static str {
        "Write a PDF of a document (.docx) or a workbook (.xlsx) - the same content laid out for \
         the page, with its headings and tables. Give 'path'; by default the PDF is written beside \
         it with the same name, or give 'out' for somewhere else. A deck is refused: a .pptx is \
         laid out as slides, not as a page, so printing it here would be a different document \
         rather than a worse copy."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "The .docx or .xlsx to print"},
                "out": {"type": "string", "description": "Where to write the PDF"},
                "page": {"type": "string", "description": "Paper size: 'a4' (default) or 'letter'"}
            },
            "required": ["path"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Office
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let raw = required(&args, "path", self.name())?;
        let source = sandbox::resolve_workspace(&ctx.workspace, &raw)?;
        if !source.is_file() {
            return Err(ToolError::Message(format!("no such file: {raw}")));
        }
        let out = arg_str(&args, "out");
        let target = match &out {
            Some(out) => Some(sandbox::resolve_workspace(&ctx.workspace, out)?),
            None => None,
        };
        let written = jynuu_office::pdf::export(
            &source,
            target.as_deref(),
            &arg_string(&args, "page", "a4"),
        )
        .map_err(ToolError::Message)?;
        let written_to = target.unwrap_or_else(|| source.with_extension("pdf"));
        let display = describe_path(ctx, &written_to);
        Ok(ToolOutput::text(
            format!(
                "Wrote {display}: {} page(s), {} KB. It opens in any PDF reader, and the text in it can be searched and copied.",
                written.pages,
                (written.bytes + 512) / 1024
            ),
            String::new(),
        ))
    }
}

// ---------------------------------------------------------------------------
// read_document / read_workbook
// ---------------------------------------------------------------------------

/// A paragraph is clipped only in what the tool reports; the file is whole.
fn clip(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        return text.to_string();
    }
    format!("{}...", text.chars().take(limit).collect::<String>())
}

fn document_view(doc: &jynuu_office::document::Doc) -> String {
    let mut lines = vec![format!("Title: {}", doc.title)];
    if !doc.subtitle.is_empty() {
        lines.push(format!("Subtitle: {}", doc.subtitle));
    }
    if !doc.date.is_empty() {
        lines.push(format!("Date: {}", doc.date));
    }
    let mut flags = Vec::new();
    if doc.cover {
        flags.push("title page");
    }
    if doc.contents {
        flags.push("contents list");
    }
    lines.push(format!(
        "{} block(s), {} word(s){} on {}",
        doc.blocks.len(),
        doc.word_count(),
        if flags.is_empty() {
            String::new()
        } else {
            format!(", with a {}", flags.join(" and a "))
        },
        doc.page
    ));
    for block in &doc.blocks {
        match block.kind {
            jynuu_office::document::Kind::Heading => lines.push(format!(
                "{} {}",
                "#".repeat(block.level.clamp(1, 3)),
                block.text
            )),
            jynuu_office::document::Kind::Paragraph => lines.push(clip(&block.text, 600)),
            jynuu_office::document::Kind::Bullets => {
                for item in &block.items {
                    lines.push(format!("- {}", clip(item, 300)));
                }
            }
            jynuu_office::document::Kind::Numbers => {
                for (index, item) in block.items.iter().enumerate() {
                    lines.push(format!("{}. {}", index + 1, clip(item, 300)));
                }
            }
            jynuu_office::document::Kind::Quote => {
                lines.push(format!("> {}", clip(&block.text, 400)));
                if !block.attribution.is_empty() {
                    lines.push(format!("  -- {}", block.attribution));
                }
            }
            jynuu_office::document::Kind::Callout => lines.push(format!(
                "! {}{}",
                if block.caption.is_empty() {
                    String::new()
                } else {
                    format!("{}: ", block.caption)
                },
                clip(&block.text, 400)
            )),
            jynuu_office::document::Kind::Table => {
                lines.push(format!(
                    "[table{}] {}",
                    if block.caption.is_empty() {
                        String::new()
                    } else {
                        format!(" \"{}\"", block.caption)
                    },
                    block.headers.join(" | ")
                ));
                for row in &block.rows {
                    lines.push(format!("  {}", row.join(" | ")));
                }
            }
            jynuu_office::document::Kind::Image => lines.push(format!(
                "[image] {} ({}%, alt: {})",
                block.text,
                block.width,
                if block.caption.is_empty() {
                    "none"
                } else {
                    block.caption.as_str()
                }
            )),
            jynuu_office::document::Kind::PageBreak => lines.push("[page break]".to_string()),
        }
    }
    lines.join("\n")
}

fn cell_view(cell: &jynuu_office::workbook::Cell) -> String {
    use jynuu_office::workbook::CellValue;
    let value = match &cell.value {
        CellValue::Text(text) => text.clone(),
        CellValue::Number(number) => {
            if number.fract() == 0.0 {
                format!("{}", *number as i64)
            } else {
                format!("{number}")
            }
        }
        CellValue::Bool(value) => value.to_string(),
        CellValue::Empty => String::new(),
    };
    if cell.formula.trim().is_empty() {
        value
    } else {
        format!("{value} ={}", cell.formula)
    }
}

fn workbook_view(book: &jynuu_office::workbook::Book) -> String {
    let mut lines = vec![format!("Title: {}", book.title)];
    for sheet in &book.sheets {
        let mut flags = Vec::new();
        if sheet.total {
            flags.push("total row");
        }
        if sheet.freeze {
            flags.push("frozen header");
        }
        if sheet.filter {
            flags.push("filter");
        }
        if sheet.banded {
            flags.push("banded rows");
        }
        lines.push(String::new());
        lines.push(format!(
            "## {}{}",
            sheet.name,
            if flags.is_empty() {
                String::new()
            } else {
                format!(" ({})", flags.join(", "))
            }
        ));
        lines.push(
            sheet
                .columns
                .iter()
                .map(|column| match column.fmt {
                    jynuu_office::workbook::NumFmt::General => column.header.clone(),
                    other => format!("{} ({other:?})", column.header),
                })
                .collect::<Vec<_>>()
                .join(" | "),
        );
        for row in &sheet.rows {
            lines.push(
                row.cells
                    .iter()
                    .map(cell_view)
                    .collect::<Vec<_>>()
                    .join(" | "),
            );
        }
        for range in &sheet.merged {
            lines.push(format!("merged: {range}"));
        }
        if let Some(chart) = &sheet.chart {
            lines.push(format!(
                "chart: {} \"{}\" of {}",
                chart.kind.as_str(),
                chart.title,
                if chart.series.is_empty() {
                    "every column".to_string()
                } else {
                    chart
                        .series
                        .iter()
                        .filter_map(|index| sheet.columns.get(*index))
                        .map(|column| column.header.clone())
                        .collect::<Vec<_>>()
                        .join(", ")
                }
            ));
        }
        if !sheet.extras.is_empty() {
            lines.push(format!(
                "also on the sheet (kept as it is): {}",
                sheet.extras.len()
            ));
        }
        if !sheet.note.is_empty() {
            lines.push(format!("note: {}", sheet.note));
        }
    }
    if !book.parts.is_empty() {
        lines.push(String::new());
        lines.push(format!(
            "parts kept as they are: {}",
            book.parts
                .iter()
                .map(|(name, _, _)| name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    lines.join("\n")
}

pub struct ReadDocument;

#[async_trait]
impl Tool for ReadDocument {
    fn name(&self) -> &'static str {
        "read_document"
    }

    fn description(&self) -> &'static str {
        "Read a Word document (.docx) back as structure: its title, subtitle, date, headings with \
         their levels, paragraphs, lists, quotes, callouts, and each table as its header row and \
         rows, plus whether it has a title page or a contents list. Use it after create_document, \
         or before revising a file the user already has, when the outline alone is not enough."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "The .docx to read; omit it for the document open in the reading pane"}
            }
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Document
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let path = match arg_str(&args, "path") {
            Some(raw) => sandbox::resolve_workspace(&ctx.workspace, &raw)?,
            None => ctx.focused_document.clone().ok_or_else(|| {
                ToolError::Message(
                    "no document is open in the reading pane, so give `path`".to_string(),
                )
            })?,
        };
        if !path.is_file() {
            return Err(ToolError::Message(format!(
                "no such document: {}",
                describe_path(ctx, &path)
            )));
        }
        let doc = jynuu_office::document::read(&path).map_err(ToolError::Message)?;
        let display = describe_path(ctx, &path);
        let view = document_view(&doc);
        Ok(ToolOutput::text(
            format!(
                "Read {display}: {} block(s), {} word(s)",
                doc.blocks.len(),
                doc.word_count()
            ),
            view,
        ))
    }
}

pub struct ReadWorkbook;

#[async_trait]
impl Tool for ReadWorkbook {
    fn name(&self) -> &'static str {
        "read_workbook"
    }

    fn description(&self) -> &'static str {
        "Read a workbook (.xlsx) back as structure: every sheet with its column headers and \
         formats, its rows cell by cell, formulas as they are stored, and whether it has a total \
         row, a frozen header, a filter or banded rows. A chart, a merged range and parts this \
         tool does not model (pivots, pictures) are reported as present, because they stay in the \
         file. Use it before edit_workbook to see what the file actually holds."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "The .xlsx to read"}
            },
            "required": ["path"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Office
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let raw = required(&args, "path", self.name())?;
        let path = sandbox::resolve_workspace(&ctx.workspace, &raw)?;
        if !path.is_file() {
            return Err(ToolError::Message(format!("no such file: {raw}")));
        }
        let book = jynuu_office::workbook_read::read(&path).map_err(ToolError::Message)?;
        let display = describe_path(ctx, &path);
        let rows: usize = book.sheets.iter().map(|sheet| sheet.rows.len()).sum();
        Ok(ToolOutput::text(
            format!(
                "Read {display}: {} sheet(s), {rows} row(s)",
                book.sheets.len()
            ),
            workbook_view(&book),
        ))
    }
}

// ---------------------------------------------------------------------------
// revise_document
// ---------------------------------------------------------------------------

pub struct ReviseDocument;

/// One section's replacement content. `blocks` is the full block vocabulary;
/// `paragraphs` and `bullets` are the two shortcuts a model reaches for.
fn blocks_from(map: &serde_json::Map<String, Value>) -> std::result::Result<Vec<Block>, ToolError> {
    let mut blocks = Vec::new();
    if let Some(list) = map.get("blocks").or_else(|| map.get("content")) {
        let doc = jynuu_office::document::parse(&json!({"title": "section", "blocks": list}))
            .map_err(ToolError::Message)?;
        blocks.extend(doc.blocks);
    }
    if let Some(paragraphs) = map.get("paragraphs") {
        let payload = match paragraphs {
            Value::Array(items) => Value::Array(
                items
                    .iter()
                    .map(|item| json!({"kind": "paragraph", "text": item}))
                    .collect(),
            ),
            other => json!([{"kind": "paragraph", "text": other}]),
        };
        let doc = jynuu_office::document::parse(&json!({"title": "section", "blocks": payload}))
            .map_err(ToolError::Message)?;
        blocks.extend(doc.blocks);
    }
    if let Some(bullets) = map.get("bullets").or_else(|| map.get("items")) {
        let doc = jynuu_office::document::parse(&json!({
            "title": "section",
            "blocks": [{"kind": "bullets", "items": bullets}]
        }))
        .map_err(ToolError::Message)?;
        blocks.extend(doc.blocks);
    }
    Ok(blocks)
}

fn apply_section(
    doc: &mut jynuu_office::document::Doc,
    raw: &Value,
) -> std::result::Result<String, ToolError> {
    let map = raw
        .as_object()
        .ok_or_else(|| ToolError::Message("each section must be an object".to_string()))?;
    let heading = map
        .get("heading")
        .or_else(|| map.get("section"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or_else(|| {
            ToolError::Message(
                "each section needs a non-empty `heading`: the heading is how the section is found"
                    .to_string(),
            )
        })?;
    // A table is addressed by its caption. It has no heading of its own, and
    // the caption is the name a reader gives it, so it is the name to use.
    if let Some(index) = doc
        .blocks
        .iter()
        .position(|block| block.kind == Kind::Table && block.caption.eq_ignore_ascii_case(heading))
    {
        let action = map
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("replace")
            .trim()
            .to_ascii_lowercase();
        return match action.as_str() {
            "remove" | "delete" => {
                doc.blocks.remove(index);
                Ok(format!("removed the table \"{heading}\""))
            }
            "append" | "add" | "append_rows" | "add_rows" => {
                let columns = doc.blocks[index].headers.len().max(1);
                let rows = map
                    .get("rows")
                    .or_else(|| map.get("blocks"))
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                let mut added = 0usize;
                for row in rows {
                    let mut cells: Vec<String> = match row {
                        Value::Array(values) => values
                            .iter()
                            .map(|value| match value {
                                Value::String(text) => text.clone(),
                                Value::Null => String::new(),
                                other => other.to_string(),
                            })
                            .collect(),
                        other => vec![match other {
                            Value::String(text) => text,
                            _ => other.to_string(),
                        }],
                    };
                    cells.resize(columns, String::new());
                    if let Some(block) = doc.blocks.get_mut(index) {
                        block.rows.push(cells);
                    }
                    added += 1;
                }
                Ok(format!("added {added} row(s) to the table \"{heading}\""))
            }
            _ => {
                let replacement = blocks_from(map)?;
                let count = replacement.len();
                doc.blocks.splice(index..index + 1, replacement);
                Ok(format!("replaced the table \"{heading}\" with {count} block(s)"))
            }
        };
    }

    let Some(index) = doc.blocks.iter().position(|block| {
        block.kind == Kind::Heading && block.text.eq_ignore_ascii_case(heading)
    }) else {
        let headings: Vec<&str> = doc
            .blocks
            .iter()
            .filter(|block| block.kind == Kind::Heading)
            .map(|block| block.text.as_str())
            .collect();
        let mut list = if headings.is_empty() {
            "none".to_string()
        } else {
            headings.join("; ")
        };
        let captions: Vec<&str> = doc
            .blocks
            .iter()
            .filter(|block| block.kind == Kind::Table && !block.caption.is_empty())
            .map(|block| block.caption.as_str())
            .collect();
        if !captions.is_empty() {
            list.push_str(&format!(". Its table captions are: {}", captions.join("; ")));
        }
        return Err(ToolError::Message(format!(
            "revise_document found no section headed \"{heading}\". This document's headings are: {list}"
        )));
    };
    let level = doc.blocks[index].level;
    let end = doc.blocks[index + 1..]
        .iter()
        .position(|block| block.kind == Kind::Heading && block.level <= level)
        .map(|offset| index + 1 + offset)
        .unwrap_or(doc.blocks.len());
    let action = map
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("replace")
        .trim()
        .to_ascii_lowercase();
    let replacement = blocks_from(map)?;
    match action.as_str() {
        "remove" | "delete" => {
            let body = end - index - 1;
            doc.blocks.drain(index..end);
            Ok(format!("removed \"{heading}\" and its {body} block(s)"))
        }
        "append" | "add" => {
            let count = replacement.len();
            doc.blocks.splice(end..end, replacement);
            Ok(format!("added {count} block(s) to the end of \"{heading}\""))
        }
        _ => {
            let count = replacement.len();
            doc.blocks.splice(index + 1..end, replacement);
            Ok(format!("replaced the body of \"{heading}\" with {count} block(s)"))
        }
    }
}

#[async_trait]
impl Tool for ReviseDocument {
    fn name(&self) -> &'static str {
        "revise_document"
    }

    fn description(&self) -> &'static str {
        "Change a Word document (.docx) the user already has, in place. Use this instead of \
         create_document when the file exists: rewriting it from scratch throws away everything \
         the model did not think to repeat. Give the 'path' and 'sections': each section names a \
         'heading' that already exists in the document, an 'action' (replace, append or remove) \
         and the new 'blocks', 'paragraphs' or 'bullets' for it. A section may also name a table \
         by its caption, with 'action' append_rows to add rows. 'append' adds blocks to the end \
         of the whole document, and 'title' renames it. For one sentence, give 'text': {find, \
         replace} instead of sections - that edits the words in place and leaves everything else \
         (pictures, tables, fields) exactly as it is, and it refuses a phrase that appears twice \
         rather than guessing which one was meant. A heading that is not in the document is \
         refused with the headings it does have, so check the error rather than guessing twice."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "The existing .docx to change"},
                "title": {"type": "string", "description": "A new title for the document"},
                "sections": {
                    "type": "array",
                    "description": "Heading-addressed changes, applied in order",
                    "items": {
                        "type": "object",
                        "properties": {
                            "heading": {"type": "string", "description": "The exact heading to change"},
                            "action": {"type": "string", "description": "replace (default), append or remove"},
                            "blocks": {"type": "array", "items": {"type": "object"}},
                            "paragraphs": {"type": "array", "items": {"type": "string"}},
                            "bullets": {"type": "array", "items": {"type": "string"}}
                        },
                        "required": ["heading"]
                    }
                },
                "append": {
                    "type": "array",
                    "description": "Blocks added to the end of the document",
                    "items": {"type": "object"}
                },
                "text": {
                    "type": "object",
                    "description": "Replace one phrase in place: {find, replace}. Everything the phrase does not touch is left alone.",
                    "properties": {
                        "find": {"type": "string", "description": "The exact words to replace; they must appear exactly once"},
                        "replace": {"type": "string"}
                    },
                    "required": ["find", "replace"]
                }
            },
            "required": ["path"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Office
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let raw = required(&args, "path", self.name())?;
        let source = sandbox::resolve_workspace(&ctx.workspace, &raw)?;
        if !source.is_file() {
            return Err(ToolError::Message(format!(
                "no such document: {raw}. Use create_document to write a new one."
            )));
        }
        let display = describe_path(ctx, &source);
        let mut changes = Vec::new();
        // A phrase replacement edits the runs where they sit: nothing else in
        // the file is rewritten, so pictures and fields survive it.
        if let Some(text) = args.get("text") {
            let map = text.as_object().ok_or_else(|| {
                ToolError::Message(
                    "`text` must be an object with `find` and `replace`".to_string(),
                )
            })?;
            let find = map.get("find").and_then(Value::as_str).unwrap_or_default();
            let replace = map.get("replace").and_then(Value::as_str).unwrap_or_default();
            changes.push(
                jynuu_office::docx_edit::replace_text(&source, find, replace)
                    .map_err(ToolError::Message)?,
            );
        }
        let mut doc = jynuu_office::document::read(&source).map_err(ToolError::Message)?;
        let mut model_changed = false;
        if let Some(sections) = args.get("sections") {
            let list = sections.as_array().ok_or_else(|| {
                ToolError::Message("sections must be a list of section objects".to_string())
            })?;
            for section in list {
                changes.push(apply_section(&mut doc, section)?);
                model_changed = true;
            }
        }
        if let Some(append) = args.get("append") {
            let payload = json!({"title": "append", "blocks": append});
            let extra = jynuu_office::document::parse(&payload).map_err(ToolError::Message)?;
            let count = extra.blocks.len();
            doc.blocks.extend(extra.blocks);
            changes.push(format!("added {count} block(s) to the end"));
            model_changed = true;
        }
        if changes.is_empty() {
            return Err(ToolError::Message(
                "revise_document needs a section, an append list or a phrase to replace - nothing was changed"
                    .to_string(),
            ));
        }
        if let Some(title) = arg_str(&args, "title") {
            doc.title = title;
            model_changed = true;
        }
        if !model_changed {
            return Ok(ToolOutput::text(
                format!("Revised {display}: {}", changes.join("; ")),
                doc.outline_text(),
            ));
        }
        if doc.blocks.is_empty() {
            return Err(ToolError::Message(
                "those changes would leave the document empty, so nothing was written".to_string(),
            ));
        }
        resolve_images(ctx, &mut doc)?;
        let path = target(ctx, &raw, ".docx")?;
        let bytes = jynuu_office::document::write(&doc, &path).map_err(ToolError::Message)?;
        let display = describe_path(ctx, &path);
        Ok(ToolOutput::text(
            format!(
                "Revised {display}: {} words, {} blocks, {} KB; {}",
                doc.word_count(),
                doc.blocks.len(),
                (bytes + 512) / 1024,
                changes.join("; ")
            ),
            doc.outline_text(),
        ))
    }
}

// ---------------------------------------------------------------------------
// revise_presentation
// ---------------------------------------------------------------------------

/// A slide is addressed by its number (1 is the first) or its title.
fn slide_index(
    deck: &jynuu_office::deck::Deck,
    target: &Value,
) -> std::result::Result<usize, ToolError> {
    if let Some(number) = target.as_u64() {
        let index = number as usize;
        if index >= 1 && index <= deck.slides.len() {
            return Ok(index - 1);
        }
        return Err(ToolError::Message(format!(
            "there is no slide {number}: this deck has {} slide(s)",
            deck.slides.len()
        )));
    }
    let wanted = target.as_str().unwrap_or_default().trim();
    if let Some(index) = deck
        .slides
        .iter()
        .position(|slide| slide.title.eq_ignore_ascii_case(wanted))
    {
        return Ok(index);
    }
    let titles: Vec<String> = deck
        .slides
        .iter()
        .enumerate()
        .map(|(index, slide)| {
            format!(
                "{}: {}",
                index + 1,
                if slide.title.is_empty() {
                    "(no title)"
                } else {
                    slide.title.as_str()
                }
            )
        })
        .collect();
    Err(ToolError::Message(format!(
        "revise_presentation found no slide titled \"{wanted}\". The slides are: {}",
        titles.join("; ")
    )))
}

pub struct RevisePresentation;

#[async_trait]
impl Tool for RevisePresentation {
    fn name(&self) -> &'static str {
        "revise_presentation"
    }

    fn description(&self) -> &'static str {
        "Change a PowerPoint deck (.pptx) the user already has, in place. Use this instead of \
         create_presentation when the file exists: the slides that are already right stay as they \
         are. Give 'path' and 'slides': each entry names the slide by 'slide' (1 is the first) or \
         'title', with an 'action' - replace (default), delete, move (with 'to'), insert_before or \
         insert_after - and for a new or replacement slide the same fields create_presentation \
         takes ('layout', 'title', 'kicker', 'subtitle', 'bullets', 'columns', 'metrics', \
         'steps', 'quote', 'attribution', 'notes'). 'append' adds slides at the end, 'title' \
         renames the deck and 'theme' (slate, sand, plum, ink) recolours it. A slide that is not \
         there is refused with the list it does have."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "The existing .pptx to change"},
                "title": {"type": "string", "description": "A new title for the deck"},
                "theme": {"type": "string", "description": "slate, sand, plum or ink"},
                "slides": {
                    "type": "array",
                    "description": "Slide edits, applied in order",
                    "items": {
                        "type": "object",
                        "properties": {
                            "slide": {"description": "A slide number (1 is the first) or its title"},
                            "title": {"type": "string"},
                            "action": {"type": "string", "description": "replace (default), delete, move, insert_before or insert_after"},
                            "to": {"type": "integer", "description": "Where a moved slide goes, 1 is the first"},
                            "layout": {"type": "string", "description": "title, section, bullets, columns, stats, steps, quote or closing"},
                            "kicker": {"type": "string"},
                            "subtitle": {"type": "string"},
                            "bullets": {"type": "array", "items": {"type": "string"}},
                            "columns": {"type": "array", "items": {"type": "object"}},
                            "metrics": {"type": "array", "items": {"type": "object"}},
                            "steps": {"type": "array", "items": {"type": "object"}},
                            "quote": {"type": "string"},
                            "attribution": {"type": "string"},
                            "notes": {"type": "string"}
                        }
                    }
                },
                "append": {
                    "type": "array",
                    "description": "Slides added at the end",
                    "items": {"type": "object"}
                }
            },
            "required": ["path"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Office
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let raw = required(&args, "path", self.name())?;
        let source = sandbox::resolve_workspace(&ctx.workspace, &raw)?;
        if !source.is_file() {
            return Err(ToolError::Message(format!(
                "no such presentation: {raw}. Use create_presentation to write a new one."
            )));
        }
        let mut deck = jynuu_office::deck_read::read(&source).map_err(ToolError::Message)?;
        let mut changes = Vec::new();

        if let Some(title) = arg_str(&args, "title") {
            deck.title = title.clone();
            if deck.slides.first().is_some_and(|slide| {
                slide.layout == Some(jynuu_office::deck::Layout::Title)
            }) {
                deck.slides[0].title = title;
            }
            changes.push("renamed the deck".to_string());
        }
        if let Some(theme) = arg_str(&args, "theme") {
            deck.palette = jynuu_office::deck::palette_for(&theme);
            deck.theme = theme.clone();
            changes.push(format!("recoloured it with the {theme} theme"));
        }

        if let Some(list) = args.get("slides") {
            let list = list.as_array().ok_or_else(|| {
                ToolError::Message("slides must be a list of slide edits".to_string())
            })?;
            for item in list {
                let map = item.as_object().ok_or_else(|| {
                    ToolError::Message("each slide edit must be an object".to_string())
                })?;
                let action = map
                    .get("action")
                    .and_then(Value::as_str)
                    .unwrap_or("replace")
                    .trim()
                    .to_ascii_lowercase();
                let target = map
                    .get("slide")
                    .or_else(|| map.get("index"))
                    .or_else(|| map.get("match"))
                    .cloned()
                    .unwrap_or(Value::Null);
                match action.as_str() {
                    "delete" | "remove" => {
                        if target.is_null() {
                            return Err(ToolError::Message(
                                "deleting a slide needs its `slide` number or title".to_string(),
                            ));
                        }
                        let index = slide_index(&deck, &target)?;
                        let gone = deck.slides.remove(index);
                        changes.push(format!("deleted slide {} \"{}\"", index + 1, gone.title));
                    }
                    "move" => {
                        if target.is_null() {
                            return Err(ToolError::Message(
                                "moving a slide needs its `slide` number or title".to_string(),
                            ));
                        }
                        let index = slide_index(&deck, &target)?;
                        let to = map.get("to").and_then(Value::as_u64).ok_or_else(|| {
                            ToolError::Message(
                                "moving a slide needs `to`, the place it goes (1 is the first)"
                                    .to_string(),
                            )
                        })? as usize;
                        if to < 1 || to > deck.slides.len() {
                            return Err(ToolError::Message(format!(
                                "there is no place {to}: this deck has {} slide(s)",
                                deck.slides.len()
                            )));
                        }
                        let slide = deck.slides.remove(index);
                        deck.slides.insert(to - 1, slide);
                        changes.push(format!("moved slide {} to {to}", index + 1));
                    }
                    "insert_before" | "insert_after" | "append" => {
                        let slide = jynuu_office::deck::slide_spec(item)
                            .map_err(ToolError::Message)?;
                        let at = if action == "insert_after" {
                            slide_index(&deck, &target)? + 1
                        } else if action == "insert_before" {
                            slide_index(&deck, &target)?
                        } else {
                            deck.slides.len()
                        };
                        deck.slides.insert(at.min(deck.slides.len()), slide);
                        changes.push(format!("added a slide at {}", at + 1));
                    }
                    _ => {
                        if target.is_null() {
                            return Err(ToolError::Message(
                                "replacing a slide needs its `slide` number or title".to_string(),
                            ));
                        }
                        let index = slide_index(&deck, &target)?;
                        let mut slide = jynuu_office::deck::slide_spec(item)
                            .map_err(ToolError::Message)?;
                        // A replacement changes what it names and leaves the
                        // rest of the slide alone: "change the bullets" must
                        // not wipe the title or the speaker notes.
                        let previous = &deck.slides[index];
                        let given = |key: &str| map.contains_key(key);
                        if slide.layout.is_none() {
                            slide.layout = previous.layout;
                        }
                        if !given("title") && slide.title.is_empty() {
                            slide.title = previous.title.clone();
                        }
                        if !given("kicker") {
                            slide.kicker = previous.kicker.clone();
                        }
                        if !given("subtitle") {
                            slide.subtitle = previous.subtitle.clone();
                        }
                        if !given("notes") {
                            slide.notes = previous.notes.clone();
                        }
                        if !given("quote") {
                            slide.quote = previous.quote.clone();
                        }
                        if !given("attribution") {
                            slide.attribution = previous.attribution.clone();
                        }
                        if !given("bullets") && !given("items") {
                            slide.bullets = previous.bullets.clone();
                        }
                        if !given("columns") {
                            slide.columns = previous.columns.clone();
                        }
                        if !given("metrics") {
                            slide.metrics = previous.metrics.clone();
                        }
                        if !given("steps") {
                            slide.steps = previous.steps.clone();
                        }
                        deck.slides[index] = slide;
                        changes.push(format!("replaced slide {}", index + 1));
                    }
                }
            }
        }

        if let Some(list) = args.get("append").and_then(Value::as_array) {
            for item in list {
                let slide = jynuu_office::deck::slide_spec(item).map_err(ToolError::Message)?;
                deck.slides.push(slide);
                changes.push(format!("added a slide at {}", deck.slides.len()));
            }
        }

        if changes.is_empty() {
            return Err(ToolError::Message(
                "revise_presentation needs a slide edit, a slide to append, a title or a theme - nothing was changed"
                    .to_string(),
            ));
        }
        if deck.slides.is_empty() {
            return Err(ToolError::Message(
                "those changes would leave the deck with no slides, so nothing was written"
                    .to_string(),
            ));
        }

        let path = target(ctx, &raw, ".pptx")?;
        let written = jynuu_office::deck::write(&deck, &path).map_err(ToolError::Message)?;
        let display = describe_path(ctx, &path);
        Ok(ToolOutput::text(
            format!(
                "Revised {display}: {} slide(s), {} KB; {}",
                written.slides,
                (written.bytes + 512) / 1024,
                changes.join("; ")
            ),
            written.outline.join("\n"),
        ))
    }
}

// ---------------------------------------------------------------------------
// edit_workbook
// ---------------------------------------------------------------------------

pub struct EditWorkbook;

/// `B7` -> (column index, 1-based row).
fn cell_reference(raw: &str) -> std::result::Result<(usize, usize), ToolError> {
    let text = raw.trim().trim_start_matches('$');
    let split = text
        .find(|ch: char| ch.is_ascii_digit())
        .ok_or_else(|| ToolError::Message(format!("\"{raw}\" is not a cell reference like B7")))?;
    let (letters, digits) = text.split_at(split);
    if letters.is_empty() || !letters.chars().all(|ch| ch.is_ascii_alphabetic()) {
        return Err(ToolError::Message(format!(
            "\"{raw}\" is not a cell reference like B7"
        )));
    }
    let mut column = 0usize;
    for ch in letters.chars() {
        column = column * 26 + (ch.to_ascii_uppercase() as u8 - b'A' + 1) as usize;
    }
    let row: usize = digits.parse().map_err(|_| {
        ToolError::Message(format!("\"{raw}\" is not a cell reference like B7"))
    })?;
    if row < 1 {
        return Err(ToolError::Message(format!(
            "\"{raw}\" is not a cell reference like B7"
        )));
    }
    Ok((column - 1, row))
}

fn row_from_values(sheet: &jynuu_office::workbook::Sheet, raw: &Value) -> Row {
    let mut cells = Vec::with_capacity(sheet.columns.len());
    for (index, column) in sheet.columns.iter().enumerate() {
        let value = match raw {
            Value::Array(values) => values.get(index).unwrap_or(&Value::Null),
            Value::Object(map) => map
                .get(&column.header)
                .or_else(|| {
                    map.iter()
                        .find(|(key, _)| key.eq_ignore_ascii_case(&column.header))
                        .map(|(_, value)| value)
                })
                .unwrap_or(&Value::Null),
            other => other,
        };
        cells.push(Cell {
            value: jynuu_office::workbook::coerce(value, column.fmt),
            formula: String::new(),
        });
    }
    Row { cells, kind: RowKind::Data }
}

#[async_trait]
impl Tool for EditWorkbook {
    fn name(&self) -> &'static str {
        "edit_workbook"
    }

    fn description(&self) -> &'static str {
        "Change an Excel workbook (.xlsx) the user already has, in place. Use this instead of \
         create_spreadsheet when the file exists: the other sheets, formulas and totals are kept. \
         Give the 'path' and 'edits': each edit names a 'cell' like B7 with a 'value' or a \
         'formula' (without the equals sign). 'append_rows' adds rows at the end, each an array \
         matching the columns or an object keyed by header. 'sheet' picks a sheet by name (the \
         first sheet is the default); 'note' and 'total' set that sheet's note and total row, and \
         'banded' turns its banding on or off. A chart, a pivot table, a picture or a merged range \
         the file already has is kept as it is: only the cells and settings named in the edit \
         change."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "The existing .xlsx to change"},
                "sheet": {"type": "string", "description": "Sheet name; the first sheet by default"},
                "edits": {
                    "type": "array",
                    "description": "Cell edits",
                    "items": {
                        "type": "object",
                        "properties": {
                            "cell": {"type": "string", "description": "A reference like B7"},
                            "value": {"description": "The new value"},
                            "formula": {"type": "string", "description": "A formula without the leading ="}
                        },
                        "required": ["cell"]
                    }
                },
                "append_rows": {
                    "type": "array",
                    "description": "Rows added at the end of the sheet",
                    "items": {"type": "object"}
                },
                "note": {"type": "string"},
                "total": {"type": "boolean"},
                "banded": {"type": "boolean"}
            },
            "required": ["path"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Office
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let raw = required(&args, "path", self.name())?;
        let source = sandbox::resolve_workspace(&ctx.workspace, &raw)?;
        if !source.is_file() {
            return Err(ToolError::Message(format!(
                "no such workbook: {raw}. Use create_spreadsheet to write a new one."
            )));
        }
        let mut book = jynuu_office::workbook::read(&source).map_err(ToolError::Message)?;
        let index = match arg_str(&args, "sheet") {
            Some(name) => book
                .sheets
                .iter()
                .position(|sheet| sheet.name.eq_ignore_ascii_case(&name))
                .ok_or_else(|| {
                    let sheets: Vec<&str> =
                        book.sheets.iter().map(|sheet| sheet.name.as_str()).collect();
                    ToolError::Message(format!(
                        "edit_workbook found no sheet called \"{name}\". This workbook has: {}",
                        sheets.join("; ")
                    ))
                })?,
            None => 0,
        };

        let edits = args.get("edits").and_then(Value::as_array).cloned().unwrap_or_default();
        let appended = args
            .get("append_rows")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let mut summary = Vec::new();
        {
            let sheet = &mut book.sheets[index];
            for edit in &edits {
                let map = edit.as_object().ok_or_else(|| {
                    ToolError::Message("each edit must be an object with a cell".to_string())
                })?;
                let reference = map
                    .get("cell")
                    .or_else(|| map.get("ref"))
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ToolError::Message("each edit needs a `cell` like B7".to_string())
                    })?;
                let (column, row) = cell_reference(reference)?;
                if row == 1 {
                    return Err(ToolError::Message(
                        "row 1 is the header row: change a column header by editing the sheet, not a cell"
                            .to_string(),
                    ));
                }
                if column >= sheet.columns.len() {
                    return Err(ToolError::Message(format!(
                        "{} points past the sheet's {} column(s)",
                        reference.trim(),
                        sheet.columns.len()
                    )));
                }
                while sheet.rows.len() < row - 1 {
                    sheet.rows.push(Row {
                        cells: sheet.columns.iter().map(|_| Cell::empty()).collect(),
                        kind: RowKind::Data,
                    });
                }
                let fmt = sheet.columns[column].fmt;
                let cell = match map.get("formula").and_then(Value::as_str) {
                    Some(formula) if !formula.trim().is_empty() => Cell {
                        value: CellValue::Empty,
                        formula: formula.trim().trim_start_matches('=').to_string(),
                    },
                    _ => Cell {
                        value: jynuu_office::workbook::coerce(
                            map.get("value").unwrap_or(&Value::Null),
                            fmt,
                        ),
                        formula: String::new(),
                    },
                };
                sheet.rows[row - 2].cells[column] = cell;
            }
            for value in &appended {
                let row = row_from_values(sheet, value);
                sheet.rows.push(row);
            }
            if let Some(note) = arg_str(&args, "note") {
                sheet.note = note;
            }
            if let Some(total) = args.get("total").and_then(Value::as_bool) {
                sheet.total = total;
            }
            if let Some(banded) = args.get("banded").and_then(Value::as_bool) {
                sheet.banded = banded;
            }
            summary.push(format!(
                "{}: {} edit(s), {} row(s) added, {} row(s) now",
                sheet.name,
                edits.len(),
                appended.len(),
                sheet.rows.len()
            ));
        }
        let path = target(ctx, &raw, ".xlsx")?;
        let written = jynuu_office::workbook::write(&book, &path).map_err(ToolError::Message)?;
        let display = describe_path(ctx, &path);
        Ok(ToolOutput::text(
            format!(
                "Revised {display}: {} sheet(s), {} rows, {} KB; {}",
                written.sheets.len(),
                written.rows,
                (written.bytes + 512) / 1024,
                summary.join("; ")
            ),
            written.outline.join("\n"),
        ))
    }
}

// ---------------------------------------------------------------------------
// save_style_guide
// ---------------------------------------------------------------------------

const STYLE_FILE: &str = ".jynuu/style.json";

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StyleGuide {
    /// The symbol money columns are shown with.
    #[serde(default = "default_currency")]
    pub currency: String,
    /// Whether data rows alternate their fill.
    #[serde(default = "default_banded")]
    pub banded: bool,
}

fn default_currency() -> String {
    "£".to_string()
}

fn default_banded() -> bool {
    true
}

impl Default for StyleGuide {
    fn default() -> Self {
        Self { currency: default_currency(), banded: default_banded() }
    }
}

/// The workspace's saved look, or the shipped one. A malformed file is the
/// shipped look rather than an error: a style is a preference, not a document.
fn load_style(workspace: &Path) -> StyleGuide {
    std::fs::read_to_string(workspace.join(STYLE_FILE))
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default()
}

/// Fill the house style into the parts of a workbook spec the model left open.
fn with_style(args: Value, style: &StyleGuide) -> Value {
    let Value::Object(mut map) = args else {
        return args;
    };
    if !map.contains_key("currency") {
        map.insert("currency".into(), Value::String(style.currency.clone()));
    }
    if let Some(Value::Array(sheets)) = map.get_mut("sheets") {
        for sheet in sheets.iter_mut() {
            if let Value::Object(sheet) = sheet {
                if !sheet.contains_key("banded") {
                    sheet.insert("banded".into(), Value::Bool(style.banded));
                }
            }
        }
    }
    Value::Object(map)
}

pub struct SaveStyleGuide;

#[async_trait]
impl Tool for SaveStyleGuide {
    fn name(&self) -> &'static str {
        "save_style_guide"
    }

    fn description(&self) -> &'static str {
        "Save this workspace's workbook look - the currency symbol and whether rows are banded - \
         so every later create_spreadsheet uses it without being told again. Give 'path' to copy \
         the look from a workbook the user already likes, and/or 'currency' and 'banded' to set it \
         directly. It writes .jynuu/style.json, not a document."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "A workbook to copy the look from"},
                "currency": {"type": "string", "description": "The symbol money columns are shown with"},
                "banded": {"type": "boolean", "description": "Whether data rows alternate their fill"}
            }
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Office
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let source = arg_str(&args, "path");
        if source.is_none() && !args.is_object() {
            return Err(ToolError::Message(
                "save_style_guide needs a workbook path, a currency or a banded setting".to_string(),
            ));
        }
        let mut style = StyleGuide::default();
        if let Some(raw) = &source {
            let path = sandbox::resolve_workspace(&ctx.workspace, raw)?;
            if !path.is_file() {
                return Err(ToolError::Message(format!("no such workbook: {raw}")));
            }
            let book = jynuu_office::workbook::read(&path).map_err(ToolError::Message)?;
            style.currency = book.currency;
            style.banded = book.sheets.first().map(|sheet| sheet.banded).unwrap_or(true);
        }
        if let Some(currency) = arg_str(&args, "currency") {
            style.currency = currency;
        }
        if let Some(banded) = args.get("banded").and_then(Value::as_bool) {
            style.banded = banded;
        }
        let file = ctx.workspace.join(STYLE_FILE);
        if let Some(parent) = file.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|error| ToolError::Message(format!("could not create folder: {error}")))?;
        }
        let text = serde_json::to_string_pretty(&style)
            .map_err(|error| ToolError::Message(format!("could not write the style: {error}")))?;
        std::fs::write(&file, text)
            .map_err(|error| ToolError::Message(format!("could not write the style: {error}")))?;
        Ok(ToolOutput::text(
            format!(
                "Saved the house style to {STYLE_FILE}: money shown as {}, rows {}.",
                style.currency,
                if style.banded { "banded" } else { "plain" }
            ),
            String::new(),
        ))
    }
}

pub fn tools() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(CreatePresentation),
        Box::new(CreateDocument),
        Box::new(ReadDocument),
        Box::new(ReadWorkbook),
        Box::new(ReviseDocument),
        Box::new(RevisePresentation),
        Box::new(CreateSpreadsheet),
        Box::new(EditWorkbook),
        Box::new(SaveStyleGuide),
        Box::new(ExportPdf),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use jynuu_core::config::ReasoningEffort;
    use tokio_util::sync::CancellationToken;

    fn context() -> (ToolContext, std::path::PathBuf) {
        let root = std::env::temp_dir().join(format!("jynuu-office-tool-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        (
            ToolContext {
                workspace: root.clone(),
                handed_over: Vec::new(),
                focused_document: None,
                model: None,
                reasoning_effort: ReasoningEffort::default(),
                background: crate::background::BackgroundCommands::new(),
                session_id: None,
                cancel: CancellationToken::new(),
                transport: None,
            },
            root,
        )
    }

    fn block() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
    }

    #[test]
    fn a_deck_tool_writes_a_package_a_viewer_accepts() {
        let (ctx, root) = context();
        block().block_on(async {
            let output = CreatePresentation
                .execute(
                    &ctx,
                    json!({
                        "path": "deck",
                        "title": "Ship it",
                        "slides": [{"layout": "bullets", "title": "We shipped", "bullets": ["Fast"]}]
                    }),
                )
                .await
                .unwrap();
            assert!(output.summary.contains("deck.pptx"), "the extension is added");
        });
        assert!(jynuu_office::problems(&root.join("deck.pptx")).is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_document_tool_reports_the_word_count() {
        let (ctx, root) = context();
        block().block_on(async {
            let output = CreateDocument
                .execute(
                    &ctx,
                    json!({"path": "memo.docx", "title": "Memo", "blocks": [{"kind": "paragraph", "text": "Three words here"}]}),
                )
                .await
                .unwrap();
            assert!(output.summary.contains("Wrote memo.docx"));
            assert!(output.summary.contains("words"));
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_workbook_tool_writes_a_package_a_viewer_accepts() {
        let (ctx, root) = context();
        block().block_on(async {
            CreateSpreadsheet
                .execute(
                    &ctx,
                    json!({"path": "book.xlsx", "sheets": [{"name": "Sheet 1", "columns": ["Item", "Amount"], "rows": [["Hosting", 12]], "total": true}]}),
                )
                .await
                .unwrap();
        });
        assert!(jynuu_office::problems(&root.join("book.xlsx")).is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_revision_changes_one_section_and_keeps_the_others() {
        let (ctx, root) = context();
        block().block_on(async {
            CreateDocument
                .execute(
                    &ctx,
                    json!({
                        "path": "plan.docx",
                        "title": "Plan",
                        "blocks": [
                            {"kind": "heading", "level": 1, "text": "Scope"},
                            {"kind": "paragraph", "text": "Old scope."},
                            {"kind": "heading", "level": 1, "text": "Cost"},
                            {"kind": "paragraph", "text": "Twelve pounds."}
                        ]
                    }),
                )
                .await
                .unwrap();
            let output = ReviseDocument
                .execute(
                    &ctx,
                    json!({"path": "plan.docx", "sections": [{"heading": "Scope", "paragraphs": ["New scope."]}]}),
                )
                .await
                .unwrap();
            assert!(output.summary.contains("replaced the body"));
        });
        let doc = jynuu_office::document::read(&root.join("plan.docx")).unwrap();
        let texts: Vec<&str> = doc.blocks.iter().map(|block| block.text.as_str()).collect();
        assert!(texts.contains(&"New scope."));
        assert!(!texts.contains(&"Old scope."));
        assert!(texts.contains(&"Twelve pounds."), "the other section is untouched");
        assert!(jynuu_office::problems(&root.join("plan.docx")).is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_edit_keeps_the_workbook_banded() {
        let (ctx, root) = context();
        block().block_on(async {
            CreateSpreadsheet
                .execute(
                    &ctx,
                    json!({"path": "rows.xlsx", "sheets": [{"name": "Rows", "columns": ["Item", "Amount"], "rows": [["One", 1], ["Two", 2], ["Three", 3]], "banded": true}]}),
                )
                .await
                .unwrap();
            EditWorkbook
                .execute(
                    &ctx,
                    json!({"path": "rows.xlsx", "edits": [{"cell": "B4", "value": 40}]}),
                )
                .await
                .unwrap();
        });
        let book = jynuu_office::workbook::read(&root.join("rows.xlsx")).unwrap();
        assert!(book.sheets[0].banded, "banding survives an edit");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_revision_reads_a_callout_back_instead_of_refusing_it() {
        let (ctx, root) = context();
        block().block_on(async {
            CreateDocument
                .execute(
                    &ctx,
                    json!({"path": "note.docx", "title": "Note", "blocks": [
                        {"kind": "heading", "level": 1, "text": "Summary"},
                        {"kind": "paragraph", "text": "The room is not booked."},
                        {"kind": "heading", "level": 1, "text": "Logistics"},
                        {"kind": "callout", "text": "Book the room by Friday."}
                    ]}),
                )
                .await
                .unwrap();
            let output = ReviseDocument
                .execute(
                    &ctx,
                    json!({"path": "note.docx", "sections": [{"heading": "Summary", "paragraphs": ["The room is booked."]}]}),
                )
                .await
                .unwrap();
            assert!(output.summary.contains("replaced the body"), "{}", output.summary);
        });
        let doc = jynuu_office::document::read(&root.join("note.docx")).unwrap();
        assert!(
            doc.blocks.iter().any(|block| {
                block.kind == jynuu_office::document::Kind::Callout
                    && block.text == "Book the room by Friday."
            }),
            "a callout survives a rewrite: {:?}",
            doc.blocks
                .iter()
                .map(|block| format!("{:?}:{}", block.kind, block.text))
                .collect::<Vec<_>>()
        );
        assert!(jynuu_office::problems(&root.join("note.docx")).is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_revision_carries_a_table_through_a_rewrite() {
        let (ctx, root) = context();
        block().block_on(async {
            CreateDocument
                .execute(
                    &ctx,
                    json!({"path": "table.docx", "title": "Table", "blocks": [
                        {"kind": "heading", "level": 1, "text": "Numbers"},
                        {"kind": "table", "headers": ["Item", "Cost"], "rows": [["Desk", "90"]], "caption": "Costs"},
                        {"kind": "heading", "level": 1, "text": "Notes"},
                        {"kind": "paragraph", "text": "First draft."}
                    ]}),
                )
                .await
                .unwrap();
            let output = ReviseDocument
                .execute(
                    &ctx,
                    json!({"path": "table.docx", "sections": [{"heading": "Notes", "paragraphs": ["The costs are above."]}]}),
                )
                .await
                .unwrap();
            assert!(output.summary.contains("replaced the body"), "{}", output.summary);
        });
        let doc = jynuu_office::document::read(&root.join("table.docx")).unwrap();
        let table = doc
            .blocks
            .iter()
            .find(|block| block.kind == jynuu_office::document::Kind::Table)
            .expect("the table survives a rewrite instead of being dropped");
        assert_eq!(table.headers, vec!["Item".to_string(), "Cost".to_string()]);
        assert_eq!(table.rows, vec![vec!["Desk".to_string(), "90".to_string()]]);
        assert_eq!(table.caption, "Costs", "the caption is the table's address");
        assert!(jynuu_office::problems(&root.join("table.docx")).is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_table_is_addressed_by_its_caption_and_takes_rows() {
        let (ctx, root) = context();
        block().block_on(async {
            CreateDocument
                .execute(
                    &ctx,
                    json!({"path": "costs.docx", "title": "Costs", "blocks": [
                        {"kind": "heading", "level": 1, "text": "Numbers"},
                        {"kind": "table", "headers": ["Item", "Cost"], "rows": [["Desk", "90"]], "caption": "Costs"}
                    ]}),
                )
                .await
                .unwrap();
            let output = ReviseDocument
                .execute(
                    &ctx,
                    json!({"path": "costs.docx", "sections": [
                        {"heading": "Costs", "action": "append_rows", "rows": [["Ink", "30"]]}
                    ]}),
                )
                .await
                .unwrap();
            assert!(output.summary.contains("added 1 row"), "{}", output.summary);
        });
        let doc = jynuu_office::document::read(&root.join("costs.docx")).unwrap();
        let table = doc
            .blocks
            .iter()
            .find(|block| block.kind == jynuu_office::document::Kind::Table)
            .unwrap();
        assert_eq!(table.rows.len(), 2);
        assert_eq!(table.rows[1], vec!["Ink".to_string(), "30".to_string()]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_phrase_is_replaced_where_it_sits_and_twice_is_refused() {
        let (ctx, root) = context();
        block().block_on(async {
            CreateDocument
                .execute(
                    &ctx,
                    json!({"path": "memo.docx", "title": "Memo", "blocks": [
                        {"kind": "paragraph", "text": "The room is booked."},
                        {"kind": "paragraph", "text": "The room is booked today."}
                    ]}),
                )
                .await
                .unwrap();
            let error = ReviseDocument
                .execute(
                    &ctx,
                    json!({"path": "memo.docx", "text": {"find": "is booked", "replace": "is confirmed"}}),
                )
                .await
                .unwrap_err();
            assert!(
                error.to_string().contains("appears 2 times"),
                "an ambiguous phrase is refused and counted: {error}"
            );
            let output = ReviseDocument
                .execute(
                    &ctx,
                    json!({"path": "memo.docx", "text": {"find": "booked today", "replace": "confirmed for Friday"}}),
                )
                .await
                .unwrap();
            assert!(output.summary.contains("paragraph 3"), "{}", output.summary);
        });
        let doc = jynuu_office::document::read(&root.join("memo.docx")).unwrap();
        let texts: Vec<&str> = doc.blocks.iter().map(|block| block.text.as_str()).collect();
        assert_eq!(texts, vec!["The room is booked.", "The room is confirmed for Friday."]);
        assert!(jynuu_office::problems(&root.join("memo.docx")).is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn read_document_reports_the_tables_it_wrote() {
        let (ctx, root) = context();
        block().block_on(async {
            CreateDocument
                .execute(
                    &ctx,
                    json!({"path": "brief.docx", "title": "Brief", "blocks": [
                        {"kind": "heading", "level": 1, "text": "Scope"},
                        {"kind": "table", "headers": ["Item", "Cost"], "rows": [["Desk", "90"]], "caption": "Costs"}
                    ]}),
                )
                .await
                .unwrap();
            let output = ReadDocument
                .execute(&ctx, json!({"path": "brief.docx"}))
                .await
                .unwrap();
            assert!(output.content.contains("# Scope"), "{}", output.content);
            assert!(output.content.contains("[table \"Costs\"] Item | Cost"), "{}", output.content);
            assert!(output.content.contains("Desk | 90"), "{}", output.content);
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn read_workbook_reports_the_rows_and_the_total() {
        let (ctx, root) = context();
        block().block_on(async {
            CreateSpreadsheet
                .execute(
                    &ctx,
                    json!({"path": "costs.xlsx", "sheets": [{
                        "name": "Costs",
                        "columns": ["Item", "Amount"],
                        "rows": [["Hosting", 12]],
                        "total": true
                    }]}),
                )
                .await
                .unwrap();
            let output = ReadWorkbook
                .execute(&ctx, json!({"path": "costs.xlsx"}))
                .await
                .unwrap();
            assert!(output.content.contains("## Costs (total row"), "{}", output.content);
            assert!(output.content.contains("Hosting | 12"), "{}", output.content);
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_deck_revision_changes_only_the_slides_it_names() {
        let (ctx, root) = context();
        block().block_on(async {
            CreatePresentation
                .execute(
                    &ctx,
                    json!({"path": "deck.pptx", "title": "Roadmap", "subtitle": "Q1", "slides": [
                        {"layout": "title", "title": "Roadmap", "subtitle": "Q1"},
                        {"layout": "bullets", "title": "We shipped", "bullets": ["One"]},
                        {"layout": "closing", "title": "Thanks"}
                    ]}),
                )
                .await
                .unwrap();
            let output = RevisePresentation
                .execute(
                    &ctx,
                    json!({"path": "deck.pptx", "theme": "sand", "slides": [
                        {"slide": "We shipped", "bullets": ["One", "Two", "Three"], "notes": "Say it out loud"},
                        {"slide": 3, "action": "delete"},
                        {"action": "insert_after", "slide": 2, "layout": "bullets", "title": "Questions", "bullets": ["Ask"]}
                    ], "append": [{"layout": "closing", "title": "Next"}]}),
                )
                .await
                .unwrap();
            assert!(output.summary.contains("4 slide(s)"), "{}", output.summary);
        });

        let path = root.join("deck.pptx");
        let deck = jynuu_office::deck_read::read(&path).unwrap();
        assert_eq!(deck.theme, "sand");
        let titles: Vec<&str> = deck.slides.iter().map(|slide| slide.title.as_str()).collect();
        assert_eq!(titles, vec!["Roadmap", "We shipped", "Questions", "Next"]);
        let shipped = &deck.slides[1];
        let bullets: Vec<&str> = shipped.bullets.iter().map(|bullet| bullet.text.as_str()).collect();
        assert_eq!(bullets, vec!["One", "Two", "Three"]);
        assert_eq!(shipped.notes, "Say it out loud", "the notes ride with the slide");
        assert_eq!(deck.slides[0].subtitle, "Q1", "an untouched slide is untouched");
        assert!(jynuu_office::problems(&path).is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_deck_revision_refuses_a_slide_the_deck_does_not_have() {
        let (ctx, root) = context();
        block().block_on(async {
            CreatePresentation
                .execute(
                    &ctx,
                    json!({"path": "deck.pptx", "title": "Roadmap", "slides": [
                        {"layout": "title", "title": "Roadmap"},
                        {"layout": "bullets", "title": "We shipped", "bullets": ["One"]}
                    ]}),
                )
                .await
                .unwrap();
            let error = RevisePresentation
                .execute(
                    &ctx,
                    json!({"path": "deck.pptx", "slides": [{"slide": "Budget", "bullets": ["x"]}]}),
                )
                .await
                .unwrap_err();
            let message = error.to_string();
            assert!(message.contains("no slide titled"), "{message}");
            assert!(message.contains("1: Roadmap"), "the error lists the slides: {message}");
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A one-pixel PNG: enough of a picture for the writer to sniff and size.
    fn one_pixel_png() -> Vec<u8> {
        vec![
            0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, b'I', b'H', b'D',
            b'R', 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1F,
            0x15, 0xC4, 0x89, 0x00, 0x00, 0x00, 0x0A, b'I', b'D', b'A', b'T', 0x78, 0x9C, 0x63, 0x00,
            0x01, 0x00, 0x00, 0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4, 0x00, 0x00, 0x00, 0x00,
            b'I', b'E', b'N', b'D', 0xAE, 0x42, 0x60, 0x82,
        ]
    }

    fn part(path: &std::path::Path, name: &str) -> String {
        String::from_utf8_lossy(&part_bytes(path, name)).to_string()
    }

    fn part_bytes(path: &std::path::Path, name: &str) -> Vec<u8> {
        use std::io::Read;
        let file = std::fs::File::open(path).unwrap();
        let mut archive = zip::ZipArchive::new(file).unwrap();
        let mut bytes = Vec::new();
        archive
            .by_name(name)
            .unwrap()
            .read_to_end(&mut bytes)
            .unwrap();
        bytes
    }

    #[test]
    fn a_document_embeds_a_png_with_its_alt_text_and_the_pdf_names_it() {
        let (ctx, root) = context();
        std::fs::write(root.join("logo.png"), one_pixel_png()).unwrap();
        block().block_on(async {
            CreateDocument
                .execute(
                    &ctx,
                    json!({"path": "brief.docx", "title": "Brief", "blocks": [
                        {"kind": "heading", "level": 1, "text": "Mark"},
                        {"kind": "image", "path": "logo.png", "alt": "Company logo", "width": 40},
                        {"kind": "paragraph", "text": "That is the mark."}
                    ]}),
                )
                .await
                .unwrap();
            ExportPdf
                .execute(&ctx, json!({"path": "brief.docx", "out": "brief.pdf"}))
                .await
                .unwrap();
        });

        let path = root.join("brief.docx");
        assert!(jynuu_office::problems(&path).is_empty());
        let xml = part(&path, "word/document.xml");
        assert!(
            xml.contains("descr=\"Company logo\""),
            "the alt text is on the drawing"
        );
        assert!(xml.contains("word/media/image1.png") || xml.contains("rId101"));
        let media = part_bytes(&path, "word/media/image1.png");
        assert_eq!(media, one_pixel_png(), "the picture is in the package unchanged");

        let pdf = std::fs::read(root.join("brief.pdf")).unwrap();
        let text = String::from_utf8_lossy(&pdf);
        assert!(
            text.contains("Image: Company logo") && text.contains("logo.png"),
            "the PDF names the picture instead of dropping it"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_document_refuses_a_picture_that_is_not_a_png_or_a_jpeg() {
        let (ctx, root) = context();
        std::fs::write(root.join("chart.gif"), b"GIF89a and then some bytes").unwrap();
        block().block_on(async {
            let error = CreateDocument
                .execute(
                    &ctx,
                    json!({"path": "brief.docx", "title": "Brief", "blocks": [
                        {"kind": "image", "path": "chart.gif", "alt": "A chart"}
                    ]}),
                )
                .await
                .unwrap_err();
            assert!(
                error.to_string().contains("not a PNG or a JPEG"),
                "a GIF is refused by name: {error}"
            );
        });
        assert!(!root.join("brief.docx").exists(), "no half-written document is kept");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_deck_puts_a_picture_on_its_own_slide() {
        let (ctx, root) = context();
        std::fs::write(root.join("logo.png"), one_pixel_png()).unwrap();
        block().block_on(async {
            CreatePresentation
                .execute(
                    &ctx,
                    json!({"path": "deck.pptx", "title": "Roadmap", "slides": [
                        {"layout": "title", "title": "Roadmap"},
                        {"layout": "image", "title": "The mark", "kicker": "BRAND", "image": "logo.png", "alt": "Company logo"}
                    ]}),
                )
                .await
                .unwrap();
        });
        let path = root.join("deck.pptx");
        assert!(jynuu_office::problems(&path).is_empty());
        let xml = part(&path, "ppt/slides/slide2.xml");
        assert!(xml.contains("<p:pic>"), "the slide has the picture shape");
        assert!(xml.contains("descr=\"Company logo\""), "with its alt text");
        assert_eq!(part_bytes(&path, "ppt/media/image2.png"), one_pixel_png());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_edit_keeps_a_chart_and_a_merged_header_and_does_not_stretch_the_chart() {
        let (ctx, root) = context();
        let mut chart_before = String::new();
        let mut sheet_before = String::new();
        block().block_on(async {
            CreateSpreadsheet
                .execute(
                    &ctx,
                    json!({"path": "spend.xlsx", "title": "Spend", "sheets": [{
                        "name": "Spend",
                        "columns": ["Month", "Budget", "Actual"],
                        "rows": [["Jan", "1200", "1350"], ["Feb", "1200", "900"], ["Mar", "1300", "1310"]],
                        "merged": ["A1:C1"],
                        "total": true,
                        "note": "Estimates, not invoices.",
                        "chart": {"kind": "bar", "title": "Spend", "series": ["Actual"]}
                    }]}),
                )
                .await
                .unwrap();
            let path = root.join("spend.xlsx");
            chart_before = part(&path, "xl/charts/loader1.xml");
            sheet_before = part(&path, "xl/worksheets/sheet1.xml");
            EditWorkbook
                .execute(
                    &ctx,
                    json!({"path": "spend.xlsx", "edits": [{"cell": "C2", "value": "1400"}]}),
                )
                .await
                .unwrap();
        });

        let path = root.join("spend.xlsx");
        assert!(jynuu_office::problems(&path).is_empty(), "the edited package is sound");

        // The chart plots the three data rows, not the total or the note row that
        // the reader takes out of the data and the writer puts back.
        assert!(chart_before.contains("'Spend'!$A$2:$A$4"), "{chart_before}");
        assert!(chart_before.contains("'Spend'!$C$2:$C$4"), "{chart_before}");
        let chart_after = part(&path, "xl/charts/loader1.xml");
        assert_eq!(
            chart_after, chart_before,
            "the chart's ranges moved when the note and total rows were dropped and re-added"
        );

        let sheet_after = part(&path, "xl/worksheets/sheet1.xml");
        assert!(sheet_before.contains("<mergeCell ref=\"A1:C1\"/>"));
        assert!(
            sheet_after.contains("<mergeCell ref=\"A1:C1\"/>\n")
                || sheet_after.contains("<mergeCell ref=\"A1:C1\"/>"),
            "the merged header came back"
        );
        assert!(
            sheet_after.contains("<drawing r:id="),
            "the sheet still draws the chart"
        );
        assert!(sheet_after.contains("1400"), "the edit reached its cell");

        // And the file reads back a second time with the same chart and merge.
        let read = jynuu_office::workbook_read::read(&path).unwrap();
        assert_eq!(read.sheets[0].merged, vec!["A1:C1".to_string()]);
        assert!(read.sheets[0].total, "the total row is still a rule");
        assert_eq!(read.sheets[0].note, "Estimates, not invoices.");
        assert_eq!(read.sheets[0].rows.len(), 3, "only the data rows are data");
        let chart = read.sheets[0].chart.clone().expect("the chart is still read");
        assert_eq!(chart.series, vec![2]);
        assert_eq!(chart.title, "Spend");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_chart_survives_an_edit_of_the_cells() {
        let (ctx, root) = context();
        block().block_on(async {
            CreateSpreadsheet
                .execute(
                    &ctx,
                    json!({"path": "spend.xlsx", "title": "Spend", "sheets": [{
                        "name": "Spend",
                        "columns": ["Month", "Amount"],
                        "rows": [["Jan", "10"], ["Feb", "20"]],
                        "chart": {"kind": "bar", "title": "Spend", "series": ["Amount"]}
                    }]}),
                )
                .await
                .unwrap();
            EditWorkbook
                .execute(
                    &ctx,
                    json!({"path": "spend.xlsx", "edits": [{"cell": "B2", "value": "11"}]}),
                )
                .await
                .unwrap();
        });
        let path = root.join("spend.xlsx");
        assert!(jynuu_office::problems(&path).is_empty());
        assert!(
            part(&path, "xl/charts/loader1.xml").contains("<c:barChart"),
            "the edit kept the chart"
        );
        assert!(
            part(&path, "xl/worksheets/sheet1.xml").contains("<drawing r:id="),
            "and the sheet still draws it"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_deck_refuses_a_picture_that_is_not_a_png_or_a_jpeg() {
        let (ctx, root) = context();
        std::fs::write(root.join("chart.gif"), b"GIF89a and then some bytes").unwrap();
        block().block_on(async {
            let error = CreatePresentation
                .execute(
                    &ctx,
                    json!({"path": "deck.pptx", "title": "Roadmap", "slides": [
                        {"layout": "title", "title": "Roadmap"},
                        {"layout": "image", "title": "A chart", "image": "chart.gif", "alt": "A chart"}
                    ]}),
                )
                .await
                .unwrap_err();
            assert!(
                error.to_string().contains("not a PNG or a JPEG"),
                "a GIF is refused by name: {error}"
            );
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_revision_does_not_grow_a_second_contents_heading() {
        let (ctx, root) = context();
        block().block_on(async {
            CreateDocument
                .execute(
                    &ctx,
                    json!({"path": "guide.docx", "title": "Guide", "contents": true, "blocks": [
                        {"kind": "heading", "level": 1, "text": "Start"},
                        {"kind": "paragraph", "text": "First."}
                    ]}),
                )
                .await
                .unwrap();
            ReviseDocument
                .execute(
                    &ctx,
                    json!({"path": "guide.docx", "sections": [{"heading": "Start", "paragraphs": ["Second."]}]}),
                )
                .await
                .unwrap();
        });
        let doc = jynuu_office::document::read(&root.join("guide.docx")).unwrap();
        assert!(doc.contents, "the contents list survives the rewrite");
        let labels = doc
            .blocks
            .iter()
            .filter(|block| {
                block.kind == jynuu_office::document::Kind::Heading
                    && block.text.eq_ignore_ascii_case("Contents")
            })
            .count();
        assert_eq!(labels, 0, "the list's own label is not a section of the body");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_revision_refuses_a_heading_the_document_does_not_have() {
        let (ctx, root) = context();
        block().block_on(async {
            CreateDocument
                .execute(
                    &ctx,
                    json!({"path": "memo.docx", "title": "Memo", "blocks": [
                        {"kind": "heading", "level": 1, "text": "Background"},
                        {"kind": "paragraph", "text": "Some text."}
                    ]}),
                )
                .await
                .unwrap();
            let error = ReviseDocument
                .execute(
                    &ctx,
                    json!({"path": "memo.docx", "sections": [{"heading": "Budget", "paragraphs": ["x"]}]}),
                )
                .await
                .unwrap_err();
            let message = error.to_string();
            assert!(message.contains("no section headed"), "{message}");
            assert!(message.contains("Background"), "the error lists the headings it has");
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_workbook_edit_keeps_the_note_and_the_total() {
        let (ctx, root) = context();
        block().block_on(async {
            CreateSpreadsheet
                .execute(
                    &ctx,
                    json!({"path": "costs.xlsx", "sheets": [{
                        "name": "Costs",
                        "columns": ["Item", "Amount"],
                        "rows": [["Hosting", 12]],
                        "total": true,
                        "note": "Prices are ex VAT."
                    }]}),
                )
                .await
                .unwrap();
            EditWorkbook
                .execute(
                    &ctx,
                    json!({"path": "costs.xlsx", "edits": [{"cell": "B2", "value": 20}], "append_rows": [["Domain", 4]]}),
                )
                .await
                .unwrap();
        });
        let book = jynuu_office::workbook::read(&root.join("costs.xlsx")).unwrap();
        let sheet = &book.sheets[0];
        assert_eq!(sheet.note, "Prices are ex VAT.", "the note is not turned into data");
        assert!(sheet.total, "the total row is regenerated, not summed twice");
        assert_eq!(sheet.rows.len(), 2);
        assert_eq!(sheet.rows[0].cells[1].value, CellValue::Number(20.0));
        assert!(jynuu_office::problems(&root.join("costs.xlsx")).is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_saved_style_is_applied_to_the_next_spreadsheet() {
        let (ctx, root) = context();
        block().block_on(async {
            SaveStyleGuide
                .execute(&ctx, json!({"currency": "$", "banded": false}))
                .await
                .unwrap();
            CreateSpreadsheet
                .execute(
                    &ctx,
                    json!({"path": "budget.xlsx", "sheets": [{
                        "name": "Budget",
                        "columns": ["Item", {"header": "Amount", "format": "money"}],
                        "rows": [["Hosting", 12]]
                    }]}),
                )
                .await
                .unwrap();
        });
        let book = jynuu_office::workbook::read(&root.join("budget.xlsx")).unwrap();
        assert_eq!(book.currency, "$");
        assert!(!book.sheets[0].banded, "the saved style turned banding off");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn export_pdf_refuses_a_deck() {
        let (ctx, root) = context();
        std::fs::write(root.join("deck.pptx"), b"not really").unwrap();
        let error = block()
            .block_on(async {
                ExportPdf
                    .execute(&ctx, json!({"path": "deck.pptx"}))
                    .await
            })
            .unwrap_err();
        assert!(error.to_string().contains(".pptx"));
        let _ = std::fs::remove_dir_all(&root);
    }
}
