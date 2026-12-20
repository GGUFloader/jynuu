//! Reading a `.xlsx` back into the workbook model, for `edit_workbook`.
//!
//! This is the inverse of the writer: the first row becomes the columns, every
//! later row becomes a data row, and formulas keep their text so a cached value
//! is never mistaken for the formula. What the model does not name - a chart it
//! did not write, a pivot table, a drawing, an image, a merged range - is not a
//! reason to refuse the workbook: it is carried as bytes and put back on the
//! next write, so editing a sheet never silently deletes something.

use crate::workbook::{
    guess_format, Book, Cell, CellValue, Chart, ChartKind, Column, Row, RowKind, Sheet, TOTAL_LABEL,
};
use quick_xml::events::{BytesStart, Event};
use quick_xml::Reader;
use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

pub fn read(path: &Path) -> Result<Book, String> {
    let parts = parts(path)?;
    let shared = shared_strings(&parts);
    let italics = italic_styles(&parts);
    let fills = banded_styles(&parts);
    let sheets = sheet_paths(&parts)?;

    let mut parsed = Vec::new();
    let mut kept_sheets: Vec<String> = Vec::new();
    for (name, part) in sheets {
        let text = String::from_utf8_lossy(
            parts
                .get(&part)
                .ok_or_else(|| format!("{} names {part}, which the package does not contain", path.display()))?,
        );
        let rels = sheet_relationships(&parts, &part);
        let mut parsed_sheet = sheet(name, &text, &shared, &italics, &fills)?;
        // A drawing that this build wrote is read back into the chart model; a
        // foreign one stays a sheet extra with its parts kept beside it.
        let (chart, kept_rels) = match chart_of(&text, &rels, &parts) {
            Some(chart) => (Some(chart), Vec::new()),
            None => (None, rels),
        };
        parsed_sheet.chart = chart;
        parsed_sheet.rels = kept_rels;
        parsed_sheet.extras = sheet_extras(&text);
        if parsed_sheet.chart.is_some() {
            // Our own drawing element and its relationship are regenerated.
            parsed_sheet.extras.retain(|extra| !extra.contains("<drawing"));
            parsed_sheet.rels.retain(|(_, _, target)| !target.contains("drawings/loader"));
        }
        kept_sheets.push(part);
        parsed.push(parsed_sheet);
    }

    if parsed.is_empty() {
        return Err(format!("{} has no worksheets", path.display()));
    }

    let title = core_title(&parts).unwrap_or_else(|| parsed[0].name.clone());
    let (kept_parts, kept_rels) = keep_parts(&parts, &kept_sheets);
    Ok(Book {
        title,
        sheets: parsed,
        workbook_type: String::new(),
        currency: currency(&parts),
        author: String::new(),
        sources: Vec::new(),
        parts: kept_parts,
        rels: kept_rels,
        workbook_rels: foreign_workbook_rels(&parts),
        warnings: Vec::new(),
    })
}

/// Parts the writer does not regenerate, with the content type the package gave
/// them, so they can be declared again as they were.
fn keep_parts(
    parts: &BTreeMap<String, Vec<u8>>,
    sheets: &[String],
) -> (Vec<(String, String, Vec<u8>)>, Vec<(String, Vec<u8>)>) {
    let types = content_types(parts);
    let mut kept = Vec::new();
    let mut rels = Vec::new();
    for (name, bytes) in parts.iter().filter(|(name, _)| !regenerated(name, sheets)) {
        if name.ends_with(".rels") {
            rels.push((name.clone(), bytes.clone()));
            continue;
        }
        let content_type = types
            .get(name)
            .cloned()
            .unwrap_or_else(|| "application/octet-stream".to_string());
        kept.push((name.clone(), content_type, bytes.clone()));
    }
    (kept, rels)
}

/// Whether the writer makes this part itself, so keeping a copy would either
/// duplicate it or contradict the model: the package skeleton, the sheets it
/// rewrites from the model, the parts it names `loader`, and the sheet rels it
/// carries on `Sheet.rels`.
fn regenerated(name: &str, sheets: &[String]) -> bool {
    const OURS: [&str; 7] = [
        "[Content_Types].xml",
        "docProps/core.xml",
        "docProps/app.xml",
        "xl/workbook.xml",
        "xl/styles.xml",
        "_rels/.rels",
        "xl/_rels/workbook.xml.rels",
    ];
    OURS.contains(&name)
        || sheets.iter().any(|sheet| sheet == name)
        || name.contains("loader")
        || name.starts_with("xl/worksheets/_rels/")
}

/// Overrides and defaults from `[Content_Types].xml`, keyed by part name.
fn content_types(parts: &BTreeMap<String, Vec<u8>>) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let Some(data) = parts.get("[Content_Types].xml") else {
        return out;
    };
    let xml = String::from_utf8_lossy(data).to_string();
    let mut defaults = BTreeMap::new();
    for tag in tags(&xml, "Default") {
        if let (Some(extension), Some(content_type)) =
            (attr(&tag, "Extension"), attr(&tag, "ContentType"))
        {
            defaults.insert(extension.to_ascii_lowercase(), content_type);
        }
    }
    for tag in tags(&xml, "Override") {
        if let (Some(name), Some(content_type)) =
            (attr(&tag, "PartName"), attr(&tag, "ContentType"))
        {
            out.insert(name.trim_start_matches('/').to_string(), content_type);
        }
    }
    for name in parts.keys() {
        if out.contains_key(name) {
            continue;
        }
        let extension = name.rsplit('.').next().unwrap_or_default().to_ascii_lowercase();
        if let Some(content_type) = defaults.get(&extension) {
            out.insert(name.clone(), content_type.clone());
        }
    }
    out
}

/// The relationships of one part, `(id, type, target)` in file order.
fn relationships(xml: &str) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    for tag in tags(xml, "Relationship") {
        if let (Some(id), Some(kind), Some(target)) =
            (attr(&tag, "Id"), attr(&tag, "Type"), attr(&tag, "Target"))
        {
            out.push((id, kind, target));
        }
    }
    out
}

/// The rels of a part, following the naming rule (`xl/worksheets/sheet1.xml` →
/// `xl/worksheets/_rels/sheet1.xml.rels`).
fn sheet_relationships(parts: &BTreeMap<String, Vec<u8>>, part: &str) -> Vec<(String, String, String)> {
    parts
        .get(&rels_name(part))
        .map(|data| relationships(&String::from_utf8_lossy(data)))
        .unwrap_or_default()
}

/// Resolve the drawing of a sheet, then its chart, and read the chart back if it
/// is one this build writes.
fn chart_of(
    sheet_xml: &str,
    rels: &[(String, String, String)],
    parts: &BTreeMap<String, Vec<u8>>,
) -> Option<Chart> {
    let drawing = raw_elements(sheet_xml, "drawing")
        .into_iter()
        .next()
        .and_then(|element| attr(&element, "r:id"))?;
    let target = rels
        .iter()
        .find(|(id, _, _)| *id == drawing)
        .map(|(_, _, target)| target.clone())?;
    if !target.contains("drawings/loader") {
        return None;
    }
    let drawing_part = resolve("xl/worksheets", &target)?;
    let drawing_xml = String::from_utf8_lossy(parts.get(&drawing_part)?).to_string();
    let chart_rid = attr(
        &raw_elements(&drawing_xml, "c:chart").into_iter().next()?,
        "r:id",
    )?;
    let chart_target = relationships(&String::from_utf8_lossy(
        parts.get(&rels_name(&drawing_part))?,
    ))
    .into_iter()
    .find(|(id, _, _)| *id == chart_rid)
    .map(|(_, _, target)| target)?;
    let chart_part = resolve("xl/drawings", &chart_target)?;
    let chart_xml = String::from_utf8_lossy(parts.get(&chart_part)?).to_string();
    parse_chart(&chart_xml)
}

fn parse_chart(xml: &str) -> Option<Chart> {
    let kind = if xml.contains("<c:barChart") {
        ChartKind::Bar
    } else if xml.contains("<c:lineChart") {
        ChartKind::Line
    } else if xml.contains("<c:pieChart") {
        ChartKind::Pie
    } else {
        return None;
    };
    let title = tags(xml, "a:t").into_iter().next().unwrap_or_default();
    let mut series = Vec::new();
    for ser in tags(xml, "c:ser") {
        let Some(tx) = block(&ser, "c:tx") else { continue };
        let Some(formula) = tags(&tx, "c:f").into_iter().next() else {
            continue;
        };
        // `'Sheet'!$B$1`: the letters are the column and the digits the row, so
        // the letters of the last cell reference name the series.
        let reference = formula.rsplit('!').next().unwrap_or_default();
        let letters: String = reference
            .chars()
            .filter(|character| character.is_ascii_alphabetic())
            .collect();
        if !letters.is_empty() {
            series.push(column_index(&letters));
        }
    }
    Some(Chart {
        kind,
        title: unescape(&title).trim().to_string(),
        series,
    })
}

/// Resolve a relationship target against the folder of the part that names it.
fn resolve(folder: &str, target: &str) -> Option<String> {
    if let Some(rest) = target.strip_prefix('/') {
        return Some(rest.to_string());
    }
    let mut pieces: Vec<&str> = folder.split('/').filter(|p| !p.is_empty()).collect();
    for piece in target.split('/') {
        match piece {
            "" | "." => {}
            ".." => {
                pieces.pop();
            }
            other => pieces.push(other),
        }
    }
    Some(pieces.join("/"))
}

fn rels_name(part: &str) -> String {
    match part.rsplit_once('/') {
        Some((folder, file)) => format!("{folder}/_rels/{file}.rels"),
        None => format!("_rels/{part}.rels"),
    }
}

/// Workbook relationships that are not the worksheets or the style part this
/// build writes; kept so a workbook-level foreign part stays reachable.
fn foreign_workbook_rels(parts: &BTreeMap<String, Vec<u8>>) -> Vec<(String, String, String)> {
    let Some(data) = parts.get("xl/_rels/workbook.xml.rels") else {
        return Vec::new();
    };
    relationships(&String::from_utf8_lossy(data))
        .into_iter()
        .filter(|(_, kind, _)| {
            !kind.ends_with("/worksheet") && !kind.ends_with("/styles")
        })
        .collect()
}

/// Sheet elements the writer does not model, in document order: a foreign
/// drawing, a table part, a control, an extension list.
fn sheet_extras(xml: &str) -> Vec<String> {
    const NAMES: [&str; 7] = [
        "drawing",
        "legacyDrawing",
        "legacyDrawingHF",
        "picture",
        "tableParts",
        "oleObjects",
        "extLst",
    ];
    let mut found: Vec<(usize, String)> = Vec::new();
    for name in NAMES {
        let mut rest = xml;
        let mut offset = 0usize;
        while let Some(start) = rest.find(&format!("<{name}")) {
            let after = &rest[start..];
            let Some(tag_end) = after.find('>') else { break };
            let element = if after[..tag_end].ends_with('/') {
                after[..=tag_end].to_string()
            } else {
                let close = format!("</{name}>");
                match after.find(&close) {
                    Some(end) => after[..end + close.len()].to_string(),
                    None => break,
                }
            };
            let length = element.len();
            found.push((offset + start, element));
            offset += start + length;
            rest = &rest[start + length..];
        }
    }
    found.sort_by_key(|(position, _)| *position);
    found.into_iter().map(|(_, element)| element).collect()
}

/// A whole element, opening tag included: `<drawing r:id="rId1"/>` or
/// `<tableParts count="1">…</tableParts>`.
fn raw_elements(xml: &str, name: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(start) = rest.find(&format!("<{name}")) {
        let after = &rest[start..];
        let Some(tag_end) = after.find('>') else { break };
        let element = if after[..tag_end].ends_with('/') {
            after[..=tag_end].to_string()
        } else {
            let close = format!("</{name}>");
            match after.find(&close) {
                Some(end) => after[..end + close.len()].to_string(),
                None => break,
            }
        };
        rest = &rest[start + element.len()..];
        out.push(element);
    }
    out
}

fn sheet(
    name: String,
    xml: &str,
    shared: &[String],
    italics: &[bool],
    fills: &[bool],
) -> Result<Sheet, String> {
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(false);

    let mut rows: Vec<BTreeMap<usize, Cell>> = Vec::new();
    let mut row: Option<BTreeMap<usize, Cell>> = None;
    let mut cell: Option<(usize, Cell)> = None;
    // The style of each row's first cell, so the writer's italic note row can be
    // told apart from a data row that happens to sit at the bottom.
    let mut row_style = 0usize;
    let mut styles: Vec<usize> = Vec::new();
    let mut field = String::new();
    let mut in_value = false;
    let mut in_formula = false;
    let mut in_text = false;

    loop {
        let event = reader
            .read_event()
            .map_err(|error| format!("{name} is not well-formed XML: {error}"))?;
        match event {
            Event::Eof => break,
            Event::Start(element) | Event::Empty(element) => match local(&element).as_slice() {
                b"row" => {
                    row = Some(BTreeMap::new());
                    row_style = 0;
                }
                b"c" => {
                    let reference = attribute(&element, "r").unwrap_or_default();
                    let kind = attribute(&element, "t").unwrap_or_default();
                    let index = column_index(&reference);
                    if index == 0 {
                        row_style = attribute(&element, "s")
                            .and_then(|value| value.trim().parse::<usize>().ok())
                            .unwrap_or(0);
                    }
                    cell = Some((
                        index,
                        Cell {
                            value: CellValue::Empty,
                            formula: String::new(),
                        },
                    ));
                    if kind == "s" || kind == "inlineStr" || kind == "str" || kind == "b" {
                        field = kind;
                    } else {
                        field.clear();
                    }
                }
                b"f" => in_formula = true,
                b"v" => in_value = true,
                b"t" => in_text = true,
                _ => {}
            },
            Event::Text(text) => {
                let value = text
                    .unescape()
                    .map(|value| value.to_string())
                    .unwrap_or_default();
                if in_formula {
                    if let Some((_, cell)) = cell.as_mut() {
                        cell.formula.push_str(&value);
                    }
                } else if in_value {
                    if let Some((_, cell)) = cell.as_mut() {
                        cell.value = match field.as_str() {
                            "s" => value
                                .trim()
                                .parse::<usize>()
                                .ok()
                                .and_then(|index| shared.get(index).cloned())
                                .map(CellValue::Text)
                                .unwrap_or(CellValue::Empty),
                            "b" => CellValue::Bool(value.trim() == "1"),
                            "str" => CellValue::Text(value),
                            _ => value
                                .trim()
                                .parse::<f64>()
                                .map(CellValue::Number)
                                .unwrap_or(CellValue::Text(value)),
                        };
                    }
                } else if in_text {
                    if let Some((_, cell)) = cell.as_mut() {
                        match &mut cell.value {
                            CellValue::Text(text) => text.push_str(&value),
                            other => *other = CellValue::Text(value),
                        }
                    }
                }
            }
            Event::End(element) => match local_end(&element).as_slice() {
                b"f" => in_formula = false,
                b"v" => in_value = false,
                b"t" => in_text = false,
                b"c" => {
                    if let (Some((index, cell)), Some(row)) = (cell.take(), row.as_mut()) {
                        row.insert(index, cell);
                    }
                }
                b"row" => {
                    if let Some(row) = row.take() {
                        rows.push(row);
                        styles.push(row_style);
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }

    let width = rows
        .iter()
        .flat_map(|row| row.keys())
        .max()
        .map(|index| index + 1)
        .unwrap_or(0);
    if width == 0 {
        return Err(format!("{name} is empty"));
    }

    let header = rows.first().cloned().unwrap_or_default();
    let widths = column_widths(xml);
    let mut columns = Vec::new();
    for index in 0..width {
        let header = header
            .get(&index)
            .map(|cell| cell_text(&cell.value))
            .filter(|text| !text.is_empty())
            .unwrap_or_else(|| format!("Column {}", index + 1));
        let stored = widths.get(&(index + 1)).copied().unwrap_or(0.0);
        columns.push(Column {
            width: if stored > 0.0 {
                (stored.round() as usize).clamp(4, 80)
            } else {
                header.chars().count().clamp(9, 46)
            },
            fmt: guess_format(&header),
            header,
            formula: String::new(),
        });
    }

    let mut data = Vec::new();
    let mut data_styles = Vec::new();
    for (offset, row) in rows.iter().enumerate().skip(1) {
        let mut cells = Vec::with_capacity(columns.len());
        for index in 0..columns.len() {
            cells.push(row.get(&index).cloned().unwrap_or(Cell {
                value: CellValue::Empty,
                formula: String::new(),
            }));
        }
        if cells.iter().all(|cell| {
            cell.value == CellValue::Empty && cell.formula.trim().is_empty()
        }) {
            continue;
        }
        data.push(Row {
            cells,
            kind: RowKind::Data,
        });
        data_styles.push(styles.get(offset).copied().unwrap_or(0));
    }

    // The writer's note is a single italic cell under the table; carrying it as
    // data would leave it behind in the middle of the sheet on a rewrite.
    let mut note = String::new();
    if let (Some(last), Some(style)) = (data.last(), data_styles.last()) {
        let one_cell = last
            .cells
            .iter()
            .skip(1)
            .all(|cell| cell.value == CellValue::Empty && cell.formula.trim().is_empty());
        let no_formula = last.cells.iter().all(|cell| cell.formula.trim().is_empty());
        if one_cell && no_formula {
            if let Some(first) = last.cells.first() {
                if let CellValue::Text(text) = &first.value {
                    if italics.get(*style).copied().unwrap_or(false) && !text.trim().is_empty() {
                        note = text.trim().to_string();
                        data.pop();
                        data_styles.pop();
                    }
                }
            }
        }
    }

    // The generated total row is labelled in its first cell; it is regenerated
    // on write rather than carried as data that would be summed twice.
    let mut total = false;
    if let Some(last) = data.last() {
        let label = last.cells.first().map(|cell| cell_text(&cell.value)).unwrap_or_default();
        if label == TOTAL_LABEL && last.cells.iter().any(|cell| !cell.formula.is_empty()) {
            data.pop();
            total = true;
        }
    }

    Ok(Sheet {
        name,
        columns,
        rows: data,
        note,
        total,
        freeze: xml.contains("state=\"frozen\""),
        filter: xml.contains("<autoFilter"),
        // The writer bands with fill 3, and a cell names its fill through its
        // style, so the sheet is read through `cellXfs` rather than guessed at.
        banded: data_styles
            .iter()
            .any(|style| fills.get(*style).copied().unwrap_or(false)),
        tab_color: tab_color(xml),
        merged: merged_ranges(xml),
        chart: None,
        extras: Vec::new(),
        rels: Vec::new(),
        source: String::new(),
    })
}

/// `<col min="1" max="1" width="13"/>` keyed by the first column it covers.
fn column_widths(xml: &str) -> BTreeMap<usize, f64> {
    let mut widths = BTreeMap::new();
    let mut rest = xml;
    while let Some(start) = rest.find("<col ") {
        let after = &rest[start..];
        let Some(end) = after.find('>') else { break };
        let tag = &after[..end];
        if let (Some(min), Some(width)) = (attr(tag, "min"), attr(tag, "width")) {
            if let (Ok(min), Ok(width)) = (min.parse::<usize>(), width.parse::<f64>()) {
                widths.insert(min, width);
            }
        }
        rest = &after[end + 1..];
    }
    widths
}

/// Every `<mergeCell ref="A1:B1"/>` on the sheet, in sheet order.
fn merged_ranges(xml: &str) -> Vec<String> {
    let mut ranges = Vec::new();
    let mut rest = xml;
    while let Some(start) = rest.find("<mergeCell ") {
        let after = &rest[start..];
        let Some(end) = after.find('>') else { break };
        if let Some(range) = attr(&after[..end], "ref") {
            ranges.push(range.trim().to_string());
        }
        rest = &after[end + 1..];
    }
    ranges
}

fn tab_color(xml: &str) -> String {
    let Some(start) = xml.find("<tabColor") else {
        return String::new();
    };
    let after = &xml[start..];
    let Some(end) = after.find('>') else {
        return String::new();
    };
    attr(&after[..end], "rgb")
        .map(|rgb| rgb.trim_start_matches("FF").to_string())
        .unwrap_or_default()
}

/// Whether each `cellXfs` entry is italic, indexed by the style a cell names.
fn italic_styles(parts: &BTreeMap<String, Vec<u8>>) -> Vec<bool> {
    let Some(data) = parts.get("xl/styles.xml") else {
        return Vec::new();
    };
    let xml = String::from_utf8_lossy(data).to_string();
    let Some(font_block) = block(&xml, "fonts") else {
        return Vec::new();
    };
    let fonts: Vec<bool> = tags(&font_block, "font")
        .iter()
        .map(|font| font.contains("<i/>") || font.contains("<i "))
        .collect();
    let Some(xf_block) = block(&xml, "cellXfs") else {
        return Vec::new();
    };
    tags(&xf_block, "xf")
        .iter()
        .map(|xf| {
            attr(xf, "fontId")
                .and_then(|value| value.trim().parse::<usize>().ok())
                .and_then(|index| fonts.get(index).copied())
                .unwrap_or(false)
        })
        .collect()
}

/// Whether each `cellXfs` entry carries the writer's banding fill (fill 3),
/// indexed by the style a cell names.
fn banded_styles(parts: &BTreeMap<String, Vec<u8>>) -> Vec<bool> {
    let Some(data) = parts.get("xl/styles.xml") else {
        return Vec::new();
    };
    let xml = String::from_utf8_lossy(data).to_string();
    let Some(xf_block) = block(&xml, "cellXfs") else {
        return Vec::new();
    };
    tags(&xf_block, "xf")
        .iter()
        .map(|xf| attr(xf, "fillId").map(|value| value.trim() == "3").unwrap_or(false))
        .collect()
}

/// The body of one named element, or `None` when it is absent.
fn block(xml: &str, name: &str) -> Option<String> {
    let open = format!("<{name}");
    let start = xml.find(&open)?;
    let after = &xml[start..];
    let open_end = after.find('>')? + 1;
    let close = format!("</{name}>");
    let end = after[open_end..].find(&close)? + open_end;
    Some(after[open_end..end].to_string())
}

/// The currency a money column is shown with, read off the money format code.
fn currency(parts: &BTreeMap<String, Vec<u8>>) -> String {
    let Some(data) = parts.get("xl/styles.xml") else {
        return "$".to_string();
    };
    let xml = String::from_utf8_lossy(data);
    for symbol in ['£', '$', '€', '¥'] {
        if xml.contains(symbol) {
            return symbol.to_string();
        }
    }
    "$".to_string()
}

fn cell_text(value: &CellValue) -> String {
    match value {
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
    }
}

fn parts(path: &Path) -> Result<BTreeMap<String, Vec<u8>>, String> {
    let file = std::fs::File::open(path)
        .map_err(|error| format!("cannot open {}: {error}", path.display()))?;
    let mut archive = zip::ZipArchive::new(file)
        .map_err(|error| format!("{} is not an .xlsx package: {error}", path.display()))?;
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

/// `(sheet name, part name)` in workbook order, following the rels.
fn sheet_paths(parts: &BTreeMap<String, Vec<u8>>) -> Result<Vec<(String, String)>, String> {
    let workbook = parts
        .get("xl/workbook.xml")
        .ok_or_else(|| "the package has no xl/workbook.xml".to_string())?;
    let workbook = String::from_utf8_lossy(workbook).to_string();
    let rels = parts
        .get("xl/_rels/workbook.xml.rels")
        .map(|data| String::from_utf8_lossy(data).to_string())
        .unwrap_or_default();

    let mut targets = BTreeMap::new();
    for tag in tags(&rels, "Relationship") {
        if let (Some(id), Some(target)) = (attr(&tag, "Id"), attr(&tag, "Target")) {
            let target = target.trim_start_matches('/').to_string();
            let part = if target.starts_with("xl/") {
                target
            } else {
                format!("xl/{target}")
            };
            targets.insert(id, part);
        }
    }

    let mut sheets = Vec::new();
    for tag in tags(&workbook, "sheet") {
        let Some(name) = attr(&tag, "name") else { continue };
        let Some(id) = attr(&tag, "r:id") else { continue };
        let Some(part) = targets.get(&id).cloned() else { continue };
        sheets.push((name, part));
    }
    Ok(sheets)
}

fn shared_strings(parts: &BTreeMap<String, Vec<u8>>) -> Vec<String> {
    let Some(data) = parts.get("xl/sharedStrings.xml") else {
        return Vec::new();
    };
    let xml = String::from_utf8_lossy(data).to_string();
    let mut out = Vec::new();
    for item in tags(&xml, "si") {
        let mut text = String::new();
        let mut rest = item.as_str();
        while let Some(start) = rest.find("<t") {
            let after = &rest[start..];
            let Some(open) = after.find('>') else { break };
            let body = &after[open + 1..];
            let Some(end) = body.find("</t>") else { break };
            text.push_str(&unescape(&body[..end]));
            rest = &body[end + 4..];
        }
        out.push(text);
    }
    out
}

fn core_title(parts: &BTreeMap<String, Vec<u8>>) -> Option<String> {
    let data = parts.get("docProps/core.xml")?;
    let xml = String::from_utf8_lossy(data).to_string();
    let start = xml.find("<dc:title>")? + "<dc:title>".len();
    let end = xml[start..].find("</dc:title>")? + start;
    let title = unescape(&xml[start..end]).trim().to_string();
    if title.is_empty() {
        None
    } else {
        Some(title)
    }
}

/// Every `<tag …>…</tag>` body, including nested ones, by name.
fn tags<'a>(xml: &'a str, name: &str) -> Vec<String> {
    let open = format!("<{name}");
    let close = format!("</{name}>");
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(start) = rest.find(&open) {
        let after = &rest[start..];
        // `<sheets>` is not a `<sheet>`: an element name ends at a space, `>` or `/`.
        if !matches!(after.as_bytes().get(open.len()), Some(b' ') | Some(b'>') | Some(b'/') | Some(b'\t') | Some(b'\n') | Some(b'\r')) {
            rest = &after[open.len()..];
            continue;
        }
        let Some(tag_end) = after.find('>') else { break };
        let self_closing = after[..tag_end].ends_with('/');
        let body = &after[tag_end + 1..];
        if self_closing {
            out.push(after[..tag_end + 1].to_string());
            rest = body;
            continue;
        }
        let Some(end) = body.find(&close) else { break };
        out.push(body[..end].to_string());
        rest = &body[end + close.len()..];
    }
    out
}

/// One attribute's value, matched on the whole name. `id` is not `r:id`, not the
/// tail of `sheetId`, and not a word inside another attribute's value, so a
/// caller asking for the wrong spelling gets nothing rather than a digit from a
/// neighbouring attribute.
fn attr(tag: &str, name: &str) -> Option<String> {
    let bytes = tag.as_bytes();
    let mut from = 0;
    while let Some(found) = tag[from..].find(name) {
        let start = from + found;
        from = start + name.len();
        let begins = start == 0 || matches!(bytes[start - 1], b' ' | b'\t' | b'\r' | b'\n' | b'<' | b'/');
        if !begins {
            continue;
        }
        let Some(value) = tag[from..].trim_start().strip_prefix('=') else {
            continue;
        };
        let value = value.trim_start();
        let Some(quote) = value.chars().next().filter(|c| *c == '"' || *c == '\'') else {
            continue;
        };
        let body = &value[1..];
        return body.find(quote).map(|end| unescape(&body[..end]));
    }
    None
}

fn unescape(text: &str) -> String {
    text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

fn column_index(reference: &str) -> usize {
    let mut index = 0usize;
    for byte in reference.bytes() {
        if !byte.is_ascii_alphabetic() {
            break;
        }
        index = index * 26 + (byte.to_ascii_uppercase() - b'A' + 1) as usize;
    }
    index.saturating_sub(1)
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
        let start = bytes
            .iter()
            .rposition(|byte| *byte == b':')
            .map(|index| index + 1)
            .unwrap_or(0);
        if &bytes[start..] == key.as_bytes() {
            return Some(String::from_utf8_lossy(&attribute.value).to_string());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::attr;

    #[test]
    fn an_attribute_is_matched_by_its_whole_name() {
        let sheet = "<sheet name=\"Spend\" sheetId=\"3\" r:id=\"rId1\"/>";
        assert_eq!(attr(sheet, "r:id").as_deref(), Some("rId1"));
        assert_eq!(attr(sheet, "name").as_deref(), Some("Spend"));
        // A bare `id` is not the `r:id`, and not the `sheetId` either.
        assert_eq!(attr(sheet, "id"), None);
        assert_eq!(attr(sheet, "sheetId").as_deref(), Some("3"));
        // An attribute later in the tag still answers, and an earlier one that
        // merely ends with the name does not.
        assert_eq!(
            attr("<col min=\"1\" customWidth=\"1\" width=\"9\"/>", "width").as_deref(),
            Some("9")
        );
        assert_eq!(attr("<c r=\"B2\" s=\"3\"><v>1</v></c>", "ref"), None);
    }
}
