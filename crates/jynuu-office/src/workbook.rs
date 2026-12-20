//! The workbook spec and the `.xlsx` writer.
//!
//! The one opinion that decides whether a generated `.xlsx` is usable is that
//! **columns carry the meaning, cells carry the values.** A budget is four
//! named columns - Item, Budget, Actual, Variance - not twenty rows with a
//! money number in the fourth position. Everything else follows: a column has
//! a number format, a column may have one formula template filled down, and a
//! numeric column may be totalled with `=SUM(...)` so the file still adds up
//! when a row is edited.
//!
//! Row 1 is the header row. That is a design decision, not a convention:
//! worksheet row numbers are what formulas address, so a title row above the
//! headers would put every formula one row off the data it names.

use crate::ooxml::{
    escape, rel, write_checked, Package, CT_APP, CT_CHART, CT_CORE, CT_DRAWING, CT_WORKBOOK,
    CT_WORKSHEET, CT_XL_STYLES,
};
use crate::props;
use serde_json::Value;
use std::path::Path;

const MAX_SHEETS: usize = 12;
const MAX_ROWS: usize = 2000;
const MAX_COLUMNS: usize = 40;
const MAX_SHEET_NAME: usize = 31;
pub const TOTAL_LABEL: &str = "Total";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum NumFmt {
    #[default]
    General,
    Text,
    Money,
    Percent,
    Date,
    Integer,
    Number,
}

impl NumFmt {
    fn from_name(name: &str) -> NumFmt {
        match name.trim().to_ascii_lowercase().as_str() {
            "text" | "string" => NumFmt::Text,
            "money" | "currency" | "accounting" => NumFmt::Money,
            "percent" | "percentage" | "%" => NumFmt::Percent,
            "date" | "datetime" | "time" => NumFmt::Date,
            "integer" | "int" => NumFmt::Integer,
            "number" | "decimal" | "float" => NumFmt::Number,
            _ => NumFmt::General,
        }
    }

    fn id(self) -> u32 {
        match self {
            NumFmt::Money => 164,
            NumFmt::Percent => 165,
            NumFmt::Date => 166,
            NumFmt::Integer => 167,
            NumFmt::Number => 168,
            _ => 0,
        }
    }

    fn sums(self) -> bool {
        matches!(self, NumFmt::Money | NumFmt::Integer | NumFmt::Number)
    }
}

#[derive(Debug, Clone)]
pub struct Column {
    pub header: String,
    pub fmt: NumFmt,
    pub width: usize,
    /// `=B{r}-C{r}`-style template, filled at each row.
    pub formula: String,
}

impl Column {
    fn filled(&self, row: usize) -> String {
        self.formula.replace("{r}", &row.to_string()).replace("{row}", &row.to_string())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum CellValue {
    Empty,
    Text(String),
    Number(f64),
    Bool(bool),
}

#[derive(Debug, Clone)]
pub struct Cell {
    pub value: CellValue,
    pub formula: String,
}

impl Cell {
    pub fn empty() -> Self {
        Self { value: CellValue::Empty, formula: String::new() }
    }

    fn is_empty(&self) -> bool {
        self.value == CellValue::Empty && self.formula.is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowKind {
    Data,
    Total,
    Note,
}

#[derive(Debug, Clone)]
pub struct Row {
    pub cells: Vec<Cell>,
    pub kind: RowKind,
}

impl Row {
    fn get(&self, index: usize) -> Cell {
        self.cells.get(index).cloned().unwrap_or_else(Cell::empty)
    }

}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChartKind {
    #[default]
    Bar,
    Line,
    Pie,
}

impl ChartKind {
    pub fn from_name(name: &str) -> ChartKind {
        match name.trim().to_ascii_lowercase().as_str() {
            "line" => ChartKind::Line,
            "pie" | "donut" => ChartKind::Pie,
            _ => ChartKind::Bar,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ChartKind::Bar => "bar",
            ChartKind::Line => "line",
            ChartKind::Pie => "pie",
        }
    }
}

/// One chart on a sheet: the columns it plots, against the first column as the
/// categories.
#[derive(Debug, Clone)]
pub struct Chart {
    pub kind: ChartKind,
    pub title: String,
    /// Column indices; empty means every numeric column.
    pub series: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct Sheet {
    pub name: String,
    pub columns: Vec<Column>,
    pub rows: Vec<Row>,
    pub note: String,
    pub total: bool,
    pub freeze: bool,
    pub filter: bool,
    pub banded: bool,
    pub tab_color: String,
    /// Merged ranges, `A1:B1` style. A sheet that has them keeps them: the
    /// ranges are XML the model does not carry, but they are not the model's
    /// business either.
    pub merged: Vec<String>,
    pub chart: Option<Chart>,
    /// Worksheet elements the writer does not model (a foreign drawing, a
    /// table part), kept verbatim and put back as they were.
    pub extras: Vec<String>,
    /// This sheet's relationships, kept so an extra's `r:id` still resolves.
    pub rels: Vec<(String, String, String)>,
    pub source: String,
}

impl Sheet {
    fn data_rows(&self) -> impl Iterator<Item = &Row> {
        self.rows.iter().filter(|row| row.kind == RowKind::Data)
    }

    /// The generated total row: sums for numeric columns, the template filled
    /// down for a computed column, and a label in the first.
    fn total_row(&self) -> Option<Row> {
        if !self.total || self.data_rows().next().is_none() {
            return None;
        }
        let total_row_number = self.rows.len() + 2;
        let mut cells = Vec::new();
        let mut added = false;
        for (index, column) in self.columns.iter().enumerate() {
            if index == 0 && column.formula.is_empty() {
                cells.push(Cell {
                    value: CellValue::Text(TOTAL_LABEL.to_string()),
                    formula: String::new(),
                });
                continue;
            }
            if !column.formula.is_empty() {
                cells.push(Cell {
                    value: CellValue::Empty,
                    formula: column.filled(total_row_number).trim_start_matches('=').to_string(),
                });
                added = true;
                continue;
            }
            if column.fmt.sums() && self.data_rows().count() > 0 {
                let first = format!("{}{}", column_letter(index), 2);
                let last = format!("{}{}", column_letter(index), 1 + self.data_rows().count());
                cells.push(Cell {
                    value: CellValue::Empty,
                    formula: format!("SUM({first}:{last})"),
                });
                added = true;
                continue;
            }
            cells.push(Cell::empty());
        }
        if !added && cells.len() < 2 {
            return None;
        }
        Some(Row { cells, kind: RowKind::Total })
    }

    fn flow(&self) -> Vec<Row> {
        let mut rows = self.rows.clone();
        if !rows.iter().any(|row| row.kind == RowKind::Total) {
            if let Some(total) = self.total_row() {
                rows.push(total);
            }
        }
        if !self.note.trim().is_empty() {
            rows.push(Row {
                cells: vec![Cell {
                    value: CellValue::Text(self.note.trim().to_string()),
                    formula: String::new(),
                }],
                kind: RowKind::Note,
            });
        }
        rows
    }

    fn widths(&self) -> Vec<usize> {
        self.columns
            .iter()
            .enumerate()
            .map(|(index, column)| {
                if column.width > 0 {
                    return column.width.clamp(4, 80);
                }
                let mut longest = column.header.chars().count();
                if !column.formula.is_empty() {
                    longest = longest.max(10);
                }
                for row in self.flow() {
                    let cell = row.get(index);
                    let text = match &cell.value {
                        CellValue::Text(text) => text.clone(),
                        CellValue::Number(number) => format_number(*number),
                        CellValue::Bool(value) => value.to_string(),
                        CellValue::Empty => String::new(),
                    };
                    longest = longest.max(text.chars().count());
                }
                longest.clamp(9, 46)
            })
            .collect()
    }
}

#[derive(Debug, Clone)]
pub struct Book {
    pub title: String,
    pub sheets: Vec<Sheet>,
    pub workbook_type: String,
    pub currency: String,
    pub author: String,
    pub sources: Vec<String>,
    /// Parts this build does not model - a foreign chart, a pivot cache, a
    /// drawing - kept with their content types so a rewrite does not lose them.
    pub parts: Vec<(String, String, Vec<u8>)>,
    /// Relationship parts for the kept parts, and the workbook's own foreign
    /// relationships.
    pub rels: Vec<(String, Vec<u8>)>,
    pub workbook_rels: Vec<(String, String, String)>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Written {
    pub sheets: Vec<String>,
    pub rows: usize,
    pub bytes: u64,
    pub outline: Vec<String>,
}

// ---------------------------------------------------------------------------
// Values
// ---------------------------------------------------------------------------

fn format_number(number: f64) -> String {
    if number.fract() == 0.0 {
        format!("{}", number as i64)
    } else {
        format!("{number}")
    }
}

fn parse_money_text(text: &str) -> Option<f64> {
    let trimmed = text.trim();
    let negative = trimmed.starts_with('(') && trimmed.ends_with(')');
    let percent = trimmed.ends_with('%');
    let mut cleaned = trimmed
        .trim_matches(|ch| matches!(ch, '(' | ')' | '%' | ' ' | '\t'))
        .to_string();
    cleaned = cleaned
        .trim_start_matches(['£', '$', '€', '¥'])
        .replace(',', "");
    let value: f64 = cleaned.parse().ok()?;
    let value = if negative { -value } else { value };
    Some(if percent { value / 100.0 } else { value })
}

/// A written value as a cell's value, given the column's format. A number in
/// text's clothing becomes a number; a percentage above one is read the way
/// people write percentages.
pub fn as_value(raw: &Value, fmt: NumFmt) -> CellValue {
    match raw {
        Value::Null => CellValue::Empty,
        Value::Bool(value) => CellValue::Bool(*value),
        Value::Number(number) => {
            let mut value = number.as_f64().unwrap_or(0.0);
            if fmt == NumFmt::Percent && value.abs() > 1.0 {
                value /= 100.0;
            }
            CellValue::Number(value)
        }
        Value::String(text) => {
            let text = text.trim();
            if text.is_empty() {
                return CellValue::Empty;
            }
            if matches!(fmt, NumFmt::Text) {
                return CellValue::Text(text.to_string());
            }
            match parse_money_text(text) {
                Some(number) if fmt != NumFmt::Date => {
                    let number = if fmt == NumFmt::Percent && number.abs() > 1.0 {
                        number / 100.0
                    } else {
                        number
                    };
                    CellValue::Number(number)
                }
                _ => CellValue::Text(text.to_string()),
            }
        }
        other => CellValue::Text(other.to_string()),
    }
}

/// A raw value as a cell's value in a column of this format, with an ISO date
/// turned into the serial it is stored as.
pub fn coerce(raw: &Value, fmt: NumFmt) -> CellValue {
    let mut value = as_value(raw, fmt);
    if fmt == NumFmt::Date {
        if let CellValue::Text(text) = &value {
            if let Some(serial) = date_serial(text) {
                value = CellValue::Number(serial);
            }
        }
    }
    value
}

fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let m = month as i64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + day as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// A date as the serial Excel stores, or `None`. `2026-03-14` and `14 Mar 2026`
/// are the two ways people write one in a sheet.
fn date_serial(text: &str) -> Option<f64> {
    if let Some(serial) = iso_serial(text) {
        return Some(serial);
    }
    let cleaned = text.replace(',', " ");
    let parts: Vec<&str> = cleaned.split_whitespace().collect();
    if parts.len() != 3 {
        return None;
    }
    let day: u32 = parts[0].parse().ok()?;
    let month = month_number(parts[1])?;
    let year: i64 = parts[2].parse().ok()?;
    if !(1..=31).contains(&day) || !(1900..=2100).contains(&year) {
        return None;
    }
    Some((days_from_civil(year, month, day) - days_from_civil(1899, 12, 30)) as f64)
}

fn month_number(name: &str) -> Option<u32> {
    const MONTHS: &[&str] = &[
        "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
    ];
    let name = name.trim_end_matches('.').to_ascii_lowercase();
    let short = &name[..name.len().min(3)];
    MONTHS
        .iter()
        .position(|month| *month == short)
        .map(|index| index as u32 + 1)
}

fn iso_serial(text: &str) -> Option<f64> {
    let mut parts = text.split('-');
    let year: i64 = parts.next()?.parse().ok()?;
    let month: u32 = parts.next()?.parse().ok()?;
    let day: u32 = parts.next()?.parse().ok()?;
    if parts.next().is_some() || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    Some((days_from_civil(year, month, day) - days_from_civil(1899, 12, 30)) as f64)
}

pub(crate) fn guess_format(header: &str) -> NumFmt {
    let words: Vec<String> = header
        .to_lowercase()
        .split(|ch: char| !ch.is_alphanumeric() && ch != '%' && ch != '£' && ch != '$' && ch != '€')
        .filter(|word| !word.is_empty())
        .map(str::to_string)
        .collect();
    if words.is_empty() {
        return NumFmt::General;
    }
    let last = words.last().map(String::as_str).unwrap_or("");
    if matches!(last, "no" | "id" | "code" | "ref" | "reference" | "invoice") {
        return NumFmt::Text;
    }
    const PERCENT: &[&str] = &["%", "percent", "pct", "rate", "margin", "share", "growth", "yoy"];
    const DATE: &[&str] = &["date", "due", "issued", "period", "month", "week"];
    const MONEY: &[&str] = &[
        "amount", "total", "subtotal", "price", "cost", "fee", "value", "budget", "actual",
        "variance", "spend", "spent", "paid", "balance", "net", "gross", "revenue", "income",
        "vat", "tax", "gst", "salary", "wage", "invoice", "payment", "charge", "credit", "debit",
        "deposit", "expense", "cash", "profit", "takings", "£", "$", "€",
    ];
    const INTEGER: &[&str] = &["qty", "quantity", "units", "count", "seats", "licences", "licenses"];
    const NUMBER: &[&str] = &["ratio", "index", "score", "hours", "days", "number", "volume", "weight", "size"];
    const TEXT: &[&str] = &[
        "note", "notes", "comment", "vendor", "supplier", "customer", "item", "name", "description",
        "category", "type", "status", "owner", "account", "memo", "payee", "client", "project",
        "detail", "particulars", "address", "email", "phone",
    ];
    let has = |list: &[&str]| words.iter().any(|word| list.contains(&word.as_str()));
    if has(PERCENT) {
        NumFmt::Percent
    } else if has(DATE) {
        NumFmt::Date
    } else if has(MONEY) {
        NumFmt::Money
    } else if has(INTEGER) {
        NumFmt::Integer
    } else if has(NUMBER) {
        NumFmt::Number
    } else if has(TEXT) {
        NumFmt::Text
    } else {
        NumFmt::General
    }
}

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

fn text_of(value: &Value) -> String {
    match value {
        Value::Null => String::new(),
        Value::String(text) => text.trim().to_string(),
        other => other.to_string(),
    }
}

fn sheet_name(raw: &str, index: usize, used: &[String]) -> (String, Option<String>) {
    let mut warning = None;
    let mut name: String = raw
        .chars()
        .map(|ch| if matches!(ch, '[' | ']' | ':' | '*' | '?' | '/' | '\\') { '-' } else { ch })
        .collect();
    name = name.trim().to_string();
    if name.is_empty() {
        name = format!("Sheet {}", index + 1);
    }
    if name.chars().count() > MAX_SHEET_NAME {
        name = name.chars().take(MAX_SHEET_NAME).collect();
        warning = Some(format!(
            "a sheet name was longer than Excel's {MAX_SHEET_NAME} characters and was shortened to \"{name}\""
        ));
    }
    let mut unique = name.clone();
    let mut suffix = 2;
    while used.iter().any(|existing| existing.eq_ignore_ascii_case(&unique)) {
        unique = format!("{name} {suffix}");
        suffix += 1;
    }
    (unique, warning)
}

fn columns_from(value: &Value) -> Result<Vec<Column>, String> {
    let items = value
        .as_array()
        .ok_or_else(|| "a sheet needs a columns list".to_string())?;
    let mut out = Vec::new();
    for item in items.iter().take(MAX_COLUMNS) {
        match item {
            Value::Object(map) => {
                let header = text_of(map.get("header").or_else(|| map.get("name")).unwrap_or(&Value::Null));
                if header.is_empty() {
                    continue;
                }
                let fmt = match map.get("format").or_else(|| map.get("fmt")).and_then(Value::as_str) {
                    Some(name) => NumFmt::from_name(name),
                    None => guess_format(&header),
                };
                let width = map.get("width").and_then(Value::as_u64).unwrap_or(0) as usize;
                let formula = map
                    .get("formula")
                    .and_then(Value::as_str)
                    .map(|text| text.trim_start_matches('=').to_string())
                    .unwrap_or_default();
                out.push(Column { header, fmt, width, formula });
            }
            other => {
                let header = text_of(other);
                if header.is_empty() {
                    continue;
                }
                let fmt = guess_format(&header);
                out.push(Column { header, fmt, width: 0, formula: String::new() });
            }
        }
    }
    if out.is_empty() {
        return Err("a sheet needs at least one named column".to_string());
    }
    Ok(out)
}

fn rows_from(value: &Value, columns: &[Column]) -> Vec<Row> {
    let items: Vec<Value> = match value {
        Value::Array(items) => items.clone(),
        Value::Null => Vec::new(),
        other => vec![other.clone()],
    };
    let mut rows = Vec::new();
    for item in items.into_iter().take(MAX_ROWS) {
        let mut cells = Vec::new();
        match &item {
            Value::Object(map) => {
                for column in columns {
                    let raw = map
                        .get(&column.header)
                        .or_else(|| {
                            map.iter()
                                .find(|(key, _)| key.eq_ignore_ascii_case(&column.header))
                                .map(|(_, value)| value)
                        })
                        .unwrap_or(&Value::Null);
                    let mut cell = Cell { value: as_value(raw, column.fmt), formula: String::new() };
                    if column.fmt == NumFmt::Date {
                        if let CellValue::Text(text) = &cell.value {
                            if let Some(serial) = date_serial(text) {
                                cell.value = CellValue::Number(serial);
                            }
                        }
                    }
                    cells.push(cell);
                }
            }
            Value::Array(values) => {
                for (index, column) in columns.iter().enumerate() {
                    let raw = values.get(index).unwrap_or(&Value::Null);
                    let mut cell = Cell { value: as_value(raw, column.fmt), formula: String::new() };
                    if column.fmt == NumFmt::Date {
                        if let CellValue::Text(text) = &cell.value {
                            if let Some(serial) = date_serial(text) {
                                cell.value = CellValue::Number(serial);
                            }
                        }
                    }
                    cells.push(cell);
                }
            }
            other => {
                for column in columns {
                    cells.push(Cell { value: as_value(other, column.fmt), formula: String::new() });
                }
            }
        }
        rows.push(Row { cells, kind: RowKind::Data });
    }
    rows
}

pub fn parse(raw: &Value) -> Result<Book, String> {
    let map = raw
        .as_object()
        .ok_or_else(|| "the workbook must be an object with a sheets list".to_string())?;
    let sheets_value = map
        .get("sheets")
        .ok_or_else(|| "a workbook needs a sheets list".to_string())?;
    let sheet_list = sheets_value
        .as_array()
        .ok_or_else(|| "sheets must be a list of sheet objects".to_string())?;
    if sheet_list.is_empty() {
        return Err("the workbook has no sheets".to_string());
    }
    let mut warnings = Vec::new();
    if sheet_list.len() > MAX_SHEETS {
        warnings.push(format!(
            "this workbook asked for {} sheets and {MAX_SHEETS} is the most that will be written",
            sheet_list.len()
        ));
    }
    let mut names: Vec<String> = Vec::new();
    let mut sheets = Vec::new();
    for (index, item) in sheet_list.iter().take(MAX_SHEETS).enumerate() {
        let sheet_map = item
            .as_object()
            .ok_or_else(|| "each sheet must be an object".to_string())?;
        let raw_name = text_of(sheet_map.get("name").unwrap_or(&Value::Null));
        let (name, warning) = sheet_name(&raw_name, index, &names);
        if let Some(warning) = warning {
            warnings.push(warning);
        }
        names.push(name.clone());
        let columns = columns_from(sheet_map.get("columns").unwrap_or(&Value::Null))?;
        let rows = rows_from(sheet_map.get("rows").unwrap_or(&Value::Null), &columns);
        if rows.len() >= MAX_ROWS {
            warnings.push(format!(
                "\"{name}\" reached {MAX_ROWS} rows, the most one sheet will be given - a second sheet is probably wanted"
            ));
        }
        let banded = sheet_map.get("banded").and_then(Value::as_bool).unwrap_or(true);
        let tab_color = sheet_map
            .get("tab_color")
            .or_else(|| sheet_map.get("tab"))
            .and_then(Value::as_str)
            .and_then(crate::deck::parse_colour)
            .unwrap_or_default();
        let chart = sheet_map.get("chart").and_then(|value| {
            let chart_map = value.as_object()?;
            let kind = ChartKind::from_name(
                chart_map
                    .get("kind")
                    .or_else(|| chart_map.get("type"))
                    .and_then(Value::as_str)
                    .unwrap_or("bar"),
            );
            let series = chart_map
                .get("series")
                .and_then(Value::as_array)
                .map(|list| {
                    list.iter()
                        .filter_map(|item| match item {
                            Value::Number(number) => number.as_u64().map(|n| n as usize),
                            Value::String(header) => columns
                                .iter()
                                .position(|column| column.header.eq_ignore_ascii_case(header.trim())),
                            _ => None,
                        })
                        .filter(|index| *index < columns.len())
                        .collect::<Vec<usize>>()
                })
                .unwrap_or_default();
            Some(Chart {
                kind,
                title: text_of(chart_map.get("title").unwrap_or(&Value::Null)),
                series,
            })
        });
        sheets.push(Sheet {
            name,
            columns,
            rows,
            note: text_of(sheet_map.get("note").unwrap_or(&Value::Null)),
            total: sheet_map.get("total").and_then(Value::as_bool).unwrap_or(false),
            freeze: sheet_map.get("freeze").and_then(Value::as_bool).unwrap_or(true),
            filter: sheet_map.get("filter").and_then(Value::as_bool).unwrap_or(true),
            banded,
            tab_color,
            merged: sheet_map
                .get("merged")
                .and_then(Value::as_array)
                .map(|list| {
                    list.iter()
                        .map(text_of)
                        .map(|range| range.trim().to_string())
                        .filter(|range| !range.is_empty())
                        .collect()
                })
                .unwrap_or_default(),
            chart,
            extras: Vec::new(),
            rels: Vec::new(),
            source: text_of(sheet_map.get("source").unwrap_or(&Value::Null)),
        });
    }
    let currency = map
        .get("currency")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| "£".to_string());
    let sources = map
        .get("sources")
        .and_then(Value::as_array)
        .map(|list| list.iter().map(text_of).filter(|text| !text.is_empty()).collect())
        .unwrap_or_default();
    let mut title = text_of(map.get("title").or_else(|| map.get("name")).unwrap_or(&Value::Null));
    if title.is_empty() {
        title = sheets[0].name.clone();
    }
    Ok(Book {
        title,
        sheets,
        workbook_type: text_of(map.get("workbook_type").unwrap_or(&Value::Null)),
        currency,
        author: text_of(map.get("author").unwrap_or(&Value::Null)),
        sources,
        parts: Vec::new(),
        rels: Vec::new(),
        workbook_rels: Vec::new(),
        warnings,
    })
}

// ---------------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------------

fn column_letter(index: usize) -> String {
    let mut number = index + 1;
    let mut out = String::new();
    while number > 0 {
        let remainder = (number - 1) % 26;
        out.insert(0, (b'A' + remainder as u8) as char);
        number = (number - 1) / 26;
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct StyleKey {
    num: NumFmt,
    bold: bool,
    italic: bool,
    fill: u8,
    border: u8,
}

impl Default for StyleKey {
    fn default() -> Self {
        Self { num: NumFmt::General, bold: false, italic: false, fill: 0, border: 0 }
    }
}

fn font_index(bold: bool, italic: bool) -> u8 {
    match (bold, italic) {
        (false, false) => 0,
        (true, false) => 1,
        (false, true) => 2,
        (true, true) => 3,
    }
}

struct Styles {
    /// Insertion order, because it is also the order `xml` writes the entries in:
    /// a cell names its style by position, so the two must not disagree.
    keys: Vec<StyleKey>,
}

impl Styles {
    fn new() -> Self {
        Self { keys: vec![StyleKey::default()] }
    }

    fn index(&mut self, key: StyleKey) -> usize {
        if let Some(index) = self.keys.iter().position(|existing| *existing == key) {
            return index;
        }
        self.keys.push(key);
        self.keys.len() - 1
    }

    fn xml(&self, currency: &str) -> String {
        let money_code = format!("&quot;{}&quot;#,##0.00", escape(currency));
        let mut xml = String::from(
            "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
             <styleSheet xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\">\
             <numFmts count=\"5\">\
             <numFmt numFmtId=\"164\" formatCode=\"",
        );
        xml.push_str(&money_code);
        xml.push_str(
            "\"/><numFmt numFmtId=\"165\" formatCode=\"0.00%\"/>\
             <numFmt numFmtId=\"166\" formatCode=\"yyyy-mm-dd\"/>\
             <numFmt numFmtId=\"167\" formatCode=\"#,##0\"/>\
             <numFmt numFmtId=\"168\" formatCode=\"#,##0.00\"/></numFmts>\
             <fonts count=\"4\">\
             <font><sz val=\"11\"/><name val=\"Calibri\"/><family val=\"2\"/></font>\
             <font><b/><sz val=\"11\"/><name val=\"Calibri\"/><family val=\"2\"/></font>\
             <font><i/><sz val=\"11\"/><name val=\"Calibri\"/><family val=\"2\"/></font>\
             <font><b/><i/><sz val=\"11\"/><name val=\"Calibri\"/><family val=\"2\"/></font>\
             </fonts>\
             <fills count=\"4\">\
             <fill><patternFill patternType=\"none\"/></fill>\
             <fill><patternFill patternType=\"gray125\"/></fill>\
             <fill><patternFill patternType=\"solid\"><fgColor rgb=\"FFE4EBF2\"/><bgColor indexed=\"64\"/></patternFill></fill>\
             <fill><patternFill patternType=\"solid\"><fgColor rgb=\"FFF6F8FA\"/><bgColor indexed=\"64\"/></patternFill></fill>\
             </fills>\
             <borders count=\"3\">\
             <border><left/><right/><top/><bottom/><diagonal/></border>\
             <border><left/><right/><top/><bottom style=\"thin\"><color rgb=\"FFCBD2D9\"/></bottom><diagonal/></border>\
             <border><left/><right/><top style=\"thin\"><color rgb=\"FF7B8794\"/></top><bottom/><diagonal/></border>\
             </borders>\
             <cellStyleXfs count=\"1\"><xf numFmtId=\"0\" fontId=\"0\" fillId=\"0\" borderId=\"0\"/></cellStyleXfs>\
             <cellXfs count=\"",
        );
        xml.push_str(&self.keys.len().to_string());
        xml.push_str("\">");
        for key in &self.keys {
            xml.push_str(&format!(
                "<xf numFmtId=\"{}\" fontId=\"{}\" fillId=\"{}\" borderId=\"{}\" xfId=\"0\"{}/>",
                key.num.id(),
                font_index(key.bold, key.italic),
                key.fill,
                key.border,
                if key.num.id() > 0 { " applyNumberFormat=\"1\"" } else { "" }
            ));
        }
        xml.push_str(
            "</cellXfs><cellStyles count=\"1\"><cellStyle name=\"Normal\" xfId=\"0\" builtinId=\"0\"/></cellStyles>\
             </styleSheet>",
        );
        xml
    }
}

fn cell_xml(reference: &str, cell: &Cell, style: usize, fmt: NumFmt) -> String {
    if cell.is_empty() {
        return String::new();
    }
    if !cell.formula.is_empty() {
        return format!(
            "<c r=\"{reference}\" s=\"{style}\"><f>{}</f></c>",
            escape(&cell.formula)
        );
    }
    match &cell.value {
        CellValue::Empty => String::new(),
        CellValue::Bool(value) => format!(
            "<c r=\"{reference}\" s=\"{style}\" t=\"b\"><v>{}</v></c>",
            if *value { 1 } else { 0 }
        ),
        CellValue::Number(number) => {
            let text = format_number(*number);
            let text = if fmt == NumFmt::Date {
                // A date is a serial; its own number, not a rounded one.
                format!("{}", number)
            } else {
                text
            };
            format!("<c r=\"{reference}\" s=\"{style}\"><v>{text}</v></c>")
        }
        CellValue::Text(text) => format!(
            "<c r=\"{reference}\" s=\"{style}\" t=\"inlineStr\"><is><t xml:space=\"preserve\">{}</t></is></c>",
            escape(text)
        ),
    }
}

fn sheet_xml(sheet: &Sheet, styles: &mut Styles, drawing_rid: Option<&str>) -> (String, String) {
    let columns = sheet.columns.len();
    let flow = sheet.flow();
    let last_row = flow.len() + 1;
    let dimension = format!("A1:{}{}", column_letter(columns.saturating_sub(1)), last_row.max(1));
    let mut xml = String::from(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
         <worksheet xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\" \
         xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\">",
    );
    if !sheet.tab_color.is_empty() {
        xml.push_str(&format!(
            "<sheetPr><tabColor rgb=\"FF{}\"/></sheetPr>",
            sheet.tab_color
        ));
    }
    xml.push_str(&format!("<dimension ref=\"{dimension}\"/>"));
    xml.push_str("<sheetViews><sheetView workbookViewId=\"0\">");
    if sheet.freeze {
        xml.push_str(
            "<pane ySplit=\"1\" topLeftCell=\"A2\" activePane=\"bottomLeft\" state=\"frozen\"/>\
             <selection pane=\"bottomLeft\" activeCell=\"A2\" sqref=\"A2\"/>",
        );
    }
    xml.push_str("</sheetView></sheetViews><sheetFormatPr defaultRowHeight=\"15\"/>");

    let widths = sheet.widths();
    let width = widths.iter().sum::<usize>();
    let _ = width;
    xml.push_str("<cols>");
    for (index, width) in widths.iter().enumerate() {
        xml.push_str(&format!(
            "<col min=\"{}\" max=\"{}\" width=\"{}\" customWidth=\"1\"/>",
            index + 1,
            index + 1,
            width
        ));
    }
    xml.push_str("</cols><sheetData>");

    // Header row.
    let header_style = styles.index(StyleKey { bold: true, fill: 2, ..StyleKey::default() });
    xml.push_str("<row r=\"1\">");
    for (index, column) in sheet.columns.iter().enumerate() {
        let cell = Cell { value: CellValue::Text(column.header.clone()), formula: String::new() };
        xml.push_str(&cell_xml(
            &format!("{}{}", column_letter(index), 1),
            &cell,
            header_style,
            NumFmt::General,
        ));
    }
    xml.push_str("</row>");

    for (row_index, row) in flow.iter().enumerate() {
        let number = row_index + 2;
        let banded = sheet.banded && row.kind == RowKind::Data && row_index % 2 == 1;
        xml.push_str(&format!("<row r=\"{number}\">"));
        for (index, column) in sheet.columns.iter().enumerate() {
            let cell = row.get(index);
            if cell.is_empty() {
                continue;
            }
            let fmt = column.fmt;
            let key = match row.kind {
                RowKind::Total => StyleKey {
                    num: fmt,
                    bold: true,
                    italic: false,
                    fill: 0,
                    border: 2,
                },
                RowKind::Note => StyleKey {
                    num: NumFmt::Text,
                    bold: false,
                    italic: true,
                    fill: 0,
                    border: 0,
                },
                RowKind::Data => StyleKey {
                    num: fmt,
                    bold: false,
                    italic: false,
                    fill: if banded { 3 } else { 0 },
                    border: 0,
                },
            };
            let style = styles.index(key);
            xml.push_str(&cell_xml(
                &format!("{}{}", column_letter(index), number),
                &cell,
                style,
                fmt,
            ));
        }
        xml.push_str("</row>");
    }
    xml.push_str("</sheetData>");
    if sheet.filter && !flow.is_empty() {
        xml.push_str(&format!(
            "<autoFilter ref=\"A1:{}{}\"/>",
            column_letter(columns.saturating_sub(1)),
            last_row
        ));
    }
    if !sheet.merged.is_empty() {
        xml.push_str(&format!("<mergeCells count=\"{}\">", sheet.merged.len()));
        for range in &sheet.merged {
            xml.push_str(&format!("<mergeCell ref=\"{}\"/>", escape(range)));
        }
        xml.push_str("</mergeCells>");
    }
    if let Some(rid) = drawing_rid {
        xml.push_str(&format!("<drawing r:id=\"{rid}\"/>"));
    }
    // Elements the model does not carry (a foreign drawing, a table part) go
    // back exactly as they were read, `r:id`s and all.
    for extra in &sheet.extras {
        xml.push_str(extra);
    }
    xml.push_str("</worksheet>");
    (sheet.name.clone(), xml)
}

/// A relationship id no kept relationship already uses.
fn free_rel_id(rels: &[(String, String, String)], prefix: &str) -> String {
    let mut number = 1;
    loop {
        let id = format!("{prefix}{number}");
        if !rels.iter().any(|(used, _, _)| *used == id) {
            return id;
        }
        number += 1;
    }
}

/// The fills a chart's series take, in order. Plain enough to read in print and
/// far enough apart to tell two bars apart.
const SERIES_COLOURS: [&str; 6] = ["1F4E79", "C0504D", "9BBB59", "8064A2", "4BACC6", "F79646"];

const CATEGORY_AXIS: u32 = 50001;
const VALUE_AXIS: u32 = 50002;

/// The two axes a bar or line chart needs. A pie has none.
fn chart_axes_xml() -> String {
    format!(
        "<c:catAx><c:axId val=\"{CATEGORY_AXIS}\"/><c:scaling><c:orientation val=\"minMax\"/></c:scaling>\
         <c:delete val=\"0\"/><c:axPos val=\"b\"/><c:crossAx val=\"{VALUE_AXIS}\"/></c:catAx>\
         <c:valAx><c:axId val=\"{VALUE_AXIS}\"/><c:scaling><c:orientation val=\"minMax\"/></c:scaling>\
         <c:delete val=\"0\"/><c:axPos val=\"l\"/><c:crossAx val=\"{CATEGORY_AXIS}\"/></c:valAx>"
    )
}

fn chart_series(sheet: &Sheet, chart: &Chart) -> Vec<usize> {
    if !chart.series.is_empty() {
        return chart.series.clone();
    }
    // Without a list, every column but the first is plotted: the first is what
    // the labels come from.
    (1..sheet.columns.len()).collect()
}

fn chart_title_xml(chart: &Chart) -> String {
    if chart.title.is_empty() {
        return String::new();
    }
    format!(
        "<c:title><c:tx><c:rich><a:bodyPr/><a:p><a:r><a:t>{}</a:t></a:r></a:p></c:rich></c:tx>\
         <c:overlay val=\"0\"/></c:title>",
        escape(&chart.title)
    )
}

/// Chart XML in the smallest shape a spreadsheet program will draw: one series
/// block per column, the first column as the categories.
fn chart_xml(sheet: &Sheet, chart: &Chart) -> String {
    let data_rows = sheet.data_rows().count();
    let last = data_rows + 1;
    let quoted = sheet.name.replace('\'', "''");
    let cat_ref = format!("'{quoted}'!$A$2:$A${last}");
    let columns = chart_series(sheet, chart);

    let mut series = String::new();
    for (order, index) in columns.iter().enumerate() {
        let letter = column_letter(*index);
        let name_ref = format!("'{quoted}'!${letter}$1");
        let values = format!("'{quoted}'!${letter}$2:${letter}${last}");
        let marker = if chart.kind == ChartKind::Line {
            "<c:marker><c:symbol val=\"circle\"/></c:marker>"
        } else {
            ""
        };
        // A series with no fill takes its colour from the workbook theme, and a
        // workbook written here has no theme part, so every viewer that fell
        // back to "no colour" drew an empty plot. Name the colour instead.
        let colour = SERIES_COLOURS[order % SERIES_COLOURS.len()];
        let paint = if chart.kind == ChartKind::Line {
            format!(
                "<c:spPr><a:ln w=\"28575\"><a:solidFill><a:srgbClr val=\"{colour}\"/>\
                 </a:solidFill></a:ln></c:spPr>"
            )
        } else {
            format!("<c:spPr><a:solidFill><a:srgbClr val=\"{colour}\"/></a:solidFill></c:spPr>")
        };
        series.push_str(&format!(
            "<c:ser><c:idx val=\"{order}\"/><c:order val=\"{order}\"/>\
             <c:tx><c:strRef><c:f>{}</c:f></c:strRef></c:tx>{paint}{marker}\
             <c:cat><c:strRef><c:f>{cat_ref}</c:f></c:strRef></c:cat>\
             <c:val><c:numRef><c:f>{values}</c:f></c:numRef></c:val></c:ser>",
            escape(&name_ref)
        ));
    }

    let title = chart_title_xml(chart);
    let plot = match chart.kind {
        ChartKind::Bar => format!(
            "<c:barChart><c:barDir val=\"col\"/><c:grouping val=\"clustered\"/>\
             <c:varyColors val=\"0\"/>{series}<c:gapWidth val=\"80\"/>\
             <c:axId val=\"{CATEGORY_AXIS}\"/><c:axId val=\"{VALUE_AXIS}\"/></c:barChart>{}",
            chart_axes_xml()
        ),
        ChartKind::Line => format!(
            "<c:lineChart><c:grouping val=\"standard\"/><c:varyColors val=\"0\"/>{series}\
             <c:axId val=\"{CATEGORY_AXIS}\"/><c:axId val=\"{VALUE_AXIS}\"/></c:lineChart>{}",
            chart_axes_xml()
        ),
        ChartKind::Pie => format!("<c:pieChart><c:varyColors val=\"1\"/>{series}</c:pieChart>"),
    };

    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
         <c:chartSpace xmlns:c=\"http://schemas.openxmlformats.org/drawingml/2006/chart\" \
         xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" \
         xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\">\
         <c:chart>{title}<c:plotArea><c:layout/>{plot}</c:plotArea>\
         <c:plotVisOnly val=\"1\"/></c:chart></c:chartSpace>"
    )
}

/// Anchored one blank column to the right of the table, so the drawing never
/// covers a cell the sheet draws. `columns` is how many columns the sheet uses.
fn chart_drawing_xml(rid: &str, name: &str, columns: usize) -> String {
    let from = columns + 1;
    // Five columns of a default width is what still fits an A4 page beside a
    // three column table, so a chart is not cut in half when the sheet is
    // exported to PDF.
    let to = from + 5;
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
         <xdr:wsDr xmlns:xdr=\"http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing\" \
         xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\">\
         <xdr:twoCellAnchor><xdr:from><xdr:col>{from}</xdr:col><xdr:colOff>0</xdr:colOff>\
         <xdr:row>0</xdr:row><xdr:rowOff>0</xdr:rowOff></xdr:from>\
         <xdr:to><xdr:col>{to}</xdr:col><xdr:colOff>0</xdr:colOff>\
         <xdr:row>16</xdr:row><xdr:rowOff>0</xdr:rowOff></xdr:to>\
         <xdr:graphicFrame macro=\"\"><xdr:nvGraphicFramePr>\
         <xdr:cNvPr id=\"2\" name=\"{}\"/><xdr:cNvGraphicFramePr/></xdr:nvGraphicFramePr>\
         <xdr:xfrm><a:off x=\"0\" y=\"0\"/><a:ext cx=\"0\" cy=\"0\"/></xdr:xfrm>\
         <a:graphic><a:graphicData uri=\"http://schemas.openxmlformats.org/drawingml/2006/chart\">\
         <c:chart xmlns:c=\"http://schemas.openxmlformats.org/drawingml/2006/chart\" \
         xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" \
         r:id=\"{rid}\"/></a:graphicData></a:graphic></xdr:graphicFrame>\
         <xdr:clientData/></xdr:twoCellAnchor></xdr:wsDr>",
        escape(name)
    )
}

fn workbook_xml(book: &Book) -> String {
    let mut xml = String::from(
        "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n\
         <workbook xmlns=\"http://schemas.openxmlformats.org/spreadsheetml/2006/main\" \
         xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\">\
         <workbookPr/>\
         <bookViews><workbookView xWindow=\"0\" yWindow=\"0\" windowWidth=\"24000\" windowHeight=\"14000\"/></bookViews>\
         <sheets>",
    );
    for (index, sheet) in book.sheets.iter().enumerate() {
        xml.push_str(&format!(
            "<sheet name=\"{}\" sheetId=\"{}\" r:id=\"rId{}\"/>",
            escape(&sheet.name),
            index + 1,
            index + 1
        ));
    }
    xml.push_str(
        "</sheets><calcPr calcId=\"191029\" fullCalcOnLoad=\"1\"/></workbook>",
    );
    xml
}

/// Read a `.xlsx` back into this model. The first row becomes the columns and
/// formulas keep their text; a workbook with charts, merged cells or pivots is
/// refused rather than rewritten without them.
pub fn read(path: &Path) -> Result<Book, String> {
    crate::workbook_read::read(path)
}

pub fn build(book: &Book) -> Package {
    let mut package = Package::new();
    package.add_rels(
        "",
        &[
            ("rId1".into(), rel::OFFICE_DOCUMENT.into(), "xl/workbook.xml".into()),
            ("rId2".into(), rel::CORE_PROPERTIES.into(), "docProps/core.xml".into()),
            ("rId3".into(), rel::EXTENDED_PROPERTIES.into(), "docProps/app.xml".into()),
        ],
    );
    package.add_part("docProps/core.xml", CT_CORE, props::core_xml(&book.title, &book.author));
    package.add_part(
        "docProps/app.xml",
        CT_APP,
        props::app_xml("Microsoft Excel", book.sheets.len()),
    );
    package.add_part("xl/workbook.xml", CT_WORKBOOK, workbook_xml(book));

    let mut styles = Styles::new();
    let mut sheet_parts = Vec::new();
    let mut sheet_rels: Vec<Vec<(String, String, String)>> = Vec::new();
    for (index, sheet) in book.sheets.iter().enumerate() {
        let mut rels = sheet.rels.clone();
        let drawing_rid = if sheet.chart.is_some() {
            let id = free_rel_id(&rels, "rIdLoader");
            rels.push((
                id.clone(),
                rel::DRAWING.to_string(),
                format!("../drawings/loader{}.xml", index + 1),
            ));
            Some(id)
        } else {
            None
        };
        let (name, xml) = sheet_xml(sheet, &mut styles, drawing_rid.as_deref());
        sheet_parts.push((name, xml));
        sheet_rels.push(rels);
    }
    package.add_part("xl/styles.xml", CT_XL_STYLES, styles.xml(&book.currency));

    let mut relationships = Vec::new();
    for (index, (_, xml)) in sheet_parts.iter().enumerate() {
        let part = format!("worksheets/sheet{}.xml", index + 1);
        relationships.push((format!("rId{}", index + 1), rel::WORKSHEET.to_string(), part.clone()));
        package.add_part(&format!("xl/{part}"), CT_WORKSHEET, xml.clone());
        if !sheet_rels[index].is_empty() {
            package.add_rels(&format!("xl/{part}"), &sheet_rels[index]);
        }
        if let Some(chart) = &book.sheets[index].chart {
            let number = index + 1;
            package.add_part(
                &format!("xl/charts/loader{number}.xml"),
                CT_CHART,
                chart_xml(&book.sheets[index], chart),
            );
            package.add_part(
                &format!("xl/drawings/loader{number}.xml"),
                CT_DRAWING,
                chart_drawing_xml("rId1", "Chart 1", book.sheets[index].columns.len()),
            );
            package.add_rels(
                &format!("xl/drawings/loader{number}.xml"),
                &[(
                    "rId1".to_string(),
                    rel::CHART.to_string(),
                    format!("../charts/loader{number}.xml"),
                )],
            );
        }
    }
    relationships.push((
        format!("rId{}", sheet_parts.len() + 1),
        rel::STYLES.to_string(),
        "styles.xml".to_string(),
    ));
    // The workbook's own foreign relationships, given ids that cannot collide
    // with the ones above; nothing this build writes points at them.
    for (index, (_, kind, target)) in book.workbook_rels.iter().enumerate() {
        relationships.push((
            format!("rIdKeep{}", index + 1),
            kind.clone(),
            target.clone(),
        ));
    }
    package.add_rels("xl/workbook.xml", &relationships);

    // Kept parts and their relationships, byte for byte.
    for (name, content_type, bytes) in &book.parts {
        package.add_part(name, content_type, bytes.clone());
    }
    for (name, bytes) in &book.rels {
        package.add_raw_part(name, bytes.clone());
    }
    package
}

pub fn write(book: &Book, path: &Path) -> Result<Written, String> {
    let package = build(book);
    write_checked(&package, path, "workbook")?;
    let bytes = std::fs::metadata(path).map(|meta| meta.len()).unwrap_or(0);
    Ok(Written {
        sheets: book.sheets.iter().map(|sheet| sheet.name.clone()).collect(),
        rows: book.sheets.iter().map(|sheet| sheet.data_rows().count()).sum(),
        bytes,
        outline: book
            .sheets
            .iter()
            .map(|sheet| {
                format!(
                    "{}: {} columns x {} rows",
                    sheet.name,
                    sheet.columns.len(),
                    sheet.data_rows().count()
                )
            })
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn book() -> Book {
        parse(&json!({
            "path": "budget.xlsx",
            "workbook_type": "budget",
            "sheets": [{
                "name": "Q3/Budget",
                "columns": ["Item", "Budget", "Actual", {"header": "Variance", "formula": "B{r}-C{r}"}],
                "rows": [["Hosting", "1200", "1350"], {"Item": "Design", "Budget": 4000, "Actual": 3800}],
                "total": true,
                "note": "Estimates."
            }]
        }))
        .unwrap()
    }

    #[test]
    fn a_sheet_name_excel_refuses_is_sanitised() {
        assert_eq!(book().sheets[0].name, "Q3-Budget");
    }

    #[test]
    fn a_number_in_texts_clothing_becomes_a_number() {
        let value = as_value(&json!("£1,200.50"), NumFmt::Money);
        assert_eq!(value, CellValue::Number(1200.5));
    }

    #[test]
    fn a_percentage_above_one_is_read_as_a_percentage() {
        assert_eq!(as_value(&json!(12), NumFmt::Percent), CellValue::Number(0.12));
        assert_eq!(as_value(&json!(0.12), NumFmt::Percent), CellValue::Number(0.12));
    }

    #[test]
    fn a_header_names_its_own_format() {
        assert_eq!(guess_format("Amount"), NumFmt::Money);
        assert_eq!(guess_format("Margin %"), NumFmt::Percent);
        assert_eq!(guess_format("Due date"), NumFmt::Date);
        assert_eq!(guess_format("Invoice"), NumFmt::Text);
        assert_eq!(guess_format("Notes"), NumFmt::Text);
    }

    #[test]
    fn the_total_row_adds_the_numeric_columns() {
        let book = book();
        let sheet = &book.sheets[0];
        let total = sheet.total_row().unwrap();
        assert_eq!(total.cells[0].value, CellValue::Text(TOTAL_LABEL.into()));
        assert_eq!(total.cells[1].formula, "SUM(B2:B3)");
        assert_eq!(total.cells[3].formula, "B4-C4");
    }

    #[test]
    fn the_written_package_holds_together() {
        let root = std::env::temp_dir().join(format!("jynuu-book-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("budget.xlsx");
        let written = write(&book(), &path).unwrap();
        assert_eq!(written.rows, 2);
        assert!(crate::ooxml::problems(&path).is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }
}
