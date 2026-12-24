//! Verification: whether the work did what it claimed, in four steps down.
//!
//! The acceptance ladder answers one question - is the environment in the state
//! the call implied? That is L1. It cannot answer the three that follow, and a
//! tool that returned `Ok` is not an answer to any of them:
//!
//! - **L1 execution** - did the thing happen? A file exists, a line is last, a
//!   path is gone. `acceptance.rs` owns this; the finding here only reads what
//!   it recorded.
//! - **L2 content** - does the file hold what the request asked it to hold? The
//!   check is derived from the call's own parameters, read back from the file:
//!   the text `write` wrote is in the file, each heading the document spec
//!   carried is in the document, each sheet name and column header is in the
//!   workbook.
//! - **L3 functional** - does the output work? A `.docx`, `.xlsx` or `.pptx` is
//!   opened again as its own format, a PDF is checked for its header and
//!   trailer. A text file has no behaviour to test, and says so instead of
//!   passing.
//! - **L4 task** - does the finished work satisfy what the request asked for?
//!   `verify_task` puts each requirement against the findings of the steps and
//!   deliverables that serve it. A requirement is never satisfied because a
//!   tool returned success.
//!
//! Three rules, the same ones the rest of the harness is built on:
//!
//! - **A check that cannot be performed is not a pass.** It is `Skipped` (with
//!   the reason) or `Unverified`, and the report counts them apart.
//! - **Deterministic first.** No model call is made here. A semantic judgement
//!   would need one, and a model certifying its own output is the weakest check
//!   there is; that is a later layer, not this one.
//! - **Read, do not trust.** Every passing finding names what was read and where
//!   it lives, so a reader can go and look.

use jynuu_office::{deck_read, document, workbook};
use jynuu_protocol::{PlanStep, StepStatus};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// How much of one piece of evidence is kept in a report.
const EVIDENCE_CHARS: usize = 160;

/// How many missing items one finding names before it says "and N more".
const NAMED_MISSING: usize = 3;

/// Which step of the ladder decided something.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Level {
    /// The environment is in the state the call implied.
    Execution,
    /// The output holds what the call said it would.
    Content,
    /// The output opens, parses and works.
    Functional,
    /// The finished work satisfies what the request asked for.
    Task,
}

impl Level {
    /// The short name the run's own records already use for L1.
    pub fn code(self) -> &'static str {
        match self {
            Self::Execution => "l1",
            Self::Content => "l2",
            Self::Functional => "l3",
            Self::Task => "l4",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Execution => "L1 Execution",
            Self::Content => "L2 Content",
            Self::Functional => "L3 Functional",
            Self::Task => "L4 Task",
        }
    }

    /// The four levels, in order, for a report that prints them all.
    pub const ALL: [Level; 4] = [Level::Execution, Level::Content, Level::Functional, Level::Task];
}

/// The outcome of one check. `Skipped` and `Unverified` are not `Passed`: a
/// check that did not run cannot confirm anything.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Passed,
    Failed,
    /// The outcome is unknown: nothing checked it, or it did not run.
    Unverified,
    /// The check could not be made at all (the path escapes, the file type has
    /// no reader).
    Blocked,
    /// The check was not needed for this call, and the reason is recorded.
    Skipped,
}

impl Status {
    pub fn label(self) -> &'static str {
        match self {
            Self::Passed => "passed",
            Self::Failed => "failed",
            Self::Unverified => "unverified",
            Self::Blocked => "blocked",
            Self::Skipped => "skipped",
        }
    }

    /// Whether this status is evidence that something is wrong, as opposed to
    /// evidence that is missing.
    pub fn is_failure(self) -> bool {
        matches!(self, Self::Failed | Self::Blocked)
    }
}

/// What one check read, and where.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Evidence {
    /// The reader: `acceptance probe`, `file`, `docx reader`, `command`.
    pub source: String,
    pub description: String,
    /// The path or command this came from, so a reader can look again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
}

impl Evidence {
    fn new(source: &str, description: impl Into<String>, reference: Option<String>) -> Self {
        Self {
            source: source.to_string(),
            description: clip(&description.into(), EVIDENCE_CHARS),
            reference,
        }
    }
}

/// One check's verdict, with the evidence it read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Finding {
    pub level: Level,
    pub status: Status,
    /// The step this was checked for, by the plan's numbering.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action: Option<usize>,
    /// The file it is about, when it is about one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    pub explanation: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidence: Vec<Evidence>,
}

impl Finding {
    fn new(level: Level, status: Status, action: Option<usize>, path: Option<String>) -> Self {
        Self { level, status, action, path, explanation: String::new(), evidence: Vec::new() }
    }

    fn said(mut self, explanation: impl Into<String>) -> Self {
        self.explanation = clip(&explanation.into(), EVIDENCE_CHARS);
        self
    }

    fn saw(mut self, source: &str, description: impl Into<String>, reference: Option<String>) -> Self {
        self.evidence.push(Evidence::new(source, description, reference));
        self
    }
}

fn param<'a>(params: &'a Value, key: &str) -> Option<&'a str> {
    params.get(key).and_then(Value::as_str).map(str::trim).filter(|value| !value.is_empty())
}

/// The path a step names, as the plan wrote it.
fn named_path(step: &PlanStep) -> Option<String> {
    ["path", "source", "destination"]
        .iter()
        .find_map(|key| param(&step.parameters, key))
        .map(str::to_string)
}

fn resolve(workspace: &Path, raw: &str) -> Result<PathBuf, String> {
    crate::tools::sandbox::resolve_workspace(workspace, raw).map_err(|error| error.to_string())
}

/// Verify one finished action at every level that applies to it.
///
/// Three findings always come back, one per level below the task, so a reader
/// can see what was checked, what passed and what was skipped rather than a
/// single word that hides all three.
pub fn findings_for(step: &PlanStep, workspace: &Path) -> Vec<Finding> {
    let action = Some(step.number);
    let path = named_path(step).filter(|raw| !crate::bindings::has_reference(&Value::String(raw.clone())));
    // A path a deletion names is a file that is meant to be gone: L1 checks
    // that it is, and there is nothing left to read, so the two levels above
    // are about no file at all rather than about an unchecked one.
    let readable = match step.tool.as_deref() {
        Some("delete_file") | Some("delete_folder") | Some("move_file") => None,
        _ => path.clone(),
    };
    vec![
        execution(step, action, path),
        content(step, workspace, action, readable.clone()),
        functional(step, workspace, action, readable),
    ]
}

/// L1: what `acceptance.rs` already read.
fn execution(step: &PlanStep, action: Option<usize>, path: Option<String>) -> Finding {
    let finding = Finding::new(Level::Execution, Status::Unverified, action, path);
    match step.status {
        StepStatus::Done => match step.verification.as_deref() {
            Some(level) if level != "none" => finding
                .said(format!(
                    "{level} passed: {}",
                    step.evidence.as_deref().unwrap_or("the environment agreed")
                ))
                .saw(
                    "acceptance probe",
                    step.evidence.clone().unwrap_or_else(|| "the environment agreed".into()),
                    named_path(step),
                )
                .with_status(Status::Passed),
            _ => finding.said("the tool reported success; nothing in the environment was checked"),
        },
        StepStatus::Failed => finding
            .said(
                step.error
                    .clone()
                    .or_else(|| step.evidence.clone())
                    .unwrap_or_else(|| "the call failed".into()),
            )
            .saw(
                "acceptance probe",
                step.error.clone().unwrap_or_else(|| "the call failed".into()),
                named_path(step),
            )
            .with_status(Status::Failed),
        other => finding.said(format!("it did not finish (it is {other:?})")),
    }
}

impl Finding {
    fn with_status(mut self, status: Status) -> Self {
        self.status = status;
        self
    }
}

/// L2: does the output hold what the call said it would?
///
/// The expectation comes from the call's own parameters, so no model is asked
/// what "correct" means. A call that carries no content claim - a read, a
/// listing, a delete - is `Skipped` with the reason, never `Passed`.
fn content(step: &PlanStep, workspace: &Path, action: Option<usize>, path: Option<String>) -> Finding {
    let finding = Finding::new(Level::Content, Status::Skipped, action, path.clone());
    if step.status != StepStatus::Done {
        return finding.said("it did not finish, so there is no content to read");
    }
    let Some(tool) = step.tool.as_deref() else {
        return finding.said("the answer step writes its text in the reply, not in a file");
    };
    if tool == "organize_files" {
        if step.parameters.get("dry_run").and_then(Value::as_bool).unwrap_or(false) {
            return finding.said("a dry-run preview changes nothing on disk to read back");
        }
        let reference = Some(crate::tools::organize::LAST_MANIFEST_REL.to_string());
        return match crate::tools::organize::probe_manifest_moves(workspace) {
            Ok(evidence) => finding
                .with_status(Status::Passed)
                .said(evidence.clone())
                .saw("undo manifest", evidence, reference),
            Err(reason) => finding
                .with_status(Status::Failed)
                .said(reason.clone())
                .saw("undo manifest", reason, reference),
        };
    }
    let Some(raw) = path.clone() else {
        return match tool {
            "shell" => finding.said("a command writes what it likes; nothing here says what to expect"),
            _ => finding.said("this call names no file"),
        };
    };
    let Ok(resolved) = resolve(workspace, &raw) else {
        return finding
            .with_status(Status::Blocked)
            .said(format!("{raw} is outside the workspace"));
    };

    match tool {
        "write" => {
            let Some(body) = param(&step.parameters, "content") else {
                return finding.said("the call carried no body to look for");
            };
            let text = match std::fs::read_to_string(&resolved) {
                Ok(text) => text,
                Err(error) => {
                    return finding
                        .with_status(Status::Failed)
                        .said(format!("{raw} could not be read as text ({error})"));
                }
            };
            if text.contains(body) {
                finding
                    .with_status(Status::Passed)
                    .said("the file holds the text it was written with")
                    .saw("file", format!("{raw} contains the {} characters it was given", body.chars().count()), Some(raw.clone()))
            } else {
                finding
                    .with_status(Status::Failed)
                    .said(format!("{raw} does not hold the text it was written with"))
                    .saw("file", format!("{} characters read back", text.chars().count()), Some(raw.clone()))
            }
        }
        "append_line" => {
            let Some(line) = param(&step.parameters, "line") else {
                return finding.said("the call carried no line to look for");
            };
            let text = match std::fs::read_to_string(&resolved) {
                Ok(text) => text,
                Err(error) => {
                    return finding
                        .with_status(Status::Failed)
                        .said(format!("{raw} could not be read as text ({error})"));
                }
            };
            let count = text.lines().filter(|candidate| candidate.trim_end() == line.trim_end()).count();
            if count == 1 {
                finding
                    .with_status(Status::Passed)
                    .said("the line is in the file once")
                    .saw("file", format!("{raw} holds the line once"), Some(raw.clone()))
            } else {
                finding
                    .with_status(Status::Failed)
                    .said(if count == 0 {
                        format!("{raw} does not hold the line")
                    } else {
                        format!("{raw} holds the line {count} times")
                    })
                    .saw("file", format!("{count} matching line(s)"), Some(raw.clone()))
            }
        }
        "edit" => {
            let Some(new) = param(&step.parameters, "newString") else {
                return finding.said("a deletion has nothing to look for beyond the removal L1 checked");
            };
            match std::fs::read_to_string(&resolved) {
                Ok(text) if text.contains(new) => finding
                    .with_status(Status::Passed)
                    .said("the new text is in the file")
                    .saw("file", "the replacement is present", Some(raw.clone())),
                Ok(_) => finding
                    .with_status(Status::Failed)
                    .said(format!("{raw} does not hold the new text"))
                    .saw("file", "the replacement is missing", Some(raw.clone())),
                Err(error) => finding
                    .with_status(Status::Failed)
                    .said(format!("{raw} could not be read as text ({error})")),
            }
        }
        "create_document" | "revise_document" => document_content(&resolved, &raw, step, finding),
        "create_presentation" => deck_content(&resolved, &raw, step, finding),
        "create_spreadsheet" => workbook_content(&resolved, &raw, step, finding),
        "export_pdf" => match std::fs::read(&resolved) {
            Ok(bytes) => {
                let head = bytes.starts_with(b"%PDF-");
                let tail = bytes.windows(5).rev().take(1024).any(|window| window == b"%%EOF");
                if head && tail {
                    finding
                        .with_status(Status::Passed)
                        .said("the file starts with %PDF- and ends with %%EOF")
                        .saw("file", format!("{} bytes, header and trailer present", bytes.len()), Some(raw.clone()))
                } else {
                    finding
                        .with_status(Status::Failed)
                        .said("the file is not a whole PDF")
                        .saw("file", format!("header {head}, trailer {tail}"), Some(raw.clone()))
                }
            }
            Err(error) => finding
                .with_status(Status::Failed)
                .said(format!("{raw} could not be read ({error})")),
        },
        _ => finding.said("no content rule for this call"),
    }
}

/// Every text a document spec asked for, and whether the document holds it.
fn document_content(resolved: &Path, raw: &str, step: &PlanStep, finding: Finding) -> Finding {
    let expected = spec_texts(&step.parameters, &["blocks", "sections"], &["path", "image", "alt", "kind", "level", "width", "number"]);
    if expected.is_empty() {
        return finding.said("the call carried no text to look for");
    }
    let doc = match document::read(resolved) {
        Ok(doc) => doc,
        Err(error) => {
            return finding
                .with_status(Status::Failed)
                .said(format!("{raw} could not be read as a document ({error})"));
        }
    };
    let mut haystack = String::new();
    for block in &doc.blocks {
        haystack.push_str(&block.text);
        haystack.push('\n');
        haystack.push_str(&block.caption);
        haystack.push_str(&block.attribution);
        for item in block.items.iter().chain(block.headers.iter()).chain(block.rows.iter().flatten()) {
            haystack.push_str(item);
            haystack.push('\n');
        }
    }
    haystack.push_str(&doc.title);
    haystack.push_str(&doc.subtitle);
    let missing: Vec<String> = expected.iter().filter(|text| !haystack.contains(text.as_str())).cloned().collect();
    if missing.is_empty() {
        finding
            .with_status(Status::Passed)
            .said(format!("all {} piece(s) of the spec are in the document", expected.len()))
            .saw("docx reader", format!("{} blocks read back", doc.blocks.len()), Some(raw.to_string()))
    } else {
        finding
            .with_status(Status::Failed)
            .said(format!("{} of {} pieces are missing: {}", missing.len(), expected.len(), name(&missing)))
            .saw("docx reader", format!("read {} blocks back", doc.blocks.len()), Some(raw.to_string()))
    }
}

/// Each slide title the deck spec asked for, and whether the deck holds it.
fn deck_content(resolved: &Path, raw: &str, step: &PlanStep, finding: Finding) -> Finding {
    let expected = spec_texts(&step.parameters, &["slides"], &["layout", "kicker", "image", "alt", "notes", "theme"]);
    let titles: Vec<String> = step
        .parameters
        .get("slides")
        .and_then(Value::as_array)
        .map(|slides| {
            slides
                .iter()
                .filter_map(|slide| slide.get("title").and_then(Value::as_str))
                .map(|title| title.trim().to_string())
                .filter(|title| !title.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let deck = match deck_read::read(resolved) {
        Ok(deck) => deck,
        Err(error) => {
            return finding
                .with_status(Status::Failed)
                .said(format!("{raw} could not be read as a deck ({error})"));
        }
    };
    if titles.is_empty() {
        return finding
            .with_status(Status::Passed)
            .said(format!("the deck has {} slides", deck.slides.len()))
            .saw("pptx reader", format!("{} slides", deck.slides.len()), Some(raw.to_string()));
    }
    let missing: Vec<String> = titles
        .iter()
        .filter(|title| !deck.slides.iter().any(|slide| slide.title.trim() == title.as_str()))
        .cloned()
        .collect();
    if missing.is_empty() {
        finding
            .with_status(Status::Passed)
            .said(format!("all {} slide titles are in the deck", titles.len()))
            .saw("pptx reader", format!("{} slides read back", deck.slides.len()), Some(raw.to_string()))
    } else {
        let _ = expected;
        finding
            .with_status(Status::Failed)
            .said(format!("{} slide title(s) are missing: {}", missing.len(), name(&missing)))
            .saw("pptx reader", format!("{} slides read back", deck.slides.len()), Some(raw.to_string()))
    }
}

/// Each sheet name and column header the workbook spec asked for.
fn workbook_content(resolved: &Path, raw: &str, step: &PlanStep, finding: Finding) -> Finding {
    let sheets: Vec<(String, Vec<String>)> = step
        .parameters
        .get("sheets")
        .and_then(Value::as_array)
        .map(|sheets| {
            sheets
                .iter()
                .filter_map(|sheet| {
                    let name = sheet.get("name").and_then(Value::as_str)?.trim().to_string();
                    let headers = sheet
                        .get("columns")
                        .and_then(Value::as_array)
                        .map(|columns| {
                            columns
                                .iter()
                                .filter_map(|column| match column {
                                    Value::String(header) => Some(header.trim().to_string()),
                                    other => other.get("header").and_then(Value::as_str).map(|h| h.trim().to_string()),
                                })
                                .filter(|header| !header.is_empty())
                                .collect()
                        })
                        .unwrap_or_default();
                    Some((name, headers))
                })
                .collect()
        })
        .unwrap_or_default();
    let book = match workbook::read(resolved) {
        Ok(book) => book,
        Err(error) => {
            return finding
                .with_status(Status::Failed)
                .said(format!("{raw} could not be read as a workbook ({error})"));
        }
    };
    let mut missing: Vec<String> = Vec::new();
    for (name, headers) in &sheets {
        let Some(sheet) = book.sheets.iter().find(|sheet| sheet.name.trim() == name.as_str()) else {
            missing.push(format!("sheet {name}"));
            continue;
        };
        for header in headers {
            if !sheet.columns.iter().any(|column| column.header.trim() == header.as_str()) {
                missing.push(format!("{name}!{header}"));
            }
        }
    }
    if missing.is_empty() {
        finding
            .with_status(Status::Passed)
            .said(format!("all {} sheet(s) and their columns are in the workbook", sheets.len()))
            .saw("xlsx reader", format!("{} sheet(s) read back", book.sheets.len()), Some(raw.to_string()))
    } else {
        finding
            .with_status(Status::Failed)
            .said(format!("the workbook is missing: {}", name(&missing)))
            .saw("xlsx reader", format!("{} sheet(s) read back", book.sheets.len()), Some(raw.to_string()))
    }
}

/// L3: does the output open and work as its own format?
fn functional(step: &PlanStep, workspace: &Path, action: Option<usize>, path: Option<String>) -> Finding {
    let finding = Finding::new(Level::Functional, Status::Skipped, action, path.clone());
    if step.status != StepStatus::Done {
        return finding.said("it did not finish, so there is nothing to open");
    }
    let Some(raw) = path else {
        return finding.said("this call produced no file to open");
    };
    let Ok(resolved) = resolve(workspace, &raw) else {
        return finding.with_status(Status::Blocked).said(format!("{raw} is outside the workspace"));
    };
    let extension = raw.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    match extension.as_str() {
        "docx" => match document::read(&resolved) {
            Ok(doc) => finding
                .with_status(Status::Passed)
                .said(format!("it opens as a document, {} block(s)", doc.blocks.len()))
                .saw("docx reader", format!("{} block(s), title {:?}", doc.blocks.len(), doc.title), Some(raw)),
            Err(error) => finding
                .with_status(Status::Failed)
                .said(format!("it does not open as a document ({error})"))
                .saw("docx reader", error, Some(raw)),
        },
        "xlsx" => match workbook::read(&resolved) {
            Ok(book) => finding
                .with_status(Status::Passed)
                .said(format!("it opens as a workbook, {} sheet(s)", book.sheets.len()))
                .saw("xlsx reader", format!("{} sheet(s)", book.sheets.len()), Some(raw)),
            Err(error) => finding
                .with_status(Status::Failed)
                .said(format!("it does not open as a workbook ({error})"))
                .saw("xlsx reader", error, Some(raw)),
        },
        "pptx" => match deck_read::read(&resolved) {
            Ok(deck) => finding
                .with_status(Status::Passed)
                .said(format!("it opens as a deck, {} slide(s)", deck.slides.len()))
                .saw("pptx reader", format!("{} slide(s)", deck.slides.len()), Some(raw)),
            Err(error) => finding
                .with_status(Status::Failed)
                .said(format!("it does not open as a deck ({error})"))
                .saw("pptx reader", error, Some(raw)),
        },
        "pdf" => match std::fs::read(&resolved) {
            Ok(bytes) if bytes.starts_with(b"%PDF-") => finding
                .with_status(Status::Passed)
                .said("it opens as a PDF")
                .saw("file", format!("{} bytes, %PDF- header", bytes.len()), Some(raw)),
            Ok(_) => finding.with_status(Status::Failed).said("it is not a PDF").saw("file", "no %PDF- header", Some(raw)),
            Err(error) => finding.with_status(Status::Failed).said(format!("{raw} could not be read ({error})")),
        },
        _ => finding.said(
            "a text file has no behaviour to test; L1 and L2 are the checks it can have",
        ),
    }
}

/// Every string a spec carried under these keys, minus the ones that are not
/// content (a path, an image, a layout name).
fn spec_texts(params: &Value, keys: &[&str], skip: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    for key in keys {
        if let Some(value) = params.get(*key) {
            collect_text(value, skip, &mut out);
        }
    }
    out.retain(|text| !text.trim().is_empty());
    out.sort();
    out.dedup();
    out
}

fn collect_text(value: &Value, skip: &[&str], out: &mut Vec<String>) {
    match value {
        Value::String(text) => out.push(text.clone()),
        Value::Array(items) => items.iter().for_each(|item| collect_text(item, skip, out)),
        Value::Object(map) => {
            for (key, item) in map {
                if skip.contains(&key.as_str()) {
                    continue;
                }
                collect_text(item, skip, out);
            }
        }
        _ => {}
    }
}

fn name(items: &[String]) -> String {
    let named: Vec<String> = items.iter().take(NAMED_MISSING).map(|item| format!("\"{}\"", clip(item, 40))).collect();
    let rest = items.len().saturating_sub(NAMED_MISSING);
    let tail = if rest > 0 { format!(" and {rest} more") } else { String::new() };
    format!("{}{tail}", named.join(", "))
}

/// How one level did across a whole run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LevelReport {
    pub level: Level,
    pub passed: usize,
    pub failed: usize,
    pub unverified: usize,
    pub skipped: usize,
}

impl LevelReport {
    fn count(&mut self, status: Status) {
        match status {
            Status::Passed => self.passed += 1,
            Status::Failed | Status::Blocked => self.failed += 1,
            Status::Unverified => self.unverified += 1,
            Status::Skipped => self.skipped += 1,
        }
    }

    /// The line the report prints, with the parts that did not happen named.
    pub fn line(&self) -> String {
        let mut parts = vec![format!("{} passed", self.passed)];
        if self.failed > 0 {
            parts.push(format!("{} failed", self.failed));
        }
        if self.unverified > 0 {
            parts.push(format!("{} unverified", self.unverified));
        }
        if self.skipped > 0 {
            parts.push(format!("{} skipped", self.skipped));
        }
        format!("{}: {}", self.level.label(), parts.join(", "))
    }
}

/// One requirement, against the findings of the work that serves it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequirementCheck {
    pub id: usize,
    pub text: String,
    pub status: Status,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidence: Vec<String>,
}

/// The whole run, as verification sees it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskVerification {
    pub requirements: Vec<RequirementCheck>,
    pub levels: Vec<LevelReport>,
    /// `Passed` only when every requirement is satisfied.
    pub verdict: Status,
}

impl TaskVerification {
    pub fn satisfied(&self) -> usize {
        self.requirements.iter().filter(|item| item.status == Status::Passed).count()
    }

    pub fn outstanding(&self) -> Vec<&RequirementCheck> {
        self.requirements.iter().filter(|item| item.status != Status::Passed).collect()
    }

    /// The block the report appends. Compact on purpose: a local model reads it
    /// back too, and a reader wants the counts and the gaps, not a transcript.
    pub fn render(&self) -> String {
        if self.requirements.is_empty() && self.levels.iter().all(|level| level.passed + level.failed + level.unverified + level.skipped == 0)
        {
            return String::new();
        }
        let mut out = String::from("\nVerification:");
        for level in &self.levels {
            if level.level == Level::Task {
                continue;
            }
            if level.passed + level.failed + level.unverified + level.skipped == 0 {
                continue;
            }
            out.push_str(&format!("\n- {}", level.line()));
        }
        let task = self.levels.iter().find(|level| level.level == Level::Task);
        let total = self.requirements.len();
        if total > 0 {
            out.push_str(&format!(
                "\n- {}: {} of {total} requirement(s) satisfied",
                Level::Task.label(),
                self.satisfied()
            ));
        }
        let _ = task;
        let outstanding = self.outstanding();
        if !outstanding.is_empty() {
            let named: Vec<String> = outstanding
                .iter()
                .take(4)
                .map(|item| format!("[{}] {} ({})", item.id, clip(&item.text, 60), item.status.label()))
                .collect();
            let rest = outstanding.len().saturating_sub(4);
            let tail = if rest > 0 { format!("; and {rest} more") } else { String::new() };
            out.push_str(&format!("\nOutstanding: {}{tail}", named.join("; ")));
        }
        out.push_str(&format!(
            "\nFinal status: {}",
            match self.verdict {
                Status::Passed => "COMPLETE",
                Status::Failed => "FAILED",
                _ => "INCOMPLETE",
            }
        ));
        out
    }
}

/// L4: put every requirement against the findings of the work that serves it.
///
/// A requirement is satisfied only when the contract already says so *and*
/// nothing that serves it failed a check. A failed check makes it failed. An
/// outcome that nothing could check is satisfied by the contract's own rule (a
/// read is its own evidence); a *deliverable* that nothing could check stays
/// `Unverified`, because "the file is there" is not "the file is right".
pub fn verify_task(contract: &crate::contract::Contract, findings: &[Finding]) -> TaskVerification {
    let mut levels: Vec<LevelReport> = Level::ALL
        .iter()
        .map(|level| LevelReport { level: *level, passed: 0, failed: 0, unverified: 0, skipped: 0 })
        .collect();
    for finding in findings {
        if let Some(report) = levels.iter_mut().find(|report| report.level == finding.level) {
            report.count(finding.status);
        }
    }

    let mut requirements = Vec::new();
    for requirement in &contract.requirements {
        let mine: Vec<&Finding> = findings.iter().filter(|finding| belongs(requirement, finding)).collect();
        let failed: Vec<&&Finding> = mine.iter().filter(|finding| finding.status.is_failure()).collect();
        // A file this requirement produced, and no content or functional check
        // that passed on it: the file is there and nothing read it. That is
        // `Unverified`, however the plan settled - "the tool wrote it" is not
        // "the file is right".
        let readable = mine
            .iter()
            .any(|finding| finding.level != Level::Execution && finding.path.is_some());
        let checked = mine
            .iter()
            .any(|finding| finding.level != Level::Execution && finding.status == Status::Passed);
        let status = if !failed.is_empty() {
            Status::Failed
        } else {
            match contract_state(requirement.state) {
                Status::Passed if readable && !checked => Status::Unverified,
                settled => settled,
            }
        };
        let mut evidence: Vec<String> = mine
            .iter()
            .filter(|finding| finding.status == Status::Passed)
            .map(|finding| format!("{}: {}", finding.level.label(), finding.explanation))
            .collect();
        for finding in &failed {
            evidence.push(format!("{}: {}", finding.level.label(), finding.explanation));
        }
        evidence.dedup();
        requirements.push(RequirementCheck {
            id: requirement.id,
            text: requirement.text.clone(),
            status,
            evidence,
        });
    }

    let verdict = if requirements.iter().any(|item| item.status.is_failure()) {
        Status::Failed
    } else if requirements.iter().all(|item| item.status == Status::Passed) {
        Status::Passed
    } else {
        Status::Unverified
    };
    if let Some(report) = levels.iter_mut().find(|report| report.level == Level::Task) {
        report.passed = requirements.iter().filter(|item| item.status == Status::Passed).count();
        report.failed = requirements.iter().filter(|item| item.status.is_failure()).count();
        report.unverified = requirements.iter().filter(|item| item.status == Status::Unverified).count();
    }

    TaskVerification { requirements, levels, verdict }
}

/// Whether a finding is about the work this requirement names.
fn belongs(requirement: &crate::contract::Requirement, finding: &Finding) -> bool {
    if let Some(path) = &requirement.path {
        return finding.path.as_deref() == Some(path.as_str());
    }
    finding.action.map(|action| requirement.steps.contains(&action)).unwrap_or(false)
}

fn contract_state(state: crate::contract::State) -> Status {
    use crate::contract::State;
    match state {
        State::Satisfied => Status::Passed,
        State::Failed => Status::Failed,
        State::Blocked => Status::Blocked,
        State::Unverified => Status::Unverified,
        State::Pending | State::InProgress => Status::Unverified,
    }
}

fn clip(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        text.to_string()
    } else {
        let kept: String = text.chars().take(max).collect();
        format!("{kept}...")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::Contract;
    use jynuu_protocol::Plan;
    use serde_json::json;

    fn root() -> PathBuf {
        let path = std::env::temp_dir().join(format!("jynuu-verify-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    fn step(tool: &str, parameters: Value, status: StepStatus) -> PlanStep {
        PlanStep {
            number: 1,
            description: "step".into(),
            tool: Some(tool.into()),
            parameters,
            status,
            verification: Some("l1".into()),
            ..PlanStep::default()
        }
    }

    fn docx(path: &Path, heading: &str) {
        let doc = jynuu_office::Doc {
            title: "Brief".into(),
            subtitle: String::new(),
            author: String::new(),
            date: String::new(),
            blocks: vec![jynuu_office::Block {
                kind: jynuu_office::Kind::Heading,
                text: heading.into(),
                level: 1,
                items: Vec::new(),
                headers: Vec::new(),
                rows: Vec::new(),
                caption: String::new(),
                attribution: String::new(),
                width: 100,
            }],
            cover: false,
            contents: false,
            numbered_headings: false,
            page: "a4".into(),
            footer: String::new(),
            warnings: Vec::new(),
        };
        jynuu_office::document::build(&doc).expect("the writer builds").write(path).expect("it writes");
    }

    fn plan_of(step: PlanStep) -> Plan {
        Plan { goal: "write it".into(), steps: vec![step], remaining: Vec::new(), scope: Vec::new(), deliverables: Vec::new() }
    }

    /// A call that failed says so at L1, with the reason.
    #[test]
    fn a_missing_file_fails_execution_verification() {
        let workspace = root();
        let mut step = step("write", json!({"path": "a.md", "content": "alpha"}), StepStatus::Failed);
        step.error = Some("a.md is missing or empty".into());
        let findings = findings_for(&step, &workspace);
        assert_eq!(findings[0].level, Level::Execution);
        assert_eq!(findings[0].status, Status::Failed);
        assert!(findings[0].explanation.contains("missing or empty"), "{:?}", findings[0]);
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// The empty-file false pass, one level up: L1 only asked that the file be
    /// there, L2 asks that it hold what it was written with.
    #[test]
    fn text_that_is_not_what_was_written_fails_content() {
        let workspace = root();
        std::fs::write(workspace.join("a.md"), "beta\n").unwrap();
        let step = step("write", json!({"path": "a.md", "content": "alpha"}), StepStatus::Done);
        let findings = findings_for(&step, &workspace);
        let content = findings.iter().find(|finding| finding.level == Level::Content).unwrap();
        assert_eq!(content.status, Status::Failed, "{content:?}");
        assert!(content.explanation.contains("does not hold"), "{content:?}");
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// Idempotence is content, not existence: a line appended twice is wrong
    /// even though the file exists and the last line is right.
    #[test]
    fn an_appended_line_that_appears_twice_fails_content() {
        let workspace = root();
        std::fs::write(workspace.join("a.md"), "reviewed\nreviewed\n").unwrap();
        let step = step("append_line", json!({"path": "a.md", "line": "reviewed"}), StepStatus::Done);
        let findings = findings_for(&step, &workspace);
        let content = findings.iter().find(|finding| finding.level == Level::Content).unwrap();
        assert_eq!(content.status, Status::Failed, "{content:?}");
        assert!(content.explanation.contains("2 times"), "{content:?}");
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A real document, read back: the heading the spec asked for is there.
    #[test]
    fn a_document_with_its_heading_passes_content_and_functional() {
        let workspace = root();
        docx(&workspace.join("brief.docx"), "Scope");
        let step = step(
            "create_document",
            json!({"path": "brief.docx", "blocks": [{"kind": "heading", "level": 1, "text": "Scope"}]}),
            StepStatus::Done,
        );
        let findings = findings_for(&step, &workspace);
        let content = findings.iter().find(|finding| finding.level == Level::Content).unwrap();
        let functional = findings.iter().find(|finding| finding.level == Level::Functional).unwrap();
        assert_eq!(content.status, Status::Passed, "{content:?}");
        assert_eq!(functional.status, Status::Passed, "{functional:?}");
        assert!(functional.evidence[0].description.contains("1 block"), "{functional:?}");
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A document whose file is fine but which lost a section the request
    /// named is a content failure, and the finding says which.
    #[test]
    fn a_document_missing_a_section_fails_content() {
        let workspace = root();
        docx(&workspace.join("brief.docx"), "Scope");
        let step = step(
            "create_document",
            json!({"path": "brief.docx", "blocks": [
                {"kind": "heading", "level": 1, "text": "Scope"},
                {"kind": "heading", "level": 1, "text": "Costs"}
            ]}),
            StepStatus::Done,
        );
        let findings = findings_for(&step, &workspace);
        let content = findings.iter().find(|finding| finding.level == Level::Content).unwrap();
        assert_eq!(content.status, Status::Failed, "{content:?}");
        assert!(content.explanation.contains("Costs"), "{content:?}");
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A file with the right name and the wrong bytes is not a document.
    #[test]
    fn a_broken_package_is_not_functional() {
        let workspace = root();
        std::fs::write(workspace.join("brief.docx"), b"not a package").unwrap();
        let step = step("create_document", json!({"path": "brief.docx"}), StepStatus::Done);
        let findings = findings_for(&step, &workspace);
        let functional = findings.iter().find(|finding| finding.level == Level::Functional).unwrap();
        assert_eq!(functional.status, Status::Failed, "{functional:?}");
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// The rule the whole layer exists for: a check that could not run is not a
    /// pass, and an unchecked deliverable keeps the task open.
    #[test]
    fn an_unavailable_check_is_not_a_pass() {
        let workspace = root();
        std::fs::write(workspace.join("notes.txt"), "x\n").unwrap();
        let mut step = step("shell", json!({"command": "make notes.txt"}), StepStatus::Done);
        step.verification = Some("none".into());
        let findings = findings_for(&step, &workspace);
        assert_eq!(findings[0].status, Status::Unverified, "{:?}", findings[0]);
        assert!(findings[1].status != Status::Passed, "content skipped is not passed");
        assert!(findings[2].status != Status::Passed, "functional skipped is not passed");

        // The file the request owed, left by a command: the contract already
        // says nothing read it back, and the findings agree.
        let mut plan = plan_of(step.clone());
        plan.deliverables = vec![jynuu_protocol::Deliverable { path: "notes.txt".into(), note: String::new() }];
        let contract = Contract::from_plan(
            "make notes.txt",
            &plan,
            &workspace,
            std::time::SystemTime::now() - std::time::Duration::from_secs(30),
        );
        let task = verify_task(&contract, &findings);
        assert_ne!(task.verdict, Status::Passed, "{task:?}");
        assert!(task.render().contains("Final status: INCOMPLETE"), "{}", task.render());
        assert!(
            task.requirements.iter().any(|item| item.text == "notes.txt" && item.status == Status::Unverified),
            "the file is there and nothing read it: {task:?}"
        );
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A tool result is not a satisfied requirement: the finding that failed
    /// makes it failed, whatever the plan settled.
    #[test]
    fn a_satisfied_requirement_still_needs_a_passing_check() {
        let workspace = root();
        std::fs::write(workspace.join("a.md"), "beta\n").unwrap();
        let step = step("write", json!({"path": "a.md", "content": "alpha"}), StepStatus::Done);
        let contract = Contract::from_plan("write alpha to a.md", &plan_of(step.clone()), &workspace, std::time::SystemTime::now() - std::time::Duration::from_secs(30));
        assert_eq!(contract.requirements[0].state, crate::contract::State::Satisfied);

        let task = verify_task(&contract, &findings_for(&step, &workspace));
        assert_eq!(task.verdict, Status::Failed, "{task:?}");
        assert!(task.render().contains("Final status: FAILED"), "{}", task.render());
        assert!(task.render().contains("L2 Content: 0 passed, 1 failed"), "{}", task.render());
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// The verification block is saved with the run, so a resumed turn reads
    /// what was checked instead of believing the old claims.
    #[test]
    fn a_task_verification_round_trips_through_json() {
        let workspace = root();
        docx(&workspace.join("brief.docx"), "Scope");
        let step = step(
            "create_document",
            json!({"path": "brief.docx", "blocks": [{"kind": "heading", "level": 1, "text": "Scope"}]}),
            StepStatus::Done,
        );
        let contract = Contract::from_plan("write brief.docx", &plan_of(step.clone()), &workspace, std::time::SystemTime::now() - std::time::Duration::from_secs(30));
        let task = verify_task(&contract, &findings_for(&step, &workspace));
        let text = serde_json::to_string(&task).unwrap();
        let back: TaskVerification = serde_json::from_str(&text).unwrap();
        assert_eq!(back, task);
        assert_eq!(back.verdict, Status::Passed, "{back:?}");
        let _ = std::fs::remove_dir_all(&workspace);
    }
}
