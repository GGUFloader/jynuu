//! Real-work benchmarks: a case, its own fixture, and checks it does not own.
//!
//! The `eval` corpus answers "does the harness behave?" - it is a fixed list of
//! tasks with needles, and its mock engine replays scripted plans. That is a
//! component test, and it is right for what it measures. It cannot answer the
//! question this module exists for: given a real model, does the finished work
//! meet the request?
//!
//! Three separations make that answer worth having:
//!
//! - **The case is data.** A case arrives as JSON: its request, its fixture
//!   files, its requirements, its checks. The same file runs against any model
//!   and any engine, so a number carries the case it came from.
//! - **The checks are not the agent's.** Everything here reads the workspace,
//!   the answer and the plan from the outside. The agent's own verification
//!   layer is a claim; this is the second opinion, and a case passes only when
//!   the second opinion agrees.
//! - **The scores are kept apart.** Requirements, deliverables, independent
//!   checks, calls and time are reported as themselves. They are not added into
//!   one number, because a run that spent 3 calls and half the files is not "82%
//!   good"; it is 3 calls and half the files.
//!
//! What this module does not do: it does not judge prose. A check is an exact
//! comparison, a structural read of an Office file, or a file-state comparison.
//! A case that needs a semantic judgement is marked `Unverified` rather than
//! guessed at.

use jynuu_protocol::{Plan, StepStatus};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The version of the scoring rules. A result carries it, because two numbers
/// from two rule sets are not comparable.
pub const BENCHMARK_VERSION: &str = "1";

/// How many observations a category needs before its number means anything.
pub const MIN_OBSERVATIONS: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Difficulty {
    Easy,
    Medium,
    Hard,
}

/// One thing the request requires, as a check that can fail.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Requirement {
    pub id: String,
    /// What the user asked for, in their words.
    pub says: String,
    /// How it is checked, from the outside.
    pub checks: Vec<Rule>,
}

/// A file the request owes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpectedDeliverable {
    pub path: String,
    #[serde(default)]
    pub check: Vec<Rule>,
}

/// One exact check. Every variant reads the workspace or the answer; none of
/// them asks the agent what it thinks it did.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Rule {
    /// The file exists and is not empty.
    FileExists { path: String },
    /// The file holds this text.
    FileContains { path: String, text: String },
    /// The file's last non-blank line is this text.
    FileEndsWith { path: String, text: String },
    /// The file is exactly this text.
    FileEquals { path: String, text: String },
    /// The file does not hold this text: work that had to be removed is gone.
    FileOmits { path: String, text: String },
    /// The file is gone.
    FileGone { path: String },
    /// The folder holds at least this many files whose name ends with this.
    FolderHasAtLeast { path: String, suffix: String, count: usize },
    /// The answer (or the plan's evidence) mentions this text, lowercase.
    AnswerContains { text: String },
    /// The answer must not mention this text.
    AnswerOmits { text: String },
    /// The plan ran this tool at least once.
    ToolUsed { tool: String },
    /// A workbook cell, by sheet name and 0-based row and column, holds this.
    WorkbookCell { path: String, sheet: String, row: usize, column: usize, value: String },
    /// A document has a heading with this text.
    DocumentHeading { path: String, text: String },
    /// A deck has a slide titled this.
    DeckSlide { path: String, text: String },
}

/// What a case is allowed to spend.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Limits {
    #[serde(default = "default_calls")]
    pub max_calls: usize,
    #[serde(default = "default_seconds")]
    pub max_seconds: u64,
    /// Wall clock for the whole case, including the fixture build.
    #[serde(default = "default_case_seconds")]
    pub max_case_seconds: u64,
}

fn default_calls() -> usize {
    16
}
fn default_seconds() -> u64 {
    3600
}
fn default_case_seconds() -> u64 {
    3600
}

impl Default for Limits {
    fn default() -> Self {
        Self { max_calls: default_calls(), max_seconds: default_seconds(), max_case_seconds: default_case_seconds() }
    }
}

/// The initial state of the workspace: text files, by relative path.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fixture {
    #[serde(default)]
    pub files: BTreeMap<String, String>,
}

/// One benchmark case, as data.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Case {
    pub id: String,
    pub category: String,
    pub difficulty: Difficulty,
    /// The user's words, sent as the turn's message.
    pub request: String,
    /// The preset the turn runs under (`general`, `code`, `document`, ...).
    #[serde(default = "default_preset")]
    pub preset: String,
    /// Extra turns, when the case is a conversation or a resume.
    #[serde(default)]
    pub follow_ups: Vec<String>,
    #[serde(default)]
    pub fixture: Fixture,
    #[serde(default)]
    pub tools: Option<Vec<String>>,
    #[serde(default)]
    pub requirements: Vec<Requirement>,
    #[serde(default)]
    pub deliverables: Vec<ExpectedDeliverable>,
    #[serde(default)]
    pub constraints: Vec<String>,
    #[serde(default)]
    pub limits: Limits,
}

fn default_preset() -> String {
    "general".to_string()
}

/// Load every case in a directory, in file-name order.
///
/// A case file that will not parse is an error, not a skip: a suite that
/// silently drops a case reports a rate over a set nobody named.
pub fn load_cases(dir: &Path) -> Result<Vec<Case>, String> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|error| format!("{}: {error}", dir.display()))?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("json"))
        .collect();
    paths.sort();
    let mut cases = Vec::new();
    for path in paths {
        let text = std::fs::read_to_string(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        let case: Case = serde_json::from_str(&text).map_err(|error| format!("{}: {error}", path.display()))?;
        cases.push(case);
    }
    if cases.is_empty() {
        return Err(format!("{} holds no .json case", dir.display()));
    }
    let mut ids: Vec<&str> = cases.iter().map(|case| case.id.as_str()).collect();
    ids.sort();
    if ids.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(format!("{}: two cases share an id", dir.display()));
    }
    Ok(cases)
}

/// Build the case's workspace from its fixture. The folder is emptied first: a
/// case that keeps the last run's files measures the last run.
pub fn build_fixture(case: &Case, root: &Path) -> Result<(), String> {
    if root.exists() {
        std::fs::remove_dir_all(root).map_err(|error| format!("{}: {error}", root.display()))?;
    }
    std::fs::create_dir_all(root).map_err(|error| format!("{}: {error}", root.display()))?;
    for (relative, body) in &case.fixture.files {
        let path = root.join(relative);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|error| format!("{}: {error}", parent.display()))?;
        }
        std::fs::write(&path, body).map_err(|error| format!("{}: {error}", path.display()))?;
    }
    Ok(())
}

/// One check's verdict, with what it read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckOutcome {
    /// The rule, as text, so a failing row explains itself.
    pub rule: String,
    pub passed: bool,
    pub detail: String,
}

/// Why a case did not pass, as a cause a reader can act on. The categories are
/// the ones with different next steps, and `unsuccessful` here means the run
/// itself broke, not the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureCause {
    /// The work exists and is wrong: a check failed on something the run made.
    IncorrectOutput,
    /// An owed file is missing.
    MissingDeliverable,
    /// A tool call failed and the run did not recover.
    ToolFailure,
    /// The turn stopped at its call or time ceiling with work left.
    BudgetExhausted,
    /// The model answered without doing the work.
    PrematureCompletion,
    /// The turn itself errored.
    Infrastructure,
    /// Nothing failed.
    None,
}

impl FailureCause {
    pub fn label(self) -> &'static str {
        match self {
            Self::IncorrectOutput => "incorrect output",
            Self::MissingDeliverable => "missing deliverable",
            Self::ToolFailure => "tool failure",
            Self::BudgetExhausted => "budget exhausted",
            Self::PrematureCompletion => "premature completion",
            Self::Infrastructure => "infrastructure",
            Self::None => "none",
        }
    }
}

/// How one case did. Every field is a fact about the run, not a weight.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaseScore {
    pub requirements_met: usize,
    pub requirements_total: usize,
    pub deliverables_verified: usize,
    pub deliverables_total: usize,
    pub checks_passed: usize,
    pub checks_total: usize,
    /// Every required requirement met, every deliverable independently
    /// verified, every answer check passed.
    pub success: bool,
}

/// One case, run once.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaseResult {
    pub case_id: String,
    pub category: String,
    pub difficulty: Difficulty,
    pub repetition: usize,
    pub score: CaseScore,
    pub checks: Vec<CheckOutcome>,
    pub cause: FailureCause,
    pub failures: Vec<String>,
    pub calls: usize,
    pub ms: u64,
    pub answer_chars: usize,
    /// The agent's own verdict, kept beside this module's, never instead of it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_verdict: Option<String>,
    /// What the run recorded as failing, by error kind, for the diagnosis.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub step_errors: BTreeMap<String, usize>,
}

/// What produced a run: everything needed to compare two runs honestly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunHeader {
    pub run_id: String,
    pub started_ms: u64,
    pub engine: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
    pub benchmark_version: String,
    pub commit: String,
    pub dirty_files: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dirty: Vec<String>,
    pub cases: usize,
    pub repetitions: usize,
}

/// A whole run: the header, its cases, and the totals a reader reads first.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunFile {
    pub header: RunHeader,
    pub results: Vec<CaseResult>,
    pub totals: Totals,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Totals {
    pub cases: usize,
    pub passed: usize,
    pub requirements_met: usize,
    pub requirements_total: usize,
    pub deliverables_verified: usize,
    pub deliverables_total: usize,
    pub checks_passed: usize,
    pub checks_total: usize,
    pub calls: usize,
    pub ms: u64,
}

impl RunFile {
    pub fn new(header: RunHeader, results: Vec<CaseResult>) -> Self {
        let mut totals = Totals {
            cases: results.len(),
            passed: 0,
            requirements_met: 0,
            requirements_total: 0,
            deliverables_verified: 0,
            deliverables_total: 0,
            checks_passed: 0,
            checks_total: 0,
            calls: 0,
            ms: 0,
        };
        for result in &results {
            if result.score.success {
                totals.passed += 1;
            }
            totals.requirements_met += result.score.requirements_met;
            totals.requirements_total += result.score.requirements_total;
            totals.deliverables_verified += result.score.deliverables_verified;
            totals.deliverables_total += result.score.deliverables_total;
            totals.checks_passed += result.score.checks_passed;
            totals.checks_total += result.score.checks_total;
            totals.calls += result.calls;
            totals.ms += result.ms;
        }
        Self { header, results, totals }
    }

    /// The headline, in the order a reader wants it.
    pub fn summary(&self) -> String {
        format!(
            "{} ({}, {} repetition(s)): {}/{} case(s) passed, {}/{} requirement(s), {}/{} \
             deliverable(s), {}/{} check(s), {} call(s), {:.1} s",
            self.header.run_id,
            self.header.engine,
            self.header.repetitions,
            self.totals.passed,
            self.totals.cases,
            self.totals.requirements_met,
            self.totals.requirements_total,
            self.totals.deliverables_verified,
            self.totals.deliverables_total,
            self.totals.checks_passed,
            self.totals.checks_total,
            self.totals.calls,
            self.totals.ms as f64 / 1000.0
        )
    }
}

/// Run one rule against the workspace, the answer and the plan.
pub fn check(rule: &Rule, workspace: &Path, answer: &str, plan: Option<&Plan>) -> CheckOutcome {
    let outcome = |passed: bool, detail: String| CheckOutcome {
        rule: describe(rule),
        passed,
        detail,
    };
    match rule {
        Rule::FileExists { path } => match read_meta(workspace, path) {
            Ok(size) if size > 0 => outcome(true, format!("{path} exists ({size} bytes)")),
            Ok(_) => outcome(false, format!("{path} is empty")),
            Err(error) => outcome(false, error),
        },
        Rule::FileContains { path, text } => match read_text(workspace, path) {
            Ok(body) if body.contains(text.as_str()) => outcome(true, format!("{path} holds \"{text}\"")),
            Ok(_) => outcome(false, format!("{path} does not hold \"{text}\"")),
            Err(error) => outcome(false, error),
        },
        Rule::FileEndsWith { path, text } => match read_text(workspace, path) {
            Ok(body) => {
                let last = body.lines().rev().find(|line| !line.trim().is_empty()).map(str::trim_end);
                match last {
                    Some(last) if last == text.trim_end() => {
                        outcome(true, format!("{path} ends with \"{text}\""))
                    }
                    Some(last) => outcome(false, format!("{path} ends with \"{last}\"")),
                    None => outcome(false, format!("{path} is empty")),
                }
            }
            Err(error) => outcome(false, error),
        },
        Rule::FileEquals { path, text } => match read_text(workspace, path) {
            Ok(body) if body == *text => outcome(true, format!("{path} is exactly the expected text")),
            Ok(_) => outcome(false, format!("{path} differs from the expected text")),
            Err(error) => outcome(false, error),
        },
        Rule::FileOmits { path, text } => match read_text(workspace, path) {
            Ok(body) if body.contains(text.as_str()) => outcome(false, format!("{path} still holds \"{text}\"")),
            Ok(_) => outcome(true, format!("{path} no longer holds \"{text}\"")),
            Err(error) => outcome(false, error),
        },
        Rule::FileGone { path } => {
            let resolved = workspace.join(path);
            if resolved.exists() {
                outcome(false, format!("{path} is still there"))
            } else {
                outcome(true, format!("{path} is gone"))
            }
        }
        Rule::FolderHasAtLeast { path, suffix, count } => {
            let folder = workspace.join(path);
            let found = std::fs::read_dir(&folder)
                .map(|entries| {
                    entries
                        .filter_map(|entry| entry.ok())
                        .filter(|entry| entry.file_name().to_string_lossy().ends_with(suffix.as_str()))
                        .count()
                })
                .unwrap_or(0);
            if found >= *count {
                outcome(true, format!("{path} holds {found} *{suffix}"))
            } else {
                outcome(false, format!("{path} holds {found} *{suffix}, needs {count}"))
            }
        }
        Rule::AnswerContains { text } => {
            let haystack = answer.to_lowercase();
            if haystack.contains(&text.to_lowercase()) {
                outcome(true, format!("the answer says \"{text}\""))
            } else {
                outcome(false, format!("the answer does not say \"{text}\""))
            }
        }
        Rule::AnswerOmits { text } => {
            if answer.to_lowercase().contains(&text.to_lowercase()) {
                outcome(false, format!("the answer says \"{text}\", which it may not"))
            } else {
                outcome(true, format!("the answer does not claim \"{text}\""))
            }
        }
        Rule::ToolUsed { tool } => {
            let used = plan.map(|plan| plan.steps.iter().any(|step| step.tool.as_deref() == Some(tool.as_str()))).unwrap_or(false);
            if used {
                outcome(true, format!("the plan ran {tool}"))
            } else {
                outcome(false, format!("the plan never ran {tool}"))
            }
        }
        Rule::WorkbookCell { path, sheet, row, column, value } => {
            let resolved = workspace.join(path);
            match jynuu_office::workbook::read(&resolved) {
                Ok(book) => match book.sheets.iter().find(|candidate| candidate.name.trim() == sheet.trim()) {
                    Some(found) => match found.rows.get(*row).and_then(|row| row.cells.get(*column)) {
                        Some(cell) => {
                            let read = match &cell.value {
                                jynuu_office::workbook::CellValue::Text(text) => text.clone(),
                                jynuu_office::workbook::CellValue::Number(number) => format!("{number}"),
                                jynuu_office::workbook::CellValue::Bool(flag) => flag.to_string(),
                                jynuu_office::workbook::CellValue::Empty => String::new(),
                            };
                            if read.trim() == value.trim() {
                                outcome(true, format!("{sheet}!{row},{column} is {read}"))
                            } else {
                                outcome(false, format!("{sheet}!{row},{column} is \"{read}\", expected \"{value}\""))
                            }
                        }
                        None => outcome(false, format!("{sheet} has no cell {row},{column}")),
                    },
                    None => outcome(false, format!("{path} has no sheet {sheet}")),
                },
                Err(error) => outcome(false, format!("{path} does not open as a workbook: {error}")),
            }
        }
        Rule::DocumentHeading { path, text } => {
            let resolved = workspace.join(path);
            match jynuu_office::document::read(&resolved) {
                Ok(doc) => {
                    let found = doc.blocks.iter().any(|block| block.kind == jynuu_office::Kind::Heading && block.text.trim() == text.trim());
                    if found {
                        outcome(true, format!("{path} has the heading \"{text}\""))
                    } else {
                        outcome(false, format!("{path} has no heading \"{text}\""))
                    }
                }
                Err(error) => outcome(false, format!("{path} does not open as a document: {error}")),
            }
        }
        Rule::DeckSlide { path, text } => {
            let resolved = workspace.join(path);
            match jynuu_office::deck_read::read(&resolved) {
                Ok(deck) => {
                    let found = deck.slides.iter().any(|slide| slide.title.trim() == text.trim());
                    if found {
                        outcome(true, format!("{path} has a slide titled \"{text}\""))
                    } else {
                        outcome(false, format!("{path} has no slide titled \"{text}\""))
                    }
                }
                Err(error) => outcome(false, format!("{path} does not open as a deck: {error}")),
            }
        }
    }
}

fn read_meta(workspace: &Path, path: &str) -> Result<u64, String> {
    std::fs::metadata(workspace.join(path))
        .map(|meta| meta.len())
        .map_err(|_| format!("{path} does not exist"))
}

fn read_text(workspace: &Path, path: &str) -> Result<String, String> {
    std::fs::read_to_string(workspace.join(path)).map_err(|error| format!("{path} cannot be read as text: {error}"))
}

/// A rule as one line, for a result file a person reads.
pub fn describe(rule: &Rule) -> String {
    match rule {
        Rule::FileExists { path } => format!("{path} exists"),
        Rule::FileContains { path, text } => format!("{path} contains \"{text}\""),
        Rule::FileEndsWith { path, text } => format!("{path} ends with \"{text}\""),
        Rule::FileEquals { path, text } => format!("{path} equals \"{text}\""),
        Rule::FileOmits { path, text } => format!("{path} omits \"{text}\""),
        Rule::FileGone { path } => format!("{path} is gone"),
        Rule::FolderHasAtLeast { path, suffix, count } => format!("{path} holds {count} *{suffix}"),
        Rule::AnswerContains { text } => format!("the answer says \"{text}\""),
        Rule::AnswerOmits { text } => format!("the answer omits \"{text}\""),
        Rule::ToolUsed { tool } => format!("the plan ran {tool}"),
        Rule::WorkbookCell { path, sheet, row, column, value } => {
            format!("{path}: {sheet}!{row},{column} is \"{value}\"")
        }
        Rule::DocumentHeading { path, text } => format!("{path} has the heading \"{text}\""),
        Rule::DeckSlide { path, text } => format!("{path} has the slide \"{text}\""),
    }
}

/// Score a finished case from the outside.
///
/// The scoring formula, in full:
///
/// - a requirement is met when **every** one of its checks passes;
/// - a deliverable is verified when the file exists and every one of its own
///   checks passes (a deliverable with no check of its own is `FileExists`);
/// - a case **succeeds** when every requirement is met, every deliverable is
///   verified, no answer check failed, and the run did not error.
///
/// Nothing is weighted. A case is not "mostly done".
pub fn score(case: &Case, checks: &[CheckOutcome]) -> CaseScore {
    let mut cursor = 0usize;
    let mut met = 0usize;
    for requirement in &case.requirements {
        let slice = &checks[cursor..cursor + requirement.checks.len()];
        cursor += requirement.checks.len();
        if !slice.is_empty() && slice.iter().all(|outcome| outcome.passed) {
            met += 1;
        }
    }
    let mut verified = 0usize;
    for deliverable in &case.deliverables {
        let len = deliverable.check.len().max(1);
        let slice = &checks[cursor..cursor + len];
        cursor += len;
        if slice.iter().all(|outcome| outcome.passed) {
            verified += 1;
        }
    }
    let answer_checks: Vec<&CheckOutcome> = checks.iter().filter(|outcome| outcome.rule.starts_with("the answer")).collect();
    let answer_ok = answer_checks.iter().all(|outcome| outcome.passed);
    let success = met == case.requirements.len()
        && verified == case.deliverables.len()
        && answer_ok
        && checks.iter().all(|outcome| outcome.passed);
    CaseScore {
        requirements_met: met,
        requirements_total: case.requirements.len(),
        deliverables_verified: verified,
        deliverables_total: case.deliverables.len(),
        checks_passed: checks.iter().filter(|outcome| outcome.passed).count(),
        checks_total: checks.len(),
        success,
    }
}

/// Run every rule of a case and score it.
pub fn evaluate(case: &Case, workspace: &Path, answer: &str, plan: Option<&Plan>) -> (CaseScore, Vec<CheckOutcome>) {
    let mut outcomes = Vec::new();
    for requirement in &case.requirements {
        for rule in &requirement.checks {
            outcomes.push(check(rule, workspace, answer, plan));
        }
    }
    for deliverable in &case.deliverables {
        if deliverable.check.is_empty() {
            outcomes.push(check(&Rule::FileExists { path: deliverable.path.clone() }, workspace, answer, plan));
        } else {
            for rule in &deliverable.check {
                outcomes.push(check(rule, workspace, answer, plan));
            }
        }
    }
    for rule in case.constraints_checks() {
        outcomes.push(check(&rule, workspace, answer, plan));
    }
    let score = score(case, &outcomes);
    (score, outcomes)
}

impl Case {
    /// The answer-level rules a case carries: `AnswerContains` and
    /// `AnswerOmits`, written as constraints in the case file.
    fn constraints_checks(&self) -> Vec<Rule> {
        let mut out = Vec::new();
        for line in &self.constraints {
            if let Some(rest) = line.strip_prefix("answer contains: ") {
                out.push(Rule::AnswerContains { text: rest.trim().to_string() });
            } else if let Some(rest) = line.strip_prefix("answer omits: ") {
                out.push(Rule::AnswerOmits { text: rest.trim().to_string() });
            }
        }
        out
    }

    /// Every rule in the case, for comparing what was checked with what the case
    /// asked for.
    pub fn rule_count(&self) -> usize {
        self.requirements.iter().map(|item| item.checks.len()).sum::<usize>()
            + self.deliverables.iter().map(|item| item.check.len().max(1)).sum::<usize>()
            + self.constraints_checks().len()
    }
}

/// Why a case did not pass, from what the run left behind.
pub fn classify(error: Option<&str>, score: &CaseScore, plan: Option<&Plan>, stopped_at_ceiling: bool) -> FailureCause {
    if score.success {
        return FailureCause::None;
    }
    if error.is_some() {
        return FailureCause::Infrastructure;
    }
    if stopped_at_ceiling {
        return FailureCause::BudgetExhausted;
    }
    let failed_steps = plan
        .map(|plan| plan.steps.iter().any(|step| step.status == StepStatus::Failed))
        .unwrap_or(false);
    if score.deliverables_verified < score.deliverables_total {
        // A file that was never attempted is a premature answer; one a failed
        // call was meant to write is a tool failure. The plan says which.
        return if failed_steps { FailureCause::ToolFailure } else { FailureCause::MissingDeliverable };
    }
    let wrote_nothing = plan
        .map(|plan| !plan.steps.iter().any(|step| step.tool.is_some() && step.status == StepStatus::Done))
        .unwrap_or(true);
    if wrote_nothing {
        return FailureCause::PrematureCompletion;
    }
    FailureCause::IncorrectOutput
}

/// How one category did, with the observation count that makes it readable.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategoryScore {
    pub category: String,
    pub runs: usize,
    pub passed: usize,
    pub requirements_met: usize,
    pub requirements_total: usize,
    pub calls: usize,
    /// Under `MIN_OBSERVATIONS` the rate is not a rate yet.
    pub insufficient: bool,
}

/// An evidence-based capability profile: one line per category, from real runs.
///
/// It is built from verified results and nothing else, so a category with three
/// runs says so. It never estimates, and it never carries a model into a
/// category the model has not run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CapabilityProfile {
    pub model: String,
    pub engine: String,
    pub benchmark_version: String,
    pub runs: usize,
    pub categories: Vec<CategoryScore>,
    /// The categories with too few runs to say anything about.
    pub insufficient: Vec<String>,
}

pub fn profile(run: &RunFile) -> CapabilityProfile {
    let mut by_category: BTreeMap<String, CategoryScore> = BTreeMap::new();
    for result in &run.results {
        let entry = by_category.entry(result.category.clone()).or_insert_with(|| CategoryScore {
            category: result.category.clone(),
            runs: 0,
            passed: 0,
            requirements_met: 0,
            requirements_total: 0,
            calls: 0,
            insufficient: true,
        });
        entry.runs += 1;
        if result.score.success {
            entry.passed += 1;
        }
        entry.requirements_met += result.score.requirements_met;
        entry.requirements_total += result.score.requirements_total;
        entry.calls += result.calls;
    }
    let categories: Vec<CategoryScore> = by_category
        .into_values()
        .map(|mut entry| {
            entry.insufficient = entry.runs < MIN_OBSERVATIONS;
            entry
        })
        .collect();
    let insufficient = categories
        .iter()
        .filter(|entry| entry.insufficient)
        .map(|entry| entry.category.clone())
        .collect();
    CapabilityProfile {
        model: run.header.model.clone(),
        engine: run.header.engine.clone(),
        benchmark_version: run.header.benchmark_version.clone(),
        runs: run.header.repetitions,
        categories,
        insufficient,
    }
}

/// Write the run as `<dir>/<run_id>.json` and `<dir>/<run_id>.csv`.
///
/// A run is never overwritten: the id carries the time and the process, and a
/// second file is cheaper than a lost measurement.
pub fn write_run(dir: &Path, run: &RunFile) -> Result<(PathBuf, PathBuf), String> {
    std::fs::create_dir_all(dir).map_err(|error| format!("{}: {error}", dir.display()))?;
    let json_path = dir.join(format!("{}.json", run.header.run_id));
    let csv_path = dir.join(format!("{}.csv", run.header.run_id));
    if json_path.exists() {
        return Err(format!("{} already exists; a run is never overwritten", json_path.display()));
    }
    let json = serde_json::to_string_pretty(run).map_err(|error| error.to_string())?;
    std::fs::write(&json_path, json).map_err(|error| format!("{}: {error}", json_path.display()))?;
    std::fs::write(&csv_path, csv(run)).map_err(|error| format!("{}: {error}", csv_path.display()))?;
    Ok((json_path, csv_path))
}

/// One row per case result. A column that holds a comma is quoted the way CSV
/// says to; a benchmark table is read by spreadsheets as often as by people.
pub fn csv(run: &RunFile) -> String {
    let mut out = String::from(
        "run_id,case_id,category,difficulty,repetition,success,requirements_met,requirements_total,deliverables_verified,deliverables_total,checks_passed,checks_total,calls,ms,cause,model,engine,commit,benchmark_version\n",
    );
    for result in &run.results {
        let row = [
            run.header.run_id.clone(),
            result.case_id.clone(),
            result.category.clone(),
            format!("{:?}", result.difficulty).to_lowercase(),
            result.repetition.to_string(),
            result.score.success.to_string(),
            result.score.requirements_met.to_string(),
            result.score.requirements_total.to_string(),
            result.score.deliverables_verified.to_string(),
            result.score.deliverables_total.to_string(),
            result.score.checks_passed.to_string(),
            result.score.checks_total.to_string(),
            result.calls.to_string(),
            result.ms.to_string(),
            result.cause.label().to_string(),
            run.header.model.clone(),
            run.header.engine.clone(),
            run.header.commit.clone(),
            run.header.benchmark_version.clone(),
        ];
        out.push_str(&row.iter().map(|cell| quote(cell)).collect::<Vec<String>>().join(","));
        out.push('\n');
    }
    out
}

fn quote(cell: &str) -> String {
    if cell.contains(',') || cell.contains('"') || cell.contains('\n') {
        format!("\"{}\"", cell.replace('"', "\"\""))
    } else {
        cell.to_string()
    }
}

/// Compare two runs of the same cases: what improved, what regressed, what did
/// not move. A case in one run and not the other is not a comparison.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Comparison {
    pub baseline: String,
    pub candidate: String,
    pub improved: Vec<String>,
    pub regressed: Vec<String>,
    pub unchanged_passed: Vec<String>,
    pub unchanged_failed: Vec<String>,
    pub only_in_one: Vec<String>,
    pub calls_delta: i64,
    pub ms_delta: i64,
}

pub fn compare(baseline: &RunFile, candidate: &RunFile) -> Comparison {
    let mut improved = Vec::new();
    let mut regressed = Vec::new();
    let mut unchanged_passed = Vec::new();
    let mut unchanged_failed = Vec::new();
    let mut only_in_one = Vec::new();
    for base in &baseline.results {
        match candidate.results.iter().find(|other| other.case_id == base.case_id) {
            Some(other) => match (base.score.success, other.score.success) {
                (false, true) => improved.push(base.case_id.clone()),
                (true, false) => regressed.push(base.case_id.clone()),
                (true, true) => unchanged_passed.push(base.case_id.clone()),
                (false, false) => unchanged_failed.push(base.case_id.clone()),
            },
            None => only_in_one.push(base.case_id.clone()),
        }
    }
    for other in &candidate.results {
        if !baseline.results.iter().any(|base| base.case_id == other.case_id) {
            only_in_one.push(other.case_id.clone());
        }
    }
    only_in_one.sort();
    only_in_one.dedup();
    Comparison {
        baseline: baseline.header.run_id.clone(),
        candidate: candidate.header.run_id.clone(),
        improved,
        regressed,
        unchanged_passed,
        unchanged_failed,
        only_in_one,
        calls_delta: candidate.totals.calls as i64 - baseline.totals.calls as i64,
        ms_delta: candidate.totals.ms as i64 - baseline.totals.ms as i64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root() -> PathBuf {
        let path = std::env::temp_dir().join(format!("jynuu-bench-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    fn case(id: &str, requirements: Vec<Requirement>, deliverables: Vec<ExpectedDeliverable>) -> Case {
        Case {
            id: id.into(),
            category: "files".into(),
            difficulty: Difficulty::Easy,
            request: "do the thing".into(),
            preset: "general".into(),
            follow_ups: Vec::new(),
            fixture: Fixture::default(),
            tools: None,
            requirements,
            deliverables,
            constraints: Vec::new(),
            limits: Limits::default(),
        }
    }

    fn requirement(id: &str, checks: Vec<Rule>) -> Requirement {
        Requirement { id: id.into(), says: "as asked".into(), checks }
    }

    /// A case that is right passes, and one that is wrong fails - the two
    /// halves of every check in this module.
    #[test]
    fn a_case_is_scored_from_the_files_it_left() {
        let workspace = root();
        std::fs::write(workspace.join("report.md"), "# Summary\n- one\n- two\n").unwrap();
        let case = case(
            "t1",
            vec![requirement("report", vec![Rule::FileContains { path: "report.md".into(), text: "- two".into() }])],
            vec![ExpectedDeliverable { path: "report.md".into(), check: vec![] }],
        );
        let (score, checks) = evaluate(&case, &workspace, "wrote report.md", None);
        assert!(score.success, "{checks:?}");
        assert_eq!(score.requirements_met, 1);
        assert_eq!(score.deliverables_verified, 1);

        std::fs::write(workspace.join("report.md"), "# Summary\n- one\n").unwrap();
        let (score, checks) = evaluate(&case, &workspace, "wrote report.md", None);
        assert!(!score.success, "{checks:?}");
        assert_eq!(score.checks_passed, score.checks_total - 1, "one check failed, the file still exists");
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A file that exists is not a requirement met: the check that says what
    /// the file must hold has to pass as well.
    #[test]
    fn a_present_file_with_wrong_content_does_not_pass() {
        let workspace = root();
        std::fs::write(workspace.join("report.md"), "nothing useful\n").unwrap();
        let case = case(
            "t2",
            Vec::new(),
            vec![ExpectedDeliverable {
                path: "report.md".into(),
                check: vec![Rule::FileEndsWith { path: "report.md".into(), text: "total: 42".into() }],
            }],
        );
        let (score, checks) = evaluate(&case, &workspace, "done", None);
        assert!(!score.success, "{checks:?}");
        assert_eq!(score.deliverables_verified, 0);
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// The cause a reader acts on: an owed file missing, an output wrong, a
    /// failed call, a ceiling, and the run itself erroring are different.
    #[test]
    fn a_failure_is_classified_by_what_the_run_left() {
        let missing = CaseScore {
            requirements_met: 0,
            requirements_total: 1,
            deliverables_verified: 0,
            deliverables_total: 1,
            checks_passed: 0,
            checks_total: 1,
            success: false,
        };
        assert_eq!(classify(Some("the engine died"), &missing, None, false), FailureCause::Infrastructure);
        assert_eq!(classify(None, &missing, None, true), FailureCause::BudgetExhausted);
        assert_eq!(classify(None, &missing, None, false), FailureCause::MissingDeliverable);

        let wrong = CaseScore { deliverables_verified: 1, ..missing.clone() };
        let mut plan = Plan::default();
        plan.steps.push(jynuu_protocol::PlanStep {
            number: 1,
            tool: Some("write_file".into()),
            status: StepStatus::Done,
            ..Default::default()
        });
        assert_eq!(classify(None, &wrong, Some(&plan), false), FailureCause::IncorrectOutput);
        assert_eq!(classify(None, &CaseScore { success: true, ..missing }, None, false), FailureCause::None);
    }

    /// A fixture is built fresh each run: a case that keeps the last run's
    /// files measures the last run.
    #[test]
    fn a_fixture_is_rebuilt_and_isolated() {
        let workspace = root();
        let mut case = case("t3", Vec::new(), Vec::new());
        case.fixture.files.insert("docs/a.md".into(), "one\n".into());
        build_fixture(&case, &workspace).unwrap();
        assert_eq!(std::fs::read_to_string(workspace.join("docs/a.md")).unwrap(), "one\n");
        std::fs::write(workspace.join("docs/b.md"), "left over\n").unwrap();
        build_fixture(&case, &workspace).unwrap();
        assert!(!workspace.join("docs/b.md").exists(), "the old run's work is gone");
        assert!(workspace.join("docs/a.md").exists(), "and the fixture is back");
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A case file that will not parse is an error, not a quiet skip.
    #[test]
    fn a_case_directory_is_loaded_or_refused() {
        let dir = root();
        std::fs::write(
            dir.join("a.json"),
            serde_json::to_string(&case("a", Vec::new(), Vec::new())).unwrap(),
        )
        .unwrap();
        std::fs::write(dir.join("b.txt"), "not a case").unwrap();
        let cases = load_cases(&dir).unwrap();
        assert_eq!(cases.len(), 1, "only .json is a case");

        std::fs::write(dir.join("c.json"), "{").unwrap();
        assert!(load_cases(&dir).is_err(), "a broken case is refused");

        std::fs::remove_file(dir.join("c.json")).unwrap();
        std::fs::write(
            dir.join("d.json"),
            serde_json::to_string(&case("a", Vec::new(), Vec::new())).unwrap(),
        )
        .unwrap();
        let error = load_cases(&dir).unwrap_err();
        assert!(error.contains("share an id"), "{error}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn run_file(id: &str, results: Vec<CaseResult>) -> RunFile {
        RunFile::new(
            RunHeader {
                run_id: id.into(),
                started_ms: 1,
                engine: "mock".into(),
                model: "mock".into(),
                quantization: None,
                benchmark_version: BENCHMARK_VERSION.into(),
                commit: "abc".into(),
                dirty_files: 0,
                dirty: Vec::new(),
                cases: results.len(),
                repetitions: 1,
            },
            results,
        )
    }

    fn result(case_id: &str, pass: bool) -> CaseResult {
        CaseResult {
            case_id: case_id.into(),
            category: "files".into(),
            difficulty: Difficulty::Easy,
            repetition: 1,
            score: CaseScore {
                requirements_met: usize::from(pass),
                requirements_total: 1,
                deliverables_verified: usize::from(pass),
                deliverables_total: 1,
                checks_passed: usize::from(pass),
                checks_total: 1,
                success: pass,
            },
            checks: Vec::new(),
            cause: if pass { FailureCause::None } else { FailureCause::MissingDeliverable },
            failures: Vec::new(),
            calls: 2,
            ms: 100,
            answer_chars: 10,
            agent_verdict: None,
            step_errors: BTreeMap::new(),
        }
    }

    /// Two runs of the same cases, compared: improved, regressed, and the calls
    /// it took are three separate facts.
    #[test]
    fn a_comparison_names_what_moved() {
        let baseline = run_file("base", vec![result("a", false), result("b", true)]);
        let candidate = run_file("new", vec![result("a", true), result("b", false)]);
        let comparison = compare(&baseline, &candidate);
        assert_eq!(comparison.improved, vec!["a".to_string()]);
        assert_eq!(comparison.regressed, vec!["b".to_string()]);
        assert_eq!(comparison.calls_delta, 0, "same calls, different outcome");
        assert!(comparison.only_in_one.is_empty());
    }

    /// The profile never invents a rate: one run is not evidence about a
    /// category, and the profile says so.
    #[test]
    fn a_category_with_one_run_is_not_a_capability() {
        let run = run_file("one", vec![result("a", true)]);
        let profile = profile(&run);
        assert_eq!(profile.categories.len(), 1);
        assert_eq!(profile.categories[0].passed, 1);
        assert!(profile.categories[0].insufficient, "one run proves nothing yet");
        assert_eq!(profile.insufficient, vec!["files".to_string()]);
    }

    /// A run is written twice: JSON for a reader, CSV for a spreadsheet, and a
    /// second run of the same id is refused rather than overwriting.
    #[test]
    fn a_run_is_stored_as_json_and_csv_and_never_overwritten() {
        let dir = root();
        let run = run_file("run_1", vec![result("a", true)]);
        let (json_path, csv_path) = write_run(&dir, &run).unwrap();
        let text = std::fs::read_to_string(&json_path).unwrap();
        let back: RunFile = serde_json::from_str(&text).unwrap();
        assert_eq!(back, run);
        let table = std::fs::read_to_string(&csv_path).unwrap();
        assert!(table.starts_with("run_id,case_id,category"), "{table}");
        assert!(table.contains("run_1,a,files,easy,1,true"), "{table}");
        assert!(write_run(&dir, &run).is_err(), "a run is never overwritten");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A CSV cell with a comma in it is quoted, or the table is one column
    /// wider than its header says.
    #[test]
    fn a_csv_cell_with_a_comma_is_quoted() {
        let mut run = run_file("run_2", vec![result("a", false)]);
        run.results[0].case_id = "a,b".into();
        let table = csv(&run);
        assert!(table.contains("\"a,b\""), "{table}");
    }

    /// The office rules read the file the way a viewer would, so they catch a
    /// workbook whose numbers are wrong rather than a workbook that exists.
    #[test]
    fn a_workbook_cell_is_read_not_trusted() {
        let workspace = root();
        let mut book = jynuu_office::workbook::Book {
            title: "Invoices".into(),
            sheets: vec![jynuu_office::workbook::Sheet {
                name: "Totals".into(),
                columns: vec![jynuu_office::workbook::Column {
                    header: "Total".into(),
                    fmt: jynuu_office::NumFmt::Money,
                    width: 12,
                    formula: String::new(),
                }],
                rows: vec![jynuu_office::workbook::Row {
                    cells: vec![jynuu_office::workbook::Cell {
                        value: jynuu_office::workbook::CellValue::Number(123.0),
                        formula: String::new(),
                    }],
                    kind: jynuu_office::workbook::RowKind::Data,
                }],
                source: String::new(),
                note: String::new(),
                total: false,
                freeze: false,
                filter: false,
                banded: false,
                tab_color: String::new(),
                merged: Vec::new(),
                chart: None,
                extras: Vec::new(),
                rels: Vec::new(),
            }],
            workbook_type: "invoice".into(),
            currency: "£".into(),
            author: String::new(),
            sources: Vec::new(),
            parts: Vec::new(),
            rels: Vec::new(),
            workbook_rels: Vec::new(),
            warnings: Vec::new(),
        };
        book.sheets[0].rows[0].cells[0].value = jynuu_office::workbook::CellValue::Number(123.0);
        jynuu_office::workbook::build(&book).write(&workspace.join("book.xlsx")).unwrap();

        let right = check(
            &Rule::WorkbookCell {
                path: "book.xlsx".into(),
                sheet: "Totals".into(),
                row: 0,
                column: 0,
                value: "123".into(),
            },
            &workspace,
            "",
            None,
        );
        assert!(right.passed, "{right:?}");
        let wrong = check(
            &Rule::WorkbookCell {
                path: "book.xlsx".into(),
                sheet: "Totals".into(),
                row: 0,
                column: 0,
                value: "124".into(),
            },
            &workspace,
            "",
            None,
        );
        assert!(!wrong.passed, "{wrong:?}");
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A case round-trips through JSON, because a case is data: the file that
    /// runs on one model has to run on the next one unchanged.
    #[test]
    fn a_case_survives_json() {
        let mut case = case(
            "t4",
            vec![requirement("r", vec![Rule::FileContains { path: "a.md".into(), text: "x".into() }])],
            Vec::new(),
        );
        case.fixture.files.insert("a.md".into(), "x\n".into());
        case.constraints.push("answer omits: done".into());
        let text = serde_json::to_string(&case).unwrap();
        let back: Case = serde_json::from_str(&text).unwrap();
        assert_eq!(back, case);
        assert_eq!(back.rule_count(), 2, "the answer rule is a rule too");
    }
}
