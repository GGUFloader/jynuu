//! `STEP_<n>.result` — a parameter that is a reference to an earlier step.
//!
//! A plan is written before the work runs, so it cannot contain the work's
//! data. The anchor `edit_file` needs is the file's text, which exists only
//! after the read. The model used to have one choice for that parameter:
//! guess it. On the 24-file read-then-append task that produced 120 steps, 68
//! of them dead on "`old_string` was not found" or "appears N times".
//!
//! The convention was already half-built. `planner::drop_unrunnable_steps`
//! drops a step whose parameters name a dropped step's result, and rewrites
//! `STEP_<old>.result` to `STEP_<new>.result` when the plan is renumbered —
//! so the reference survives the plan's own bookkeeping. Nothing resolved it,
//! and the plan prompt told the model never to write a placeholder, because a
//! placeholder that is never substituted is a lie in the arguments.
//!
//! This module is the missing half: resolve the reference when the step runs.
//!
//! Three rules keep it honest:
//!
//! - **A reference is data, not a guess.** A step that carries one is never
//!   repaired by the model — there is nothing for a rewrite to invent.
//! - **A reference that cannot be resolved fails the step.** No silent
//!   fallback to the literal text `STEP_3.result`, which would write that
//!   string into a file.
//! - **A clipped result cannot be an argument.** A stored result is cut at
//!   `STEP_RESULT_STORE_CHARS`; using the cut text as an anchor would corrupt
//!   the file it edits.
//! - **A reference may name one line of a result.** `STEP_<n>.result#L<k>` is
//!   line k of it. Without that, the whole result is the only thing a
//!   parameter can be, and a step that needs one word from a document cannot
//!   be planned at all: the real-weight run of `h1` wrote `append_line` steps
//!   asking for "the marker word from STEP_1.result", got the whole 666-byte
//!   document substituted in, and lost ten steps to "append_line adds one
//!   line, and `line` has a newline in it". A selector is a smaller lie than
//!   a plan whose intent cannot be expressed.

use jynuu_core::config::STEP_RESULT_STORE_CHARS;
use jynuu_protocol::{Plan, PlanStep, StepStatus};
use serde_json::Value;
use std::collections::{BTreeSet, HashMap};

/// The prefix a reference opens with, and the suffix that closes it.
pub const REFERENCE_PREFIX: &str = "STEP_";
pub const REFERENCE_SUFFIX: &str = ".result";

/// What follows the suffix to name one line of the result instead of all of it.
pub const LINE_SELECTOR: &str = "#L";

/// Every step number this value refers to, ascending and deduplicated.
pub fn references_in(value: &Value) -> Vec<usize> {
    let mut found = BTreeSet::new();
    collect(value, &mut found);
    found.into_iter().collect()
}

/// Whether the value carries a reference at all.
pub fn has_reference(value: &Value) -> bool {
    !references_in(value).is_empty()
}

fn collect(value: &Value, out: &mut BTreeSet<usize>) {
    match value {
        Value::String(text) => out.extend(parse(text)),
        Value::Array(items) => items.iter().for_each(|item| collect(item, out)),
        Value::Object(map) => map.values().for_each(|item| collect(item, out)),
        _ => {}
    }
}

/// The step numbers in one string. `STEP_1.result` does not match inside
/// `STEP_11.result`: the suffix has to follow the digits directly.
fn parse(text: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while let Some(at) = text[cursor..].find(REFERENCE_PREFIX) {
        let digits_at = cursor + at + REFERENCE_PREFIX.len();
        let digits: String = text[digits_at..].chars().take_while(char::is_ascii_digit).collect();
        if !digits.is_empty() {
            let after = digits_at + digits.len();
            if text[after..].starts_with(REFERENCE_SUFFIX) {
                if let Ok(number) = digits.parse::<usize>() {
                    out.push(number);
                }
                cursor = after + REFERENCE_SUFFIX.len();
                continue;
            }
        }
        cursor = digits_at;
    }
    out
}

/// Replace every reference to one step inside a value.
///
/// A reference may carry a `#L<k>` selector, and the selector is part of what
/// is replaced: substituting the bare token first would leave `#L3` behind as
/// literal text in the argument. A selector that names a line the result does
/// not have is an error rather than an empty string, for the same reason a
/// reference to a failed step is: the step cannot run with a value nobody
/// produced.
fn substitute(value: &Value, number: usize, source: &str) -> Result<Value, String> {
    match value {
        Value::String(text) => Ok(Value::String(replace_in_string(text, number, source)?)),
        Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(substitute(item, number, source)?);
            }
            Ok(Value::Array(out))
        }
        Value::Object(map) => {
            let mut out = serde_json::Map::with_capacity(map.len());
            for (key, item) in map {
                out.insert(key.clone(), substitute(item, number, source)?);
            }
            Ok(Value::Object(out))
        }
        other => Ok(other.clone()),
    }
}

fn replace_in_string(text: &str, number: usize, source: &str) -> Result<String, String> {
    let token = format!("{REFERENCE_PREFIX}{number}{REFERENCE_SUFFIX}");
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find(&token) {
        out.push_str(&rest[..at]);
        let tail = &rest[at + token.len()..];
        if let Some(after) = tail.strip_prefix(LINE_SELECTOR) {
            let digits: String = after.chars().take_while(char::is_ascii_digit).collect();
            if digits.is_empty() {
                return Err(format!("{token}{LINE_SELECTOR} needs a line number, as in #L3"));
            }
            let line: usize = digits
                .parse()
                .map_err(|_| format!("{token}{LINE_SELECTOR}{digits} is not a line number"))?;
            let text = line_of(source, line).ok_or_else(|| {
                format!(
                    "{token} has {} line(s), so {LINE_SELECTOR}{line} is not there",
                    source.lines().count()
                )
            })?;
            out.push_str(text);
            rest = &after[digits.len()..];
            continue;
        }
        out.push_str(source);
        rest = tail;
    }
    out.push_str(rest);
    Ok(out)
}

/// Line `line` of `source`, 1-based, without its carriage return.
fn line_of(source: &str, line: usize) -> Option<&str> {
    if line == 0 {
        return None;
    }
    source
        .lines()
        .nth(line - 1)
        .map(|text| text.trim_end_matches('\r'))
}

/// The text a reference resolves to, or the reason it cannot.
fn source_text(
    plan: &Plan,
    index: usize,
    number: usize,
    results: &HashMap<usize, String>,
    truncated: &BTreeSet<usize>,
) -> Result<String, String> {
    let token = format!("{REFERENCE_PREFIX}{number}{REFERENCE_SUFFIX}");
    let Some(position) = plan.steps.iter().position(|step| step.number == number) else {
        return Err(format!("{token} names a step that is not in this plan"));
    };
    if position >= index {
        return Err(format!("{token} names a step that has not run yet"));
    }
    let step = &plan.steps[position];
    if step.status != StepStatus::Done {
        return Err(format!(
            "{token} names step {number}, which did not finish (it is {:?})",
            step.status
        ));
    }
    // A binding is an exact dependency, not optional retrieval. When the
    // producer or the capture cut this result, the stored text is not the
    // value the caller asked for; substituting the prefix would corrupt what
    // it writes. The handle can be read in slices, but it cannot fill an
    // argument that must be exact.
    if truncated.contains(&number) {
        return Err(format!(
            "{token} names step {number}, whose output was cut off, so it cannot be used as \
             an exact argument; read only the needed part through its artifact handle"
        ));
    }
    // The turn keeps the tool's whole output, so a reference does not inherit
    // the cap the stored result is written under.
    if let Some(full) = results.get(&number) {
        return Ok(full.clone());
    }
    match &step.result {
        Some(text) if text.chars().count() < STEP_RESULT_STORE_CHARS => Ok(text.clone()),
        Some(_) => Err(format!(
            "{token} was clipped at {STEP_RESULT_STORE_CHARS} characters when it was stored, so it \
             cannot be used as an argument"
        )),
        None => Err(format!("{token} names step {number}, which produced no result")),
    }
}

/// The step as it will actually run, or `None` when it carries no reference.
///
/// `results` holds each finished step's unclipped output, keyed by step
/// number; a resumed run has none, and falls back to the stored result.
pub fn resolve_step(
    plan: &Plan,
    index: usize,
    results: &HashMap<usize, String>,
) -> Result<Option<PlanStep>, String> {
    resolve_step_with(plan, index, results, &BTreeSet::new())
}

/// `resolve_step`, refusing steps whose output was known to be incomplete.
///
/// `truncated` names the steps whose result is a clipped or partially captured
/// stream. A reference to one of them fails the step: optional retrieval may
/// read a slice, but an exact argument needs the whole value.
pub fn resolve_step_with(
    plan: &Plan,
    index: usize,
    results: &HashMap<usize, String>,
    truncated: &BTreeSet<usize>,
) -> Result<Option<PlanStep>, String> {
    let step = &plan.steps[index];
    let references = references_in(&step.parameters);
    if references.is_empty() {
        return Ok(None);
    }
    let mut parameters = step.parameters.clone();
    for number in references {
        let source = source_text(plan, index, number, results, truncated)?;
        parameters = substitute(&parameters, number, &source)?;
    }
    let mut resolved = step.clone();
    resolved.parameters = parameters;
    Ok(Some(resolved))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn step(number: usize, tool: &str, parameters: Value, status: StepStatus, result: Option<&str>) -> PlanStep {
        PlanStep {
            number,
            description: format!("step {number}"),
            tool: Some(tool.to_string()),
            parameters,
            status,
            result: result.map(str::to_string),
            ..PlanStep::default()
        }
    }

    fn plan(steps: Vec<PlanStep>) -> Plan {
        Plan {
            goal: "test".into(),
            steps,
            remaining: Vec::new(),
            scope: Vec::new(),
            deliverables: Vec::new(),
        }
    }

    #[test]
    fn a_reference_is_read_out_of_a_string() {
        assert_eq!(parse("STEP_3.result"), vec![3]);
        assert_eq!(parse("prefix STEP_2.result and STEP_11.result"), vec![2, 11]);
        assert!(parse("STEP_.result").is_empty());
        assert!(parse("STEP_x.result").is_empty());
        assert!(parse("step_3.result").is_empty());
    }

    /// `STEP_1` must not swallow the `1` of `STEP_11`.
    #[test]
    fn a_short_number_does_not_match_a_longer_one() {
        let value = json!({"old_string": "STEP_1.result", "new_string": "STEP_11.result"});
        assert_eq!(references_in(&value), vec![1, 11]);
    }

    #[test]
    fn a_reference_is_found_inside_arrays_and_objects() {
        let value = json!({"edits": [{"old_string": "STEP_4.result"}], "note": "plain"});
        assert_eq!(references_in(&value), vec![4]);
    }

    #[test]
    fn a_step_without_a_reference_resolves_to_nothing() {
        let plan = plan(vec![step(1, "read_file", json!({"path": "a.txt"}), StepStatus::Done, Some("body"))]);
        assert!(resolve_step(&plan, 0, &HashMap::new()).unwrap().is_none());
    }

    /// The whole point: the anchor is the earlier step's result, not a guess.
    #[test]
    fn a_reference_becomes_the_earlier_steps_result() {
        let plan = plan(vec![
            step(1, "read_file", json!({"path": "a.txt"}), StepStatus::Done, Some("build 01 start\n")),
            step(
                2,
                "edit_file",
                json!({"path": "a.txt", "old_string": "STEP_1.result", "new_string": "STEP_1.result\nbuilt v2"}),
                StepStatus::Pending,
                None,
            ),
        ]);
        let resolved = resolve_step(&plan, 1, &HashMap::new()).unwrap().unwrap();
        assert_eq!(resolved.parameters["old_string"], "build 01 start\n");
        assert_eq!(resolved.parameters["new_string"], "build 01 start\n\nbuilt v2");
        // The plan itself is untouched: a re-run resolves again.
        assert_eq!(plan.steps[1].parameters["old_string"], "STEP_1.result");
    }

    /// The capability the real-weight run of `h1` showed was missing: a step
    /// that needs one line of a document, not the document. `append_line`
    /// refused ten steps because the whole 666-byte read came back in `line`.
    #[test]
    fn a_selector_takes_one_line_of_a_result() {
        let source = "# Document 16\n\nmarker16 is the key term of this document.\nSupporting point.\n";
        let plan = plan(vec![
            step(1, "read_file", json!({"path": "doc16.md"}), StepStatus::Done, Some(source)),
            step(
                2,
                "append_line",
                json!({"path": "report.md", "line": "doc16.md: STEP_1.result#L3"}),
                StepStatus::Pending,
                None,
            ),
        ]);
        let resolved = resolve_step(&plan, 1, &HashMap::new()).unwrap().unwrap();
        assert_eq!(
            resolved.parameters["line"], "doc16.md: marker16 is the key term of this document.",
            "one line, inside the step's own text"
        );
        assert!(
            !resolved.parameters["line"].as_str().unwrap_or_default().contains('\n'),
            "the whole point: a value with no newline in it"
        );
    }

    /// A selector that names a line the result does not have is an error, not
    /// an empty string: the step cannot run with a value nobody produced.
    #[test]
    fn a_selector_past_the_end_of_the_result_fails_the_step() {
        let plan = plan(vec![
            step(1, "read_file", json!({"path": "a.txt"}), StepStatus::Done, Some("one\ntwo\n")),
            step(2, "append_line", json!({"line": "STEP_1.result#L9"}), StepStatus::Pending, None),
        ]);
        let error = resolve_step(&plan, 1, &HashMap::new()).unwrap_err();
        assert!(error.contains("#L9"), "{error}");
        assert!(error.contains("2 line(s)"), "{error}");
    }

    #[test]
    fn a_selector_without_a_line_number_is_refused() {
        let plan = plan(vec![
            step(1, "read_file", json!({"path": "a.txt"}), StepStatus::Done, Some("one\n")),
            step(2, "append_line", json!({"line": "STEP_1.result#L"}), StepStatus::Pending, None),
        ]);
        let error = resolve_step(&plan, 1, &HashMap::new()).unwrap_err();
        assert!(error.contains("needs a line number"), "{error}");
    }

    /// A bare reference is still the whole result, and a `#` that is not a
    /// selector stays literal text rather than being eaten.
    #[test]
    fn a_bare_reference_is_still_the_whole_result() {
        let plan = plan(vec![
            step(1, "read_file", json!({"path": "a.txt"}), StepStatus::Done, Some("one\ntwo\n")),
            step(2, "append_line", json!({"line": "STEP_1.result"}), StepStatus::Pending, None),
            step(3, "append_line", json!({"line": "STEP_1.result#hash"}), StepStatus::Pending, None),
        ]);
        let whole = resolve_step(&plan, 1, &HashMap::new()).unwrap().unwrap();
        assert_eq!(whole.parameters["line"], "one\ntwo\n");
        let literal = resolve_step(&plan, 2, &HashMap::new()).unwrap().unwrap();
        assert_eq!(literal.parameters["line"], "one\ntwo\n#hash");
    }

    #[test]
    fn the_unclipped_result_is_preferred_over_the_stored_one() {
        let plan = plan(vec![
            step(1, "read_file", json!({"path": "a.txt"}), StepStatus::Done, Some("clipped")),
            step(2, "edit_file", json!({"old_string": "STEP_1.result"}), StepStatus::Pending, None),
        ]);
        let mut results = HashMap::new();
        results.insert(1usize, "the whole file".to_string());
        let resolved = resolve_step(&plan, 1, &results).unwrap().unwrap();
        assert_eq!(resolved.parameters["old_string"], "the whole file");
    }

    #[test]
    fn a_reference_to_a_step_that_did_not_finish_fails() {
        let plan = plan(vec![
            step(1, "read_file", json!({"path": "a.txt"}), StepStatus::Failed, None),
            step(2, "edit_file", json!({"old_string": "STEP_1.result"}), StepStatus::Pending, None),
        ]);
        let error = resolve_step(&plan, 1, &HashMap::new()).unwrap_err();
        assert!(error.contains("did not finish"), "{error}");
    }

    #[test]
    fn a_reference_to_a_later_step_fails() {
        let plan = plan(vec![
            step(1, "edit_file", json!({"old_string": "STEP_2.result"}), StepStatus::Pending, None),
            step(2, "read_file", json!({"path": "a.txt"}), StepStatus::Done, Some("body")),
        ]);
        let error = resolve_step(&plan, 0, &HashMap::new()).unwrap_err();
        assert!(error.contains("has not run yet"), "{error}");
    }

    #[test]
    fn a_reference_to_a_step_that_is_not_there_fails() {
        let plan = plan(vec![step(1, "edit_file", json!({"old_string": "STEP_9.result"}), StepStatus::Pending, None)]);
        let error = resolve_step(&plan, 0, &HashMap::new()).unwrap_err();
        assert!(error.contains("not in this plan"), "{error}");
    }

    /// A clipped result as an anchor would write a truncated file.
    #[test]
    fn a_clipped_result_cannot_be_an_argument() {
        let long = "x".repeat(STEP_RESULT_STORE_CHARS + 1);
        let plan = plan(vec![
            step(1, "read_file", json!({"path": "a.txt"}), StepStatus::Done, Some(&long)),
            step(2, "edit_file", json!({"old_string": "STEP_1.result"}), StepStatus::Pending, None),
        ]);
        let error = resolve_step(&plan, 1, &HashMap::new()).unwrap_err();
        assert!(error.contains("clipped"), "{error}");
    }

    /// A summarized preview on a step is never substituted for `STEP_n.result`.
    /// Only the real result (unclipped map or stored result) resolves a
    /// reference; a summary is a note, not the data an argument needs.
    #[test]
    fn a_summarized_preview_is_never_substituted_for_a_result() {
        let mut first = step(1, "read_file", json!({"path": "a.txt"}), StepStatus::Done, None);
        first.evidence = Some("SUMMARY: a.txt has 3 lines".into());
        let plan = plan(vec![
            first,
            step(2, "edit_file", json!({"old_string": "STEP_1.result"}), StepStatus::Pending, None),
        ]);
        let error = resolve_step(&plan, 1, &HashMap::new()).unwrap_err();
        assert!(error.contains("produced no result"), "{error}");
        assert!(!error.contains("SUMMARY"), "{error}");
    }

    /// An incomplete result is not an exact argument even when the turn kept
    /// the whole of what it saw: the handle is for optional retrieval, while a
    /// binding needs the complete value.
    #[test]
    fn context_artifact_an_incomplete_result_cannot_be_an_argument() {
        let plan = plan(vec![
            step(1, "run_command", json!({"command": "cat big.log"}), StepStatus::Done, Some("prefix")),
            step(2, "write_file", json!({"path": "out.txt", "content": "STEP_1.result"}), StepStatus::Pending, None),
        ]);
        let mut results = HashMap::new();
        results.insert(1usize, "prefix".to_string());
        let mut truncated = BTreeSet::new();
        truncated.insert(1usize);
        let error = resolve_step_with(&plan, 1, &results, &truncated).unwrap_err();
        assert!(error.contains("cut off"), "{error}");
        assert!(error.contains("artifact handle"), "{error}");
        // Without the truncation marker the same result resolves as before.
        let resolved = resolve_step(&plan, 1, &results).unwrap().unwrap();
        assert_eq!(resolved.parameters["content"], "prefix");
    }
}
