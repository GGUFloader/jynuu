//! The report a run ends with, and the scope it may not leave.
//!
//! Two things live here because they are the same idea seen from two sides: a
//! run says what it was allowed to touch, and then says what it actually did.
//! Both are computed from the plan's own steps - never from the model's
//! sentence about them - so a reply cannot claim more than the state supports.

use jynuu_protocol::{Plan, PlanStep, StepStatus};
use serde_json::Value;
use std::path::Path;
use std::time::SystemTime;

/// How many failures are named before the report says "and N more".
const MAX_NAMED_FAILURES: usize = 8;

fn tool_steps(plan: &Plan) -> Vec<&PlanStep> {
    // A branch is a task, not a call: counting it as a job would report
    // `Done: 3/6` for a run of three steps under three tasks, and the reader
    // would read that as half the work missing.
    plan.steps
        .iter()
        .filter(|step| !step.is_answer() && !step.is_branch())
        .collect()
}

/// The counted outcome of a plan.
///
/// `Done: 22/24 (verified 22, unverified 0)` is the line the architecture asks
/// for, and the two sub-counts are what keep "done" from meaning "the tool said
/// so". An unverified step is reported as unverified, never as verified.
pub fn render(plan: &Plan) -> String {
    let steps = tool_steps(plan);
    let total = steps.len();
    let done = steps.iter().filter(|step| step.status == StepStatus::Done).count();
    let unverified = steps
        .iter()
        .filter(|step| {
            step.status == StepStatus::Done && step.verification.as_deref() == Some("none")
        })
        .count();
    let failed: Vec<&PlanStep> =
        steps.iter().copied().filter(|step| step.status == StepStatus::Failed).collect();
    let skipped = steps
        .iter()
        .filter(|step| matches!(step.status, StepStatus::Skipped | StepStatus::Superseded))
        .count();

    let mut out = format!(
        "Done: {done}/{total} (verified {}, unverified {unverified})",
        done.saturating_sub(unverified)
    );

    if !failed.is_empty() {
        let named: Vec<String> = failed
            .iter()
            .take(MAX_NAMED_FAILURES)
            .map(|step| {
                let reason = step
                    .error
                    .as_deref()
                    .or(step.evidence.as_deref())
                    .unwrap_or("no reason recorded");
                // How many attempts bought this failure is part of the answer.
                // A job that failed once is a job to try again; one that failed
                // until the bound is a job the plan was wrong about, and the
                // reader can only tell the two apart if the count is here.
                let attempts = match step.attempts {
                    count if count > 1 => format!(" after {count} attempts"),
                    _ => String::new(),
                };
                format!("{}: {}{attempts}", clip(step.description.trim(), 60), clip(reason, 120))
            })
            .collect();
        let rest = failed.len().saturating_sub(MAX_NAMED_FAILURES);
        let tail = if rest > 0 { format!(", and {rest} more") } else { String::new() };
        out.push_str(&format!("\nFailed: {} - {}{tail}", failed.len(), named.join("; ")));
    }

    if skipped > 0 {
        out.push_str(&format!("\nSkipped: {skipped}"));
    }
    // A request that named several tasks is reported one task at a time. The
    // run-wide count above answers "how much of the work is done"; it cannot
    // answer "which of the four tasks did not finish", and that is the question
    // a reader with four tasks actually has.
    let roots = plan.roots();
    if roots.len() > 1 {
        out.push_str("\nTasks:");
        for root in roots {
            out.push_str(&format!("\n- {}", crate::branch::digest(plan, root.number)));
        }
    }
    if !plan.remaining.is_empty() {
        out.push_str(&format!(
            "\nStill to do: {} (this turn ran out of steps before it got there)",
            plan.remaining.len()
        ));
    }
    out
}

/// The paths a set of steps names, as the plan wrote them.
///
/// A bound path (`STEP_3.result`) is not one: it is resolved when the step
/// runs, and the literal is not a path this run may touch.
pub fn declared_paths(steps: &[PlanStep]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for step in steps {
        for key in ["path", "source", "destination"] {
            let Some(raw) = step.parameters.get(key).and_then(Value::as_str) else {
                continue;
            };
            let trimmed = raw.trim();
            if trimmed.is_empty() || crate::bindings::has_reference(&Value::String(trimmed.to_string()))
            {
                continue;
            }
            out.push(trimmed.to_string());
        }
    }
    out.sort();
    out.dedup();
    out
}

/// Whether a step's parameters name this path, compared the way the tools
/// resolve it.
fn names_path(params: &Value, workspace: &Path, wanted: &str) -> bool {
    for key in ["path", "source", "destination"] {
        let Some(raw) = params.get(key).and_then(Value::as_str).map(str::trim) else {
            continue;
        };
        if raw.is_empty() {
            continue;
        }
        let Ok(resolved) = crate::tools::sandbox::resolve_workspace(workspace, raw) else {
            continue;
        };
        if crate::tools::sandbox::display_path(workspace, &resolved) == wanted {
            return true;
        }
    }
    false
}

/// The deliverables this run owed and did not produce.
///
/// A deliverable is produced when a step naming its path reached `Done` - that
/// step's own acceptance probe has already read the file - or when the file is
/// there, not empty, and written after `since`, which is the case for a
/// `shell` command that wrote it and no step names the path. The timestamp is
/// what stops a file that was already in the folder from passing for work this
/// run did: a request to "write report.md" over an old report.md owes a new
/// one.
///
/// No step naming it at all, and no file, is the h1 case: the plan read
/// everything and wrote nothing, and the turn answered honestly about a file
/// it never owed. It owed one; it just never said so.
pub fn missing_deliverables(plan: &Plan, workspace: &Path, since: SystemTime) -> Vec<String> {
    let mut missing = Vec::new();
    for deliverable in &plan.deliverables {
        let Ok(resolved) = crate::tools::sandbox::resolve_workspace(workspace, &deliverable.path)
        else {
            continue;
        };
        let wanted = crate::tools::sandbox::display_path(workspace, &resolved);
        let steps: Vec<&PlanStep> = plan.steps.iter().filter(|step| !step.is_answer()).collect();
        let named = steps.iter().any(|step| {
            step.status == StepStatus::Done && names_path(&step.parameters, workspace, &wanted)
        });
        let fresh = std::fs::metadata(&resolved)
            .map(|meta| meta.len() > 0 && meta.modified().map(|at| at >= since).unwrap_or(false))
            .unwrap_or(false);
        if named || fresh {
            continue;
        }
        let attempted = steps
            .iter()
            .any(|step| names_path(&step.parameters, workspace, &wanted));
        let existed = std::fs::metadata(&resolved).map(|meta| meta.len() > 0).unwrap_or(false);
        missing.push(if attempted {
            format!("{} (a step tried and did not finish)", deliverable.path)
        } else if existed {
            format!("{} (was already there; this run did not write it)", deliverable.path)
        } else {
            format!("{} (no step wrote it)", deliverable.path)
        });
    }
    missing
}

/// The path a step names that this run was not allowed to touch, if any.
///
/// An empty scope means the run declared none, and nothing is refused. A path
/// that does not resolve inside the workspace is a violation too: the resolver
/// is the same one every tool uses, so an escape attempt never reaches a tool.
pub fn scope_violation(scope: &[String], params: &Value, workspace: &Path) -> Option<String> {
    if scope.is_empty() {
        return None;
    }
    let allowed: Vec<String> = scope
        .iter()
        .filter_map(|raw| {
            crate::tools::sandbox::resolve_workspace(workspace, raw)
                .ok()
                .map(|resolved| crate::tools::sandbox::display_path(workspace, &resolved))
        })
        .collect();
    for key in ["path", "source", "destination"] {
        let Some(raw) = params.get(key).and_then(Value::as_str).map(str::trim).filter(|v| !v.is_empty())
        else {
            continue;
        };
        let Ok(resolved) = crate::tools::sandbox::resolve_workspace(workspace, raw) else {
            return Some(format!("{raw} is outside the workspace"));
        };
        let display = crate::tools::sandbox::display_path(workspace, &resolved);
        if !allowed.iter().any(|path| *path == display) {
            return Some(format!("{display} is outside this run's scope"));
        }
    }
    None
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
    use serde_json::json;

    fn step(number: usize, tool: &str, status: StepStatus, error: Option<&str>) -> PlanStep {
        PlanStep {
            number,
            description: format!("step {number} on batch/doc{number:02}.md"),
            tool: Some(tool.to_string()),
            parameters: json!({"path": format!("batch/doc{number:02}.md")}),
            status,
            error: error.map(str::to_string),
            ..PlanStep::default()
        }
    }

    fn plan(steps: Vec<PlanStep>) -> Plan {
        let mut plan = Plan {
            goal: "g".into(),
            steps,
            remaining: Vec::new(),
            scope: Vec::new(),
            deliverables: Vec::new(),
        };
        plan.renumber();
        plan
    }

    /// The count the reply has to state, and the reason it has to name.
    #[test]
    fn the_report_counts_what_the_state_says() {
        let mut steps: Vec<PlanStep> = (1..=22).map(|n| step(n, "append_line", StepStatus::Done, None)).collect();
        steps.push(step(23, "append_line", StepStatus::Failed, Some("could not read as text")));
        let report = render(&plan(steps));
        assert!(report.starts_with("Done: 22/23"), "{report}");
        assert!(report.contains("Failed: 1"), "{report}");
        assert!(report.contains("could not read as text"), "{report}");
    }

    /// An unchecked step is not a checked one, and the report says which is
    /// which instead of rounding the difference away.
    #[test]
    fn an_unverified_step_is_counted_apart_from_a_verified_one() {
        let mut done = step(1, "append_line", StepStatus::Done, None);
        done.verification = Some("l1".into());
        let mut unchecked = step(2, "read", StepStatus::Done, None);
        unchecked.verification = Some("none".into());
        let report = render(&plan(vec![done, unchecked]));
        assert!(report.contains("Done: 2/2 (verified 1, unverified 1)"), "{report}");
    }

    /// Work the turn did not reach is part of the answer, or the reply reads as
    /// if the request were finished.
    #[test]
    fn the_report_says_what_is_still_to_do() {
        let mut plan = plan(vec![step(1, "append_line", StepStatus::Done, None)]);
        plan.remaining = vec!["append to batch/doc02.md".into(), "append to batch/doc03.md".into()];
        let report = render(&plan);
        assert!(report.contains("Still to do: 2"), "{report}");
    }

    /// The answer step is not work, and must not inflate the count.
    #[test]
    fn the_answer_step_is_not_counted_as_a_job() {
        let mut steps = vec![step(1, "append_line", StepStatus::Done, None)];
        steps.push(PlanStep { description: "Report".into(), tool: None, ..PlanStep::default() });
        let report = render(&plan(steps));
        assert!(report.starts_with("Done: 1/1"), "{report}");
    }

    /// A branch is a task, not a job. Counting the task nodes as work reported
    /// `Done: 3/6` for three finished steps under three tasks - half the work
    /// missing, according to a line that was supposed to be the honest one.
    #[test]
    fn a_branch_node_is_not_counted_as_a_job() {
        let steps = vec![
            PlanStep {
                number: 1,
                description: "task one".into(),
                kind: jynuu_protocol::NodeKind::Branch,
                ..PlanStep::default()
            },
            step(2, "append_line", StepStatus::Done, None),
        ];
        let report = render(&plan(steps));
        assert!(report.starts_with("Done: 1/1"), "{report}");
    }

    /// Four tasks, each reported on its own. The run-wide count says how much
    /// of the work is done; only this says which task did not finish.
    #[test]
    fn the_report_names_each_task_separately() {
        let mut first = step(2, "write", StepStatus::Done, None);
        first.description = "write a.md".into();
        first.parameters = json!({"path": "a.md"});
        let mut second = step(4, "write", StepStatus::Failed, Some("disk full"));
        second.description = "write b.md".into();
        second.parameters = json!({"path": "b.md"});
        let steps = vec![
            PlanStep {
                number: 1,
                description: "task one".into(),
                kind: jynuu_protocol::NodeKind::Branch,
                ..PlanStep::default()
            },
            PlanStep { parent: Some(1), depth: 1, ..first },
            PlanStep {
                number: 3,
                description: "task two".into(),
                kind: jynuu_protocol::NodeKind::Branch,
                ..PlanStep::default()
            },
            PlanStep { parent: Some(3), depth: 1, ..second },
        ];
        let report = render(&plan(steps));
        assert!(report.contains("Tasks:"), "{report}");
        assert!(report.contains("- task one: done 1/1, wrote a.md"), "{report}");
        assert!(
            report.contains("- task two: partial 0/1, failed step 4 (disk full)"),
            "{report}"
        );
    }

    /// The scope gate: a fan-out of 24 files may not touch a 25th.
    #[test]
    fn a_path_outside_the_scope_is_a_violation() {
        let workspace = std::env::temp_dir().join(format!("jynuu-scope-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(workspace.join("batch")).unwrap();
        std::fs::write(workspace.join("batch/doc01.md"), "x").unwrap();
        std::fs::write(workspace.join("notes.md"), "x").unwrap();
        let scope = vec!["batch/doc01.md".to_string()];

        assert!(scope_violation(&scope, &json!({"path": "batch/doc01.md"}), &workspace).is_none());
        let outside = scope_violation(&scope, &json!({"path": "notes.md"}), &workspace)
            .expect("notes.md was never in scope");
        assert!(outside.contains("outside this run's scope"), "{outside}");

        let escape = scope_violation(&scope, &json!({"path": "../secret.txt"}), &workspace)
            .expect("an escape attempt is a violation, not a pass");
        assert!(escape.contains("outside the workspace"), "{escape}");
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A run that declared no scope is not gated - the gate exists for fan-out,
    /// not for every turn.
    #[test]
    fn an_empty_scope_refuses_nothing() {
        let workspace = std::env::temp_dir();
        assert!(scope_violation(&[], &json!({"path": "anything.md"}), &workspace).is_none());
    }

    /// A scope entry is resolved the way a step's path is, so `./a.md` and
    /// `a.md` are the same file rather than a silent violation.
    #[test]
    fn a_scope_entry_is_resolved_like_a_step_path() {
        let workspace = std::env::temp_dir().join(format!("jynuu-scope-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::write(workspace.join("a.md"), "x").unwrap();
        let scope = vec!["./a.md".to_string()];
        assert!(scope_violation(&scope, &json!({"path": "a.md"}), &workspace).is_none());
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A bound path is not a path this run declared.
    #[test]
    fn a_bound_path_is_not_a_declared_path() {
        let steps = vec![
            PlanStep {
                tool: Some("read".into()),
                parameters: json!({"path": "a.md"}),
                ..PlanStep::default()
            },
            PlanStep {
                tool: Some("edit".into()),
                parameters: json!({"path": "STEP_1.result", "oldString": "x"}),
                ..PlanStep::default()
            },
        ];
        assert_eq!(declared_paths(&steps), vec!["a.md".to_string()]);
    }

    fn deliverable_plan(path: &str, steps: Vec<PlanStep>) -> Plan {
        Plan {
            goal: "g".into(),
            steps,
            remaining: Vec::new(),
            scope: Vec::new(),
            deliverables: vec![jynuu_protocol::Deliverable {
                path: path.to_string(),
                note: String::new(),
            }],
        }
    }

    /// The h1 case: the plan read everything and wrote nothing.
    #[test]
    fn a_deliverable_no_step_wrote_is_missing() {
        let workspace = std::env::temp_dir().join(format!("jynuu-deliv-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).unwrap();
        let plan = deliverable_plan(
            "report.md",
            vec![PlanStep {
                number: 1,
                tool: Some("read".into()),
                parameters: json!({"path": "doc01.md"}),
                status: StepStatus::Done,
                ..PlanStep::default()
            }],
        );
        let missing = missing_deliverables(&plan, &workspace, SystemTime::UNIX_EPOCH);
        assert_eq!(missing.len(), 1);
        assert!(missing[0].contains("no step wrote it"), "{:?}", missing);
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A report.md that was already in the folder is not the one this run was
    /// asked for. Counting it as produced is the false pass that lets a run
    /// read 25 files, change nothing, and still report success.
    #[test]
    fn a_deliverable_that_predates_the_run_is_missing() {
        let workspace = std::env::temp_dir().join(format!("jynuu-deliv-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::write(workspace.join("report.md"), "# last year's report\n").unwrap();
        let plan = deliverable_plan(
            "report.md",
            vec![PlanStep {
                number: 1,
                tool: Some("read".into()),
                parameters: json!({"path": "doc01.md"}),
                status: StepStatus::Done,
                ..PlanStep::default()
            }],
        );
        let since = SystemTime::now() + std::time::Duration::from_secs(60);
        let missing = missing_deliverables(&plan, &workspace, since);
        assert_eq!(missing.len(), 1);
        assert!(missing[0].contains("was already there"), "{:?}", missing);
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A `shell` command that writes the file names no path, so the file itself
    /// is the evidence - as long as this run is what wrote it.
    #[test]
    fn a_deliverable_a_command_wrote_is_produced() {
        let workspace = std::env::temp_dir().join(format!("jynuu-deliv-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::write(workspace.join("report.md"), "# this run's report\n").unwrap();
        let plan = deliverable_plan(
            "report.md",
            vec![PlanStep {
                number: 1,
                tool: Some("shell".into()),
                parameters: json!({"command": "make report.md"}),
                status: StepStatus::Done,
                ..PlanStep::default()
            }],
        );
        let since = SystemTime::now() - std::time::Duration::from_secs(60);
        assert!(missing_deliverables(&plan, &workspace, since).is_empty());
        let _ = std::fs::remove_dir_all(&workspace);
    }

    #[test]
    fn a_deliverable_a_failed_step_touched_is_reported_as_attempted() {
        let workspace = std::env::temp_dir().join(format!("jynuu-deliv-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).unwrap();
        let plan = deliverable_plan(
            "report.md",
            vec![PlanStep {
                number: 1,
                tool: Some("write".into()),
                parameters: json!({"path": "report.md"}),
                status: StepStatus::Failed,
                ..PlanStep::default()
            }],
        );
        let missing = missing_deliverables(&plan, &workspace, SystemTime::UNIX_EPOCH);
        assert!(missing[0].contains("did not finish"), "{:?}", missing);
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// The step's own acceptance probe already read the file, so a finished
    /// step that names the path is the deliverable.
    #[test]
    fn a_deliverable_a_finished_step_wrote_is_produced() {
        let workspace = std::env::temp_dir().join(format!("jynuu-deliv-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&workspace).unwrap();
        let plan = deliverable_plan(
            "report.md",
            vec![PlanStep {
                number: 1,
                tool: Some("write".into()),
                parameters: json!({"path": "report.md"}),
                status: StepStatus::Done,
                ..PlanStep::default()
            }],
        );
        assert!(missing_deliverables(&plan, &workspace, SystemTime::UNIX_EPOCH).is_empty());
        let _ = std::fs::remove_dir_all(&workspace);
    }
}
