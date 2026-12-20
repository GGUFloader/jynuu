//! A detected fan-out, turned into a plan the agent already knows how to run.
//!
//! This is Part I's decomposer for the one request shape it can do in code: a
//! single operation over a list of items. The model is not asked to write this
//! plan, and is not shown how many items it has. It never sees "48 steps",
//! because the number never reaches a prompt.
//!
//! The plan is still a plan: `agent::run` validates it through
//! `drop_unrunnable_steps`, announces it through `Transport::plan`, and refuses
//! a tool the preset does not allow. Nothing bypasses the gate.

use jynuu_core::fanout::Fanout;
use jynuu_protocol::{Plan, PlanStep, StepStatus};
use serde_json::json;
use std::path::Path;

/// Build the plan for a fan-out.
///
/// One `append_line` step per item, in the order the detector sorted them, so
/// the transcript reads like the folder does. Anything past
/// `TURN_STEP_CEILING` becomes a line in `Plan.remaining`, which the turn
/// already knows how to spend as the next batch - the same mechanism a long
/// planner-written plan uses, with no second implementation.
pub fn plan(fanout: &Fanout, workspace: &Path) -> Plan {
    let (run, left) = fanout.split();
    let goal = format!(
        "Append \"{}\" to {} ({} file{})",
        fanout.line,
        fanout.scope,
        fanout.items.len(),
        if fanout.items.len() == 1 { "" } else { "s" }
    );

    let mut steps: Vec<PlanStep> = fanout
        .items
        .iter()
        .take(run)
        .enumerate()
        .map(|(index, item)| {
            let path = crate::tools::sandbox::display_path(workspace, item);
            PlanStep {
                number: index + 1,
                description: format!("Append \"{}\" to {path}", fanout.line),
                tool: Some("append_line".to_string()),
                parameters: json!({"path": path, "line": fanout.line}),
                status: StepStatus::Pending,
                ..PlanStep::default()
            }
        })
        .collect();

    // The answer step is the turn's report. The evidence it is given is one
    // short line per file, so a 24-item fan-out costs one answer call, not 24.
    steps.push(PlanStep {
        number: steps.len() + 1,
        description: "Report which files were changed".to_string(),
        tool: None,
        parameters: json!({}),
        status: StepStatus::Pending,
        ..PlanStep::default()
    });

    let remaining: Vec<String> = fanout
        .items
        .iter()
        .skip(run)
        .map(|item| {
            format!(
                "append \"{}\" to {}",
                fanout.line,
                crate::tools::sandbox::display_path(workspace, item)
            )
        })
        .collect();

    debug_assert_eq!(left, remaining.len());
    // The scope is every item the request resolved, not only the ones this
    // turn runs: a continuation must not be able to widen the blast radius.
    let scope = fanout
        .items
        .iter()
        .map(|item| crate::tools::sandbox::display_path(workspace, item))
        .collect();
    Plan { goal, steps, remaining, scope, deliverables: Vec::new() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jynuu_core::config::FANOUT_MAX_ITEMS;
    use std::path::PathBuf;

    fn fanout(count: usize) -> Fanout {
        Fanout {
            line: "reviewed".into(),
            items: (0..count)
                .map(|index| PathBuf::from(format!("/work/docs/f{index:02}.md")))
                .collect(),
            scope: "every .md file in docs".into(),
        }
    }

    /// One step per file, each carrying the line, and one answer step.
    #[test]
    fn every_item_gets_its_own_step() {
        let plan = plan(&fanout(3), Path::new("/work"));
        assert_eq!(plan.steps.len(), 4);
        assert_eq!(plan.steps[0].tool.as_deref(), Some("append_line"));
        assert_eq!(plan.steps[0].parameters["path"], "docs/f00.md");
        assert_eq!(plan.steps[0].parameters["line"], "reviewed");
        assert_eq!(plan.steps[2].parameters["path"], "docs/f02.md");
        assert!(plan.steps[3].is_answer());
        assert!(plan.remaining.is_empty());
    }

    /// The number of files is in the goal, so the reader can see the size of
    /// the job even though the model never does.
    #[test]
    fn the_goal_names_the_count_and_the_scope() {
        let plan = plan(&fanout(24), Path::new("/work"));
        assert!(plan.goal.contains("24 files"), "{}", plan.goal);
        assert!(plan.goal.contains("every .md file in docs"), "{}", plan.goal);
    }

    /// Past the turn's ceiling the work travels in `remaining` instead of being
    /// dropped, which is the difference between a partial result and a lie.
    #[test]
    fn the_overflow_travels_in_remaining() {
        let count = FANOUT_MAX_ITEMS + 5;
        let plan = plan(&fanout(count), Path::new("/work"));
        assert_eq!(plan.steps.len(), FANOUT_MAX_ITEMS + 1, "the ceiling plus the answer");
        assert_eq!(plan.remaining.len(), 5);
        assert!(plan.remaining[0].contains("f256.md"));
    }

    /// The scope is what the gate checks against, so it has to be the resolved
    /// item list - and it has to include the items this turn does not run.
    #[test]
    fn the_scope_covers_every_item_not_only_the_ones_that_run() {
        let count = FANOUT_MAX_ITEMS + 5;
        let plan = plan(&fanout(count), Path::new("/work"));
        assert_eq!(plan.scope.len(), count);
        assert!(plan.scope.iter().any(|path| path == "docs/f256.md"));
    }
}
