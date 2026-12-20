//! What a plan that arrives mid-run must still be true of.
//!
//! A plan is asked for again in two places - the next batch of a long request,
//! and the one step that closes a gap after the answer step - and both are model
//! output arriving at a run that already has state. The second plan is not a
//! plan for the same job unless it agrees with the first one about three things:
//!
//! * work that is done stays done. A batch that re-plans a finished step runs it
//!   a second time: a second append to a file that already has the line, a
//!   second download of a model already on disk;
//! * the plan stays a plan. Growth is bounded, because a model that keeps
//!   planning batches is a run that never reaches its answer;
//! * the tools are the ones this turn may use. A step naming a tool the preset
//!   dropped is a step that would be discarded after the call that wrote it.
//!
//! "Work that is done stays done" is structural as well as checked: the caller
//! truncates the plan at the answer step it is standing on, and every finished
//! step is before that index, so a batch cannot drop one by omitting it. What it
//! *can* do is repeat it, which is what this module refuses.
//!
//! Nothing here is a heuristic about prose. Every rule is a comparison against
//! state the run already has, so a refusal is a fact and not a judgement.
//!
//! One rule of the architecture is deliberately not checked here. "Every job has
//! an acceptance check, or is marked unverified" is decided when the step runs:
//! `acceptance::apply` derives the check from the call and writes `none` when
//! nothing deterministic can be checked. A step entering a plan has no
//! verification yet by construction, so asking for one at merge time would be a
//! second owner of that fact - and the second owner is the one that drifts.

use jynuu_protocol::{Plan, PlanStep};

/// Why a plan that arrived mid-run was not merged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reject {
    /// The batch plans a step that has already finished.
    RepeatsDone { description: String },
    /// The batch plans the same step twice.
    Duplicates { description: String },
    /// Merging it would take the plan past the length it is allowed.
    TooLong { would_be: usize, cap: usize },
    /// A step names a tool this turn cannot use.
    OutsideScope { tool: String },
    /// The continuation repeats the batch it belongs to.
    ContinuationRepeats { line: String },
}

impl Reject {
    /// One sentence for the reader, naming the step and what was wrong with it.
    ///
    /// It says what was kept as well as what was refused: a notice that only
    /// says "rejected" leaves a reader wondering whether the plan was replaced
    /// by something worse.
    pub fn note(&self) -> String {
        match self {
            Reject::RepeatsDone { description } => format!(
                "The next batch planned \"{description}\" again, which this run already did; \
                 keeping the plan as it was."
            ),
            Reject::Duplicates { description } => format!(
                "The next batch planned \"{description}\" twice in one batch; keeping the plan as \
                 it was."
            ),
            Reject::TooLong { would_be, cap } => format!(
                "The next batch would take the plan to {would_be} steps, past the {cap} a run of \
                 this size may hold; keeping the plan as it was and answering with what ran."
            ),
            Reject::OutsideScope { tool } => format!(
                "The next batch planned `{tool}`, which this run cannot use; keeping the plan as it \
                 was."
            ),
            Reject::ContinuationRepeats { line } => format!(
                "The continuation lists \"{line}\" again, which this batch already does; keeping \
                 the plan as it was."
            ),
        }
    }
}

/// How long the plan may get.
///
/// `steps` is a total, not a per-batch allowance: a plan grows by one batch at a
/// time, and the ceiling is what stops a run that keeps planning from never
/// reaching its answer.
pub struct Room {
    pub steps: usize,
}

/// Check a batch before it is merged into a run that already has a plan.
///
/// `done` is the descriptions of the steps that finished, `allowed` the tools
/// this turn may use, and `plan` the plan the batch would join - all four are
/// state the run has, so every refusal below is a fact about the run.
///
/// `retiring` is how many steps at the end of `plan` the merge throws away, and
/// it is passed in rather than counted: the answer step an earlier re-plan
/// retired stays in the list, so counting every answer step made the plan look
/// shorter than the merge would make it, and one plan slipped past its cap per
/// earlier round.
pub fn check_batch(
    batch: &Plan,
    plan: &Plan,
    retiring: usize,
    done: &[String],
    allowed: &[String],
    room: &Room,
) -> Result<(), Reject> {
    let mut seen: Vec<String> = Vec::new();
    for step in &batch.steps {
        // An answer step has no work to repeat and no tool to check.
        let Some(tool) = step.tool.as_deref() else {
            continue;
        };
        if !allowed.iter().any(|name| name == tool) {
            return Err(Reject::OutsideScope { tool: tool.to_string() });
        }
        let key = comparable(&step.description);
        if !key.is_empty() && done.iter().any(|line| comparable(line) == key) {
            return Err(Reject::RepeatsDone { description: step.description.clone() });
        }
        if !key.is_empty() && seen.contains(&key) {
            return Err(Reject::Duplicates { description: step.description.clone() });
        }
        seen.push(key);
    }

    let would_be = plan.steps.len() + batch.steps.len() - retiring.min(plan.steps.len());
    if would_be > room.steps {
        return Err(Reject::TooLong { would_be, cap: room.steps });
    }

    // A continuation line that repeats a step of this batch is a line the next
    // batch would do twice: the model wrote the work in `steps` and then again
    // in `remaining`, and the second copy is what a later batch plans from.
    for line in &batch.remaining {
        let key = comparable(line);
        if !key.is_empty() && seen.contains(&key) {
            return Err(Reject::ContinuationRepeats { line: line.clone() });
        }
    }
    Ok(())
}

/// Check one step added by a re-plan, which is a batch of one.
///
/// The gap-closing re-plan adds a single step to a plan that already ran, so the
/// rules are the same ones - a description that repeats finished work, a tool
/// outside this turn, a plan past its ceiling. Kept as one implementation
/// because two lists of rules for the same gate is how they start to disagree.
pub fn check_step(
    step: &PlanStep,
    plan: &Plan,
    done: &[String],
    allowed: &[String],
    room: &Room,
) -> Result<(), Reject> {
    // The merge adds the step and the answer step that follows it, and retires
    // nothing, so both are counted and the plan keeps the answer step it has.
    let single = Plan {
        goal: plan.goal.clone(),
        steps: vec![
            step.clone(),
            PlanStep {
                number: 0,
                description: "Answer the request using what the tools found".into(),
                tool: None,
                ..PlanStep::default()
            },
        ],
        remaining: Vec::new(),
        ..Plan::default()
    };
    check_batch(&single, plan, 0, done, allowed, room)
}

/// A description reduced to what two descriptions have in common when they mean
/// the same step: case, spacing and trailing punctuation are noise, the words
/// are not.
fn comparable(text: &str) -> String {
    text.to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_end_matches(['.', ';', ':'])
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use jynuu_protocol::{PlanStep, StepStatus};

    fn step(description: &str, tool: Option<&str>) -> PlanStep {
        PlanStep {
            description: description.to_string(),
            tool: tool.map(str::to_string),
            status: StepStatus::Pending,
            ..PlanStep::default()
        }
    }

    fn plan(steps: Vec<PlanStep>, remaining: &[&str]) -> Plan {
        Plan {
            goal: "the request".to_string(),
            steps,
            remaining: remaining.iter().map(|line| line.to_string()).collect(),
            ..Plan::default()
        }
    }

    fn room(steps: usize) -> Room {
        Room { steps }
    }

    fn allowed() -> Vec<String> {
        vec!["read_file".to_string(), "write_file".to_string(), "append_line".to_string()]
    }

    /// The step is done; the next batch plans it again under the same words.
    /// Merging that runs it twice, which for an append is a second line in a
    /// file that already has one.
    #[test]
    fn a_replan_that_drops_a_completed_step_is_rejected() {
        let running = plan(vec![step("Write a.md", Some("write_file")), step("Answer", None)], &[]);
        let done = vec!["Write a.md".to_string()];
        let batch = plan(
            vec![
                step("write a.md.", Some("write_file")),
                step("Write b.md", Some("write_file")),
                step("Answer", None),
            ],
            &[],
        );

        assert_eq!(
            check_batch(&batch, &running, 1, &done, &allowed(), &room(20)),
            Err(Reject::RepeatsDone { description: "write a.md.".to_string() }),
            "case and a full stop are not a different step"
        );
    }

    /// A model that answers "plan the next batch" with a plan longer than the
    /// run may hold is a run that never reaches its answer step.
    #[test]
    fn a_replan_that_grows_past_the_cap_is_rejected() {
        let running = plan(vec![step("Write a.md", Some("write_file")), step("Answer", None)], &[]);
        let batch = plan(
            vec![
                step("Write b.md", Some("write_file")),
                step("Write c.md", Some("write_file")),
                step("Write d.md", Some("write_file")),
                step("Answer", None),
            ],
            &[],
        );

        assert_eq!(
            check_batch(&batch, &running, 1, &[], &allowed(), &room(4)),
            Err(Reject::TooLong { would_be: 5, cap: 4 }),
            "one tool step is already done, and the retired answer step does not count"
        );
    }

    /// A step naming a tool the preset dropped would be discarded after the
    /// model call that wrote it - so it is refused before the merge, and the
    /// notice can name the tool.
    #[test]
    fn a_replan_outside_the_scope_is_rejected() {
        let running = plan(vec![step("Answer", None)], &[]);
        let batch = plan(
            vec![step("Run the tests", Some("run_command")), step("Answer", None)],
            &[],
        );

        assert_eq!(
            check_batch(&batch, &running, 1, &[], &allowed(), &room(20)),
            Err(Reject::OutsideScope { tool: "run_command".to_string() })
        );
    }

    /// The same work written in `steps` and again in `remaining`: the later
    /// batch plans from the continuation, so the duplicate is the one that runs.
    #[test]
    fn a_continuation_that_repeats_its_own_batch_is_rejected() {
        let running = plan(vec![step("Answer", None)], &[]);
        let batch = plan(
            vec![step("Write b.md", Some("write_file")), step("Answer", None)],
            &["write b.md", "Write c.md"],
        );

        assert_eq!(
            check_batch(&batch, &running, 1, &[], &allowed(), &room(20)),
            Err(Reject::ContinuationRepeats { line: "write b.md".to_string() })
        );
    }

    /// A batch that is longer than the room but repeats nothing is still a batch
    /// that would grow the plan, and growth is what the cap is for.
    #[test]
    fn a_batch_that_fits_is_accepted() {
        let running = plan(vec![step("Write a.md", Some("write_file")), step("Answer", None)], &[]);
        let batch = plan(
            vec![step("Write b.md", Some("write_file")), step("Answer", None)],
            &["Write c.md"],
        );

        assert_eq!(
            check_batch(&batch, &running, 1, &["Write a.md".to_string()], &allowed(), &room(20)),
            Ok(())
        );
    }

    /// An answer step retired by an earlier re-plan stays in the list, and the
    /// merge does not replace it. Counting it as replaced made the plan look
    /// shorter than it would be, so a plan slipped one step past its cap per
    /// earlier round.
    #[test]
    fn a_retired_answer_step_does_not_hide_growth() {
        let mut running = plan(
            vec![
                step("Write a.md", Some("write_file")),
                step("Answer", None),
                step("Write b.md", Some("write_file")),
                step("Answer", None),
            ],
            &[],
        );
        running.steps[1].status = StepStatus::Superseded;
        running.steps[1].superseded_in_replan = true;
        let batch = plan(
            vec![
                step("Write c.md", Some("write_file")),
                step("Write d.md", Some("write_file")),
                step("Answer", None),
            ],
            &[],
        );

        assert_eq!(
            check_batch(&batch, &running, 1, &[], &allowed(), &room(5)),
            Err(Reject::TooLong { would_be: 6, cap: 5 }),
            "only the answer step this merge retires does not count"
        );
    }

    /// The note is the whole visible effect of a refusal, so it names the step
    /// and says what was kept.
    #[test]
    fn a_refusal_note_says_what_was_kept() {
        let note = Reject::RepeatsDone { description: "Write a.md".to_string() }.note();
        assert!(note.contains("Write a.md"), "{note}");
        assert!(note.contains("keeping the plan as it was"), "{note}");
    }
}
