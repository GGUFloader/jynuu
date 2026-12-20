//! Branches: the work the model plans when the run arrives at it.
//!
//! A plan written before the work cannot contain the work's data. That is not
//! a property of this model - it is a property of planning - and it is why the
//! x5 benchmark guessed 24 anchors and lost 68 steps. The fix is not a better
//! guess; it is a unit that is allowed to be planned late.
//!
//! A branch is that unit. It is named up front (the request's own tasks, one
//! line each) and *drafted* when the run reaches it, with only that task in
//! context. Its children are grafted into the plan right after it, so the
//! execution order stays one node at a time: no scheduler, no parallelism.
//!
//! Two invariants hold this together:
//!
//! * **Grafting only shifts later steps.** Children are inserted immediately
//!   after their branch, so every step before them keeps its number, and a
//!   `STEP_<n>.result` reference - which only ever points backwards - stays
//!   true. Inserting anywhere else would silently repoint every binding in the
//!   plan.
//! * **A closed branch leaves one digest line.** The parent and the report read
//!   that, not the branch's raw results. Twenty-four read results folded into
//!   one line is what lets four tasks share a 32k context.

use jynuu_protocol::{NodeKind, Plan, PlanStep, StepStatus};

/// How many times one task may be drafted before the run stops asking.
///
/// Two: the first draft plans the task, the second is the continuation the
/// first one said it could not fit. A third would be a task the model cannot
/// size, and asking again is how a turn spends an hour learning nothing.
pub use jynuu_core::config::BRANCH_DRAFTS;

/// Insert a drafted plan's steps under `branch`.
///
/// Returns how many steps were grafted. The draft's own answer step is dropped:
/// a branch does not answer the request, and a second answer step in the plan
/// is a second place the turn could stop.
///
/// `STEP_<n>.result` inside the draft is draft-local - the note the model was
/// given says so - and is rewritten to the numbers the steps will actually
/// have. A reference to a number the draft does not contain is left alone: it
/// was written about the plan, not about the draft.
pub fn graft(plan: &mut Plan, branch: usize, drafted: &Plan) -> Result<usize, String> {
    let index = plan
        .steps
        .iter()
        .position(|step| step.number == branch)
        .ok_or_else(|| format!("branch {branch} is not in the plan"))?;
    let depth = plan.steps[index].depth;
    let children: Vec<PlanStep> = drafted
        .steps
        .iter()
        .filter(|step| !step.is_answer())
        .cloned()
        .collect();
    if children.is_empty() {
        return Err("the branch plan had no steps".to_string());
    }
    let count = children.len();
    let first = index + 2; // 1-based number of the first grafted step
    let grafted: Vec<PlanStep> = children
        .into_iter()
        .enumerate()
        .map(|(offset, mut step)| {
            step.parent = Some(branch);
            step.depth = depth.saturating_add(1);
            step.kind = NodeKind::Call;
            step.status = StepStatus::Pending;
            step.number = first + offset;
            step.parameters = rewrite_references(&step.parameters, count, first);
            step
        })
        .collect();
    plan.steps.splice(index + 1..index + 1, grafted);
    plan.renumber();
    Ok(count)
}

/// Point a draft's own references at the numbers its steps will have.
fn rewrite_references(value: &serde_json::Value, count: usize, first: usize) -> serde_json::Value {
    let text = value.to_string();
    let mut out = text;
    for local in (1..=count).rev() {
        out = out.replace(
            &format!("STEP_{local}.result"),
            &format!("STEP_{}.result", first + local - 1),
        );
    }
    serde_json::from_str(&out).unwrap_or_else(|_| value.clone())
}

/// What a branch leaves behind for its parent, the report, and a later task.
///
/// One line, counted from the steps themselves: how much of the task finished,
/// and what it produced or lost. The raw results are not here on purpose - they
/// are already in the plan, and a digest that repeated them would be the same
/// context spent twice.
pub fn digest(plan: &Plan, branch: usize) -> String {
    let Some(node) = plan.steps.iter().find(|step| step.number == branch) else {
        return String::new();
    };
    let steps: Vec<&PlanStep> = plan
        .subtree(branch)
        .into_iter()
        .filter(|step| !step.is_answer() && !step.is_branch())
        .collect();
    // Three states, named, because they are three different answers to "did
    // this task happen": done, partial, and not started. A task the turn never
    // reached used to be reported as "0/3 done", which reads as a task that ran
    // and lost every step - the one thing a report may not imply.
    let said = node.error.as_deref().map(str::trim).filter(|text| !text.is_empty());
    if steps.is_empty() {
        let why = said.unwrap_or("it was never planned");
        return format!("{}: not started ({why})", node.description);
    }
    let done = steps.iter().filter(|step| step.status == StepStatus::Done).count();
    let total = steps.len();
    let began = steps.iter().any(|step| step.status != StepStatus::Pending);
    if done < total && !began {
        let why = said.unwrap_or("the turn stopped before it reached this task");
        return format!("{}: not started ({why})", node.description);
    }
    let mut line = if done == total {
        format!("{}: done {done}/{total}", node.description)
    } else {
        format!("{}: partial {done}/{total}", node.description)
    };
    let produced: Vec<String> = steps
        .iter()
        .filter(|step| step.status == StepStatus::Done)
        .filter_map(|step| {
            let path = step.parameters.get("path").and_then(|value| value.as_str())?;
            matches!(step.tool.as_deref(), Some("write" | "edit" | "patch" | "append_line"))
                .then(|| path.to_string())
        })
        .collect();
    if !produced.is_empty() {
        line.push_str(&format!(", wrote {}", produced.join(", ")));
    }
    let failed: Vec<String> = steps
        .iter()
        .filter(|step| step.status == StepStatus::Failed)
        .map(|step| {
            let why = step
                .error
                .as_deref()
                .map(|error| jynuu_core::json::clip(error, 90))
                .unwrap_or_else(|| "failed".to_string());
            format!("step {} ({why})", step.number)
        })
        .collect();
    if !failed.is_empty() {
        line.push_str(&format!(", failed {}", failed.join(", ")));
    }
    // A task that stopped short says what stopped it, in the same line: a
    // reader asking "why is task two at 1 of 3" should not have to look at the
    // notices to find out.
    if done < total {
        if let Some(why) = said {
            line.push_str(&format!(", stopped: {}", jynuu_core::json::clip(why, 90)));
        }
    }
    // What the ladder's probe actually saw, from the last step that has one.
    // Without it a closed task says what it did and never whether the doing
    // held - which is the difference between "wrote a.md" and "wrote a.md, and
    // a.md does not contain the marker".
    if let Some(evidence) = steps
        .iter()
        .rev()
        .find_map(|step| step.evidence.as_deref().map(|text| text.trim()))
        .filter(|text| !text.is_empty())
    {
        line.push_str(&format!(
            "; probe saw {}",
            jynuu_core::json::clip(evidence, 120)
        ));
    }
    line
}

/// What a branch draft is told: which task this is, and what is already done.
///
/// The note is appended to the same plan prompt the turn started with, so the
/// preamble, the history and the request are byte-identical to the first call
/// and the engine's prefix cache survives - which on a CPU-bound model is the
/// difference between a branch costing seconds and costing minutes.
pub fn note(node: &PlanStep, done: &[String], budget: usize) -> String {
    let mut note = format!(
        "\n\nThis is one task of the request above, not the whole request.\n\
         Task: {}\n\
         Plan this task only, as {budget} steps or fewer, and make its last step answer this task.\n\
         Do not plan the request's other tasks: each is planned when the run reaches it.\n\
         The steps you write are numbered from this task's first step, so `STEP_1.result` is this\n\
         task's own first step. Anything an earlier task produced is summarised below.\n",
        node.description
    );
    if !done.is_empty() {
        note.push_str("\nAlready done in this request:\n");
        for line in done {
            note.push_str(&format!("- {line}\n"));
        }
    }
    note
}

/// Settle every branch's status from the steps under it.
///
/// A branch is never "run", so left alone it stays `Pending` and every reader
/// that counts statuses - the report, the UI's verdict - calls a finished run
/// incomplete. The status is not the branch's own work; it is the state of its
/// subtree, which is why it is computed here, in one pass, from the steps
/// themselves and never from a sentence about them.
///
/// A branch with no children keeps whatever it already had: it was either
/// never reached (still pending, which is true) or it failed to draft, and its
/// reason is already on it.
pub fn close(plan: &mut Plan) {
    let branches: Vec<usize> = plan
        .steps
        .iter()
        .filter(|step| step.is_branch())
        .map(|step| step.number)
        .collect();
    for number in branches {
        let children: Vec<(StepStatus, Option<String>)> = plan
            .subtree(number)
            .into_iter()
            .filter(|step| !step.is_branch() && !step.is_answer())
            .map(|step| (step.status, step.error.clone()))
            .collect();
        if children.is_empty() {
            continue;
        }
        let done = children.iter().filter(|(status, _)| *status == StepStatus::Done).count();
        let failed = children.iter().any(|(status, _)| *status == StepStatus::Failed);
        let status = if failed {
            StepStatus::Failed
        } else if done == children.len() {
            StepStatus::Done
        } else {
            // Not done and not failed: the turn stopped before it got here.
            StepStatus::Pending
        };
        if let Some(step) = plan.steps.iter_mut().find(|step| step.number == number) {
            step.status = status;
            step.evidence = Some(format!("{done}/{} steps under this task", children.len()));
            if status == StepStatus::Failed && step.error.is_none() {
                step.error = Some("a step under this task failed".to_string());
            }
        }
    }
}

/// Whether a task still has work in it.
///
/// Read from the steps under it, not from the branch's own status: a branch is
/// settled by `close` only at the end of the turn, so while the run is going
/// every branch is still `Pending` and "how many tasks are open" would always
/// be "all of them". That turned the fair share into a fixed split instead of
/// one that gives a finished task's room back to the rest - which is the reason
/// it is recomputed at each task at all.
pub fn open(plan: &Plan, root: usize) -> bool {
    let steps: Vec<&PlanStep> = plan
        .subtree(root)
        .into_iter()
        .filter(|step| !step.is_branch() && !step.is_answer())
        .collect();
    // A task with no steps yet has not been planned, which is work left.
    steps.is_empty()
        || steps.iter().any(|step| {
            !matches!(
                step.status,
                StepStatus::Done | StepStatus::Failed | StepStatus::Skipped | StepStatus::Superseded
            )
        })
}

/// How many tasks still have work left. Never zero: a caller divides by it.
pub fn open_tasks(plan: &Plan) -> usize {
    plan.roots()
        .into_iter()
        .filter(|root| open(plan, root.number))
        .count()
        .max(1)
}

/// How many steps one task may plan: its own share of what the turn has left.
///
/// This is the rule that keeps "four complex tasks" from degrading into the
/// first task and three apologies. Without it, task one drafts two batches at
/// the full preset budget, spends forty of the turn's sixty-four steps, and the
/// other three are retired at the ceiling - which is h1 at a larger scale, and
/// the reason a fair share is part of the tree rather than a nicety.
///
/// The share is recomputed at each task, so a task that finishes early gives
/// its unused room back to the ones after it.
pub fn share(plan: &Plan, preset_budget: usize, step_ceiling: usize) -> usize {
    let open = open_tasks(plan);
    let spent = plan
        .steps
        .iter()
        .filter(|step| !step.is_branch() && !step.is_answer())
        .count();
    let left = jynuu_core::config::TURN_STEP_CEILING.saturating_sub(spent);
    preset_budget
        .min(step_ceiling)
        .min((left / open).max(1))
}

/// How many model calls one task may spend: its own share of what the turn has
/// left for work.
///
/// `share` bounds a task's *steps*, and a step is usually free - on this machine
/// the cost is the call, and a task's draft is one call, minutes on a CPU-bound
/// model. Without a call share, task one drafts, is re-planned, drafts again,
/// and tasks two to four arrive at a spent turn: the same failure `share` fixes,
/// one level up, at the budget that actually runs out.
///
/// Recomputed at each task for the same reason `share` is: a task that finished
/// inside its room gives the rest back. A share of zero is not an error - it is
/// the answer "this turn cannot afford another task", and the report says so
/// instead of the task failing.
pub fn call_share(work_room: usize, open_tasks: usize) -> usize {
    work_room / open_tasks.max(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn branch(number: usize, goal: &str) -> PlanStep {
        PlanStep {
            number,
            description: goal.into(),
            kind: NodeKind::Branch,
            ..PlanStep::default()
        }
    }

    fn call(number: usize, path: &str, parent: Option<usize>) -> PlanStep {
        PlanStep {
            number,
            description: format!("write {path}"),
            tool: Some("write".into()),
            parameters: json!({ "path": path }),
            status: StepStatus::Pending,
            parent,
            depth: parent.map(|_| 1).unwrap_or(0),
            ..PlanStep::default()
        }
    }

    fn answer(number: usize) -> PlanStep {
        PlanStep { number, description: "answer".into(), ..PlanStep::default() }
    }

    fn tree() -> Plan {
        Plan {
            goal: "four tasks".into(),
            steps: vec![branch(1, "task one"), call(2, "a.md", Some(1)), branch(3, "task two"), answer(4)],
            ..Plan::default()
        }
    }

    #[test]
    fn grafting_puts_the_children_right_after_their_branch() {
        let mut plan = tree();
        let drafted = Plan {
            goal: "task two".into(),
            steps: vec![call(1, "b.md", None), call(2, "c.md", None), answer(3)],
            ..Plan::default()
        };
        let count = graft(&mut plan, 3, &drafted).unwrap();
        assert_eq!(count, 2);
        let order: Vec<String> = plan
            .steps
            .iter()
            .map(|step| format!("{}:{}", step.number, step.description))
            .collect();
        assert_eq!(
            order,
            vec![
                "1:task one".to_string(),
                "2:write a.md".to_string(),
                "3:task two".to_string(),
                "4:write b.md".to_string(),
                "5:write c.md".to_string(),
                "6:answer".to_string(),
            ]
        );
        assert_eq!(plan.steps[3].parent, Some(3), "the child serves its branch");
        assert_eq!(plan.steps[3].depth, 1);
        assert!(plan.steps.last().unwrap().is_answer(), "the answer stays last");
    }

    /// The invariant the whole binding scheme rests on: a graft never moves a
    /// step that comes before it, so `STEP_<n>.result` keeps meaning what it
    /// meant when the plan was written.
    #[test]
    fn grafting_never_moves_an_earlier_step() {
        let mut plan = tree();
        let before: Vec<usize> = plan.steps.iter().take(3).map(|step| step.number).collect();
        let drafted = Plan {
            goal: "task two".into(),
            steps: vec![call(1, "b.md", None), answer(2)],
            ..Plan::default()
        };
        graft(&mut plan, 3, &drafted).unwrap();
        let after: Vec<usize> = plan.steps.iter().take(3).map(|step| step.number).collect();
        assert_eq!(before, after);
    }

    /// The draft's `STEP_1` is its own first step, not the plan's.
    #[test]
    fn a_drafts_own_reference_is_rewritten_to_its_real_number() {
        let mut plan = tree();
        let mut second = call(2, "c.md", None);
        second.parameters = json!({ "path": "c.md", "content": "STEP_1.result" });
        let drafted = Plan { goal: "g".into(), steps: vec![call(1, "b.md", None), second], ..Plan::default() };
        graft(&mut plan, 3, &drafted).unwrap();
        let grafted = plan.steps.iter().find(|step| step.number == 5).unwrap();
        assert_eq!(grafted.parameters["content"], "STEP_4.result");
    }

    #[test]
    fn a_branch_plan_with_no_steps_is_refused() {
        let mut plan = tree();
        let drafted = Plan { goal: "g".into(), steps: vec![answer(1)], ..Plan::default() };
        assert!(graft(&mut plan, 3, &drafted).is_err());
        assert_eq!(plan.steps.len(), 4, "a refused graft changes nothing");
    }

    #[test]
    fn a_closed_branch_leaves_one_counted_line() {
        let mut plan = tree();
        plan.steps[1].status = StepStatus::Done;
        let line = digest(&plan, 1);
        assert!(line.starts_with("task one: done 1/1"), "{line}");
        assert!(line.contains("wrote a.md"), "{line}");
    }

    #[test]
    fn a_branch_that_lost_a_step_says_which_and_why() {
        let mut plan = tree();
        plan.steps[1].status = StepStatus::Failed;
        plan.steps[1].error = Some("the file is locked".into());
        let line = digest(&plan, 1);
        assert!(line.contains("partial 0/1"), "{line}");
        assert!(line.contains("step 2 (the file is locked)"), "{line}");
    }

    /// A digest that says what a task did and not what its probe saw cannot
    /// tell a later task whether the doing held.
    #[test]
    fn a_digest_carries_what_the_probe_saw() {
        let mut plan = tree();
        plan.steps[1].status = StepStatus::Done;
        plan.steps[1].evidence = Some("a.md is 0 bytes".into());
        let line = digest(&plan, 1);
        assert!(line.contains("probe saw a.md is 0 bytes"), "{line}");
    }

    #[test]
    fn an_unplanned_branch_says_so_instead_of_counting_nothing() {
        let plan = tree();
        assert_eq!(digest(&plan, 3), "task two: not started (it was never planned)");
    }

    /// A task the turn never reached has children and every one of them is
    /// `Pending`. Reporting that as "0/3 done" says a task ran and lost every
    /// step; it is the one thing the report may not imply.
    #[test]
    fn a_task_the_turn_never_reached_is_not_started() {
        let mut plan = tree();
        plan.steps.push(PlanStep {
            number: 5,
            description: "write d.md".into(),
            tool: Some("write".into()),
            parameters: json!({ "path": "d.md" }),
            parent: Some(3),
            depth: 1,
            ..PlanStep::default()
        });
        plan.renumber();
        let line = digest(&plan, 3);
        assert!(line.starts_with("task two: not started"), "{line}");
        assert!(!line.contains("0/2"), "nothing ran, so nothing is counted: {line}");
    }

    /// A task that stopped inside its own work says what stopped it, in the
    /// same line - a reader asking "why is task two at 1 of 3" should not have
    /// to go looking through the notices.
    #[test]
    fn a_task_that_stopped_short_says_what_stopped_it() {
        let mut plan = tree();
        plan.steps[1].status = StepStatus::Done;
        plan.steps.push(PlanStep {
            number: 5,
            description: "write d.md".into(),
            tool: Some("write".into()),
            parameters: json!({ "path": "d.md" }),
            status: StepStatus::Skipped,
            parent: Some(3),
            depth: 1,
            ..PlanStep::default()
        });
        plan.steps[2].error = Some("this task's share of the turn's calls is spent".into());
        plan.renumber();
        let line = digest(&plan, 3);
        assert!(line.contains("partial 0/1"), "{line}");
        assert!(line.contains("stopped: this task's share"), "{line}");
    }

    /// Four tasks against three calls left is not a reason to give the first
    /// task a call and leave three tasks unplanned: the share is per task, so
    /// each is told the truth - no calls for it.
    #[test]
    fn each_task_gets_its_share_of_the_calls() {
        assert_eq!(call_share(14, 4), 3, "four tasks share fourteen calls");
        assert_eq!(call_share(3, 4), 0, "three calls cannot feed four tasks");
        assert_eq!(call_share(0, 4), 0);
        assert_eq!(call_share(1, 1), 1, "one task takes what is there");
    }

    /// The share is what is left divided by the tasks still open, so a task
    /// that finished gives its calls back to the rest - the same recompute
    /// `share` does for steps.
    #[test]
    fn a_finished_task_returns_its_call_share_to_the_rest() {
        assert_eq!(call_share(12, 4), 3);
        assert_eq!(call_share(12, 3), 4, "one task finished, so three share the same twelve");
    }

    /// A branch never runs, so its status has to be read off its subtree - or
    /// every finished run reports itself incomplete.
    #[test]
    fn a_branch_is_settled_from_the_steps_under_it() {
        let mut plan = tree();
        plan.steps[1].status = StepStatus::Done;
        plan.steps.push(PlanStep {
            number: 5,
            description: "write d.md".into(),
            tool: Some("write".into()),
            parameters: json!({ "path": "d.md" }),
            status: StepStatus::Failed,
            error: Some("disk full".into()),
            parent: Some(3),
            depth: 1,
            ..PlanStep::default()
        });
        close(&mut plan);
        assert_eq!(plan.steps[0].status, StepStatus::Done);
        assert_eq!(plan.steps[2].status, StepStatus::Failed, "task two lost a step");
        assert_eq!(plan.steps[0].evidence.as_deref(), Some("1/1 steps under this task"));
    }

    /// A branch the turn never reached is not "done" and not "failed" - it is
    /// work that did not start, and saying otherwise is the one thing the
    /// report may not do.
    #[test]
    fn a_branch_the_turn_never_reached_stays_pending() {
        let mut plan = tree();
        plan.steps[1].status = StepStatus::Done;
        close(&mut plan);
        assert_eq!(plan.steps[2].status, StepStatus::Pending);
    }

    /// The rule that stops task one from eating the turn: four tasks and most
    /// of the budget spent leaves four steps each, not "whatever is left".
    #[test]
    fn each_task_gets_its_own_share_of_what_is_left() {
        let mut steps: Vec<PlanStep> = (1..=4).map(|n| branch(n * 2 - 1, "task")).collect();
        // Sixty steps already spent against a ceiling of sixty-four.
        for n in 0..60 {
            steps.push(PlanStep {
                number: 100 + n,
                description: "done".into(),
                tool: Some("read".into()),
                status: StepStatus::Done,
                parent: Some(1),
                ..PlanStep::default()
            });
        }
        let plan = Plan { goal: "four tasks".into(), steps, ..Plan::default() };
        assert_eq!(share(&plan, 12, 20), 1, "four steps left over four open tasks");
    }

    /// A task that finished gives its room back: the share is recomputed when
    /// the next task is planned, not fixed at the start.
    ///
    /// Deliberately without `close`: a branch's own status is settled only at
    /// the end of the turn, so a share that read it would see every task as open
    /// for the whole run and hand out a fixed split.
    #[test]
    fn a_finished_task_returns_its_room_to_the_rest() {
        let mut plan = tree();
        plan.steps[1].status = StepStatus::Done;
        assert_eq!(open_tasks(&plan), 1, "one of two tasks has work left");
        assert_eq!(share(&plan, 12, 20), 12);
        assert_eq!(call_share(12, open_tasks(&plan)), 12);
    }

    /// A task whose steps are all retired has nothing left, even though none of
    /// them is `Done`: a dropped step will not run.
    #[test]
    fn a_task_with_nothing_left_is_closed_whatever_its_status() {
        let mut plan = tree();
        plan.steps[1].status = StepStatus::Skipped;
        assert!(!open(&plan, 1));
        assert!(open(&plan, 3), "a task with no steps yet is work left");
        assert_eq!(open_tasks(&plan), 1);
    }
}
