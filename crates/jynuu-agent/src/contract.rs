//! The task contract: what the request asked for, item by item.
//!
//! A plan is how the work was going to be done. A contract is what the work had
//! to achieve, and the two are not the same thing: a plan that finished is not a
//! request that was met, and a model that says "all done" is not evidence. This
//! module derives the contract from things code already knows - the plan's goal,
//! its tasks, its deliverables - and settles each item by reading the
//! environment, so a turn can report *what is still owed* instead of only *what
//! it ran*.
//!
//! The rules that keep it honest:
//!
//! - **The request stays authoritative.** Every item comes from the plan, and
//!   the plan comes from the request. The model never edits the contract.
//! - **A state is read, not claimed.** A deliverable is satisfied when a
//!   finished step wrote it and that step's own probe read it back, or when the
//!   file is there and new. It is never satisfied because the model said so.
//! - **Unverified is reported, not rounded away.** A file a command left behind,
//!   that nothing read back, is `Unverified`. It does not fail the run - the
//!   file is there - but the reply says nothing checked it.
//! - **A failed or unfinished requirement is named.** That is the one thing a
//!   reply may not leave out, because a reader who is told "Done: 3/3" will not
//!   look for the fourth thing they asked for.

use jynuu_protocol::{Plan, PlanStep, StepStatus};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::SystemTime;

/// What a requirement is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// Something the request asked the run to achieve.
    Outcome,
    /// A file the request asked the run to produce or change.
    Deliverable,
}

/// How far one requirement has got.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    /// Nothing has run for it yet.
    Pending,
    /// Some of its steps ran, and not all of them finished.
    InProgress,
    /// Its steps finished and the environment agrees.
    Satisfied,
    /// A step failed, or the file it owed was not produced.
    Failed,
    /// The turn could not start it, with a reason.
    Blocked,
    /// It happened, and nothing read the result back.
    Unverified,
}

impl State {
    /// The word a reply uses.
    pub fn label(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::InProgress => "in progress",
            Self::Satisfied => "satisfied",
            Self::Failed => "failed",
            Self::Blocked => "blocked",
            Self::Unverified => "unverified",
        }
    }
}

/// One thing the request asked for, and what settled it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Requirement {
    /// 1-based, in the order the request named them.
    pub id: usize,
    /// The request's own words: a task's goal, a goal, or a deliverable path.
    pub text: String,
    pub kind: Kind,
    pub state: State,
    /// What was read to reach the state, in one line.
    #[serde(default)]
    pub evidence: String,
    /// The steps that serve this requirement, by the plan's numbering.
    ///
    /// The verification layer asks which checks are about this requirement,
    /// and the answer is "the ones its own steps made". Empty for a
    /// deliverable, which is about a path instead.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub steps: Vec<usize>,
    /// The workspace path a deliverable requirement is about.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

impl Requirement {
    pub fn is_satisfied(&self) -> bool {
        self.state == State::Satisfied
    }
}

/// The request, as items that settle on their own.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Contract {
    /// The user's words, verbatim. This is what the run owes, whatever the
    /// working plan said.
    pub request: String,
    /// The plan's own sentence about the goal.
    pub objective: String,
    pub requirements: Vec<Requirement>,
}

/// How many open requirements are named before the reply says "and N more".
const MAX_NAMED_OPEN: usize = 8;

impl Contract {
    /// Read the contract off the plan and the environment.
    ///
    /// `since` is when the turn began: it is what stops a file that was already
    /// in the folder from passing for work this run did. The same rule, and the
    /// same probe, as `report::missing_deliverables` - one owner per fact.
    pub fn from_plan(request: &str, plan: &Plan, workspace: &Path, since: SystemTime) -> Self {
        let mut requirements: Vec<Requirement> = Vec::new();

        // Each task the plan named is an outcome, and a plan with no tasks is
        // one outcome: the goal. A task's own status is already settled by
        // `branch::close` before this runs.
        let tasks: Vec<&PlanStep> = plan.steps.iter().filter(|step| step.is_branch()).collect();
        if tasks.is_empty() {
            // A plan with no tool step owes no outcome: the answer *is* the
            // work. Adding one would make every question look unfinished.
            let steps = tool_steps(plan.steps.iter());
            if !steps.is_empty() {
                requirements.push(requirement(
                    0,
                    if plan.goal.trim().is_empty() {
                        request.trim().to_string()
                    } else {
                        plan.goal.trim().to_string()
                    },
                    Kind::Outcome,
                    &steps,
                ));
            }
        } else {
            for task in tasks {
                let steps = tool_steps(plan.subtree(task.number).into_iter());
                if steps.is_empty() {
                    continue;
                }
                requirements.push(requirement(
                    0,
                    task.description.trim().to_string(),
                    Kind::Outcome,
                    &steps,
                ));
            }
        }

        let missing = crate::report::missing_deliverables(plan, workspace, since);
        for deliverable in &plan.deliverables {
            let text = match deliverable.note.trim() {
                "" => deliverable.path.clone(),
                note => format!("{} - {note}", deliverable.path),
            };
            let (state, evidence) = deliverable_state(plan, &missing, &deliverable.path);
            requirements.push(Requirement {
                id: 0,
                text,
                kind: Kind::Deliverable,
                state,
                evidence,
                steps: Vec::new(),
                path: Some(deliverable.path.clone()),
            });
        }

        for (index, item) in requirements.iter_mut().enumerate() {
            item.id = index + 1;
        }

        Self {
            request: request.to_string(),
            objective: plan.goal.clone(),
            requirements,
        }
    }

    /// The requirements a reply has to admit to: everything not satisfied,
    /// including an outcome nothing checked.
    pub fn open(&self) -> Vec<&Requirement> {
        self.requirements.iter().filter(|item| !item.is_satisfied()).collect()
    }

    pub fn satisfied(&self) -> usize {
        self.requirements.iter().filter(|item| item.is_satisfied()).count()
    }

    /// Whether the run owes something it did not do.
    ///
    /// An `Unverified` requirement does not count: the work reached the
    /// environment and the reply says nothing read it back. A requirement that
    /// is `Failed`, `Blocked`, `Pending` or `InProgress` does - the answer may
    /// not read as a finished job while part of the request is not done.
    pub fn blocks_completion(&self) -> bool {
        self.requirements.iter().any(|item| {
            matches!(
                item.state,
                State::Failed | State::Blocked | State::Pending | State::InProgress
            )
        })
    }

    /// The lines the report appends. Empty when the contract is empty.
    pub fn render(&self) -> String {
        if self.requirements.is_empty() {
            return String::new();
        }
        let mut out = format!(
            "\nRequirements: {} of {} satisfied",
            self.satisfied(),
            self.requirements.len()
        );
        let open = self.open();
        if open.is_empty() {
            return out;
        }
        out.push_str(&format!("\nOpen: {}", self.named(&open)));
        out
    }

    /// What is still owed, in one line, for the notice a resumed turn makes.
    /// The contract is restored before the first decision so a resume continues
    /// the request, not only the plan that happened to serve it.
    pub fn owed_line(&self) -> String {
        let open = self.open();
        if open.is_empty() {
            return format!("all {} requirement(s) were satisfied", self.requirements.len());
        }
        format!(
            "{} of {} requirement(s) still open: {}",
            open.len(),
            self.requirements.len(),
            self.named(&open)
        )
    }

    fn named(&self, open: &[&Requirement]) -> String {
        let named: Vec<String> = open
            .iter()
            .take(MAX_NAMED_OPEN)
            .map(|item| {
                let evidence = item.evidence.trim();
                if evidence.is_empty() {
                    format!("[{}] {} ({})", item.id, clip(&item.text, 60), item.state.label())
                } else {
                    format!(
                        "[{}] {} ({}: {})",
                        item.id,
                        clip(&item.text, 60),
                        item.state.label(),
                        clip(evidence, 80)
                    )
                }
            })
            .collect();
        let rest = open.len().saturating_sub(MAX_NAMED_OPEN);
        let tail = if rest > 0 { format!("; and {rest} more") } else { String::new() };
        format!("{}{tail}", named.join("; "))
    }
}

/// The tool steps among these, in plan order. A branch is a task and the answer
/// step is a sentence: neither is work a requirement can be settled by.
fn tool_steps<'a>(steps: impl Iterator<Item = &'a PlanStep>) -> Vec<&'a PlanStep> {
    steps.filter(|step| !step.is_branch() && !step.is_answer()).collect()
}

/// One outcome requirement, settled from the steps under it.
fn requirement(id: usize, text: String, kind: Kind, steps: &[&PlanStep]) -> Requirement {
    // Retired steps are not owed work: a step dropped as unrunnable, or replaced
    // by a re-plan, cannot fail a requirement it is no longer part of.
    let work: Vec<&&PlanStep> = steps
        .iter()
        .filter(|step| !matches!(step.status, StepStatus::Skipped | StepStatus::Superseded))
        .collect();
    let (state, evidence) = if work.is_empty() {
        (State::Pending, "it was never planned".to_string())
    } else if let Some(failed) = work.iter().find(|step| step.status == StepStatus::Failed) {
        (
            State::Failed,
            failed
                .error
                .as_deref()
                .map(str::trim)
                .filter(|text| !text.is_empty())
                .unwrap_or("a step failed")
                .to_string(),
        )
    } else {
        let done = work.iter().filter(|step| step.status == StepStatus::Done).count();
        if done == work.len() {
            let checked = work
                .iter()
                .filter(|step| step.verification.as_deref().map(|level| level != "none") == Some(true))
                .count();
            let evidence = if checked == work.len() {
                format!("{done}/{done} steps done and checked")
            } else {
                format!("{done}/{done} steps done, {} checked", checked)
            };
            (State::Satisfied, evidence)
        } else if work.iter().any(|step| step.status != StepStatus::Pending) {
            (State::InProgress, format!("{done}/{} steps done", work.len()))
        } else {
            (State::Pending, format!("0/{} steps done", work.len()))
        }
    };
    Requirement {
        id,
        text,
        kind,
        state,
        evidence,
        steps: steps.iter().map(|step| step.number).collect(),
        path: None,
    }
}

/// A deliverable's state, from the same probe the report uses.
fn deliverable_state(plan: &Plan, missing: &[String], path: &str) -> (State, String) {
    let entry = missing.iter().find(|item| item.starts_with(path));
    match entry {
        None => produced_evidence(plan, path),
        Some(item) if item.contains("did not finish") => {
            (State::Failed, "a step tried and did not finish".to_string())
        }
        Some(item) if item.contains("was already there") => (
            State::Pending,
            "it was already there; this run did not write it".to_string(),
        ),
        Some(_) => (State::Pending, "no step wrote it".to_string()),
    }
}

/// What makes a produced deliverable satisfied, in one line.
///
/// A finished step that names the path already had its acceptance probe read the
/// file, so the file is checked. A file left behind by a `shell` call names no
/// path: it is there and new, and nothing read it back, which is `Unverified`
/// and said so.
fn produced_evidence(plan: &Plan, path: &str) -> (State, String) {
    let named = plan.steps.iter().any(|step| {
        step.status == StepStatus::Done
            && ["path", "source", "destination"].iter().any(|key| {
                step.parameters.get(key).and_then(|value| value.as_str()) == Some(path)
            })
    });
    if named {
        (
            State::Satisfied,
            "produced by a finished step, and its check read it back".to_string(),
        )
    } else {
        (State::Unverified, "left by a command; nothing read it back".to_string())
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
    use jynuu_protocol::Deliverable;
    use serde_json::json;

    fn workspace() -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!("jynuu-contract-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    fn step(number: usize, tool: &str, status: StepStatus) -> PlanStep {
        PlanStep {
            number,
            description: format!("step {number}"),
            tool: Some(tool.to_string()),
            parameters: json!({"path": format!("doc{number:02}.md")}),
            status,
            verification: Some("l1".into()),
            ..PlanStep::default()
        }
    }

    fn plan(steps: Vec<PlanStep>, deliverables: Vec<&str>) -> Plan {
        let mut plan = Plan {
            goal: "summarise the docs into report.md".into(),
            steps,
            remaining: Vec::new(),
            scope: Vec::new(),
            deliverables: deliverables
                .into_iter()
                .map(|path| Deliverable { path: path.to_string(), note: String::new() })
                .collect(),
        };
        plan.renumber();
        plan
    }

    /// The h1 rule, said as a requirement: reading everything and writing
    /// nothing is an owed file that was not produced.
    #[test]
    fn a_deliverable_no_step_wrote_is_pending_and_blocks_the_run() {
        let workspace = workspace();
        let plan = plan(vec![step(1, "read_file", StepStatus::Done)], vec!["report.md"]);
        let contract = Contract::from_plan("write report.md", &plan, &workspace, SystemTime::UNIX_EPOCH);
        let owed = contract
            .requirements
            .iter()
            .find(|item| item.kind == Kind::Deliverable)
            .expect("the deliverable is a requirement");
        assert_eq!(owed.state, State::Pending, "{:?}", owed);
        assert!(owed.evidence.contains("no step wrote it"), "{:?}", owed);
        assert!(contract.blocks_completion(), "{}", contract.render());
        let _ = std::fs::remove_dir_all(&workspace);
    }

    #[test]
    fn a_deliverable_a_finished_step_wrote_is_satisfied() {
        let workspace = workspace();
        let plan = plan(
            vec![
                step(1, "read_file", StepStatus::Done),
                PlanStep {
                    number: 2,
                    description: "write report.md".into(),
                    tool: Some("write_file".into()),
                    parameters: json!({"path": "report.md"}),
                    status: StepStatus::Done,
                    verification: Some("l1".into()),
                    ..PlanStep::default()
                },
            ],
            vec!["report.md"],
        );
        let contract = Contract::from_plan("write report.md", &plan, &workspace, SystemTime::UNIX_EPOCH);
        assert!(!contract.blocks_completion(), "{}", contract.render());
        assert!(contract.render().contains("satisfied"), "{}", contract.render());
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A file a command left behind is there - so it does not fail the run - and
    /// nothing read it back, so the reply says `unverified` instead of "checked".
    #[test]
    fn a_deliverable_a_command_left_is_reported_unverified() {
        let workspace = workspace();
        std::fs::write(workspace.join("report.md"), "# report\n").unwrap();
        let plan = plan(
            vec![PlanStep {
                number: 1,
                description: "make the report".into(),
                tool: Some("run_command".into()),
                parameters: json!({"command": "make report.md"}),
                status: StepStatus::Done,
                verification: Some("none".into()),
                ..PlanStep::default()
            }],
            vec!["report.md"],
        );
        let contract =
            Contract::from_plan("write report.md", &plan, &workspace, SystemTime::now() - std::time::Duration::from_secs(60));
        let owed = contract
            .requirements
            .iter()
            .find(|item| item.kind == Kind::Deliverable)
            .unwrap();
        assert_eq!(owed.state, State::Unverified, "{:?}", owed);
        assert!(contract.render().contains("unverified"), "{}", contract.render());
        assert!(
            !contract.blocks_completion(),
            "the file is there: it is reported, not failed"
        );
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A file that was already in the folder is not this run's work.
    #[test]
    fn a_deliverable_that_predates_the_run_is_pending() {
        let workspace = workspace();
        std::fs::write(workspace.join("report.md"), "# last year\n").unwrap();
        let plan = plan(vec![step(1, "read_file", StepStatus::Done)], vec!["report.md"]);
        let since = SystemTime::now() + std::time::Duration::from_secs(60);
        let contract = Contract::from_plan("write report.md", &plan, &workspace, since);
        let owed = contract
            .requirements
            .iter()
            .find(|item| item.kind == Kind::Deliverable)
            .unwrap();
        assert_eq!(owed.state, State::Pending, "{:?}", owed);
        assert!(owed.evidence.contains("already there"), "{:?}", owed);
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// One task per requirement, each with its own steps, so a reply can say
    /// which of the four things the user asked for did not happen.
    #[test]
    fn each_task_is_its_own_requirement() {
        let workspace = workspace();
        let plan = plan(
            vec![
                PlanStep {
                    number: 1,
                    description: "write a.md".into(),
                    kind: jynuu_protocol::NodeKind::Branch,
                    ..PlanStep::default()
                },
                PlanStep {
                    number: 2,
                    description: "write a.md body".into(),
                    tool: Some("write_file".into()),
                    parameters: json!({"path": "a.md"}),
                    status: StepStatus::Done,
                    parent: Some(1),
                    depth: 1,
                    ..PlanStep::default()
                },
                PlanStep {
                    number: 3,
                    description: "write b.md".into(),
                    kind: jynuu_protocol::NodeKind::Branch,
                    ..PlanStep::default()
                },
                PlanStep {
                    number: 4,
                    description: "write b.md body".into(),
                    tool: Some("write_file".into()),
                    parameters: json!({"path": "b.md"}),
                    status: StepStatus::Failed,
                    error: Some("disk full".into()),
                    parent: Some(3),
                    depth: 1,
                    ..PlanStep::default()
                },
            ],
            Vec::new(),
        );
        let contract = Contract::from_plan("write a.md and b.md", &plan, &workspace, SystemTime::UNIX_EPOCH);
        let outcomes: Vec<&Requirement> = contract
            .requirements
            .iter()
            .filter(|item| item.kind == Kind::Outcome)
            .collect();
        assert_eq!(outcomes.len(), 2, "{contract:?}");
        assert_eq!(outcomes[0].state, State::Satisfied);
        assert_eq!(outcomes[1].state, State::Failed);
        assert!(outcomes[1].evidence.contains("disk full"), "{:?}", outcomes[1]);
        let rendered = contract.render();
        assert!(rendered.contains("1 of 2 satisfied"), "{rendered}");
        assert!(rendered.contains("[2] write b.md (failed: disk full)"), "{rendered}");
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A task the turn stopped before it reached is owed, not done.
    #[test]
    fn a_task_the_turn_never_reached_keeps_the_run_open() {
        let workspace = workspace();
        let plan = plan(
            vec![
                PlanStep {
                    number: 1,
                    description: "write a.md".into(),
                    kind: jynuu_protocol::NodeKind::Branch,
                    ..PlanStep::default()
                },
                PlanStep {
                    number: 2,
                    description: "write a.md body".into(),
                    tool: Some("write_file".into()),
                    parameters: json!({"path": "a.md"}),
                    status: StepStatus::Pending,
                    parent: Some(1),
                    depth: 1,
                    ..PlanStep::default()
                },
            ],
            Vec::new(),
        );
        let contract = Contract::from_plan("write a.md", &plan, &workspace, SystemTime::UNIX_EPOCH);
        assert_eq!(contract.requirements[0].state, State::Pending);
        assert!(contract.blocks_completion());
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A step dropped as unrunnable is not owed work, so it cannot fail a
    /// requirement it was never part of.
    #[test]
    fn a_retired_step_does_not_fail_its_requirement() {
        let workspace = workspace();
        let mut dropped = step(2, "append_line", StepStatus::Skipped);
        dropped.description = "dropped".into();
        let plan = plan(vec![step(1, "read_file", StepStatus::Done), dropped], Vec::new());
        let contract = Contract::from_plan("read the docs", &plan, &workspace, SystemTime::UNIX_EPOCH);
        assert_eq!(contract.requirements[0].state, State::Satisfied);
        assert!(!contract.blocks_completion());
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// The contract is saved with the run, so a resumed turn reads the same
    /// items it left open.
    #[test]
    fn the_contract_survives_a_json_round_trip() {
        let workspace = workspace();
        let plan = plan(vec![step(1, "read_file", StepStatus::Done)], vec!["report.md"]);
        let contract = Contract::from_plan("write report.md", &plan, &workspace, SystemTime::UNIX_EPOCH);
        let text = serde_json::to_string(&contract).unwrap();
        let back: Contract = serde_json::from_str(&text).unwrap();
        assert_eq!(back, contract);
        let _ = std::fs::remove_dir_all(&workspace);
    }
}
