//! Undoing a run that is making the workspace worse.
//!
//! Phase 1 made `Done` mean "the environment agrees". This module reads those
//! checks a second time: a check that passed is a fact about a file, and a later
//! write that breaks it is a regression rather than progress. Three regressions
//! in a row is not a run that recovers by continuing, so the affected paths go
//! back to a state that passes - from the backups every write already keeps -
//! and the turn says what it ruled out.
//!
//! Three rules keep it from being a second opinion:
//!
//! - **Only what this run wrote.** A path enters the set by carrying a check
//!   this run derived, and leaves it when a later step's own check passes on
//!   that path (the old assertion described content that is gone) or the step
//!   deleted it.
//! - **A failure keeps the check.** A write that failed its own check changed
//!   the file without replacing what was true, which is exactly the state a
//!   rollback is for.
//! - **A file changed outside the run is not touched.** The mtime recorded when
//!   the run last wrote the path is compared with the mtime now; a newer file
//!   belongs to someone else, and the rollback says so instead of overwriting.
//!
//! The undo is itself undoable: restoring does not consume backups, and
//! `restore_file` puts back the newest one.

use crate::acceptance;
use crate::tools::sandbox::{list_backups, resolve_workspace};
use jynuu_core::config::{REGRESSION_REPROBE_CAP, ROLLBACK_AFTER_REGRESSIONS};
use jynuu_protocol::{Acceptance, PlanStep, StepStatus};
use std::path::Path;

/// A check this run made true, and when the file behind it was last written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Green {
    pub path: String,
    pub acceptance: Acceptance,
    /// The file's mtime when this run last wrote it, in ms since the epoch. A
    /// newer file was written by something that is not this run.
    pub written_ms: u128,
}

/// One check that used to pass and no longer does.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Regression {
    pub path: String,
    pub reason: String,
}

/// Enough regressions in a row to stop compounding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Trigger {
    pub regressions: Vec<Regression>,
}

/// What a rollback did, in the terms a reader is owed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Outcome {
    pub restored: Vec<Restored>,
    /// Paths left alone, with the reason - a rollback that silently skips a
    /// file is worse than one that says why.
    pub refused: Vec<String>,
    pub regressions: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Restored {
    pub path: String,
    pub evidence: String,
}

impl Outcome {
    /// One line for the timeline. It names what was undone, what was not, and
    /// the sentence a retry is owed: the same write will fail the same way.
    pub fn note(&self) -> String {
        let mut parts: Vec<String> = self
            .restored
            .iter()
            .map(|item| format!("{}: {}", item.path, item.evidence))
            .collect();
        parts.extend(self.refused.iter().cloned());
        let lead = match self.regressions {
            0 | 1 => "A check this run made true stopped passing".to_string(),
            n => format!("{n} checks in a row stopped passing"),
        };
        let action = if self.restored.is_empty() {
            "so nothing was undone"
        } else {
            "so the run undid what broke them"
        };
        format!(
            "{lead}, {action}: {parts}. Repeating that write will fail the same way.",
            parts = parts.join("; ")
        )
    }
}

#[derive(Debug, Default)]
pub struct Rollback {
    green: Vec<Green>,
    consecutive: u32,
}

impl Rollback {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn consecutive(&self) -> u32 {
        self.consecutive
    }

    pub fn tracked(&self) -> &[Green] {
        &self.green
    }

    /// Take note of what a finished step did to the workspace.
    ///
    /// A step whose own check passed *replaces* the checks on its path: the
    /// content they described is gone, and holding a plan to an assertion about
    /// a file it has since rewritten is how a rollback becomes a false alarm.
    /// A step that failed keeps them, because the file changed and nothing
    /// confirmed the change was wanted.
    pub fn record(&mut self, step: &PlanStep, workspace: &Path) {
        let Some(tool) = step.tool.as_deref() else {
            return;
        };
        // `acceptance::apply` only fills the field when the tool reported
        // success, and a failed write is exactly the case this has to see, so
        // the check is derived here when the step does not carry one.
        let Some(acceptance) = step
            .acceptance
            .clone()
            .or_else(|| acceptance::derive(tool, &step.parameters))
        else {
            return;
        };
        let path = acceptance.path().to_string();
        let Some(resolved) = resolve_workspace(workspace, &path).ok() else {
            return;
        };
        let written = file_ms(&resolved).unwrap_or(0);

        // A delete is a plan that the path should be gone: the checks it had
        // are about a file the run meant to remove.
        let deleted = matches!(acceptance, Acceptance::FileMissing { .. });
        if step.status == StepStatus::Done && (deleted || step.verification.as_deref() != Some("none")) {
            self.green.retain(|entry| entry.path != path);
            if !deleted {
                self.green.push(Green { path, acceptance, written_ms: written });
            }
            return;
        }
        // Not confirmed: the file may now be broken, and the earlier checks are
        // the ones that say so. Only the timestamp moves.
        for entry in self.green.iter_mut().filter(|entry| entry.path == path) {
            entry.written_ms = written;
        }
    }

    /// Re-probe what this run made true. A check that no longer passes is a
    /// regression; enough of them in a row is a rollback.
    pub fn after_job(&mut self, workspace: &Path) -> Option<Trigger> {
        if self.green.is_empty() {
            return None;
        }
        let regressions: Vec<Regression> = self
            .green
            .iter()
            .rev()
            .take(REGRESSION_REPROBE_CAP)
            .filter_map(|entry| match acceptance::probe(&entry.acceptance, workspace) {
                Ok(_) => None,
                Err(reason) => Some(Regression { path: entry.path.clone(), reason }),
            })
            .collect();
        if regressions.is_empty() {
            self.consecutive = 0;
            return None;
        }
        self.consecutive += 1;
        if self.consecutive < ROLLBACK_AFTER_REGRESSIONS {
            return None;
        }
        self.consecutive = 0;
        Some(Trigger { regressions })
    }

    /// Walk each path's backups back until its check passes.
    ///
    /// Newest first, and no more than `REGRESSION_REPROBE_CAP` of them: a path
    /// whose every backup fails the check is not a path this run should be
    /// guessing about. The newest backup is the state before the write that
    /// broke the check, which is what "undo the last thing" means here; a
    /// second backup is walked only when the first one is not green either.
    pub fn restore(&mut self, trigger: &Trigger, workspace: &Path) -> Outcome {
        let mut outcome = Outcome {
            regressions: trigger.regressions.len(),
            ..Outcome::default()
        };
        for regression in &trigger.regressions {
            let Some(entry) = self
                .green
                .iter()
                .find(|entry| entry.path == regression.path)
                .cloned()
            else {
                continue;
            };
            let Ok(resolved) = resolve_workspace(workspace, &entry.path) else {
                outcome.refused.push(format!("{}: outside the workspace", entry.path));
                continue;
            };
            if let Some(now) = file_ms(&resolved) {
                if now > entry.written_ms {
                    outcome.refused.push(format!(
                        "{}: changed after the run wrote it, so it was left alone",
                        entry.path
                    ));
                    continue;
                }
            }
            let backups = list_backups(workspace, &resolved);
            let mut restored = None;
            for backup in backups.iter().rev().take(REGRESSION_REPROBE_CAP) {
                if std::fs::copy(backup, &resolved).is_err() {
                    continue;
                }
                if let Ok(evidence) = acceptance::probe(&entry.acceptance, workspace) {
                    restored = Some(Restored {
                        path: entry.path.clone(),
                        evidence: format!(
                            "restored from {} ({evidence})",
                            backup.file_name().unwrap_or_default().to_string_lossy()
                        ),
                    });
                    break;
                }
            }
            match restored {
                Some(item) => {
                    // The restored file is the new "what this run wrote", so the
                    // next comparison is against it rather than the damage.
                    if let Ok(resolved) = resolve_workspace(workspace, &entry.path) {
                        if let Some(now) = file_ms(&resolved) {
                            for green in self.green.iter_mut().filter(|green| green.path == entry.path) {
                                green.written_ms = now;
                            }
                        }
                    }
                    outcome.restored.push(item);
                }
                None => outcome
                    .refused
                    .push(format!("{}: no backup passes the check any more", entry.path)),
            }
        }
        outcome
    }
}

/// A file's mtime in ms since the epoch.
fn file_ms(path: &Path) -> Option<u128> {
    std::fs::metadata(path)
        .ok()?
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()
        .map(|since| since.as_millis())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn root() -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!("jynuu-rollback-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    /// A step that wrote `path` with a check for `value`, in the state the
    /// agent leaves it in: `Done` and verified when the write landed, `Failed`
    /// when it did not.
    fn step(path: &str, value: &str, done: bool) -> PlanStep {
        PlanStep {
            number: 1,
            description: format!("write {path}"),
            tool: Some("edit_file".into()),
            parameters: json!({"path": path, "old_string": "old", "new_string": value}),
            status: if done { StepStatus::Done } else { StepStatus::Failed },
            verification: Some("l1".into()),
            acceptance: Some(Acceptance::FileContains { path: path.into(), value: value.into() }),
            ..PlanStep::default()
        }
    }

    /// A write the way the tools do it: back up what is there, then replace it.
    fn write(root: &Path, path: &str, body: &str) {
        let resolved = root.join(path);
        crate::tools::sandbox::backup_existing(root, &resolved).unwrap();
        std::fs::write(&resolved, body).unwrap();
    }

    /// Three writes that each broke a check the run had made true bring the file
    /// back to the last state that passed - the whole point of the phase.
    #[test]
    fn three_regressions_restore_the_last_green_file() {
        let workspace = root();
        std::fs::write(workspace.join("a.txt"), "v1\n").unwrap();

        let mut rollback = Rollback::new();
        rollback.record(&step("a.txt", "v1", true), &workspace);
        assert_eq!(rollback.tracked().len(), 1, "the passing check is tracked");

        let mut trigger = None;
        for body in ["corrupt 1", "corrupt 2", "corrupt 3"] {
            write(&workspace, "a.txt", body);
            rollback.record(&step("a.txt", "v1", false), &workspace);
            trigger = rollback.after_job(&workspace);
        }
        let trigger = trigger.expect("the third regression in a row triggers a rollback");
        assert_eq!(trigger.regressions.len(), 1, "{trigger:?}");

        let outcome = rollback.restore(&trigger, &workspace);
        assert_eq!(outcome.restored.len(), 1, "{outcome:?}");
        assert!(
            outcome.restored[0].evidence.contains("restored from"),
            "{outcome:?}"
        );
        let body = std::fs::read_to_string(workspace.join("a.txt")).unwrap();
        assert!(body.contains("v1"), "the last green content is back: {body}");
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// One regression is a mistake a later step may still fix. Rolling back on
    /// the first one would undo work the plan was about to repair.
    #[test]
    fn one_regression_does_not_roll_back() {
        let workspace = root();
        std::fs::write(workspace.join("a.txt"), "v1\n").unwrap();
        let mut rollback = Rollback::new();
        rollback.record(&step("a.txt", "v1", true), &workspace);

        write(&workspace, "a.txt", "corrupt");
        rollback.record(&step("a.txt", "v1", false), &workspace);
        assert_eq!(rollback.after_job(&workspace), None);
        assert_eq!(rollback.consecutive(), 1);
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A check that passes again resets the count: a run that broke something
    /// and then repaired it is not three-quarters of the way to a rollback.
    #[test]
    fn a_check_that_passes_again_resets_the_count() {
        let workspace = root();
        std::fs::write(workspace.join("a.txt"), "v1\n").unwrap();
        let mut rollback = Rollback::new();
        rollback.record(&step("a.txt", "v1", true), &workspace);

        write(&workspace, "a.txt", "corrupt");
        rollback.record(&step("a.txt", "v1", false), &workspace);
        rollback.after_job(&workspace);
        assert_eq!(rollback.consecutive(), 1);

        std::fs::write(workspace.join("a.txt"), "v1 again\n").unwrap();
        assert_eq!(rollback.after_job(&workspace), None);
        assert_eq!(rollback.consecutive(), 0);
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// The note names the path, what it was restored from, and the reason the
    /// check failed - a retry that repeats the write needs to know it failed.
    #[test]
    fn a_rollback_records_what_was_ruled_out() {
        let workspace = root();
        std::fs::write(workspace.join("a.txt"), "v1\n").unwrap();
        let mut rollback = Rollback::new();
        rollback.record(&step("a.txt", "v1", true), &workspace);
        write(&workspace, "a.txt", "corrupt");
        // The real flow records every finished step, which is what keeps the
        // mtime the rollback compares against current.
        rollback.record(&step("a.txt", "v1", false), &workspace);

        let trigger = Trigger {
            regressions: vec![Regression {
                path: "a.txt".into(),
                reason: "a.txt does not contain \"v1\"".into(),
            }],
        };
        let outcome = rollback.restore(&trigger, &workspace);
        let note = outcome.note();
        assert!(note.contains("a.txt"), "{note}");
        assert!(note.contains("restored from"), "{note}");
        assert!(note.contains("fail the same way"), "{note}");
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A file someone else touched is not this run's to overwrite. The mtime is
    /// the only witness there is, so it is the one consulted.
    #[test]
    fn a_path_changed_outside_the_run_is_not_restored() {
        let workspace = root();
        let path = workspace.join("a.txt");
        std::fs::write(&path, "v1\n").unwrap();
        let mut rollback = Rollback::new();
        rollback.record(&step("a.txt", "v1", true), &workspace);
        write(&workspace, "a.txt", "corrupt");

        // Someone else writes the file after the run's own last write.
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(&path, "edited by hand\n").unwrap();

        let trigger = Trigger {
            regressions: vec![Regression { path: "a.txt".into(), reason: "not v1".into() }],
        };
        let outcome = rollback.restore(&trigger, &workspace);
        assert!(outcome.restored.is_empty(), "{outcome:?}");
        assert_eq!(outcome.refused.len(), 1, "{outcome:?}");
        assert!(
            outcome.refused[0].contains("changed after the run wrote it"),
            "{outcome:?}"
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "edited by hand\n");
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A step whose own check passed replaces the checks on that path: the run
    /// rewrote the file on purpose, and holding it to the old content would make
    /// every rewrite a false alarm.
    #[test]
    fn a_confirmed_rewrite_replaces_the_checks_on_its_path() {
        let workspace = root();
        std::fs::write(workspace.join("a.txt"), "v1\n").unwrap();
        let mut rollback = Rollback::new();
        rollback.record(&step("a.txt", "v1", true), &workspace);

        write(&workspace, "a.txt", "v2\n");
        rollback.record(&step("a.txt", "v2", true), &workspace);
        assert_eq!(rollback.tracked().len(), 1, "one check per path, the newest");
        assert_eq!(rollback.tracked()[0].acceptance.path(), "a.txt");
        assert_eq!(rollback.after_job(&workspace), None, "v2 passes its own check");
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A read has nothing in the environment to be true about, so it can never
    /// enter the set.
    #[test]
    fn an_observation_is_never_tracked() {
        let workspace = root();
        std::fs::write(workspace.join("a.txt"), "v1\n").unwrap();
        let mut rollback = Rollback::new();
        let read = PlanStep {
            tool: Some("read_file".into()),
            parameters: json!({"path": "a.txt"}),
            status: StepStatus::Done,
            ..PlanStep::default()
        };
        rollback.record(&read, &workspace);
        assert!(rollback.tracked().is_empty());
        let _ = std::fs::remove_dir_all(&workspace);
    }
}
