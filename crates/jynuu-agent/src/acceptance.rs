//! Acceptance: what must be true in the environment for a step to be done.
//!
//! `StepStatus::Done` used to mean "the tool returned `Ok`". For a tool that
//! lies - or for a model that reports a success it did not produce - that is
//! the same as no check at all. So the check is derived here, from the tool and
//! its parameters, and the environment is read back before the status moves.
//!
//! Two rules keep this honest:
//!
//! - **Derive, do not author.** The check comes from a table. A tool with no row
//!   has no check, and its step is reported as unverified rather than as done.
//! - **Every check must be able to fail.** Each variant has a known-bad test
//!   below. A rule that cannot fail is deleted, not tuned.
//!
//! The probe is blind: it reads the workspace and the check, never the tool's
//! output or the model's reasoning.

use jynuu_core::config::ACCEPTANCE_EVIDENCE_CHARS;
use jynuu_protocol::{Acceptance, PlanStep};
use serde_json::Value;
use std::path::Path;

fn param<'a>(params: &'a Value, key: &str) -> Option<&'a str> {
    params.get(key).and_then(Value::as_str).map(str::trim).filter(|value| !value.is_empty())
}

/// The check a call implies, if any.
///
/// Only environment-checkable calls get one. A read, a search or a listing
/// returns an observation, and there is nothing in the environment to confirm
/// afterwards - its result *is* the evidence.
pub fn derive(tool: &str, params: &Value) -> Option<Acceptance> {
    match tool {
        "append_line" => Some(Acceptance::FileEndsWith {
            path: param(params, "path")?.to_string(),
            value: param(params, "line")?.to_string(),
        }),
        // The body can be a whole stylesheet, so the check is that the write
        // landed, not that the bytes match: `write` writes exactly what it
        // was given, and re-deriving the content would be a second copy of the
        // tool rather than an independent check.
        "write" => Some(Acceptance::FileProduced {
            path: param(params, "path")?.to_string(),
            min_bytes: 1,
        }),
        "edit" => {
            let path = param(params, "path")?.to_string();
            let old = param(params, "oldString")?;
            let new = params.get("newString").and_then(Value::as_str).unwrap_or("");
            let replace_all = params.get("replaceAll").and_then(Value::as_bool).unwrap_or(false);
            if new.trim().is_empty() || replace_all {
                // A deletion, or a replace-all: the old text must be gone.
                Some(Acceptance::FileReplaced {
                    path,
                    value: new.to_string(),
                    removed: old.to_string(),
                })
            } else {
                // A single replacement: the old text may legitimately survive
                // elsewhere in the file, so only the new text is required.
                Some(Acceptance::FileContains { path, value: new.to_string() })
            }
        }
        "move_file" => Some(Acceptance::FileMissing {
            path: param(params, "source")?.to_string(),
        }),
        "delete_file" => Some(Acceptance::FileMissing {
            path: param(params, "path")?.to_string(),
        }),
        "create_presentation" | "create_document" | "create_spreadsheet" | "export_pdf"
        | "revise_document" | "revise_presentation" | "edit_workbook" => {
            Some(Acceptance::FileProduced {
                path: param(params, "path")?.to_string(),
                min_bytes: 1,
            })
        }
        _ => None,
    }
}

/// The file's last line that is not blank, trimmed at the end.
fn last_line(text: &str) -> Option<&str> {
    text.lines().rev().find(|line| !line.trim().is_empty()).map(str::trim_end)
}

/// Read the environment. `Ok` carries the evidence, `Err` the reason - both one
/// line, both capped, because both end up in a report a person reads.
pub fn probe(acceptance: &Acceptance, workspace: &Path) -> Result<String, String> {
    let resolve = |raw: &str| {
        crate::tools::sandbox::resolve_workspace(workspace, raw)
            .map_err(|error| format!("{raw}: {error}"))
    };
    let read = |path: &Path, raw: &str| {
        std::fs::read_to_string(path).map_err(|error| format!("{raw}: could not read as text ({error})"))
    };

    match acceptance {
        Acceptance::FileEndsWith { path, value } => {
            let resolved = resolve(path)?;
            let text = read(&resolved, path)?;
            let wanted = value.trim_end();
            match last_line(&text) {
                Some(last) if last == wanted => Ok(format!("{path} ends with \"{wanted}\"")),
                Some(last) => Err(format!(
                    "{path} does not end with \"{wanted}\"; its last line is \"{}\"",
                    clip(last, 60)
                )),
                None => Err(format!("{path} is empty, so it cannot end with \"{wanted}\"")),
            }
        }
        Acceptance::FileContains { path, value } => {
            let resolved = resolve(path)?;
            let text = read(&resolved, path)?;
            if text.contains(value.as_str()) {
                Ok(format!("{path} contains \"{}\"", clip(value, 60)))
            } else {
                Err(format!("{path} does not contain \"{}\"", clip(value, 60)))
            }
        }
        Acceptance::FileReplaced { path, value, removed } => {
            let resolved = resolve(path)?;
            let text = read(&resolved, path)?;
            if !removed.is_empty() && text.contains(removed.as_str()) {
                return Err(format!("{path} still contains \"{}\"", clip(removed, 60)));
            }
            if !value.trim().is_empty() && !text.contains(value.as_str()) {
                return Err(format!("{path} does not contain \"{}\"", clip(value, 60)));
            }
            Ok(format!("{path} no longer contains \"{}\"", clip(removed, 60)))
        }
        Acceptance::FileMissing { path } => {
            let resolved = resolve(path)?;
            if resolved.exists() {
                Err(format!("{path} still exists"))
            } else {
                Ok(format!("{path} is gone"))
            }
        }
        Acceptance::FileProduced { path, min_bytes } => {
            let resolved = resolve(path)?;
            let size = std::fs::metadata(&resolved).map(|meta| meta.len()).unwrap_or(0);
            if size == 0 && *min_bytes > 0 {
                return Err(format!("{path} is missing or empty"));
            }
            if size < *min_bytes {
                return Err(format!("{path} is {size} bytes, under the {min_bytes} it needs"));
            }
            let extension = path.rsplit('.').next().unwrap_or("");
            if matches!(extension, "pptx" | "docx" | "xlsx") {
                let problems = jynuu_office::problems(&resolved);
                if !problems.is_empty() {
                    return Err(format!("{path} failed office validation: {}", problems.join("; ")));
                }
            }
            Ok(format!("{path} exists ({size} bytes)"))
        }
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

/// Apply the ladder to a step whose tool reported success.
///
/// Returns whether the step may be marked `Done`. A step with no derivation is
/// left to the tool's own report and marked `none` - which the reporter prints
/// as unverified, because an unchecked step is not the same as a checked one.
pub fn apply(step: &mut PlanStep, workspace: &Path) -> bool {
    let Some(tool) = step.tool.clone() else {
        return true;
    };
    if tool == "organize_files" {
        if step.parameters.get("dry_run").and_then(Value::as_bool).unwrap_or(false) {
            step.verification = Some("none".to_string());
            return true;
        }
        // L1: read the record of what this call moved and check the disk agrees.
        match crate::tools::organize::probe_manifest_moves(workspace) {
            Ok(evidence) => {
                step.verification = Some("l1".to_string());
                step.evidence = Some(clip(&evidence, ACCEPTANCE_EVIDENCE_CHARS));
                return true;
            }
            Err(reason) => {
                step.verification = Some("l1".to_string());
                step.evidence = Some(clip(&reason, ACCEPTANCE_EVIDENCE_CHARS));
                step.error = Some(reason);
                return false;
            }
        }
    }
    let Some(acceptance) = step.acceptance.clone().or_else(|| derive(&tool, &step.parameters)) else {
        step.verification = Some("none".to_string());
        return true;
    };
    step.acceptance = Some(acceptance.clone());
    step.verification = Some("l1".to_string());
    match probe(&acceptance, workspace) {
        Ok(evidence) => {
            step.evidence = Some(clip(&evidence, ACCEPTANCE_EVIDENCE_CHARS));
            true
        }
        Err(reason) => {
            step.evidence = Some(clip(&reason, ACCEPTANCE_EVIDENCE_CHARS));
            step.error = Some(reason);
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn root() -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!("jynuu-accept-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    /// The rule the whole module exists for: a call implies a check.
    #[test]
    fn an_append_implies_the_line_is_the_last_one() {
        let acceptance = derive("append_line", &json!({"path": "a.md", "line": "reviewed"})).unwrap();
        assert_eq!(
            acceptance,
            Acceptance::FileEndsWith { path: "a.md".into(), value: "reviewed".into() }
        );
    }

    /// A read has nothing in the environment to confirm afterwards.
    #[test]
    fn an_observation_has_no_check() {
        for tool in ["read", "list_directory", "grep", "glob", "find_file"] {
            assert!(derive(tool, &json!({"path": "a.md"})).is_none(), "{tool}");
        }
    }

    /// A missing parameter is not a check with a hole in it; it is no check.
    #[test]
    fn a_call_without_its_path_derives_nothing() {
        assert!(derive("append_line", &json!({"line": "x"})).is_none());
        assert!(derive("write", &json!({})).is_none());
    }

    #[test]
    fn a_file_that_ends_with_the_line_passes() {
        let workspace = root();
        std::fs::write(workspace.join("a.md"), "body\nreviewed\n").unwrap();
        let acceptance = Acceptance::FileEndsWith { path: "a.md".into(), value: "reviewed".into() };
        assert!(probe(&acceptance, &workspace).is_ok());
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// The known-bad case: without this test the check could pass forever.
    #[test]
    fn a_file_that_does_not_end_with_the_line_fails() {
        let workspace = root();
        std::fs::write(workspace.join("a.md"), "body\nreviewed\nsomething else\n").unwrap();
        let acceptance = Acceptance::FileEndsWith { path: "a.md".into(), value: "reviewed".into() };
        let error = probe(&acceptance, &workspace).expect_err("the line is not last");
        assert!(error.contains("does not end with"), "{error}");
        let _ = std::fs::remove_dir_all(&workspace);
    }

    #[test]
    fn an_empty_file_cannot_end_with_anything() {
        let workspace = root();
        std::fs::write(workspace.join("a.md"), "").unwrap();
        let acceptance = Acceptance::FileEndsWith { path: "a.md".into(), value: "reviewed".into() };
        assert!(probe(&acceptance, &workspace).is_err());
        let _ = std::fs::remove_dir_all(&workspace);
    }

    #[test]
    fn a_replacement_must_remove_what_it_replaced() {
        let workspace = root();
        std::fs::write(workspace.join("a.md"), "old text\n").unwrap();
        let acceptance =
            Acceptance::FileReplaced { path: "a.md".into(), value: "new".into(), removed: "old text".into() };
        assert!(probe(&acceptance, &workspace).is_err(), "the old text is still there");

        std::fs::write(workspace.join("a.md"), "new\n").unwrap();
        assert!(probe(&acceptance, &workspace).is_ok());
        let _ = std::fs::remove_dir_all(&workspace);
    }

    #[test]
    fn a_delete_that_left_the_file_behind_fails() {
        let workspace = root();
        std::fs::write(workspace.join("a.md"), "x\n").unwrap();
        let acceptance = Acceptance::FileMissing { path: "a.md".into() };
        assert!(probe(&acceptance, &workspace).is_err());
        std::fs::remove_file(workspace.join("a.md")).unwrap();
        assert!(probe(&acceptance, &workspace).is_ok());
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A probe is a read of the workspace, so it is a read that could escape
    /// it. The path goes through the same resolver every tool uses.
    #[test]
    fn a_probe_cannot_read_outside_the_workspace() {
        let workspace = root();
        let acceptance = Acceptance::FileContains { path: "../secret.txt".into(), value: "x".into() };
        assert!(probe(&acceptance, &workspace).is_err());
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A tool that reports success on a file that does not have the line does
    /// not get to mark the step done.
    #[test]
    fn a_lying_tool_does_not_move_the_step_to_done() {
        let workspace = root();
        std::fs::write(workspace.join("a.md"), "body\n").unwrap();
        let mut step = PlanStep {
            number: 1,
            description: "append".into(),
            tool: Some("append_line".into()),
            parameters: json!({"path": "a.md", "line": "reviewed"}),
            ..PlanStep::default()
        };
        assert!(!apply(&mut step, &workspace), "the file has no such line");
        assert_eq!(step.verification.as_deref(), Some("l1"));
        assert!(step.error.is_some(), "the reason is recorded");
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// The phase-10 rule as one test: every derived check is probed against an
    /// environment that satisfies it, then against the same environment mutated
    /// so it no longer does. A variant with no failing case is a check that
    /// always says yes, and a rule that cannot fail is deleted rather than
    /// tuned - so each variant appears here by name.
    #[test]
    fn a_verifier_mutation_fails() {
        let workspace = root();

        // One pair per variant: the same check against a good body and a bad one.
        let pairs = [
            (
                Acceptance::FileEndsWith { path: "a.md".into(), value: "reviewed".into() },
                "seed\nreviewed\n",
                "seed\nreviewed\nmore\n",
            ),
            (
                Acceptance::FileContains { path: "b.md".into(), value: "42".into() },
                "the answer is 42\n",
                "the answer is 41\n",
            ),
            (
                Acceptance::FileReplaced {
                    path: "c.md".into(),
                    value: "new".into(),
                    removed: "old text".into(),
                },
                "new\n",
                "old text\n",
            ),
            (Acceptance::FileProduced { path: "d.txt".into(), min_bytes: 1 }, "here\n", ""),
        ];
        for (acceptance, good, bad) in pairs {
            let path = workspace.join(acceptance.path());
            std::fs::write(&path, good).unwrap();
            assert!(probe(&acceptance, &workspace).is_ok(), "{acceptance:?} rejected its good state");
            std::fs::write(&path, bad).unwrap();
            assert!(
                probe(&acceptance, &workspace).is_err(),
                "{acceptance:?} accepted a mutated state"
            );
            std::fs::remove_file(&path).unwrap();
        }

        // A file that has to be gone is the same pair, the other way round.
        let missing = Acceptance::FileMissing { path: "e.md".into() };
        std::fs::write(workspace.join("e.md"), "still here\n").unwrap();
        assert!(probe(&missing, &workspace).is_err(), "a file that is still there is not gone");
        std::fs::remove_file(workspace.join("e.md")).unwrap();
        assert!(probe(&missing, &workspace).is_ok());

        // The package check inside `FileProduced`: a .docx that exists and is
        // not a package is the one thing a size cannot catch.
        let package = Acceptance::FileProduced { path: "f.docx".into(), min_bytes: 1 };
        std::fs::write(workspace.join("f.docx"), b"not a package").unwrap();
        assert!(
            probe(&package, &workspace).is_err(),
            "a damaged package is not a produced document"
        );

        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// An unchecked step is not a checked step, and says so.
    #[test]
    fn a_step_with_no_derivation_is_marked_unverified() {
        let workspace = root();
        let mut step = PlanStep {
            tool: Some("read".into()),
            parameters: json!({"path": "a.md"}),
            ..PlanStep::default()
        };
        assert!(apply(&mut step, &workspace));
        assert_eq!(step.verification.as_deref(), Some("none"));
        assert!(step.acceptance.is_none());
        let _ = std::fs::remove_dir_all(&workspace);
    }
}
