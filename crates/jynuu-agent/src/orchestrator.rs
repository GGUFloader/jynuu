//! Executing a step's tool call: dedupe, approval, retry, summary.
//!
//! One step is one call here, because the agent is plan-driven. The Python
//! orchestrator batched; the parts that mattered were the gate and the summary,
//! and both survive.

use crate::registry::ToolRegistry;
use crate::tools::ToolError;
use crate::transport::Transport;
use crate::ApprovalGate;
use jynuu_protocol::{DocumentRef, PlanStep};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

/// A call signature: the tool and its arguments, stable across a turn. A
/// re-plan cannot repeat work it already ran.
pub fn call_signature(tool: &str, args: &Value) -> String {
    format!("{tool}:{}", canonical(args))
}

fn canonical(value: &Value) -> String {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let inner = keys
                .into_iter()
                .map(|key| format!("{key}={}", canonical(&map[key])))
                .collect::<Vec<_>>()
                .join(",");
            format!("{{{inner}}}")
        }
        Value::Array(list) => format!(
            "[{}]",
            list.iter().map(canonical).collect::<Vec<_>>().join(",")
        ),
        Value::String(text) => format!("\"{text}\""),
        other => other.to_string(),
    }
}

#[derive(Debug)]
pub struct StepOutcome {
    pub success: bool,
    pub summary: String,
    pub content: String,
    /// The producer's untruncated stream when `content` was clipped.
    pub full: Option<String>,
    pub document: Option<DocumentRef>,
    pub error: Option<String>,
    pub changed: Option<crate::tools::ChangedFile>,
    /// The lines a `read` call actually returned, when it was a read.
    pub read_range: Option<crate::tools::ReadRange>,
}

pub struct Orchestrator {
    pub registry: Arc<ToolRegistry>,
    pub transport: Arc<Transport>,
    pub gate: Arc<dyn ApprovalGate>,
    pub auto_approve: bool,
    /// Signatures that **succeeded**. A repeat of one is a skip when dedupe is
    /// on: the work is done, and doing it twice is how an append lands twice.
    succeeded: HashSet<String>,
    /// Whether a repeated successful call is skipped. The planned path keeps
    /// this on. The model-led loop turns it off: a re-read after a change or a
    /// re-run of a test is a valid next action, and the call ceiling bounds it.
    pub dedupe: bool,
    /// Signatures that **failed**, with the count and the last error.
    ///
    /// This used to be one set. A failed call therefore "already ran", so the
    /// rewrite that exists for exactly that case was skipped as a duplicate and
    /// the failure was reported as a success - the retry could never happen. A
    /// failure is not work that is done; it is work that is owed another
    /// attempt, and the count is what bounds the attempts.
    failures: HashMap<String, Failure>,
}

/// How often a call failed, and why the last time.
#[derive(Debug, Clone)]
pub struct Failure {
    pub attempts: u32,
    pub error: String,
}

impl Orchestrator {
    pub fn new(
        registry: Arc<ToolRegistry>,
        transport: Arc<Transport>,
        gate: Arc<dyn ApprovalGate>,
        auto_approve: bool,
    ) -> Self {
        Self {
            registry,
            transport,
            gate,
            auto_approve,
            succeeded: HashSet::new(),
            dedupe: true,
            failures: HashMap::new(),
        }
    }

    /// Let a repeated successful call run again. Used by the model-led loop.
    pub fn without_dedupe(mut self) -> Self {
        self.dedupe = false;
        self
    }

    /// Whether this exact call already *succeeded*. A re-plan may not repeat
    /// work that is done; a call that failed is not that work.
    pub fn already_ran(&self, tool: &str, args: &Value) -> bool {
        self.succeeded.contains(&call_signature(tool, args))
    }

    /// How many times this call has failed this turn.
    pub fn attempts(&self, tool: &str, args: &Value) -> u32 {
        self.failures
            .get(&call_signature(tool, args))
            .map(|failure| failure.attempts)
            .unwrap_or(0)
    }

    /// Why it failed the last time, if it did.
    pub fn last_error(&self, tool: &str, args: &Value) -> Option<&str> {
        self.failures
            .get(&call_signature(tool, args))
            .map(|failure| failure.error.as_str())
    }

    /// Every call that failed, with its count. Read by the report.
    pub fn failure_counts(&self) -> impl Iterator<Item = (&String, &Failure)> {
        self.failures.iter()
    }

    pub async fn execute(
        &mut self,
        step: &PlanStep,
        cancel: &CancellationToken,
    ) -> StepOutcome {
        let Some(tool) = step.tool.clone() else {
            return StepOutcome {
                success: true,
                summary: "Answered".into(),
                content: String::new(),
                full: None,
                document: None,
                error: None,
                changed: None,
                read_range: None,
            };
        };
        // A leading `cd folder &&` is moved into `workdir` before the approval
        // card and the signature, so the card shows the command that will run
        // and a redundant `cd` cannot be counted as a different call.
        let args = if tool == "shell" {
            crate::tools::shell::normalize_shell_args(&step.parameters)
        } else {
            step.parameters.clone()
        };
        let signature = call_signature(&tool, &args);
        if self.dedupe && self.succeeded.contains(&signature) {
            return StepOutcome {
                success: true,
                summary: format!("Skipped {tool}: this call already ran this turn"),
                content: String::new(),
                full: None,
                document: None,
                error: None,
                changed: None,
                read_range: None,
            };
        }

        let description = describe_call(&tool, &args);
        // The approval-gated path announces the call, because the card is about
        // to ask. The unattended path announces it too: a change that ran
        // without a card still has to be readable afterwards.
        let requires = self
            .registry
            .get(&tool)
            .map(|tool_impl| tool_impl.requires_approval(&args))
            .unwrap_or(false);
        if requires && !self.auto_approve {
            self.transport.tool_call(&description, &tool, &args);
        } else {
            self.transport.tool_call(&description, &tool, &args);
        }

        let call_id = format!("call_{}", uuid::Uuid::new_v4().simple());
        // One attempt, and one only. The rewrite that can actually fix a bad
        // call lives in the agent, because it needs a model and this has none.
        // What used to happen here - re-running the identical arguments after a
        // `Message` error - fails identically, and the reader watched the same
        // red row appear twice for one mistake.
        let result = self
            .registry
            .execute(&tool, args, &call_id, self.auto_approve, self.gate.as_ref(), cancel)
            .await;

        match result {
            Ok(output) => {
                let summary = if output.summary.is_empty() {
                    summarize(&tool, &output.content)
                } else {
                    output.summary.clone()
                };
                if let Some(document) = &output.document {
                    self.transport.document(
                        &document.path,
                        document.anchor,
                        &document.anchor_name,
                        &document.quote,
                    );
                }
                let change = output.changed.as_ref().map(|changed| {
                    jynuu_protocol::FileChange {
                        path: changed.path.clone(),
                        added: changed.added.min(u32::MAX as usize) as u32,
                        removed: changed.removed.min(u32::MAX as usize) as u32,
                        diff: jynuu_core::json::clip(&changed.diff, 12_000),
                    }
                });
                self.transport.tool_result(
                    &summary,
                    &tool,
                    true,
                    Some(jynuu_core::json::clip(&output.content, 20_000)),
                    None,
                    output.document.clone(),
                    change,
                );
                self.succeeded.insert(signature.clone());
                self.failures.remove(&signature);
                StepOutcome {
                    success: true,
                    summary,
                    content: output.content,
                    full: output.full,
                    document: output.document,
                    error: None,
                    changed: output.changed,
                    read_range: output.read_range,
                }
            }
            Err(ToolError::Cancelled) => StepOutcome {
                success: false,
                summary: "Cancelled".into(),
                content: String::new(),
                full: None,
                document: None,
                error: Some("cancelled".into()),
                changed: None,
                read_range: None,
            },
            Err(error) => {
                let message = match error {
                    ToolError::Denied => {
                        "The user did not approve this call, so it did not run.".to_string()
                    }
                    other => other.to_string(),
                };
                self.transport
                    .tool_result(&message, &tool, false, None, Some(message.clone()), None, None);
                let failure = self
                    .failures
                    .entry(signature)
                    .or_insert(Failure { attempts: 0, error: String::new() });
                failure.attempts += 1;
                failure.error = message.clone();
                StepOutcome {
                    success: false,
                    summary: message.clone(),
                    content: String::new(),
                    full: None,
                    document: None,
                    error: Some(message),
                    changed: None,
                    read_range: None,
                }
            }
        }
    }
}

/// The action row's own sentence. `getToolDescription` prefers this over the
/// tool's name, because the name is only the first word of it.
pub fn describe_call(tool: &str, args: &Value) -> String {
    let path = args
        .get("path")
        .or_else(|| args.get("source"))
        .and_then(Value::as_str);
    match tool {
        "read" => format!("Read {}", path.unwrap_or("a file")),
        "list_directory" => format!("List {}", path.unwrap_or("the workspace")),
        "grep" => format!(
            "Search for {}",
            args.get("pattern").and_then(Value::as_str).unwrap_or("a pattern")
        ),
        "glob" => format!(
            "Find files matching {}",
            args.get("pattern").and_then(Value::as_str).unwrap_or("a pattern")
        ),
        "find_in_document" => format!(
            "Find \"{}\" in {}",
            args.get("query").and_then(Value::as_str).unwrap_or("a passage"),
            path.unwrap_or("a document")
        ),
        "find_file" => format!(
            "Find the file described as \"{}\"",
            args.get("description").and_then(Value::as_str).unwrap_or("")
        ),
        "open_document" => format!("Open {}", path.unwrap_or("a document")),
        "write" => format!("Write {}", path.unwrap_or("a file")),
        "edit" => format!("Edit {}", path.unwrap_or("a file")),
        "patch" => "Apply a patch".to_string(),
        "todowrite" => "Update the todo list".to_string(),
        "move_file" => format!(
            "Move {} to {}",
            args.get("source").and_then(Value::as_str).unwrap_or("a file"),
            args.get("destination").and_then(Value::as_str).unwrap_or("")
        ),
        "organize_files" => {
            if args.get("undo").and_then(Value::as_bool).unwrap_or(false) {
                "Undo the last file organization".to_string()
            } else {
                format!("Organize files in {}", path.unwrap_or("the workspace"))
            }
        }
        "shell" => format!(
            "Run command: {}",
            jynuu_core::json::clip(
                args.get("command").and_then(Value::as_str).unwrap_or(""),
                120
            )
        ),
        "git" => format!(
            "Run git {}",
            args.get("args").and_then(Value::as_str).unwrap_or("")
        ),
        "restore_file" => format!("Restore {}", path.unwrap_or("a file")),
        "list_backups" => format!("List backups for {}", path.unwrap_or("a file")),
        "save_a_copy" => format!("Save a copy of {}", path.unwrap_or("a file")),
        "reveal_file" => format!("Reveal {}", path.unwrap_or("a file")),
        other => format!("Use {other}"),
    }
}

/// The result row's summary. It has to name something specific per tool: "Done"
/// is true and useless, and this row is the reader's only view of what the step
/// found.
pub fn summarize(tool: &str, content: &str) -> String {
    let lines = content.lines().count();
    match tool {
        "read" => format!("Read {lines} lines"),
        "list_directory" => format!("Listed {lines} entries"),
        "grep" | "glob" => format!("Found {lines} matches"),
        "find_in_document" | "open_document" => "Located the passage".to_string(),
        "write" | "edit" | "patch" => "Wrote the file".to_string(),
        "shell" | "git" => {
            if content.trim().is_empty() {
                "Ran with no output".to_string()
            } else {
                let first = content
                    .lines()
                    .find(|line| !line.trim().is_empty())
                    .unwrap_or("");
                jynuu_core::json::clip(first, 140)
            }
        }
        _ => {
            if content.trim().is_empty() {
                "Done".to_string()
            } else {
                jynuu_core::json::clip(content, 140)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_signature_ignores_key_order() {
        let a = serde_json::json!({"path": "x", "start_line": 2});
        let b = serde_json::json!({"start_line": 2, "path": "x"});
        assert_eq!(call_signature("read", &a), call_signature("read", &b));
    }

    #[test]
    fn the_action_row_names_what_it_did() {
        let description = describe_call(
            "shell",
            &serde_json::json!({"command": "echo BENCH_MARKER=4242"}),
        );
        assert_eq!(description, "Run command: echo BENCH_MARKER=4242");
    }

    #[test]
    fn a_shell_result_shows_its_output_not_the_word_done() {
        let summary = summarize("shell", "BENCH_MARKER=4242\n");
        assert_eq!(summary, "BENCH_MARKER=4242");
    }

    fn orchestrator(workspace: &std::path::Path) -> Orchestrator {
        Orchestrator::new(
            Arc::new(ToolRegistry::new(workspace)),
            Arc::new(Transport::new(crate::transport::CollectingSink::new())),
            Arc::new(crate::registry::AllowAll),
            true,
        )
    }

    fn read_step(path: &str) -> PlanStep {
        PlanStep {
            number: 1,
            description: format!("Read {path}"),
            tool: Some("read".into()),
            parameters: serde_json::json!({ "path": path }),
            ..PlanStep::default()
        }
    }

    /// The defect that made a retry impossible: one set held every signature
    /// that had run, so a *failed* call counted as already done and the rewrite
    /// was skipped as a duplicate - while the outcome said `success: true` and
    /// "Skipped". A failure is work owed another attempt, not work that is done.
    #[tokio::test]
    async fn a_failed_call_can_be_retried() {
        let workspace = std::env::temp_dir().join(format!(
            "jynuu-orchestrator-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        let mut orchestrator = orchestrator(&workspace);
        let cancel = CancellationToken::new();
        let step = read_step("missing.txt");

        let first = orchestrator.execute(&step, &cancel).await;
        assert!(!first.success, "the file is not there");
        assert_eq!(orchestrator.attempts("read", &step.parameters), 1);
        assert!(orchestrator.last_error("read", &step.parameters).is_some());

        // The same call again runs. It fails again, and it says so - it does
        // not report a skip as a success.
        let second = orchestrator.execute(&step, &cancel).await;
        assert!(!second.success);
        assert!(
            !second.summary.contains("already ran"),
            "a failure must not be mistaken for a duplicate: {}",
            second.summary
        );
        assert_eq!(orchestrator.attempts("read", &step.parameters), 2);

        // Once it succeeds, the duplicate rule applies again - and the failure
        // count is gone with it.
        std::fs::write(workspace.join("missing.txt"), "here now\n").expect("a file");
        let third = orchestrator.execute(&step, &cancel).await;
        assert!(third.success);
        assert_eq!(orchestrator.attempts("read", &step.parameters), 0);
        assert!(orchestrator.already_ran("read", &step.parameters));

        let fourth = orchestrator.execute(&step, &cancel).await;
        assert!(fourth.success);
        assert!(
            fourth.summary.contains("already ran"),
            "a call that succeeded is not run twice: {}",
            fourth.summary
        );

        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// The model-led loop may re-read a file after a change or re-run a test.
    /// With dedupe off, the same successful call runs again.
    #[tokio::test]
    async fn a_repeated_successful_call_runs_again_without_dedupe() {
        let workspace = std::env::temp_dir().join(format!(
            "jynuu-orchestrator-loop-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&workspace).expect("a workspace");
        std::fs::write(workspace.join("notes.txt"), "first\n").expect("a file");
        let mut orchestrator = orchestrator(&workspace).without_dedupe();
        let cancel = CancellationToken::new();
        let step = read_step("notes.txt");

        let first = orchestrator.execute(&step, &cancel).await;
        assert!(first.success);
        assert!(first.content.contains("first"));

        std::fs::write(workspace.join("notes.txt"), "second\n").expect("a changed file");
        let second = orchestrator.execute(&step, &cancel).await;
        assert!(second.success);
        assert!(
            second.content.contains("second"),
            "the loop reads the changed file instead of skipping it: {}",
            second.summary
        );
        assert!(!second.summary.contains("already ran"));

        let _ = std::fs::remove_dir_all(&workspace);
    }
}
