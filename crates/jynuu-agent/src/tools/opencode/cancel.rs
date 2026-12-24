//! Port of OpenCode `tool/plugin/cancel.ts`.
//!
//! `cancel` cancels background work by the id from its `<background-result>`
//! tag or the call that started it. A cancelled job is silent: no
//! `<background-result>` follows, and this call's result is the last word on
//! it. Each id produces one of the reference's three lines:
//! `Cancelled <id>.`, `<id> had already finished.`, or
//! `No running background work with id <id>.`
//!
//! Adaptation to this app's background store: the store's `cancel(scope, id)`
//! already restricts a job to the caller's session scope (another session's
//! job reads as missing) and reports a settled job as `AlreadyFinished`, which
//! maps to the reference's `had already finished` line. Subagent sessions are
//! not background jobs in this app (the `subagent` tool runs its child
//! synchronously), so the reference's child-session branch is a hook,
//! [`SubagentStopper`], whose default reports every non-job id as missing.

use crate::background::{BackgroundCommands, CancelOutcome};
use crate::tools::{Tool, ToolCategory, ToolContext, ToolError, ToolOutput, ToolResult};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::sync::Arc;

pub const NAME: &str = "cancel";

/// `description`, verbatim.
pub const DESCRIPTION: &str = "Cancel background work by the id from its <background-result> tag or the call that started it. A cancelled job sends no <background-result>; this call's result is the last word on it.";

/// `Input.ids` description, verbatim.
pub const IDS_DESCRIPTION: &str = "Ids of the background work to cancel.";

pub fn cancelled_line(id: &str) -> String {
    format!("Cancelled {id}.")
}

pub fn finished_line(id: &str) -> String {
    format!("{id} had already finished.")
}

pub fn missing_line(id: &str) -> String {
    format!("No running background work with id {id}.")
}

/// `Input = Schema.Struct({ ids: Schema.Array(Schema.String).check(Schema.isMinLength(1)) })`:
/// `ids` must be present, a non-empty array of strings. Unknown keys are
/// ignored, as Effect Schema does.
pub fn parse_input(args: &Value) -> Result<Vec<String>, String> {
    let items = args
        .get("ids")
        .and_then(Value::as_array)
        .ok_or_else(|| "cancel requires an `ids` array".to_string())?;
    if items.is_empty() {
        return Err("cancel requires at least one id".to_string());
    }
    let mut ids = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let id = item
            .as_str()
            .ok_or_else(|| format!("ids[{index}] must be a string"))?;
        ids.push(id.to_string());
    }
    Ok(ids)
}

/// How stopping a subagent child session ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopOutcome {
    Cancelled,
    Finished,
    Missing,
}

/// The reference's `stopSubagent(callerID, id)`: stop a child session of the
/// caller by its session id.
#[async_trait]
pub trait SubagentStopper: Send + Sync {
    async fn stop(&self, caller: Option<&str>, id: &str) -> StopOutcome;
}

/// This app's default: no background subagent sessions exist, so an id that is
/// not a running background job is missing.
pub struct NoSubagents;

#[async_trait]
impl SubagentStopper for NoSubagents {
    async fn stop(&self, _caller: Option<&str>, _id: &str) -> StopOutcome {
        StopOutcome::Missing
    }
}

/// `outcome(id)` over the background store: a running job of the caller's
/// scope is cancelled, a settled one reads as finished, and anything else is
/// offered to the subagent stopper.
async fn stop_one(
    background: &BackgroundCommands,
    subagents: &dyn SubagentStopper,
    caller: Option<&str>,
    id: &str,
) -> StopOutcome {
    match background.cancel(caller, id) {
        CancelOutcome::Cancelled => StopOutcome::Cancelled,
        CancelOutcome::AlreadyFinished => StopOutcome::Finished,
        CancelOutcome::Missing => subagents.stop(caller, id).await,
    }
}

pub struct CancelTool {
    subagents: Arc<dyn SubagentStopper>,
}

impl Default for CancelTool {
    fn default() -> Self {
        Self::new()
    }
}

impl CancelTool {
    pub fn new() -> Self {
        Self {
            subagents: Arc::new(NoSubagents),
        }
    }

    pub fn with_subagents(subagents: Arc<dyn SubagentStopper>) -> Self {
        Self { subagents }
    }
}

#[async_trait]
impl Tool for CancelTool {
    fn name(&self) -> &'static str {
        NAME
    }

    fn description(&self) -> &'static str {
        DESCRIPTION
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "description": IDS_DESCRIPTION
                }
            },
            "required": ["ids"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Command
    }

    /// Cancelling stops work this conversation started; it runs without a
    /// second card.
    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let ids = parse_input(&args).map_err(ToolError::Message)?;
        let caller = ctx.session_id.as_deref();
        // `new Set(input.ids)`: duplicates collapse, first occurrence keeps
        // its place.
        let mut seen: HashSet<&str> = HashSet::new();
        let mut lines = Vec::new();
        let mut cancelled = 0usize;
        for id in &ids {
            if !seen.insert(id.as_str()) {
                continue;
            }
            let outcome = stop_one(
                &ctx.background,
                self.subagents.as_ref(),
                caller,
                id,
            )
            .await;
            match outcome {
                StopOutcome::Cancelled => {
                    cancelled += 1;
                    lines.push(cancelled_line(id));
                }
                StopOutcome::Finished => lines.push(finished_line(id)),
                StopOutcome::Missing => lines.push(missing_line(id)),
            }
        }
        let summary = if cancelled > 0 {
            format!("Cancelled {cancelled} background command(s)")
        } else {
            "Nothing to cancel".to_string()
        };
        Ok(ToolOutput::text(summary, lines.join("\n")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::background::{BackgroundOutcome, BackgroundStart, BackgroundStatus};
    use std::path::PathBuf;
    use std::sync::Mutex;
    use tokio_util::sync::CancellationToken;

    fn context(
        session_id: Option<&str>,
        background: &Arc<BackgroundCommands>,
    ) -> ToolContext {
        ToolContext {
            workspace: std::env::temp_dir(),
            handed_over: Vec::new(),
            focused_document: None,
            model: None,
            reasoning_effort: Default::default(),
            background: background.clone(),
            session_id: session_id.map(str::to_string),
            cancel: CancellationToken::new(),
            transport: None,
        }
    }

    fn start_job(
        background: &BackgroundCommands,
        id: &str,
        session: Option<&str>,
    ) -> CancellationToken {
        let cancel = CancellationToken::new();
        background.start(BackgroundStart {
            id: id.to_string(),
            command: "sleep 60".to_string(),
            workspace: PathBuf::from("."),
            session_id: session.map(str::to_string),
            output_path: format!(".jynuu/shell-output/{id}.out"),
            cancel: cancel.clone(),
        });
        cancel
    }

    struct RecordingStopper {
        outcome: StopOutcome,
        calls: Mutex<Vec<(Option<String>, String)>>,
    }

    impl RecordingStopper {
        fn new(outcome: StopOutcome) -> Arc<Self> {
            Arc::new(Self {
                outcome,
                calls: Mutex::new(Vec::new()),
            })
        }

        fn calls(&self) -> Vec<(Option<String>, String)> {
            self.calls.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl SubagentStopper for RecordingStopper {
        async fn stop(&self, caller: Option<&str>, id: &str) -> StopOutcome {
            self.calls
                .lock()
                .unwrap()
                .push((caller.map(str::to_string), id.to_string()));
            self.outcome
        }
    }

    #[test]
    fn exposes_the_reference_name_description_and_schema() {
        let tool = CancelTool::new();
        assert_eq!(tool.name(), "cancel");
        assert_eq!(tool.description(), DESCRIPTION);
        assert_eq!(
            tool.description(),
            "Cancel background work by the id from its <background-result> tag or the call that started it. A cancelled job sends no <background-result>; this call's result is the last word on it."
        );
        assert_eq!(tool.category(), ToolCategory::Command);
        assert!(!tool.requires_approval(&json!({"ids": ["sh_1"]})));
        assert_eq!(
            tool.schema(),
            json!({
                "type": "object",
                "properties": {
                    "ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "description": "Ids of the background work to cancel."
                    }
                },
                "required": ["ids"]
            })
        );
    }

    #[test]
    fn parses_and_validates_the_ids_schema() {
        assert_eq!(
            parse_input(&json!({"ids": ["sh_1", "sh_2"]})).unwrap(),
            vec!["sh_1".to_string(), "sh_2".to_string()]
        );
        assert_eq!(
            parse_input(&json!({"ids": ["sh_1"], "ignored": 1})).unwrap(),
            vec!["sh_1".to_string()]
        );
        assert_eq!(
            parse_input(&json!({})).unwrap_err(),
            "cancel requires an `ids` array"
        );
        assert_eq!(
            parse_input(&json!({"ids": "sh_1"})).unwrap_err(),
            "cancel requires an `ids` array"
        );
        assert_eq!(
            parse_input(&json!({"ids": []})).unwrap_err(),
            "cancel requires at least one id"
        );
        assert_eq!(
            parse_input(&json!({"ids": ["sh_1", 2]})).unwrap_err(),
            "ids[1] must be a string"
        );
    }

    #[tokio::test]
    async fn cancels_a_running_job_silently() {
        let background = BackgroundCommands::new();
        let cancel = start_job(&background, "sh_1", Some("ses_1"));
        let tool = CancelTool::new();
        let output = tool
            .execute(
                &context(Some("ses_1"), &background),
                json!({"ids": ["sh_1"]}),
            )
            .await
            .unwrap();
        assert_eq!(output.content, "Cancelled sh_1.");
        assert_eq!(output.summary, "Cancelled 1 background command(s)");
        assert!(cancel.is_cancelled());
        let job = background.list().into_iter().find(|job| job.id == "sh_1").unwrap();
        assert!(job.silent, "a cancelled job sends no notification");

        // The shell waiter settles the cancelled job; the result is the last
        // word: the job is now finished, not missing.
        background.finish(
            "sh_1",
            BackgroundOutcome {
                status: BackgroundStatus::Cancelled,
                exit_code: None,
                output: String::new(),
                summary: "cancelled".to_string(),
            },
        );
        let output = tool
            .execute(
                &context(Some("ses_1"), &background),
                json!({"ids": ["sh_1"]}),
            )
            .await
            .unwrap();
        assert_eq!(output.content, "sh_1 had already finished.");
        assert_eq!(output.summary, "Nothing to cancel");
    }

    #[tokio::test]
    async fn finished_and_missing_ids_use_the_reference_lines() {
        let background = BackgroundCommands::new();
        start_job(&background, "sh_done", Some("ses_1"));
        background.finish(
            "sh_done",
            BackgroundOutcome {
                status: BackgroundStatus::Completed,
                exit_code: Some(0),
                output: "ok".to_string(),
                summary: "ok".to_string(),
            },
        );
        let tool = CancelTool::new();
        let output = tool
            .execute(
                &context(Some("ses_1"), &background),
                json!({"ids": ["sh_done", "sh_nope"]}),
            )
            .await
            .unwrap();
        assert_eq!(output.content, "sh_done had already finished.\nNo running background work with id sh_nope.");
        assert_eq!(output.summary, "Nothing to cancel");
    }

    #[tokio::test]
    async fn another_sessions_job_reads_as_missing() {
        let background = BackgroundCommands::new();
        let cancel = start_job(&background, "sh_other", Some("ses_other"));
        let tool = CancelTool::new();
        let output = tool
            .execute(
                &context(Some("ses_1"), &background),
                json!({"ids": ["sh_other"]}),
            )
            .await
            .unwrap();
        assert_eq!(output.content, "No running background work with id sh_other.");
        assert!(!cancel.is_cancelled());
    }

    #[tokio::test]
    async fn duplicate_ids_are_collapsed_in_order() {
        let background = BackgroundCommands::new();
        start_job(&background, "sh_a", Some("ses_1"));
        start_job(&background, "sh_b", Some("ses_1"));
        let tool = CancelTool::new();
        let output = tool
            .execute(
                &context(Some("ses_1"), &background),
                json!({"ids": ["sh_a", "sh_a", "sh_b", "sh_nope", "sh_a"]}),
            )
            .await
            .unwrap();
        assert_eq!(
            output.content,
            "Cancelled sh_a.\nCancelled sh_b.\nNo running background work with id sh_nope."
        );
        assert_eq!(output.summary, "Cancelled 2 background command(s)");
    }

    #[tokio::test]
    async fn non_job_ids_go_to_the_subagent_stopper() {
        let background = BackgroundCommands::new();
        let stopper = RecordingStopper::new(StopOutcome::Cancelled);
        let tool = CancelTool::with_subagents(stopper.clone());
        let output = tool
            .execute(
                &context(Some("ses_1"), &background),
                json!({"ids": ["ses_child"]}),
            )
            .await
            .unwrap();
        assert_eq!(output.content, "Cancelled ses_child.");
        assert_eq!(
            stopper.calls(),
            vec![(Some("ses_1".to_string()), "ses_child".to_string())]
        );

        for (outcome, line) in [
            (StopOutcome::Finished, "ses_child had already finished."),
            (StopOutcome::Missing, "No running background work with id ses_child."),
        ] {
            let stopper = RecordingStopper::new(outcome);
            let tool = CancelTool::with_subagents(stopper);
            let output = tool
                .execute(
                    &context(Some("ses_1"), &background),
                    json!({"ids": ["ses_child"]}),
                )
                .await
                .unwrap();
            assert_eq!(output.content, line);
            assert_eq!(output.summary, "Nothing to cancel");
        }
    }

    #[tokio::test]
    async fn invalid_input_fails_before_anything_is_cancelled() {
        let background = BackgroundCommands::new();
        let cancel = start_job(&background, "sh_1", Some("ses_1"));
        let error = CancelTool::new()
            .execute(&context(Some("ses_1"), &background), json!({"ids": []}))
            .await
            .unwrap_err();
        assert_eq!(error.to_string(), "cancel requires at least one id");
        assert!(!cancel.is_cancelled());
    }
}
