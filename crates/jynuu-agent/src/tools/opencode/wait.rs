//! Port of OpenCode `tool/plugin/wait.ts`.
//!
//! `wait` pauses until a background job the session started finishes and
//! returns that job's result inline; otherwise it returns right away when
//! nothing is running, or after at most ~4.5 minutes with the jobs still
//! running. The input schema is empty, as in the reference: the window is the
//! fixed `MAX_WAIT_MS` (tests shorten it with [`WaitTool::with_max_wait_ms`],
//! mirroring the reference's `MaxWaitMs` test hook).
//!
//! OpenCode's `wait` also wakes on session-inbox steer events (a user message
//! or automation) and claims queued `<background-result>` notices from the
//! inbox. This app's background store has no inbox: it hands a waiting call the
//! settled jobs of the caller's session scope and marks them claimed so the
//! finish hook sends no second notice. The renderer keeps the reference's
//! wording for all wake reasons, finished jobs, unclaimed jobs and the still
//! running list.

use crate::background::{
    BackgroundCommands, BackgroundFinished, BackgroundStatus, RunningJob, WaitOutcome,
};
use crate::tools::{Tool, ToolCategory, ToolContext, ToolError, ToolOutput, ToolResult};
use async_trait::async_trait;
use serde_json::Value;
use std::sync::OnceLock;
use std::time::Duration;

pub const NAME: &str = "wait";

/// Maximum wait window (~4.5 min, just under the 5 min prompt-cache TTL).
pub const MAX_WAIT_MS: u64 = 270_000;

pub const INLINE_MAX_CHARS: usize = 8_000;
pub const INLINE_MAX_LINES: usize = 150;

/// `description`, verbatim.
pub const DESCRIPTION: &str = "Pause until a background job you started finishes. Call it only when you have no other work. It returns as soon as a job finishes, with that job's result, when a user message or automation arrives, or right away if nothing is running. After about 4.5 minutes it returns with the jobs still running and how long each has run; call it again to keep waiting. A result returned here isn't sent again as a <background-result>.";

pub const NO_JOBS_RUNNING: &str = "No background jobs are currently running.";

/// `formatElapsed`: whole seconds under a minute, then `Xm` or `Xm Ys`.
pub fn format_elapsed(ms: u64) -> String {
    let sec = (ms as f64 / 1_000.0).round() as u64;
    if sec < 60 {
        return format!("{sec}s");
    }
    let min = sec / 60;
    let rem = sec % 60;
    if rem == 0 {
        format!("{min}m")
    } else {
        format!("{min}m {rem}s")
    }
}

/// `jobLabel` for the shell jobs this app's store holds:
/// ``shell: ${command.replace(/\s+/g, " ").trim().slice(0, 60)}``.
pub fn job_label(command: &str) -> String {
    let collapsed = command.split_whitespace().collect::<Vec<_>>().join(" ");
    let clipped: String = collapsed.chars().take(60).collect();
    format!("shell: {clipped}")
}

fn existing_saved_path(text: &str) -> Option<String> {
    static PATTERN: OnceLock<regex::Regex> = OnceLock::new();
    let pattern = PATTERN.get_or_init(|| {
        regex::Regex::new(r"(?i)full output saved to ([^\s\]\)]+)").expect("valid pattern")
    });
    pattern
        .captures(text)
        .and_then(|captures| captures.get(1))
        .map(|found| found.as_str().to_string())
}

/// `capInlineOutput`: previews output past 150 lines or 8,000 characters and
/// names where the full output was saved. The reference keeps a shell's own
/// notice after an `outputLength` marker; this app's background jobs carry no
/// such marker, so the whole text is the body. The reference saves a clipped
/// body through `ToolOutput.save`; here the job's saved output path
/// (`output_path`) stands in for it.
pub fn cap_inline_output(text: &str, output_path: Option<&str>) -> String {
    let lines: Vec<&str> = text.split('\n').collect();
    if lines.len() <= INLINE_MAX_LINES && text.chars().count() <= INLINE_MAX_CHARS {
        return text.to_string();
    }
    let joined = lines
        .iter()
        .take(INLINE_MAX_LINES)
        .copied()
        .collect::<Vec<_>>()
        .join("\n");
    let preview: String = joined.chars().take(INLINE_MAX_CHARS).collect();
    let saved_path = existing_saved_path(text).or_else(|| {
        output_path
            .map(str::to_string)
            .filter(|path| !path.is_empty())
    });
    let suffix = match saved_path {
        Some(path) => format!("\n\n[output truncated to preview; full output saved to {path}]"),
        None => "\n\n[output truncated to preview]".to_string(),
    };
    format!("{preview}{suffix}")
}

/// One finished job as the renderer shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FinishedEntry {
    pub id: String,
    pub status: String,
    pub duration_ms: Option<u64>,
    pub body: Option<String>,
    pub output_path: Option<String>,
}

impl FinishedEntry {
    pub fn from_finished(job: &BackgroundFinished) -> Self {
        Self {
            id: job.id.clone(),
            status: job.status.as_str().to_string(),
            duration_ms: Some(job.duration_ms),
            body: Some(job.output.clone()),
            output_path: (!job.output_path.is_empty()).then(|| job.output_path.clone()),
        }
    }
}

/// Why the wait call returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WakeReason {
    Job,
    UserMessage,
    Automation,
    Timeout,
}

/// `formatRunningList`: `Still running:` followed by one line per job.
pub fn format_running_list(running: &[RunningJob]) -> Option<String> {
    if running.is_empty() {
        return None;
    }
    let lines: Vec<String> = running
        .iter()
        .map(|item| {
            format!(
                "- {} ({}, running for {})",
                item.id,
                job_label(&item.command),
                format_elapsed(item.elapsed_ms)
            )
        })
        .collect();
    Some(format!("Still running:\n{}", lines.join("\n")))
}

/// `render`: the reference's section layout, joined by blank lines.
pub fn render(
    woke_by: WakeReason,
    timeout_ms: u64,
    finished: &[FinishedEntry],
    unclaimed: &[FinishedEntry],
    running: &[RunningJob],
) -> String {
    let mut sections: Vec<String> = Vec::new();

    match woke_by {
        WakeReason::UserMessage => {
            sections.push("Wait ended early because a user message arrived.".to_string())
        }
        WakeReason::Automation => {
            sections.push("Wait ended early because an automation arrived.".to_string())
        }
        WakeReason::Timeout if finished.is_empty() && unclaimed.is_empty() => {
            sections.push(format!(
                "Wait timed out after {} with no jobs finished.",
                format_elapsed(timeout_ms)
            ));
        }
        _ => {}
    }

    for entry in finished {
        let duration = entry
            .duration_ms
            .map(|ms| format!(", took {}", format_elapsed(ms)))
            .unwrap_or_default();
        let body = match entry.body.as_deref() {
            Some(body) if !body.trim().is_empty() => {
                cap_inline_output(body, entry.output_path.as_deref())
            }
            _ => "(no output)".to_string(),
        };
        sections.push(format!(
            "Job {} ({}{}):\n{}",
            entry.id, entry.status, duration, body
        ));
    }

    for entry in unclaimed {
        let duration = entry
            .duration_ms
            .map(|ms| format!(", took {}", format_elapsed(ms)))
            .unwrap_or_default();
        sections.push(format!(
            "Job {} ({}{}): its result arrives as a <background-result> message.",
            entry.id, entry.status, duration
        ));
    }

    if let Some(running_text) = format_running_list(running) {
        sections.push(running_text);
    }

    if sections.is_empty() {
        NO_JOBS_RUNNING.to_string()
    } else {
        sections.join("\n\n")
    }
}

/// The jobs of `scope` still running right now.
fn running_for(background: &BackgroundCommands, scope: Option<&str>) -> Vec<RunningJob> {
    background
        .list()
        .into_iter()
        .filter(|job| job.session_id.as_deref() == scope && job.status == BackgroundStatus::Running)
        .map(|job| RunningJob {
            id: job.id,
            command: job.command,
            elapsed_ms: job.started_at.elapsed().unwrap_or_default().as_millis() as u64,
        })
        .collect()
}

pub struct WaitTool {
    max_wait_ms: u64,
}

impl Default for WaitTool {
    fn default() -> Self {
        Self::new()
    }
}

impl WaitTool {
    pub fn new() -> Self {
        Self {
            max_wait_ms: MAX_WAIT_MS,
        }
    }

    /// The reference's `MaxWaitMs` test hook: shorten the wait window.
    pub fn with_max_wait_ms(max_wait_ms: u64) -> Self {
        Self { max_wait_ms }
    }
}

#[async_trait]
impl Tool for WaitTool {
    fn name(&self) -> &'static str {
        NAME
    }

    fn description(&self) -> &'static str {
        DESCRIPTION
    }

    fn schema(&self) -> Value {
        // `Input = Schema.Struct({})`: no parameters.
        serde_json::json!({
            "type": "object",
            "properties": {}
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Command
    }

    /// Waiting only returns the result of work this conversation started.
    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, _args: Value) -> ToolResult {
        let scope = ctx.session_id.as_deref();
        let timeout_ms = self.max_wait_ms;
        let outcome = tokio::select! {
            biased;
            _ = ctx.cancel.cancelled() => return Err(ToolError::Cancelled),
            outcome = ctx.background.wait(scope, Duration::from_millis(timeout_ms)) => outcome,
        };
        match outcome {
            WaitOutcome::NothingRunning => {
                let text = NO_JOBS_RUNNING.to_string();
                Ok(ToolOutput::text(text.clone(), text))
            }
            WaitOutcome::Finished(jobs) => {
                let finished: Vec<FinishedEntry> =
                    jobs.iter().map(FinishedEntry::from_finished).collect();
                let running = running_for(&ctx.background, scope);
                let text = render(WakeReason::Job, timeout_ms, &finished, &[], &running);
                let summary = match jobs.as_slice() {
                    [one] => format!("Job {} finished ({})", one.id, one.status.as_str()),
                    many => format!("{} background jobs finished", many.len()),
                };
                Ok(ToolOutput::text(summary, text))
            }
            WaitOutcome::TimedOut { running } => {
                let text = render(WakeReason::Timeout, timeout_ms, &[], &[], &running);
                Ok(ToolOutput::text("Wait timed out; jobs still running", text))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::background::{BackgroundOutcome, BackgroundStart};
    use std::path::PathBuf;
    use tokio_util::sync::CancellationToken;

    fn context(session_id: Option<&str>, background: &std::sync::Arc<BackgroundCommands>) -> ToolContext {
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
        command: &str,
        session: Option<&str>,
    ) -> CancellationToken {
        let cancel = CancellationToken::new();
        background.start(BackgroundStart {
            id: id.to_string(),
            command: command.to_string(),
            workspace: PathBuf::from("."),
            session_id: session.map(str::to_string),
            output_path: format!(".jynuu/shell-output/{id}.out"),
            cancel: cancel.clone(),
        });
        cancel
    }

    fn finish_job(background: &BackgroundCommands, id: &str, status: BackgroundStatus, output: &str) {
        background.finish(
            id,
            BackgroundOutcome {
                status,
                exit_code: Some(0),
                output: output.to_string(),
                summary: "ok".to_string(),
            },
        );
    }

    #[test]
    fn exposes_the_reference_name_description_and_empty_input() {
        let tool = WaitTool::new();
        assert_eq!(tool.name(), "wait");
        assert_eq!(tool.description(), DESCRIPTION);
        assert!(tool
            .description()
            .starts_with("Pause until a background job you started finishes."));
        assert_eq!(tool.schema(), serde_json::json!({"type": "object", "properties": {}}));
        assert_eq!(tool.category(), ToolCategory::Command);
        assert!(!tool.requires_approval(&serde_json::json!({})));
        assert_eq!(MAX_WAIT_MS, 270_000);
        assert_eq!(INLINE_MAX_CHARS, 8_000);
        assert_eq!(INLINE_MAX_LINES, 150);
    }

    #[test]
    fn format_elapsed_matches_the_reference() {
        assert_eq!(format_elapsed(0), "0s");
        assert_eq!(format_elapsed(499), "0s");
        assert_eq!(format_elapsed(500), "1s");
        assert_eq!(format_elapsed(59_499), "59s");
        assert_eq!(format_elapsed(59_500), "1m");
        assert_eq!(format_elapsed(60_000), "1m");
        assert_eq!(format_elapsed(61_000), "1m 1s");
        assert_eq!(format_elapsed(123_000), "2m 3s");
        assert_eq!(format_elapsed(270_000), "4m 30s");
    }

    #[test]
    fn job_label_collapses_whitespace_and_clips_to_sixty_characters() {
        assert_eq!(job_label("  echo   a\n\tb  "), "shell: echo a b");
        let long = "x".repeat(80);
        assert_eq!(job_label(&long), format!("shell: {}", "x".repeat(60)));
        let command = format!("echo {} end", "y".repeat(80));
        let label = job_label(&command);
        assert_eq!(label.chars().count(), "shell: ".len() + 60);
        assert!(!label.contains("end"));
    }

    #[test]
    fn cap_inline_output_keeps_short_text_and_truncates_long_text() {
        assert_eq!(cap_inline_output("short\n", Some("out.txt")), "short\n");
        assert_eq!(
            cap_inline_output("short", None),
            "short"
        );

        // More than 150 lines.
        let many_lines: String = (0..200).map(|i| format!("line {i}")).collect::<Vec<_>>().join("\n");
        let capped = cap_inline_output(&many_lines, Some(".jynuu/shell-output/sh_1.out"));
        assert!(capped.ends_with(
            "\n\n[output truncated to preview; full output saved to .jynuu/shell-output/sh_1.out]"
        ));
        let preview = capped.split("\n\n[output truncated").next().unwrap();
        assert_eq!(preview.lines().count(), 150);
        assert!(preview.ends_with("line 149"));

        // More than 8,000 characters without a saved path.
        let long = "a".repeat(9_000);
        let capped = cap_inline_output(&long, None);
        assert_eq!(
            capped,
            format!("{}\n\n[output truncated to preview]", "a".repeat(8_000))
        );

        // An existing saved path in the text wins over the fallback.
        let text = format!("{}\n\n[full output saved to /tmp/saved.log]", "b".repeat(9_000));
        let capped = cap_inline_output(&text, Some("ignored.out"));
        assert!(capped.ends_with("\n\n[output truncated to preview; full output saved to /tmp/saved.log]"));
        assert_eq!(capped.split("\n\n[output truncated").next().unwrap().chars().count(), 8_000);
    }

    #[test]
    fn render_matches_the_reference_sections() {
        let running = vec![RunningJob {
            id: "sh_1".to_string(),
            command: "sleep 60".to_string(),
            elapsed_ms: 5_000,
        }];

        assert_eq!(
            render(WakeReason::Timeout, 270_000, &[], &[], &running),
            "Wait timed out after 4m 30s with no jobs finished.\n\nStill running:\n- sh_1 (shell: sleep 60, running for 5s)"
        );
        assert_eq!(
            render(WakeReason::Timeout, 0, &[], &[], &[]),
            "Wait timed out after 0s with no jobs finished."
        );
        assert_eq!(
            render(WakeReason::Job, 270_000, &[], &[], &[]),
            NO_JOBS_RUNNING
        );
        assert_eq!(
            render(WakeReason::UserMessage, 270_000, &[], &[], &[]),
            "Wait ended early because a user message arrived."
        );
        assert_eq!(
            render(WakeReason::Automation, 270_000, &[], &[], &[]),
            "Wait ended early because an automation arrived."
        );

        let finished = vec![
            FinishedEntry {
                id: "sh_1".to_string(),
                status: "completed".to_string(),
                duration_ms: Some(1_000),
                body: Some("hello".to_string()),
                output_path: Some(".jynuu/shell-output/sh_1.out".to_string()),
            },
            FinishedEntry {
                id: "sh_2".to_string(),
                status: "failed".to_string(),
                duration_ms: None,
                body: Some("  \n".to_string()),
                output_path: None,
            },
        ];
        let unclaimed = vec![FinishedEntry {
            id: "ses_child".to_string(),
            status: "completed".to_string(),
            duration_ms: Some(2_000),
            body: None,
            output_path: None,
        }];
        assert_eq!(
            render(WakeReason::Job, 270_000, &finished, &unclaimed, &running),
            "Job sh_1 (completed, took 1s):\nhello\n\nJob sh_2 (failed):\n(no output)\n\nJob ses_child (completed, took 2s): its result arrives as a <background-result> message.\n\nStill running:\n- sh_1 (shell: sleep 60, running for 5s)"
        );
    }

    #[tokio::test]
    async fn a_finished_job_is_returned_inline_and_not_waited_twice() {
        let background = BackgroundCommands::new();
        start_job(&background, "sh_1", "echo hi", Some("ses_1"));
        finish_job(&background, "sh_1", BackgroundStatus::Completed, "hi\n");
        let tool = WaitTool::new();
        let output = tool
            .execute(&context(Some("ses_1"), &background), serde_json::json!({}))
            .await
            .unwrap();
        assert!(output.content.starts_with("Job sh_1 (completed, took "));
        assert!(output.content.ends_with("):\nhi\n"));
        assert_eq!(output.summary, "Job sh_1 finished (completed)");

        // Claimed by the wait: the next call has nothing to report.
        let output = tool
            .execute(&context(Some("ses_1"), &background), serde_json::json!({}))
            .await
            .unwrap();
        assert_eq!(output.content, NO_JOBS_RUNNING);
        assert_eq!(output.summary, NO_JOBS_RUNNING);
    }

    #[tokio::test]
    async fn nothing_running_and_scope_isolation() {
        let background = BackgroundCommands::new();
        let tool = WaitTool::new();
        let output = tool
            .execute(&context(Some("ses_1"), &background), serde_json::json!({}))
            .await
            .unwrap();
        assert_eq!(output.content, NO_JOBS_RUNNING);

        start_job(&background, "sh_other", "sleep 60", Some("ses_other"));
        let output = tool
            .execute(&context(Some("ses_1"), &background), serde_json::json!({}))
            .await
            .unwrap();
        assert_eq!(output.content, NO_JOBS_RUNNING);
    }

    #[tokio::test]
    async fn a_closed_window_reports_the_jobs_still_running() {
        let background = BackgroundCommands::new();
        start_job(&background, "sh_slow", "sleep 60", Some("ses_1"));
        let tool = WaitTool::with_max_wait_ms(10);
        let output = tool
            .execute(&context(Some("ses_1"), &background), serde_json::json!({}))
            .await
            .unwrap();
        assert!(output
            .content
            .starts_with("Wait timed out after 0s with no jobs finished.\n\nStill running:\n- sh_slow (shell: sleep 60, running for "));
        assert_eq!(output.summary, "Wait timed out; jobs still running");

        // The zero-window hook still returns a job that already finished.
        finish_job(&background, "sh_slow", BackgroundStatus::Completed, "done");
        let tool = WaitTool::with_max_wait_ms(0);
        let output = tool
            .execute(&context(Some("ses_1"), &background), serde_json::json!({}))
            .await
            .unwrap();
        assert!(output.content.starts_with("Job sh_slow (completed, took "));
        assert!(output.content.ends_with("):\ndone"));
    }

    #[tokio::test]
    async fn a_cancelled_tool_call_returns_cancelled() {
        let background = BackgroundCommands::new();
        let ctx = context(Some("ses_1"), &background);
        ctx.cancel.cancel();
        let error = WaitTool::new()
            .execute(&ctx, serde_json::json!({}))
            .await
            .unwrap_err();
        assert!(matches!(error, ToolError::Cancelled));
    }
}
