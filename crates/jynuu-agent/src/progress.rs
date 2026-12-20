//! Judging whether a re-plan round that finished nothing actually stalled.
//!
//! `loopguard::after_round` only knows whether a step reached `Done`. A round
//! can fail that test while still making progress - learning a fact that
//! unblocks the next step - and it can pass a round count while repeating the
//! same futile attempt. OpenCode's goal plugin asks a separate judge after each
//! idle (`plugin/goal.ts`): the verdict carries `progress`, a `reason` and an
//! optional `next_step`, and a stall is `sameReason(previous, reason) ||
//! !progress`.
//!
//! This module is that judge for one round. It is one short, non-thinking
//! `Purpose::Assess` call with no conversation history, capped at
//! `PROGRESS_REVIEW_TOKENS`. Any failure - a call error, a truncated reply, a
//! reply that is not the expected JSON - returns `None`, and the caller falls
//! back to the structural stall exactly as before.

use jynuu_core::config::{PROGRESS_REVIEW_TOKENS, REVIEW_ROWS};
use jynuu_core::json::{clip, extract_json};
use jynuu_llm::{ChatMessage, ChatRequest, InferenceEngine, Purpose};
use jynuu_protocol::{ActivityRow, Plan, StepStatus};
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

/// What the reviewer said about one round.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Review {
    /// Whether the round moved the goal forward.
    pub progress: bool,
    /// Why the reviewer judged it so.
    pub reason: String,
    /// What the agent should do next instead of repeating the round.
    pub next_step: Option<String>,
}

const REVIEW_SYSTEM: &str = "You judge whether the last round of an agent moved its goal \
    forward. Reply only with JSON: {\"progress\": true or false, \"reason\": \"...\", \
    \"next_step\": \"...\"}. progress is true only if the round changed the workspace, learned \
    a fact that unblocks the next step, or finished work. If progress is false, give the \
    concrete next step the agent should take instead of repeating the last round. Keep reason \
    under 30 words and next_step under 30 words.";

fn normalize(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Whether two reasons say the same thing, ignoring case and spacing.
///
/// OpenCode's `sameReason` (`plugin/goal.ts:498-501`): a stall is the same
/// reason twice as much as it is `progress: false`.
pub fn same_reason(previous: &str, next: &str) -> bool {
    normalize(previous) == normalize(next)
}

/// Parse the reviewer's reply. `None` when it is not the expected JSON or the
/// reason is missing: an unusable verdict is no verdict.
pub fn parse(text: &str) -> Option<Review> {
    let value = extract_json(text)?;
    let progress = value.get("progress")?.as_bool()?;
    let reason = value.get("reason")?.as_str()?.trim().to_string();
    if reason.is_empty() {
        return None;
    }
    let next_step = value
        .get("next_step")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|step| !step.is_empty())
        .map(str::to_string);
    Some(Review {
        progress,
        reason,
        next_step,
    })
}

fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "progress": {"type": "boolean"},
            "reason": {"type": "string"},
            "next_step": {"type": "string"}
        },
        "required": ["progress", "reason"]
    })
}

fn status_word(status: StepStatus) -> &'static str {
    match status {
        StepStatus::Pending => "pending",
        StepStatus::Running => "running",
        StepStatus::Done => "done",
        StepStatus::Failed => "failed",
        StepStatus::Skipped => "skipped",
        StepStatus::Superseded => "superseded",
    }
}

/// The user message the reviewer reads: goal, plan steps, the round's
/// activity, and the evidence gap if one was named.
pub fn prompt(goal: &str, plan: &Plan, rows: &[ActivityRow], gap: Option<&str>) -> String {
    let mut out = String::new();
    out.push_str(&format!("Goal: {}\n", clip(goal.trim(), 400)));
    out.push_str("Plan steps:\n");
    if plan.steps.is_empty() {
        out.push_str("- (none)\n");
    }
    for step in &plan.steps {
        out.push_str(&format!(
            "- #{n} [{status}] {tool}: {description}\n",
            n = step.number,
            status = status_word(step.status),
            tool = step.tool.as_deref().unwrap_or("none"),
            description = clip(step.description.trim(), 140),
        ));
    }
    out.push_str("Last round activity:\n");
    let start = rows.len().saturating_sub(REVIEW_ROWS);
    if rows[start..].is_empty() {
        out.push_str("- (nothing ran)\n");
    }
    for row in &rows[start..] {
        let step = row
            .step_number
            .map(|number| format!(" step {number}"))
            .unwrap_or_default();
        out.push_str(&format!(
            "- {kind}{step}: {content}\n",
            kind = row.kind,
            content = clip(row.content.trim(), 160),
        ));
    }
    if let Some(gap) = gap {
        out.push_str(&format!("Evidence gap: {}\n", clip(gap.trim(), 200)));
    }
    out
}

/// Ask the model whether the last round moved the goal forward.
///
/// Returns `None` when the call fails, the reply is truncated, or the text is
/// not the expected JSON - the caller then keeps its structural stall rule.
pub async fn review(
    engine: &dyn InferenceEngine,
    goal: &str,
    plan: &Plan,
    rows: &[ActivityRow],
    gap: Option<&str>,
    cancel: &CancellationToken,
) -> Option<Review> {
    let request = ChatRequest::new(
        Purpose::Assess,
        vec![
            ChatMessage::system(REVIEW_SYSTEM),
            ChatMessage::user(prompt(goal, plan, rows, gap)),
        ],
    )
    .with_effort(jynuu_core::config::ReasoningEffort::Off)
    .with_thinking_budget(0)
    .with_max_tokens(PROGRESS_REVIEW_TOKENS)
    .with_json_schema(schema())
    .with_cancel(cancel);
    let reply = engine.chat(request).await.ok()?;
    if reply.stats.truncated {
        return None;
    }
    parse(&reply.text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use jynuu_llm::{ChatReply, ChatStats, EngineInfo};
    use std::sync::Mutex;

    #[test]
    fn same_reason_ignores_case_and_spacing() {
        assert!(same_reason("  The test still fails  ", "the test still fails"));
        assert!(same_reason("Same file,\nread again", "same file, read again"));
        assert!(!same_reason("the test fails", "the test passes"));
        assert!(!same_reason("", "anything"));
    }

    #[test]
    fn a_review_parses_progress_reason_and_next_step() {
        let review = parse(
            "{\"progress\": false, \"reason\": \"ran the same command\", \
             \"next_step\": \"edit src/lib.rs instead\"}",
        )
        .expect("a usable verdict");
        assert!(!review.progress);
        assert_eq!(review.reason, "ran the same command");
        assert_eq!(review.next_step.as_deref(), Some("edit src/lib.rs instead"));
    }

    #[test]
    fn a_review_without_progress_is_parsed_as_stalled() {
        let review = parse("{\"progress\": true, \"reason\": \"found the failing test\"}")
            .expect("a usable verdict");
        assert!(review.progress);
        assert_eq!(review.next_step, None);
    }

    #[test]
    fn unparseable_or_truncated_review_is_none() {
        assert_eq!(parse("not json at all"), None);
        assert_eq!(parse("{\"progress\": \"yes\", \"reason\": \"x\"}"), None);
        assert_eq!(parse("{\"progress\": true}"), None);
        assert_eq!(parse("{\"progress\": true, \"reason\": \"  \"}"), None);
    }

    struct Recorder {
        seen: Mutex<Vec<ChatRequest>>,
        reply: String,
    }

    #[async_trait]
    impl InferenceEngine for Recorder {
        fn name(&self) -> &'static str {
            "recorder"
        }

        fn info(&self) -> EngineInfo {
            jynuu_llm::MockEngine::new().info()
        }

        async fn chat(&self, request: ChatRequest) -> jynuu_core::Result<ChatReply> {
            self.seen.lock().unwrap().push(request);
            Ok(ChatReply {
                text: self.reply.clone(),
                reasoning: String::new(),
                stats: ChatStats::default(),
            })
        }

        async fn chat_stream(
            &self,
            _request: ChatRequest,
            _sink: jynuu_llm::ChunkSink<'_>,
            _cancel: &CancellationToken,
        ) -> jynuu_core::Result<ChatStats> {
            Ok(ChatStats::default())
        }

        async fn unload(&self) -> jynuu_core::Result<()> {
            Ok(())
        }
    }

    fn a_plan() -> Plan {
        Plan {
            goal: "fix the failing test".into(),
            steps: vec![
                jynuu_protocol::PlanStep {
                    number: 1,
                    description: "Run the tests".into(),
                    tool: Some("run_command".into()),
                    status: StepStatus::Failed,
                    ..Default::default()
                },
                jynuu_protocol::PlanStep {
                    number: 2,
                    description: "Edit the parser".into(),
                    tool: Some("edit_file".into()),
                    status: StepStatus::Pending,
                    ..Default::default()
                },
            ],
            ..Default::default()
        }
    }

    fn row(kind: &str, content: &str) -> ActivityRow {
        ActivityRow {
            kind: kind.into(),
            content: content.into(),
            tool_name: None,
            success: None,
            step_number: None,
            document: None,
        }
    }

    /// The review is one short, non-thinking call with no history, carrying
    /// the goal, the plan and only the last round's rows.
    #[tokio::test]
    async fn a_review_request_carries_the_goal_plan_and_last_round_only() {
        let engine = Recorder {
            seen: Mutex::new(Vec::new()),
            reply: "{\"progress\": false, \"reason\": \"same failure again\", \
                    \"next_step\": \"read the parser\"}"
                .into(),
        };
        let mut rows: Vec<ActivityRow> = (0..REVIEW_ROWS + 5)
            .map(|index| row("tool_result", &format!("old row {index}")))
            .collect();
        rows.push(row("tool_result", "the parser panics on an empty line"));
        let cancel = CancellationToken::new();

        let review = review(
            &engine,
            "fix the failing test",
            &a_plan(),
            &rows,
            Some("no edit has been made"),
            &cancel,
        )
        .await
        .expect("a usable verdict");

        assert!(!review.progress);
        assert_eq!(review.reason, "same failure again");
        assert_eq!(review.next_step.as_deref(), Some("read the parser"));

        let seen = engine.seen.lock().unwrap();
        assert_eq!(seen.len(), 1);
        let request = &seen[0];
        assert_eq!(request.purpose, Purpose::Assess);
        assert_eq!(request.max_tokens, PROGRESS_REVIEW_TOKENS);
        assert_eq!(request.messages.len(), 2, "system + one user message, no history");
        assert_eq!(request.messages[0].role, "system");
        let user = &request.messages[1].content;
        assert!(user.contains("Goal: fix the failing test"), "{user}");
        assert!(user.contains("#1 [failed] run_command: Run the tests"), "{user}");
        assert!(user.contains("#2 [pending] edit_file: Edit the parser"), "{user}");
        assert!(
            user.contains("the parser panics on an empty line"),
            "the last round is shown: {user}"
        );
        assert!(
            !user.contains("old row 0"),
            "older rows are dropped: {user}"
        );
        assert!(user.contains("Evidence gap: no edit has been made"), "{user}");
    }

    /// A reply that is not the expected JSON is no verdict, not a guess.
    #[tokio::test]
    async fn a_review_that_is_not_json_is_none() {
        let engine = Recorder {
            seen: Mutex::new(Vec::new()),
            reply: "I think it is making progress.".into(),
        };
        let cancel = CancellationToken::new();
        let review = review(&engine, "g", &a_plan(), &[], None, &cancel).await;
        assert_eq!(review, None);
    }
}
