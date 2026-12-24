//! The agent: a plan-driven state machine, a sandboxed tool registry, and the
//! event channels the UI reads.
//!
//! The shape is the Python app's, minus LangGraph:
//!
//! ```text
//! START -> planner -> (agent <-> tools) -> END
//! ```
//!
//! The planner is the only gate to tool execution. The answer always comes
//! from the plan's answer step. A re-plan is a bounded rescue for evidence that
//! provably cannot answer the request, not a reactive loop.

pub mod acceptance;
pub mod action;
pub mod agent;
pub mod background;
pub mod benchmark;
pub mod bindings;
pub mod branch;
pub mod context;
pub mod contract;
pub mod fanout;
pub mod loopguard;
pub mod meter;
pub mod orchestrator;
pub mod planner;
pub mod progress;
pub mod registry;
pub mod replan;
pub mod rollback;
pub mod report;
pub mod run_state;
pub mod task;
pub mod verification;
pub mod tools;
pub mod transport;
pub mod turn;
pub mod warm;
pub mod workspace_memory;

use async_trait::async_trait;
use jynuu_protocol::DiffPreview;
use serde_json::Value;

/// The wording a switched-off tool produces. The re-plan loop classifies a
/// step by this marker rather than by spelling the words again: reading the
/// literal text is how a capability gap once got misclassified as a planning
/// mistake, because improving the message silently changed the policy.
pub const UNAVAILABLE_TOOL_MARKER: &str = "Unknown tool";

/// A request for the user's permission to run one call.
#[derive(Debug, Clone)]
pub struct ApprovalRequest {
    pub id: String,
    pub call_id: String,
    pub tool: String,
    pub args: Value,
    /// The diff the call would apply, when it is a write.
    pub preview: Option<DiffPreview>,
    pub description: Option<String>,
}

/// What the user answered on the approval card: allow or deny, plus any
/// per-row edits made on an editable preview (renames, skipped rows).
#[derive(Debug, Clone, Default)]
pub struct ApprovalReply {
    pub allowed: bool,
    pub edits: Vec<jynuu_protocol::RowEdit>,
}

/// The gate. The WebSocket implementation sends a card and waits for the
/// answer; an unattended run gets `DenyAll`, because a command must fail
/// closed rather than run because nobody was asked.
#[async_trait]
pub trait ApprovalGate: Send + Sync {
    async fn request(&self, request: ApprovalRequest) -> bool;

    /// Approval with the edits from an editable preview. Gates that only have
    /// yes/no answer through `request`.
    async fn request_with(&self, request: ApprovalRequest) -> ApprovalReply {
        let allowed = self.request(request).await;
        ApprovalReply { allowed, edits: Vec::new() }
    }
}

pub use agent::{class_for, Agent, AgentRun, RunResult};
pub use background::{
    BackgroundCommands, BackgroundFinished, BackgroundJob, BackgroundStatus,
};
pub use orchestrator::{describe_call, Orchestrator, StepOutcome};
pub use registry::{
    AllowAll, DenyAll, ToolRegistry, DEFAULT_ACTIVE_TOOLS, ON_BY_DEFAULT_TOOLS,
    TOOLS_CONFIG_FILE, TOOLS_DEFAULTS_VERSION, UNPORTED_TOOLS,
};
pub use transport::{
    BoundaryFuture, BoundaryHook, CollectingSink, EventSink, SharedSink, Transport,
};
pub use warm::{prefix_for, read_into_cache, Prefix};

/// The newest conversation that fits one call.
///
/// Every turn replays the session into the planner and into the answer, so
/// history without a bound grows the prompt, the prefill the user waits
/// through, and the context the engine has to hold. Messages are taken newest
/// first; the newest is kept even when it alone is over budget, because it is
/// the question the turn is about.
///
/// The budget is a parameter rather than the constant it used to read, because
/// the budget exists to keep one call inside the context and the context is a
/// property of the model: a 7B given a 35B's history does not answer better, it
/// answers from a truncated prompt. `ModelTier::history_chars` is where the
/// number comes from.
pub fn history_within_budget(
    messages: Vec<jynuu_llm::ChatMessage>,
    budget: usize,
) -> Vec<jynuu_llm::ChatMessage> {
    // The first user request carries the original constraints. When it is
    // small enough to fit beside the newest exchange, it is pinned through the
    // cut so a long session does not silently forget what it was asked to do.
    // A first request larger than its share falls back to the newest-first cut
    // rather than squeezing out the latest exchange.
    let pinned: Option<(usize, jynuu_llm::ChatMessage)> = messages
        .iter()
        .enumerate()
        .find(|(index, message)| *index + 1 < messages.len() && message.role == "user")
        .filter(|(_, message)| {
            message.content.chars().count() <= budget / jynuu_core::config::HISTORY_PINNED_SHARE
        })
        .filter(|(_, message)| {
            let newest = messages
                .last()
                .map(|last| last.content.chars().count())
                .unwrap_or(0);
            message.content.chars().count() + newest <= budget
        })
        .map(|(index, message)| (index, message.clone()));
    let mut used = pinned
        .as_ref()
        .map(|(_, message)| message.content.chars().count())
        .unwrap_or(0);
    let mut kept: Vec<(usize, jynuu_llm::ChatMessage)> = Vec::new();
    for (index, mut message) in messages.into_iter().enumerate().rev() {
        if pinned
            .as_ref()
            .is_some_and(|(pinned_index, _)| *pinned_index == index)
        {
            continue;
        }
        let size = message.content.chars().count();
        if used + size <= budget {
            used += size;
            kept.push((index, message));
            continue;
        }
        if kept.is_empty() && pinned.is_none() {
            message.content = jynuu_core::json::clip(&message.content, budget);
            kept.push((index, message));
        }
        break;
    }
    if let Some((index, message)) = pinned {
        kept.push((index, message));
    }
    kept.sort_by_key(|(index, _)| *index);
    kept.into_iter().map(|(_, message)| message).collect()
}

/// The documents a user named in a message, so reach can be granted for this
/// turn only.
///
/// The rule is the Python app's: the permission comes from the user's words,
/// not from the model's request, so a path the model invents (or reads out of a
/// file it was allowed to read) is not reachable.
pub fn named_in_text(message: &str, workspace: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut found = Vec::new();
    let lower = message.to_ascii_lowercase();
    let tokens: Vec<&str> = message
        .split(|ch: char| {
            ch.is_whitespace() || matches!(ch, '"' | '\'' | '(' | ')' | ',' | ';' | '`')
        })
        .filter(|token| !token.is_empty())
        .collect();
    for token in tokens {
        let cleaned = token.trim_matches(|ch: char| ch == '.' || ch == ':' || ch == '!');
        let candidate = std::path::Path::new(cleaned);
        let extension = candidate
            .extension()
            .map(|ext| ext.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default();
        if extension.is_empty() {
            continue;
        }
        let interesting = matches!(
            extension.as_str(),
            "pdf" | "docx" | "doc" | "pptx" | "ppt" | "xlsx" | "xls" | "csv" | "epub" | "odt"
                | "ods"
        );
        if !interesting {
            continue;
        }
        let path = if candidate.is_absolute() {
            candidate.to_path_buf()
        } else {
            workspace.join(candidate)
        };
        if path.is_file() && !found.contains(&path) {
            found.push(path);
            continue;
        }
        // The user may have typed only the file's name. Match it against the
        // workspace's files by name, and only by name.
        if let Some(name) = candidate.file_name() {
            let name_lower = name.to_string_lossy().to_ascii_lowercase();
            for entry in walkdir::WalkDir::new(workspace)
                .max_depth(6)
                .into_iter()
                .filter_map(|entry| entry.ok())
            {
                if !entry.file_type().is_file() {
                    continue;
                }
                let file_name = entry.file_name().to_string_lossy().to_ascii_lowercase();
                if file_name == name_lower && !found.contains(&entry.path().to_path_buf()) {
                    found.push(entry.path().to_path_buf());
                    break;
                }
            }
        }
    }
    // A path the user typed with a slash, even without an extension.
    for token in lower.split_whitespace() {
        if token.contains('/') || token.contains('\\') {
            let candidate = workspace.join(token);
            if candidate.is_file() && !found.contains(&candidate) {
                found.push(candidate);
            }
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_named_document_is_reachable_and_a_sibling_is_not() {
        let root = std::env::temp_dir().join(format!("jynuu-named-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("report.pdf"), b"x").unwrap();
        std::fs::write(root.join("secret.pdf"), b"x").unwrap();
        let named = named_in_text("summarise report.pdf for me", &root);
        assert_eq!(named.len(), 1);
        assert!(named[0].ends_with("report.pdf"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn history_is_cut_to_its_budget_newest_first() {
        let budget = jynuu_core::config::HISTORY_BUDGET_CHARS;
        let size = budget * 3 / 5;
        let old = jynuu_llm::ChatMessage::user("o".repeat(size));
        let recent = jynuu_llm::ChatMessage::assistant("r".repeat(size));
        let kept = history_within_budget(vec![old, recent], budget);
        assert_eq!(kept.len(), 1, "two messages at 60% each cannot both be replayed");
        assert_eq!(kept[0].role, "assistant");
    }

    /// A long session keeps the request it started with when that request is
    /// small enough to fit beside the newest exchange.
    #[test]
    fn the_first_request_is_pinned_through_the_history_cut() {
        let budget = 1_000;
        let first = jynuu_llm::ChatMessage::user("Keep the original constraint: no new dependencies.");
        let old = jynuu_llm::ChatMessage::assistant("o".repeat(4_000));
        let recent = jynuu_llm::ChatMessage::assistant("r".repeat(500));
        let kept = history_within_budget(vec![first.clone(), old, recent], budget);
        assert_eq!(kept.len(), 2, "the middle chatter is cut, the request stays");
        assert_eq!(kept[0].content, first.content);
        assert!(kept[1].content.starts_with('r'), "the newest exchange is still kept");
    }

    /// A smaller model replays less, because its context is smaller. The cut is
    /// the same rule with a different number, not a second implementation.
    #[test]
    fn a_smaller_model_replays_less_history() {
        let budget = jynuu_core::ModelTier::Small.history_chars();
        assert!(budget < jynuu_core::config::HISTORY_BUDGET_CHARS);
        let message = jynuu_llm::ChatMessage::user("x".repeat(budget + 100));
        let kept = history_within_budget(vec![message], budget);
        assert_eq!(kept.len(), 1, "the newest message is kept even when over budget");
        assert!(
            kept[0].content.chars().count() <= budget + 32,
            "and clipped to the model's budget, not the default one"
        );
    }

    #[test]
    fn an_oversized_newest_message_is_clipped_not_dropped() {
        let budget = jynuu_core::config::HISTORY_BUDGET_CHARS;
        let huge = jynuu_llm::ChatMessage::user("q".repeat(budget * 2));
        let kept = history_within_budget(vec![huge], budget);
        assert_eq!(kept.len(), 1);
        assert!(kept[0].content.contains("[truncated]"));
        assert!(kept[0].content.chars().count() < budget + 32);
    }

    #[test]
    fn a_message_with_no_document_grants_nothing() {
        let root = std::env::temp_dir().join(format!("jynuu-none-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&root);
        assert!(named_in_text("what is in the folder", &root).is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }
}
