//! Tools: sandboxed, approval-aware, and only the ones this build can honour.
//!
//! The Python registry ships 28 tools. This crate ships the 24 that are
//! implemented in Rust today. A tool that exists in the catalog but cannot run
//! is worse than an absent one: the planner will choose it and the turn will
//! fail late, so a name reaches the model only when there is code behind it.

pub mod code;
pub mod documents;
pub mod files;
pub mod folders;
pub mod office;
pub mod opencode;
pub mod organize;
pub(crate) mod replace;
pub mod sandbox;
pub mod shell;
pub mod testing;

use async_trait::async_trait;
use jynuu_core::config::ReasoningEffort;
use jynuu_llm::InferenceEngine;
use jynuu_protocol::{DiffPreview, DocumentRef};
use serde_json::Value;
use std::path::PathBuf;
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolCategory {
    Read,
    Write,
    Command,
    Document,
    Folder,
    Office,
}

impl ToolCategory {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Write => "write",
            Self::Command => "command",
            Self::Document => "document",
            Self::Folder => "folder",
            Self::Office => "office",
        }
    }

    /// The shipped rule: edits run, commands ask. A write is a change the user
    /// can see in the diff; a command reaches the shell.
    pub fn asks_by_default(self) -> bool {
        matches!(self, Self::Command)
    }
}

pub struct ToolContext {
    pub workspace: PathBuf,
    /// Documents the user named this turn. Reach is granted per file, by the
    /// user's words, and never persisted.
    pub handed_over: Vec<PathBuf>,
    /// The document open in the reading pane. "This document" has a referent
    /// only while something is open, and only for this run.
    pub focused_document: Option<PathBuf>,
    /// A registry without a model is not broken, just honest: `find_file`
    /// refuses rather than degrading into the word matching it exists to
    /// improve on.
    pub model: Option<Arc<dyn InferenceEngine>>,
    /// The thinking level this turn was given. A tool that calls the model
    /// itself follows the user's choice rather than quietly thinking at the
    /// default.
    pub reasoning_effort: ReasoningEffort,
    /// Background commands started or moved to the background. Shared across
    /// turns so a command outlives the call that started it and a later turn
    /// can wait for or cancel it.
    pub background: Arc<crate::background::BackgroundCommands>,
    /// The conversation this turn belongs to, so `wait` and `cancel` only see
    /// the jobs it started.
    pub session_id: Option<String>,
    pub cancel: CancellationToken,
    /// The turn's event transport, when the tool is running inside a turn.
    /// Long multi-stage tools use it to stream their steps live so a single
    /// tool call does not leave the window silent for minutes. `None` in unit
    /// tests and standalone tool calls.
    pub transport: Option<Arc<crate::transport::Transport>>,
}

/// The line range one `read` call actually returned, so the loop's read
/// ledger records what the model saw rather than what it asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadRange {
    pub first: u64,
    pub last: u64,
    pub total: u64,
}

#[derive(Debug, Clone, Default)]
pub struct ToolOutput {
    pub summary: String,
    pub content: String,
    pub document: Option<DocumentRef>,
    pub changed: Option<ChangedFile>,
    /// The producer's untruncated stream when `content` was clipped for
    /// display and storage. The agent captures this before the plan cut so the
    /// part past the clip stays recoverable through an artifact handle.
    pub full: Option<String>,
    /// The page of lines a `read` call returned, if it was a read.
    pub read_range: Option<ReadRange>,
}

impl ToolOutput {
    pub fn text(summary: impl Into<String>, content: impl Into<String>) -> Self {
        Self { summary: summary.into(), content: content.into(), ..Self::default() }
    }

    /// The same output with its untruncated stream beside the clipped body.
    pub fn with_full(mut self, full: Option<String>) -> Self {
        self.full = full;
        self
    }

    pub fn with_read_range(mut self, first: u64, last: u64, total: u64) -> Self {
        self.read_range = Some(ReadRange { first, last, total });
        self
    }
}

#[derive(Debug, Clone)]
pub struct ChangedFile {
    pub path: String,
    pub added: usize,
    pub removed: usize,
    pub diff: String,
}

#[derive(Debug, thiserror::Error)]
pub enum ToolError {
    #[error("{0}")]
    Message(String),
    #[error("denied by the user")]
    Denied,
    #[error("cancelled")]
    Cancelled,
}

pub type ToolResult = std::result::Result<ToolOutput, ToolError>;

#[async_trait]
pub trait Tool: Send + Sync {
    fn name(&self) -> &'static str;
    fn description(&self) -> &'static str;
    fn schema(&self) -> Value;
    fn category(&self) -> ToolCategory;

    /// The parameter whose value is a body too large to plan, when the tool has
    /// one.
    ///
    /// A plan is capped at `MAX_TOKENS_PLAN`, so a step cannot carry a
    /// stylesheet inside its JSON. A tool that names a drafted parameter may be
    /// planned without it - the planner writes the path and the intent, and the
    /// agent writes the body when the step runs, with the user's own words and
    /// the evidence so far in hand. The executor still requires the parameter;
    /// this only says *who* fills it in.
    fn drafted_parameter(&self) -> Option<&'static str> {
        None
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        self.category().asks_by_default()
    }

    /// The diff an approval card would show. The workspace root is a parameter,
    /// not something the tool looks up, because a preview that reads the path
    /// straight from the model is a way to read outside the workspace.
    fn approval_preview(&self, _root: &std::path::Path, _args: &Value) -> Option<DiffPreview> {
        None
    }

    /// Runs before the approval card when a call needs approval, so the card
    /// can show the real effect of a call whose plan takes work to build (a
    /// bulk organize inspects and names every file first). Must not modify the
    /// workspace; `execute` runs only after the user allows the call. The
    /// default is the synchronous preview every other tool already builds.
    async fn prepare(&self, ctx: &ToolContext, args: &Value) -> Option<DiffPreview> {
        self.approval_preview(&ctx.workspace, args)
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult;
}

pub fn arg_str(args: &Value, key: &str) -> Option<String> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .filter(|value| !value.trim().is_empty())
}

pub fn arg_string(args: &Value, key: &str, default: &str) -> String {
    arg_str(args, key).unwrap_or_else(|| default.to_string())
}

pub fn arg_bool(args: &Value, key: &str) -> bool {
    args.get(key).and_then(Value::as_bool).unwrap_or(false)
}

pub fn arg_usize(args: &Value, key: &str, default: usize) -> usize {
    args.get(key)
        .and_then(Value::as_u64)
        .map(|value| value as usize)
        .unwrap_or(default)
}

/// A required string argument, with a message that names the tool.
pub fn required(args: &Value, key: &str, tool: &str) -> std::result::Result<String, ToolError> {
    arg_str(args, key).ok_or_else(|| {
        ToolError::Message(format!("{tool} requires a non-empty `{key}` argument"))
    })
}

/// Compute a unified diff for a write or an edit. This is what the approval
/// card shows, and what an unattended write reports afterwards.
pub fn diff_of(path: &str, before: &str, after: &str) -> Option<DiffPreview> {
    if before == after {
        return None;
    }
    let diff = similar::TextDiff::from_lines(before, after);
    let mut added = 0;
    let mut removed = 0;
    for change in diff.iter_all_changes() {
        match change.tag() {
            similar::ChangeTag::Insert => added += 1,
            similar::ChangeTag::Delete => removed += 1,
            similar::ChangeTag::Equal => {}
        }
    }
    Some(DiffPreview {
        path: path.to_string(),
        diff: diff
            .unified_diff()
            .header(&format!("a/{path}"), &format!("b/{path}"))
            .to_string(),
        added,
        removed,
        rows: Vec::new(),
    })
}
