//! 1:1 Rust ports of OpenCode's built-in tools.
//!
//! Reference checkout: `E:/opencode-reference` (commit 5bb442be, v2.6.3).
//! Nothing from that checkout is part of this repository; each module here is
//! a line-by-line port of one tool or one shared helper. How the ported tools
//! fit the registry is described in `docs/AGENT.md`.
#![allow(dead_code)]

pub mod cancel;
pub mod cd;
pub mod classify;
pub mod edit;
pub mod glob;
pub mod grep;
pub mod patch;
pub mod question;
pub mod read;
pub mod ripgrep;
pub mod shell;
pub mod skill;
pub mod subagent;
pub mod support;
pub mod todo;
pub mod wait;
pub mod webfetch;
pub mod websearch;
pub mod write;

use super::Tool;

/// The OpenCode tools ported so far, in port order.
pub fn tools() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(read::ReadTool),
        Box::new(write::WriteTool),
        Box::new(edit::EditTool),
        Box::new(glob::GlobTool),
        Box::new(grep::GrepTool),
        Box::new(patch::PatchTool),
        Box::new(todo::TodoTool),
        Box::new(shell::ShellTool),
        Box::new(webfetch::WebFetchTool),
        Box::new(websearch::WebSearchTool::new()),
        Box::new(skill::SkillTool::new()),
        Box::new(question::QuestionTool::new()),
        Box::new(subagent::SubagentTool::new()),
        Box::new(wait::WaitTool::new()),
        Box::new(cancel::CancelTool::new()),
        Box::new(cd::CdTool::new()),
        Box::new(classify::ClassifyTool::new()),
    ]
}
