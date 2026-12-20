//! Shared helpers ported from OpenCode. Each module names the TS source it
//! mirrors.

pub mod diff;
pub mod entities;
mod entities_data;
pub mod html;
pub mod html_markdown;
pub mod mime;
pub mod patch;
pub mod path;
pub mod permission;
pub mod search;
pub mod skill;
pub mod skill_file;
pub mod skill_instructions;
pub mod skill_scan;
pub mod subagent;
#[cfg(test)]
pub mod test_http;
pub mod text;
pub mod websearch_mcp;
pub mod websearch_providers;
pub mod websearch_service;
