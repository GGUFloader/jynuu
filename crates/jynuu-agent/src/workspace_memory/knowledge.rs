//! What the app believes about a workspace, and where each belief came from.
//!
//! A summary with no source is an opinion. Every item here names the files it
//! was read from, and the status says how it got here:
//!
//! - `Extracted` - taken from the file text during indexing;
//! - `Observed` - produced by a run, with the paths the run touched;
//! - `Verified` - checked against current content;
//! - `UserConfirmed` - the user said so;
//! - `Derived` - inferred from other items, never equal to evidence;
//! - `Stale` - a source changed since this was last true;
//! - `Invalidated` - a source is gone.
//!
//! `confidence` is separate on purpose: a derived item about a dependency can
//! be highly likely and still not be verified. Nothing in this file promotes
//! anything by itself - `WorkspaceMemory` decides, and only with evidence.

use super::now_ms;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KnowledgeType {
    /// The shape of the folder: files, modules, entry points.
    Structure,
    /// What the content means: purpose, concepts, terms.
    Semantic,
    /// What points at what: imports, references, generated outputs.
    Relationship,
    /// Patterns the project already follows.
    Convention,
    /// What an earlier task found, decided or confirmed.
    History,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KnowledgeStatus {
    Observed,
    Extracted,
    Verified,
    UserConfirmed,
    Derived,
    Stale,
    Invalidated,
}

impl KnowledgeStatus {
    /// True when the item may be shown as useful knowledge. `Stale` and
    /// `Invalidated` are history: they stay, and they say what they are.
    pub fn is_live(self) -> bool {
        !matches!(self, Self::Stale | Self::Invalidated)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Observed => "observed",
            Self::Extracted => "extracted",
            Self::Verified => "verified",
            Self::UserConfirmed => "user-confirmed",
            Self::Derived => "derived",
            Self::Stale => "stale",
            Self::Invalidated => "invalidated",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    /// Read from the file itself and still matching it.
    Measured,
    /// Read once, or inferred from something that was read.
    Inferred,
    /// The model's guess, or a pattern seen in one place.
    Assumed,
}

/// Where inside a file a piece of text sits. Every chunk and every source
/// reference carries one, so a finding can be checked without re-reading the
/// whole document.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Anchor {
    Whole,
    Lines { start: u32, end: u32 },
    /// A document section, by the heading it sits under.
    Section { heading: String },
    Page(u32),
    Slide(u32),
    Sheet { sheet: String, start_row: u32, end_row: u32 },
}

impl Anchor {
    pub fn label(&self) -> String {
        match self {
            Self::Whole => "whole file".to_string(),
            Self::Lines { start, end } => format!("lines {start}-{end}"),
            Self::Section { heading } => format!("section {heading}"),
            Self::Page(page) => format!("page {page}"),
            Self::Slide(slide) => format!("slide {slide}"),
            Self::Sheet { sheet, start_row, end_row } => {
                format!("{sheet}!rows {start_row}-{end_row}")
            }
        }
    }
}

/// The evidence for one item: a file and a place in it, plus the quoted text
/// when the item was derived from a passage. A quote is what makes `recheck`
/// possible - it is the only thing that can say "this is still true".
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceReference {
    /// Workspace-relative, forward slashes.
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor: Option<Anchor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quote: Option<String>,
}

impl SourceReference {
    pub fn file(path: impl Into<String>) -> Self {
        Self { path: path.into(), anchor: None, quote: None }
    }

    pub fn at(path: impl Into<String>, anchor: Anchor, quote: impl Into<String>) -> Self {
        Self { path: path.into(), anchor: Some(anchor), quote: Some(quote.into()) }
    }

    pub fn label(&self) -> String {
        match &self.anchor {
            Some(anchor) => format!("{} ({})", self.path, anchor.label()),
            None => self.path.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KnowledgeItem {
    pub id: String,
    pub workspace: String,
    pub content: String,
    pub knowledge_type: KnowledgeType,
    #[serde(default)]
    pub sources: Vec<SourceReference>,
    pub confidence: Confidence,
    pub status: KnowledgeStatus,
    pub created_at: i64,
    pub updated_at: i64,
}

fn stamp() -> i64 {
    now_ms() as i64
}

impl KnowledgeItem {
    /// A finding a run produced. `Observed` because the run saw it, not because
    /// it was re-checked afterwards.
    pub fn observed(
        workspace: &str,
        content: impl Into<String>,
        knowledge_type: KnowledgeType,
        sources: Vec<SourceReference>,
    ) -> Self {
        let mut item = Self {
            id: format!("k_{}", uuid::Uuid::new_v4().simple()),
            workspace: workspace.to_string(),
            content: content.into(),
            knowledge_type,
            sources,
            confidence: Confidence::Inferred,
            status: KnowledgeStatus::Observed,
            created_at: stamp(),
            updated_at: stamp(),
        };
        item.refresh_confidence();
        item
    }

    /// An inference. It keeps its evidence and is never `Verified`.
    ///
    /// Confidence is recomputed rather than asserted, so an inference with no
    /// sources is `Assumed` - the weakest thing this module can hold - and one
    /// with sources is `Inferred`. Setting it by hand is how an unsourced guess
    /// ends up looking like a measured finding.
    pub fn derived(
        workspace: &str,
        content: impl Into<String>,
        knowledge_type: KnowledgeType,
        sources: Vec<SourceReference>,
    ) -> Self {
        let mut item = Self::observed(workspace, content, knowledge_type, sources);
        item.id = format!("k_{}", uuid::Uuid::new_v4().simple());
        item.status = KnowledgeStatus::Derived;
        item.refresh_confidence();
        item
    }

    fn refresh_confidence(&mut self) {
        self.confidence = match (self.status, self.sources.is_empty()) {
            (KnowledgeStatus::Verified, false) | (KnowledgeStatus::UserConfirmed, false) => {
                Confidence::Measured
            }
            (KnowledgeStatus::Stale, _) | (KnowledgeStatus::Invalidated, _) => Confidence::Assumed,
            (_, false) => Confidence::Inferred,
            (_, true) => Confidence::Assumed,
        };
    }

    /// Promote to `Verified` only when there is something to verify against.
    /// A model's restatement is not a source, and this returns false for it.
    pub fn verify(&mut self, workspace_evidence: bool) -> bool {
        if self.sources.is_empty() && !workspace_evidence {
            return false;
        }
        self.status = KnowledgeStatus::Verified;
        self.updated_at = stamp();
        self.refresh_confidence();
        true
    }

    pub fn confirm(&mut self) {
        self.status = KnowledgeStatus::UserConfirmed;
        self.updated_at = stamp();
        self.refresh_confidence();
    }

    /// Mark the item as possibly out of date. The content is kept: a previous
    /// finding is history, and history is worth more with its timestamp than
    /// deleted.
    pub fn mark_stale(&mut self) {
        if self.status.is_live() {
            self.status = KnowledgeStatus::Stale;
            self.updated_at = stamp();
            self.refresh_confidence();
        }
    }

    pub fn invalidate(&mut self) {
        self.status = KnowledgeStatus::Invalidated;
        self.updated_at = stamp();
        self.refresh_confidence();
    }

    pub fn names(&self, path: &str) -> bool {
        self.sources.iter().any(|source| source.path == path)
    }

    /// One line for a prompt or a panel: what it says, and how sure the app is.
    pub fn summary_line(&self) -> String {
        let sources: Vec<String> = self.sources.iter().map(SourceReference::label).collect();
        if sources.is_empty() {
            format!("{} [{}]", self.content, self.status.as_str())
        } else {
            format!(
                "{} [{}; {}]",
                self.content,
                self.status.as_str(),
                sources.join(", ")
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unsourced_claim_cannot_be_promoted_to_verified() {
        let mut item = KnowledgeItem::derived(
            "ws",
            "The build uses a workspace crate layout.",
            KnowledgeType::Semantic,
            Vec::new(),
        );
        assert!(!item.verify(false), "a model's guess is not evidence");
        assert_eq!(item.status, KnowledgeStatus::Derived);
        assert_eq!(item.confidence, Confidence::Assumed);
    }

    #[test]
    fn an_item_with_a_source_verifies_and_says_measured() {
        let mut item = KnowledgeItem::observed(
            "ws",
            "Conversations are stored in SQLite.",
            KnowledgeType::Semantic,
            vec![SourceReference::at("crates/store/src/lib.rs", Anchor::Lines { start: 1, end: 10 }, "Connection::open")],
        );
        assert!(item.verify(false));
        assert_eq!(item.status, KnowledgeStatus::Verified);
        assert_eq!(item.confidence, Confidence::Measured);
        assert!(item.summary_line().contains("crates/store/src/lib.rs"));
    }

    #[test]
    fn a_stale_item_keeps_its_text_and_loses_its_confidence() {
        let mut item = KnowledgeItem::observed(
            "ws",
            "The schema has three tables.",
            KnowledgeType::Structure,
            vec![SourceReference::file("db/schema.sql")],
        );
        item.verify(false);
        item.mark_stale();
        assert_eq!(item.status, KnowledgeStatus::Stale);
        assert_eq!(item.confidence, Confidence::Assumed);
        assert_eq!(item.content, "The schema has three tables.");
        assert!(item.summary_line().contains("stale"));
    }

    #[test]
    fn an_anchor_names_a_place_a_reader_can_open() {
        assert_eq!(Anchor::Lines { start: 4, end: 9 }.label(), "lines 4-9");
        assert_eq!(Anchor::Page(3).label(), "page 3");
        assert_eq!(
            Anchor::Sheet { sheet: "Sales".into(), start_row: 2, end_row: 40 }.label(),
            "Sales!rows 2-40"
        );
    }
}
