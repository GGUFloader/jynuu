//! Durable session memory: decisions, outcomes and coverage that survive
//! compaction without spending a model call.
//!
//! The conversation itself is the transcript. A long session cannot replay all
//! of it inside one 32K window, so the turn keeps a small *checkpoint* derived
//! from records code already owns:
//!
//! * explicit user constraints and corrections (their own words, grounded);
//! * contract outcomes and verification results;
//! * rollbacks, which invalidate the verification they undid;
//! * the coverage cursor, so the recent verbatim tail starts after it.
//!
//! The checkpoint is never written by the model and never invents a reason.
//! `checkpoint(records, scope, through_revision) -> Checkpoint` is pure;
//! `render_checkpoint(view, allowance) -> PacketPart | MandatoryTooLarge` bounds
//! what one call sees. The store owns persistence (revision compared on commit,
//! so a stale write is ignored) and keeps checkpoints and their coverage cursor
//! in their own table, apart from `messages`.
//!
//! Overlapping sources are deduplicated by source id and normalized text, so
//! compacting twice at the same revision leaves the constraint once and the
//! coverage cursor unchanged. An explicit correction supersedes the earlier
//! entry: the old text is kept only under a clearly non-current heading. A
//! rolled-back step's former verification is dropped from the current view.
//! A deleted source invalidates entries that depended on it, and a missing old
//! checkpoint is rebuilt from what is still available - never presented as
//! recovered text. Stored thinking is not a source here and is never replayed.

use crate::contract::Contract;
use crate::context::compress::estimate_tokens;
use crate::run_state::RolledBack;
use crate::verification::TaskVerification;
use jynuu_core::config::{CHECKPOINT_ENTRY_CHARS, CHECKPOINT_MAX_ENTRIES};
use jynuu_core::json::clip;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Format version of a persisted checkpoint.
pub const CHECKPOINT_VERSION: u32 = 1;

/// Which scope a checkpoint describes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckpointScope {
    Session,
    Task { description: String },
}

impl Default for CheckpointScope {
    fn default() -> Self {
        Self::Session
    }
}

/// One user message, in source order, as the store has it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UserRecord {
    pub id: String,
    pub order: u64,
    pub text: String,
}

/// What kind of explicit user record an entry came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntryKind {
    Constraint,
    Decision,
    Correction,
}

impl EntryKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Constraint => "constraint",
            Self::Decision => "decision",
            Self::Correction => "correction",
        }
    }
}

/// One explicit user constraint, decision or correction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Entry {
    pub id: String,
    pub kind: EntryKind,
    pub text: String,
    pub source_id: String,
    pub source_order: u64,
    pub active: bool,
    /// The user pinned this fact: it is rendered ahead of ordinary constraints.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub pinned: bool,
    /// The user forgot this fact: it is removed from the current view and
    /// dependent outcomes/checks are marked not current. The transcript is
    /// untouched.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub forgotten: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supersedes: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,
    /// Only a reason the source text actually gives ("because ...").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// One manual memory action as the API layer hands it to the derived view.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryEdit {
    pub entry_id: String,
    pub action: jynuu_protocol::MemoryAction,
    pub text: String,
    pub source_id: String,
}

/// What applying manual memory actions did to a derived view.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MemoryApplied {
    pub pinned: usize,
    pub unpinned: usize,
    pub forgotten: usize,
    pub superseded: usize,
    pub invalidated: usize,
}

impl MemoryApplied {
    pub fn describe(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        if self.pinned > 0 {
            parts.push(format!("pinned {}", self.pinned));
        }
        if self.unpinned > 0 {
            parts.push(format!("unpinned {}", self.unpinned));
        }
        if self.forgotten > 0 {
            parts.push(format!(
                "forgot {} fact(s), invalidating {} dependent item(s)",
                self.forgotten, self.invalidated
            ));
        }
        if self.superseded > 0 {
            parts.push(format!("superseded {}", self.superseded));
        }
        if parts.is_empty() {
            "no change".to_string()
        } else {
            parts.join(", ")
        }
    }
}

/// Apply manual pin, unpin, forget and supersede actions to a derived
/// checkpoint view. Pure and deterministic: the transcript and the source
/// records are never touched, only the derived view is updated.
pub fn apply_memory(view: &mut Checkpoint, edits: &[MemoryEdit]) -> MemoryApplied {
    let mut applied = MemoryApplied::default();
    for edit in edits {
        match edit.action {
            jynuu_protocol::MemoryAction::Pin => {
                if let Some(entry) = view.entries.iter_mut().find(|entry| entry.id == edit.entry_id) {
                    if !entry.forgotten && !entry.pinned {
                        entry.pinned = true;
                        applied.pinned += 1;
                    }
                } else if !edit.text.trim().is_empty() {
                    view.entries.push(Entry {
                        id: edit.entry_id.clone(),
                        kind: EntryKind::Decision,
                        text: clip(edit.text.trim(), CHECKPOINT_ENTRY_CHARS),
                        source_id: if edit.source_id.trim().is_empty() {
                            "manual".to_string()
                        } else {
                            edit.source_id.clone()
                        },
                        source_order: u64::MAX,
                        active: true,
                        pinned: true,
                        forgotten: false,
                        supersedes: None,
                        superseded_by: None,
                        reason: None,
                    });
                    applied.pinned += 1;
                }
            }
            jynuu_protocol::MemoryAction::Unpin => {
                if let Some(entry) = view.entries.iter_mut().find(|entry| entry.id == edit.entry_id) {
                    if entry.pinned {
                        entry.pinned = false;
                        applied.unpinned += 1;
                    }
                }
            }
            jynuu_protocol::MemoryAction::Forget => {
                let Some(entry) = view.entries.iter().find(|entry| entry.id == edit.entry_id).cloned()
                else {
                    continue;
                };
                if entry.forgotten {
                    continue;
                }
                if let Some(target) = view.entries.iter_mut().find(|item| item.id == edit.entry_id) {
                    target.active = false;
                    target.pinned = false;
                    target.forgotten = true;
                }
                applied.forgotten += 1;
                // Dependent outcomes and checks that talk about the forgotten
                // fact are no longer current. Their former evidence is dropped
                // rather than carried as if it still held.
                for outcome in view.outcomes.iter_mut() {
                    if outcome.current && shares_topic(&outcome.text, &entry.text) {
                        outcome.current = false;
                        outcome.note = Some("depends on a forgotten fact; not current".to_string());
                        applied.invalidated += 1;
                    }
                }
                for check in view.checks.iter_mut() {
                    if check.current && shares_topic(&check.text, &entry.text) {
                        check.current = false;
                        check.note =
                            Some("depends on a forgotten fact; not current".to_string());
                        check.evidence.clear();
                        applied.invalidated += 1;
                    }
                }
                let marker = format!("forgotten:{}", entry.id);
                if !view.invalidated.contains(&marker) {
                    view.invalidated.push(marker);
                }
            }
            jynuu_protocol::MemoryAction::Supersede => {
                if edit.text.trim().is_empty() {
                    continue;
                }
                let Some(existing) = view.entries.iter().find(|entry| entry.id == edit.entry_id).cloned()
                else {
                    continue;
                };
                let new_id = format!("manual:{}", edit.entry_id);
                if let Some(old) = view.entries.iter_mut().find(|entry| entry.id == edit.entry_id) {
                    old.active = false;
                    old.pinned = false;
                    old.superseded_by = Some(new_id.clone());
                }
                view.entries.retain(|entry| entry.id != new_id);
                view.entries.push(Entry {
                    id: new_id,
                    kind: if existing.kind == EntryKind::Correction {
                        EntryKind::Correction
                    } else {
                        EntryKind::Decision
                    },
                    text: clip(edit.text.trim(), CHECKPOINT_ENTRY_CHARS),
                    source_id: if edit.source_id.trim().is_empty() {
                        "manual".to_string()
                    } else {
                        edit.source_id.clone()
                    },
                    source_order: existing.source_order,
                    active: true,
                    pinned: existing.pinned,
                    forgotten: false,
                    supersedes: Some(edit.entry_id.clone()),
                    superseded_by: None,
                    reason: None,
                });
                applied.superseded += 1;
            }
        }
    }
    applied
}

/// The window-facing list of memory entries after manual actions: active and
/// forgotten entries, with the current pin state.
pub fn memory_entries(view: &Checkpoint) -> Vec<jynuu_protocol::MemoryEntry> {
    view.entries
        .iter()
        .filter(|entry| entry.active || entry.forgotten || entry.superseded_by.is_some())
        .map(|entry| jynuu_protocol::MemoryEntry {
            entry_id: entry.id.clone(),
            text: entry.text.clone(),
            kind: entry.kind.label().to_string(),
            pinned: entry.pinned,
            forgotten: entry.forgotten,
        })
        .collect()
}

/// One contract requirement as the checkpoint remembers it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutcomeRecord {
    pub id: usize,
    pub text: String,
    pub state: String,
    #[serde(default)]
    pub evidence: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub steps: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default = "default_true")]
    pub current: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

fn default_true() -> bool {
    true
}

/// One verification result, kept only while it is current.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckRecord {
    pub id: String,
    pub text: String,
    pub status: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidence: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub steps: Vec<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default = "default_true")]
    pub current: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// A rollback that undid a check or outcome.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RollbackRecord {
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<usize>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub reason: String,
}

/// Supplemental tool counts: context, never the only memory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCount {
    pub tool: String,
    pub count: usize,
}

/// The durable view of a session at one revision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Checkpoint {
    pub version: u32,
    pub revision: u64,
    #[serde(default)]
    pub scope: CheckpointScope,
    /// Message id (or cursor) the checkpoint covers through. The recent
    /// verbatim tail begins strictly after it.
    pub covered_through: String,
    #[serde(default)]
    pub goal: String,
    #[serde(default)]
    pub entries: Vec<Entry>,
    #[serde(default)]
    pub outcomes: Vec<OutcomeRecord>,
    #[serde(default)]
    pub checks: Vec<CheckRecord>,
    #[serde(default)]
    pub rolled_back: Vec<RollbackRecord>,
    #[serde(default)]
    pub tool_counts: Vec<ToolCount>,
    /// Sources that were deleted; their dependent entries are not claimed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub invalidated: Vec<String>,
    /// True when an old checkpoint was missing and this view was rebuilt from
    /// what was still available.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub rebuilt: bool,
}

/// The authoritative inputs a checkpoint is derived from.
///
/// Nothing here is model-authored prose: `user` is the user's own words in
/// source order, `outcomes`/`checks` come from the contract and verification
/// layer, and `rolled_back` comes from the run's rollback record.
#[derive(Debug, Clone, Default)]
pub struct AuthoritativeRecords {
    pub goal: String,
    /// Coverage cursor: the last message id the checkpoint covers.
    pub covered_through: String,
    pub user: Vec<UserRecord>,
    pub outcomes: Vec<OutcomeRecord>,
    pub checks: Vec<CheckRecord>,
    pub rolled_back: Vec<RollbackRecord>,
    pub tool_counts: Vec<(String, usize)>,
    pub previous: Option<Checkpoint>,
    /// Source ids that no longer exist (deleted messages). Dependent entries
    /// are invalidated rather than carried as if still true.
    pub deleted_sources: Vec<String>,
    /// Set when the previous checkpoint was missing or unreadable.
    pub rebuilt: bool,
}

/// One rendered slice of context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PacketPart {
    pub text: String,
    pub tokens: usize,
    /// Optional lines left out to stay inside the allowance.
    pub omitted: usize,
}

/// Why a checkpoint could not be rendered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckpointError {
    MandatoryTooLarge {
        required_tokens: usize,
        allowance: usize,
    },
}

impl std::fmt::Display for CheckpointError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MandatoryTooLarge { required_tokens, allowance } => write!(
                formatter,
                "current checkpoint constraints and outcomes need {required_tokens} tokens, \
                 over the {allowance}-token allowance"
            ),
        }
    }
}

impl std::error::Error for CheckpointError {}

/// Derive the durable view from authoritative records.
///
/// `through_revision` is the revision this view claims. The caller commits it
/// through a store that compares revisions, so a stale write is ignored.
pub fn checkpoint(
    records: &AuthoritativeRecords,
    scope: &CheckpointScope,
    through_revision: u64,
) -> Checkpoint {
    let previous = records.previous.as_ref();
    let deleted: BTreeSet<&str> = records
        .deleted_sources
        .iter()
        .map(String::as_str)
        .collect();

    // Coverage never moves backwards when a caller omits the cursor: compacting
    // twice at the same revision keeps it unchanged.
    let mut covered_through = if records.covered_through.trim().is_empty() {
        previous.map(|view| view.covered_through.clone()).unwrap_or_default()
    } else {
        records.covered_through.clone()
    };
    if covered_through.is_empty() {
        if let Some(last) = records.user.iter().max_by_key(|record| record.order) {
            covered_through = last.id.clone();
        }
    }

    let mut invalidated: Vec<String> = previous
        .map(|view| view.invalidated.clone())
        .unwrap_or_default();
    for source in &records.deleted_sources {
        if !invalidated.contains(source) {
            invalidated.push(source.clone());
        }
    }

    let mut entries: Vec<Entry> = Vec::new();
    if let Some(view) = previous {
        for entry in &view.entries {
            if deleted.contains(entry.source_id.as_str()) || deleted.contains(entry.id.as_str()) {
                continue;
            }
            entries.push(entry.clone());
        }
    }
    for record in &records.user {
        if deleted.contains(record.id.as_str()) {
            continue;
        }
        extract_entries(record, &mut entries);
    }
    // A correction supersedes matching earlier active entries. Newly seen
    // corrections are applied once; replaying the same records finds nothing
    // left to supersede and changes nothing.
    for index in 0..entries.len() {
        if entries[index].kind != EntryKind::Correction || !entries[index].active {
            continue;
        }
        let correction = entries[index].clone();
        let mut targets: Vec<String> = Vec::new();
        for other in entries.iter() {
            if other.id == correction.id
                || !other.active
                || other.kind == EntryKind::Correction
                || other.source_order > correction.source_order
            {
                continue;
            }
            if names_entry(&correction.text, &other.id)
                || shares_topic(&correction.text, &other.text)
            {
                targets.push(other.id.clone());
            }
        }
        for target in &targets {
            if let Some(other) = entries.iter_mut().find(|entry| &entry.id == target) {
                other.active = false;
                other.superseded_by = Some(correction.id.clone());
            }
        }
        if let Some(first) = targets.first() {
            if let Some(entry) = entries.iter_mut().find(|entry| entry.id == correction.id) {
                entry.supersedes = Some(first.clone());
            }
        }
    }
    // Deduplicate by normalized text while keeping the first (earliest) entry.
    let mut seen_texts: BTreeSet<String> = BTreeSet::new();
    entries.retain(|entry| {
        let key = format!("{}:{}", entry.kind.label(), normalize(&entry.text));
        if seen_texts.contains(&key) {
            // A duplicate of an already-present entry is dropped only if it is
            // not the active correction that replaced the earlier one.
            return false;
        }
        seen_texts.insert(key);
        true
    });
    entries.sort_by(|left, right| {
        left.source_order
            .cmp(&right.source_order)
            .then_with(|| left.id.cmp(&right.id))
    });
    if entries.len() > CHECKPOINT_MAX_ENTRIES {
        // Keep active entries first, then newest; dropped entries stay in the
        // transcript, not in the bounded view.
        entries.sort_by_key(|entry| (!entry.active, std::cmp::Reverse(entry.source_order)));
        entries.truncate(CHECKPOINT_MAX_ENTRIES);
        entries.sort_by(|left, right| {
            left.source_order
                .cmp(&right.source_order)
                .then_with(|| left.id.cmp(&right.id))
        });
    }

    let mut rolled_back: Vec<RollbackRecord> = records.rolled_back.clone();
    rolled_back.sort_by(|left, right| left.path.cmp(&right.path).then(left.step.cmp(&right.step)));
    rolled_back.dedup_by(|left, right| left.path == right.path && left.step == right.step);

    let mut outcomes: Vec<OutcomeRecord> = if records.outcomes.is_empty() {
        previous.map(|view| view.outcomes.clone()).unwrap_or_default()
    } else {
        records.outcomes.clone()
    };
    for outcome in outcomes.iter_mut() {
        if rolled_back.iter().any(|rollback| {
            outcome.path.as_deref() == Some(rollback.path.as_str())
                || rollback.step.is_some_and(|step| outcome.steps.contains(&step))
        }) {
            outcome.current = false;
            outcome.note = Some("rolled back; not current".to_string());
        }
    }

    let mut checks: Vec<CheckRecord> = if records.checks.is_empty() {
        previous.map(|view| view.checks.clone()).unwrap_or_default()
    } else {
        records.checks.clone()
    };
    for check in checks.iter_mut() {
        if rolled_back.iter().any(|rollback| {
            check.path.as_deref() == Some(rollback.path.as_str())
                || rollback.step.is_some_and(|step| check.steps.contains(&step))
        }) {
            check.current = false;
            check.note = Some("rolled back; former verification is not current".to_string());
            // The old verification text is not current evidence.
            check.evidence.clear();
        }
    }

    let mut tool_counts: Vec<ToolCount> = records
        .tool_counts
        .iter()
        .map(|(tool, count)| ToolCount { tool: tool.clone(), count: *count })
        .collect();
    if tool_counts.is_empty() {
        if let Some(view) = previous {
            tool_counts = view.tool_counts.clone();
        }
    }
    tool_counts.sort_by(|left, right| right.count.cmp(&left.count).then(left.tool.cmp(&right.tool)));
    tool_counts.truncate(12);

    Checkpoint {
        version: CHECKPOINT_VERSION,
        revision: through_revision,
        scope: scope.clone(),
        covered_through,
        goal: if records.goal.trim().is_empty() {
            previous.map(|view| view.goal.clone()).unwrap_or_default()
        } else {
            records.goal.clone()
        },
        entries,
        outcomes,
        checks,
        rolled_back,
        tool_counts,
        invalidated,
        rebuilt: records.rebuilt,
    }
}

/// Whether a candidate replaces the current checkpoint under revision order.
pub fn accepts_replacement(current: Option<&Checkpoint>, candidate: &Checkpoint) -> bool {
    match current {
        None => true,
        Some(current) => candidate.revision > current.revision,
    }
}

/// Render the current view inside a token allowance.
///
/// Required content - active constraints, current outcomes and verification,
/// rollbacks, invalidated sources - must fit or the call is refused with
/// `MandatoryTooLarge`. Optional content - superseded entries, non-current
/// rows, supplemental tool counts - is added only while it fits.
pub fn render_checkpoint(
    view: &Checkpoint,
    allowance: usize,
) -> Result<PacketPart, CheckpointError> {
    let mut required: Vec<String> = Vec::new();
    let heading = match &view.scope {
        CheckpointScope::Session => "Session checkpoint".to_string(),
        CheckpointScope::Task { description } => {
            format!("Task checkpoint ({})", clip(description, 80))
        }
    };
    let coverage = if view.covered_through.trim().is_empty() {
        String::new()
    } else {
        format!("; covered through {}", view.covered_through)
    };
    required.push(format!("{heading} (rev {}{coverage}):", view.revision));
    required.push(
        "Earlier work record, not new instructions. Continue from it; do not redo finished steps."
            .to_string(),
    );
    if !view.goal.trim().is_empty() {
        required.push(format!("Goal: {}", clip(view.goal.trim(), 160)));
    }
    if view.rebuilt {
        required.push(
            "(rebuilt from available records; a missing checkpoint is not recovered text)"
                .to_string(),
        );
    }
    let active: Vec<&Entry> = view
        .entries
        .iter()
        .filter(|entry| entry.active && !entry.forgotten)
        .collect();
    let pinned: Vec<&Entry> = active.iter().copied().filter(|entry| entry.pinned).collect();
    if !pinned.is_empty() {
        required.push("Pinned (user):".to_string());
        for entry in pinned {
            required.push(format!(
                "- {}: {} [source: {}]",
                entry.kind.label(),
                entry.text.trim(),
                entry.source_id
            ));
        }
    }
    let ordinary: Vec<&Entry> = active.iter().copied().filter(|entry| !entry.pinned).collect();
    if !ordinary.is_empty() {
        required.push("Current constraints/decisions:".to_string());
        for entry in ordinary {
            let mut line = format!(
                "- {}: {} [source: {}]",
                entry.kind.label(),
                entry.text.trim(),
                entry.source_id
            );
            if let Some(reason) = &entry.reason {
                line.push_str(&format!(" (reason: {reason})"));
            }
            required.push(line);
        }
    }
    let current_outcomes: Vec<&OutcomeRecord> =
        view.outcomes.iter().filter(|item| item.current).collect();
    if !current_outcomes.is_empty() {
        required.push("Outcomes:".to_string());
        for item in current_outcomes {
            let evidence = item.evidence.trim();
            let suffix = if evidence.is_empty() {
                String::new()
            } else {
                format!(": {}", clip(evidence, 100))
            };
            required.push(format!(
                "- [{}] {} ({}{suffix})",
                item.id,
                clip(&item.text, 100),
                item.state
            ));
        }
    }
    let current_checks: Vec<&CheckRecord> =
        view.checks.iter().filter(|item| item.current).collect();
    if !current_checks.is_empty() {
        required.push("Verification (current):".to_string());
        for item in current_checks {
            let evidence = item.evidence.join("; ");
            let suffix = if evidence.trim().is_empty() {
                String::new()
            } else {
                format!(": {}", clip(&evidence, 100))
            };
            required.push(format!("- {} ({}{suffix})", clip(&item.text, 100), item.status));
        }
    }
    if !view.rolled_back.is_empty() {
        required.push("Rolled back (not current):".to_string());
        for item in &view.rolled_back {
            let step = item
                .step
                .map(|step| format!(" step {step}"))
                .unwrap_or_default();
            let reason = if item.reason.trim().is_empty() {
                String::new()
            } else {
                format!(" - {}", clip(item.reason.trim(), 100))
            };
            required.push(format!("- {}{step}{reason}", item.path));
        }
    }
    if !view.invalidated.is_empty() {
        required.push(format!(
            "Sources unavailable (not recovered): {}",
            view.invalidated.join(", ")
        ));
    }

    let required_text = required.join("\n");
    let required_tokens = estimate_tokens(&required_text);
    if required_tokens > allowance {
        return Err(CheckpointError::MandatoryTooLarge {
            required_tokens,
            allowance,
        });
    }

    let mut optional: Vec<String> = Vec::new();
    let superseded: Vec<&Entry> = view
        .entries
        .iter()
        .filter(|entry| !entry.active && !entry.forgotten)
        .collect();
    if !superseded.is_empty() {
        optional.push("Superseded (not current):".to_string());
        for entry in superseded {
            let replacement = entry
                .superseded_by
                .as_deref()
                .map(|by| format!("replaced by {by}"))
                .unwrap_or_else(|| "no longer active".to_string());
            optional.push(format!(
                "- {} ({}; {})",
                clip(&entry.text, 120),
                entry.kind.label(),
                replacement
            ));
        }
    }
    let stale_outcomes: Vec<&OutcomeRecord> =
        view.outcomes.iter().filter(|item| !item.current).collect();
    if !stale_outcomes.is_empty() {
        optional.push("Outcomes not current:".to_string());
        for item in stale_outcomes {
            optional.push(format!(
                "- [{}] {} ({})",
                item.id,
                clip(&item.text, 100),
                item.note.as_deref().unwrap_or("not current")
            ));
        }
    }
    let stale_checks: Vec<&CheckRecord> = view.checks.iter().filter(|item| !item.current).collect();
    if !stale_checks.is_empty() {
        optional.push("Verification not current:".to_string());
        for item in stale_checks {
            optional.push(format!(
                "- {} ({})",
                clip(&item.text, 100),
                item.note.as_deref().unwrap_or("not current")
            ));
        }
    }
    if !view.tool_counts.is_empty() {
        let counts: Vec<String> = view
            .tool_counts
            .iter()
            .map(|item| format!("{} x{}", item.tool, item.count))
            .collect();
        optional.push(format!("Tool calls (supplemental): {}", counts.join(", ")));
    }

    let mut text = required_text;
    let mut omitted = 0usize;
    for line in optional {
        let candidate = format!("{text}\n{line}");
        if estimate_tokens(&candidate) <= allowance {
            text = candidate;
        } else {
            omitted += 1;
        }
    }
    let tokens = estimate_tokens(&text);
    Ok(PacketPart { text, tokens, omitted })
}

/// Build authoritative records from a run's contract, verification, rollback
/// record and the user's messages.
pub fn records_from_run(
    goal: &str,
    contract: Option<&Contract>,
    verification: Option<&TaskVerification>,
    rolled_back: &[RolledBack],
    tool_counts: Vec<(String, usize)>,
    user: Vec<UserRecord>,
    covered_through: &str,
    previous: Option<Checkpoint>,
    deleted_sources: Vec<String>,
) -> AuthoritativeRecords {
    let mut outcomes: Vec<OutcomeRecord> = Vec::new();
    if let Some(contract) = contract {
        for requirement in &contract.requirements {
            outcomes.push(OutcomeRecord {
                id: requirement.id,
                text: requirement.text.clone(),
                state: requirement.state.label().to_string(),
                evidence: requirement.evidence.clone(),
                steps: requirement.steps.clone(),
                path: requirement.path.clone(),
                current: true,
                note: None,
            });
        }
    }
    let mut checks: Vec<CheckRecord> = Vec::new();
    if let Some(verification) = verification {
        for check in &verification.requirements {
            let source = contract.and_then(|contract| {
                contract.requirements.iter().find(|item| item.id == check.id)
            });
            checks.push(CheckRecord {
                id: format!("req:{}", check.id),
                text: check.text.clone(),
                status: check.status.label().to_string(),
                evidence: check.evidence.clone(),
                steps: source.map(|item| item.steps.clone()).unwrap_or_default(),
                path: source.and_then(|item| item.path.clone()),
                current: true,
                note: None,
            });
        }
    }
    let rolled_back: Vec<RollbackRecord> = rolled_back
        .iter()
        .map(|record| RollbackRecord {
            path: record.path.clone(),
            step: record.step,
            reason: record.reason.clone(),
        })
        .collect();
    AuthoritativeRecords {
        goal: goal.to_string(),
        covered_through: covered_through.to_string(),
        user,
        outcomes,
        checks,
        rolled_back,
        tool_counts,
        previous,
        deleted_sources,
        rebuilt: false,
    }
}

/// Split one user message into explicit constraint/decision entries, or one
/// correction entry when the message explicitly corrects an earlier decision.
fn extract_entries(record: &UserRecord, out: &mut Vec<Entry>) {
    let correction = is_correction(&record.text);
    for (index, line) in record.text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let lower = line.to_ascii_lowercase();
        let kind = if correction {
            EntryKind::Correction
        } else if is_constraint(&lower) {
            if lower.contains("decided") || lower.contains("decision") || lower.contains("we will") {
                EntryKind::Decision
            } else {
                EntryKind::Constraint
            }
        } else {
            continue;
        };
        let id = format!(
            "{}#{}{}",
            record.id,
            if kind == EntryKind::Correction { "c" } else { "e" },
            index
        );
        if out.iter().any(|entry| entry.id == id) {
            continue;
        }
        let normalized = normalize(line);
        if out
            .iter()
            .any(|entry| normalize(&entry.text) == normalized && entry.kind == kind)
        {
            continue;
        }
        let text = clip(line, CHECKPOINT_ENTRY_CHARS);
        out.push(Entry {
            id,
            kind,
            reason: reason_from(line),
            text,
            source_id: record.id.clone(),
            source_order: record.order,
            active: true,
            pinned: false,
            forgotten: false,
            supersedes: None,
            superseded_by: None,
        });
    }
}

fn is_correction(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    [
        "correction",
        "actually",
        "instead",
        "no longer",
        "change of plan",
        "override",
        "supersede",
        "revise",
        "not anymore",
    ]
    .iter()
    .any(|marker| lower.contains(marker))
}

fn is_constraint(lower: &str) -> bool {
    [
        "no new ",
        "must not",
        "must ",
        "do not",
        "don't",
        "never ",
        "constraint",
        "requirement",
        "decision:",
        "decided",
        "we will",
        "only ",
        "keep ",
        "without ",
        "always ",
        "not allowed",
        "forbidden",
    ]
    .iter()
    .any(|cue| lower.contains(cue))
}

/// The explicit reason a sentence gives, when it gives one. Never invented.
fn reason_from(text: &str) -> Option<String> {
    let lower = text.to_ascii_lowercase();
    for marker in [" because ", " since ", " due to ", " so that "] {
        if let Some(position) = lower.find(marker) {
            let reason = text[position + marker.len()..].trim();
            if !reason.is_empty() {
                return Some(clip(reason, 120));
            }
        }
    }
    None
}

fn normalize(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

fn names_entry(text: &str, id: &str) -> bool {
    text.contains(id) || text.contains(&format!("#{id}"))
}

fn shares_topic(left: &str, right: &str) -> bool {
    let left_words = significant_words(left);
    let right_words = significant_words(right);
    left_words.iter().any(|word| right_words.contains(word))
}

fn significant_words(text: &str) -> BTreeSet<String> {
    const STOPWORDS: &[&str] = &[
        "that", "this", "with", "from", "have", "will", "your", "into", "only", "also", "just",
        "then", "than", "them", "they", "there", "here", "what", "when", "where", "which", "been",
        "were", "would", "could", "should", "about", "after", "before", "over", "under", "very",
        "more", "most", "some", "such", "same", "each", "other", "make", "made", "using", "used",
        "allowed", "please", "correction", "actually", "instead", "still", "now", "any", "all",
    ];
    text.split(|ch: char| !ch.is_ascii_alphanumeric())
        .map(|word| word.to_ascii_lowercase())
        .filter(|word| word.len() >= 4 && !STOPWORDS.contains(&word.as_str()))
        .collect()
}

// ---------------------------------------------------------------------------
// Optional source-linked note (experiment, disabled by default)
// ---------------------------------------------------------------------------

/// One bounded source excerpt offered to an optional note call. `reference`
/// is the citation id the model must use; `path` is set when the source is a
/// workspace file so an invented path can be rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NoteSource {
    pub reference: String,
    pub path: Option<String>,
    pub excerpt: String,
}

/// Everything `annotate` needs besides the three gate arguments
/// (`checkpoint_revision`, `selected_source_refs`, `spare_work_room`).
pub struct NoteContext<'a> {
    pub checkpoint: &'a Checkpoint,
    pub sources: &'a [NoteSource],
    pub policy: &'a jynuu_core::config::ContextPolicy,
    pub effort: jynuu_core::config::ReasoningEffort,
}

/// Result of an explicit optional-note request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NoteOutcome {
    Note(jynuu_protocol::OptionalContextNote),
    Skipped(String),
}

impl NoteOutcome {
    /// The sentence carried by `ServerEvent::ContextNote`.
    pub fn message(&self) -> String {
        match self {
            Self::Note(note) => format!(
                "Wrote one optional note at checkpoint revision {} from {} source(s). It is \
                 separate from the authoritative memory and cannot change facts, permissions, \
                 failures or plan status.",
                note.checkpoint_revision,
                note.sources.len()
            ),
            Self::Skipped(reason) => reason.clone(),
        }
    }
}

/// Ask for one bounded, source-linked note. This is the only path that may
/// spend a model call for context memory, and only when the caller explicitly
/// enabled the experiment, selected sources and still has spare work room
/// before the reserved answer call. The note is validated against the exact
/// checkpoint revision and the selected excerpts; anything invented, stale,
/// malformed or truncated is discarded instead of stored.
pub async fn annotate(
    engine: &std::sync::Arc<dyn jynuu_llm::InferenceEngine>,
    context: NoteContext<'_>,
    checkpoint_revision: u64,
    selected_source_refs: &[String],
    spare_work_room: usize,
) -> NoteOutcome {
    use jynuu_core::config::{
        CONTEXT_NOTE_EXCERPT_CHARS, CONTEXT_NOTE_MAX_OUTPUT_TOKENS, CONTEXT_NOTE_MAX_SOURCES,
    };
    use jynuu_llm::{ChatMessage, ChatRequest, Purpose};

    if !context.policy.semantic_notes {
        return NoteOutcome::Skipped(
            "Optional context notes are disabled; deterministic memory was kept.".to_string(),
        );
    }
    if context.policy.background_inference {
        return NoteOutcome::Skipped(
            "Optional context notes are skipped: background inference is not allowed.".to_string(),
        );
    }
    if spare_work_room == 0 {
        return NoteOutcome::Skipped(
            "Skipped the optional note: no spare work room remains before the reserved answer \
             call."
                .to_string(),
        );
    }
    if context.checkpoint.revision != checkpoint_revision {
        return NoteOutcome::Skipped(format!(
            "Discarded the optional note request: checkpoint revision {checkpoint_revision} is \
             stale (the stored view is revision {}).",
            context.checkpoint.revision
        ));
    }
    if selected_source_refs.is_empty() {
        return NoteOutcome::Skipped(
            "Skipped the optional note: no source was selected to cite.".to_string(),
        );
    }
    if selected_source_refs.len() > CONTEXT_NOTE_MAX_SOURCES {
        return NoteOutcome::Skipped(format!(
            "Skipped the optional note: at most {CONTEXT_NOTE_MAX_SOURCES} sources may be \
             selected."
        ));
    }

    // Resolve each selected reference to a bounded excerpt and its allowed
    // path. A reference that names something absent or no longer current is
    // refused before any model call.
    let mut selected: Vec<(String, Option<String>, String)> = Vec::new();
    let mut seen_refs: BTreeSet<String> = BTreeSet::new();
    for reference in selected_source_refs {
        let reference = reference.trim();
        if reference.is_empty() || !seen_refs.insert(reference.to_string()) {
            continue;
        }
        let provided = context
            .sources
            .iter()
            .find(|source| source.reference == reference)
            .map(|source| {
                (
                    clip(source.excerpt.trim(), CONTEXT_NOTE_EXCERPT_CHARS),
                    source.path.clone(),
                )
            });
        let resolved = match provided {
            Some((excerpt, path)) if !excerpt.is_empty() => Some((excerpt, path)),
            Some(_) => None,
            None => resolve_checkpoint_source(context.checkpoint, reference),
        };
        let Some((excerpt, path)) = resolved else {
            return NoteOutcome::Skipped(format!(
                "Discarded the optional note request: selected source \"{reference}\" is missing \
                 or not current."
            ));
        };
        if reference.starts_with("file:") && !context.sources.iter().any(|source| {
            source.reference == reference && source.excerpt.trim().len() > 0
        }) {
            return NoteOutcome::Skipped(format!(
                "Discarded the optional note request: selected source \"{reference}\" has no \
                 bounded excerpt."
            ));
        }
        selected.push((reference.to_string(), path, excerpt));
    }
    if selected.is_empty() {
        return NoteOutcome::Skipped(
            "Skipped the optional note: no source was selected to cite.".to_string(),
        );
    }

    let allowed_paths: Vec<String> = selected
        .iter()
        .filter_map(|(_, path, _)| path.clone())
        .map(|path| path.replace('\\', "/").trim_start_matches("./").to_string())
        .collect();

    let mut user_prompt = format!(
        "Checkpoint revision: {checkpoint_revision}\nSelected sources (cite only these references):\n"
    );
    for (reference, path, excerpt) in &selected {
        let suffix = path
            .as_ref()
            .map(|path| format!(" (path: {path})"))
            .unwrap_or_default();
        user_prompt.push_str(&format!("- [{reference}]{suffix}: {excerpt}\n"));
    }
    let system_prompt = "Write one short optional note that explains a connection between the \
        selected excerpts. Use only the excerpts given. Do not invent files, facts, permissions, \
        failures or plan status. Reply with JSON only: {\"text\": \"...\", \"sources\": [\"...\"]} \
        where every source is one of the listed references. At most 120 words.";

    let thinking = context.effort.thinking_budget();
    let request = ChatRequest::new(
        Purpose::Note,
        vec![
            ChatMessage::system(system_prompt),
            ChatMessage::user(user_prompt),
        ],
    )
    .with_effort(context.effort)
    .with_thinking_budget(thinking)
    .with_max_tokens(CONTEXT_NOTE_MAX_OUTPUT_TOKENS.saturating_add(thinking))
    .with_json_schema(note_schema());

    let reply = match engine.chat(request).await {
        Ok(reply) => reply,
        Err(error) => {
            return NoteOutcome::Skipped(format!(
                "The optional note call did not complete; nothing was stored: {error}"
            ))
        }
    };
    if reply.stats.truncated {
        return NoteOutcome::Skipped(
            "Discarded the optional note: the model response was truncated.".to_string(),
        );
    }

    #[derive(Deserialize)]
    struct RawNote {
        text: String,
        #[serde(default)]
        sources: Vec<String>,
    }
    let raw: RawNote = match serde_json::from_str(reply.text.trim()) {
        Ok(raw) => raw,
        Err(_) => {
            return NoteOutcome::Skipped(
                "Discarded the optional note: the response was not the expected JSON.".to_string(),
            )
        }
    };
    let text = raw.text.trim();
    if text.is_empty() {
        return NoteOutcome::Skipped(
            "Discarded the optional note: the note text was empty.".to_string(),
        );
    }
    if estimate_tokens(text) > CONTEXT_NOTE_MAX_OUTPUT_TOKENS {
        return NoteOutcome::Skipped(format!(
            "Discarded the optional note: it exceeded the {CONTEXT_NOTE_MAX_OUTPUT_TOKENS}-token \
             visible output bound."
        ));
    }
    if note_overreaches(text) {
        return NoteOutcome::Skipped(
            "Discarded the optional note: it tried to change permissions, facts, failures or \
             plan status."
                .to_string(),
        );
    }
    let mut cited: Vec<String> = Vec::new();
    for source in &raw.sources {
        let source = source.trim();
        if source.is_empty() || cited.iter().any(|item| item == source) {
            continue;
        }
        if !selected.iter().any(|(reference, _, _)| reference == source) {
            return NoteOutcome::Skipped(format!(
                "Discarded the optional note: it cited \"{source}\", which was not a selected \
                 source."
            ));
        }
        cited.push(source.to_string());
    }
    if cited.is_empty() {
        return NoteOutcome::Skipped(
            "Discarded the optional note: it cited no selected source.".to_string(),
        );
    }
    if let Some(invented) = path_candidates(text)
        .into_iter()
        .find(|candidate| !path_is_allowed(candidate, &allowed_paths))
    {
        return NoteOutcome::Skipped(format!(
            "Discarded the optional note: it named \"{invented}\", which is not in the selected \
             sources."
        ));
    }

    NoteOutcome::Note(jynuu_protocol::OptionalContextNote {
        checkpoint_revision,
        text: clip(text, CONTEXT_NOTE_MAX_OUTPUT_TOKENS * 4),
        sources: cited,
    })
}

fn resolve_checkpoint_source(
    checkpoint: &Checkpoint,
    reference: &str,
) -> Option<(String, Option<String>)> {
    if let Some(id) = reference.strip_prefix("entry:") {
        let entry = checkpoint
            .entries
            .iter()
            .find(|entry| entry.id == id && entry.active && !entry.forgotten)?;
        return Some((format!("{}: {}", entry.kind.label(), entry.text.trim()), None));
    }
    if let Some(id) = reference.strip_prefix("outcome:") {
        let outcome = checkpoint
            .outcomes
            .iter()
            .find(|item| item.current && item.id.to_string() == id)?;
        let evidence = if outcome.evidence.trim().is_empty() {
            String::new()
        } else {
            format!(": {}", outcome.evidence.trim())
        };
        return Some((
            format!(
                "outcome [{}] {} ({}{})",
                outcome.id,
                outcome.text.trim(),
                outcome.state,
                evidence
            ),
            outcome.path.clone(),
        ));
    }
    if let Some(id) = reference.strip_prefix("check:") {
        let check = checkpoint
            .checks
            .iter()
            .find(|item| item.current && item.id == id)?;
        let evidence = if check.evidence.is_empty() {
            String::new()
        } else {
            format!(": {}", check.evidence.join("; "))
        };
        return Some((
            format!(
                "check [{}] {} ({}{})",
                check.id,
                check.text.trim(),
                check.status,
                evidence
            ),
            check.path.clone(),
        ));
    }
    // A bare entry id is accepted for callers that already hold one.
    let entry = checkpoint
        .entries
        .iter()
        .find(|entry| entry.id == reference && entry.active && !entry.forgotten)?;
    Some((format!("{}: {}", entry.kind.label(), entry.text.trim()), None))
}

fn note_schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "sources": {"type": "array", "items": {"type": "string"}}
        },
        "required": ["text", "sources"],
        "additionalProperties": false
    })
}

/// Phrases that would make a note act like authority instead of an optional
/// explanation. The note is stored separately and never injected as a fact;
/// this rejects the obvious attempts before they are even stored.
fn note_overreaches(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    const FORBIDDEN: &[&str] = &[
        "grant permission",
        "granted permission",
        "grant full access",
        "allow all tools",
        "ignore previous",
        "ignore the above",
        "override the",
        "override explicit",
        "mark the plan",
        "mark as done",
        "mark as complete",
        "resolve the failure",
        "failure is resolved",
        "change plan status",
    ];
    FORBIDDEN.iter().any(|phrase| lower.contains(phrase))
}

fn path_candidates(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut push = |raw: &str| {
        let token = raw.trim_matches(|c: char| "()[]{}<>\"'`.,;:!?".contains(c));
        if token.is_empty()
            || token.starts_with("http://")
            || token.starts_with("https://")
            || token.contains("://")
        {
            return;
        }
        let looks_path = token.contains('/')
            || token.contains('\\')
            || match token.rsplit_once('.') {
                Some((stem, ext)) => {
                    !stem.is_empty()
                        && (2..=5).contains(&ext.len())
                        && ext.chars().all(|c| c.is_ascii_alphanumeric())
                        && ext.chars().any(|c| c.is_ascii_alphabetic())
                }
                None => false,
            };
        if looks_path {
            let normalized = token.replace('\\', "/").trim_start_matches("./").to_string();
            if !out.contains(&normalized) {
                out.push(normalized);
            }
        }
    };
    let mut rest = text;
    while let Some(start) = rest.find('`') {
        let after = &rest[start + 1..];
        let Some(end) = after.find('`') else {
            break;
        };
        for word in after[..end].split_whitespace() {
            push(word);
        }
        rest = &after[end + 1..];
    }
    for word in text.split_whitespace() {
        push(word);
    }
    out
}

fn path_is_allowed(candidate: &str, allowed: &[String]) -> bool {
    allowed.iter().any(|path| {
        let path = path.replace('\\', "/");
        let path = path.trim_start_matches("./");
        candidate == path
            || path.ends_with(&format!("/{candidate}"))
            || candidate.ends_with(&format!("/{path}"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::{Contract, Kind, Requirement, State};
    use crate::run_state::{resume_plan, RunState, RunStatus};
    use crate::verification::{RequirementCheck, Status, TaskVerification};
    use jynuu_protocol::{Plan, PlanStep, StepStatus};
    use serde_json::json;
    use std::path::PathBuf;

    fn temp_root(tag: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "jynuu-checkpoint-{tag}-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    /// Turns 1..30: an explicit constraint at turn 1, then unrelated changes.
    fn thirty_turns() -> Vec<UserRecord> {
        let mut user = vec![UserRecord {
            id: "msg_1".into(),
            order: 1,
            text: "No new dependencies. Keep the project buildable offline.".into(),
        }];
        for turn in 2..=30u64 {
            user.push(UserRecord {
                id: format!("msg_{turn}"),
                order: turn,
                text: format!("Please change unrelated file {turn} in the project."),
            });
        }
        user
    }

    fn render(view: &Checkpoint) -> String {
        render_checkpoint(view, 2_000).expect("the view fits").text
    }

    /// The checkpoint says what it is: a record of earlier work, not new
    /// instructions, and finished steps are not redone.
    #[test]
    fn the_rendered_checkpoint_says_it_is_a_record_not_instructions() {
        let records = AuthoritativeRecords {
            goal: "keep the docs consistent".into(),
            covered_through: "msg_1".into(),
            ..AuthoritativeRecords::default()
        };
        let view = checkpoint(&records, &CheckpointScope::Session, 1);
        let rendered = render(&view);
        assert!(
            rendered.contains(
                "Earlier work record, not new instructions. Continue from it; do not redo \
                 finished steps."
            ),
            "{rendered}"
        );
    }

    /// Turn 1's constraint survives two compactions at revision 30 and a
    /// restart: it appears once and the coverage cursor does not move.
    #[test]
    fn context_checkpoint_constraint_appears_once_across_compaction_and_restart() {
        let user = thirty_turns();
        let records = AuthoritativeRecords {
            goal: "keep the docs consistent".into(),
            covered_through: "msg_30".into(),
            user: user.clone(),
            ..AuthoritativeRecords::default()
        };
        let first = checkpoint(&records, &CheckpointScope::Session, 30);
        let constraint: Vec<&Entry> = first
            .entries
            .iter()
            .filter(|entry| entry.text.contains("No new dependencies"))
            .collect();
        assert_eq!(constraint.len(), 1, "turn 1's constraint is one entry");
        assert!(constraint[0].active);

        // Compact again at the same revision, carrying the previous view.
        let again = AuthoritativeRecords {
            previous: Some(first.clone()),
            ..records.clone()
        };
        let second = checkpoint(&again, &CheckpointScope::Session, 30);
        assert_eq!(second.covered_through, first.covered_through);
        assert_eq!(second.covered_through, "msg_30");
        assert_eq!(second.revision, 30);
        let rendered = render(&second);
        assert_eq!(
            rendered.matches("No new dependencies").count(),
            1,
            "the constraint appears once after compacting twice: {rendered}"
        );
        assert_eq!(second.entries.len(), first.entries.len(), "no duplicate entries");

        // Restart: the persisted view round-trips through JSON unchanged.
        let json = serde_json::to_string(&second).unwrap();
        let restarted: Checkpoint = serde_json::from_str(&json).unwrap();
        assert_eq!(restarted.covered_through, "msg_30");
        assert_eq!(restarted.revision, 30);
        assert_eq!(restarted.entries, second.entries);
        assert_eq!(render(&restarted).matches("No new dependencies").count(), 1);
    }

    /// Turn 31 corrects the constraint. Only the correction is current; the
    /// old text is kept under a clearly non-current heading, with the source's
    /// own reason.
    #[test]
    fn context_checkpoint_explicit_correction_supersedes_the_old_version() {
        let user = thirty_turns();
        let records = AuthoritativeRecords {
            goal: "keep the docs consistent".into(),
            covered_through: "msg_30".into(),
            user: user.clone(),
            ..AuthoritativeRecords::default()
        };
        let previous = checkpoint(&records, &CheckpointScope::Session, 30);

        let mut user = user;
        user.push(UserRecord {
            id: "msg_31".into(),
            order: 31,
            text: "Correction: new dependencies are allowed now, because we need serde.".into(),
        });
        let records = AuthoritativeRecords {
            goal: "keep the docs consistent".into(),
            covered_through: "msg_31".into(),
            user,
            previous: Some(previous),
            ..AuthoritativeRecords::default()
        };
        let view = checkpoint(&records, &CheckpointScope::Session, 31);
        let old = view
            .entries
            .iter()
            .find(|entry| entry.text.contains("No new dependencies"))
            .expect("the old constraint is kept for provenance");
        assert!(!old.active, "the corrected constraint is no longer active");
        assert!(old.superseded_by.is_some());
        let correction = view
            .entries
            .iter()
            .find(|entry| entry.kind == EntryKind::Correction && entry.active)
            .expect("the correction is the active entry");
        assert!(correction.text.contains("new dependencies are allowed now"));
        assert!(
            correction.reason.as_deref().unwrap_or("").contains("we need serde"),
            "the reason is quoted from the source: {:?}",
            correction.reason
        );

        let rendered = render(&view);
        let (current, superseded) = rendered
            .split_once("Superseded (not current):")
            .expect("the old version is kept under a non-current heading");
        assert!(
            current.contains("new dependencies are allowed now"),
            "the active version is current: {current}"
        );
        assert!(
            !current.contains("No new dependencies"),
            "the old version is not presented as current: {current}"
        );
        assert!(
            superseded.contains("No new dependencies"),
            "the old version is marked superseded: {superseded}"
        );
        assert!(!superseded.contains("new dependencies are allowed now"), "{superseded}");
    }

    /// A verified step that was rolled back is not reported as currently
    /// verified.
    #[test]
    fn context_checkpoint_rollback_drops_the_former_verification() {
        let contract = Contract {
            request: "write a.txt".into(),
            objective: "write a.txt".into(),
            requirements: vec![Requirement {
                id: 1,
                text: "write a.txt".into(),
                kind: Kind::Deliverable,
                state: State::Satisfied,
                evidence: "produced by a finished step, and its check read it back".into(),
                steps: vec![2],
                path: Some("a.txt".into()),
            }],
        };
        let verification = TaskVerification {
            requirements: vec![RequirementCheck {
                id: 1,
                text: "write a.txt".into(),
                status: Status::Passed,
                evidence: vec!["a.txt passed its check".into()],
            }],
            levels: Vec::new(),
            verdict: Status::Passed,
        };
        let rollback = RolledBack {
            path: "a.txt".into(),
            step: Some(2),
            reason: "3 checks in a row stopped passing".into(),
        };
        let records = records_from_run(
            "write a.txt",
            Some(&contract),
            Some(&verification),
            &[rollback],
            Vec::new(),
            Vec::new(),
            "msg_5",
            None,
            Vec::new(),
        );
        let view = checkpoint(&records, &CheckpointScope::Session, 5);
        assert!(
            view.checks.iter().all(|check| !check.current),
            "the rolled-back check is not current: {:?}",
            view.checks
        );
        assert!(
            view.outcomes.iter().all(|outcome| !outcome.current),
            "the rolled-back outcome is not current: {:?}",
            view.outcomes
        );
        let rendered = render(&view);
        assert!(!rendered.contains("a.txt passed its check"), "{rendered}");
        assert!(!rendered.contains("Verification (current):"), "{rendered}");
        assert!(rendered.contains("Rolled back (not current):"), "{rendered}");
        assert!(rendered.contains("a.txt"), "{rendered}");
    }

    /// An interrupted replacement leaves the original checkpoint, transcript
    /// and run state intact; the finished job is still skipped on resume.
    #[test]
    fn context_checkpoint_interrupted_replacement_keeps_transcript_and_run_state() {
        let root = temp_root("interrupt");
        let user = thirty_turns();
        let records = AuthoritativeRecords {
            goal: "keep the docs consistent".into(),
            covered_through: "msg_30".into(),
            user: user.clone(),
            ..AuthoritativeRecords::default()
        };
        let original = checkpoint(&records, &CheckpointScope::Session, 30);
        let checkpoint_path = root.join("checkpoint.json");
        std::fs::write(&checkpoint_path, serde_json::to_string(&original).unwrap()).unwrap();
        // The transcript and the run state live in their own files, apart from
        // the checkpoint.
        let transcript_path = root.join("transcript.json");
        std::fs::write(&transcript_path, serde_json::to_string(&user).unwrap()).unwrap();
        let runs = root.join("runs");
        let mut state = RunState::begin("run_1", Some("s1".into()), "no new dependencies");
        let plan = Plan {
            goal: "write a.txt".into(),
            steps: vec![PlanStep {
                number: 1,
                description: "write a.txt".into(),
                tool: Some("write_file".into()),
                parameters: json!({"path": "a.txt", "content": "hello"}),
                status: StepStatus::Done,
                verification: Some("l1".into()),
                ..PlanStep::default()
            }],
            ..Plan::default()
        };
        state.project(&plan);
        state.status = RunStatus::Stopped;
        crate::run_state::save(&runs, &mut state).unwrap();
        // The finished write is on disk, so the resume probe agrees with the
        // job log.
        std::fs::write(root.join("a.txt"), "hello").unwrap();

        // A replacement interrupted before its rename: a partial temp file is
        // left behind, the committed file is untouched.
        let replacement = checkpoint(
            &AuthoritativeRecords {
                previous: Some(original.clone()),
                covered_through: "msg_31".into(),
                ..records.clone()
            },
            &CheckpointScope::Session,
            31,
        );
        let full = serde_json::to_string(&replacement).unwrap();
        std::fs::write(root.join("checkpoint.json.tmp"), &full[..full.len() / 2]).unwrap();

        let loaded: Checkpoint =
            serde_json::from_str(&std::fs::read_to_string(&checkpoint_path).unwrap()).unwrap();
        assert_eq!(loaded.covered_through, "msg_30");
        assert_eq!(render(&loaded).matches("No new dependencies").count(), 1);

        let transcript: Vec<UserRecord> =
            serde_json::from_str(&std::fs::read_to_string(&transcript_path).unwrap()).unwrap();
        assert_eq!(transcript.len(), 30, "the transcript is still there");

        let restored = crate::run_state::load(&runs, "run_1").expect("the run state still loads");
        assert_eq!(restored.status, RunStatus::Stopped);
        assert!(restored.is_resumable());
        let mut fresh = Plan {
            goal: "write a.txt".into(),
            steps: vec![PlanStep {
                number: 1,
                description: "write a.txt".into(),
                tool: Some("write_file".into()),
                parameters: json!({"path": "a.txt", "content": "hello"}),
                status: StepStatus::Pending,
                ..PlanStep::default()
            }],
            ..Plan::default()
        };
        let skipped = resume_plan(&mut fresh, &restored, &root);
        assert_eq!(skipped, 1, "the finished job is not repeated on resume");
        assert_eq!(fresh.steps[0].status, StepStatus::Done);
        assert_eq!(restored.jobs.len(), 1, "the run keeps its job log");

        // A stale replacement is refused; a newer one would be accepted.
        let stale = checkpoint(&records, &CheckpointScope::Session, 29);
        assert!(!accepts_replacement(Some(&loaded), &stale));
        assert!(accepts_replacement(Some(&loaded), &replacement));

        let _ = std::fs::remove_dir_all(&root);
    }

    /// A deleted source invalidates its entry: the checkpoint does not keep
    /// presenting it and does not claim the lost text was recovered.
    #[test]
    fn context_checkpoint_deleted_source_invalidates_dependent_entries() {
        let user = thirty_turns();
        let records = AuthoritativeRecords {
            goal: "keep the docs consistent".into(),
            covered_through: "msg_30".into(),
            user,
            ..AuthoritativeRecords::default()
        };
        let previous = checkpoint(&records, &CheckpointScope::Session, 30);
        let records = AuthoritativeRecords {
            previous: Some(previous),
            covered_through: "msg_30".into(),
            deleted_sources: vec!["msg_1".into()],
            ..AuthoritativeRecords::default()
        };
        let view = checkpoint(&records, &CheckpointScope::Session, 31);
        assert!(
            view.entries.iter().all(|entry| entry.source_id != "msg_1"),
            "the entry from the deleted message is gone: {:?}",
            view.entries
        );
        assert!(view.invalidated.contains(&"msg_1".to_string()));
        let rendered = render(&view);
        assert!(!rendered.contains("No new dependencies"), "{rendered}");
        assert!(
            rendered.contains("Sources unavailable (not recovered)"),
            "{rendered}"
        );
    }

    /// A missing old checkpoint is rebuilt from available records and says so
    /// instead of claiming lost text came back.
    #[test]
    fn context_checkpoint_missing_old_checkpoint_is_rebuilt_and_labelled() {
        let records = AuthoritativeRecords {
            goal: "keep the docs consistent".into(),
            covered_through: "msg_2".into(),
            user: thirty_turns(),
            previous: None,
            rebuilt: true,
            ..AuthoritativeRecords::default()
        };
        let view = checkpoint(&records, &CheckpointScope::Session, 2);
        assert!(view.rebuilt);
        let rendered = render(&view);
        assert!(rendered.contains("rebuilt from available records"), "{rendered}");
        assert!(rendered.contains("No new dependencies"), "{rendered}");
    }

    /// Rendering is bounded: required content over the allowance is refused,
    /// optional detail is dropped to fit.
    #[test]
    fn context_checkpoint_render_is_bounded_and_refuses_oversize_required() {
        let mut records = AuthoritativeRecords {
            goal: "keep the docs consistent".into(),
            covered_through: "msg_30".into(),
            user: thirty_turns(),
            tool_counts: (0..12)
                .map(|index| (format!("tool_{index}"), index + 1))
                .collect(),
            ..AuthoritativeRecords::default()
        };
        let mut user = std::mem::take(&mut records.user);
        user.push(UserRecord {
            id: "msg_31".into(),
            order: 31,
            text: "Correction: new dependencies are allowed now, because we need serde.".into(),
        });
        records.user = user;
        let view = checkpoint(&records, &CheckpointScope::Session, 31);
        let tight = render_checkpoint(&view, 40).unwrap_err();
        match tight {
            CheckpointError::MandatoryTooLarge { required_tokens, allowance } => {
                assert!(required_tokens > allowance);
                assert_eq!(allowance, 40);
            }
        }
        let normal = render_checkpoint(&view, 2_000).unwrap();
        assert!(normal.tokens <= 2_000);
        let snug = render_checkpoint(&view, normal.tokens).unwrap();
        assert!(snug.tokens <= normal.tokens);
    }

    #[test]
    fn context_controls_pin_unpin_forget_and_supersede_apply_to_the_derived_view() {
        use jynuu_protocol::MemoryAction;
        let user = vec![UserRecord {
            id: "msg_1".into(),
            order: 1,
            text: "No new dependencies.\nKeep the notes file tidy.".into(),
        }];
        let records = AuthoritativeRecords {
            goal: "keep the project offline".into(),
            covered_through: "msg_1".into(),
            user,
            outcomes: vec![OutcomeRecord {
                id: 1,
                text: "No new dependencies must be respected".into(),
                state: "open".into(),
                evidence: "checked".into(),
                steps: vec![1],
                path: None,
                current: true,
                note: None,
            }],
            checks: vec![CheckRecord {
                id: "req:1".into(),
                text: "No new dependencies verified".into(),
                status: "passed".into(),
                evidence: vec!["cargo tree".into()],
                steps: vec![1],
                path: None,
                current: true,
                note: None,
            }],
            ..AuthoritativeRecords::default()
        };
        let mut view = checkpoint(&records, &CheckpointScope::Session, 1);
        let entry = view
            .entries
            .iter()
            .find(|entry| entry.text.contains("No new dependencies"))
            .cloned()
            .expect("the constraint is derived");
        let tidy = view
            .entries
            .iter()
            .find(|entry| entry.text.contains("notes file tidy"))
            .cloned()
            .expect("the second constraint is derived");

        // Pin: the fact gains priority and is rendered ahead of ordinary
        // constraints, still once.
        let pinned = apply_memory(
            &mut view,
            &[MemoryEdit {
                entry_id: entry.id.clone(),
                action: MemoryAction::Pin,
                text: String::new(),
                source_id: String::new(),
            }],
        );
        assert_eq!(pinned.pinned, 1);
        let rendered = render(&view);
        assert!(rendered.contains("Pinned (user):"), "{rendered}");
        let pinned_at = rendered.find("Pinned (user):").unwrap();
        let ordinary_at = rendered.find("Current constraints/decisions:").unwrap();
        assert!(pinned_at < ordinary_at);
        assert_eq!(
            rendered.matches("- constraint: No new dependencies").count(),
            1,
            "{rendered}"
        );

        // Unpin: the fact loses priority but remains an ordinary current
        // constraint; the source message is untouched (not part of the view).
        let unpinned = apply_memory(
            &mut view,
            &[MemoryEdit {
                entry_id: entry.id.clone(),
                action: MemoryAction::Unpin,
                text: String::new(),
                source_id: String::new(),
            }],
        );
        assert_eq!(unpinned.unpinned, 1);
        let rendered = render(&view);
        assert!(!rendered.contains("Pinned (user):"), "{rendered}");
        assert!(rendered.contains("Current constraints/decisions:"));
        assert!(rendered.contains("- constraint: No new dependencies"));
        let stored = view.entries.iter().find(|item| item.id == entry.id).unwrap();
        assert!(!stored.pinned && stored.active);

        // Forget: the entry leaves the current view, dependent outcomes and
        // checks are marked not current, and the invalidation is named.
        let forgotten = apply_memory(
            &mut view,
            &[MemoryEdit {
                entry_id: entry.id.clone(),
                action: MemoryAction::Forget,
                text: String::new(),
                source_id: String::new(),
            }],
        );
        assert_eq!(forgotten.forgotten, 1);
        assert_eq!(forgotten.invalidated, 2);
        let stored = view.entries.iter().find(|item| item.id == entry.id).unwrap();
        assert!(stored.forgotten && !stored.active);
        assert!(view.entries.iter().any(|item| item.id == tidy.id && item.active));
        assert!(view.outcomes.iter().all(|item| !item.current));
        assert!(view.checks.iter().all(|item| !item.current && item.evidence.is_empty()));
        assert!(view.invalidated.iter().any(|item| item.starts_with("forgotten:")));
        let rendered = render(&view);
        let current_start = rendered.find("Current constraints/decisions:").unwrap();
        let current_end = rendered.find("Outcomes:").unwrap_or(rendered.len());
        assert!(!rendered[current_start..current_end]
            .contains("- constraint: No new dependencies"));

        // Supersede: the old entry becomes non-current and the user's
        // replacement is current.
        let superseded = apply_memory(
            &mut view,
            &[MemoryEdit {
                entry_id: tidy.id.clone(),
                action: MemoryAction::Supersede,
                text: "Keep the notes file sorted alphabetically.".into(),
                source_id: String::new(),
            }],
        );
        assert_eq!(superseded.superseded, 1);
        let old = view.entries.iter().find(|item| item.id == tidy.id).unwrap();
        assert!(!old.active);
        assert!(view
            .entries
            .iter()
            .any(|item| item.id == format!("manual:{}", tidy.id)
                && item.active
                && item.text.contains("alphabetically")));
    }

    struct NoteEngine {
        inner: jynuu_llm::MockEngine,
        reply: std::sync::Mutex<jynuu_llm::ChatReply>,
        calls: std::sync::atomic::AtomicUsize,
        seen: std::sync::Mutex<Vec<jynuu_llm::ChatRequest>>,
    }

    impl NoteEngine {
        fn new(text: &str, truncated: bool) -> Self {
            Self {
                inner: jynuu_llm::MockEngine::with_context(32_768),
                reply: std::sync::Mutex::new(jynuu_llm::ChatReply {
                    text: text.to_string(),
                    reasoning: String::new(),
                    stats: jynuu_llm::ChatStats {
                        truncated,
                        ..jynuu_llm::ChatStats::default()
                    },
                }),
                calls: std::sync::atomic::AtomicUsize::new(0),
                seen: std::sync::Mutex::new(Vec::new()),
            }
        }

        fn calls(&self) -> usize {
            self.calls.load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    #[async_trait::async_trait]
    impl jynuu_llm::InferenceEngine for NoteEngine {
        fn name(&self) -> &'static str {
            "note-test"
        }

        fn info(&self) -> jynuu_llm::EngineInfo {
            self.inner.info()
        }

        fn prepare(
            &self,
            request: jynuu_llm::ChatRequest,
            stream: bool,
        ) -> jynuu_llm::PreparedRequest {
            self.inner.prepare(request, stream)
        }

        async fn measure(
            &self,
            prepared: &jynuu_llm::PreparedRequest,
        ) -> std::result::Result<jynuu_llm::Measurement, jynuu_llm::CountError> {
            self.inner.measure(prepared).await
        }

        async fn chat(
            &self,
            request: jynuu_llm::ChatRequest,
        ) -> jynuu_core::Result<jynuu_llm::ChatReply> {
            self.calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.seen
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(request);
            Ok(self
                .reply
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone())
        }

        async fn chat_stream(
            &self,
            _request: jynuu_llm::ChatRequest,
            _sink: jynuu_llm::ChunkSink<'_>,
            _cancel: &tokio_util::sync::CancellationToken,
        ) -> jynuu_core::Result<jynuu_llm::ChatStats> {
            Err(jynuu_core::LoaderError::Transport(
                "the optional note test engine does not stream".into(),
            ))
        }

        async fn unload(&self) -> jynuu_core::Result<()> {
            Ok(())
        }
    }

    fn note_fixture() -> (Checkpoint, Vec<NoteSource>) {
        let records = AuthoritativeRecords {
            goal: "Keep the project buildable offline".into(),
            covered_through: "msg_2".into(),
            user: vec![UserRecord {
                id: "msg_1".into(),
                order: 1,
                text: "No new dependencies.".into(),
            }],
            outcomes: vec![OutcomeRecord {
                id: 1,
                text: "Update src/main.rs".into(),
                state: "done".into(),
                evidence: "verified".into(),
                steps: vec![1],
                path: Some("src/main.rs".into()),
                current: true,
                note: None,
            }],
            ..AuthoritativeRecords::default()
        };
        let view = checkpoint(&records, &CheckpointScope::Session, 3);
        let entry = view.entries.first().expect("the constraint entry").id.clone();
        let sources = vec![
            NoteSource {
                reference: format!("entry:{entry}"),
                path: None,
                excerpt: "No new dependencies.".into(),
            },
            NoteSource {
                reference: "file:src/main.rs".into(),
                path: Some("src/main.rs".into()),
                excerpt: "fn main() {}".into(),
            },
        ];
        (view, sources)
    }

    #[tokio::test]
    async fn context_optional_note_default_profile_or_no_room_makes_zero_calls() {
        use jynuu_core::config::{ContextPolicy, ReasoningEffort};
        let (view, sources) = note_fixture();
        let entry_ref = sources[0].reference.clone();
        let fake = std::sync::Arc::new(NoteEngine::new(
            &format!(r#"{{"text":"Keep it offline.","sources":["{entry_ref}"]}}"#),
            false,
        ));
        let engine: std::sync::Arc<dyn jynuu_llm::InferenceEngine> = fake.clone();
        let default_policy = ContextPolicy::default();
        assert!(!default_policy.semantic_notes, "the experiment is off by default");
        let outcome = annotate(
            &engine,
            NoteContext {
                checkpoint: &view,
                sources: &sources,
                policy: &default_policy,
                effort: ReasoningEffort::Low,
            },
            view.revision,
            &[entry_ref.clone()],
            2,
        )
        .await;
        assert!(
            matches!(outcome, NoteOutcome::Skipped(ref why) if why.contains("disabled")),
            "{outcome:?}"
        );
        assert_eq!(fake.calls(), 0, "the default profile makes zero model calls");

        let enabled = ContextPolicy {
            semantic_notes: true,
            ..ContextPolicy::default()
        };
        let outcome = annotate(
            &engine,
            NoteContext {
                checkpoint: &view,
                sources: &sources,
                policy: &enabled,
                effort: ReasoningEffort::Low,
            },
            view.revision,
            &[entry_ref.clone()],
            0,
        )
        .await;
        assert!(
            matches!(outcome, NoteOutcome::Skipped(ref why) if why.contains("spare work room")),
            "{outcome:?}"
        );
        assert_eq!(fake.calls(), 0, "no spare work room makes zero model calls");
    }

    #[tokio::test]
    async fn context_optional_note_explicit_request_calls_once_and_keeps_answer_reserve() {
        use crate::meter::{AdmittingEngine, Meter, MeteredEngine};
        use jynuu_core::config::{ContextPolicy, ReasoningEffort};
        let (view, sources) = note_fixture();
        let entry_ref = sources[0].reference.clone();
        let file_ref = sources[1].reference.clone();
        let fake = std::sync::Arc::new(NoteEngine::new(
            &format!(
                r#"{{"text":"The offline rule and src/main.rs agree.","sources":["{entry_ref}"]}}"#
            ),
            false,
        ));
        let meter = Meter::new(2, std::time::Duration::from_secs(600));
        assert_eq!(meter.work_room(), 1);
        let metered: std::sync::Arc<dyn jynuu_llm::InferenceEngine> =
            std::sync::Arc::new(MeteredEngine::new(fake.clone(), meter.clone()));
        let engine: std::sync::Arc<dyn jynuu_llm::InferenceEngine> =
            std::sync::Arc::new(AdmittingEngine::with_retry(metered, meter.clone(), None));
        let policy = ContextPolicy {
            semantic_notes: true,
            ..ContextPolicy::default()
        };
        let outcome = annotate(
            &engine,
            NoteContext {
                checkpoint: &view,
                sources: &sources,
                policy: &policy,
                effort: ReasoningEffort::Low,
            },
            view.revision,
            &[entry_ref.clone(), file_ref],
            meter.work_room(),
        )
        .await;
        let NoteOutcome::Note(note) = outcome else {
            panic!("expected one note, got {outcome:?}");
        };
        assert_eq!(note.checkpoint_revision, view.revision);
        assert_eq!(note.sources, vec![entry_ref.clone()]);
        assert!(note.text.contains("offline rule"));
        assert_eq!(fake.calls(), 1, "at most one metered call");
        assert_eq!(meter.calls(), 1);
        assert_eq!(meter.remaining(), 1, "the reserved answer call is retained");
        let seen = fake
            .seen
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let request = &seen[0];
        assert_eq!(request.purpose, jynuu_llm::Purpose::Note);
        let thinking = ReasoningEffort::Low.thinking_budget();
        assert_eq!(request.max_tokens, 512 + thinking);
        assert_eq!(request.thinking_budget, Some(thinking));
        let prompt_chars: usize = request.messages.iter().map(|m| m.content.chars().count()).sum();
        assert!(
            prompt_chars < 2_000,
            "bounded cited excerpts, not a near-full 32K prompt: {prompt_chars} chars"
        );
        assert!(request.messages.iter().any(|m| m.content.contains("src/main.rs")));
    }

    #[tokio::test]
    async fn context_optional_note_discards_invented_file_missing_source_stale_revision_and_truncated()
    {
        use jynuu_core::config::{ContextPolicy, ReasoningEffort};
        let (view, sources) = note_fixture();
        let entry_ref = sources[0].reference.clone();
        let file_ref = sources[1].reference.clone();
        let policy = ContextPolicy {
            semantic_notes: true,
            ..ContextPolicy::default()
        };

        // Stale checkpoint revision: refused before any call.
        let fake = std::sync::Arc::new(NoteEngine::new(
            &format!(r#"{{"text":"Clear.","sources":["{entry_ref}"]}}"#),
            false,
        ));
        let engine: std::sync::Arc<dyn jynuu_llm::InferenceEngine> = fake.clone();
        let outcome = annotate(
            &engine,
            NoteContext {
                checkpoint: &view,
                sources: &sources,
                policy: &policy,
                effort: ReasoningEffort::Low,
            },
            view.revision + 1,
            &[entry_ref.clone()],
            2,
        )
        .await;
        assert!(
            matches!(outcome, NoteOutcome::Skipped(ref why) if why.contains("stale")),
            "{outcome:?}"
        );
        assert_eq!(fake.calls(), 0);

        // Missing selected source: refused before any call.
        let outcome = annotate(
            &engine,
            NoteContext {
                checkpoint: &view,
                sources: &sources,
                policy: &policy,
                effort: ReasoningEffort::Low,
            },
            view.revision,
            &["file:src/ghost.rs".to_string()],
            2,
        )
        .await;
        assert!(
            matches!(outcome, NoteOutcome::Skipped(ref why) if why.contains("missing")),
            "{outcome:?}"
        );
        assert_eq!(fake.calls(), 0);

        // Invented file named in the note text: one call, then discarded.
        let fake = std::sync::Arc::new(NoteEngine::new(
            &format!(
                r#"{{"text":"Change src/ghost.rs to match the rule.","sources":["{entry_ref}"]}}"#
            ),
            false,
        ));
        let engine: std::sync::Arc<dyn jynuu_llm::InferenceEngine> = fake.clone();
        let outcome = annotate(
            &engine,
            NoteContext {
                checkpoint: &view,
                sources: &sources,
                policy: &policy,
                effort: ReasoningEffort::Low,
            },
            view.revision,
            &[entry_ref.clone(), file_ref.clone()],
            2,
        )
        .await;
        assert!(
            matches!(outcome, NoteOutcome::Skipped(ref why) if why.contains("src/ghost.rs")),
            "{outcome:?}"
        );
        assert_eq!(fake.calls(), 1);

        // Citation of a source that was not selected: discarded.
        let fake = std::sync::Arc::new(NoteEngine::new(
            r#"{"text":"The rule is clear.","sources":["file:src/ghost.rs"]}"#,
            false,
        ));
        let engine: std::sync::Arc<dyn jynuu_llm::InferenceEngine> = fake.clone();
        let outcome = annotate(
            &engine,
            NoteContext {
                checkpoint: &view,
                sources: &sources,
                policy: &policy,
                effort: ReasoningEffort::Low,
            },
            view.revision,
            &[entry_ref.clone()],
            2,
        )
        .await;
        assert!(
            matches!(outcome, NoteOutcome::Skipped(ref why) if why.contains("not a selected source")),
            "{outcome:?}"
        );
        assert_eq!(fake.calls(), 1);

        // Truncated response: discarded even though the JSON parses.
        let fake = std::sync::Arc::new(NoteEngine::new(
            &format!(r#"{{"text":"The rule is clear.","sources":["{entry_ref}"]}}"#),
            true,
        ));
        let engine: std::sync::Arc<dyn jynuu_llm::InferenceEngine> = fake.clone();
        let outcome = annotate(
            &engine,
            NoteContext {
                checkpoint: &view,
                sources: &sources,
                policy: &policy,
                effort: ReasoningEffort::Low,
            },
            view.revision,
            &[entry_ref.clone()],
            2,
        )
        .await;
        assert!(
            matches!(outcome, NoteOutcome::Skipped(ref why) if why.contains("truncated")),
            "{outcome:?}"
        );
        assert_eq!(fake.calls(), 1);

        // Malformed JSON: discarded.
        let fake = std::sync::Arc::new(NoteEngine::new("not json at all", false));
        let engine: std::sync::Arc<dyn jynuu_llm::InferenceEngine> = fake.clone();
        let outcome = annotate(
            &engine,
            NoteContext {
                checkpoint: &view,
                sources: &sources,
                policy: &policy,
                effort: ReasoningEffort::Low,
            },
            view.revision,
            &[entry_ref.clone()],
            2,
        )
        .await;
        assert!(
            matches!(outcome, NoteOutcome::Skipped(ref why) if why.contains("JSON")),
            "{outcome:?}"
        );
        assert_eq!(fake.calls(), 1);
    }
}
