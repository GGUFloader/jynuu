//! Bounded, task-aware packing of the evidence page.
//!
//! The page handed to a call is built from candidate records, not by
//! concatenating whatever observations exist. Each candidate carries its
//! serialized block (headers, pointers and separators included) and a handle
//! that still reaches it if the block does not fit. Required candidates -
//! failures, exact anchors, dependencies a step names - are reserved first and
//! may use up to the call's hard input ceiling; optional material is spent by
//! priority inside the target, and everything left out is recorded explicitly
//! with its handle. A page whose required content alone exceeds the ceiling
//! returns `MandatoryTooLarge` instead of silently dropping a failure.

use super::budget::Envelope;
use super::compress::estimate_tokens;
use super::{Observation, Scope, Source};
use jynuu_core::config::{
    EVIDENCE_INDEX_TOKENS, EVIDENCE_NEWEST_CHARS, EVIDENCE_SECOND_CHARS, EVIDENCE_STUB_CHARS,
};
use jynuu_core::json::clip;
use std::collections::BTreeMap;
use std::fmt;

/// Which call the packet is for. The kind only biases optional ordering; the
/// admission gate still measures the final request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallKind {
    Plan,
    Draft,
    Answer,
    Repair,
}

/// The bucket a block is charged to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Layer {
    /// The bounded file-target index at the top of the page.
    Index,
    /// Required content: failures, exact anchors, named dependencies.
    Required,
    /// Optional evidence bodies.
    Body,
    /// One-line digest of a closed task.
    Digest,
    /// One-line handles for optional results that did not fit.
    Stub,
}

/// One piece of evidence a call could carry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    /// Stable identity (`step:2`, `file:src/a.rs`). Reported in included and
    /// omitted lists.
    pub source_id: String,
    /// Where the block is charged when it is rendered.
    pub layer: Layer,
    /// Higher scores survive longer; equal scores keep input order.
    pub priority: u32,
    /// Mandatory content is never dropped for budget.
    pub required: bool,
    /// A failure is the stopping signal: always required.
    pub failed: bool,
    /// A closed task's one-line digest.
    pub digest: bool,
    /// Owning task (branch step number), when the candidate belongs to one.
    pub task: Option<usize>,
    /// Source step number, when the candidate came from a step.
    pub step: Option<usize>,
    /// Source revision, when the producer can name one.
    pub revision: Option<String>,
    /// Line or character range the block shows, when it is an excerpt.
    pub range: Option<String>,
    /// File target for the bounded index, when the block is a file result.
    pub target: Option<String>,
    /// The complete serialized block, headers and pointer included.
    pub text: String,
    /// One-line handle that still reaches the source if the block is omitted.
    pub handle: Option<String>,
    /// Ranking estimate of the block's token cost.
    pub estimated_cost: usize,
}

impl Candidate {
    pub fn new(source_id: impl Into<String>, layer: Layer, text: impl Into<String>) -> Self {
        let text = text.into();
        let estimated_cost = estimate_tokens(&text);
        Self {
            source_id: source_id.into(),
            layer,
            priority: 0,
            required: false,
            failed: false,
            digest: false,
            task: None,
            step: None,
            revision: None,
            range: None,
            target: None,
            text,
            handle: None,
            estimated_cost,
        }
    }

    pub fn as_required(mut self) -> Self {
        self.required = true;
        self
    }

    pub fn as_failed(mut self) -> Self {
        self.required = true;
        self.failed = true;
        self
    }

    pub fn as_digest(mut self) -> Self {
        self.digest = true;
        self.layer = Layer::Digest;
        self
    }

    pub fn with_priority(mut self, priority: u32) -> Self {
        self.priority = priority;
        self
    }

    pub fn with_task(mut self, task: usize) -> Self {
        self.task = Some(task);
        self
    }

    pub fn with_step(mut self, step: usize) -> Self {
        self.step = Some(step);
        self
    }

    pub fn with_revision(mut self, revision: impl Into<String>) -> Self {
        self.revision = Some(revision.into());
        self
    }

    pub fn with_range(mut self, range: impl Into<String>) -> Self {
        self.range = Some(range.into());
        self
    }

    pub fn with_target(mut self, target: impl Into<String>) -> Self {
        self.target = Some(target.into());
        self
    }

    pub fn with_handle(mut self, handle: impl Into<String>) -> Self {
        self.handle = Some(handle.into());
        self
    }
}

/// Why a candidate is not in the page text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OmissionReason {
    /// Another task's raw result that this call's scope does not name.
    OutOfScope,
    /// The candidate's revision does not match the packet's revision.
    Stale,
    /// There was no room left inside the budget.
    Budget,
}

/// One candidate that did not make it into the page, with its handle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Omitted {
    pub source_id: String,
    pub handle: Option<String>,
    pub reason: OmissionReason,
}

/// Why packing could not produce a page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackError {
    /// Required candidates alone exceed the hard input ceiling.
    MandatoryTooLarge {
        required_tokens: usize,
        max_input: usize,
    },
}

impl fmt::Display for PackError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MandatoryTooLarge {
                required_tokens,
                max_input,
            } => write!(
                formatter,
                "required evidence is {required_tokens} tokens, over the {max_input}-token page \
                 ceiling; optional evidence cannot make it fit"
            ),
        }
    }
}

impl std::error::Error for PackError {}

/// The packed page plus what was included, omitted and spent.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Packet {
    pub text: String,
    pub included: Vec<String>,
    pub omitted: Vec<Omitted>,
    pub costs: BTreeMap<Layer, usize>,
    pub tokens: usize,
}

/// Pack `candidates` for one call.
///
/// Order of work:
/// 1. drop candidates outside `scope` (another task's raw results), unless
///    they are a failure, a digest, a named dependency, or a top-level required
///    anchor; stale optional candidates go before budget is spent;
/// 2. reserve required content; if it alone exceeds `envelope.max_input`,
///    return `MandatoryTooLarge`;
/// 3. build a bounded file index (never more than `EVIDENCE_INDEX_TOKENS` and
///    a quarter of the target);
/// 4. spend the target on optional bodies by priority, stable for equal
///    scores;
/// 5. replace omitted optional bodies with their one-line handles while they
///    fit, and record every omission.
///
/// The final text is measured with the same cheap estimator used for ranking.
/// The call's admission gate still measures the formatted request exactly.
pub fn pack(
    call_kind: CallKind,
    scope: &Scope,
    revision: Option<&str>,
    envelope: &Envelope,
    candidates: &[Candidate],
) -> Result<Packet, PackError> {
    let max_input = envelope.max_input;
    let target = envelope.target.min(max_input);

    let mut omitted: Vec<Omitted> = Vec::new();
    let mut visible: Vec<(usize, &Candidate, bool)> = Vec::new();
    for (index, candidate) in candidates.iter().enumerate() {
        let Some(named) = scope_visibility(candidate, scope) else {
            omitted.push(Omitted {
                source_id: candidate.source_id.clone(),
                handle: candidate.handle.clone(),
                reason: OmissionReason::OutOfScope,
            });
            continue;
        };
        let required = candidate.required || candidate.failed || named;
        let stale = matches!(
            (revision, candidate.revision.as_deref()),
            (Some(current), Some(candidate_revision)) if current != candidate_revision
        );
        if stale && !required {
            omitted.push(Omitted {
                source_id: candidate.source_id.clone(),
                handle: candidate.handle.clone(),
                reason: OmissionReason::Stale,
            });
            continue;
        }
        visible.push((index, candidate, required));
    }

    if visible.is_empty() {
        return Ok(Packet {
            omitted,
            ..Packet::default()
        });
    }

    let mut required: Vec<(usize, &Candidate)> = visible
        .iter()
        .filter(|(_, _, required)| *required)
        .map(|(index, candidate, _)| (*index, *candidate))
        .collect();
    let mut optional: Vec<(usize, &Candidate)> = visible
        .iter()
        .filter(|(_, _, required)| !*required)
        .map(|(index, candidate, _)| (*index, *candidate))
        .collect();
    required.sort_by_key(|(index, candidate)| {
        (std::cmp::Reverse(effective_priority(call_kind, candidate)), *index)
    });
    optional.sort_by_key(|(index, candidate)| {
        (std::cmp::Reverse(effective_priority(call_kind, candidate)), *index)
    });

    // Required blocks are measured together so the ceiling applies to what the
    // page will actually contain, separators included.
    let mut required_text = String::new();
    for (_, candidate) in &required {
        push_block(&mut required_text, &candidate.text);
    }
    let required_tokens = estimate_tokens(&required_text);
    if required_tokens > max_input {
        return Err(PackError::MandatoryTooLarge {
            required_tokens,
            max_input,
        });
    }

    let has_optional_room = target > required_tokens;
    if !has_optional_room {
        let included: Vec<String> = required
            .iter()
            .map(|(_, candidate)| candidate.source_id.clone())
            .collect();
        for (_, candidate) in &optional {
            omitted.push(Omitted {
                source_id: candidate.source_id.clone(),
                handle: candidate.handle.clone(),
                reason: OmissionReason::Budget,
            });
        }
        let mut costs = BTreeMap::new();
        if required_tokens > 0 {
            costs.insert(Layer::Required, required_tokens);
        }
        return Ok(Packet {
            text: required_text,
            included,
            omitted,
            costs,
            tokens: required_tokens,
        });
    }

    let mut page = String::new();
    let mut included: Vec<String> = Vec::new();
    let mut costs: BTreeMap<Layer, usize> = BTreeMap::new();

    // The index is built from visible file targets in stable input order.
    let mut targets: Vec<(String, usize)> = Vec::new();
    for (_, candidate, _) in &visible {
        let Some(target) = &candidate.target else {
            continue;
        };
        if targets.iter().any(|(seen, _)| seen == target) {
            continue;
        }
        targets.push((target.clone(), candidate.step.unwrap_or(0)));
    }
    let index_cap = EVIDENCE_INDEX_TOKENS
        .min(target / 4)
        .max(12)
        .min(target.saturating_sub(required_tokens));
    let index = bounded_index(&targets, index_cap, &required_text, target);
    if !index.is_empty() {
        let before = estimate_tokens(&page);
        page.push_str(&index);
        let after = estimate_tokens(&page);
        *costs.entry(Layer::Index).or_insert(0) += after.saturating_sub(before);
    }

    for (_, candidate) in &required {
        let before = estimate_tokens(&page);
        push_block(&mut page, &candidate.text);
        let after = estimate_tokens(&page);
        *costs.entry(Layer::Required).or_insert(0) += after.saturating_sub(before);
        included.push(candidate.source_id.clone());
    }

    // Optional bodies are spent strictly in priority order: once one does not
    // fit, a lower-priority body never jumps ahead of it just because it is
    // smaller. Both still leave their handle when there is room.
    let mut body_closed = false;
    for (_, candidate) in &optional {
        if !body_closed {
            let mut trial = page.clone();
            push_block(&mut trial, &candidate.text);
            if estimate_tokens(&trial) <= target {
                let before = estimate_tokens(&page);
                page = trial;
                let after = estimate_tokens(&page);
                *costs.entry(candidate.layer).or_insert(0) += after.saturating_sub(before);
                included.push(candidate.source_id.clone());
                continue;
            }
            body_closed = true;
        }
        omitted.push(Omitted {
            source_id: candidate.source_id.clone(),
            handle: candidate.handle.clone(),
            reason: OmissionReason::Budget,
        });
        if let Some(handle) = &candidate.handle {
            let mut trial = page.clone();
            push_block(&mut trial, handle);
            if estimate_tokens(&trial) <= target {
                let before = estimate_tokens(&page);
                page = trial;
                let after = estimate_tokens(&page);
                *costs.entry(Layer::Stub).or_insert(0) += after.saturating_sub(before);
            }
        }
    }

    let tokens = estimate_tokens(&page);
    Ok(Packet {
        text: page,
        included,
        omitted,
        costs,
        tokens,
    })
}

/// Whether a candidate is visible to a scoped call, and whether it is a named
/// dependency (which makes it required).
fn scope_visibility(candidate: &Candidate, scope: &Scope) -> Option<bool> {
    let Some(node) = scope.node else {
        return Some(false);
    };
    if candidate.task == Some(node) {
        return Some(false);
    }
    // A failure is the stopping signal and crosses every task boundary.
    if candidate.failed {
        return Some(false);
    }
    if candidate.digest {
        return Some(false);
    }
    if let Some(step) = candidate.step {
        if scope.references.contains(&step) {
            return Some(true);
        }
    }
    // A top-level required anchor (one not owned by another task) is kept.
    if candidate.task.is_none() && candidate.required {
        return Some(false);
    }
    None
}

/// Optional ordering: higher first; equal scores keep input order. The call
/// kind biases toward the material that call is for.
fn effective_priority(call_kind: CallKind, candidate: &Candidate) -> u32 {
    let boost = match call_kind {
        CallKind::Draft if candidate.range.is_some() => 1_000,
        CallKind::Plan if candidate.digest => 1_000,
        CallKind::Answer if candidate.failed => 500,
        _ => 0,
    };
    candidate.priority.saturating_add(boost)
}

fn push_block(page: &mut String, block: &str) {
    if block.is_empty() {
        return;
    }
    if !page.is_empty() && !page.ends_with('\n') {
        page.push('\n');
    }
    page.push_str(block);
}

/// Build the file-target index, bounded by `cap` tokens and by the room left
/// in the whole page after required content. Targets that do not fit are
/// counted in the index line instead of silently disappearing.
fn bounded_index(
    targets: &[(String, usize)],
    cap: usize,
    required_text: &str,
    total_limit: usize,
) -> String {
    if targets.is_empty() || cap == 0 {
        return String::new();
    }
    let mut line = String::from("Files this turn touched: ");
    let mut listed = 0usize;
    // When not every target will fit, keep room for the `... and N more`
    // suffix so the omission is always named rather than silently cut.
    let entry_cap = if targets.len() > 1 {
        cap.saturating_sub(12).max(4)
    } else {
        cap
    };
    for (target, step) in targets {
        let entry = format!(
            "{}{} (step {})",
            if listed == 0 { "" } else { ", " },
            target,
            step
        );
        let mut trial = line.clone();
        trial.push_str(&entry);
        let mut trial_page = trial.clone();
        trial_page.push_str("\n\n");
        trial_page.push_str(required_text);
        if estimate_tokens(&format!("{trial}\n\n")) > entry_cap
            || estimate_tokens(&trial_page) > total_limit
        {
            break;
        }
        line = trial;
        listed += 1;
    }
    if listed == 0 {
        return String::new();
    }
    let remaining = targets.len() - listed;
    if remaining > 0 {
        let suffix = format!(", ... and {remaining} more");
        let mut trial = line.clone();
        trial.push_str(&suffix);
        let mut trial_page = trial.clone();
        trial_page.push_str("\n\n");
        trial_page.push_str(required_text);
        if estimate_tokens(&format!("{trial}\n\n")) <= cap
            && estimate_tokens(&trial_page) <= total_limit
        {
            line = trial;
        }
    }
    line.push_str("\n\n");
    line
}

/// Turn observations into candidate records before any page is rendered.
///
/// The newest result gets `EVIDENCE_NEWEST_CHARS`, the one before it
/// `EVIDENCE_SECOND_CHARS` and older ones `EVIDENCE_STUB_CHARS`; every block
/// carries its own header and continuation pointer. A failure is required and
/// keeps its exact anchor line.
pub fn candidates_from_observations(observations: &[Observation]) -> Vec<Candidate> {
    let mut allowances = vec![EVIDENCE_STUB_CHARS; observations.len()];
    let mut rank = 0usize;
    for index in (0..observations.len()).rev() {
        if observations[index].failed {
            continue;
        }
        allowances[index] = match rank {
            0 => EVIDENCE_NEWEST_CHARS,
            1 => EVIDENCE_SECOND_CHARS,
            _ => EVIDENCE_STUB_CHARS,
        };
        rank += 1;
    }
    observations
        .iter()
        .enumerate()
        .map(|(index, observation)| {
            let allowance = if observation.failed {
                EVIDENCE_STUB_CHARS
            } else {
                allowances[index]
            };
            let text = observation.render(allowance);
            let mut candidate = Candidate::new(
                format!("step:{}", observation.step),
                if observation.is_digest {
                    Layer::Digest
                } else {
                    Layer::Body
                },
                text,
            )
            .with_step(observation.step);
            if let Some(task) = observation.task {
                candidate = candidate.with_task(task);
            }
            if observation.failed {
                candidate = candidate.as_failed().with_priority(u32::MAX);
            } else if observation.is_digest {
                candidate = candidate.as_digest().with_priority(500);
            } else {
                candidate = candidate.with_priority(
                    100u32.saturating_add(observation.step as u32),
                );
                candidate = candidate.with_handle(observation.stub());
            }
            if observation.source == Source::File {
                let shown = observation.digest.lines().count();
                let first = observation.first_line.max(1);
                let last = first + shown.saturating_sub(1);
                candidate = candidate
                    .with_target(observation.target.clone())
                    .with_range(format!("lines {first}-{last} of {}", observation.total_lines));
            }
            candidate
        })
        .collect()
}

/// A bounded slice of a file read from disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RangeExcerpt {
    pub text: String,
    pub start_line: usize,
    pub end_line: usize,
    pub total_lines: usize,
    pub complete: bool,
    pub next_line: Option<usize>,
}

/// Read at most `max_chars` characters of a workspace file starting at
/// `start_line` (1-based). Only that range is returned, so a caller that needs
/// one anchor outside the first excerpt does not dump the whole file.
pub fn read_range(
    workspace: &std::path::Path,
    path: &str,
    start_line: usize,
    max_chars: usize,
) -> Option<RangeExcerpt> {
    if max_chars == 0 {
        return None;
    }
    let resolved = crate::tools::sandbox::resolve_workspace(workspace, path).ok()?;
    let content = std::fs::read_to_string(&resolved).ok()?;
    let lines: Vec<&str> = content.lines().collect();
    let total_lines = lines.len();
    let start = start_line.max(1);
    if start > total_lines {
        return None;
    }
    let mut text = String::new();
    let mut used = 0usize;
    let mut end_line = start;
    for (offset, line) in lines.iter().enumerate().skip(start - 1) {
        let line_number = start + offset;
        let line_chars = line.chars().count();
        let extra = if text.is_empty() { line_chars } else { line_chars + 1 };
        if used + extra > max_chars {
            if text.is_empty() {
                text = clip(line, max_chars);
                end_line = line_number;
            }
            break;
        }
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str(line);
        used += extra;
        end_line = line_number;
    }
    if text.is_empty() {
        return None;
    }
    let complete = end_line >= total_lines;
    Some(RangeExcerpt {
        text,
        start_line: start,
        end_line,
        total_lines,
        complete,
        next_line: if complete { None } else { Some(end_line + 1) },
    })
}

/// A bounded excerpt of a file's text that keeps a known anchor in view.
///
/// When the file fits inside `max_chars`, or the anchor already lies in the
/// first excerpt, this is the same leading clip the draft prompt always had.
/// When the anchor is past that window, the excerpt starts at the anchor's
/// line instead of dumping the whole file or showing only text the edit
/// cannot use.
pub fn excerpt_around(text: &str, anchor: Option<&str>, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let total = text.chars().count();
    if total <= max_chars {
        return text.to_string();
    }
    let Some(anchor) = anchor.map(str::trim).filter(|anchor| !anchor.is_empty()) else {
        return clip(text, max_chars);
    };
    let Some(byte_at) = text.find(anchor) else {
        return clip(text, max_chars);
    };
    let anchor_char = text[..byte_at].chars().count();
    if anchor_char < max_chars {
        return clip(text, max_chars);
    }
    let chars: Vec<char> = text.chars().collect();
    // Start at a line boundary before the anchor so the excerpt does not begin
    // mid-token, then take at most `max_chars` from there.
    let mut start = anchor_char.saturating_sub(max_chars / 4);
    while start > 0 && chars[start - 1] != '\n' {
        start -= 1;
    }
    let end = (start + max_chars).min(total);
    let line_of_anchor = chars[..anchor_char]
        .iter()
        .filter(|ch| **ch == '\n')
        .count()
        + 1;
    let first_line = chars[..start].iter().filter(|ch| **ch == '\n').count() + 1;
    let last_line = chars[..end].iter().filter(|ch| **ch == '\n').count() + 1;
    let body: String = chars[start..end].iter().collect();
    format!(
        "[showing lines {first_line}-{last_line} of {total_lines}; the anchor is on line \
         {line_of_anchor}]\n{body}",
        total_lines = text.lines().count()
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use jynuu_core::config::{
        EVIDENCE_PAGE_MAX_TOKENS, EVIDENCE_PAGE_TOKENS,
    };

    fn envelope(target: usize, max_input: usize) -> Envelope {
        Envelope {
            margin: 0,
            max_input,
            target,
        }
    }

    #[test]
    fn context_pack_zero_budget_leaves_optional_empty_and_refuses_required() {
        let envelope = envelope(0, 0);
        let optional = Candidate::new("step:1", Layer::Body, "optional body");
        let packet = pack(CallKind::Answer, &Scope::default(), None, &envelope, &[optional])
            .expect("optional material can go");
        assert!(packet.text.is_empty());
        assert_eq!(packet.tokens, 0);
        assert!(packet.included.is_empty());

        let failure = Candidate::new("step:2", Layer::Body, "### Step 2\nFAILED: boom")
            .as_failed();
        let error = pack(CallKind::Answer, &Scope::default(), None, &envelope, &[failure])
            .expect_err("required evidence cannot fit a zero ceiling");
        assert!(matches!(
            error,
            PackError::MandatoryTooLarge {
                required_tokens,
                max_input: 0
            } if required_tokens > 0
        ));
    }

    #[test]
    fn context_pack_bounds_index_and_page_with_many_targets() {
        let candidates: Vec<Candidate> = (1..=100)
            .map(|n| {
                let target = format!("src/very/long/path/component/module_{n:03}.rs");
                Candidate::new(
                    format!("step:{n}"),
                    Layer::Body,
                    format!(
                        "### Step {n}: read {target} [read_file]\n{}\n({} chars, 100 lines; \
                         showing the first 2 lines. Continue: read_file(path=\"{target}\", \
                         start_line=3))\n",
                        "x".repeat(800),
                        4_000
                    ),
                )
                .with_step(n)
                .with_target(target)
                .with_range("lines 1-2 of 100")
                .with_handle(format!("[step {n}] read_file ..."))
            })
            .collect();
        let packet = pack(
            CallKind::Answer,
            &Scope::default(),
            None,
            &envelope(200, 400),
            &candidates,
        )
        .expect("the page stays bounded");
        assert!(packet.tokens <= 200, "tokens {}", packet.tokens);
        assert!(packet.text.contains("Files this turn touched"));
        assert!(packet.text.contains("more"), "index counts unlisted targets");
        assert!(!packet.omitted.is_empty());
        assert!(packet.costs.get(&Layer::Index).copied().unwrap_or(0) <= EVIDENCE_INDEX_TOKENS);
    }

    #[test]
    fn context_pack_keeps_both_results_with_the_same_prefix() {
        let prefix = "x".repeat(200);
        let first = Candidate::new("step:1", Layer::Body, format!("{prefix} END-A"));
        let second = Candidate::new("step:2", Layer::Body, format!("{prefix} END-B"));
        let packet = pack(
            CallKind::Answer,
            &Scope::default(),
            None,
            &envelope(400, 500),
            &[first, second],
        )
        .expect("both fit");
        assert!(packet.text.contains("END-A") && packet.text.contains("END-B"));
        assert_eq!(packet.included.len(), 2);
    }

    #[test]
    fn context_pack_scope_keeps_referenced_step_and_excludes_unrelated_step() {
        let scope = Scope {
            node: Some(3),
            depends: vec![1],
            references: vec![2],
        };
        let referenced = Candidate::new("step:2", Layer::Body, "STEP TWO RAW")
            .with_step(2)
            .with_task(1);
        let unrelated = Candidate::new("step:5", Layer::Body, "UNRELATED RAW")
            .with_step(5)
            .with_task(1);
        let own = Candidate::new("step:4", Layer::Body, "OWN TASK RAW")
            .with_step(4)
            .with_task(3);
        let failure = Candidate::new("step:6", Layer::Body, "FAILED: locked")
            .with_step(6)
            .with_task(1)
            .as_failed();
        let digest = Candidate::new("task:1", Layer::Digest, "task one: done 1/2")
            .with_task(1)
            .as_digest();
        let packet = pack(
            CallKind::Answer,
            &scope,
            None,
            &envelope(1_000, 1_000),
            &[referenced, unrelated, own, failure, digest],
        )
        .expect("fits");
        assert!(packet.text.contains("STEP TWO RAW"), "{}", packet.text);
        assert!(!packet.text.contains("UNRELATED RAW"), "{}", packet.text);
        assert!(packet.text.contains("FAILED: locked"));
        assert!(packet.text.contains("OWN TASK RAW"));
        assert!(packet.omitted.iter().any(|omitted| {
            omitted.source_id == "step:5" && omitted.reason == OmissionReason::OutOfScope
        }));
    }

    #[test]
    fn context_pack_failed_edit_error_and_anchor_beat_a_newer_log() {
        let failed = Candidate::new(
            "step:2",
            Layer::Body,
            "### Step 2: fix parser [edit_file] FAILED\nFAILED: old_string not found\nanchor: \
             fn parse_header(x: u32)\n",
        )
        .with_step(2)
        .as_failed();
        let log = Candidate::new(
            "step:9",
            Layer::Body,
            format!(
                "### Step 9: run tests [run_command]\n{}\n",
                "log output ".repeat(400)
            ),
        )
        .with_step(9)
        .with_priority(9_999)
        .with_handle("[step 9] run_command ...");
        let packet = pack(
            CallKind::Answer,
            &Scope::default(),
            None,
            &envelope(120, 400),
            &[failed, log],
        )
        .expect("required fits");
        assert!(packet.text.contains("old_string not found"), "{}", packet.text);
        assert!(
            packet.text.contains("anchor: fn parse_header(x: u32)"),
            "the exact anchor survives: {}",
            packet.text
        );
        assert!(
            !packet.included.contains(&"step:9".to_string()),
            "the newer log does not displace the failure"
        );
        assert!(packet.omitted.iter().any(|omitted| {
            omitted.source_id == "step:9" && omitted.reason == OmissionReason::Budget
        }));
    }

    #[test]
    fn context_pack_exact_threshold_boundary() {
        let text = "evidence body that is exactly measured";
        let candidate = Candidate::new("step:1", Layer::Body, text);
        let cost = candidate.estimated_cost;
        assert_eq!(cost, estimate_tokens(text));

        let packet = pack(
            CallKind::Answer,
            &Scope::default(),
            None,
            &envelope(cost, cost),
            std::slice::from_ref(&candidate),
        )
        .expect("exact fit");
        assert_eq!(packet.tokens, cost);
        assert_eq!(packet.text, text);
        assert_eq!(packet.included, vec!["step:1".to_string()]);

        let tight = pack(
            CallKind::Answer,
            &Scope::default(),
            None,
            &envelope(cost - 1, cost),
            std::slice::from_ref(&candidate),
        )
        .expect("optional can be dropped");
        assert!(!tight.text.contains(text));
        assert!(tight
            .omitted
            .iter()
            .any(|omitted| omitted.source_id == "step:1"));
    }

    #[test]
    fn context_pack_101_step_plan_is_bounded_and_keeps_the_newest() {
        let candidates: Vec<Candidate> = (1..=101)
            .map(|n| {
                Candidate::new(
                    format!("step:{n}"),
                    Layer::Body,
                    format!(
                        "### Step {n}: read doc{n:03}.md [read_file]\n{}\n({} chars, 40 lines; \
                         showing the first 8 lines. Continue: read_file(path=\"doc{n:03}.md\", \
                         start_line=9))\n",
                        "line content\n".repeat(8),
                        1_600
                    ),
                )
                .with_step(n)
                .with_target(format!("doc{n:03}.md"))
                .with_priority(100u32.saturating_add(n as u32))
                .with_handle(format!("[step {n}] read_file doc{n:03}.md"))
            })
            .collect();
        let packet = pack(
            CallKind::Answer,
            &Scope::default(),
            None,
            &envelope(EVIDENCE_PAGE_TOKENS, EVIDENCE_PAGE_MAX_TOKENS),
            &candidates,
        )
        .expect("optional gives way");
        assert!(
            packet.tokens <= EVIDENCE_PAGE_TOKENS,
            "page {} tokens over target",
            packet.tokens
        );
        assert!(
            packet.text.contains("Step 101"),
            "the newest step is on the page: {}",
            packet.text
        );
        assert!(packet.omitted.len() >= 50, "omissions are tracked");
    }

    #[test]
    fn context_pack_long_branch_stays_bounded() {
        let candidates: Vec<Candidate> = (1..=300)
            .map(|n| {
                Candidate::new(
                    format!("step:{n}"),
                    Layer::Body,
                    format!(
                        "### Step {n}: long branch result\n{}\n",
                        "branch output line\n".repeat(30)
                    ),
                )
                .with_step(n)
                .with_priority(n as u32)
                .with_handle(format!("[step {n}] branch handle"))
            })
            .collect();
        let packet = pack(
            CallKind::Plan,
            &Scope::default(),
            None,
            &envelope(500, 900),
            &candidates,
        )
        .expect("bounded");
        assert!(packet.tokens <= 500, "tokens {}", packet.tokens);
        assert!(!packet.omitted.is_empty());
    }

    #[test]
    fn context_pack_missing_dependency_is_not_invented() {
        let scope = Scope {
            node: Some(3),
            depends: vec![1],
            references: vec![99],
        };
        let own = Candidate::new("step:4", Layer::Body, "own result")
            .with_step(4)
            .with_task(3);
        let packet = pack(
            CallKind::Answer,
            &scope,
            None,
            &envelope(200, 300),
            &[own],
        )
        .expect("fits");
        assert!(packet.text.contains("own result"));
        assert!(packet.omitted.is_empty());
        assert_eq!(packet.included, vec!["step:4".to_string()]);
    }

    #[test]
    fn context_pack_repeated_failures_are_each_listed() {
        let first = Candidate::new("step:1", Layer::Body, "FAILED: expected 4 got 5")
            .with_step(1)
            .as_failed();
        let second = Candidate::new("step:2", Layer::Body, "FAILED: expected 4 got 5")
            .with_step(2)
            .as_failed();
        let packet = pack(
            CallKind::Answer,
            &Scope::default(),
            None,
            &envelope(200, 400),
            &[first, second],
        )
        .expect("both failures fit");
        assert_eq!(packet.text.matches("expected 4 got 5").count(), 2);
        assert_eq!(packet.included.len(), 2);
    }

    #[test]
    fn context_pack_empty_page_is_empty() {
        let packet = pack(
            CallKind::Answer,
            &Scope::default(),
            None,
            &envelope(100, 200),
            &[],
        )
        .expect("nothing to pack");
        assert!(packet.text.is_empty());
        assert_eq!(packet.tokens, 0);
        assert!(packet.included.is_empty());
        assert!(packet.omitted.is_empty());
        assert!(packet.costs.is_empty());
    }

    #[test]
    fn context_pack_unicode_is_measured_by_chars_not_bytes() {
        let text = "日本語の結果: ".repeat(10);
        let chars = text.chars().count();
        let candidate = Candidate::new("step:1", Layer::Body, text.clone());
        assert_eq!(candidate.estimated_cost, chars.div_ceil(4));
        let packet = pack(
            CallKind::Answer,
            &Scope::default(),
            None,
            &envelope(chars.div_ceil(4), chars.div_ceil(4)),
            &[candidate],
        )
        .expect("unicode fits by chars");
        assert_eq!(packet.text, text);
        assert!(packet.tokens <= chars.div_ceil(4));
    }

    #[test]
    fn context_pack_stale_optional_is_dropped_before_budget() {
        let stale = Candidate::new("step:1", Layer::Body, "old revision text")
            .with_step(1)
            .with_revision("rev-old");
        let current = Candidate::new("step:2", Layer::Body, "current revision text")
            .with_step(2)
            .with_revision("rev-new");
        let packet = pack(
            CallKind::Answer,
            &Scope::default(),
            Some("rev-new"),
            &envelope(200, 300),
            &[stale, current],
        )
        .expect("current fits");
        assert!(!packet.text.contains("old revision text"));
        assert!(packet.text.contains("current revision text"));
        assert!(packet.omitted.iter().any(|omitted| {
            omitted.source_id == "step:1" && omitted.reason == OmissionReason::Stale
        }));
    }

    fn scratch_workspace(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "jynuu-pack-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::create_dir_all(&dir);
        dir
    }

    #[test]
    fn context_pack_range_reader_returns_bounded_lines() {
        let workspace = scratch_workspace("range");
        let mut content = String::new();
        for line in 1..=300 {
            content.push_str(&format!("line {line} content\n"));
        }
        std::fs::write(workspace.join("doc.txt"), &content).expect("write fixture");
        let excerpt = read_range(&workspace, "doc.txt", 121, 200).expect("a range");
        assert_eq!(excerpt.start_line, 121);
        assert_eq!(excerpt.total_lines, 300);
        assert!(excerpt.text.starts_with("line 121 content"), "{}", excerpt.text);
        assert!(!excerpt.text.contains("line 120"));
        assert!(excerpt.text.chars().count() <= 200);
        assert!(!excerpt.complete);
        assert_eq!(excerpt.next_line, Some(excerpt.end_line + 1));
        assert!(
            read_range(&workspace, "../outside.txt", 1, 100).is_none(),
            "a path outside the workspace is refused"
        );
    }

    #[test]
    fn context_pack_anchor_excerpt_keeps_anchor_outside_first_window() {
        let mut content = String::from("FIRST_LINE_UNIQUE\n");
        for line in 2..=300 {
            if line == 250 {
                content.push_str("TARGET_ANCHOR is here\n");
            } else {
                content.push_str(&format!("ordinary line {line}\n"));
            }
        }
        let excerpt = excerpt_around(&content, Some("TARGET_ANCHOR"), 400);
        assert!(excerpt.contains("TARGET_ANCHOR"), "{excerpt}");
        assert!(
            !excerpt.contains("FIRST_LINE_UNIQUE"),
            "the whole file was not dumped: {excerpt}"
        );
        assert!(
            excerpt.chars().count() <= 400 + 120,
            "the excerpt stays bounded: {}",
            excerpt.chars().count()
        );
        let first_window = excerpt_around(&content, Some("FIRST_LINE_UNIQUE"), 400);
        assert!(first_window.contains("FIRST_LINE_UNIQUE"));
        assert!(!first_window.contains("TARGET_ANCHOR"));
        let no_anchor = excerpt_around(&content, None, 400);
        assert!(no_anchor.starts_with("FIRST_LINE_UNIQUE"));
        assert!(
            no_anchor.chars().count() <= 400 + 20,
            "clip keeps the marker overhead bounded"
        );
    }
}
