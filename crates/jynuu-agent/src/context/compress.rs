//! Pressure-driven context compression.
//!
//! A 32K window is working memory for one call, not a place to squeeze the
//! whole project. When a prepared call reaches the pressure line (85% of the
//! hard input ceiling) or crosses it, optional material is removed in a fixed,
//! deterministic order until the call is back at the target (65%). Nothing
//! here calls a model and nothing invents a fact: dropped material is folded
//! to a bounded stub that keeps failure lines and explicit constraints, and
//! mandatory material - the system prompt, the first user request and the
//! current instruction - is never removed. If mandatory material alone cannot
//! fit, the caller gets a typed error and the call stops instead of being
//! silently cut.

use jynuu_core::config::{
    CONTEXT_FOLD_STUB_CHARS, CONTEXT_PRESSURE_PERCENT, CONTEXT_RECENT_VERBATIM_TOKENS,
    CONTEXT_TARGET_PERCENT,
};
use jynuu_core::json::clip;
use jynuu_llm::ChatMessage;
use std::fmt;

/// The cheap ranking estimate: one token per four characters, rounded up.
/// This is only for ordering and deciding pressure; the hard admission check
/// always measures the real formatted request with the engine's own counter.
pub const CHARS_PER_TOKEN: usize = 4;

/// Formatting overhead a chat message carries beyond its text (role markers
/// and wrappers). Kept small and constant so ranking is stable.
const MESSAGE_OVERHEAD_TOKENS: usize = 4;

/// How a segment participates in the compression decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    System,
    Request,
    /// The first user request of a session: it carries the original
    /// constraints and survives even when the chatter after it is compacted.
    Pinned,
    History,
    Evidence,
    Workspace,
    Notice,
    Other,
}

/// One piece of context a call could carry.
#[derive(Debug, Clone)]
pub struct Segment {
    /// Stable source identity (`message:3`, `evidence:step-4`, ...). Used to
    /// break ties deterministically and to report what was removed.
    pub id: String,
    pub kind: Kind,
    pub text: String,
    /// Mandatory segments are never folded or dropped.
    pub required: bool,
    /// Stale material (changed file, old revision) is dropped first.
    pub stale: bool,
    /// Higher scores survive longer; ties are broken oldest first.
    pub score: u32,
    /// Compact stand-in used when the segment is folded rather than dropped.
    pub fold: Option<String>,
}

/// Thresholds for one compression pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Policy {
    pub pressure_percent: usize,
    pub target_percent: usize,
    /// Recent verbatim history kept before older messages are folded. It is a
    /// ceiling, not a reservation.
    pub recent_tokens: usize,
}

impl Policy {
    /// The policy for a call with `max_input` tokens of hard input ceiling.
    /// The recent verbatim tail is `min(3,072, max_input / 6)`.
    pub fn for_input(max_input: usize) -> Self {
        Self {
            pressure_percent: CONTEXT_PRESSURE_PERCENT,
            target_percent: CONTEXT_TARGET_PERCENT,
            recent_tokens: CONTEXT_RECENT_VERBATIM_TOKENS.min(max_input / 6),
        }
    }
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            pressure_percent: CONTEXT_PRESSURE_PERCENT,
            target_percent: CONTEXT_TARGET_PERCENT,
            recent_tokens: CONTEXT_RECENT_VERBATIM_TOKENS,
        }
    }
}

/// Why compression could not make a call fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompressError {
    /// Mandatory segments alone exceed the hard input ceiling. Optional
    /// material cannot fix that, so the call must stop with a typed reason.
    MandatoryTooLarge {
        required_tokens: usize,
        max_input: usize,
    },
}

impl fmt::Display for CompressError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MandatoryTooLarge {
                required_tokens,
                max_input,
            } => write!(
                formatter,
                "mandatory context is {required_tokens} tokens, over the {max_input}-token input \
                 ceiling; optional context cannot make it fit"
            ),
        }
    }
}

impl std::error::Error for CompressError {}

/// What one compression pass did, for tests and diagnostics.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Compression {
    /// Whether the pressure line was reached (or the ceiling crossed).
    pub triggered: bool,
    pub before_tokens: usize,
    pub after_tokens: usize,
    pub dropped: usize,
    pub folded: usize,
    pub kept_recent: usize,
    /// Message indices whose text is no longer verbatim in the compressed
    /// request: dropped, or folded to a stub. The read ledger uses this to
    /// forget a page the model can no longer see.
    pub hidden: Vec<usize>,
}

/// The kept and folded segments, in their original order.
#[derive(Debug, Clone)]
pub struct Compressed {
    pub segments: Vec<Segment>,
    pub stats: Compression,
}

/// The ranking estimate of a text's token cost.
pub fn estimate_tokens(text: &str) -> usize {
    text.chars().count().div_ceil(CHARS_PER_TOKEN)
}

fn cost(segment: &Segment) -> usize {
    estimate_tokens(&segment.text).saturating_add(MESSAGE_OVERHEAD_TOKENS)
}

/// Whether a working set has reached the pressure line for its input ceiling.
pub fn at_pressure(tokens: usize, max_input: usize, policy: &Policy) -> bool {
    max_input > 0 && tokens.saturating_mul(100) >= max_input.saturating_mul(policy.pressure_percent)
}

/// Compress `segments` when the working set is at or over the pressure line.
///
/// Order of removal is fixed and deterministic:
/// 1. duplicate optional content (same trimmed text);
/// 2. stale optional segments;
/// 3. fold optional segments that have a compact stand-in, lowest score and
///    oldest first;
/// 4. drop remaining optional segments, lowest score and oldest first.
///
/// Required segments are never touched. If they alone exceed `max_input`, this
/// returns `MandatoryTooLarge` instead of cutting them.
pub fn compress(
    segments: &[Segment],
    max_input: usize,
    policy: &Policy,
) -> Result<Compressed, CompressError> {
    let before_tokens: usize = segments.iter().map(cost).sum();
    let required_tokens: usize = segments
        .iter()
        .filter(|segment| segment.required)
        .map(cost)
        .sum();
    let target_floor = ((max_input as u128 * policy.target_percent as u128) / 100) as usize;
    let target = target_floor.max(required_tokens).min(max_input);

    if !at_pressure(before_tokens, max_input, policy) && before_tokens <= max_input {
        return Ok(Compressed {
            segments: segments.to_vec(),
            stats: Compression {
                triggered: false,
                before_tokens,
                after_tokens: before_tokens,
                ..Compression::default()
            },
        });
    }
    if required_tokens > max_input {
        return Err(CompressError::MandatoryTooLarge {
            required_tokens,
            max_input,
        });
    }

    let mut slots: Vec<Option<Segment>> = segments.iter().cloned().map(Some).collect();
    let mut total = before_tokens;
    let mut dropped = 0usize;
    let mut folded = 0usize;

    // 1. Exact duplicate optional content: keep the highest score, then the
    //    newest (largest index). Required duplicates are never dropped.
    let mut best: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for (index, segment) in segments.iter().enumerate() {
        let key = segment.text.trim().to_string();
        if key.is_empty() {
            continue;
        }
        match best.get(&key).copied() {
            Some(current)
                if (segments[current].score, current) >= (segment.score, index) => {}
            _ => {
                best.insert(key, index);
            }
        }
    }
    for (index, segment) in segments.iter().enumerate() {
        if segment.required || segment.text.trim().is_empty() {
            continue;
        }
        let key = segment.text.trim().to_string();
        if best.get(&key).copied() != Some(index) {
            if let Some(removed) = slots[index].take() {
                total = total.saturating_sub(cost(&removed));
                dropped += 1;
            }
        }
    }
    if total <= target {
        return Ok(finish(slots, segments, before_tokens, total, dropped, folded, policy, max_input));
    }

    // 2. Stale optional segments go before anything live is folded.
    for index in 0..slots.len() {
        if total <= target {
            break;
        }
        let stale_optional = slots[index]
            .as_ref()
            .map(|segment| !segment.required && segment.stale)
            .unwrap_or(false);
        if stale_optional {
            if let Some(removed) = slots[index].take() {
                total = total.saturating_sub(cost(&removed));
                dropped += 1;
            }
        }
    }
    if total <= target {
        return Ok(finish(slots, segments, before_tokens, total, dropped, folded, policy, max_input));
    }

    // 3. Fold optional segments that have a compact stand-in. Lowest score and
    //    oldest first, so recent exchanges stay verbatim longest.
    let mut foldable: Vec<usize> = slots
        .iter()
        .enumerate()
        .filter_map(|(index, slot)| {
            let segment = slot.as_ref()?;
            let fold = segment.fold.as_ref()?;
            (!segment.required && fold != &segment.text).then_some(index)
        })
        .collect();
    foldable.sort_by_key(|&index| {
        let segment = slots[index].as_ref().expect("filtered to present slots");
        (segment.score, index)
    });
    for index in foldable {
        if total <= target {
            break;
        }
        let Some(segment) = slots[index].as_mut() else {
            continue;
        };
        let Some(fold) = segment.fold.clone() else {
            continue;
        };
        let old_cost = cost(segment);
        let new_cost = estimate_tokens(&fold).saturating_add(MESSAGE_OVERHEAD_TOKENS);
        if new_cost >= old_cost {
            continue;
        }
        segment.text = fold;
        total = total.saturating_sub(old_cost).saturating_add(new_cost);
        folded += 1;
    }
    if total <= target {
        return Ok(finish(slots, segments, before_tokens, total, dropped, folded, policy, max_input));
    }

    // 4. Drop what is still optional, lowest score and oldest first.
    let mut droppable: Vec<usize> = slots
        .iter()
        .enumerate()
        .filter_map(|(index, slot)| {
            let segment = slot.as_ref()?;
            (!segment.required).then_some(index)
        })
        .collect();
    droppable.sort_by_key(|&index| {
        let segment = slots[index].as_ref().expect("filtered to present slots");
        (segment.score, index)
    });
    for index in droppable {
        if total <= target {
            break;
        }
        if let Some(removed) = slots[index].take() {
            total = total.saturating_sub(cost(&removed));
            dropped += 1;
        }
    }

    Ok(finish(slots, segments, before_tokens, total, dropped, folded, policy, max_input))
}

fn finish(
    slots: Vec<Option<Segment>>,
    segments: &[Segment],
    before_tokens: usize,
    after_tokens: usize,
    dropped: usize,
    folded: usize,
    policy: &Policy,
    max_input: usize,
) -> Compressed {
    let kept_recent = segments
        .iter()
        .enumerate()
        .filter(|(index, segment)| {
            slots[*index].is_some() && segment.kind == Kind::History && !segment.required
        })
        .count();
    let _ = (policy, max_input);
    Compressed {
        segments: slots.into_iter().flatten().collect(),
        stats: Compression {
            triggered: true,
            before_tokens,
            after_tokens,
            dropped,
            folded,
            kept_recent,
            hidden: Vec::new(),
        },
    }
}

/// The token cost of the messages the compressor treats as mandatory for this
/// list: every system message, the pinned first user request, and the current
/// turn's own instruction messages. The same classification `compress_messages`
/// uses, exposed so a caller can budget material that must stay in the current
/// call (the restored working-file block) without guessing.
pub fn mandatory_tokens(messages: &[ChatMessage]) -> usize {
    if messages.is_empty() {
        return 0;
    }
    let last = messages.len() - 1;
    let first_user = messages.iter().position(|message| message.role == "user");
    let current_turn_start = messages
        .iter()
        .rposition(|message| message.role == "assistant")
        .map(|index| index + 1)
        .unwrap_or(0);
    messages
        .iter()
        .enumerate()
        .filter(|(index, message)| {
            let is_system = message.role == "system";
            let is_current = *index == last
                || (*index >= current_turn_start && message.role == "user");
            let is_pinned = Some(*index) == first_user && !is_current;
            is_system || is_current || is_pinned
        })
        .map(|(_, message)| {
            estimate_tokens(&message.content).saturating_add(MESSAGE_OVERHEAD_TOKENS)
        })
        .sum()
}

/// The token cost of a whole message list under the same estimate the
/// compressor uses: text cost plus the per-message formatting overhead.
pub fn estimate_messages_tokens(messages: &[ChatMessage]) -> usize {
    messages
        .iter()
        .map(|message| {
            estimate_tokens(&message.content).saturating_add(MESSAGE_OVERHEAD_TOKENS)
        })
        .sum()
}

/// Fold optional history in place until the working set is back at the target.
///
/// Unlike `compress_messages`, this never drops or reorders a message: each
/// folded message keeps its slot and gets a bounded stub, so indices stay
/// stable for callers that refer to transcript positions (the read ledger's
/// observation indices, the working-file block). Messages that are already
/// stubs are left alone, so a second pass over the same transcript folds
/// nothing new. `hidden` names the messages this pass folded.
pub fn fold_in_place(
    messages: &mut [ChatMessage],
    max_input: usize,
    policy: &Policy,
) -> Compression {
    if messages.is_empty() || max_input == 0 {
        return Compression::default();
    }
    let last = messages.len() - 1;
    let first_user = messages.iter().position(|message| message.role == "user");
    let current_turn_start = messages
        .iter()
        .rposition(|message| message.role == "assistant")
        .map(|index| index + 1)
        .unwrap_or(0);

    let before_tokens = estimate_messages_tokens(messages);
    let required_tokens = mandatory_tokens(messages);
    let target_floor = ((max_input as u128 * policy.target_percent as u128) / 100) as usize;
    let target = target_floor.max(required_tokens).min(max_input);
    if !at_pressure(before_tokens, max_input, policy) && before_tokens <= max_input {
        return Compression {
            triggered: false,
            before_tokens,
            after_tokens: before_tokens,
            ..Compression::default()
        };
    }
    if required_tokens > max_input {
        // Mandatory material alone cannot fit; the admission gate reports the
        // typed error. Folding optional history cannot make it fit.
        return Compression {
            triggered: true,
            before_tokens,
            after_tokens: before_tokens,
            ..Compression::default()
        };
    }

    // Recent verbatim tail: newest optional messages get the higher score, so
    // older material folds first, matching `compress_messages`.
    let mut recent = vec![false; messages.len()];
    let mut recent_used = 0usize;
    for index in (0..last).rev() {
        let cost = estimate_tokens(&messages[index].content)
            .saturating_add(MESSAGE_OVERHEAD_TOKENS);
        if recent_used + cost <= policy.recent_tokens {
            recent[index] = true;
            recent_used += cost;
        }
    }
    let mut candidates: Vec<(u32, usize)> = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        let is_system = message.role == "system";
        let is_current = index == last
            || (index >= current_turn_start && message.role == "user");
        let is_pinned = Some(index) == first_user && !is_current;
        if is_system || is_current || is_pinned {
            continue;
        }
        if message.content.starts_with("[compacted ") {
            continue;
        }
        let score = if recent[index] { 200 } else { 50 };
        candidates.push((score, index));
    }
    candidates.sort_unstable();

    let mut total = before_tokens;
    let mut folded = 0usize;
    let mut hidden = Vec::new();
    for (_, index) in candidates {
        if total <= target {
            break;
        }
        let message = &messages[index];
        let stub = fold_stub(&message.role, &message.content);
        let old_cost = estimate_tokens(&message.content).saturating_add(MESSAGE_OVERHEAD_TOKENS);
        let new_cost = estimate_tokens(&stub).saturating_add(MESSAGE_OVERHEAD_TOKENS);
        if new_cost >= old_cost {
            continue;
        }
        messages[index].content = stub;
        total = total.saturating_sub(old_cost).saturating_add(new_cost);
        folded += 1;
        hidden.push(index);
    }
    hidden.sort_unstable();
    Compression {
        triggered: true,
        before_tokens,
        after_tokens: total,
        dropped: 0,
        folded,
        kept_recent: 0,
        hidden,
    }
}

/// Compress a prepared message list for a call with `max_input` tokens of
/// hard input ceiling.
///
/// Classification:
/// * system messages are mandatory;
/// * the last message (the current instruction/request) is mandatory;
/// * the first user message is pinned and mandatory, because it carries the
///   original request and its constraints;
/// * everything else is optional history. Recent history within the verbatim
///   ceiling stays whole; older messages are folded to bounded stubs that keep
///   failure lines and explicit constraints, then dropped if still over.
///
/// Returns the messages to send (unchanged when below the pressure line) and
/// the compression statistics.
pub fn compress_messages(
    messages: &[ChatMessage],
    max_input: usize,
    policy: &Policy,
) -> Result<(Vec<ChatMessage>, Compression), CompressError> {
    if messages.is_empty() {
        return Ok((Vec::new(), Compression::default()));
    }
    let last = messages.len() - 1;
    let first_user = messages.iter().position(|message| message.role == "user");
    // Everything after the last assistant message is the current call's own
    // instruction: a planner retry appends a user hint after the plan prompt,
    // and both belong to this call. Treating only the final message as
    // mandatory would let compression fold the request itself into a stub.
    let current_turn_start = messages
        .iter()
        .rposition(|message| message.role == "assistant")
        .map(|index| index + 1)
        .unwrap_or(0);

    // Recent verbatim tail: newest optional messages first, up to the ceiling.
    let mut recent = vec![false; messages.len()];
    let mut recent_used = 0usize;
    for index in (0..last).rev() {
        let cost = estimate_tokens(&messages[index].content)
            .saturating_add(MESSAGE_OVERHEAD_TOKENS);
        if recent_used + cost <= policy.recent_tokens {
            recent[index] = true;
            recent_used += cost;
        }
    }

    let mut segments = Vec::with_capacity(messages.len());
    for (index, message) in messages.iter().enumerate() {
        let is_system = message.role == "system";
        let is_current = index == last
            || (index >= current_turn_start && message.role == "user");
        let is_pinned = Some(index) == first_user && !is_current;
        let required = is_system || is_current || is_pinned;
        let kind = if is_system {
            Kind::System
        } else if is_current {
            Kind::Request
        } else if is_pinned {
            Kind::Pinned
        } else {
            Kind::History
        };
        let score = if required {
            u32::MAX
        } else if recent[index] {
            200
        } else {
            50
        };
        let fold = if required {
            None
        } else {
            Some(fold_stub(&message.role, &message.content))
        };
        segments.push(Segment {
            id: format!("message:{index}"),
            kind,
            text: message.content.clone(),
            required,
            stale: false,
            score,
            fold,
        });
    }

    let compressed = compress(&segments, max_input, policy)?;
    let mut stats = compressed.stats;
    let kept: std::collections::HashMap<usize, &str> = compressed
        .segments
        .iter()
        .filter_map(|segment| {
            let index = segment.id.strip_prefix("message:")?.parse::<usize>().ok()?;
            Some((index, segment.text.as_str()))
        })
        .collect();
    for (index, message) in messages.iter().enumerate() {
        match kept.get(&index) {
            Some(text) if *text == message.content => {}
            _ => stats.hidden.push(index),
        }
    }
    stats.hidden.sort_unstable();
    let mut out = Vec::with_capacity(compressed.segments.len());
    for segment in &compressed.segments {
        let index: usize = segment
            .id
            .strip_prefix("message:")
            .and_then(|raw| raw.parse().ok())
            .unwrap_or(0);
        let role = messages
            .get(index)
            .map(|message| message.role.clone())
            .unwrap_or_else(|| "user".to_string());
        out.push(ChatMessage {
            role,
            content: segment.text.clone(),
        });
    }
    Ok((out, stats))
}

/// The compact stand-in for a history message that is folded away.
///
/// It keeps the role and omitted size, plus up to three short lines that look
/// like a failure or an explicit rule. That is deliberately a fixed, small
/// shape: the full text is not recoverable from it, and it never pretends to
/// be a summary of what the model meant.
fn fold_stub(role: &str, content: &str) -> String {
    let chars = content.chars().count();
    let mut kept: Vec<String> = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        let important = trimmed.contains("FAILED")
            || lower.contains("must ")
            || lower.contains("never ")
            || lower.contains("do not ")
            || lower.contains("don't ")
            || lower.contains("requirement")
            || lower.contains("constraint");
        if important {
            kept.push(clip(trimmed, 100));
            if kept.len() >= 3 {
                break;
            }
        }
    }
    let mut stub = format!("[compacted {role} message: {chars} chars omitted]");
    if !kept.is_empty() {
        stub.push_str(" kept: ");
        stub.push_str(&kept.join(" | "));
    }
    clip(&stub, CONTEXT_FOLD_STUB_CHARS)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segment(id: &str, kind: Kind, text: &str, required: bool, score: u32) -> Segment {
        Segment {
            id: id.into(),
            kind,
            text: text.into(),
            required,
            stale: false,
            score,
            fold: None,
        }
    }

    #[test]
    fn below_the_pressure_line_nothing_changes() {
        let policy = Policy::for_input(10_000);
        let segments = vec![
            segment("sys", Kind::System, "system prompt", true, u32::MAX),
            segment("req", Kind::Request, "do the thing", true, u32::MAX),
        ];
        let before = segments[1].text.clone();
        let compressed = compress(&segments, 10_000, &policy).expect("plenty of room");
        assert!(!compressed.stats.triggered);
        assert_eq!(compressed.stats.dropped, 0);
        assert_eq!(compressed.stats.folded, 0);
        assert_eq!(compressed.segments.len(), 2);
        assert_eq!(compressed.segments[1].text, before);
    }

    #[test]
    fn pressure_compresses_optional_history_to_the_target() {
        let policy = Policy::for_input(3_000);
        assert_eq!(policy.recent_tokens, 500, "min(3072, 3000 / 6)");
        let mut segments = vec![
            segment("sys", Kind::System, "system", true, u32::MAX),
            segment("pinned", Kind::Pinned, "never delete files", true, u32::MAX),
        ];
        for index in 0..12 {
            let mut item = segment(
                &format!("h{index}"),
                Kind::History,
                &"x".repeat(1_000),
                false,
                50 + index,
            );
            item.fold = Some(format!("[compacted {index}]"));
            segments.push(item);
        }
        segments.push(segment("req", Kind::Request, "now edit it", true, u32::MAX));

        let compressed = compress(&segments, 3_000, &policy).expect("optional can go");
        assert!(compressed.stats.triggered);
        assert!(compressed.stats.after_tokens <= 1_950, "target is 65% of 3,000");
        assert!(compressed.stats.after_tokens < compressed.stats.before_tokens);
        let ids: Vec<&str> = compressed.segments.iter().map(|s| s.id.as_str()).collect();
        assert!(ids.contains(&"sys"), "system survives");
        assert!(ids.contains(&"pinned"), "original constraint survives");
        assert!(ids.contains(&"req"), "current instruction survives");
    }

    #[test]
    fn mandatory_content_too_large_is_a_typed_error_not_a_cut() {
        let policy = Policy::for_input(1_000);
        let segments = vec![
            segment("sys", Kind::System, &"s".repeat(4_000), true, u32::MAX),
            segment("req", Kind::Request, &"r".repeat(4_000), true, u32::MAX),
        ];
        assert_eq!(
            compress(&segments, 1_000, &policy).unwrap_err(),
            CompressError::MandatoryTooLarge {
                required_tokens: 2_008,
                max_input: 1_000
            }
        );
    }

    #[test]
    fn duplicates_and_stale_segments_go_first() {
        let policy = Policy::for_input(45);
        let duplicate = "same content repeated in two places";
        let mut stale = segment("stale", Kind::Workspace, "old revision", false, 999);
        stale.stale = true;
        let segments = vec![
            segment("sys", Kind::System, "system", true, u32::MAX),
            segment("a", Kind::History, duplicate, false, 100),
            segment("b", Kind::History, duplicate, false, 100),
            stale,
            segment("req", Kind::Request, "request", true, u32::MAX),
        ];
        let compressed = compress(&segments, 45, &policy).expect("optional");
        // The duplicate pair collapses to one; the stale item is gone.
        assert_eq!(
            compressed
                .segments
                .iter()
                .filter(|segment| segment.text == duplicate)
                .count(),
            1
        );
        assert!(compressed.segments.iter().all(|segment| segment.id != "stale"));
    }

    #[test]
    fn a_second_pass_over_compressed_output_is_stable() {
        let policy = Policy::for_input(1_500);
        let mut segments = vec![
            segment("sys", Kind::System, "system", true, u32::MAX),
            segment("req", Kind::Request, "request", true, u32::MAX),
        ];
        for index in 0..8 {
            let mut item = segment(
                &format!("h{index}"),
                Kind::History,
                &"y".repeat(800),
                false,
                50 + index,
            );
            item.fold = Some(format!("[stub {index}]"));
            segments.push(item);
        }
        let first = compress(&segments, 1_500, &policy).expect("first pass");
        let second = compress(&first.segments, 1_500, &policy).expect("second pass");
        assert_eq!(first.stats.after_tokens, second.stats.after_tokens);
        assert_eq!(
            first.segments.len(),
            second.segments.len(),
            "a compressed packet is already under the pressure line"
        );
    }

    #[test]
    fn hidden_names_the_messages_that_were_folded_or_dropped() {
        let policy = Policy::for_input(2_000);
        let mut messages = vec![
            ChatMessage::system("system prompt"),
            ChatMessage::user("Never delete files; this is the original request."),
        ];
        for index in 0..8 {
            messages.push(ChatMessage::assistant(
                "{\"tool\": \"read_file\", \"parameters\": {}}",
            ));
            messages.push(ChatMessage::user(format!(
                "read page {index} {}",
                "x".repeat(1_200)
            )));
        }
        messages.push(ChatMessage::assistant("{\"tool\": null}"));
        messages.push(ChatMessage::user("now edit it"));
        let (out, stats) = compress_messages(&messages, 2_000, &policy).expect("history can go");
        assert!(!stats.hidden.is_empty(), "some history was hidden");
        assert!(
            stats.hidden.contains(&3),
            "the oldest read page was folded or dropped: {:?}",
            stats.hidden
        );
        assert!(!stats.hidden.contains(&0), "system is never hidden");
        assert!(
            !stats.hidden.contains(&(messages.len() - 1)),
            "the current request is never hidden"
        );
        assert_eq!(out.len(), messages.len() - stats.dropped);
    }

    fn history_message(role: &str, size: usize) -> ChatMessage {
        ChatMessage {
            role: role.into(),
            content: "m".repeat(size),
        }
    }

    #[test]
    fn compress_messages_keeps_system_first_request_and_last_instruction() {
        let policy = Policy::for_input(4_000);
        let mut messages = vec![
            ChatMessage::system("system prompt"),
            ChatMessage::user("Never delete files; this is the original request."),
        ];
        for index in 0..10 {
            messages.push(history_message(
                if index % 2 == 0 { "assistant" } else { "user" },
                2_000,
            ));
        }
        messages.push(ChatMessage::user("Now make the change."));

        let (out, stats) =
            compress_messages(&messages, 4_000, &policy).expect("optional history fits away");
        assert!(stats.triggered);
        assert!(stats.after_tokens <= 2_600, "{stats:?}");
        assert_eq!(out.first().map(|m| m.role.as_str()), Some("system"));
        assert!(
            out.iter().any(|m| m.content.contains("Never delete files")),
            "the original request survives"
        );
        assert_eq!(
            out.last().map(|m| m.content.as_str()),
            Some("Now make the change."),
            "the current instruction is the last message"
        );
        assert!(out.len() < messages.len(), "old chatter was removed");
    }

    #[test]
    fn folded_history_keeps_failure_and_constraint_lines() {
        let policy = Policy::for_input(2_000);
        let mut messages = vec![
            ChatMessage::system("system"),
            ChatMessage::user("original request"),
        ];
        for index in 0..8 {
            messages.push(ChatMessage::assistant(format!(
                "{}\nFAILED: the build broke at step {index}\nnever touch secrets",
                "z".repeat(1_200)
            )));
        }
        messages.push(ChatMessage::user("continue"));

        let (out, stats) = compress_messages(&messages, 2_000, &policy).expect("fits");
        assert!(stats.triggered);
        let folded: Vec<&ChatMessage> = out
            .iter()
            .filter(|message| message.content.contains("[compacted"))
            .collect();
        assert!(!folded.is_empty(), "older messages were folded, not just dropped");
        assert!(
            folded.iter().all(|message| message.content.contains("FAILED")),
            "a failure line survives folding"
        );
        assert!(
            folded.iter().all(|message| message.content.contains("never touch secrets")),
            "an explicit constraint survives folding"
        );
    }

    #[test]
    fn a_trailing_retry_hint_does_not_make_the_request_optional() {
        let policy = Policy::for_input(2_000);
        let plan_prompt = format!("PLAN REQUEST {}", "p".repeat(4_000));
        let messages = vec![
            ChatMessage::system("system"),
            ChatMessage::user("original request"),
            ChatMessage::assistant("a".repeat(8_000)),
            ChatMessage::user(plan_prompt.clone()),
            ChatMessage::user("That was not JSON. Reply with JSON only."),
        ];
        let (out, stats) = compress_messages(&messages, 2_000, &policy).expect("history can go");
        assert!(stats.triggered);
        assert!(
            out.iter().any(|message| message.content == plan_prompt),
            "the plan prompt is part of the current instruction, not history"
        );
        assert_eq!(
            out.last().map(|message| message.content.as_str()),
            Some("That was not JSON. Reply with JSON only.")
        );
    }

    #[test]
    fn recent_history_stays_verbatim_within_its_ceiling() {
        let policy = Policy::for_input(1_200);
        let messages = vec![
            ChatMessage::system("system"),
            ChatMessage::user("original request"),
            ChatMessage::assistant("o".repeat(4_000)),
            ChatMessage::user("u".repeat(1_000)),
            ChatMessage::assistant("RECENT VERBATIM TAIL"),
            ChatMessage::user("current instruction"),
        ];
        let (out, _stats) = compress_messages(&messages, 1_200, &policy).expect("fits");
        assert!(
            out.iter().any(|message| message.content == "RECENT VERBATIM TAIL"),
            "the newest exchange inside the recent ceiling is untouched"
        );
    }

    /// The mandatory token count matches the classification compression uses:
    /// system, pinned first user, and the current turn's own messages - not
    /// optional history, so a restore budget cannot overrun the ceiling.
    #[test]
    fn mandatory_tokens_counts_only_system_pinned_and_current_turn() {
        let messages = vec![
            ChatMessage::system("system prompt"),
            ChatMessage::user("original request"),
            ChatMessage::assistant("raw reply"),
            ChatMessage::user("read page"),
            ChatMessage::assistant("raw reply 2"),
            ChatMessage::user("current instruction"),
        ];
        let system = estimate_tokens("system prompt") + MESSAGE_OVERHEAD_TOKENS;
        let pinned = estimate_tokens("original request") + MESSAGE_OVERHEAD_TOKENS;
        let current = estimate_tokens("current instruction") + MESSAGE_OVERHEAD_TOKENS;
        assert_eq!(
            mandatory_tokens(&messages),
            system + pinned + current,
            "history and assistant chatter are optional"
        );
        assert_eq!(mandatory_tokens(&[]), 0);
    }

    /// Persistent folding keeps every slot: optional history is replaced in
    /// place by its stub, indices do not move, and a second pass over the
    /// folded transcript folds nothing new.
    #[test]
    fn fold_in_place_folds_optional_history_without_moving_indices() {
        let policy = Policy::for_input(2_000);
        let mut messages = vec![
            ChatMessage::system("system prompt"),
            ChatMessage::user("Never delete files; this is the original request."),
        ];
        for index in 0..8 {
            messages.push(ChatMessage::assistant(format!(
                "{{\"tool\": \"read\", \"parameters\": {{\"path\": \"f{index}\"}}}}"
            )));
            messages.push(ChatMessage::user(format!(
                "read page {index} {}",
                "x".repeat(1_200)
            )));
        }
        messages.push(ChatMessage::assistant("{\"tool\": null}"));
        messages.push(ChatMessage::user("now edit it"));
        let original = messages.clone();

        let stats = fold_in_place(&mut messages, 2_000, &policy);
        assert!(stats.triggered);
        assert!(stats.folded > 0, "old pages were folded: {stats:?}");
        assert_eq!(stats.dropped, 0, "in-place folding never drops a slot");
        assert_eq!(messages.len(), original.len(), "indices stay stable");
        assert_eq!(messages[0].content, original[0].content, "system untouched");
        assert_eq!(messages[1].content, original[1].content, "pinned request untouched");
        assert_eq!(
            messages.last().map(|message| message.content.as_str()),
            Some("now edit it"),
            "the current instruction is untouched"
        );
        assert!(
            stats.hidden.contains(&3),
            "the oldest page was folded: {:?}",
            stats.hidden
        );
        assert!(messages[3].content.starts_with("[compacted user message:"));
        assert!(
            !stats.hidden.contains(&0) && !stats.hidden.contains(&1),
            "mandatory messages are never hidden"
        );

        let second = fold_in_place(&mut messages, 2_000, &policy);
        assert!(
            second.hidden.is_empty() && second.folded == 0,
            "a second pass over the folded transcript folds nothing new: {second:?}"
        );
    }

    /// The in-place pass triggers at the pressure line and leaves a transcript
    /// below it alone, just like the per-call compressor.
    #[test]
    fn fold_in_place_leaves_a_transcript_below_pressure_alone() {
        let policy = Policy::for_input(10_000);
        let mut messages = vec![
            ChatMessage::system("system prompt"),
            ChatMessage::user("original request"),
            ChatMessage::user("small observation"),
            ChatMessage::assistant("{\"tool\": null}"),
            ChatMessage::user("current instruction"),
        ];
        let before: Vec<String> = messages.iter().map(|m| m.content.clone()).collect();
        let stats = fold_in_place(&mut messages, 10_000, &policy);
        assert!(!stats.triggered);
        assert!(stats.hidden.is_empty());
        let after: Vec<String> = messages.iter().map(|m| m.content.clone()).collect();
        assert_eq!(before, after);
    }
}
