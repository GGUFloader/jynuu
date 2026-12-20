//! How much of the fitted window one call can actually put to use.
//!
//! The engine has one sequence (`-np 1`), so its whole `-c` is the call's
//! window. A call still has to pay for what it will generate, once, and for a
//! small safety margin at the end. What remains is the hard input ceiling.
//! Optional material aims below a share of that ceiling; mandatory content
//! may use the rest of it but never cross it.

use jynuu_core::config::{
    CONTEXT_MARGIN_DIVISOR, CONTEXT_MARGIN_MAX, CONTEXT_MARGIN_MIN, CONTEXT_TARGET_PERCENT,
};
use jynuu_llm::{CallBudget, Measurement, WindowInfo};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetError {
    /// The window is too small to hold both the call's generation and the
    /// safety margin, leaving no room for an input.
    NoInputRoom,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Envelope {
    /// Tokens kept free at the end of the window for formatting and safety.
    pub margin: usize,
    /// Hard ceiling for the input: `W - effective_generation - margin`.
    pub max_input: usize,
    /// Aim for optional material: `min(normal_target, 65% of max_input)`.
    pub target: usize,
}

/// What the gate says about the measured input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admission {
    /// The measured input is inside the hard ceiling.
    Fits,
    /// The measured input is over the ceiling and must be packed smaller.
    Repack,
    /// There is no valid input capacity at all.
    Stop,
}

/// The safety margin for a window: `clamp(ceil(W / 16), 512, 2,048)`.
pub fn margin_for(window: usize) -> usize {
    window
        .div_ceil(CONTEXT_MARGIN_DIVISOR)
        .clamp(CONTEXT_MARGIN_MIN, CONTEXT_MARGIN_MAX)
}

/// The effective single-sequence window after the requested, fitted and
/// trained caps.
pub fn effective_window(
    requested: usize,
    fitted: usize,
    trained: Option<usize>,
    per_sequence: usize,
) -> usize {
    requested
        .min(fitted)
        .min(trained.unwrap_or(usize::MAX))
        .min(per_sequence)
}

/// The envelope of a reported window for one call.
pub fn envelope(
    window: WindowInfo,
    effective_generation: usize,
    normal_target: usize,
) -> Result<Envelope, BudgetError> {
    let fitted = effective_window(
        window.requested as usize,
        window.fitted as usize,
        window.trained.map(|trained| trained as usize),
        window.per_sequence as usize,
    );
    envelope_tokens(fitted, effective_generation, normal_target)
}

/// The envelope for one call's budget, using `budget.max_tokens` as the
/// effective generation, since it already includes the thinking allowance.
pub fn envelope_for_budget(
    window: WindowInfo,
    budget: &CallBudget,
    normal_target: usize,
) -> Result<Envelope, BudgetError> {
    envelope(window, budget.max_tokens, normal_target)
}

/// Gate a measured input against the call's hard input ceiling. The optional
/// target is deliberately not a gate: mandatory content may use all of it.
pub fn admit(measurement: &Measurement, envelope: &Envelope) -> Admission {
    if envelope.max_input == 0 {
        Admission::Stop
    } else if measurement.tokens <= envelope.max_input {
        Admission::Fits
    } else {
        Admission::Repack
    }
}

fn envelope_tokens(
    window: usize,
    effective_generation: usize,
    normal_target: usize,
) -> Result<Envelope, BudgetError> {
    let margin = margin_for(window);
    let reserved = effective_generation
        .checked_add(margin)
        .ok_or(BudgetError::NoInputRoom)?;
    let max_input = window.checked_sub(reserved).ok_or(BudgetError::NoInputRoom)?;
    if max_input == 0 {
        return Err(BudgetError::NoInputRoom);
    }
    let pressure_cap = ((max_input as u128 * CONTEXT_TARGET_PERCENT as u128) / 100) as usize;
    let target = normal_target.min(pressure_cap);
    Ok(Envelope {
        margin,
        max_input,
        target,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use jynuu_core::config::{MAX_TOKENS, MAX_TOKENS_DRAFT, ReasoningEffort};
    use jynuu_llm::{budget_for, InferenceEngine, Purpose};

    fn window(per_sequence: u32) -> WindowInfo {
        WindowInfo {
            requested: 32_768,
            fitted: 32_768,
            trained: Some(32_768),
            per_sequence,
            engine_revision: 1,
        }
    }

    #[test]
    fn the_margin_grows_then_clamps() {
        assert_eq!(margin_for(1_024), 512);
        assert_eq!(margin_for(16_384), 1_024);
        assert_eq!(margin_for(32_768), 2_048);
        assert_eq!(margin_for(65_536), 2_048);
    }

    #[test]
    fn a_draft_reserves_its_real_generation_and_margin() {
        let budget = budget_for(Purpose::Draft, ReasoningEffort::Xhigh, MAX_TOKENS);
        assert_eq!(budget.max_tokens, 14_048, "12,000 output + 2,048 thinking");
        let envelope = envelope_for_budget(window(32_768), &budget, MAX_TOKENS_DRAFT)
            .expect("a 32k draft has room");
        assert_eq!(envelope.margin, 2_048);
        assert_eq!(envelope.max_input, 16_672);
        assert_eq!(envelope.target, 10_836);
    }

    #[test]
    fn a_16k_window_leaves_a_small_but_real_input() {
        let budget = budget_for(Purpose::Draft, ReasoningEffort::Xhigh, MAX_TOKENS);
        let envelope =
            envelope(window(16_384), budget.max_tokens, MAX_TOKENS_DRAFT).expect("a 16k draft has room");
        assert_eq!(envelope.margin, 1_024);
        assert_eq!(envelope.max_input, 1_312);
        assert_eq!(envelope.target, 852);
    }

    #[test]
    fn an_answer_uses_the_answer_budget_not_the_draft_budget() {
        let budget = budget_for(Purpose::Answer, ReasoningEffort::Xhigh, MAX_TOKENS);
        assert_eq!(budget.max_tokens, 18_432, "16,384 output + 2,048 thinking");
        let envelope =
            envelope(window(32_768), budget.max_tokens, 8_192).expect("a 32k answer has room");
        assert_eq!(envelope.margin, 2_048);
        assert_eq!(envelope.max_input, 12_288);
        assert_eq!(envelope.target, 7_987);
    }

    #[test]
    fn a_window_that_only_holds_generation_has_no_input_room() {
        assert_eq!(
            envelope(window(8_192), 8_192, 6_144),
            Err(BudgetError::NoInputRoom)
        );
        assert_eq!(
            envelope_tokens(usize::MAX, usize::MAX, 1),
            Err(BudgetError::NoInputRoom)
        );
    }

    #[test]
    fn the_effective_window_is_the_smallest_cap() {
        assert_eq!(
            effective_window(32768, 24576, Some(16384), 24576),
            16384
        );
        assert_eq!(effective_window(32768, 32768, None, 8192), 8192);
    }

    fn measured(tokens: usize, revision: u64) -> Measurement {
        Measurement {
            tokens,
            method: jynuu_llm::CountMethod::Exact,
            engine_revision: revision,
        }
    }

    #[test]
    fn context_admission_stops_at_the_exact_input_ceiling() {
        let envelope = envelope(window(32_768), 14_048, 12_288).expect("a 32k envelope");
        assert_eq!(envelope.max_input, 16_672);
        assert_eq!(admit(&measured(16_672, 1), &envelope), Admission::Fits);
        assert_eq!(admit(&measured(16_673, 1), &envelope), Admission::Repack);
        assert_ne!(admit(&measured(16_673, 1), &envelope), Admission::Fits);
    }

    #[test]
    fn context_admission_counts_body_and_template_together() {
        let envelope = envelope(window(32_768), 14_048, 16_672).expect("a 32k envelope");
        let body = 16_500usize;
        let template_and_tools = 300usize;
        let total = body + template_and_tools;
        assert_eq!(total, 16_800);
        assert_eq!(admit(&measured(total, 1), &envelope), Admission::Repack);
    }

    #[test]
    fn context_admission_rejects_a_stale_engine_revision() {
        use jynuu_llm::{MeasuredRequest, PreparedRequest, Purpose};
        let engine = jynuu_llm::MockEngine::new();
        let request = jynuu_llm::ChatRequest::new(
            Purpose::Chat,
            vec![jynuu_llm::ChatMessage::user("hello")],
        );
        let prepared: PreparedRequest = engine.prepare(request, false);
        let stale = measured(1, prepared.engine_revision() + 1);
        assert!(MeasuredRequest::new(prepared, stale).is_err());
    }
}
