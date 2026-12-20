//! How much each call in a turn may think, and how much it may generate.
//!
//! The user's chosen effort is **the** level every call runs at. No purpose is
//! silently lowered to `Low` or `Off`, no turn class lowers a plan, and a retry
//! does not raise the level above what the user asked for: the setting means
//! what it says on every call of the turn.
//!
//! `max_tokens` is the total generation cap, thinking included, so the thinking
//! allowance is added on top of the call's output allowance rather than carved
//! out of it. Before this, a repair at the chosen level spent its whole 800
//! tokens deliberating and returned no JSON at all.

use crate::types::{ChatRequest, Purpose};
use jynuu_core::config::{
    ReasoningEffort, MAX_TOKENS_AGENT_NOTE, MAX_TOKENS_DRAFT, MAX_TOKENS_FIND_FILE,
    MAX_TOKENS_PLAN, MAX_TOKENS_REPAIR,
};

/// The thinking and generation budget for one call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallBudget {
    pub effort: ReasoningEffort,
    /// Tokens the call may spend thinking. Derived from the effort so the two
    /// can never disagree.
    pub thinking_budget: usize,
    /// Thinking allowance plus the call's output allowance.
    pub max_tokens: usize,
}

impl CallBudget {
    /// Stamp this budget onto a request.
    pub fn apply(self, request: ChatRequest) -> ChatRequest {
        request
            .with_effort(self.effort)
            .with_thinking_budget(self.thinking_budget)
            .with_max_tokens(self.max_tokens)
    }
}

/// The budget for one call.
///
/// Every call gets the effort the user chose, whatever its purpose is. The
/// output allowance belongs to the purpose; `answer_max_tokens` is the turn's
/// own answer budget, which is the caller's to choose.
pub fn budget_for(
    purpose: Purpose,
    effort: ReasoningEffort,
    answer_max_tokens: usize,
) -> CallBudget {
    let output = match purpose {
        Purpose::Plan | Purpose::Act => MAX_TOKENS_PLAN,
        Purpose::Answer | Purpose::Assess => answer_max_tokens,
        Purpose::Note => MAX_TOKENS_AGENT_NOTE,
        Purpose::Chat => MAX_TOKENS_FIND_FILE,
        Purpose::Repair => MAX_TOKENS_REPAIR,
        Purpose::Draft => MAX_TOKENS_DRAFT,
    };
    let thinking_budget = effort.thinking_budget();
    CallBudget {
        effort,
        thinking_budget,
        max_tokens: output.saturating_add(thinking_budget),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ChatMessage;

    /// The rule this exists for: the user's choice is not a ceiling some calls
    /// ignore. Every purpose, including repair and draft, runs at the level
    /// that was chosen - no purpose has a hard-coded `Low` or `Off`.
    #[test]
    fn every_call_runs_at_the_chosen_effort() {
        let purposes = [
            Purpose::Plan,
            Purpose::Act,
            Purpose::Answer,
            Purpose::Assess,
            Purpose::Note,
            Purpose::Chat,
            Purpose::Repair,
            Purpose::Draft,
        ];
        for effort in ReasoningEffort::all() {
            for purpose in purposes {
                let budget = budget_for(purpose, effort, 16_384);
                assert_eq!(
                    budget.effort, effort,
                    "{purpose:?} must run at the chosen {effort:?}"
                );
                assert_eq!(
                    budget.thinking_budget,
                    effort.thinking_budget(),
                    "{purpose:?} must carry the chosen level's thinking budget"
                );
            }
        }
    }

    /// Thinking and output share `max_tokens`, so the output allowance sits on
    /// top of the thinking budget. A chosen level must never starve the JSON or
    /// the file body it was chosen to produce.
    #[test]
    fn thinking_is_added_on_top_of_the_output_allowance() {
        let answer = 1_024;
        for effort in ReasoningEffort::all() {
            for purpose in [
                Purpose::Plan,
                Purpose::Act,
                Purpose::Answer,
                Purpose::Note,
                Purpose::Chat,
                Purpose::Repair,
                Purpose::Draft,
            ] {
                let budget = budget_for(purpose, effort, answer);
                let output = match purpose {
                    Purpose::Plan | Purpose::Act => MAX_TOKENS_PLAN,
                    Purpose::Answer | Purpose::Assess => answer,
                    Purpose::Note => MAX_TOKENS_AGENT_NOTE,
                    Purpose::Chat => MAX_TOKENS_FIND_FILE,
                    Purpose::Repair => MAX_TOKENS_REPAIR,
                    Purpose::Draft => MAX_TOKENS_DRAFT,
                };
                assert_eq!(
                    budget.max_tokens,
                    output + effort.thinking_budget(),
                    "{purpose:?}/{effort:?}: the output allowance must be on top of thinking"
                );
                assert!(
                    budget.max_tokens > budget.thinking_budget,
                    "{purpose:?}/{effort:?}: no room is left for output"
                );
            }
        }
    }

    /// Applying a budget must actually reach the request - the fields exist to
    /// be read by the engine, not to be documented.
    #[test]
    fn applying_a_budget_reaches_the_request() {
        let budget = budget_for(Purpose::Plan, ReasoningEffort::Xhigh, 16_384);
        let request = budget.apply(ChatRequest::new(Purpose::Plan, vec![ChatMessage::user("hi")]));
        assert_eq!(request.reasoning_effort, budget.effort);
        assert_eq!(request.thinking_budget, Some(budget.thinking_budget));
        assert_eq!(request.max_tokens, budget.max_tokens);
    }
}
