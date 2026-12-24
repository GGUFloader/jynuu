//! Reading the shared prefix into the engine before anyone asks.
//!
//! Every call in a turn opens with the same system message: the preset's
//! persona plus the tool catalog. On a 35B MoE with its experts on the host
//! that constant is ~3k tokens, and the engine reads it at ~156 tok/s - 22 s of
//! silence before the first token of the first turn after a model load. Every
//! later call in the session reuses it and prefills only its own tail (~550
//! tokens, ~3 s), which is why the stall is a *cold* cost and not a per-message
//! one.
//!
//! So the cost is real but it is paid at the wrong moment: after the user
//! pressed Enter, with nothing on screen. This module reads the same prefix
//! into the engine's prompt cache as soon as the model reports ready, while the
//! window still says "loading". A turn that arrives during the warm waits for
//! the prefix it needed anyway, so the worst case is the status quo and the
//! common case is free.
//!
//! Three things have to match for the cache to hit, and all three are properties
//! of the *request*, not of the message:
//!
//! * the **preset**, because it decides the persona and which tools exist;
//! * the **catalog**, because it is the body of the system message;
//! * the **effort**, because `reasoning_effort` and `enable_thinking` reach the
//!   chat template as kwargs and land *inside* the rendered prompt. Measured
//!   against the engine: `xhigh` re-reads 4 tokens, switching to `low` re-reads
//!   all 449. A warm at the wrong level is 22 s spent to warm nothing.

use std::path::Path;
use std::sync::Arc;

use jynuu_core::config::{ReasoningEffort, TurnClass, MAX_TOKENS_PLAN, THINK_BUDGET_CEILING};
use jynuu_core::presets::{self, AgentPreset};
use jynuu_core::Result;
use jynuu_llm::{budget_for, ChatMessage, ChatRequest, InferenceEngine, Purpose};

use crate::planner;
use crate::registry::ToolRegistry;

/// The preset a message typed right now would resolve to, before it is typed.
///
/// The mode is read off the request, so a warm cannot know the next message -
/// but it can know the answer for an empty one, which is what the workspace
/// says on its own. That is the preset the first turn of a session resolves to
/// in the overwhelming majority of cases.
pub fn preset_for(workspace: &Path) -> AgentPreset {
    let resolved = jynuu_core::modes::resolve_mode(workspace, "", None);
    presets::get(&resolved.mode).unwrap_or_else(presets::default_preset)
}

/// The halves of the system message every call in a turn shares.
pub struct Prefix {
    pub preset: AgentPreset,
    pub catalog: String,
    pub tools: Vec<String>,
}

impl Prefix {
    /// The system message itself - the same string `planner::preamble` gives a
    /// real turn, because it *is* `planner::preamble`. The model profile comes
    /// from the engine at the moment the prefix is read, so the warm and the
    /// turn pick the same model adapter.
    pub fn system(
        &self,
        system_prompt: Option<&str>,
        model: &jynuu_core::profile::ModelProfile,
    ) -> String {
        planner::preamble(&self.preset, &self.catalog, system_prompt, &self.tools, model)
    }
}

/// Build the prefix the next turn will open with.
///
/// This mirrors what `Agent::run` does to build `catalog`, deliberately and
/// with the same calls: a prefix assembled a different way is a prefix that
/// does not match, and a warm that misses is 22 s of the user's CPU spent on
/// nothing.
pub fn prefix_for(registry: &ToolRegistry, workspace: &Path) -> Prefix {
    let preset = preset_for(workspace);
    let code_workspace = jynuu_core::modes::workspace_has_code(workspace);
    let allowed_by_preset = preset.allowed_for(code_workspace);
    let blocked_by_preset = preset.blocked_for(code_workspace);
    let allowed = registry.resolve_active_tools(None, allowed_by_preset.as_deref(), &blocked_by_preset);
    Prefix {
        preset,
        catalog: registry.planner_catalog(&allowed),
        tools: allowed,
    }
}

/// The user turn the warm sends. It is never shown and never answered: one
/// token is generated and thrown away. Its only job is to make the engine read
/// the system message above it.
const WARM_TURN: &str = "hello";

/// The level the next turn will *plan* at.
///
/// Every call runs at the effort the user chose, so that is the level the next
/// plan will use whatever the turn's class is. Asking the planner's own budget
/// function keeps this true as that policy changes.
pub fn level_for(ceiling: ReasoningEffort) -> ReasoningEffort {
    budget_for(Purpose::Plan, ceiling, MAX_TOKENS_PLAN).effort
}

/// Read `prefix` into the engine's prompt cache.
///
/// One token out, so the cost is the prefill and nothing else.
///
/// The effort is the level the *next turn* will plan at: the user's chosen
/// level, which `budget_for` gives every call. The warm has to render the same
/// template kwargs as that call or it warms a prompt the turn will never ask
/// for.
pub async fn read_into_cache(
    engine: &Arc<dyn InferenceEngine>,
    prefix: &Prefix,
    _class: TurnClass,
    ceiling: ReasoningEffort,
) -> Result<()> {
    let profile = engine.info().profile;
    let messages = vec![
        ChatMessage::system(prefix.system(None, &profile)),
        ChatMessage::user(WARM_TURN),
    ];
    let mut request = ChatRequest::new(Purpose::Chat, messages);
    request.max_tokens = 1;
    request.reasoning_effort = level_for(ceiling);
    // Nothing is generated, so the budget only has to be large enough not to
    // be mistaken for "do not think" - which would flip the template's
    // `enable_thinking` and change the prompt the warm just read.
    request.thinking_budget = Some(THINK_BUDGET_CEILING.max(1));
    // One token, so there is nothing to cancel and nothing to wait for.
    engine.chat(request).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn registry() -> ToolRegistry {
        ToolRegistry::new(".")
    }

    /// The warm's system message must be byte-identical to the one a turn
    /// builds, or the cache misses on the first token and the whole warm is
    /// wasted. This asserts the two producers agree rather than trusting that
    /// they still do.
    #[test]
    fn the_warm_prefix_is_the_one_a_turn_opens_with() {
        // A dedicated empty workspace: using the shared temp dir made the
        // preset depend on whatever other tests or programs had left there.
        let workspace = std::env::temp_dir().join(format!("jynuu-warm-prefix-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&workspace);
        std::fs::create_dir_all(&workspace).unwrap();
        let registry = registry();
        let prefix = prefix_for(&registry, &workspace);

        // What a turn does, step for step, from `Agent::run`.
        let preset = preset_for(&workspace);
        let code_workspace = jynuu_core::modes::workspace_has_code(&workspace);
        let allowed = registry.resolve_active_tools(
            None,
            preset.allowed_for(code_workspace).as_deref(),
            &preset.blocked_for(code_workspace),
        );
        let catalog = registry.planner_catalog(&allowed);

        assert_eq!(prefix.catalog, catalog);
        assert_eq!(prefix.tools, allowed);
        let profile = jynuu_core::profile::ModelProfile::default();
        assert_eq!(
            prefix.system(None, &profile),
            planner::preamble(&preset, &catalog, None, &allowed, &profile),
            "the warm reads the same string a turn reads"
        );
        let _ = std::fs::remove_dir_all(&workspace);
    }

    /// A workspace that holds source code resolves to `code`, so a warm must
    /// not read the `general` persona into the cache and then watch the first
    /// turn miss.
    #[test]
    fn the_warm_preset_follows_the_workspace() {
        let root = std::env::temp_dir().join(format!("jynuu-warm-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("Cargo.toml"), b"[package]\nname = \"x\"\n").unwrap();
        assert_eq!(preset_for(&root).id, "code");
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The warm used the user's ceiling, the plan used the class's level, the
    /// two are different strings in the template, and the engine re-read all
    /// 3,539 tokens after the user pressed Enter. Now every call runs at the
    /// chosen level, so the warm must read exactly that.
    #[test]
    fn the_warm_reads_the_level_the_plan_will_use() {
        use ReasoningEffort::{Low, Medium, Off, Xhigh};
        assert_eq!(level_for(Xhigh), Xhigh);
        assert_eq!(level_for(Low), Low);
        assert_eq!(level_for(Medium), Medium);
        assert_eq!(level_for(Off), Off);
    }
}
