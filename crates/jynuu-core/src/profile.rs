//! What the loaded model is, and what it can be asked for.
//!
//! Two questions, one answer. The first is *capability*: a chat template that
//! never reads `reasoning_effort` will ignore the setting, and one that never
//! reads `enable_thinking` cannot be told to skip its think block. Offering a
//! control for a switch the model does not have is a promise the app cannot
//! keep, and a user who sets "extra high" and sees no change concludes the app
//! is broken rather than that the model is different. So the capability is read
//! off the model's own template (see `gguf`) and reported, and the control is
//! hidden when it would do nothing.
//!
//! The second is *size*. A 7B model asked for a 20-step plan and 24,000
//! characters of history is being asked to hold more than it can; the same plan
//! handed to a model this size is a reasonable request. The tier scales both, and the tier
//! is read from the file rather than guessed from a constant.

use crate::catalog::entry_for_path;
use crate::config::{ReasoningEffort, HISTORY_BUDGET_CHARS, PLAN_STEP_CEILING};

/// Arch string for a file whose header gives none. A guess copied nowhere
/// else: `profile_for` overwrites it from the header where the header can
/// be read, which is the normal case.
const UNKNOWN_ARCH: &str = "unknown";
use crate::gguf::{read_header, GgufHeader};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// How much model this is, in the only three buckets the policy needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ModelTier {
    /// Under ~9B. Fast, and short of context: it plans few steps and replays
    /// little history, because a long plan is the first thing it loses track of.
    Small,
    /// ~9B to ~20B. The default, and the tier a file that cannot be sized gets.
    #[default]
    Medium,
    /// Over ~20B. It can hold a full plan and a full history, and it is slow
    /// enough that neither is free.
    Large,
}

impl ModelTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Small => "small",
            Self::Medium => "medium",
            Self::Large => "large",
        }
    }

    /// How much conversation a turn may replay into one call.
    ///
    /// The whole reason this is a function of the model and not a constant: the
    /// budget exists to keep one call inside the context, and the context is a
    /// property of the model. A small model fed a large model's history does not
    /// get a better answer, it gets a truncated prompt.
    pub fn history_chars(self) -> usize {
        match self {
            Self::Small => HISTORY_BUDGET_CHARS / 3,
            Self::Medium => HISTORY_BUDGET_CHARS * 2 / 3,
            Self::Large => HISTORY_BUDGET_CHARS,
        }
    }

    /// How many steps a plan may hold.
    pub fn plan_steps(self) -> usize {
        match self {
            Self::Small => 6,
            Self::Medium => 12,
            Self::Large => PLAN_STEP_CEILING,
        }
    }

    /// The tier a parameter count falls into.
    pub fn of_billions(billions: f64) -> Self {
        if billions < 9.0 {
            Self::Small
        } else if billions < 20.0 {
            Self::Medium
        } else {
            Self::Large
        }
    }
}

/// A model's identity, its size, and the switches its template understands.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelProfile {
    pub label: String,
    pub arch: String,
    pub tier: ModelTier,
    /// The template reads `reasoning_effort`, so a level can be asked for. The
    /// template validates it against a fixed list and raises on anything
    /// else, which is why `off` never travels as an effort.
    pub honours_effort: bool,
    /// The effort values this template validates against, ascending in how much
    /// thinking they ask for, exactly as the template states them.
    ///
    /// Read from the template rather than assumed. Qwen4 validates against
    /// `('xhigh','high','low','off')`; sending the app's own `medium` would be
    /// a 500 from the engine, not a wrong answer, which is how a `Tool` turn
    /// came to die on its first call.
    ///
    /// Empty means the template names no validated set. A caller must then send
    /// no effort at all rather than guess: a template that validates by some
    /// other shape would raise on a value this app had no way to check.
    pub accepted_efforts: Vec<String>,
    /// The template reads `enable_thinking`, so the think block can be closed
    /// before it opens.
    pub honours_thinking_switch: bool,
    /// `<arch>.context_length`, when the file says.
    pub context_trained: Option<u32>,
    pub block_count: Option<u32>,
}

impl Default for ModelProfile {
    fn default() -> Self {
        Self {
            label: String::new(),
            arch: UNKNOWN_ARCH.to_string(),
            tier: ModelTier::Medium,
            // A profile that knows nothing promises nothing. The route treats
            // "no profile" as "unknown" and offers the control; this default is
            // what a *known* model that declared nothing gets.
            honours_effort: false,
            honours_thinking_switch: false,
            accepted_efforts: Vec::new(),
            context_trained: None,
            block_count: None,
        }
    }
}

impl ModelProfile {
    /// Whether the thinking control has anything to do for this model.
    pub fn thinking_control(&self) -> bool {
        self.honours_effort || self.honours_thinking_switch
    }

    /// Whether a level above `off` can be asked for at all.
    pub fn can_think(&self) -> bool {
        self.honours_effort || self.honours_thinking_switch
    }

    /// The levels above `off` this template can actually be told apart, lowest
    /// first. `off` itself is never here: it travels as `enable_thinking`.
    fn thinking_ladder(&self) -> Vec<&str> {
        self.accepted_efforts
            .iter()
            .map(String::as_str)
            .filter(|name| depth_of(name).is_some_and(|depth| depth > 0))
            .collect()
    }

    /// The value to put in `chat_template_kwargs.reasoning_effort` for an app
    /// level, or `None` when this model must not be sent one at all.
    ///
    /// The app's ladder is `off / low / medium / xhigh`; a model's is whatever
    /// its template validates against. The two are matched by position rather
    /// than by name, so the app's `medium` becomes Qwen4's `high` - the rung in
    /// the middle of *that* model's range, which is what the level has always
    /// meant.
    ///
    /// `off` is the one level that does not map by position. A template with an
    /// `enable_thinking` switch is told `false` and no effort, because Qwen4
    /// raises on `enable_thinking=true` with `reasoning_effort='off'` and on
    /// `enable_thinking=false` with any other effort. A template with no switch
    /// has to be told `off` as an effort, and only if it accepts one.
    pub fn effort_for(&self, level: ReasoningEffort) -> Option<String> {
        if !self.honours_effort {
            return None;
        }
        if level == ReasoningEffort::Off {
            if self.honours_thinking_switch {
                return None;
            }
            return self
                .accepted_efforts
                .iter()
                .find(|name| depth_of(name) == Some(0))
                .cloned();
        }
        let ladder = self.thinking_ladder();
        let index = match level {
            ReasoningEffort::Off => return None,
            ReasoningEffort::Low => 0,
            ReasoningEffort::Medium => ladder.len() / 2,
            ReasoningEffort::Xhigh => ladder.len().saturating_sub(1),
        };
        ladder.get(index).map(|name| name.to_string())
    }

    /// The app levels this model can tell apart, cheapest first.
    ///
    /// Two app levels that resolve to the same template value are one setting
    /// wearing two names, so only the first is offered. A model with a single
    /// rung above `off` therefore gets `off` and `low`, not a menu where two
    /// rows do the same thing.
    pub fn distinct_levels(&self) -> Vec<ReasoningEffort> {
        let mut levels = Vec::new();
        let mut seen: Vec<String> = Vec::new();
        for level in ReasoningEffort::all() {
            let sent = match level {
                ReasoningEffort::Off => self.can_think().then(|| "<off>".to_string()),
                other => self.effort_for(other),
            };
            let Some(sent) = sent else { continue };
            if seen.contains(&sent) {
                continue;
            }
            seen.push(sent);
            levels.push(level);
        }
        levels
    }

    /// One line for the log and the status panel.
    pub fn describe(&self) -> String {
        let switches = match (self.honours_effort, self.honours_thinking_switch) {
            (true, true) => "effort + thinking switch",
            (true, false) => "effort only",
            (false, true) => "thinking switch only",
            (false, false) => "no thinking control",
        };
        format!(
            "{} ({}, {} tier, {switches})",
            self.label,
            self.arch,
            self.tier.as_str()
        )
    }
}

/// Read a model's profile from the file in front of it.
///
/// The header is the source of truth. The filename is the fallback for a file
/// whose header cannot be read - which is rare, since llama.cpp will read the
/// same header a moment later - and a family whose template this app has
/// already read is trusted for the two switches. A family it has not read
/// promises nothing: an unreadable header must not offer a control that does
/// nothing.
pub fn profile_for(path: &Path) -> ModelProfile {
    let header = read_header(path).unwrap_or_default();
    let entry = entry_for_path(path);
    let label = entry
        .map(|entry| entry.label.to_string())
        .or_else(|| header.name.clone())
        .or_else(|| {
            path.file_stem()
                .map(|stem| stem.to_string_lossy().into_owned())
        })
        .unwrap_or_else(|| "model".to_string());

    let (honours_effort, honours_thinking_switch) = match &header.chat_template {
        Some(template) => (
            template.contains("reasoning_effort"),
            template.contains("enable_thinking"),
        ),
        None => entry.and_then(|entry| entry.known_switches).unwrap_or((false, false)),
    };

    // The vocabulary comes from the template when there is one. A file whose
    // header could not be walked falls back to what the catalogue recorded for
    // the family - which is the same tuple, read out of the shipped file by the
    // ignored `the_*_model` tests - because sending a value the template does
    // not accept is a 500 rather than a wrong answer.
    let accepted_efforts = match &header.chat_template {
        Some(template) => accepted_efforts_in(template),
        None => entry
            .and_then(|entry| entry.known_efforts)
            .map(|names| names.iter().map(|name| name.to_string()).collect())
            .unwrap_or_default(),
    };

    ModelProfile {
        label,
        arch: header.architecture.clone().unwrap_or_else(|| UNKNOWN_ARCH.to_string()),
        tier: tier_of(&header, path),
        honours_effort,
        honours_thinking_switch,
        accepted_efforts,
        context_trained: header.context_length,
        block_count: header.block_count,
    }
}

/// How hard an effort name asks a model to think, lowest first.
///
/// A name this app does not know is not ranked, and so is never chosen: a
/// template that validates against something unexpected leaves the ladder
/// short rather than letting this app send a value it cannot place.
fn depth_of(name: &str) -> Option<u8> {
    match name {
        "none" | "off" => Some(0),
        "minimal" => Some(1),
        "low" => Some(2),
        "medium" => Some(3),
        "high" => Some(4),
        "xhigh" => Some(5),
        _ => None,
    }
}

/// The effort tuple a chat template validates against, ascending.
///
/// This app's model writes the check this way - a name ending
/// in `reasoning_effort` tested with `not in ('a', 'b', 'c')` - and raise on
/// anything outside it. So the tuple is read from that one expression rather
/// than from the error message, which is prose and differs per model.
///
/// The window is bounded because the template mentions `reasoning_effort` more
/// than once: it assigns it with a default, then validates it. Only a `not
/// in (` close behind a mention is a validated set, and only the first one is
/// taken - a second would be a different variable's check.
pub fn accepted_efforts_in(template: &str) -> Vec<String> {
    const MENTION: &str = "reasoning_effort";
    const CHECK: &str = "not in (";
    // Long enough for `resolved_reasoning_effort not in (`, short enough that a
    // mention in one block cannot reach a check in the next.
    const WINDOW: usize = 64;

    let mut rest = template;
    while let Some(at) = rest.find(MENTION) {
        let after = &rest[at + MENTION.len()..];
        if let Some(open) = after.find(CHECK).filter(|open| *open <= WINDOW) {
            let list = &after[open + CHECK.len()..];
            let end = list.find(')').unwrap_or(list.len());
            let mut names: Vec<String> = list[..end]
                .split(',')
                .filter_map(|part| {
                    let part = part.trim();
                    let inner = part.strip_prefix('\'')?.strip_suffix('\'')?;
                    Some(inner.to_string())
                })
                .collect();
            names.sort_by_key(|name| depth_of(name).unwrap_or(u8::MAX));
            names.dedup();
            if !names.is_empty() {
                return names;
            }
        }
        rest = after;
    }
    Vec::new()
}

/// Size the model, from the file's own label first and its name second.
fn tier_of(header: &GgufHeader, path: &Path) -> ModelTier {
    header
        .size_label
        .as_deref()
        .and_then(parse_billions)
        .or_else(|| {
            path.file_name()
                .and_then(|name| name.to_str())
                .and_then(parse_billions)
        })
        // A file that names no size is not a file this app can size. Medium is
        // the bucket that costs the least to be wrong about: it is what most
        // models are, and both of its limits sit between the two extremes.
        .map(ModelTier::of_billions)
        .unwrap_or_default()
}

/// The parameter count a name states: `27B`, `12b`, `1.5B`.
///
/// A digit run followed by `b`. A decimal point belongs to the number
/// (`35B`, `1.5B`), and a quant label never ends in `b` - the ones in use
/// are `Q4_K_M`, `IQ4_XS`.
pub fn parse_billions(name: &str) -> Option<f64> {
    let bytes = name.as_bytes();
    let mut at = 0;
    while at < bytes.len() {
        if !bytes[at].is_ascii_digit() {
            at += 1;
            continue;
        }
        let start = at;
        while at < bytes.len() && (bytes[at].is_ascii_digit() || bytes[at] == b'.') {
            at += 1;
        }
        // `1.5b` keeps its decimal point; a run that does not parse is not a
        // size, and the walk carries on past it rather than giving up.
        let size = name[start..at].parse::<f64>().ok();
        if at < bytes.len() && (bytes[at] == b'b' || bytes[at] == b'B') {
            if let Some(size) = size {
                return Some(size);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen4's check, verbatim from the shipped file's `tokenizer.chat_template`.
    const QWEN_TEMPLATE: &str = "{%- set reasoning_effort = reasoning_effort | default(none) -%}\n\
        {%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}\n\
        {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported efforts are xhigh, high, low and off.') -}}\n\
        {%- endif -%}\n\
        {%- if enable_thinking is none -%}{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}{%- endif -%}";

    /// A three-rung template with no `off` effort: the shape a model without
    /// an `off` value takes. Kept as test data, not as a shipped model.
    const THREE_RUNG_TEMPLATE: &str = "{%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}\\n\
        {%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') %}\\n\
        {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported types are xhigh (default), medium, and low.') }}\\n\
        {%- endif -%}\\n\
        {%- if not enable_thinking %}<think></think>{% endif %}";

    fn qwen() -> ModelProfile {
        ModelProfile {
            label: "Qwen4 35B A3B".into(),
            honours_effort: true,
            honours_thinking_switch: true,
            accepted_efforts: accepted_efforts_in(QWEN_TEMPLATE),
            ..ModelProfile::default()
        }
    }

    fn three_rung() -> ModelProfile {
        ModelProfile {
            label: "Three-rung model".into(),
            honours_effort: true,
            honours_thinking_switch: true,
            accepted_efforts: accepted_efforts_in(THREE_RUNG_TEMPLATE),
            ..ModelProfile::default()
        }
    }

    /// The tuple is read from the template, not assumed. Qwen4 has `high` and
    /// no `medium` at all: sending the app's own name for the middle rung is a
    /// 500 from the engine, not a wrong answer.
    #[test]
    fn the_template_tuple_is_read_as_it_is_written() {
        assert_eq!(
            accepted_efforts_in(QWEN_TEMPLATE),
            vec!["off", "low", "high", "xhigh"],
            "Qwen4's tuple, ascending"
        );
        assert_eq!(
            accepted_efforts_in(THREE_RUNG_TEMPLATE),
            vec!["low", "medium", "xhigh"],
            "a three-rung tuple, ascending"
        );
    }

    /// The middle rung is the middle of *that model's* range. This is the whole
    /// fix: the app's `medium` must never reach Qwen4 as `medium`.
    #[test]
    fn a_level_is_sent_in_the_models_own_vocabulary() {
        assert_eq!(qwen().effort_for(ReasoningEffort::Medium).as_deref(), Some("high"));
        assert_eq!(qwen().effort_for(ReasoningEffort::Low).as_deref(), Some("low"));
        assert_eq!(qwen().effort_for(ReasoningEffort::Xhigh).as_deref(), Some("xhigh"));

        assert_eq!(three_rung().effort_for(ReasoningEffort::Medium).as_deref(), Some("medium"));
        assert_eq!(three_rung().effort_for(ReasoningEffort::Xhigh).as_deref(), Some("xhigh"));
    }

    /// Nothing this app can ask for may produce a value the template raises on.
    #[test]
    fn no_level_ever_produces_a_value_the_template_rejects() {
        for profile in [qwen(), three_rung()] {
            for level in ReasoningEffort::all() {
                if let Some(sent) = profile.effort_for(level) {
                    assert!(
                        profile.accepted_efforts.contains(&sent),
                        "{level:?} produced {sent:?}, which {:?} does not accept",
                        profile.label
                    );
                }
            }
        }
    }

    /// Qwen4 raises on `enable_thinking=true` with `reasoning_effort='off'` and
    /// on `enable_thinking=false` with any other effort, so `off` has to travel
    /// as the switch alone.
    #[test]
    fn off_travels_as_the_switch_and_never_as_an_effort() {
        assert_eq!(qwen().effort_for(ReasoningEffort::Off), None);
        assert_eq!(three_rung().effort_for(ReasoningEffort::Off), None);
    }

    /// A template with no switch has to be told `off` as an effort - and only
    /// when it accepts one. Qwen4 does; a three-rung template does not.
    #[test]
    fn a_model_without_a_switch_is_told_off_as_an_effort_when_it_accepts_one() {
        let mut profile = qwen();
        profile.honours_thinking_switch = false;
        assert_eq!(profile.effort_for(ReasoningEffort::Off).as_deref(), Some("off"));

        let mut profile = three_rung();
        profile.honours_thinking_switch = false;
        assert_eq!(
            profile.effort_for(ReasoningEffort::Off),
            None,
            "a three-rung template has no off effort to send"
        );
    }

    /// Two app levels that resolve to the same value are one setting wearing
    /// two names, so the menu offers it once.
    #[test]
    fn levels_that_mean_the_same_thing_are_offered_once() {
        let mut single = qwen();
        single.accepted_efforts = vec!["low".into()];
        assert_eq!(
            single.distinct_levels(),
            vec![ReasoningEffort::Off, ReasoningEffort::Low],
            "one rung above off is one row, not three"
        );
        assert_eq!(
            qwen().distinct_levels(),
            ReasoningEffort::all().to_vec(),
            "three rungs above off is the whole ladder"
        );
    }

    /// A template that validates by some shape this parser does not know must
    /// leave the app sending nothing, not guessing.
    #[test]
    fn a_template_with_no_tuple_promises_nothing() {
        assert!(accepted_efforts_in("{% if reasoning_effort %}think{% endif %}").is_empty());
        let profile = ModelProfile {
            honours_effort: true,
            honours_thinking_switch: true,
            ..ModelProfile::default()
        };
        assert_eq!(profile.effort_for(ReasoningEffort::Xhigh), None);
        assert_eq!(
            profile.distinct_levels(),
            vec![ReasoningEffort::Off],
            "off still works: it is the switch, not an effort"
        );
    }

    #[test]
    fn a_size_label_decides_the_tier() {
        assert_eq!(ModelTier::of_billions(7.0), ModelTier::Small);
        assert_eq!(ModelTier::of_billions(12.0), ModelTier::Medium);
        assert_eq!(ModelTier::of_billions(27.0), ModelTier::Large);
        assert_eq!(ModelTier::of_billions(70.0), ModelTier::Large);
    }

    #[test]
    fn a_smaller_model_gets_a_smaller_plan_and_less_history() {
        assert!(ModelTier::Small.plan_steps() < ModelTier::Medium.plan_steps());
        assert!(ModelTier::Medium.plan_steps() < ModelTier::Large.plan_steps());
        assert!(ModelTier::Small.history_chars() < ModelTier::Large.history_chars());
        assert_eq!(ModelTier::Large.plan_steps(), PLAN_STEP_CEILING);
        assert_eq!(ModelTier::Large.history_chars(), HISTORY_BUDGET_CHARS);
    }

    /// Names a model file carries, and the quant labels
    /// that must not be mistaken for a size.
    #[test]
    fn a_parameter_count_is_read_out_of_a_filename() {
        assert_eq!(parse_billions("Some-2.5-27B-Q4_K_M"), Some(27.0));
        assert_eq!(parse_billions("gemma4-12b-q4_k_m"), Some(12.0));
        assert_eq!(parse_billions("Llama-3.2-1B-Instruct"), Some(1.0));
        assert_eq!(parse_billions("qwen2.5-7b-instruct-q4_k_m"), Some(7.0));
        // No size stated at all.
        assert_eq!(parse_billions("model-Q4_K_M"), None);
        assert_eq!(parse_billions("Qwen4-35B-A3B-UD-Q4_K_M"), Some(35.0));
    }

    /// A profile that knows nothing must not claim a switch it cannot pull.
    #[test]
    fn an_unknown_model_promises_nothing() {
        let profile = ModelProfile::default();
        assert!(!profile.thinking_control());
        assert!(!profile.can_think());
    }

    #[test]
    fn a_profile_says_which_switches_its_template_reads() {
        let profile = ModelProfile {
            label: "Qwen4-35B-A3B".into(),
            honours_effort: true,
            honours_thinking_switch: true,
            ..ModelProfile::default()
        };
        assert!(profile.thinking_control());
        let described = profile.describe();
        assert!(described.contains("effort + thinking switch"), "{described}");
        assert!(described.contains("large") || described.contains("medium"));
    }

    #[test]
    fn a_missing_file_is_profiled_without_panicking() {
        let profile = profile_for(Path::new("no-such-model.gguf"));
        assert_eq!(profile.tier, ModelTier::Medium, "unsizeable defaults to medium");
        assert!(!profile.thinking_control(), "nothing read means nothing promised");
        assert!(!profile.label.is_empty(), "the label falls back to the file stem");
    }
}
