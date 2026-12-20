//! Model-output cleaning.
//!
//! The model thinks by default. The reasoning arrives in
//! `reasoning_content` from llama-server (mapped to the `reasoning` event), but
//! quantized builds can still leak `...`, chat-template control
//! tokens, or a reply that begins *inside* a reasoning block because the
//! template prefilled the opener. Everything before the first closer is
//! private thinking and must not reach the answer.
//!
//! This is the Python `token_cleaner.py` ported rule for rule. The cleaner is
//! applied to the answer path only; planner JSON gets the same treatment before
//! parsing.

use regex::Regex;
use std::sync::OnceLock;

fn regex(pattern: &str) -> Regex {
    Regex::new(pattern).expect("static cleaner regex must compile")
}

fn think_full() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| regex(r"(?is)<think(?:ing)?>[\s\S]*?</think(?:ing)?>"))
}

fn think_open() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| regex(r"(?is)<think(?:ing)?>[\s\S]*$"))
}

fn think_orphan_close() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| regex(r"(?is)^[\s\S]*?</think(?:ing)?>\s*"))
}

fn role_token() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| regex(r"(?i)<\|im_(?:start|end)\|>\s*(?:user|assistant|system|model)?\s*"))
}

fn named_token() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| regex(r"(?i)<\|[a-z_]+\|>"))
}

fn end_of_turn() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| regex(r"(?i)<end_of_turn>\s*"))
}

fn channel_named() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        regex(
            r"(?i)<\|?channel\|?>\s*(?:thinking|thought|answer|reasoning|analysis|final|user|assistant|model|plan|step)\b[^|<]*",
        )
    })
}

fn channel_bare() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| regex(r"(?i)<\|?channel\|?>\s*"))
}

fn message_marker() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| regex(r"(?i)<\|?message\|?>\s*"))
}

fn start_turn() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| regex(r"(?i)<\|start\|>\s*(?:user|assistant|model|system)\s*"))
}

fn end_marker() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| regex(r"(?i)<\|end\|>\s*"))
}

fn turn_start_v3() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| regex(r"(?i)<start_of_turn>\s*(?:user|assistant|model|system)?\s*"))
}

fn turn_end_v3() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| regex(r"(?i)<end_of_turn>\s*"))
}

fn constrain() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| regex(r"(?i)<\|constrain\|>\s*[^|]*?\|>"))
}

fn thought_block() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| regex(r"(?is)<\|begin_of_thought\|>[\s\S]*?<\|end_of_thought\|>"))
}

fn trailing_spaces() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| regex(r"(?m)[ \t]+$"))
}

fn many_blank_lines() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| regex(r"\n{3,}"))
}

fn collapse_whitespace(text: &str) -> String {
    let text = trailing_spaces().replace_all(text, "");
    let text = many_blank_lines().replace_all(&text, "\n\n");
    text.trim().to_string()
}

/// Strip Qwen-family thinking markers and leaked control tokens.
pub fn clean_qwen(text: &str) -> String {
    let mut text = text.to_string();
    text = think_full().replace_all(&text, "").into_owned();
    text = think_open().replace_all(&text, "").into_owned();
    text = think_orphan_close().replace_all(&text, "").into_owned();
    text = role_token().replace_all(&text, "").into_owned();
    text = end_of_turn().replace_all(&text, "").into_owned();
    text = named_token().replace_all(&text, "").into_owned();
    collapse_whitespace(&text)
}

/// Strip Gemma channel markers. Kept because a stored session may contain text
/// produced before the model pin changed.
pub fn clean_gemma(text: &str) -> String {
    let mut text = text.to_string();
    text = channel_named().replace_all(&text, "").into_owned();
    text = start_turn().replace_all(&text, "").into_owned();
    text = end_marker().replace_all(&text, "").into_owned();
    text = turn_start_v3().replace_all(&text, "").into_owned();
    text = turn_end_v3().replace_all(&text, "").into_owned();
    text = message_marker().replace_all(&text, "").into_owned();
    text = channel_bare().replace_all(&text, "").into_owned();
    text = constrain().replace_all(&text, "").into_owned();
    text = named_token().replace_all(&text, "").into_owned();
    collapse_whitespace(&text)
}

pub fn clean_generic(text: &str) -> String {
    let mut text = text.to_string();
    text = think_full().replace_all(&text, "").into_owned();
    text = think_open().replace_all(&text, "").into_owned();
    text = think_orphan_close().replace_all(&text, "").into_owned();
    text = thought_block().replace_all(&text, "").into_owned();
    text = channel_named().replace_all(&text, "").into_owned();
    text = start_turn().replace_all(&text, "").into_owned();
    text = end_marker().replace_all(&text, "").into_owned();
    text = channel_bare().replace_all(&text, "").into_owned();
    text = named_token().replace_all(&text, "").into_owned();
    collapse_whitespace(&text)
}

/// Pick the cleaner for an architecture. Unknown architectures get the safety
/// net, never the raw text: a wall of private thinking in the answer is the
/// leak this exists to prevent.
pub fn clean(architecture: &str, text: &str) -> String {
    match architecture.to_ascii_lowercase().as_str() {
        "qwen4exp" | "qwen35" | "qwen35moe" => clean_qwen(text),
        "gemma4" => clean_gemma(text),
        _ => clean_generic(text),
    }
}

/// Remove tool-call envelopes a model may emit as text. The planner parses
/// JSON, and an envelope around it is noise, not a plan.
pub fn strip_tool_envelope(text: &str) -> String {
    static ENVELOPE: OnceLock<Regex> = OnceLock::new();
    let envelope = ENVELOPE.get_or_init(|| {
        regex(r"(?is)<tool_call>[\s\S]*?</tool_call>|<function_call>[\s\S]*?</function_call>|<\|tool_call\|>[\s\S]*?<\|/tool_call\|>")
    });
    envelope.replace_all(text, "").trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_complete_thinking_block_is_removed() {
        assert_eq!(clean_qwen(concat!("<think", ">weigh the options</think>Here is the answer.")), "Here is the answer.");
    }

    #[test]
    fn an_unclosed_block_is_removed_while_streaming() {
        assert_eq!(
            clean_qwen(concat!("Hello\n<think", "ing>still thinking")),
            "Hello"
        );
    }

    #[test]
    fn a_prefilled_opening_tag_does_not_leak_reasoning() {
        // The template prefilled `...`, so the reply starts inside it.
        assert_eq!(clean_qwen("secret reasoning...</think>The answer."), "The answer.");
    }

    #[test]
    fn control_tokens_and_roles_are_stripped() {
        assert_eq!(
            clean_qwen("<|im_start|>assistant\nDone.<|im_end|>"),
            "Done."
        );
    }

    #[test]
    fn code_blocks_keep_their_blank_lines() {
        let text = "```rust\nfn main() {\n\n\n    println!(\"hi\");\n}\n```";
        let cleaned = clean_qwen(text);
        assert!(cleaned.contains("fn main()"));
        assert!(!cleaned.contains("\n\n\n"));
    }
}
