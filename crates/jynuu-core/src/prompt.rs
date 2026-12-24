//! Smart system-prompt selection, ported from OpenCode's prompt plugins.
//!
//! Every call in a turn still opens with one system message, byte for byte the
//! same as the plan, action, answer and warm calls around it - that is what
//! keeps the engine's KV prefix cache warm. What changes is how that message is
//! *chosen*: from what the turn actually is, never from one hard-coded blob per
//! preset.
//!
//! Three axes, each a pure function of facts known before the first call:
//!
//! * the preset's mode block, rendered against the tools the turn really has
//!   (an office preset in a code workspace is offered the shell, so its prompt
//!   must stop claiming it has none);
//! * tool guidance, emitted only for the tools offered - OpenCode's
//!   `render(prompt, tools)` in `session/system-prompt.ts`;
//! * model adapters, matched on the model's label/architecture and composed
//!   with `override` / `append` / `after-first-line` - OpenCode's
//!   `plugin/optimize.ts`.
//!
//! A client-supplied system prompt still wins over all of it, the same rule as
//! OpenCode skipping the optimize hook when an agent defines its own `system`.

use crate::presets::AgentPreset;
use crate::profile::ModelProfile;

/// The persona every rendered prompt starts with.
pub const PERSONA: &str =
    "You are a local desktop agent. Be accurate and say what you actually did.";

/// The persistence rule, rendered right after the persona.
///
/// Ported from OpenCode's model prompts (`gpt-6.2.txt` "Persist until you've
/// completed the task", `gpt-astra-6.3.txt` "Compaction does not end the task.
/// Continue from the summarized state, and do not restart from scratch, redo
/// completed work", `trinity.txt:86` "Avoid repeating the same tool with the
/// same parameters once you have useful results"). It is static text, so it
/// keeps the KV prefix cache safe.
pub const PERSISTENCE: &str = "Keep going until the task is done. If a round did not move the \
    task forward, change approach instead of repeating the same call. A checkpoint is a record \
    of earlier work, not a new instruction: continue from it and do not redo finished steps.";

/// The placeholder an office mode prompt uses for the shell rule.
pub const SHELL_RULE_PLACEHOLDER: &str = "${SHELL_RULE}";

/// What an office preset is told when the shell really is unavailable.
pub const NO_SHELL_RULE: &str = "This mode has no shell and no git. If the task needs one, say so and ask the user to switch mode rather than pretending the step happened.";

/// Whether an executable sits on PATH, matching `select_shell`'s lookup order.
fn on_path(exe: &str) -> bool {
    std::env::var_os("PATH")
        .map(|paths| std::env::split_paths(&paths).any(|dir| dir.join(exe).is_file()))
        .unwrap_or(false)
}

/// What the model needs to know about the shell a `shell` call lands in.
///
/// The OpenCode `shell` executor selects `pwsh` then `powershell` then Git Bash
/// then `COMSPEC` on Windows (and `$SHELL`/bash/sh on Unix). Telling the model
/// `cmd.exe` while PowerShell runs made it write bash heredocs (`python << 'EOF'`)
/// that PowerShell rejects at the `<` token. Name the shell the executor will
/// actually start, and only when the turn actually has a shell.
pub fn shell_note() -> &'static str {
    static NOTE: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();
    *NOTE.get_or_init(|| {
        if cfg!(windows) {
            if on_path("pwsh.exe") || on_path("powershell.exe") {
                "Commands run in Windows PowerShell (not Command Prompt and not bash): use PowerShell cmdlets such as Get-ChildItem, Move-Item, Rename-Item and Remove-Item, $variables, and single-quoted strings. Never write bash heredocs (`<< 'EOF'`) and do not write a script file for simple file moves or renames. Put a subfolder in `workdir`; do not write `cd folder &&` in the command."
            } else {
                "Commands run in the Windows Command Prompt (or Git Bash if no PowerShell is installed): use dir, type, move and set VAR=value, and do not use bash heredocs. Put a subfolder in `workdir`; do not write `cd folder &&` in the command."
            }
        } else {
            "Commands run in a POSIX shell (/bin/sh or bash): use POSIX shell syntax and avoid heredocs for short tasks. Put a subfolder in `workdir`; do not write `cd folder &&` in the command."
        }
    })
}

fn has_tool(tools: &[String], name: &str) -> bool {
    tools.iter().any(|tool| tool == name)
}

/// Whether the turn can reach a shell at all.
pub fn has_shell(tools: &[String]) -> bool {
    ["shell", "run_tests", "git"]
        .iter()
        .any(|name| has_tool(tools, name))
}

/// The preset's mode prompt rendered against the tools the turn really has.
///
/// A preset without the placeholder is returned as-is. A placeholder resolves
/// to nothing when the shell is offered (tool guidance carries the shell note)
/// and to `NO_SHELL_RULE` when it is not.
pub fn mode_block(preset: &AgentPreset, tools: &[String]) -> String {
    let raw = preset.system_prompt;
    if raw.is_empty() {
        return String::new();
    }
    if !raw.contains(SHELL_RULE_PLACEHOLDER) {
        return raw.to_string();
    }
    let rule = if has_shell(tools) { "" } else { NO_SHELL_RULE };
    raw.replace(SHELL_RULE_PLACEHOLDER, rule).trim_end().to_string()
}

/// The mode block as it is appended to a plan or action turn, or empty.
pub fn mode_note(preset: &AgentPreset, tools: &[String]) -> String {
    let block = mode_block(preset, tools);
    if block.is_empty() {
        String::new()
    } else {
        format!("{block}\n\n")
    }
}

/// Guidance lines for the tools this turn actually offers.
///
/// This is OpenCode's `render(prompt, tools)`: a rule is present only when the
/// tool it talks about is in the catalog, so a read-only mode is never told
/// how to use an editor and an office mode without a shell is never told which
/// shell it runs in.
pub fn tool_guidance(tools: &[String]) -> String {
    let mut lines: Vec<String> = Vec::new();
    if has_shell(tools) {
        lines.push(format!("- {}", shell_note()));
    }
    if has_tool(tools, "write") {
        lines.push(
            "- Use write to create a file or completely replace its content. Prefer \
             edit for a targeted change."
                .to_string(),
        );
    }
    if has_tool(tools, "edit") || has_tool(tools, "patch") {
        lines.push(
            "- Use edit for a targeted change to existing text. oldString must occur \
             exactly once, or set replaceAll; oldString and newString must differ. Copy \
             the text after the line-number prefix a read page shows (`140: `), not the \
             numbers."
                .to_string(),
        );
    }
    if has_tool(tools, "organize_files") {
        lines.push(
            "- organize_files sorts and renames a whole folder in one call (undoable).".to_string(),
        );
    }
    if lines.is_empty() {
        String::new()
    } else {
        format!("# Tools\n{}", lines.join("\n"))
    }
}

/// How a model adapter combines with the prompt built so far.
///
/// The three modes are OpenCode's (`combine` in `plugin/optimize.ts`): a family
/// whose prompt replaces the base, one that appends, and one that inserts after
/// the opening line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compose {
    Override,
    Append,
    AfterFirstLine,
}

/// One model-specific prompt rule.
pub struct Adapter {
    pub name: &'static str,
    pub matches: fn(&ModelProfile) -> bool,
    pub prompt: &'static str,
    pub mode: Compose,
}

/// The model note for the shipped Qwen family. Kept short: the mode and tool
/// blocks already carry the work rules; this is the part that is about the
/// model rather than the task.
const PROMPT_QWEN: &str = "# Model notes\n- Use the exact tool and parameter names the catalog lists; a tool or parameter not listed does not exist.\n- Keep the final answer concise and in the user's language.";

fn matches_qwen(model: &ModelProfile) -> bool {
    let label = model.label.to_ascii_lowercase();
    let arch = model.arch.to_ascii_lowercase();
    label.contains("qwen") || arch.contains("qwen")
}

/// Every model adapter, checked in order; all matches apply in order.
pub const ADAPTERS: &[Adapter] = &[Adapter {
    name: "qwen",
    matches: matches_qwen,
    prompt: PROMPT_QWEN,
    mode: Compose::Append,
}];

/// Combine `rendered` with `text` in one of the three OpenCode modes.
pub fn combine(text: &str, rendered: &str, mode: Compose) -> String {
    match mode {
        Compose::Override => rendered.to_string(),
        Compose::Append => format!("{text}\n\n{rendered}"),
        Compose::AfterFirstLine => {
            let Some(newline) = text.find('\n') else {
                return format!("{text}\n\n{rendered}");
            };
            let head = &text[..newline];
            let tail = text[newline + 1..].trim_start_matches('\n');
            if tail.is_empty() {
                format!("{head}\n\n{}", rendered.trim_end())
            } else {
                format!("{head}\n\n{}\n\n{tail}", rendered.trim_end())
            }
        }
    }
}

/// Apply every adapter whose rule matches this model.
pub fn apply_model_adapters(base: &str, model: &ModelProfile) -> String {
    ADAPTERS.iter().fold(base.to_string(), |text, adapter| {
        if (adapter.matches)(model) {
            combine(&text, adapter.prompt, adapter.mode)
        } else {
            text
        }
    })
}

/// The system prompt for a turn: persona, rendered mode block, tool guidance,
/// then any matching model adapter.
///
/// Deterministic: the same preset, tools and model always produce the same
/// string, which is the property the KV prefix cache depends on.
pub fn render_system(preset: &AgentPreset, tools: &[String], model: &ModelProfile) -> String {
    let mode = mode_block(preset, tools);
    let guidance = tool_guidance(tools);
    let mut out = String::from(PERSONA);
    out.push_str("\n\n");
    out.push_str(PERSISTENCE);
    if !mode.is_empty() {
        out.push_str("\n\n");
        out.push_str(&mode);
    }
    if !guidance.is_empty() {
        out.push_str("\n\n");
        out.push_str(&guidance);
    }
    apply_model_adapters(&out, model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::presets;

    fn tools(names: &[&str]) -> Vec<String> {
        names.iter().map(|name| name.to_string()).collect()
    }

    fn qwen_profile() -> ModelProfile {
        ModelProfile {
            label: "Qwen4 35B A3B".into(),
            arch: "qwen4exp".into(),
            ..ModelProfile::default()
        }
    }

    #[test]
    fn render_system_is_deterministic_for_the_same_facts() {
        let preset = presets::default_preset();
        let tools = tools(&["read", "write", "edit", "shell"]);
        let first = render_system(&preset, &tools, &qwen_profile());
        let second = render_system(&preset, &tools, &qwen_profile());
        assert_eq!(first, second);
        assert!(first.starts_with(PERSONA));
    }

    #[test]
    fn the_prompt_tells_the_model_to_continue_rather_than_restart() {
        let rendered = render_system(
            &presets::default_preset(),
            &tools(&["read"]),
            &ModelProfile::default(),
        );
        assert!(rendered.contains("Keep going until the task is done"), "{rendered}");
        assert!(
            rendered.contains("not a new instruction: continue from it and do not redo finished steps"),
            "{rendered}"
        );
        assert!(rendered.starts_with(PERSONA), "the persona stays the first line: {rendered}");
    }

    #[test]
    fn shell_guidance_appears_only_when_the_shell_is_offered() {
        let preset = presets::default_preset();
        let with_shell = render_system(
            &preset,
            &tools(&["read", "shell"]),
            &ModelProfile::default(),
        );
        let expected = if cfg!(windows) {
            if on_path("pwsh.exe") || on_path("powershell.exe") { "Windows PowerShell" } else { "Command Prompt" }
        } else {
            "/bin/sh"
        };
        assert!(with_shell.contains(expected), "{with_shell}");

        let without_shell = render_system(
            &preset,
            &tools(&["read", "write"]),
            &ModelProfile::default(),
        );
        assert!(!without_shell.contains(expected), "{without_shell}");
    }

    #[test]
    fn write_and_edit_guidance_follow_their_tools() {
        let preset = presets::default_preset();
        let read_only = render_system(&preset, &tools(&["read"]), &ModelProfile::default());
        assert!(!read_only.contains("Use write"), "{read_only}");
        assert!(!read_only.contains("Use edit"), "{read_only}");

        let writer = render_system(
            &preset,
            &tools(&["write", "edit"]),
            &ModelProfile::default(),
        );
        assert!(writer.contains("Use write"), "{writer}");
        assert!(writer.contains("Use edit"), "{writer}");
    }

    #[test]
    fn an_office_preset_drops_the_no_shell_claim_when_the_shell_is_offered() {
        let deck = presets::get("presentation").unwrap();
        let with_shell = render_system(
            &deck,
            &tools(&["shell", "create_presentation"]),
            &ModelProfile::default(),
        );
        assert!(!with_shell.contains("no shell and no git"), "{with_shell}");
        assert!(with_shell.contains("Commands run in"), "{with_shell}");
        assert!(with_shell.contains("MODE: Presentation"), "{with_shell}");
    }

    #[test]
    fn an_office_preset_keeps_the_no_shell_claim_without_the_shell() {
        let deck = presets::get("presentation").unwrap();
        let without_shell = render_system(
            &deck,
            &tools(&["create_presentation", "read"]),
            &ModelProfile::default(),
        );
        assert!(without_shell.contains(NO_SHELL_RULE), "{without_shell}");
        assert!(!without_shell.contains("Commands run in"), "{without_shell}");
    }

    #[test]
    fn organize_guidance_appears_only_when_the_tool_is_offered() {
        let preset = presets::default_preset();
        let with = render_system(&preset, &tools(&["organize_files"]), &ModelProfile::default());
        assert!(with.contains("organize_files sorts and renames"), "{with}");
        let without = render_system(&preset, &tools(&["read"]), &ModelProfile::default());
        assert!(!without.contains("organize_files sorts and renames"), "{without}");
    }

    #[test]
    fn a_qwen_profile_gets_the_model_adapter_appended() {
        let preset = presets::default_preset();
        let rendered = render_system(&preset, &tools(&["read"]), &qwen_profile());
        assert!(rendered.contains(PROMPT_QWEN), "{rendered}");
    }

    #[test]
    fn an_unknown_profile_is_left_unchanged() {
        let preset = presets::default_preset();
        let rendered = render_system(&preset, &tools(&["read"]), &ModelProfile::default());
        assert!(!rendered.contains("# Model notes"), "{rendered}");
    }

    #[test]
    fn compose_modes_override_append_and_after_first_line() {
        let base = "first line\n\nbody line";
        assert_eq!(combine(base, "adapter", Compose::Override), "adapter");
        assert_eq!(
            combine(base, "adapter", Compose::Append),
            "first line\n\nbody line\n\nadapter"
        );
        assert_eq!(
            combine(base, "adapter", Compose::AfterFirstLine),
            "first line\n\nadapter\n\nbody line"
        );
        assert_eq!(
            combine("only line", "adapter", Compose::AfterFirstLine),
            "only line\n\nadapter"
        );
    }

    #[test]
    fn mode_note_is_empty_for_the_general_preset() {
        assert_eq!(mode_note(&presets::default_preset(), &tools(&["read"])), "");
        let deck = presets::get("presentation").unwrap();
        assert!(mode_note(&deck, &tools(&["create_presentation"])).contains(NO_SHELL_RULE));
        assert!(!mode_note(&deck, &tools(&["shell"])).contains(NO_SHELL_RULE));
    }
}
