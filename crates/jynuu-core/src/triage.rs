//! Deciding what kind of turn this is, before spending a model call on it.
//!
//! The planner is the gate to tool execution, and running it for every message
//! is what makes a trivial question cost the same as a real task: "what is 17 *
//! 23" paid for a full plan deliberation and then a full answer deliberation.
//! This is the cheap step in front of it.
//!
//! It is a pure function on words, not a model call, because a classifier that
//! costs a model call has already lost the money it was meant to save.
//!
//! The asymmetry is deliberate: **guessing `Tool` when the answer was `Direct`
//! costs one extra call, while guessing `Direct` when a tool was needed answers
//! from nothing.** So anything ambiguous - a pronoun with no noun, a document
//! that is merely open - lands on `Tool`, and the planner decides.

use crate::config::TurnClass;

/// Nouns that mean a tool can reach something.
const TOOL_NOUNS: &[&str] = &[
    "file", "files", "folder", "folders", "directory", "workspace", "document", "documents",
    "doc", "docs", "pdf", "csv", "sheet", "sheets", "repo", "repository", "code", "config",
    "configuration", "line", "lines", "contents", "inventory", "commit", "branch", "diff",
];

/// Verbs that mean a tool is being asked for.
const TOOL_VERBS: &[&str] = &[
    "read", "open", "list", "find", "search", "write", "create", "edit", "rename", "delete",
    "remove", "move", "copy", "run", "build", "make", "generate", "export", "convert", "summarise",
    "summarize", "show", "check", "count", "scan", "fix", "refactor",
];

/// Artifacts the app writes, which take several steps to produce.
const ARTIFACT_NOUNS: &[&str] = &[
    "presentation", "spreadsheet", "workbook", "deck", "slides", "report", "chart",
];

/// Verbs that produce one of those artifacts.
const CREATION_VERBS: &[&str] =
    &["create", "build", "make", "generate", "write", "produce", "prepare", "draft"];

/// Nouns that name something inside a code base.
///
/// A noun on its own is worth a point and not a plan: "what is a struct" may
/// be a question about the world, but asked inside a code workspace it is far
/// more often a question about *this* struct, and the asymmetry at the top of
/// this file says which way to be wrong. The pair with a code verb is what
/// makes a turn expensive.
const CODE_NOUNS: &[&str] = &[
    "function", "functions", "method", "methods", "class", "struct", "enum", "trait", "interface",
    "module", "modules", "crate", "crates", "package", "symbol", "symbols", "test", "tests",
    "suite", "bug", "problem", "issue", "issues", "error", "errors", "exception", "traceback", "stacktrace", "warning",
    "warnings", "build", "compiler", "dependency", "dependencies", "lint", "linter", "import",
    "imports", "endpoint", "script", "scripts", "type", "types", "variable", "variables",
    "constant", "branch", "commit", "diff", "repo", "repository", "code", "codebase",
    // The parts a code base is made of, named by their role. "the parser" is
    // a thing in this workspace in a way "a mutex" is not.
    "parser", "scheduler", "handler", "resolver", "loader", "builder", "renderer", "serializer",
    "encoder", "decoder", "validator", "formatter", "logger", "cache", "router", "controller",
    "service", "worker", "queue", "pipeline", "buffer", "tokenizer", "registry", "planner",
    "orchestrator", "agent", "transport", "sandbox",
];

/// Verbs that mean work is being asked for on that code.
const CODE_VERBS: &[&str] = &[
    "compile", "test", "debug", "lint", "format", "trace", "patch", "implement", "install",
    "upgrade", "refactor", "fix", "rename", "commit", "run", "break", "breaks", "fail", "fails",
    "crash", "crashes", "hang", "hangs",
];

/// Wording that asks for more than one thing, or for everything.
const COMPLEX_MARKERS: &[&str] = &[
    "every", "all files", "each file", "each of", "compare", "across", "and then", "step by step",
    "both", "merge", "reorganise", "reorganize", "restructure",
];

/// Words that point at something without naming it. "what is in there" has no
/// tool noun and still needs a tool, so a bare pointer is worth a point.
const DEICTIC: &[&str] = &["this", "that", "these", "those", "there", "here", "it", "them"];

/// File extensions that make a path a path.
const EXTENSIONS: &[&str] = &[
    ".md", ".txt", ".rs", ".py", ".json", ".toml", ".csv", ".html", ".xlsx", ".docx", ".pptx",
    ".pdf", ".log", ".yaml", ".yml", ".js", ".ts", ".jsx", ".tsx", ".go", ".java", ".kt", ".c",
    ".h", ".cc", ".cpp", ".hpp", ".cs", ".rb", ".php", ".swift", ".sql", ".sh", ".ps1", ".vue",
    ".svelte", ".lock", ".ini", ".cfg", ".xml",
];

/// Lowercase the message and reduce every run of punctuation to one space, so
/// a needle can be matched on word boundaries.
///
/// Matching on substrings is what made the first version useless: `"it"` is
/// inside `"capital"`, `"count"` is inside `"country"`, and every question
/// about the world scored as a pointer at something.
fn normalize(message: &str) -> String {
    let mut out = String::with_capacity(message.len() + 2);
    out.push(' ');
    let mut at_space = true;
    for ch in message.to_ascii_lowercase().chars() {
        // `.`, `/`, `\` and `_` stay inside a token so `notes.md` and
        // `docs/intro.md` survive as single words.
        if ch.is_alphanumeric() || matches!(ch, '.' | '/' | '\\' | '_' | '-') {
            out.push(ch);
            at_space = false;
        } else if !at_space {
            out.push(' ');
            at_space = true;
        }
    }
    if !out.ends_with(' ') {
        out.push(' ');
    }
    out
}

fn has_word(padded: &str, needle: &str) -> bool {
    padded.contains(&format!(" {needle} "))
}

/// How many distinct words from a list appear, so "read X and read Y" is not
/// counted twice.
fn distinct_hits(padded: &str, needles: &[&str]) -> usize {
    needles.iter().filter(|needle| has_word(padded, needle)).count()
}

fn has_extension(padded: &str) -> bool {
    padded
        .split_whitespace()
        .any(|token| EXTENSIONS.iter().any(|ext| token.ends_with(ext)))
}

fn has_path(padded: &str) -> bool {
    padded
        .split_whitespace()
        .any(|token| token.contains('/') || token.contains('\\'))
}

/// Modes whose preset reaches a tool the words may not name.
///
/// The three artifact modes build something, and `code` edits something, so a
/// follow-up inside one of them ("make it shorter", "try again", "one more")
/// has a referent the tools can reach even when the message names no file, no
/// artifact and no verb. The cost is one extra call for a question that needed
/// none, which is the asymmetry at the top of this file; the alternative is
/// answering a follow-up from nothing.
const TOOL_IN_REACH_MODES: &[&str] = &["presentation", "document", "spreadsheet", "code"];

/// Classify a turn.
///
/// `documents_named` is true when the user handed over documents this turn, and
/// `document_focused` when one is open in the reading pane. Either means a tool
/// is reachable, whatever the words say.
///
/// `remembered_mode` is the mode carried over from earlier in the conversation,
/// and only that: a mode the message itself names is already scored by its own
/// words, and counting it twice would turn "make me a deck" into `Complex` for
/// being asked in a deck conversation. A remembered mode is the opposite case -
/// the words are a follow-up ("make it shorter", "add a slide") that names no
/// file, no artifact and often no verb, while the thing being asked about is an
/// artifact the previous turn was building. Classifying that `Direct` answers
/// from nothing, which is the one mistake this function exists not to make.
pub fn triage(
    message: &str,
    documents_named: bool,
    document_focused: bool,
    remembered_mode: Option<&str>,
) -> TurnClass {
    let padded = normalize(message);
    let mut score = 0usize;

    // A path or an extension is the strongest signal there is: the user named
    // something the tools can open.
    if has_extension(&padded) || has_path(&padded) {
        score += 2;
    }
    if documents_named || document_focused {
        score += 2;
    }

    // Producing an artifact is several steps by construction.
    if ARTIFACT_NOUNS.iter().any(|noun| has_word(&padded, noun))
        && CREATION_VERBS.iter().any(|verb| has_word(&padded, verb))
    {
        score += 3;
    }

    // So is working on code. A noun alone is worth a point - "the parser" is
    // usually this workspace's parser - and the pair with a verb is what makes
    // the turn expensive.
    score += distinct_hits(&padded, CODE_NOUNS).min(2);
    if CODE_NOUNS.iter().any(|noun| has_word(&padded, noun))
        && CODE_VERBS.iter().any(|verb| has_word(&padded, verb))
    {
        score += 3;
    }

    // A follow-up inside a mode that reaches a tool. Two points is `Tool`, not
    // `Complex`: the mode says a tool is in reach, not that the turn needs
    // several of them - the planner decides that.
    if remembered_mode.is_some_and(|mode| TOOL_IN_REACH_MODES.contains(&mode)) {
        score += 2;
    }

    score += distinct_hits(&padded, COMPLEX_MARKERS) * 2;
    score += distinct_hits(&padded, TOOL_VERBS).min(2);
    score += distinct_hits(&padded, TOOL_NOUNS).min(2);
    score += distinct_hits(&padded, DEICTIC).min(1);

    match score {
        0 => TurnClass::Direct,
        1..=4 => TurnClass::Tool,
        _ => TurnClass::Complex,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn class(message: &str) -> TurnClass {
        triage(message, false, false, None)
    }

    /// The whole point: a question no tool can serve must not pay for a plan.
    #[test]
    fn a_question_about_the_world_is_direct() {
        assert_eq!(class("What is the capital of France?"), TurnClass::Direct);
        assert_eq!(class("What is 17 * 23?"), TurnClass::Direct);
        assert_eq!(class("Explain what a mutex is."), TurnClass::Direct);
    }

    /// A named file is a tool call whatever the verb is.
    #[test]
    fn a_named_file_is_a_tool_turn() {
        assert_eq!(class("Read hello.txt and tell me its first line."), TurnClass::Tool);
        assert_eq!(class("Summarise hello.txt in one sentence."), TurnClass::Tool);
        assert_eq!(class("Show me the first five lines of notes.md."), TurnClass::Tool);
    }

    /// A folder or a file count still needs a tool, even with no path.
    #[test]
    fn a_folder_question_is_a_tool_turn() {
        assert_eq!(class("How many files are in this folder?"), TurnClass::Tool);
        assert_eq!(class("Which markdown files are here?"), TurnClass::Tool);
    }

    /// Several things at once, or an artifact, is the expensive class.
    #[test]
    fn many_things_at_once_is_complex() {
        assert_eq!(
            class("Read every markdown file, compare them, and write a summary document."),
            TurnClass::Complex
        );
        assert_eq!(
            class("Build a spreadsheet of the files in this folder with their sizes."),
            TurnClass::Complex
        );
        assert_eq!(
            class("Create a presentation about this project's goals from the notes."),
            TurnClass::Complex
        );
    }

    /// The asymmetry, stated as a test: a pointer with no noun is not a
    /// licence to answer from nothing.
    #[test]
    fn a_bare_pointer_is_never_direct() {
        assert_ne!(class("what is in there?"), TurnClass::Direct);
        assert_ne!(class("what does it say?"), TurnClass::Direct);
    }

    /// A document the user handed over or has open makes every message a tool
    /// turn, because "this" suddenly has a referent.
    #[test]
    fn a_document_in_reach_makes_a_turn_a_tool_turn() {
        assert_eq!(triage("summarise it", true, false, None), TurnClass::Tool);
        assert_eq!(triage("summarise it", false, true, None), TurnClass::Tool);
    }

    /// The gap this closes: a follow-up inside an artifact conversation can
    /// name no file, no artifact and no tool verb, so the words alone score
    /// `Direct` and the turn answers from nothing.
    ///
    /// The phrases are ones that score zero by construction - no tool verb, no
    /// tool noun, no pointer. "make it shorter" is deliberately not here: it
    /// already reaches `Tool` on `make` and `it`, so it proves nothing.
    #[test]
    fn a_follow_up_inside_an_artifact_mode_reaches_a_tool() {
        for message in ["now the summary", "add a slide", "shorter please", "one more"] {
            assert_eq!(
                triage(message, false, false, None),
                TurnClass::Direct,
                "{message:?} names nothing on its own"
            );
            assert_eq!(
                triage(message, false, false, Some("presentation")),
                TurnClass::Tool,
                "{message:?} is a follow-up in a deck conversation"
            );
        }
    }

    /// A mode that writes no artifact is not a tool in reach. `research` and
    /// `general` answer questions, and a question asked in one stays `Direct`.
    #[test]
    fn a_mode_that_writes_nothing_does_not_change_the_class() {
        for mode in ["general", "research", "code_review", "debug"] {
            assert_eq!(
                triage("What is the capital of France?", false, false, Some(mode)),
                TurnClass::Direct,
                "{mode}"
            );
        }
    }

    /// A remembered mode is a floor of `Tool`, never a promotion to `Complex`:
    /// it says a tool is in reach, not that the turn needs several.
    #[test]
    fn a_remembered_mode_never_makes_a_turn_complex_on_its_own() {
        assert_eq!(
            triage("make it shorter", false, false, Some("spreadsheet")),
            TurnClass::Tool
        );
        assert_ne!(
            triage("make it shorter", false, false, Some("spreadsheet")),
            TurnClass::Complex
        );
    }

    /// A mode the message names is already scored by its own words. This
    /// function takes only a *remembered* mode for that reason, and the caller
    /// is what enforces it - see `agent::class_of`, which passes the mode only
    /// when `mode_source` is `"remembered"`. What is pinned here is that the
    /// words carry the turn on their own, so a caller that did pass a
    /// message-named mode would be adding to a score that is already enough.
    #[test]
    fn a_mode_named_in_the_message_is_already_scored_by_its_words() {
        assert_ne!(
            triage("create a presentation about the goals", false, false, None),
            TurnClass::Direct,
            "the artifact noun and creation verb are worth 3 on their own"
        );
    }

    /// The bug that made the first version useless: `"it"` is inside
    /// `"capital"` and `"count"` is inside `"countries"`, so every question
    /// about the world scored as a pointer at something.
    #[test]
    fn a_word_inside_another_word_is_not_a_signal() {
        assert_eq!(class("What is the capital of France?"), TurnClass::Direct);
        assert_eq!(class("How many countries are in Europe?"), TurnClass::Direct);
        assert_eq!(class("Explain what a mutex is."), TurnClass::Direct);
        assert_eq!(class("She wrote a letter."), TurnClass::Direct);
    }

    /// The benchmark's own prompts, pinned. If a wording change moves one of
    /// these, the before/after numbers stop meaning what they meant.
    #[test]
    fn the_benchmark_prompts_keep_their_classes() {
        let simple = [
            ("What is the capital of France?", TurnClass::Direct),
            ("What is 17 * 23?", TurnClass::Direct),
            ("Read hello.txt and tell me its first line.", TurnClass::Tool),
            ("How many files are in this folder?", TurnClass::Tool),
            ("Show me the first five lines of notes.md.", TurnClass::Tool),
            ("Summarise hello.txt in one sentence.", TurnClass::Tool),
            ("Which markdown files are here?", TurnClass::Tool),
        ];
        for (message, expected) in simple {
            assert_eq!(class(message), expected, "{message:?}");
        }
        let complex = [
            "Read every markdown file, compare them, and write a summary document.",
            "Build a spreadsheet of the files in this folder with their sizes.",
            "Create a presentation about this project's goals from the notes.",
        ];
        for message in complex {
            assert_eq!(class(message), TurnClass::Complex, "{message:?}");
        }
    }

    /// No input may fall outside the three classes, and the classifier must not
    /// panic on anything a user can type.
    #[test]
    fn nothing_falls_outside_the_three_classes() {
        for message in ["", " ", "?", "…", "a".repeat(4000).as_str(), "\n\n\t"] {
            let class = class(message);
            assert!(matches!(
                class,
                TurnClass::Direct | TurnClass::Tool | TurnClass::Complex
            ));
        }
    }

    /// The gap this closes. Every one of these names something only this
    /// workspace's code can answer, and before the code vocabulary existed
    /// each scored `Direct` - which answers from nothing.
    #[test]
    fn a_question_about_this_codebase_reaches_a_tool() {
        for message in [
            "why does the parser fail on empty input?",
            "the build breaks after the last commit",
            "run the tests",
            "fix the bug in the scheduler",
            "which function handles the retry?",
            "refactor the module that parses the header",
            "the compiler warns about an unused import",
            "what is the main problem now?",
        ] {
            assert_ne!(
                class(message),
                TurnClass::Direct,
                "{message:?} is about this workspace's code"
            );
        }
    }

    /// The other half. A word that names no part of a code base is still a
    /// question about the world, and must not pay for a plan.
    #[test]
    fn a_question_about_the_world_stays_direct() {
        for message in [
            "what is a mutex?",
            "explain what a mutex is",
            "how does garbage collection work?",
            "what is the capital of France?",
        ] {
            assert_eq!(
                class(message),
                TurnClass::Direct,
                "{message:?} names nothing in this workspace"
            );
        }
    }

    /// A code noun with no verb is deliberately a tool turn, not a direct one:
    /// asked inside a code workspace, "what is a struct" is far more often a
    /// question about *this* struct. It costs one extra call to be wrong that
    /// way, and a wrong answer to be wrong the other way.
    #[test]
    fn a_code_noun_on_its_own_reaches_a_tool() {
        for message in ["what is a struct?", "where is the parser?", "the tests, please"] {
            assert_ne!(class(message), TurnClass::Direct, "{message:?}");
        }
    }

    /// A code verb on its own is ordinary English. "test the deck" is a deck
    /// turn, and "run the report" is a report turn - neither is about code.
    #[test]
    fn a_code_verb_alone_does_not_make_a_turn_about_code() {
        assert_eq!(class("test the deck"), TurnClass::Tool);
        assert_eq!(class("run the report"), TurnClass::Tool);
        assert_eq!(
            class("build a deck from these notes"),
            TurnClass::Complex,
            "the artifact rule still owns this one"
        );
    }

    /// A follow-up in a code conversation names nothing a tool can open: "try
    /// again", "one more", "shorter please". The mode is what says a tool is in
    /// reach, exactly as it is in a deck conversation.
    #[test]
    fn a_follow_up_inside_a_code_mode_reaches_a_tool() {
        // These score zero by construction: no tool verb, no tool noun, no
        // code noun, no pointer.
        for message in ["try again", "one more", "shorter please", "and the rest"] {
            assert_eq!(
                triage(message, false, false, None),
                TurnClass::Direct,
                "{message:?} names nothing on its own"
            );
            assert_eq!(
                triage(message, false, false, Some("code")),
                TurnClass::Tool,
                "{message:?} is a follow-up in a code conversation"
            );
        }
    }

    /// The accepted cost, stated so it is a decision and not an oversight: a
    /// question that needed no tool pays one extra call inside a code
    /// conversation, exactly as it does inside a deck conversation.
    #[test]
    fn a_code_mode_costs_a_world_question_one_extra_call() {
        assert_eq!(
            triage("What is the capital of France?", false, false, None),
            TurnClass::Direct
        );
        assert_eq!(
            triage("What is the capital of France?", false, false, Some("code")),
            TurnClass::Tool,
            "the floor is the floor: the mode says a tool is in reach"
        );
    }

    /// A source file named by its extension is a path whatever the verb is.
    #[test]
    fn a_named_source_file_is_a_tool_turn() {
        for message in [
            "look at crates/jynuu-core/src/modes.rs",
            "what does main.go do?",
            "is the scheduler in scheduler.py?",
        ] {
            assert_ne!(class(message), TurnClass::Direct, "{message:?}");
        }
    }
}
