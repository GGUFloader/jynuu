//! Which mode a run starts in: the message's words, the conversation's
//! memory, the workspace's files, then the general mode.
//!
//! A mode is not a label here. It selects a preset, and a preset is a tool
//! policy, so getting this wrong is how a folder of workbooks gets answered
//! with a deck. The order and the tie-breaks below are the Python app's, and
//! the tests pin the cases that motivated them.
//!
//! One deliberate difference from the Python implementation: matching is done
//! by tokenizing the message rather than with lookaround regexes. Rust's
//! `regex` crate has no lookbehind, and a token scanner expresses the same
//! rule ("a word, not part of one") without a second regex engine.
//!
//! Code is the second kind of work this app does, and it changed one rule. A
//! workspace that holds source code must never be answered by a preset that
//! takes the shell away: "fix the parser, then rebuild the deck" is one
//! request made in one folder, and the office presets block `shell` and
//! `git`. So the detector below reports whether the workspace is a code
//! workspace, `resolve_mode` refuses to *guess* an office mode from the files
//! of one, and `presets::blocked_for` lifts the shell block when the message
//! names a format anyway.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::UNIX_EPOCH;

pub const OFFICE_ENTRIES: usize = 800;
pub const OFFICE_DEPTH: usize = 3;
pub const MAX_REMEMBERED: usize = 256;

pub const SKIP_DIRS: &[&str] = &[
    ".git", ".hg", ".svn", "__pycache__", "node_modules", "bower_components", ".venv", "venv",
    "env", ".tox", ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build", "out", "target",
    "site-packages", ".next", ".nuxt", ".cache", ".gradle", ".idea", ".vscode", "_backups",
];

/// The suffix each mode is for. `.csv` is a spreadsheet and `.pdf` is a
/// document: both decide what the folder is about, which is the question.
pub const MODE_OF_SUFFIX: &[(&str, &str)] = &[
    (".pptx", "presentation"),
    (".ppt", "presentation"),
    (".docx", "document"),
    (".doc", "document"),
    (".odt", "document"),
    (".pdf", "document"),
    (".xlsx", "spreadsheet"),
    (".xlsm", "spreadsheet"),
    (".xls", "spreadsheet"),
    (".csv", "spreadsheet"),
    (".tsv", "spreadsheet"),
    (".ods", "spreadsheet"),
];

/// The suffixes that make a folder a code workspace.
///
/// Source files only. A manifest (`Cargo.toml`, `package.json`) counts, because
/// a folder of manifests and no source is still a project, but a data file a
/// code base happens to ship (`.csv`, `.json`) does not: the question this
/// answers is "would taking the shell away break the work here", and a folder
/// of JSON is not a project.
pub const CODE_SUFFIXES: &[&str] = &[
    ".rs", ".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".java", ".kt", ".c", ".h", ".cc", ".cpp",
    ".hpp", ".cs", ".rb", ".php", ".swift", ".m", ".mm", ".scala", ".lua", ".sh", ".bash", ".ps1",
    ".sql", ".vue", ".svelte", ".gradle", ".tf",
];

/// Manifests and build files. Counted separately from source so a folder that
/// is only a project skeleton still reads as a project.
pub const PROJECT_FILES: &[&str] = &[
    "cargo.toml",
    "package.json",
    "go.mod",
    "pyproject.toml",
    "requirements.txt",
    "pom.xml",
    "build.gradle",
    "makefile",
    "cmakelists.txt",
    "gemfile",
    "composer.json",
];

const PRESENTATION_WORDS: &[&str] = &[
    "deck", "decks", "slide", "slides", "slide-deck", "powerpoint", "pptx", "ppt", "keynote",
    "presentation", "presentations",
];
const DOCUMENT_WORDS: &[&str] = &[
    "docx", "word document", "word doc", "word file", "document", "documents", "word",
];
const SPREADSHEET_WORDS: &[&str] = &[
    "spreadsheet",
    "spreadsheets",
    "excel",
    "xlsx",
    "xls",
    "workbook",
    "workbooks",
    "worksheet",
    "worksheets",
    "sheet",
    "sheets",
    "csv",
];

/// Nouns and verbs that mean the user is talking about source code.
///
/// Deliberately narrow. A word that is also an ordinary office or English word
/// is not here, because `mode_of_prompt` decides by counting hits and a tie
/// goes to the earlier mention: "build a deck" must stay a deck, so `build` is
/// out, and so are `test`, `make`, `write` and `run`. What is left is words
/// that only appear when someone is working on code.
const CODE_WORDS: &[&str] = &[
    "code", "codebase", "refactor", "refactoring", "bug", "bugfix", "compile", "compiler", "lint",
    "linter", "debug", "debugging", "function", "functions", "method", "methods", "struct", "enum",
    "trait", "interface", "module", "modules", "crate", "crates", "package", "dependency",
    "dependencies", "import", "imports", "endpoint", "api", "repo", "repository", "git", "commit",
    "commits", "branch", "diff", "rust", "python", "javascript", "typescript", "golang", "java",
    "sql", "script", "scripts", "unit-test", "unittest",
];

/// Nouns a person types for the product. A doubled final letter is a slip in
/// the word, not a different word: "excell" is a workbook, "excellent" is not.
const TOLERANT_FORMAT_WORDS: &[&str] = &[
    "excel", "xls", "xlsx", "xlsm", "ppt", "pptx", "docx", "csv", "ods", "powerpoint",
    "keynote", "word",
];

fn mode_words() -> [(&'static str, &'static [&'static str]); 4] {
    [
        ("presentation", PRESENTATION_WORDS),
        ("document", DOCUMENT_WORDS),
        ("spreadsheet", SPREADSHEET_WORDS),
        // Last, so a message that names a format and a code word on equal
        // terms ("fix the parser and rebuild the deck") keeps the format.
        ("code", CODE_WORDS),
    ]
}

/// Alphanumeric tokens with their byte offset. "slide-deck" becomes two
/// tokens, which is what the whole-word rule wants anyway.
fn tokenize(text: &str) -> Vec<(String, usize)> {
    let mut tokens = Vec::new();
    let mut start = None;
    for (offset, ch) in text.char_indices() {
        if ch.is_alphanumeric() {
            start.get_or_insert(offset);
        } else if let Some(begin) = start.take() {
            tokens.push((text[begin..offset].to_lowercase(), begin));
        }
    }
    if let Some(begin) = start {
        tokens.push((text[begin..].to_lowercase(), begin));
    }
    tokens
}

fn token_matches(token: &str, word: &str) -> bool {
    if token == word {
        return true;
    }
    // Only the final letter may double, and only for a product word.
    if TOLERANT_FORMAT_WORDS.contains(&word) {
        if let Some(last) = word.chars().last() {
            let doubled = format!("{word}{last}");
            return token == doubled;
        }
    }
    false
}

/// The mode a message names, or `None` when it names no format.
///
/// The count of words decides, not the first hit. A tie goes to the earlier
/// mention, then to the mode order: "take the spreadsheet and make it a deck"
/// is a request made while looking at a workbook.
pub fn mode_of_prompt(message: &str) -> Option<&'static str> {
    if message.trim().is_empty() {
        return None;
    }
    let tokens = tokenize(message);
    let mut best: Option<(usize, usize, usize, &'static str)> = None;
    for (order, (mode, words)) in mode_words().iter().enumerate() {
        let mut hits = 0usize;
        let mut first = usize::MAX;
        for (token, position) in &tokens {
            if words.iter().any(|word| token_matches(token, word)) {
                hits += 1;
                first = first.min(*position);
            }
        }
        if hits == 0 {
            continue;
        }
        let candidate = (hits, first, order, *mode);
        let better = match best {
            None => true,
            Some((best_hits, best_first, best_order, _)) => {
                hits > best_hits
                    || (hits == best_hits && first < best_first)
                    || (hits == best_hits && first == best_first && order < best_order)
            }
        };
        if better {
            best = Some(candidate);
        }
    }
    best.map(|(_, _, _, mode)| mode)
}

fn newest(paths: &[&Path]) -> f64 {
    paths
        .iter()
        .filter_map(|path| fs::metadata(*path).ok()?.modified().ok())
        .filter_map(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|duration| duration.as_secs_f64())
        .fold(0.0, f64::max)
}

/// The mode a set of files is about: the most of one kind, newest breaks a tie.
pub fn mode_of_files(files: &[PathBuf]) -> Option<&'static str> {
    let mut by_mode: HashMap<&'static str, Vec<&Path>> = HashMap::new();
    for path in files {
        let suffix = path
            .extension()
            .map(|ext| format!(".{}", ext.to_string_lossy().to_ascii_lowercase()))
            .unwrap_or_default();
        if let Some((_, mode)) = MODE_OF_SUFFIX.iter().find(|(s, _)| suffix.as_str() == *s) {
            by_mode.entry(mode).or_default().push(path.as_path());
        }
    }
    by_mode
        .into_iter()
        .max_by(|(mode_a, paths_a), (mode_b, paths_b)| {
            // Mirrors Python's `max(key=(len, newest, mode_name))`: on a full
            // tie the alphabetically greatest mode wins, so two machines
            // looking at the same folder answer the same thing.
            let left = (paths_a.len(), newest(paths_a), *mode_a);
            let right = (paths_b.len(), newest(paths_b), *mode_b);
            left.partial_cmp(&right).unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(mode, _)| mode)
}

/// The Office files in a workspace, breadth-first, bounded in count and depth.
pub fn office_files(workspace: &Path) -> Vec<PathBuf> {
    sweep(workspace, |lower| {
        MODE_OF_SUFFIX.iter().any(|(suffix, _)| lower.ends_with(suffix))
    })
}

/// The source files in a workspace, bounded the same way `office_files` is.
///
/// A manifest counts as code: a folder holding only `Cargo.toml` and a README
/// is a project the agent may be asked to build, and the shell is what builds
/// it.
pub fn code_files(workspace: &Path) -> Vec<PathBuf> {
    sweep(workspace, |lower| {
        CODE_SUFFIXES.iter().any(|suffix| lower.ends_with(suffix))
            || PROJECT_FILES.iter().any(|name| *name == lower)
    })
}

/// Whether this workspace is one where code work happens.
///
/// The threshold is one file, not a ratio. A repository with a single
/// `main.rs` and forty documents is still a repository, and the cost of being
/// wrong is asymmetric: calling a code folder an office folder takes the shell
/// away from work that needs it, while calling an office folder a code folder
/// only leaves a tool available that the user can still switch off.
pub fn workspace_has_code(workspace: &Path) -> bool {
    !code_files(workspace).is_empty()
}

/// The files in a workspace whose name passes `keep`, breadth-first and
/// bounded in count and depth. Both detectors share it so a folder cannot be
/// "an office folder" to one and "a code folder" to the other because they
/// walked it differently.
fn sweep(workspace: &Path, keep: impl Fn(&str) -> bool) -> Vec<PathBuf> {
    if !workspace.is_dir() {
        return Vec::new();
    }
    let mut found = Vec::new();
    let mut seen = 0usize;
    let mut queue = VecDeque::from([(workspace.to_path_buf(), 0usize)]);
    while let Some((folder, depth)) = queue.pop_front() {
        if seen >= OFFICE_ENTRIES {
            break;
        }
        let mut entries: Vec<_> = match fs::read_dir(&folder) {
            Ok(entries) => entries.filter_map(|entry| entry.ok()).collect(),
            Err(_) => continue,
        };
        entries.sort_by_key(|entry| entry.file_name());
        for entry in entries {
            seen += 1;
            if seen > OFFICE_ENTRIES {
                break;
            }
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with('.') || SKIP_DIRS.contains(&name.as_str()) {
                continue;
            }
            let file_type = match entry.file_type() {
                Ok(file_type) => file_type,
                Err(_) => continue,
            };
            if file_type.is_dir() {
                if depth < OFFICE_DEPTH {
                    queue.push_back((entry.path(), depth + 1));
                }
                continue;
            }
            if keep(&name.to_ascii_lowercase()) {
                found.push(entry.path());
            }
        }
    }
    found
}

pub fn office_counts(workspace: &Path) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for path in office_files(workspace) {
        let suffix = path
            .extension()
            .map(|ext| format!(".{}", ext.to_string_lossy().to_ascii_lowercase()))
            .unwrap_or_default();
        if let Some((_, mode)) = MODE_OF_SUFFIX.iter().find(|(s, _)| suffix.as_str() == *s) {
            *counts.entry(mode.to_string()).or_insert(0) += 1;
        }
    }
    counts
}

/// Every mode the workspace's own files speak for, code included. The mode
/// chip shows these, so a reader can see why a folder resolved the way it did.
pub fn workspace_counts(workspace: &Path) -> BTreeMap<String, usize> {
    let mut counts = office_counts(workspace);
    let code = code_files(workspace).len();
    if code > 0 {
        counts.insert("code".to_string(), code);
    }
    counts
}

pub fn mode_of_workspace(workspace: &Path) -> Option<&'static str> {
    mode_of_files(&office_files(workspace))
}
#[derive(Default)]
struct Memory {
    map: HashMap<String, String>,
    order: VecDeque<String>,
}

fn memory() -> &'static Mutex<Memory> {
    static MEMORY: OnceLock<Mutex<Memory>> = OnceLock::new();
    MEMORY.get_or_init(|| Mutex::new(Memory::default()))
}

pub fn remember_mode(conversation: Option<&str>, mode: &str) {
    let key = conversation.unwrap_or("").trim();
    if key.is_empty() || mode.is_empty() {
        return;
    }
    let mut memory = memory().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if !memory.map.contains_key(key) {
        while memory.map.len() >= MAX_REMEMBERED {
            match memory.order.pop_front() {
                Some(oldest) => {
                    memory.map.remove(&oldest);
                }
                None => break,
            }
        }
        memory.order.push_back(key.to_string());
    }
    memory.map.insert(key.to_string(), mode.to_string());
}

pub fn remembered_mode(conversation: Option<&str>) -> Option<String> {
    let key = conversation.unwrap_or("").trim();
    if key.is_empty() {
        return None;
    }
    let memory = memory().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    memory.map.get(key).cloned()
}

pub fn reset_memory() {
    let mut memory = memory().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    memory.map.clear();
    memory.order.clear();
}

/// The mode for a run, and what decided it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedMode {
    pub mode: String,
    /// "message" | "remembered" | "workspace" | "default".
    pub source: String,
    /// Whether the workspace holds source code. The caller needs this even
    /// when the mode came from the message, because an office preset chosen by
    /// the message still must not take the shell away from a code workspace -
    /// see `presets::blocked_for`.
    pub code_workspace: bool,
}

/// The mode a run gets, and what decided it.
///
/// The order is unchanged - message, memory, workspace, default - with one
/// addition: a workspace that holds code is never *guessed* to be an office
/// folder. `mode_of_workspace` counts Office files only, so a repository with
/// three `.docx` files in it resolved to `document`, and the document preset
/// blocks the shell. A code workspace therefore resolves to `code`, which
/// narrows nothing, and an office mode is reached only when the user names
/// one - in which case the shell is still available, through the floor in
/// `presets::blocked_for`.
pub fn resolve_mode(workspace: &Path, message: &str, conversation: Option<&str>) -> ResolvedMode {
    let code_workspace = workspace_has_code(workspace);
    if let Some(mode) = mode_of_prompt(message) {
        return ResolvedMode {
            mode: mode.to_string(),
            source: "message".to_string(),
            code_workspace,
        };
    }
    if let Some(mode) = remembered_mode(conversation) {
        // A remembered office mode is a decision the user made in this
        // conversation, so it stands even in a folder that also holds code -
        // but the shell floor still applies, so the follow-up is not crippled.
        return ResolvedMode { mode, source: "remembered".to_string(), code_workspace };
    }
    if code_workspace {
        return ResolvedMode {
            mode: "code".to_string(),
            source: "workspace".to_string(),
            code_workspace,
        };
    }
    if let Some(mode) = mode_of_workspace(workspace) {
        return ResolvedMode {
            mode: mode.to_string(),
            source: "workspace".to_string(),
            code_workspace,
        };
    }
    ResolvedMode {
        mode: crate::presets::DEFAULT_PRESET_ID.to_string(),
        source: "default".to_string(),
        code_workspace,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    /// `reset_memory` clears one process-global map, so every test that resets
    /// it or depends on `remember_mode` has to run alone among its peers.
    static MEMORY_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn memory_guard() -> std::sync::MutexGuard<'static, ()> {
        MEMORY_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    #[test]
    fn a_message_that_names_a_format_wins() {
        assert_eq!(mode_of_prompt("make this a deck"), Some("presentation"));
        assert_eq!(mode_of_prompt("an excell file please"), Some("spreadsheet"));
        assert_eq!(mode_of_prompt("write me a word doc"), Some("document"));
    }

    #[test]
    fn whole_words_only() {
        assert_eq!(mode_of_prompt("check my timesheet"), None);
        assert_eq!(mode_of_prompt("reset my password"), None);
        assert_eq!(mode_of_prompt("excellent work"), None);
    }

    #[test]
    fn the_earlier_mention_breaks_a_tie() {
        assert_eq!(
            mode_of_prompt("take the spreadsheet and make it a deck"),
            Some("spreadsheet")
        );
        assert_eq!(
            mode_of_prompt("take the deck and put it in a spreadsheet"),
            Some("presentation")
        );
    }

    #[test]
    fn the_newest_file_breaks_a_folder_tie() {
        let root = std::env::temp_dir().join(format!("jynuu-modes-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("a.pptx"), b"x").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        fs::write(root.join("b.xlsx"), b"x").unwrap();
        let files = office_files(&root);
        assert_eq!(mode_of_files(&files), Some("spreadsheet"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn resolution_order_is_message_memory_workspace_default() {
        let _guard = memory_guard();
        reset_memory();
        let root = std::env::temp_dir().join(format!("jynuu-order-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("notes.docx"), b"x").unwrap();
        assert_eq!(resolve_mode(&root, "hello", None).mode, "document");
        remember_mode(Some("s1"), "spreadsheet");
        assert_eq!(resolve_mode(&root, "hello", Some("s1")).mode, "spreadsheet");
        assert_eq!(
            resolve_mode(&root, "make a deck", Some("s1")),
            ResolvedMode {
                mode: "presentation".to_string(),
                source: "message".to_string(),
                code_workspace: false,
            }
        );
        let empty = root.join("empty");
        fs::create_dir_all(&empty).unwrap();
        assert_eq!(resolve_mode(&empty, "hello", None).mode, "general");
        let _ = fs::remove_dir_all(&root);
        reset_memory();
    }

    /// The bug this whole change exists for: a repository that happens to hold
    /// documents resolved to `document`, and the document preset blocks
    /// `shell` and `git`. "Fix the parser and rebuild the deck" then had
    /// no way to compile anything.
    #[test]
    fn a_workspace_with_code_is_never_guessed_to_be_an_office_folder() {
        let _guard = memory_guard();
        reset_memory();
        let root = std::env::temp_dir().join(format!("jynuu-mixed-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(root.join("src/main.rs"), b"fn main() {}").unwrap();
        fs::write(root.join("notes.docx"), b"x").unwrap();
        fs::write(root.join("plan.xlsx"), b"x").unwrap();

        let resolved = resolve_mode(&root, "what does this do", None);
        assert_eq!(resolved.mode, "code", "three office files must not outvote source");
        assert_eq!(resolved.source, "workspace");
        assert!(resolved.code_workspace);
        let _ = fs::remove_dir_all(&root);
        reset_memory();
    }

    /// Naming a format in a code folder still gets the format - the request is
    /// the user's, not the folder's - and the workspace fact rides along so the
    /// preset can keep the shell.
    #[test]
    fn a_named_format_wins_in_a_code_workspace_and_still_reports_the_code() {
        let _guard = memory_guard();
        reset_memory();
        let root = std::env::temp_dir().join(format!("jynuu-named-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("main.rs"), b"fn main() {}").unwrap();

        let resolved = resolve_mode(&root, "make a deck from the README", None);
        assert_eq!(resolved.mode, "presentation");
        assert_eq!(resolved.source, "message");
        assert!(resolved.code_workspace, "the shell floor needs this");
        let _ = fs::remove_dir_all(&root);
        reset_memory();
    }

    /// A folder of data is not a project. `data.json` is a code-shaped name in
    /// a folder nobody builds, and calling it a code workspace would leave the
    /// shell on for no reason.
    #[test]
    fn a_folder_of_data_files_is_not_a_code_workspace() {
        let root = std::env::temp_dir().join(format!("jynuu-data-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("data.json"), b"{}").unwrap();
        fs::write(root.join("rows.csv"), b"a,b").unwrap();
        assert!(!workspace_has_code(&root));
        assert_eq!(resolve_mode(&root, "hello", None).mode, "spreadsheet");
        let _ = fs::remove_dir_all(&root);
    }

    /// A manifest with no source still counts: the shell is what builds it.
    #[test]
    fn a_manifest_makes_a_folder_a_code_workspace() {
        let root = std::env::temp_dir().join(format!("jynuu-manifest-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("Cargo.toml"), b"[package]").unwrap();
        assert!(workspace_has_code(&root));
        assert_eq!(resolve_mode(&root, "hello", None).mode, "code");
        let _ = fs::remove_dir_all(&root);
    }

    /// The words that would turn an office request into a code one. `build`,
    /// `test`, `make` and `write` are ordinary English and are deliberately not
    /// code words.
    #[test]
    fn an_office_request_is_not_mistaken_for_code() {
        assert_eq!(mode_of_prompt("build a deck from these notes"), Some("presentation"));
        assert_eq!(mode_of_prompt("test the spreadsheet formulas"), Some("spreadsheet"));
        assert_eq!(mode_of_prompt("write a word doc"), Some("document"));
        assert_eq!(mode_of_prompt("refactor the parser"), Some("code"));
        assert_eq!(mode_of_prompt("fix the bug in the module"), Some("code"));
    }

    /// A tie goes to the earlier mention, and on a full tie the office mode
    /// keeps it: a request that names a format is a request for that format.
    #[test]
    fn a_format_and_a_code_word_on_equal_terms_keep_the_format() {
        assert_eq!(mode_of_prompt("the deck's code"), Some("presentation"));
        assert_eq!(mode_of_prompt("the code's deck"), Some("code"));
    }

    #[test]
    fn the_workspace_counts_name_the_code() {
        let root = std::env::temp_dir().join(format!("jynuu-counts-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        fs::write(root.join("main.rs"), b"x").unwrap();
        fs::write(root.join("lib.rs"), b"x").unwrap();
        fs::write(root.join("notes.docx"), b"x").unwrap();
        let counts = workspace_counts(&root);
        assert_eq!(counts.get("code"), Some(&2));
        assert_eq!(counts.get("document"), Some(&1));
        let _ = fs::remove_dir_all(&root);
    }

    /// "test this app" names no mode word - `test` is deliberately not one -
    /// so the workspace decides, and a workspace with Python source is a code
    /// workspace even when it also holds documents. The code preset must keep
    /// the shell and the test runner, or "test this app" cannot run a test.
    #[test]
    fn testing_this_app_in_a_code_workspace_resolves_to_code_mode() {
        let root = std::env::temp_dir().join(format!("jynuu-testing-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("invoice-desk/tests")).unwrap();
        fs::write(root.join("invoice-desk/cli.py"), b"print('hi')\n").unwrap();
        fs::write(
            root.join("invoice-desk/tests/test_cli.py"),
            b"import unittest\n\nclass T(unittest.TestCase):\n    pass\n",
        )
        .unwrap();
        fs::write(root.join("notes.docx"), b"x").unwrap();

        let resolved = resolve_mode(&root, "test this app", None);
        assert_eq!(resolved.mode, "code");
        assert_eq!(resolved.source, "workspace");
        assert!(resolved.code_workspace);
        let code = crate::presets::get("code").expect("the code preset");
        assert!(code.allows_in("run_tests", true));
        assert!(code.allows_in("shell", true));
        assert!(code.allows_in("edit", true));
        let _ = fs::remove_dir_all(&root);
    }
}
