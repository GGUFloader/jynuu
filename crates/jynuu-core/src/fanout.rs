//! Fan-out: one operation over a list of items, decomposed in code.
//!
//! The failure this exists for: a message asking for the same small change to
//! 24 files reached the planner as one object, and the model answered that 48
//! steps was too large instead of planning them. The job was never too large;
//! it was too large *to show the model*. So the model is not shown it.
//!
//! Detection is deliberately narrow. It needs all three of:
//!
//! 1. an append verb ("append", or "add ... to the end"),
//! 2. a quoted literal - the text to append,
//! 3. a scope that resolves to a real list of at least two files.
//!
//! Miss any one and this returns `None`, and the request reaches the planner
//! exactly as it did before. A false positive here is worse than a missed
//! fan-out: it would edit files the user did not mean, without a plan the
//! reader could inspect first.
//!
//! What it does not do: read a file's contents. Whether the line is already
//! there is the tool's business, because only the tool can act on it.

use crate::config::FANOUT_MAX_ITEMS;
use std::path::{Path, PathBuf};

/// Extensions this build will treat as a text line-ending file.
///
/// A scope that names no extension is resolved against this list rather than
/// against "every file", because appending a line to a `.gguf` is not a task
/// anyone asked for.
const TEXT_EXTENSIONS: &[&str] = &[
    ".md", ".markdown", ".txt", ".text", ".rst", ".log", ".csv", ".tsv", ".json", ".jsonl",
    ".toml", ".yaml", ".yml", ".ini", ".cfg", ".conf", ".html", ".htm", ".css", ".js", ".ts",
    ".jsx", ".tsx", ".rs", ".py", ".go", ".java", ".kt", ".c", ".h", ".cpp", ".hpp", ".cs",
    ".rb", ".php", ".swift", ".sql", ".sh", ".ps1", ".vue", ".svelte", ".xml",
];

/// A word that names an extension, so "every markdown file" is a scope.
fn extension_word(word: &str) -> Option<&'static str> {
    Some(match word {
        "markdown" => ".md",
        "text" => ".txt",
        "csv" => ".csv",
        "json" => ".json",
        "toml" => ".toml",
        "yaml" | "yml" => ".yaml",
        "log" => ".log",
        "html" => ".html",
        "css" => ".css",
        "rust" => ".rs",
        "python" => ".py",
        _ => return None,
    })
}

/// One operation over a resolved list of items.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fanout {
    /// The text to append, without quotes.
    pub line: String,
    /// The files it applies to, absolute, sorted, deduplicated.
    pub items: Vec<PathBuf>,
    /// How the user scoped it, for the plan's goal sentence.
    pub scope: String,
}

impl Fanout {
    /// How many items the plan will run this turn, and how many are left.
    ///
    /// A step is cheap here - no model call, no drafting - so the ceiling is
    /// `FANOUT_MAX_ITEMS` and not the model tier's plan budget. The tier exists
    /// because a model writing a plan loses the thread around six steps; a plan
    /// written by a `for` loop has no thread to lose.
    pub fn split(&self) -> (usize, usize) {
        let run = self.items.len().min(FANOUT_MAX_ITEMS);
        (run, self.items.len() - run)
    }
}

/// Detect a fan-out request, or say nothing.
///
/// `workspace` is the root every item is resolved against; a scope that names a
/// directory outside it is not a scope.
pub fn detect(message: &str, workspace: &Path) -> Option<Fanout> {
    let line = quoted_literal(message)?;
    if !asks_to_append(message) {
        return None;
    }
    let lower = message.to_lowercase();
    if !asks_for_each(&lower) {
        return None;
    }
    let extension = named_extension(&lower);
    let directory = named_directory(&lower, workspace);
    if extension.is_none() && directory.is_none() {
        return None;
    }
    let items = collect(workspace, directory.as_deref(), extension.as_deref());
    // One file is not a fan-out: the planner handles a single named file, and
    // its plan is the one the reader expects to see.
    if items.len() < 2 {
        return None;
    }
    Some(Fanout { line, items, scope: describe_scope(&lower, extension.as_deref(), directory.as_deref()) })
}

// ---------------------------------------------------------------------------
// What the words say
// ---------------------------------------------------------------------------

/// Words with punctuation reduced to spaces, so a needle can be matched on a
/// boundary. `.`, `/`, `\`, `_` and `-` stay inside a token so `notes.md` and
/// `docs/intro.md` survive as one word each.
fn tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for ch in text.to_lowercase().chars() {
        if ch.is_alphanumeric() || matches!(ch, '.' | '/' | '\\' | '_' | '-') {
            current.push(ch);
        } else if !current.is_empty() {
            out.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

fn has_word(text: &str, needle: &str) -> bool {
    format!(" {text} ").contains(&format!(" {needle} "))
}

/// The text to append, from the first quoted span in the message.
///
/// Straight and typographic quotes both count. A span with a newline in it is
/// not a line, and a span over 200 characters is a paragraph the user wants
/// written, not a marker appended to 24 files.
fn quoted_literal(message: &str) -> Option<String> {
    const PAIRS: [(char, char); 5] =
        [('"', '"'), ('\'', '\''), ('`', '`'), ('\u{201c}', '\u{201d}'), ('\u{2018}', '\u{2019}')];
    for (open, close) in PAIRS {
        let mut from = 0usize;
        while let Some(offset) = message[from..].find(open) {
            let start = from + offset;
            let after_open = start + open.len_utf8();
            // An apostrophe inside a word ("don't") is not an opening quote.
            let apostrophe = open == '\''
                && message[..start]
                    .chars()
                    .next_back()
                    .map(|ch| ch.is_alphanumeric())
                    .unwrap_or(false);
            if apostrophe {
                from = after_open;
                continue;
            }
            let rest = &message[after_open..];
            let Some(end) = rest.find(close) else {
                break;
            };
            let inner = rest[..end].trim();
            if !inner.is_empty() && inner.chars().count() <= 200 && !inner.contains('\n') {
                return Some(inner.to_string());
            }
            from = after_open + end + close.len_utf8();
        }
    }
    None
}

/// The operation. "append X" is the direct form; "add X to the end" and "put X
/// at the end" are the same operation said differently.
fn asks_to_append(message: &str) -> bool {
    let padded = format!(" {} ", tokens(message).join(" "));
    if has_word(&padded, "append") {
        return true;
    }
    let at_end = padded.contains(" to the end ")
        || padded.contains(" at the end ")
        || padded.contains(" on the last line ");
    let add = has_word(&padded, "add") || has_word(&padded, "put");
    add && at_end
}

/// "every", "each" or "all" - the word that makes this a list rather than one
/// file. Without it, "append X to notes.md" belongs to the planner.
fn asks_for_each(lower: &str) -> bool {
    let padded = format!(" {} ", tokens(lower).join(" "));
    ["every", "each", "all"].iter().any(|word| has_word(&padded, word))
}

/// The extension the scope names, if any.
fn named_extension(lower: &str) -> Option<String> {
    for token in tokens(lower) {
        let cleaned = token.trim_matches(|ch: char| ch == ',' || ch == ';' || ch == ':');
        if let Some(ext) = TEXT_EXTENSIONS.iter().find(|ext| cleaned == **ext) {
            return Some((*ext).to_string());
        }
        // "md" and "md files" - a bare extension without its dot.
        if !cleaned.starts_with('.') {
            if let Some(ext) = extension_word(cleaned) {
                return Some(ext.to_string());
            }
            let dotted = format!(".{cleaned}");
            if let Some(ext) = TEXT_EXTENSIONS.iter().find(|ext| dotted == **ext) {
                return Some((*ext).to_string());
            }
        }
    }
    None
}

/// The directory the scope names, if it is one that exists inside the
/// workspace.
fn named_directory(lower: &str, workspace: &Path) -> Option<PathBuf> {
    const PREPOSITIONS: [&str; 3] = ["in", "inside", "under"];
    let words = tokens(lower);
    for (index, word) in words.iter().enumerate() {
        if !PREPOSITIONS.contains(&word.as_str()) {
            continue;
        }
        for candidate in words.iter().skip(index + 1).take(3) {
            if matches!(candidate.as_str(), "the" | "a" | "an" | "my" | "our" | "this" | "that") {
                continue;
            }
            let name = candidate.trim_end_matches(['.', ',', ';', ':', ')']);
            let path = workspace.join(name);
            if path.is_dir() {
                return Some(path);
            }
            break;
        }
    }
    None
}

fn describe_scope(lower: &str, extension: Option<&str>, directory: Option<&Path>) -> String {
    let what = match (extension, directory) {
        (Some(ext), Some(dir)) => format!(
            "every {ext} file in {}",
            dir.file_name().map(|name| name.to_string_lossy().to_string()).unwrap_or_default()
        ),
        (Some(ext), None) => format!("every {ext} file in the workspace"),
        (None, Some(dir)) => format!(
            "every text file in {}",
            dir.file_name().map(|name| name.to_string_lossy().to_string()).unwrap_or_default()
        ),
        (None, None) => lower.trim().to_string(),
    };
    what
}

// ---------------------------------------------------------------------------
// Resolving the list
// ---------------------------------------------------------------------------

fn collect(root: &Path, directory: Option<&Path>, extension: Option<&str>) -> Vec<PathBuf> {
    let start = directory.unwrap_or(root);
    let mut found = Vec::new();
    walk(start, 0, extension, &mut found);
    found.sort();
    found.dedup();
    found
}

/// Directories that hold no document a user means to edit.
fn skip_dir(name: &str) -> bool {
    name.starts_with('.') || matches!(name, "target" | "node_modules" | "dist" | "build" | "vendor")
}

fn walk(dir: &Path, depth: usize, extension: Option<&str>, out: &mut Vec<PathBuf>) {
    const MAX_DEPTH: usize = 6;
    const MAX_ITEMS: usize = 512;
    if depth > MAX_DEPTH || out.len() >= MAX_ITEMS {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<_> = entries.filter_map(Result::ok).collect();
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        if out.len() >= MAX_ITEMS {
            return;
        }
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        let name = entry.file_name().to_string_lossy().to_string();
        if kind.is_dir() {
            if skip_dir(&name) {
                continue;
            }
            walk(&entry.path(), depth + 1, extension, out);
            continue;
        }
        if !kind.is_file() {
            continue;
        }
        let ext = entry
            .path()
            .extension()
            .map(|ext| format!(".{}", ext.to_string_lossy().to_lowercase()))
            .unwrap_or_default();
        let wanted = match extension {
            Some(extension) => ext == extension,
            None => TEXT_EXTENSIONS.contains(&ext.as_str()),
        };
        if wanted {
            out.push(entry.path());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn workspace() -> PathBuf {
        let root = std::env::temp_dir().join(format!("jynuu-fanout-{}", uuid_like()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("docs")).unwrap();
        std::fs::create_dir_all(root.join("docs/nested")).unwrap();
        for name in ["docs/a.md", "docs/b.md", "docs/nested/c.md", "docs/notes.txt"] {
            std::fs::write(root.join(name), "body\n").unwrap();
        }
        root
    }

    fn uuid_like() -> String {
        use std::time::{SystemTime, UNIX_EPOCH};
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        format!("{}-{nanos}", std::process::id())
    }

    /// The failure this module exists for: the same small change to 24 files.
    #[test]
    fn the_same_line_for_every_file_is_a_fanout() {
        let root = workspace();
        let fanout = detect(
            "Append \"reviewed\" to the end of every .md file in docs",
            &root,
        )
        .expect("this is the 24-file shape");
        assert_eq!(fanout.line, "reviewed");
        assert_eq!(fanout.items.len(), 3, "a.md, b.md and the nested c.md");
        assert!(fanout.items.iter().all(|path| path.extension().unwrap() == "md"));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// "add ... to the end" is the same operation said differently.
    #[test]
    fn adding_a_line_at_the_end_counts_as_appending() {
        let root = workspace();
        let fanout = detect("add 'done' to the end of all markdown files", &root)
            .expect("add + to the end + all markdown");
        assert_eq!(fanout.line, "done");
        assert_eq!(fanout.items.len(), 3);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The benchmark's own complex prompt. It says "every markdown file" and
    /// must not be mistaken for a fan-out: the operation is a summary, not an
    /// append.
    #[test]
    fn a_summary_over_every_file_is_not_a_fanout() {
        let root = workspace();
        assert!(detect(
            "Read every markdown file, compare them, and write a summary document.",
            &root
        )
        .is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// No quoted literal means there is no deterministic operation to run.
    #[test]
    fn an_operation_without_a_literal_is_left_to_the_planner() {
        let root = workspace();
        assert!(detect("Append a note to every .md file in docs", &root).is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// One file is the planner's job, not a fan-out of one.
    #[test]
    fn one_matching_file_is_not_a_fanout() {
        let root = workspace();
        let _ = std::fs::remove_dir_all(root.join("docs/nested"));
        std::fs::remove_file(root.join("docs/b.md")).unwrap();
        assert!(detect("append \"reviewed\" to every .md file in docs", &root).is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A scope that names nothing resolvable is not a scope. This is the guard
    /// against appending a line to every file in the workspace.
    #[test]
    fn a_scope_with_no_extension_and_no_folder_is_refused() {
        let root = workspace();
        assert!(detect("append \"reviewed\" to each of the 24 files", &root).is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The turn runs at most `FANOUT_MAX_ITEMS` steps; the rest travels in
    /// `Plan.remaining` rather than being dropped.
    #[test]
    fn the_split_keeps_every_item_accounted_for() {
        let fanout = Fanout {
            line: "x".into(),
            items: (0..FANOUT_MAX_ITEMS + 7).map(|index| PathBuf::from(format!("f{index}.md"))).collect(),
            scope: "every .md file".into(),
        };
        let (run, left) = fanout.split();
        assert_eq!(run, FANOUT_MAX_ITEMS);
        assert_eq!(run + left, fanout.items.len());
    }
}
