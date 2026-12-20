//! Port of OpenCode `packages/core/src/ripgrep.ts` (the `glob` and `grep`
//! entry points, previewing, and the argument / path-normalization rules).
//!
//! OpenCode shells out to a pinned ripgrep binary. This app ships no binary,
//! so the same `rg` invocations are reproduced with `ignore` - ripgrep's own
//! directory walker - and the `regex` crate - ripgrep's own matcher -
//! configured from the exact argument lists [`glob_args`] and [`grep_args`]
//! build: standard ignore files (`.gitignore` inside a git repo, `.ignore`,
//! `.rgignore`), hidden-file filtering and `--glob` overrides applied in the
//! order ripgrep applies them.

use super::support::text::{text_boundary_head, text_boundary_tail};
use ignore::overrides::OverrideBuilder;
use ignore::WalkBuilder;
use std::path::Path;

/// `Ripgrep.MAX_SUBMATCHES`.
pub const MAX_SUBMATCHES: usize = 100;
/// `Ripgrep.MAX_LINE_CHARS`.
pub const MAX_LINE_CHARS: usize = 2_000;

/// `Ripgrep.Error`, `InvalidGlobError` and `InvalidPatternError`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RipgrepError {
    /// `InvalidGlobError`: the `--glob` value failed to parse. The message is
    /// the ripgrep stderr text after `error parsing glob `.
    InvalidGlob { message: String },
    /// `InvalidPatternError`: the regex failed to compile. The message is the
    /// ripgrep stderr text (the `regex` crate's parse error).
    InvalidPattern { pattern: String, message: String },
    /// Any other failure of the search.
    Failed { message: String },
}

impl RipgrepError {
    pub fn message(&self) -> &str {
        match self {
            Self::InvalidGlob { message } | Self::InvalidPattern { message, .. } | Self::Failed { message } => {
                message
            }
        }
    }
}

/// `normalizePath`: Windows separators become `/`; leading `./` repeats and
/// leading `/` repeats are stripped.
pub fn normalize_path(value: &str, windows: bool) -> String {
    let replaced;
    let mut path = if windows {
        replaced = value.replace('\\', "/");
        replaced.as_str()
    } else {
        value
    };
    while let Some(rest) = path.strip_prefix("./") {
        path = rest;
    }
    path.trim_start_matches('/').to_string()
}

/// The exact ripgrep argument list `Ripgrep.glob` builds. `glob`'s tool input
/// never sets `follow`, so that flag is never present.
pub fn glob_args(pattern: &str, hidden: bool) -> Vec<String> {
    let mut args = vec!["--no-config".to_string(), "--files".to_string()];
    if hidden {
        args.push("--hidden".to_string());
    }
    args.push(format!("--glob={pattern}"));
    // Positive globs override rg's hidden-file filter; exclude before applying
    // the result limit.
    if !hidden {
        args.push("--glob=!**/.*".to_string());
    }
    args.push("--glob=!**/.git/**".to_string());
    args.push(".".to_string());
    args
}

/// The `InvalidGlobError` message ripgrep reports on stderr: everything after
/// `error parsing glob `, trimmed at the end.
pub fn invalid_glob_message(error: &ignore::Error) -> String {
    let text = error.to_string();
    let message = text.strip_prefix("error parsing glob ").unwrap_or(&text);
    message.trim_end().to_string()
}

/// `Ripgrep.glob`: relative paths (normalized to `/`) of the files under
/// `cwd` matching `pattern`, at most `limit` of them.
///
/// `limit + 1` is what the bounded search asks for, so the extra result that
/// reports truncation is still produced by this walk.
pub fn glob(cwd: &Path, pattern: &str, hidden: bool, limit: usize) -> Result<Vec<String>, RipgrepError> {
    let args = glob_args(pattern, hidden);
    let mut overrides = OverrideBuilder::new(cwd);
    for arg in &args {
        if let Some(glob) = arg.strip_prefix("--glob=") {
            overrides
                .add(glob)
                .map_err(|error| RipgrepError::InvalidGlob { message: invalid_glob_message(&error) })?;
        }
    }
    let overrides = overrides
        .build()
        .map_err(|error| RipgrepError::InvalidGlob { message: invalid_glob_message(&error) })?;

    let mut builder = WalkBuilder::new(cwd);
    builder
        .hidden(!hidden)
        // rg honours `.rgignore` by default, with higher precedence than the
        // other ignore files.
        .add_custom_ignore_filename(".rgignore")
        .overrides(overrides);

    let windows = cfg!(windows);
    let mut entries: Vec<String> = Vec::new();
    for entry in builder.build().filter_map(Result::ok) {
        if !entry.file_type().is_some_and(|kind| kind.is_file()) {
            continue;
        }
        let Ok(relative) = entry.path().strip_prefix(cwd) else {
            continue;
        };
        entries.push(normalize_path(&relative.to_string_lossy(), windows));
    }
    entries.sort();
    entries.truncate(limit);
    Ok(entries)
}

// ---------------------------------------------------------------------------
// grep
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Submatch {
    pub text: String,
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrepMatch {
    /// Path relative to the search cwd, normalized to `/`.
    pub path: String,
    /// 1-based line number.
    pub line: usize,
    /// Byte offset of the line start in the file.
    pub offset: usize,
    /// Previewed line text, including its terminator.
    pub text: String,
    pub submatches: Vec<Submatch>,
}

#[derive(Debug, Clone)]
pub struct GrepOptions<'a> {
    pub pattern: &'a str,
    pub file: Option<&'a str>,
    pub include: Option<&'a str>,
    pub literal: bool,
    pub case_sensitive: Option<bool>,
    pub limit: usize,
}

/// The exact ripgrep argument list `Ripgrep.grep` builds.
pub fn grep_args(
    pattern: &str,
    include: Option<&str>,
    literal: bool,
    case_sensitive: Option<bool>,
    file: Option<&str>,
) -> Vec<String> {
    let mut args = vec![
        "--no-config".to_string(),
        "--json".to_string(),
        "--hidden".to_string(),
        "--no-messages".to_string(),
    ];
    if literal {
        args.push("--fixed-strings".to_string());
    }
    if case_sensitive == Some(false) {
        args.push("--ignore-case".to_string());
    }
    if let Some(include) = include.filter(|value| !value.is_empty()) {
        args.push(format!("--glob={include}"));
    }
    args.push("--glob=!**/.git/**".to_string());
    args.push("--".to_string());
    args.push(pattern.to_string());
    args.push(file.unwrap_or(".").to_string());
    args
}

fn utf16_len(text: &str) -> usize {
    text.encode_utf16().count()
}

/// `around`: a window of `MAX_LINE_CHARS` UTF-16 code units centred on `at`,
/// with `...` marking clipped sides.
fn around(text: &str, at: usize) -> String {
    let len = utf16_len(text);
    let half = (MAX_LINE_CHARS / 2) as i64;
    let start = (at as i64 - half).min(len as i64 - MAX_LINE_CHARS as i64).max(0) as usize;
    let rest = text_boundary_tail(text, len - start);
    let rest_len = utf16_len(&rest);
    let mut out = String::new();
    if start > 0 {
        out.push_str("...");
    }
    out.push_str(&text_boundary_head(&rest, MAX_LINE_CHARS));
    if rest_len > MAX_LINE_CHARS {
        out.push_str("...");
    }
    out
}

/// `new TextEncoder().encodeInto(text, new Uint8Array(bytes)).read`: how many
/// UTF-16 code units of `text` fit in `bytes` UTF-8 bytes.
fn encode_into_read(text: &str, bytes: usize) -> usize {
    let mut used = 0usize;
    let mut units = 0usize;
    for ch in text.chars() {
        let size = ch.len_utf8();
        if used + size > bytes {
            break;
        }
        used += size;
        units += ch.len_utf16();
    }
    units
}

/// `preview`: the line text, or a bounded window around its first match.
fn preview(raw: &[u8], match_offset: usize) -> String {
    let valid = std::str::from_utf8(raw).ok();
    let text = match valid {
        Some(text) => text.to_string(),
        None => String::from_utf8_lossy(raw).into_owned(),
    };
    if utf16_len(&text) <= MAX_LINE_CHARS {
        return text;
    }
    let at = match valid {
        Some(_) => {
            if text.len() == utf16_len(&text) {
                match_offset
            } else {
                encode_into_read(&text, match_offset)
            }
        }
        None => {
            let prefix = &raw[..match_offset.min(raw.len())];
            utf16_len(&String::from_utf8_lossy(prefix))
        }
    };
    around(&text, at)
}

fn search_file(
    path: &Path,
    display: &str,
    regex: &regex::bytes::Regex,
    limit: usize,
    out: &mut Vec<GrepMatch>,
) {
    if out.len() >= limit {
        return;
    }
    let Ok(bytes) = std::fs::read(path) else {
        return;
    };
    let mut line_number = 0usize;
    let mut offset = 0usize;
    while offset < bytes.len() && out.len() < limit {
        let end = match bytes[offset..].iter().position(|byte| *byte == b'\n') {
            Some(index) => offset + index + 1,
            None => bytes.len(),
        };
        let raw = &bytes[offset..end];
        // rg stops searching a file once it sees a NUL byte.
        if raw.contains(&0) {
            break;
        }
        line_number += 1;
        // Match the line without its terminator, the way rg's line matcher
        // does, while the reported text keeps the terminator.
        let content_end = if raw.ends_with(b"\n") { raw.len() - 1 } else { raw.len() };
        let content = &raw[..content_end];
        let found: Vec<regex::bytes::Match<'_>> = regex.find_iter(content).collect();
        if !found.is_empty() {
            let first = found[0].start();
            let submatches = found
                .iter()
                .take(MAX_SUBMATCHES)
                .map(|matched| Submatch {
                    text: String::from_utf8_lossy(matched.as_bytes()).into_owned(),
                    start: matched.start(),
                    end: matched.end(),
                })
                .collect();
            out.push(GrepMatch {
                path: display.to_string(),
                line: line_number,
                offset,
                text: preview(raw, first),
                submatches,
            });
        }
        offset = end;
    }
}

/// `Ripgrep.grep`: matching lines under `cwd` (or inside one explicit file),
/// at most `limit` of them.
pub fn grep(cwd: &Path, options: &GrepOptions<'_>) -> Result<Vec<GrepMatch>, RipgrepError> {
    let args = grep_args(
        options.pattern,
        options.include,
        options.literal,
        options.case_sensitive,
        options.file,
    );
    let mut overrides = OverrideBuilder::new(cwd);
    for arg in &args {
        if let Some(glob) = arg.strip_prefix("--glob=") {
            overrides
                .add(glob)
                .map_err(|error| RipgrepError::InvalidGlob { message: invalid_glob_message(&error) })?;
        }
    }
    let overrides = overrides
        .build()
        .map_err(|error| RipgrepError::InvalidGlob { message: invalid_glob_message(&error) })?;

    let source = if options.literal { regex::escape(options.pattern) } else { options.pattern.to_string() };
    let regex = regex::bytes::RegexBuilder::new(&source)
        .case_insensitive(options.case_sensitive == Some(false))
        .build()
        .map_err(|error| RipgrepError::InvalidPattern {
            pattern: options.pattern.to_string(),
            message: error.to_string(),
        })?;

    let windows = cfg!(windows);
    let mut matches = Vec::new();
    if let Some(file) = options.file {
        // `--glob` still filters an explicitly named file.
        if matches!(overrides.matched(Path::new(file), false), ignore::Match::Ignore(_)) {
            return Ok(matches);
        }
        search_file(&cwd.join(file), &normalize_path(file, windows), &regex, options.limit, &mut matches);
        return Ok(matches);
    }

    let mut builder = WalkBuilder::new(cwd);
    builder
        // `--hidden` is always passed by the grep tool.
        .hidden(false)
        .add_custom_ignore_filename(".rgignore")
        .overrides(overrides)
        .sort_by_file_path(|left, right| left.cmp(right));
    for entry in builder.build().filter_map(Result::ok) {
        if matches.len() >= options.limit {
            break;
        }
        if !entry.file_type().is_some_and(|kind| kind.is_file()) {
            continue;
        }
        let Ok(relative) = entry.path().strip_prefix(cwd) else {
            continue;
        };
        let display = normalize_path(&relative.to_string_lossy(), windows);
        search_file(entry.path(), &display, &regex, options.limit, &mut matches);
    }
    Ok(matches)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn workspace(tag: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("opencode-rg-{tag}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn touch(root: &Path, relative: &str) {
        let path = root.join(relative);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, "x").unwrap();
    }

    #[test]
    fn normalize_path_matches_the_ts_rules() {
        assert_eq!(normalize_path(".\\src\\a.rs", true), "src/a.rs");
        assert_eq!(normalize_path(".\\src\\a.rs", false), ".\\src\\a.rs");
        assert_eq!(normalize_path("././a/b", false), "a/b");
        assert_eq!(normalize_path("//a/b", false), "a/b");
        assert_eq!(normalize_path("./", false), "");
    }

    #[test]
    fn glob_args_match_the_ts_invocation() {
        assert_eq!(
            glob_args("*.rs", false),
            vec![
                "--no-config",
                "--files",
                "--glob=*.rs",
                "--glob=!**/.*",
                "--glob=!**/.git/**",
                ".",
            ]
        );
        assert_eq!(
            glob_args("*.rs", true),
            vec!["--no-config", "--files", "--hidden", "--glob=*.rs", "--glob=!**/.git/**", "."]
        );
    }

    #[test]
    fn glob_finds_matching_files_and_skips_hidden_and_git() {
        let root = workspace("basic");
        touch(&root, "a.rs");
        touch(&root, "src/b.rs");
        touch(&root, "src/c.txt");
        touch(&root, ".hidden.rs");
        touch(&root, ".git/config.rs");

        let found = glob(&root, "*.rs", false, 100).unwrap();
        assert_eq!(found, vec!["a.rs", "src/b.rs"]);

        let with_hidden = glob(&root, "*.rs", true, 100).unwrap();
        assert_eq!(with_hidden, vec![".hidden.rs", "a.rs", "src/b.rs"]);
    }

    #[test]
    fn glob_overrides_ignore_files_for_files_but_ignored_directories_stay_pruned() {
        let root = workspace("ignore");
        fs::create_dir_all(root.join(".git")).unwrap();
        fs::write(root.join(".gitignore"), "ignored.rs\nignored_dir/\n").unwrap();
        fs::write(root.join(".ignore"), "plain.rs\nplain_dir/\n").unwrap();
        touch(&root, "kept.rs");
        touch(&root, "ignored.rs");
        touch(&root, "plain.rs");
        touch(&root, "ignored_dir/x.rs");
        touch(&root, "plain_dir/y.rs");

        // rg's `--glob` whitelist always overrides other ignore logic for the
        // files it matches, while ignored directories are pruned before their
        // contents are ever matched.
        let found = glob(&root, "*.rs", false, 100).unwrap();
        assert_eq!(found, vec!["ignored.rs", "kept.rs", "plain.rs"]);
    }

    #[test]
    fn glob_reports_an_invalid_pattern_like_rg() {
        let root = workspace("invalid");
        let error = glob(&root, "[", false, 100).unwrap_err();
        assert_eq!(
            error,
            RipgrepError::InvalidGlob { message: "'[': unclosed character class; missing ']'".to_string() }
        );
    }

    #[test]
    fn glob_stops_at_the_limit() {
        let root = workspace("limit");
        for name in ["a.rs", "b.rs", "c.rs"] {
            touch(&root, name);
        }
        assert_eq!(glob(&root, "*.rs", false, 2).unwrap(), vec!["a.rs", "b.rs"]);
        assert_eq!(glob(&root, "*.rs", false, 3).unwrap(), vec!["a.rs", "b.rs", "c.rs"]);
    }

    fn options<'a>(pattern: &'a str, limit: usize) -> GrepOptions<'a> {
        GrepOptions { pattern, file: None, include: None, literal: false, case_sensitive: None, limit }
    }

    #[test]
    fn grep_args_match_the_ts_invocation() {
        assert_eq!(
            grep_args("needle", None, false, None, None),
            vec!["--no-config", "--json", "--hidden", "--no-messages", "--glob=!**/.git/**", "--", "needle", "."]
        );
        assert_eq!(
            grep_args("a|b", Some("*.ts"), true, Some(false), Some("target.txt")),
            vec![
                "--no-config",
                "--json",
                "--hidden",
                "--no-messages",
                "--fixed-strings",
                "--ignore-case",
                "--glob=*.ts",
                "--glob=!**/.git/**",
                "--",
                "a|b",
                "target.txt",
            ]
        );
        // Only an explicit `false` turns on --ignore-case.
        assert!(!grep_args("x", None, false, Some(true), None).contains(&"--ignore-case".to_string()));
    }

    #[test]
    fn grep_filters_by_include_and_keeps_submatch_text() {
        let root = workspace("include");
        touch(&root, "src/match.ts");
        touch(&root, "src/skip.txt");
        fs::write(root.join("src/match.ts"), "needle\n").unwrap();
        fs::write(root.join("src/skip.txt"), "needle\n").unwrap();
        let mut opts = options("needle", 10);
        opts.include = Some("*.ts");
        let found = grep(&root, &opts).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].path, "src/match.ts");
        assert_eq!(found[0].text, "needle\n");
        assert_eq!(found[0].submatches[0].text, "needle");
        assert_eq!((found[0].submatches[0].start, found[0].submatches[0].end), (0, 6));
    }

    #[test]
    fn grep_reads_lines_that_are_not_valid_utf8() {
        let root = workspace("latin1");
        fs::write(root.join("utf8.txt"), "needle\n").unwrap();
        fs::write(root.join("latin1.txt"), b"needle caf\xe9\n").unwrap();
        let found = grep(&root, &options("needle", 10)).unwrap();
        let rows: Vec<(&str, &str, &str)> = found
            .iter()
            .map(|item| (item.path.as_str(), item.text.as_str(), item.submatches[0].text.as_str()))
            .collect();
        assert_eq!(
            rows,
            vec![
                ("latin1.txt", "needle caf\u{fffd}\n", "needle"),
                ("utf8.txt", "needle\n", "needle"),
            ]
        );
    }

    #[test]
    fn grep_never_includes_git_metadata_but_includes_other_hidden_files() {
        let root = workspace("gitmeta");
        touch(&root, ".opencode/config");
        touch(&root, ".git/config");
        fs::write(root.join(".opencode/config"), "needle\n").unwrap();
        fs::write(root.join(".git/config"), "needle\n").unwrap();
        let mut opts = options("needle", 10);
        opts.include = Some("config");
        let found = grep(&root, &opts).unwrap();
        let paths: Vec<&str> = found.iter().map(|item| item.path.as_str()).collect();
        assert!(paths.contains(&".opencode/config"));
        assert!(!paths.contains(&".git/config"));
    }

    #[test]
    fn grep_previews_oversized_lines_around_the_first_match() {
        let root = workspace("oversized");
        let content = format!(
            "Cloudflare{}\n{}Cloudflare{}Cloudflare\n{}Cloudflare\n",
            "x".repeat(70 * 1024),
            "y".repeat(35 * 1024),
            "y".repeat(35 * 1024),
            "z".repeat(35 * 1024),
        );
        fs::write(root.join("generated.ts"), content).unwrap();
        let found = grep(&root, &options("Cloudflare", 10)).unwrap();
        assert_eq!(found.len(), 3);
        assert_eq!(found[0].text, format!("Cloudflare{}...", "x".repeat(1_990)));
        assert_eq!(found[0].submatches, vec![Submatch { text: "Cloudflare".to_string(), start: 0, end: 10 }]);
        assert_eq!(
            found[1].text,
            format!("...{}Cloudflare{}...", "y".repeat(1_000), "y".repeat(990))
        );
        assert_eq!(found[2].text, format!("...{}Cloudflare\n", "z".repeat(1_989)));
    }

    #[test]
    fn grep_cuts_oversized_previews_on_whole_characters() {
        let root = workspace("emoji");
        let content = format!(
            "{}😀{}tail{}\n{}tail{}😀{}\n",
            "x".repeat(1_999),
            "x".repeat(999),
            "x".repeat(2_000),
            "x".repeat(2_000),
            "x".repeat(995),
            "x".repeat(2_000),
        );
        fs::write(root.join("emoji.txt"), content).unwrap();
        let found = grep(&root, &options("tail", 10)).unwrap();
        let texts: Vec<&str> = found.iter().map(|item| item.text.as_str()).collect();
        assert_eq!(
            texts,
            vec![
                format!("...{}tail{}...", "x".repeat(999), "x".repeat(997)),
                format!("...{}tail{}...", "x".repeat(1_000), "x".repeat(995)),
            ]
        );
    }

    #[test]
    fn grep_reports_an_invalid_regex_like_rg() {
        let root = workspace("badregex");
        let error = grep(&root, &options("[", 10)).unwrap_err();
        match error {
            RipgrepError::InvalidPattern { message, .. } => {
                assert!(message.starts_with("regex parse error:"));
                assert!(message.contains("unclosed character class"));
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn grep_supports_literal_and_case_insensitive_matching() {
        let root = workspace("modes");
        fs::write(root.join("a.txt"), "a.b\nA.B\naxb\n").unwrap();

        let literal = grep(&root, &GrepOptions { literal: true, ..options("a.b", 10) }).unwrap();
        assert_eq!(literal.len(), 1);
        assert_eq!(literal[0].line, 1);

        let insensitive = grep(&root, &GrepOptions { case_sensitive: Some(false), ..options("a.b", 10) }).unwrap();
        assert_eq!(insensitive.len(), 3);
        assert_eq!(insensitive[0].line, 1);
        assert_eq!(insensitive[1].line, 2);
        assert_eq!(insensitive[2].line, 3);

        let regex = grep(&root, &options("a.b", 10)).unwrap();
        assert_eq!(regex.len(), 2);
        assert_eq!(regex[0].line, 1);
        assert_eq!(regex[1].line, 3);
    }

    #[test]
    fn grep_searches_one_explicit_file_and_stops_at_the_limit() {
        let root = workspace("explicit");
        fs::write(root.join("target.txt"), "needle\nneedle\n").unwrap();
        fs::write(root.join("other.txt"), "needle\n").unwrap();

        let mut opts = options("needle", 10);
        opts.file = Some("target.txt");
        let found = grep(&root, &opts).unwrap();
        assert_eq!(found.len(), 2);
        assert!(found.iter().all(|item| item.path == "target.txt"));

        let limited = grep(&root, &options("needle", 2)).unwrap();
        assert_eq!(limited.len(), 2);
    }

    #[test]
    fn grep_respects_gitignore_in_a_repository() {
        let root = workspace("grepignore");
        fs::create_dir_all(root.join(".git")).unwrap();
        fs::write(root.join(".gitignore"), "ignored.txt\n").unwrap();
        fs::write(root.join("ignored.txt"), "needle\n").unwrap();
        fs::write(root.join("kept.txt"), "needle\n").unwrap();
        let found = grep(&root, &options("needle", 10)).unwrap();
        let paths: Vec<&str> = found.iter().map(|item| item.path.as_str()).collect();
        assert_eq!(paths, vec!["kept.txt"]);
    }

    #[test]
    fn grep_stops_reading_a_file_at_a_nul_byte() {
        let root = workspace("binary");
        fs::write(root.join("bin.txt"), b"needle\nbefore\x00needle after\n").unwrap();
        let found = grep(&root, &options("needle", 10)).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].line, 1);
    }
}
