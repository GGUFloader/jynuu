//! Port of OpenCode `tool/plugin/grep.ts`.
//!
//! `grep` searches file contents with ripgrep's regex syntax (or literal
//! text), groups matches by file, and renders each matching line as
//! `  Line N: text` under `Found N matches`. Output stops at whole matches
//! before the tool-output byte limit and reports truncation with OpenCode's
//! exact notice.

use super::ripgrep::{self, RipgrepError, Submatch, MAX_LINE_CHARS, MAX_SUBMATCHES};
use super::support::path::{self, resolve_path};
use super::support::search::{bounded, SearchError, DEFAULT_SEARCH_LIMIT};
use crate::tools::{
    arg_bool, sandbox, Tool, ToolCategory, ToolContext, ToolError, ToolOutput, ToolResult,
};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

pub const NAME: &str = "grep";

pub const DESCRIPTION: &str = "Search file contents using ripgrep's regular expression syntax or literal text matching. Use it to locate specific code, symbols, or text patterns, and narrow searches with `path` or `include`. Returns matching file paths, line numbers, and line previews.";

/// `ToolOutput.MAX_BYTES`: 50 KiB.
pub const MAX_BYTES: usize = 50 * 1024;

/// One rendered match: the absolute path shown to the model plus the line and
/// its submatches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrepView {
    pub path: String,
    pub line: usize,
    pub text: String,
    pub submatches: Vec<Submatch>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrepResult {
    pub matches: Vec<GrepView>,
    pub truncated: bool,
}

fn utf16_len(text: &str) -> usize {
    text.encode_utf16().count()
}

/// `note`: a long line is previewed around its first match, which can hide the
/// others, so say how many there were.
pub fn note(matched: &GrepView) -> String {
    let count = matched.submatches.len();
    if count < 2 || utf16_len(&matched.text) <= MAX_LINE_CHARS {
        return String::new();
    }
    let shown = if count < MAX_SUBMATCHES {
        count.to_string()
    } else {
        format!("{count}+")
    };
    format!(" ({shown} matches, showing the first)")
}

/// `notice`.
pub fn notice(shown: usize) -> String {
    format!(
        "(Results are truncated: showing first {shown} results. Consider using a more specific path or pattern.)"
    )
}

/// `render`: whole matches up to the output byte limit, leaving room for the
/// truncation notice.
pub fn render(matches: &[GrepView], truncated: bool, max_bytes: usize) -> (String, bool) {
    let mut lines: Vec<String> = if matches.is_empty() {
        vec!["No matches found".to_string()]
    } else {
        vec![format!("Found {} matches", matches.len())]
    };
    let budget = max_bytes as i64 - format!("\n\n{}", notice(matches.len())).len() as i64;
    let mut bytes = lines[0].len() as i64;
    let mut current = String::new();
    let mut shown = 0usize;
    for matched in matches {
        let mut next: Vec<String> = Vec::new();
        if current != matched.path {
            if !current.is_empty() {
                next.push(String::new());
            }
            next.push(format!("{}:", matched.path));
        }
        next.push(format!("  Line {}{}: {}", matched.line, note(matched), matched.text));
        let size: usize = next.iter().map(|line| line.len() + 1).sum();
        if bytes + size as i64 > budget {
            break;
        }
        bytes += size as i64;
        lines.extend(next);
        current = matched.path.clone();
        shown += 1;
    }
    let cut = truncated || shown < matches.len();
    if cut {
        lines.push(String::new());
        lines.push(notice(shown));
    }
    (lines.join("\n"), cut)
}

/// `toModelContent`.
pub fn to_model_content(matches: &[GrepView], truncated: bool) -> String {
    render(matches, truncated, MAX_BYTES).0
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
}

/// Resolve, check and run one grep search. Error strings are the exact
/// model-facing messages from `grep.ts` / `ToolSearch`.
#[allow(clippy::too_many_arguments)]
pub async fn grep_search(
    workspace: &Path,
    pattern: &str,
    path: Option<&str>,
    include: Option<&str>,
    literal: bool,
    case_sensitive: Option<bool>,
    limit: usize,
) -> Result<GrepResult, String> {
    let workspace_abs = sandbox::absolute(workspace);
    let display_path = path.unwrap_or(".");
    let target = resolve_path(&workspace_abs, display_path, home_dir().as_deref());
    if !path::contains(&workspace_abs, &target) {
        return Err(format!("path escapes the workspace: {display_path}"));
    }
    let is_dir = match std::fs::metadata(&target) {
        Ok(metadata) => metadata.is_dir(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(format!("Search path does not exist: {display_path}"));
        }
        Err(_) => return Err(format!("Unable to grep for {pattern}")),
    };
    // type === "directory" ? root : path.dirname(root); a file search runs in
    // its parent and names the file, like rg's positional `file` argument.
    let (cwd, file) = if is_dir {
        (target.clone(), None)
    } else {
        let parent = target.parent().map(Path::to_path_buf).unwrap_or_else(|| target.clone());
        let name = target.file_name().map(|name| name.to_string_lossy().into_owned());
        (parent, name)
    };

    let pattern_owned = pattern.to_string();
    let include_owned = include.map(str::to_string);
    let search_cwd = cwd.clone();
    let found = bounded(limit, move |limit| {
        let cwd = search_cwd.clone();
        let pattern = pattern_owned.clone();
        let include = include_owned.clone();
        let file = file.clone();
        async move {
            tokio::task::spawn_blocking(move || {
                let options = ripgrep::GrepOptions {
                    pattern: &pattern,
                    file: file.as_deref(),
                    include: include.as_deref(),
                    literal,
                    case_sensitive,
                    limit,
                };
                ripgrep::grep(&cwd, &options)
            })
            .await
            .map_err(|error| RipgrepError::Failed { message: format!("ripgrep execution failed: {error}") })?
        }
    })
    .await
    .map_err(|error| match error {
        SearchError::TimedOut => SearchError::<RipgrepError>::timeout_message(),
        SearchError::Search(RipgrepError::InvalidGlob { message }) => {
            format!("Invalid glob in include {message}")
        }
        SearchError::Search(RipgrepError::InvalidPattern { message, .. }) => {
            format!("Invalid regex pattern: {message}")
        }
        SearchError::Search(RipgrepError::Failed { .. }) => format!("Unable to grep for {pattern}"),
    })?;

    let mut matches = Vec::with_capacity(found.items.len());
    for item in found.items {
        // path.relative(location.directory, path.resolve(cwd, match.entry.path)),
        // shown as path.resolve(location.directory, entry.path).
        let absolute = resolve_path(&cwd, &item.path, None);
        matches.push(GrepView {
            path: absolute.to_string_lossy().into_owned(),
            line: item.line,
            text: item.text,
            submatches: item.submatches,
        });
    }
    Ok(GrepResult { matches, truncated: found.truncated })
}

pub struct GrepTool;

#[async_trait]
impl Tool for GrepTool {
    fn name(&self) -> &'static str {
        NAME
    }

    fn description(&self) -> &'static str {
        DESCRIPTION
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "minLength": 1, "description": "Regular expression or literal text to match in file contents."},
                "path": {"type": "string", "description": "File or directory to search. Defaults to the current working directory."},
                "include": {"type": "string", "description": "Glob pattern to filter files (for example, \"*.js\" or \"*.{ts,tsx}\")"},
                "literal": {"type": "boolean", "description": "Treat `pattern` as exact text instead of a regular expression (default: false). When true, alternation (`|`) and other regex operators are matched literally; omit `literal` for regex searches."},
                "caseSensitive": {"type": "boolean", "description": "Use case-sensitive matching (default: true)."},
                "limit": {"type": "integer", "minimum": 1, "description": format!("Maximum number of matching lines to return (default: {DEFAULT_SEARCH_LIMIT})")}
            },
            "required": ["pattern"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Read
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let pattern = match args.get("pattern").and_then(Value::as_str) {
            Some(pattern) if !pattern.is_empty() => pattern.to_string(),
            _ => return Err(ToolError::Message("Pattern must not be empty".to_string())),
        };
        let path = args.get("path").and_then(Value::as_str);
        let include = args
            .get("include")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty());
        let literal = arg_bool(&args, "literal");
        let case_sensitive = args.get("caseSensitive").and_then(Value::as_bool);
        let limit = match args.get("limit") {
            None | Some(Value::Null) => None,
            Some(value) => match value.as_i64() {
                Some(limit) if limit > 0 => Some(limit as usize),
                _ => return Err(ToolError::Message("Limit must be a positive integer".to_string())),
            },
        };

        let result = grep_search(
            &ctx.workspace,
            &pattern,
            path,
            include,
            literal,
            case_sensitive,
            limit.unwrap_or(DEFAULT_SEARCH_LIMIT),
        )
        .await
        .map_err(ToolError::Message)?;
        let (content, _cut) = render(&result.matches, result.truncated, MAX_BYTES);
        let summary = if result.matches.is_empty() {
            "No matches found".to_string()
        } else {
            format!("Found {} matches", result.matches.len())
        };
        Ok(ToolOutput::text(summary, content))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn workspace(tag: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("opencode-grep-{tag}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn context(workspace: PathBuf) -> ToolContext {
        ToolContext {
            workspace,
            handed_over: Vec::new(),
            focused_document: None,
            model: None,
            reasoning_effort: Default::default(),
            background: crate::background::BackgroundCommands::new(),
            session_id: None,
            cancel: tokio_util::sync::CancellationToken::new(),
            transport: None,
        }
    }

    fn view(path: &str, line: usize, text: &str, submatches: usize) -> GrepView {
        GrepView {
            path: path.to_string(),
            line,
            text: text.to_string(),
            submatches: vec![Submatch { text: "x".to_string(), start: 0, end: 1 }; submatches],
        }
    }

    #[test]
    fn render_matches_the_ts_layout() {
        assert_eq!(render(&[], false, MAX_BYTES).0, "No matches found");
        assert_eq!(
            render(&[view("/a.txt", 1, "needle\n", 1)], false, MAX_BYTES).0,
            "Found 1 matches\n/a.txt:\n  Line 1: needle\n"
        );
        assert_eq!(
            render(
                &[view("/a.txt", 1, "x\n", 1), view("/a.txt", 2, "y\n", 1), view("/b.txt", 3, "z\n", 1)],
                false,
                MAX_BYTES
            )
            .0,
            "Found 3 matches\n/a.txt:\n  Line 1: x\n\n  Line 2: y\n\n\n/b.txt:\n  Line 3: z\n"
        );
    }

    #[test]
    fn render_reports_truncation() {
        let (content, cut) = render(&[view("/a.txt", 1, "needle\n", 1)], true, MAX_BYTES);
        assert!(cut);
        assert_eq!(
            content,
            format!(
                "Found 1 matches\n/a.txt:\n  Line 1: needle\n\n\n{}",
                notice(1)
            )
        );
    }

    #[test]
    fn note_counts_hidden_matches_on_long_lines() {
        let short = view("/a.txt", 1, "short\n", 3);
        assert_eq!(note(&short), "");
        let one = view("/a.txt", 1, &format!("{}\n", "x".repeat(2_001)), 1);
        assert_eq!(note(&one), "");
        let two = view("/a.txt", 2, &format!("{}\n", "x".repeat(2_001)), 2);
        assert_eq!(note(&two), " (2 matches, showing the first)");
        let many = view("/a.txt", 2, &format!("{}\n", "x".repeat(2_001)), 100);
        assert_eq!(note(&many), " (100+ matches, showing the first)");
    }

    #[test]
    fn render_stops_at_whole_matches_before_the_byte_budget() {
        let matches = vec![view("/a.txt", 1, "short\n", 1), view("/b.txt", 2, &format!("{}\n", "y".repeat(80)), 1)];
        let (content, cut) = render(&matches, false, 200);
        assert!(cut);
        assert!(content.starts_with("Found 2 matches\n/a.txt:\n  Line 1: short\n"));
        assert!(!content.contains("/b.txt:"));
        assert!(content.ends_with(&notice(1)));
    }

    #[tokio::test]
    async fn tool_searches_the_workspace_and_shows_absolute_paths() {
        let ws = workspace("basic");
        fs::write(ws.join("a.txt"), "needle here\nother\n").unwrap();
        let ctx = context(ws.clone());
        let result = GrepTool.execute(&ctx, json!({"pattern": "needle"})).await.unwrap();
        let a = path::resolve_path(&ws, "a.txt", None).to_string_lossy().into_owned();
        assert_eq!(result.content, format!("Found 1 matches\n{a}:\n  Line 1: needle here\n"));
        assert_eq!(result.summary, "Found 1 matches");
    }

    #[tokio::test]
    async fn tool_searches_one_explicit_file() {
        let ws = workspace("file");
        fs::write(ws.join("target.txt"), "needle\n").unwrap();
        fs::write(ws.join("other.txt"), "needle\n").unwrap();
        let ctx = context(ws.clone());
        let result = GrepTool
            .execute(&ctx, json!({"pattern": "needle", "path": "target.txt"}))
            .await
            .unwrap();
        let target = path::resolve_path(&ws, "target.txt", None).to_string_lossy().into_owned();
        assert_eq!(result.content, format!("Found 1 matches\n{target}:\n  Line 1: needle\n"));
    }

    #[tokio::test]
    async fn tool_filters_with_include() {
        let ws = workspace("include");
        fs::create_dir_all(ws.join("src")).unwrap();
        fs::write(ws.join("src/match.ts"), "needle\n").unwrap();
        fs::write(ws.join("src/skip.txt"), "needle\n").unwrap();
        let ctx = context(ws.clone());
        let result = GrepTool
            .execute(&ctx, json!({"pattern": "needle", "include": "*.ts"}))
            .await
            .unwrap();
        assert_eq!(result.summary, "Found 1 matches");
        assert!(result.content.contains("match.ts"));
        assert!(!result.content.contains("skip.txt"));
    }

    #[tokio::test]
    async fn tool_reports_no_matches() {
        let ws = workspace("none");
        fs::write(ws.join("file.txt"), "haystack\n").unwrap();
        let ctx = context(ws);
        let result = GrepTool.execute(&ctx, json!({"pattern": "needle"})).await.unwrap();
        assert_eq!(result.content, "No matches found");
        assert_eq!(result.summary, "No matches found");
    }

    #[tokio::test]
    async fn tool_reports_truncation_at_the_limit() {
        let ws = workspace("limit");
        fs::write(ws.join("a.txt"), "needle\nneedle\nneedle\n").unwrap();
        let ctx = context(ws);
        let result = GrepTool
            .execute(&ctx, json!({"pattern": "needle", "limit": 2}))
            .await
            .unwrap();
        assert!(result.content.starts_with("Found 2 matches\n"));
        assert!(result.content.ends_with(&notice(2)));
    }

    #[tokio::test]
    async fn tool_reports_errors_like_the_ts_tool() {
        let ws = workspace("errors");
        let ctx = context(ws);
        let empty = GrepTool.execute(&ctx, json!({"pattern": ""})).await.unwrap_err();
        assert_eq!(empty.to_string(), "Pattern must not be empty");

        let missing = GrepTool
            .execute(&ctx, json!({"pattern": "needle", "path": "missing"}))
            .await
            .unwrap_err();
        assert_eq!(missing.to_string(), "Search path does not exist: missing");

        let regex = GrepTool.execute(&ctx, json!({"pattern": "["})).await.unwrap_err();
        let message = regex.to_string();
        assert!(message.starts_with("Invalid regex pattern:"), "{message}");
        assert!(message.contains("unclosed character class"), "{message}");

        let include = GrepTool
            .execute(&ctx, json!({"pattern": "needle", "include": "["}))
            .await
            .unwrap_err();
        assert_eq!(
            include.to_string(),
            "Invalid glob in include '[': unclosed character class; missing ']'"
        );

        let escape = GrepTool
            .execute(&ctx, json!({"pattern": "needle", "path": "../"}))
            .await
            .unwrap_err();
        assert_eq!(escape.to_string(), "path escapes the workspace: ../");
    }

    #[tokio::test]
    async fn tool_honors_literal_and_case_sensitivity_flags() {
        let ws = workspace("flags");
        fs::write(ws.join("a.txt"), "a.b\nA.B\naxb\n").unwrap();
        let ctx = context(ws);
        let literal = GrepTool
            .execute(&ctx, json!({"pattern": "a.b", "literal": true}))
            .await
            .unwrap();
        assert_eq!(literal.summary, "Found 1 matches");
        let insensitive = GrepTool
            .execute(&ctx, json!({"pattern": "a.b", "literal": true, "caseSensitive": false}))
            .await
            .unwrap();
        assert_eq!(insensitive.summary, "Found 2 matches");
    }
}
