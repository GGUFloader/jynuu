//! Port of OpenCode `tool/plugin/glob.ts`.
//!
//! `glob` searches file paths with a glob pattern under a workspace directory.
//! It defaults to `DEFAULT_SEARCH_LIMIT` results, reports the same
//! `No files found` / truncation lines as OpenCode, and shows the model
//! absolute paths while keeping workspace-relative entries for itself.

use super::ripgrep::{self, RipgrepError};
use super::support::path::{self, resolve_path};
use super::support::search::{bounded, SearchError, DEFAULT_SEARCH_LIMIT};
use crate::tools::{
    arg_bool, arg_str, sandbox, Tool, ToolCategory, ToolContext, ToolError, ToolOutput, ToolResult,
};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

pub const NAME: &str = "glob";

pub const DESCRIPTION: &str = r#"Search file paths using a glob pattern (examples: "**/*.ts", "src/**/*.tsx")."#;

/// `toModelContent`: one path per line, or `No files found`, plus the
/// truncation notice when the search hit its limit.
pub fn to_model_content(entries: &[String], truncated: bool) -> String {
    let mut lines: Vec<String> = if entries.is_empty() {
        vec!["No files found".to_string()]
    } else {
        entries.to_vec()
    };
    if truncated {
        lines.push(String::new());
        lines.push(format!(
            "(Results are truncated: showing first {} results. Consider using a more specific path or pattern.)",
            entries.len()
        ));
    }
    lines.join("\n")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlobResult {
    /// Entries relative to the workspace with `/` separators, sorted.
    pub entries: Vec<String>,
    /// The same entries as absolute paths, the way OpenCode shows them to the
    /// model (`path.resolve(location.directory, entry.path)`).
    pub content_paths: Vec<String>,
    pub truncated: bool,
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
}

/// Resolve, check and run one glob search. Error strings are the exact
/// model-facing messages from `glob.ts` / `ToolSearch`.
pub async fn glob_search(
    workspace: &Path,
    pattern: &str,
    search_path: &str,
    hidden: bool,
    limit: usize,
) -> Result<GlobResult, String> {
    let workspace_abs = sandbox::absolute(workspace);
    let target = resolve_path(&workspace_abs, search_path, home_dir().as_deref());
    if !path::contains(&workspace_abs, &target) {
        return Err(format!("path escapes the workspace: {search_path}"));
    }
    match std::fs::metadata(&target) {
        Ok(metadata) if !metadata.is_dir() => {
            return Err(format!("Search path is not a directory: {search_path}"));
        }
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(format!("Search path does not exist: {search_path}"));
        }
        Err(_) => return Err(format!("Unable to find files matching {pattern}")),
    }

    let root = target.clone();
    let bounded_result = bounded(limit, move |limit| {
        let root = root.clone();
        let pattern = pattern.to_string();
        async move {
            tokio::task::spawn_blocking(move || ripgrep::glob(&root, &pattern, hidden, limit))
                .await
                .map_err(|error| RipgrepError::Failed { message: format!("ripgrep execution failed: {error}") })?
        }
    })
    .await;
    let found = bounded_result.map_err(|error| match error {
        SearchError::TimedOut => SearchError::<RipgrepError>::timeout_message(),
        SearchError::Search(RipgrepError::InvalidGlob { message }) => {
            format!("Invalid glob in pattern {message}")
        }
        SearchError::Search(RipgrepError::InvalidPattern { .. })
        | SearchError::Search(RipgrepError::Failed { .. }) => {
            format!("Unable to find files matching {pattern}")
        }
    })?;

    let mut entries = Vec::with_capacity(found.items.len());
    let mut content_paths = Vec::with_capacity(found.items.len());
    for relative_to_root in &found.items {
        // path.relative(location.directory, path.resolve(root, entry.path))
        let absolute = resolve_path(&target, relative_to_root, None);
        let relative_to_workspace = path::relative_path(&workspace_abs, &absolute);
        let entry = path::slash(&relative_to_workspace.to_string_lossy());
        content_paths.push(absolute.to_string_lossy().into_owned());
        entries.push(entry);
    }
    Ok(GlobResult { entries, content_paths, truncated: found.truncated })
}

pub struct GlobTool;

#[async_trait]
impl Tool for GlobTool {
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
                "pattern": {"type": "string", "description": "Glob pattern to match files against"},
                "path": {"type": "string", "description": "Directory to search. Defaults to the current working directory."},
                "hidden": {"type": "boolean", "description": "Include hidden files and directories (default: false)."},
                "limit": {"type": "integer", "minimum": 1, "description": format!("Maximum number of matching files to return (default: {DEFAULT_SEARCH_LIMIT})")}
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
        let pattern = arg_str(&args, "pattern")
            .ok_or_else(|| ToolError::Message("glob requires a non-empty `pattern` argument".to_string()))?;
        let search_path = args.get("path").and_then(Value::as_str).unwrap_or(".");
        let hidden = arg_bool(&args, "hidden");
        let limit = match args.get("limit") {
            None | Some(Value::Null) => None,
            Some(value) => match value.as_i64() {
                Some(limit) if limit > 0 => Some(limit as usize),
                _ => return Err(ToolError::Message("Limit must be a positive integer".to_string())),
            },
        };

        let result =
            glob_search(&ctx.workspace, &pattern, search_path, hidden, limit.unwrap_or(DEFAULT_SEARCH_LIMIT))
                .await
                .map_err(ToolError::Message)?;
        let content = to_model_content(&result.content_paths, result.truncated);
        let summary = if result.entries.is_empty() {
            "No files found".to_string()
        } else {
            format!("Found {} files matching {pattern}", result.entries.len())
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
        let dir = std::env::temp_dir().join(format!("opencode-glob-{tag}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn touch(root: &Path, relative: &str) {
        let path = root.join(relative);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, "x").unwrap();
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

    #[test]
    fn to_model_content_matches_the_ts_text() {
        assert_eq!(to_model_content(&[], false), "No files found");
        assert_eq!(
            to_model_content(&["/a.rs".to_string(), "/b.rs".to_string()], true),
            "/a.rs\n/b.rs\n\n(Results are truncated: showing first 2 results. Consider using a more specific path or pattern.)"
        );
    }

    #[tokio::test]
    async fn tool_lists_matching_files_as_absolute_paths() {
        let ws = workspace("basic");
        touch(&ws, "src/b.rs");
        touch(&ws, "a.rs");
        touch(&ws, "note.txt");
        let ctx = context(ws.clone());
        let result = GlobTool.execute(&ctx, json!({"pattern": "**/*.rs"})).await.unwrap();
        let a = path::resolve_path(&ws, "a.rs", None).to_string_lossy().into_owned();
        let b = path::resolve_path(&ws, "src/b.rs", None).to_string_lossy().into_owned();
        assert_eq!(result.content, format!("{a}\n{b}"));
        assert_eq!(result.summary, "Found 2 files matching **/*.rs");
    }

    #[tokio::test]
    async fn tool_searches_only_the_given_directory() {
        let ws = workspace("subdir");
        touch(&ws, "sub/x.rs");
        touch(&ws, "other/y.rs");
        let ctx = context(ws.clone());
        let result = GlobTool.execute(&ctx, json!({"pattern": "*.rs", "path": "sub"})).await.unwrap();
        let x = path::resolve_path(&ws, "sub/x.rs", None).to_string_lossy().into_owned();
        assert_eq!(result.content, x);
    }

    #[tokio::test]
    async fn tool_hides_dotfiles_unless_hidden_is_set() {
        let ws = workspace("hidden");
        touch(&ws, "visible.rs");
        touch(&ws, ".dot.rs");
        let ctx = context(ws.clone());
        let hidden = GlobTool.execute(&ctx, json!({"pattern": "*.rs"})).await.unwrap();
        assert_eq!(hidden.summary, "Found 1 files matching *.rs");
        let shown = GlobTool
            .execute(&ctx, json!({"pattern": "*.rs", "hidden": true}))
            .await
            .unwrap();
        assert_eq!(shown.summary, "Found 2 files matching *.rs");
        assert!(shown.content.contains(".dot.rs"));
    }

    #[tokio::test]
    async fn tool_reports_truncation_at_the_limit() {
        let ws = workspace("limit");
        for name in ["a.rs", "b.rs", "c.rs"] {
            touch(&ws, name);
        }
        let ctx = context(ws.clone());
        let result = GlobTool.execute(&ctx, json!({"pattern": "*.rs", "limit": 2})).await.unwrap();
        let a = path::resolve_path(&ws, "a.rs", None).to_string_lossy().into_owned();
        let b = path::resolve_path(&ws, "b.rs", None).to_string_lossy().into_owned();
        assert_eq!(
            result.content,
            format!(
                "{a}\n{b}\n\n(Results are truncated: showing first 2 results. Consider using a more specific path or pattern.)"
            )
        );
    }

    #[tokio::test]
    async fn tool_says_no_files_found() {
        let ws = workspace("empty");
        let ctx = context(ws);
        let result = GlobTool.execute(&ctx, json!({"pattern": "*.rs"})).await.unwrap();
        assert_eq!(result.content, "No files found");
        assert_eq!(result.summary, "No files found");
    }

    #[tokio::test]
    async fn tool_reports_missing_and_non_directory_paths() {
        let ws = workspace("paths");
        touch(&ws, "a.txt");
        let ctx = context(ws);
        let missing = GlobTool
            .execute(&ctx, json!({"pattern": "*", "path": "nope"}))
            .await
            .unwrap_err();
        assert_eq!(missing.to_string(), "Search path does not exist: nope");
        let file = GlobTool
            .execute(&ctx, json!({"pattern": "*", "path": "a.txt"}))
            .await
            .unwrap_err();
        assert_eq!(file.to_string(), "Search path is not a directory: a.txt");
    }

    #[tokio::test]
    async fn tool_refuses_a_path_outside_the_workspace() {
        let ws = workspace("escape");
        let ctx = context(ws);
        let error = GlobTool
            .execute(&ctx, json!({"pattern": "*", "path": "../"}))
            .await
            .unwrap_err();
        assert_eq!(error.to_string(), "path escapes the workspace: ../");
    }

    #[tokio::test]
    async fn tool_reports_an_invalid_glob() {
        let ws = workspace("invalid");
        let ctx = context(ws);
        let error = GlobTool.execute(&ctx, json!({"pattern": "["})).await.unwrap_err();
        assert_eq!(
            error.to_string(),
            "Invalid glob in pattern '[': unclosed character class; missing ']'"
        );
    }

    #[tokio::test]
    async fn tool_refuses_a_non_positive_limit() {
        let ws = workspace("zero");
        let ctx = context(ws);
        let error = GlobTool.execute(&ctx, json!({"pattern": "*", "limit": 0})).await.unwrap_err();
        assert_eq!(error.to_string(), "Limit must be a positive integer");
    }
}
