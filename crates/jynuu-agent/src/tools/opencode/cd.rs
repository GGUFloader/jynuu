//! Port of OpenCode `tool/plugin/cd.ts` (with `session/cwd.ts`'s `describe` /
//! `format`, `file-access.ts`'s `resolvePath`, and `environment/path.ts`'s
//! `typed` prefix rules).
//!
//! `cd` changes the session's working directory for the next step, or resets
//! it to the session default when `path` is `null`. The input schema, the
//! description, the failure messages and the success sentences are verbatim
//! from the reference.
//!
//! This app is local-only: there are no paired computers or workspace
//! sandboxes and no `machines` flag, so the tool is always registered and
//! resolves against the local host. `local:/path` addresses the local host
//! explicitly; any other environment prefix (`gpu:/work/app`,
//! `wrk_…:/workspace`) is unavailable and fails with the reference's generic
//! `Unable to change working directory to <path>` error, as an unreachable
//! environment does. `SessionCwd.describe` on the local environment is the
//! plain path, so that is what the success sentence and `Output.cwd` carry.
//!
//! The reference authorizes an external directory through the permission
//! service before probing it. This app's approval channel is a boolean card
//! that cannot see the target, so the tool stores the directory and leaves
//! path boundaries to the tools that read and write files. The store is
//! process-shared and keyed by session id, like `todowrite`'s list; other
//! tools pick it up when they are wired to it in the switchover step.

use crate::tools::opencode::support::path::{self, LOCAL_ENVIRONMENT_ID};
use crate::tools::{sandbox, Tool, ToolCategory, ToolContext, ToolError, ToolOutput, ToolResult};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

pub const NAME: &str = "cd";

/// `description`, verbatim.
pub const DESCRIPTION: &str = "Change this session's working directory. Plain paths resolve in the current working directory's environment; use `local:/path` (or `null` to reset to the session default) to return to the server host, `gpu:/work/app` for a paired computer, or `wrk_…:/workspace` for a sandbox. Takes effect from the next step (other tool calls in the same step keep the current working directory). Loads the new directory's AGENTS.md automatically; project .opencode/ plugins stay with the session's Location.";

/// `Input.path` description, verbatim.
pub const PATH_DESCRIPTION: &str = "Target directory: a path in the current working directory's environment (absolute, relative, or ~/…), an explicit computer path (`local:/path`, `gpu:/work/app`, `gpu:~/project`, or `wrk_…:/workspace`), or `null` to reset to the session's default directory.";

/// `Output = Schema.Struct({ cwd: Schema.NullOr(Schema.String), environment: Schema.NullOr(Environment.ID) })`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Output {
    pub cwd: Option<String>,
    pub environment: Option<String>,
}

/// The reference's `Input = Schema.Struct({ path: Schema.NullOr(Schema.String) })`:
/// `path` must be present, either a string or `null`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    Reset,
    Path(String),
}

pub fn parse_input(args: &Value) -> Result<Target, String> {
    match args.get("path") {
        Some(Value::Null) => Ok(Target::Reset),
        Some(Value::String(path)) => Ok(Target::Path(path.clone())),
        _ => Err("cd requires a `path` argument (a string or null)".to_string()),
    }
}

/// The reference's generic failure wrapper (`input.path ?? "default"`).
pub fn change_failed(input: Option<&str>) -> ToolError {
    ToolError::Message(format!(
        "Unable to change working directory to {}",
        input.unwrap_or("default")
    ))
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
}

/// `splitColon`: `prefix:rest` when the prefix has at least two characters,
/// so a bare Windows drive (`C:`) is never split.
fn split_colon(text: &str) -> Option<(&str, &str)> {
    let colon = text.find(':')?;
    let prefix = &text[..colon];
    if prefix.chars().count() <= 1 {
        return None;
    }
    Some((prefix, &text[colon + 1..]))
}

/// `Machine.Name`: `/^[a-z][a-z0-9-]{1,62}$/`, excluding `local`.
fn is_machine_name(value: &str) -> bool {
    if value == LOCAL_ENVIRONMENT_ID {
        return false;
    }
    let mut chars = value.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_lowercase() {
        return false;
    }
    let rest: Vec<char> = chars.collect();
    (1..=62).contains(&rest.len())
        && rest
            .iter()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == '-')
}

/// `Workspace.ID`: `/^wrk_[A-Za-z0-9_-]+$/`.
fn is_workspace_id(value: &str) -> bool {
    value
        .strip_prefix("wrk_")
        .is_some_and(|rest| !rest.is_empty() && rest.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'))
}

/// `EnvironmentPath.isEnvironmentPrefix`: a reserved prefix or a machine name.
fn is_environment_prefix(value: &str) -> bool {
    value == LOCAL_ENVIRONMENT_ID || is_workspace_id(value) || is_machine_name(value)
}

/// `EnvironmentPath.MACHINE_LIKE_PREFIX`: `/^[A-Za-z][A-Za-z0-9._-]{1,62}$/`.
fn is_machine_like_prefix(value: &str) -> bool {
    let mut chars = value.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_alphabetic() {
        return false;
    }
    let rest: Vec<char> = chars.collect();
    (1..=62).contains(&rest.len())
        && rest
            .iter()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

fn starts_with_drive_or_slash(path: &str) -> bool {
    let bytes = path.as_bytes();
    (bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'/' || bytes[2] == b'\\'))
        || path.starts_with('\\')
}

fn starts_with_drive_or_unc(path: &str) -> bool {
    let bytes = path.as_bytes();
    (bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'/' || bytes[2] == b'\\'))
        || path.starts_with("\\\\")
}

/// `EnvironmentPath.rooted`: an environment path must be rooted by its own
/// environment's rules.
fn is_rooted(environment: &str, path: &str) -> bool {
    path.starts_with('/')
        || path.starts_with('~')
        || (is_machine_name(environment) && starts_with_drive_or_slash(path))
        || (environment == LOCAL_ENVIRONMENT_ID && cfg!(windows) && starts_with_drive_or_unc(path))
}

/// `EnvironmentPath.ROOTED_REST`: `/^(?:\/(?!\/)|~|[A-Za-z]:[\\/]|\\)/`.
fn is_rooted_rest(path: &str) -> bool {
    (path.starts_with('/') && !path.starts_with("//"))
        || path.starts_with('~')
        || starts_with_drive_or_slash(path)
}

/// The path text to resolve: strips a `local:` prefix, treats other
/// environment prefixes as unavailable (the reference's failed `locate`
/// becomes the generic wrapper), and rejects an empty path.
pub fn written_path(raw: &str) -> Result<String, ToolError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ToolError::Message(
            "Working directory path must not be empty.".to_string(),
        ));
    }
    if let Some((prefix, rest)) = split_colon(trimmed) {
        if !rest.starts_with("//") {
            if is_environment_prefix(prefix) {
                if is_rooted(prefix, rest) {
                    if prefix == LOCAL_ENVIRONMENT_ID {
                        return Ok(rest.to_string());
                    }
                    // `gpu:/work/app`, `wrk_…:/workspace`: no such environment
                    // in this local-only app.
                    return Err(change_failed(Some(raw)));
                }
                // A non-rooted reserved prefix is a local folder name, as
                // `typed` leaves it when no such environment exists.
                return Ok(trimmed.to_string());
            }
            if is_machine_like_prefix(prefix) && is_rooted_rest(rest) {
                // `GPU:/work/x` and other typos: refused by `typed` so they
                // never silently resolve under the working directory.
                return Err(change_failed(Some(raw)));
            }
        }
    }
    Ok(trimmed.to_string())
}

/// Resolves `raw` against `base` (the session's current directory, or its
/// default), expanding `~` with `home`, then probes the target filesystem with
/// the reference's two directory failures.
pub fn resolve_directory(base: &Path, raw: &str, home: Option<&Path>) -> Result<PathBuf, ToolError> {
    let trimmed = raw.trim();
    let written = written_path(raw)?;
    let absolute = path::resolve_path(base, &written, home);
    match std::fs::metadata(&absolute) {
        Ok(metadata) if metadata.is_dir() => Ok(absolute),
        Ok(_) => Err(ToolError::Message(format!(
            "Working directory is not a directory: {trimmed}"
        ))),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Err(ToolError::Message(
            format!("Working directory does not exist: {trimmed}"),
        )),
        Err(_) => Err(change_failed(Some(raw))),
    }
}

/// Per-session working directories, keyed by session id (the empty string when
/// a call has no session), like `todowrite`'s store.
#[derive(Default)]
pub struct SessionCwds {
    cwds: Mutex<HashMap<String, PathBuf>>,
}

impl SessionCwds {
    fn key(session_id: Option<&str>) -> String {
        session_id.unwrap_or_default().to_string()
    }

    pub fn get(&self, session_id: Option<&str>) -> Option<PathBuf> {
        let cwds = self
            .cwds
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        cwds.get(&Self::key(session_id)).cloned()
    }

    pub fn set(&self, session_id: Option<&str>, path: PathBuf) {
        let mut cwds = self
            .cwds
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        cwds.insert(Self::key(session_id), path);
    }

    pub fn reset(&self, session_id: Option<&str>) {
        let mut cwds = self
            .cwds
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        cwds.remove(&Self::key(session_id));
    }
}

/// The process-wide store `cd` writes to.
pub fn store() -> &'static SessionCwds {
    static STORE: OnceLock<SessionCwds> = OnceLock::new();
    STORE.get_or_init(SessionCwds::default)
}

/// The session's current working directory, when `cd` has set one.
pub fn session_cwd(session_id: Option<&str>) -> Option<PathBuf> {
    store().get(session_id)
}

/// What one `cd` call changed, with the reference's structured output and
/// model-facing content.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Changed {
    pub output: Output,
    pub summary: String,
    pub content: String,
}

pub struct CdTool {
    cwds: Option<Arc<SessionCwds>>,
}

impl Default for CdTool {
    fn default() -> Self {
        Self::new()
    }
}

impl CdTool {
    pub fn new() -> Self {
        Self { cwds: None }
    }

    pub fn with_store(cwds: Arc<SessionCwds>) -> Self {
        Self { cwds: Some(cwds) }
    }

    fn cwds(&self) -> &SessionCwds {
        match &self.cwds {
            Some(cwds) => cwds.as_ref(),
            None => store(),
        }
    }

    /// The tool body, split from `Tool::execute` so callers can inspect the
    /// structured `Output` beside the content.
    pub fn apply(
        &self,
        session_id: Option<&str>,
        workspace: &Path,
        args: &Value,
    ) -> Result<Changed, ToolError> {
        match parse_input(args).map_err(ToolError::Message)? {
            Target::Reset => {
                self.cwds().reset(session_id);
                Ok(Changed {
                    output: Output {
                        cwd: None,
                        environment: None,
                    },
                    summary: "Reset working directory to the session default".to_string(),
                    content:
                        "Reset working directory to the session default from the next step."
                            .to_string(),
                })
            }
            Target::Path(raw) => {
                let default_dir = sandbox::absolute(workspace);
                let base = self
                    .cwds()
                    .get(session_id)
                    .unwrap_or_else(|| default_dir.clone());
                let home = home_dir();
                let absolute = resolve_directory(&base, &raw, home.as_deref())?;
                self.cwds().set(session_id, absolute.clone());
                // `SessionCwd.describe` on the local environment: the plain
                // path, no `machine:` prefix.
                let formatted = absolute.to_string_lossy().into_owned();
                Ok(Changed {
                    output: Output {
                        cwd: Some(formatted.clone()),
                        environment: Some(LOCAL_ENVIRONMENT_ID.to_string()),
                    },
                    summary: format!("Working directory set to {formatted}"),
                    content: format!(
                        "Working directory set to {formatted} from the next step. Other tool calls in this step still use the previous working directory."
                    ),
                })
            }
        }
    }
}

#[async_trait]
impl Tool for CdTool {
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
                "path": {
                    "type": ["string", "null"],
                    "description": PATH_DESCRIPTION
                }
            },
            "required": ["path"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Command
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let changed = self.apply(ctx.session_id.as_deref(), &ctx.workspace, &args)?;
        Ok(ToolOutput::text(changed.summary, changed.content))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::SeqCst);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "opencode-cd-tool-{tag}-{}-{nanos}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn context(workspace: PathBuf, session_id: Option<&str>) -> ToolContext {
        ToolContext {
            workspace,
            handed_over: Vec::new(),
            focused_document: None,
            model: None,
            reasoning_effort: Default::default(),
            background: crate::background::BackgroundCommands::new(),
            session_id: session_id.map(str::to_string),
            cancel: tokio_util::sync::CancellationToken::new(),
            transport: None,
        }
    }

    fn lexical(path: &Path) -> PathBuf {
        sandbox::normalize(&sandbox::absolute(path))
    }

    #[test]
    fn exposes_the_reference_name_description_and_schema() {
        let tool = CdTool::new();
        assert_eq!(tool.name(), "cd");
        assert_eq!(tool.description(), DESCRIPTION);
        assert!(tool.description().starts_with(
            "Change this session's working directory. Plain paths resolve in the current working directory's environment;"
        ));
        assert!(tool.description().ends_with(
            "Loads the new directory's AGENTS.md automatically; project .opencode/ plugins stay with the session's Location."
        ));
        assert_eq!(tool.category(), ToolCategory::Command);
        assert!(!tool.requires_approval(&json!({"path": null})));
        assert_eq!(
            tool.schema(),
            json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": ["string", "null"],
                        "description": PATH_DESCRIPTION
                    }
                },
                "required": ["path"]
            })
        );
    }

    #[test]
    fn parses_the_path_schema() {
        assert_eq!(parse_input(&json!({"path": null})).unwrap(), Target::Reset);
        assert_eq!(
            parse_input(&json!({"path": "/work/app", "extra": 1})).unwrap(),
            Target::Path("/work/app".to_string())
        );
        assert_eq!(
            parse_input(&json!({"path": ""})).unwrap(),
            Target::Path(String::new())
        );
        assert_eq!(
            parse_input(&json!({})).unwrap_err(),
            "cd requires a `path` argument (a string or null)"
        );
        assert_eq!(
            parse_input(&json!({"path": 3})).unwrap_err(),
            "cd requires a `path` argument (a string or null)"
        );
    }

    #[test]
    fn machine_names_workspace_ids_and_prefixes_match_the_reference() {
        assert!(is_machine_name("gpu"));
        assert!(is_machine_name("work-1"));
        assert!(!is_machine_name("local"));
        assert!(!is_machine_name("g"));
        assert!(!is_machine_name("GPU"));
        assert!(is_workspace_id("wrk_abc-1_2"));
        assert!(!is_workspace_id("wrk_"));
        assert!(!is_workspace_id("wrk_a/b"));
        assert!(is_environment_prefix("local"));
        assert!(is_environment_prefix("gpu"));
        assert!(is_environment_prefix("wrk_x"));
        // A machine name is any lowercase dashed name; "folder" is a valid
        // machine name even when no such machine exists.
        assert!(is_environment_prefix("folder"));
        assert!(!is_environment_prefix("Folder"));
        assert!(!is_environment_prefix("a"));
        assert!(is_machine_like_prefix("GPU"));
        assert!(!is_machine_like_prefix("a"));
        assert!(!is_machine_like_prefix("gpu/x"));
    }

    #[test]
    fn written_path_handles_local_and_unavailable_environments() {
        assert_eq!(written_path("  /tmp/work  ").unwrap(), "/tmp/work");
        assert_eq!(written_path("local:/tmp/work").unwrap(), "/tmp/work");
        assert_eq!(written_path("local:~/work").unwrap(), "~/work");
        // A bare Windows drive is not an environment prefix.
        assert_eq!(written_path("C:/work").unwrap(), "C:/work");
        // A URL is not an environment prefix.
        assert_eq!(written_path("https://example.com").unwrap(), "https://example.com");
        assert_eq!(
            written_path("   ").unwrap_err().to_string(),
            "Working directory path must not be empty."
        );
        assert_eq!(
            written_path("gpu:/work/app").unwrap_err().to_string(),
            "Unable to change working directory to gpu:/work/app"
        );
        assert_eq!(
            written_path("wrk_abc:/workspace").unwrap_err().to_string(),
            "Unable to change working directory to wrk_abc:/workspace"
        );
        assert_eq!(
            written_path("GPU:/work/x").unwrap_err().to_string(),
            "Unable to change working directory to GPU:/work/x"
        );
        // Non-rooted `name:rest` stays a plain local path.
        assert_eq!(written_path("local:relative").unwrap(), "local:relative");
    }

    #[test]
    fn resolve_directory_checks_existence_and_kind() {
        let root = temp_dir("resolve");
        let sub = root.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        let file = root.join("file.txt");
        std::fs::write(&file, b"x").unwrap();

        assert_eq!(resolve_directory(&root, "sub", None).unwrap(), lexical(&sub));
        assert_eq!(resolve_directory(&root, "sub/../sub", None).unwrap(), lexical(&sub));
        assert_eq!(
            resolve_directory(&root, "nope", None).unwrap_err().to_string(),
            "Working directory does not exist: nope"
        );
        assert_eq!(
            resolve_directory(&root, "  nope  ", None).unwrap_err().to_string(),
            "Working directory does not exist: nope"
        );
        assert_eq!(
            resolve_directory(&root, "file.txt", None).unwrap_err().to_string(),
            "Working directory is not a directory: file.txt"
        );
        assert_eq!(
            resolve_directory(&root, "   ", None).unwrap_err().to_string(),
            "Working directory path must not be empty."
        );

        // `~` expands against the supplied home directory.
        let home = temp_dir("home");
        let project = home.join("project");
        std::fs::create_dir_all(&project).unwrap();
        assert_eq!(
            resolve_directory(&root, "~/project", Some(&home)).unwrap(),
            lexical(&project)
        );
        assert_eq!(
            resolve_directory(&root, "~", Some(&home)).unwrap(),
            lexical(&home)
        );

        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&home);
    }

    #[tokio::test]
    async fn sets_resets_and_resolves_relative_to_the_session_cwd() {
        let root = temp_dir("session");
        let sub = root.join("sub");
        let inner = sub.join("inner");
        std::fs::create_dir_all(&inner).unwrap();
        let store = Arc::new(SessionCwds::default());
        let tool = CdTool::with_store(store.clone());
        let ctx = context(root.clone(), Some("ses_1"));

        // Relative to the default workspace.
        let output = tool.execute(&ctx, json!({"path": "sub"})).await.unwrap();
        let expected = lexical(&sub).to_string_lossy().into_owned();
        assert_eq!(
            output.content,
            format!("Working directory set to {expected} from the next step. Other tool calls in this step still use the previous working directory.")
        );
        assert_eq!(store.get(Some("ses_1")), Some(lexical(&sub)));

        let changed = tool
            .apply(Some("ses_apply"), &root, &json!({"path": "sub"}))
            .unwrap();
        assert_eq!(
            changed.output,
            Output {
                cwd: Some(expected.clone()),
                environment: Some("local".to_string())
            }
        );
        assert_eq!(store.get(Some("ses_apply")), Some(lexical(&sub)));

        // Relative to the stored cwd, then back up.
        tool.execute(&ctx, json!({"path": "inner"})).await.unwrap();
        assert_eq!(store.get(Some("ses_1")), Some(lexical(&inner)));
        tool.execute(&ctx, json!({"path": ".."})).await.unwrap();
        assert_eq!(store.get(Some("ses_1")), Some(lexical(&sub)));

        // Another session keeps the default.
        assert_eq!(store.get(Some("ses_2")), None);
        tool.execute(&context(root.clone(), Some("ses_2")), json!({"path": "sub"}))
            .await
            .unwrap();
        assert_eq!(store.get(Some("ses_2")), Some(lexical(&sub)));

        // `local:` prefix addresses the local host.
        tool.execute(
            &ctx,
            json!({"path": format!("local:{expected}")}),
        )
        .await
        .unwrap();
        assert_eq!(store.get(Some("ses_1")), Some(lexical(&sub)));

        // Reset returns to the session default.
        let changed = tool.apply(Some("ses_1"), &root, &json!({"path": null})).unwrap();
        assert_eq!(
            changed.output,
            Output {
                cwd: None,
                environment: None
            }
        );
        assert_eq!(
            changed.content,
            "Reset working directory to the session default from the next step."
        );
        assert_eq!(store.get(Some("ses_1")), None);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn failures_leave_the_stored_cwd_alone() {
        let root = temp_dir("failure");
        let sub = root.join("sub");
        std::fs::create_dir_all(&sub).unwrap();
        let file = root.join("file.txt");
        std::fs::write(&file, b"x").unwrap();
        let store = Arc::new(SessionCwds::default());
        let tool = CdTool::with_store(store.clone());
        let ctx = context(root.clone(), Some("ses_1"));
        tool.execute(&ctx, json!({"path": "sub"})).await.unwrap();

        let error = tool
            .execute(&ctx, json!({"path": "missing"}))
            .await
            .unwrap_err();
        assert_eq!(error.to_string(), "Working directory does not exist: missing");
        assert_eq!(store.get(Some("ses_1")), Some(lexical(&sub)));

        let error = tool
            .execute(&ctx, json!({"path": "../file.txt"}))
            .await
            .unwrap_err();
        assert_eq!(error.to_string(), "Working directory is not a directory: ../file.txt");

        let error = tool
            .execute(&ctx, json!({"path": "gpu:/work/app"}))
            .await
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "Unable to change working directory to gpu:/work/app"
        );
        assert_eq!(store.get(Some("ses_1")), Some(lexical(&sub)));

        // The workspace default resolves again after reset.
        tool.execute(&ctx, json!({"path": null})).await.unwrap();
        tool.execute(&ctx, json!({"path": "sub"})).await.unwrap();
        assert_eq!(store.get(Some("ses_1")), Some(lexical(&sub)));

        let _ = std::fs::remove_dir_all(&root);
    }
}
