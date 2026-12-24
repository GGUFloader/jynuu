//! Port of OpenCode `tool/plugin/write.ts`, `file-write.ts` and the text
//! mutation parts of `file-mutation.ts`.
//!
//! `write` creates missing parent directories, keeps an existing UTF-8 BOM,
//! serializes writes to the same file, and answers with OpenCode's exact
//! success message. The formatter step (`Formatter.file`) has no counterpart
//! in this app, so `commit` returns the written text as-is.

use super::support::diff::file_diff;
use super::support::path::{self, contains, resolve_path};
use super::support::permission::edit_preview;
use super::support::text::{bom_decode_bytes, bom_has, bom_join, bom_split, is_utf8};
use crate::tools::{arg_str, Tool, ToolCategory, ToolContext, ToolError, ToolOutput, ToolResult};
use async_trait::async_trait;
use jynuu_protocol::DiffPreview;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use tokio::sync::{Mutex as AsyncMutex, OwnedMutexGuard};

// ---------------------------------------------------------------------------
// file-mutation.ts
// ---------------------------------------------------------------------------

pub const INVALID_UTF8_MESSAGE: &str = "file is not valid UTF-8. It was left unchanged because rewriting it as text would replace every byte that is not UTF-8 with U+FFFD; change it with a tool that preserves its bytes, or convert it to UTF-8 first";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextWriteResult {
    pub target: String,
    pub resource: String,
    pub existed: bool,
    pub bom: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedText {
    pub bom: bool,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MutationError {
    NotFound,
    InvalidUtf8 { path: String },
    Io(String),
}

impl MutationError {
    pub fn message(&self) -> String {
        match self {
            Self::NotFound => "File not found".to_string(),
            Self::InvalidUtf8 { .. } => INVALID_UTF8_MESSAGE.to_string(),
            Self::Io(message) => message.clone(),
        }
    }
}

/// `FileMutation.readText`: decode bytes keeping BOM as a flag.
pub fn read_text(path: &Path) -> Result<DecodedText, MutationError> {
    let bytes = fs::read(path).map_err(map_io)?;
    let (bom, text) = bom_decode_bytes(&bytes);
    Ok(DecodedText { bom, text })
}

/// `FileMutation.readEditableText`: read text that will be rewritten; refuse
/// invalid UTF-8 instead of replacing its bytes.
pub fn read_editable_text(path: &Path) -> Result<DecodedText, MutationError> {
    let bytes = fs::read(path).map_err(map_io)?;
    if !is_utf8(&bytes) {
        return Err(MutationError::InvalidUtf8 { path: path.to_string_lossy().into_owned() });
    }
    let (bom, text) = bom_decode_bytes(&bytes);
    Ok(DecodedText { bom, text })
}

/// `FileMutation.readOptionalText`: the decoded text when the file exists.
pub fn read_optional_text(path: &Path) -> Result<Option<DecodedText>, MutationError> {
    match fs::read(path) {
        Ok(bytes) => {
            let (bom, text) = bom_decode_bytes(&bytes);
            Ok(Some(DecodedText { bom, text }))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(map_io(error)),
    }
}

/// `FileMutation.writeTextPreservingBom`: retain an existing BOM and emit at
/// most one, creating missing parent directories like the file write tool.
pub fn write_text_preserving_bom(
    absolute: &Path,
    resource: &str,
    content: &str,
) -> Result<TextWriteResult, MutationError> {
    let (next_bom, next_text) = bom_split(content);
    let next_text = next_text.to_string();
    let current = match fs::read(absolute) {
        Ok(bytes) => Some(bytes),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => return Err(map_io(error)),
    };
    let existed = current.is_some();
    let bom = current.as_deref().is_some_and(|bytes| bom_has(&bytes[..bytes.len().min(3)])) || next_bom;
    if let Some(parent) = absolute.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(map_io)?;
        }
    }
    fs::write(absolute, bom_join(&next_text, bom).into_bytes()).map_err(map_io)?;
    Ok(TextWriteResult {
        target: absolute.to_string_lossy().into_owned(),
        resource: resource.to_string(),
        existed,
        bom,
    })
}

fn map_io(error: std::io::Error) -> MutationError {
    if error.kind() == std::io::ErrorKind::NotFound {
        MutationError::NotFound
    } else {
        MutationError::Io(error.to_string())
    }
}

// ---------------------------------------------------------------------------
// Per-file transaction lock (`FileMutation.withLock`)
// ---------------------------------------------------------------------------

fn file_locks() -> &'static Mutex<HashMap<String, Arc<AsyncMutex<()>>>> {
    static LOCKS: OnceLock<Mutex<HashMap<String, Arc<AsyncMutex<()>>>>> = OnceLock::new();
    LOCKS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Lock the transaction for one file, keyed the way `FileAccess.key` keys it.
pub async fn lock_file(absolute: &Path) -> OwnedMutexGuard<()> {
    let key = path::key(
        path::LOCAL_ENVIRONMENT_ID,
        &path::lexical_normalize(absolute),
    );
    let lock = {
        let mut locks = file_locks().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        locks.entry(key).or_insert_with(|| Arc::new(AsyncMutex::new(()))).clone()
    };
    lock.lock_owned().await
}

// ---------------------------------------------------------------------------
// file-write.ts
// ---------------------------------------------------------------------------

/// Resolve a file path for writing inside the workspace. The app's existing
/// sandbox boundary applies: a path outside the workspace is refused before
/// anything is written.
pub fn resolve_target(workspace: &Path, raw: &str) -> Result<(PathBuf, String), ToolError> {
    let workspace_abs = path::lexical_normalize(&crate::tools::sandbox::absolute(workspace));
    let home = home_dir();
    let resolved = resolve_path(&workspace_abs, raw, home.as_deref());
    if !contains(&workspace_abs, &resolved) {
        return Err(ToolError::Message(format!("path escapes the workspace: {raw}")));
    }
    let checked = crate::tools::sandbox::resolve_workspace(&workspace_abs, &resolved.to_string_lossy())?;
    let resource = path::resource(&workspace_abs, &checked);
    Ok((checked, resource))
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
}

/// `FileWrite.write`: resolve, approve, write.
pub async fn write_file(
    workspace: &Path,
    input_path: &str,
    content: &str,
) -> Result<TextWriteResult, String> {
    let (target, resource) = resolve_target(workspace, input_path).map_err(|error| error.to_string())?;
    let _guard = lock_file(&target).await;
    let current = read_optional_text(&target).map_err(|error| format!("Unable to write {input_path}: {}", error.message()))?;
    let (_, after_text) = bom_split(content);
    let before_text = current.as_ref().map(|text| text.text.as_str()).unwrap_or("");
    let _preview = file_diff(
        &resource,
        before_text,
        after_text,
        if current.is_some() { "modified" } else { "added" },
    );
    write_text_preserving_bom(&target, &resource, content)
        .map_err(|_| format!("Unable to write {input_path}"))
}

// ---------------------------------------------------------------------------
// Tool
// ---------------------------------------------------------------------------

pub struct WriteTool;

pub const DESCRIPTION: &str = "Writes a file to the local filesystem, overwriting if one exists.\n\nMissing parent directories are created automatically.\n\nUse this tool to create new files or overwrite existing files. For partial changes, use the edit tool instead.";

#[async_trait]
impl Tool for WriteTool {
    fn name(&self) -> &'static str {
        "write"
    }

    fn description(&self) -> &'static str {
        DESCRIPTION
    }

    fn drafted_parameter(&self) -> Option<&'static str> {
        Some("content")
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the file to write to"},
                "content": {"type": "string", "description": "Content to write to the file"}
            },
            "required": ["path", "content"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Write
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    fn approval_preview(&self, root: &Path, args: &Value) -> Option<DiffPreview> {
        let raw = arg_str(args, "path")?;
        let content = args.get("content").and_then(Value::as_str)?;
        let (target, resource) = resolve_target(root, &raw).ok()?;
        let current = read_optional_text(&target).ok().flatten();
        let (_, after) = bom_split(content);
        let before = current.as_ref().map(|text| text.text.as_str()).unwrap_or("");
        Some(edit_preview(
            &resource,
            before,
            after,
            if current.is_some() { "modified" } else { "added" },
        ))
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let input_path = arg_str(&args, "path")
            .ok_or_else(|| ToolError::Message("write requires a non-empty `path` argument".to_string()))?;
        let content = args
            .get("content")
            .and_then(Value::as_str)
            .ok_or_else(|| ToolError::Message("write requires a `content` argument".to_string()))?;
        let (target, resource) = resolve_target(&ctx.workspace, &input_path)?;
        let _guard = lock_file(&target).await;
        let current = read_optional_text(&target).map_err(|_| ToolError::Message(format!("Unable to write {input_path}")))?;
        let (_, after_text) = bom_split(content);
        let before_text = current.as_ref().map(|text| text.text.as_str()).unwrap_or("");
        let preview = file_diff(
            &resource,
            before_text,
            after_text,
            if current.is_some() { "modified" } else { "added" },
        );
        let written = write_text_preserving_bom(&target, &resource, content)
            .map_err(|_| ToolError::Message(format!("Unable to write {input_path}")))?;
        let message = format!(
            "{} file successfully: {}",
            if written.existed { "Wrote" } else { "Created" },
            written.resource
        );
        let mut output = ToolOutput::text(message.clone(), message);
        output.changed = Some(crate::tools::ChangedFile {
            path: resource.clone(),
            added: preview.additions,
            removed: preview.deletions,
            diff: preview.patch,
        });
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn workspace(tag: &str) -> PathBuf {
        let id = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("opencode-write-{tag}-{}-{id}", std::process::id()));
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

    #[tokio::test]
    async fn creating_a_file_reports_created_with_its_resource() {
        let ws = workspace("create");
        let ctx = context(ws.clone());
        let result = WriteTool
            .execute(&ctx, json!({"path": "a.txt", "content": "hello\n"}))
            .await
            .unwrap();
        assert_eq!(result.content, "Created file successfully: a.txt");
        assert_eq!(result.summary, "Created file successfully: a.txt");
        assert_eq!(fs::read_to_string(ws.join("a.txt")).unwrap(), "hello\n");
    }

    #[tokio::test]
    async fn overwriting_a_file_reports_wrote() {
        let ws = workspace("overwrite");
        fs::write(ws.join("a.txt"), "old").unwrap();
        let ctx = context(ws.clone());
        let result = WriteTool
            .execute(&ctx, json!({"path": "a.txt", "content": "new"}))
            .await
            .unwrap();
        assert_eq!(result.content, "Wrote file successfully: a.txt");
        assert_eq!(fs::read_to_string(ws.join("a.txt")).unwrap(), "new");
    }

    #[tokio::test]
    async fn missing_parent_directories_are_created() {
        let ws = workspace("parents");
        let ctx = context(ws.clone());
        let result = WriteTool
            .execute(&ctx, json!({"path": "src/deep/a.txt", "content": "x"}))
            .await
            .unwrap();
        assert_eq!(result.content, "Created file successfully: src/deep/a.txt");
        assert!(ws.join("src/deep/a.txt").is_file());
    }

    #[tokio::test]
    async fn an_existing_bom_is_preserved_and_not_duplicated() {
        let ws = workspace("bom");
        fs::write(ws.join("a.txt"), b"\xef\xbb\xbfold").unwrap();
        let ctx = context(ws.clone());
        WriteTool.execute(&ctx, json!({"path": "a.txt", "content": "new"})).await.unwrap();
        assert_eq!(fs::read(ws.join("a.txt")).unwrap(), b"\xef\xbb\xbfnew");

        // A content BOM on a file without one emits exactly one BOM.
        WriteTool.execute(&ctx, json!({"path": "b.txt", "content": "\u{feff}body"})).await.unwrap();
        assert_eq!(fs::read(ws.join("b.txt")).unwrap(), "\u{feff}body".as_bytes());

        // Content without BOM over a BOM file keeps the existing BOM once.
        WriteTool.execute(&ctx, json!({"path": "b.txt", "content": "\u{feff}\u{feff}again"})).await.unwrap();
        assert_eq!(fs::read(ws.join("b.txt")).unwrap(), "\u{feff}again".as_bytes());
    }

    #[tokio::test]
    async fn a_path_outside_the_workspace_is_refused() {
        let ws = workspace("escape");
        let ctx = context(ws);
        let error = WriteTool
            .execute(&ctx, json!({"path": "../outside.txt", "content": "x"}))
            .await
            .unwrap_err();
        assert_eq!(error.to_string(), "path escapes the workspace: ../outside.txt");
    }

    #[test]
    fn approval_preview_marks_new_and_modified_files() {
        let ws = workspace("preview");
        let added = WriteTool
            .approval_preview(&ws, &json!({"path": "n.txt", "content": "a\nb\n"}))
            .unwrap();
        assert_eq!(added.path, "n.txt");
        assert_eq!((added.added, added.removed), (2, 0));
        assert!(added.diff.starts_with("Index: n.txt\n"));

        fs::write(ws.join("m.txt"), "a\n").unwrap();
        let modified = WriteTool
            .approval_preview(&ws, &json!({"path": "m.txt", "content": "b\n"}))
            .unwrap();
        assert_eq!((modified.added, modified.removed), (1, 1));
    }

    #[tokio::test]
    async fn concurrent_writes_to_one_file_serialize_without_tearing() {
        let ws = workspace("lock");
        let a = ws.join("same.txt");
        let b = a.clone();
        let first = tokio::spawn(async move {
            let _guard = lock_file(&a).await;
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            fs::write(&a, "first").unwrap();
        });
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        let second = tokio::spawn(async move {
            let _guard = lock_file(&b).await;
            fs::write(&b, "second").unwrap();
        });
        first.await.unwrap();
        second.await.unwrap();
        assert_eq!(fs::read_to_string(ws.join("same.txt")).unwrap(), "second");
    }

    #[test]
    fn invalid_utf8_is_refused_for_editable_text() {
        let ws = workspace("utf8");
        let path = ws.join("bad.bin");
        fs::write(&path, [0xff, 0xfe, 0x00]).unwrap();
        let error = read_editable_text(&path).unwrap_err();
        assert_eq!(error.message(), INVALID_UTF8_MESSAGE);
    }
}
