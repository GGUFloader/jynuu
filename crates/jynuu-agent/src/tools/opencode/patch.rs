//! Port of OpenCode `tool/plugin/patch.ts`.
//!
//! `patch` applies a multi-file patch envelope (`*** Begin Patch` ...
//! `*** End Patch`) sequentially: add, update (optionally moving the file),
//! and delete hunks. Every hunk is verified and derived before anything is
//! written; writes then run in hunk order and a failure reports the files
//! already completed. The formatter service has no counterpart in this app,
//! so files are read back unchanged after writing.

use super::support::diff::{file_diff, FileDiff};
use super::support::patch::{self, Hunk};
use super::support::path::{self, LOCAL_ENVIRONMENT_ID};
use super::support::text::{bom_decode_bytes, bom_split, is_utf8};
use super::write::{lock_file, resolve_target, INVALID_UTF8_MESSAGE};
use crate::tools::{Tool, ToolCategory, ToolContext, ToolError, ToolOutput, ToolResult};
use async_trait::async_trait;
use jynuu_protocol::DiffPreview;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use tokio::sync::OwnedMutexGuard;

pub const NAME: &str = "patch";

pub const DESCRIPTION: &str = r#"Use the `patch` tool to edit files. Your patch language is a stripped‑down, file‑oriented diff format designed to be easy to parse and safe to apply. You can think of it as a high‑level envelope:

*** Begin Patch
[ one or more file sections ]
*** End Patch

Within that envelope, you get a sequence of file operations.
You MUST include a header to specify the action you are taking.
Each operation starts with one of three headers:

*** Add File: <path> - create a new file. Every following line is a + line (the initial contents).
*** Delete File: <path> - remove an existing file. Nothing follows.
*** Update File: <path> - patch an existing file in place (optionally with a rename).

Example patch:

```
*** Begin Patch
*** Add File: hello.txt
+Hello world
*** Update File: src/app.py
*** Move to: src/main.py
@@ def greet():
-print("Hi")
+print("Hello, world!")
*** Delete File: obsolete.txt
*** End Patch
```

It is important to remember:

- You must include a header with your intended action (Add/Delete/Update)
- You must prefix new lines with `+` even when creating a new file
"#;

/// `tool/patch-grammar.txt`: the freeform grammar OpenCode attaches to the
/// tool definition. This app's tool schema is JSON only, so the grammar is
/// kept here for reference.
pub const GRAMMAR: &str = r#"start: begin_patch hunk+ end_patch
begin_patch: "*** Begin Patch" LF
end_patch: "*** End Patch" LF?

hunk: add_hunk | delete_hunk | update_hunk
add_hunk: "*** Add File: " filename LF add_line+
delete_hunk: "*** Delete File: " filename LF
update_hunk: "*** Update File: " filename LF change_move? change?

filename: /(.+)/
add_line: "+" /(.*)/ LF -> line

change_move: "*** Move to: " filename LF
change: (change_context | change_line)+ eof_line?
change_context: ("@@" | "@@ " /(.+)/) LF
change_line: ("+" | "-" | " ") /(.*)/ LF
eof_line: "*** End of File" LF

%import common.LF
"#;

#[derive(Debug, Clone, PartialEq, Eq)]
struct ResolvedTarget {
    absolute: PathBuf,
    resource: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreparedKind {
    Add,
    Delete,
    Update,
}

#[derive(Debug, Clone)]
struct Prepared {
    kind: PreparedKind,
    target: ResolvedTarget,
    move_target: Option<ResolvedTarget>,
    /// Exact text written for add/update; `None` for delete.
    content: Option<String>,
    before: String,
    after: String,
}

#[derive(Debug, Clone)]
struct UpdateEntry {
    target: ResolvedTarget,
    content: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchApplied {
    pub files: Vec<FileDiff>,
    pub content: String,
}

enum ReadFailure {
    NotFound,
    Directory,
    Other(String),
}

impl ReadFailure {
    fn message(&self) -> String {
        match self {
            Self::NotFound => "file does not exist".to_string(),
            Self::Directory => "path is a directory".to_string(),
            Self::Other(message) => message.clone(),
        }
    }
}

fn read_file_bytes(path: &Path) -> Result<Vec<u8>, ReadFailure> {
    match fs::metadata(path) {
        Ok(metadata) if metadata.is_dir() => return Err(ReadFailure::Directory),
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Err(ReadFailure::NotFound),
        Err(error) => return Err(ReadFailure::Other(error.to_string())),
    }
    match fs::read(path) {
        Ok(bytes) => Ok(bytes),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Err(ReadFailure::NotFound),
        Err(error) => Err(ReadFailure::Other(error.to_string())),
    }
}

/// `FileMutation.readText` as patch uses it.
fn read_text(path: &Path) -> Result<(bool, String), ReadFailure> {
    let bytes = read_file_bytes(path)?;
    Ok(bom_decode_bytes(&bytes))
}

/// `FileMutation.readEditableText` as patch uses it.
fn read_editable_text(path: &Path) -> Result<(bool, String), ReadFailure> {
    let bytes = read_file_bytes(path)?;
    if !is_utf8(&bytes) {
        return Err(ReadFailure::Other(INVALID_UTF8_MESSAGE.to_string()));
    }
    Ok(bom_decode_bytes(&bytes))
}

fn resolve_patch_target(workspace: &Path, value: &str) -> Result<ResolvedTarget, ToolError> {
    let (absolute, resource) = resolve_target(workspace, value)?;
    Ok(ResolvedTarget { absolute, resource })
}

fn prepare(workspace: &Path, hunks: &[Hunk]) -> Result<(Vec<Prepared>, BTreeMap<String, UpdateEntry>), String> {
    let mut prepared: Vec<Prepared> = Vec::with_capacity(hunks.len());
    let mut updates: BTreeMap<String, UpdateEntry> = BTreeMap::new();
    for hunk in hunks {
        let hunk_path = hunk.path();
        let target = resolve_patch_target(workspace, hunk_path)
            .map_err(|_| format!("Unable to prepare patch at {hunk_path}"))?;
        let file = path::key(LOCAL_ENVIRONMENT_ID, &target.absolute);
        match hunk {
            Hunk::Add { contents, .. } => {
                let after = bom_split(contents).1.to_string();
                prepared.push(Prepared {
                    kind: PreparedKind::Add,
                    target: target.clone(),
                    move_target: None,
                    content: Some(contents.clone()),
                    before: String::new(),
                    after,
                });
                updates.insert(file, UpdateEntry { target, content: Some(contents.clone()) });
            }
            Hunk::Delete { .. } => {
                let previous = updates.get(&file).map(|entry| entry.content.clone());
                if previous == Some(None) {
                    return Err(format!(
                        "patch verification failed: Failed to delete {}: file does not exist",
                        target.resource
                    ));
                }
                let before = match previous {
                    Some(Some(content)) => bom_split(&content).1.to_string(),
                    _ => read_text(&target.absolute).map_err(|error| {
                        format!(
                            "patch verification failed: Failed to delete {}: {}",
                            target.resource,
                            error.message()
                        )
                    })?.1,
                };
                prepared.push(Prepared {
                    kind: PreparedKind::Delete,
                    target: target.clone(),
                    move_target: None,
                    content: None,
                    before,
                    after: String::new(),
                });
                updates.insert(file, UpdateEntry { target, content: None });
            }
            Hunk::Update { path, move_path, chunks } => {
                let previous = updates.get(&file).map(|entry| entry.content.clone());
                if previous == Some(None) {
                    return Err(format!(
                        "patch verification failed: Failed to read file to update {}: file does not exist",
                        target.absolute.display()
                    ));
                }
                let original = match previous {
                    Some(Some(content)) => content,
                    _ => {
                        let (bom, text) = read_editable_text(&target.absolute).map_err(|error| {
                            format!(
                                "patch verification failed: Failed to read file to update {}: {}",
                                target.absolute.display(),
                                error.message()
                            )
                        })?;
                        super::support::text::bom_join(&text, bom)
                    }
                };
                let before = bom_split(&original).1.to_string();
                let update = patch::derive(path, chunks, &original)
                    .map_err(|error| format!("patch verification failed: {error}"))?;
                let move_resolved = match move_path {
                    Some(move_path) => Some(
                        resolve_patch_target(workspace, move_path)
                            .map_err(|_| format!("Unable to prepare patch at {path}"))?,
                    ),
                    None => None,
                };
                let move_target = match move_resolved {
                    Some(move_target)
                        if path::key(LOCAL_ENVIRONMENT_ID, &move_target.absolute) != file =>
                    {
                        Some(move_target)
                    }
                    _ => None,
                };
                let next = patch::join_bom(&update.content, update.bom);
                prepared.push(Prepared {
                    kind: PreparedKind::Update,
                    target: target.clone(),
                    move_target: move_target.clone(),
                    content: Some(next.clone()),
                    before,
                    after: update.content,
                });
                if let Some(move_target) = move_target {
                    updates.insert(file, UpdateEntry { target, content: None });
                    let move_key = path::key(LOCAL_ENVIRONMENT_ID, &move_target.absolute);
                    updates.insert(move_key, UpdateEntry { target: move_target, content: Some(next) });
                } else {
                    updates.insert(file, UpdateEntry { target, content: Some(next) });
                }
            }
        }
    }
    Ok((prepared, updates))
}

/// `patchFile`: the diff info for one prepared change.
fn patch_file(change: &Prepared, after: Option<&str>) -> FileDiff {
    let target_resource = match (change.kind, &change.move_target) {
        (PreparedKind::Update, Some(move_target)) => move_target.resource.as_str(),
        _ => change.target.resource.as_str(),
    };
    let after_text = after.unwrap_or(&change.after);
    let status = match change.kind {
        PreparedKind::Add => "added",
        PreparedKind::Delete => "deleted",
        PreparedKind::Update => "modified",
    };
    let mut diff = file_diff(
        &change.target.absolute.to_string_lossy(),
        &change.before,
        after_text,
        status,
    );
    diff.file = target_resource.to_string();
    diff.patch = trim_diff(&diff.patch);
    diff
}

/// `trimDiff`: strip the common indentation from diff body lines.
fn trim_diff(diff: &str) -> String {
    let is_content = |line: &str| {
        (line.starts_with('+') || line.starts_with('-') || line.starts_with(' '))
            && !line.starts_with("---")
            && !line.starts_with("+++")
    };
    let lines: Vec<&str> = diff.split('\n').collect();
    let content: Vec<&str> = lines.iter().copied().filter(|line| is_content(line)).collect();
    if content.is_empty() {
        return diff.to_string();
    }
    let mut indent = usize::MAX;
    for line in &content {
        let value = &line[1..];
        if value.trim().is_empty() {
            continue;
        }
        let leading = value.chars().take_while(|c| c.is_whitespace()).count();
        indent = indent.min(leading);
    }
    if indent == usize::MAX || indent == 0 {
        return diff.to_string();
    }
    lines
        .iter()
        .map(|line| {
            if is_content(line) {
                let mut chars = line.chars();
                let first = chars.next().unwrap_or_default();
                let rest: String = chars.skip(indent).collect();
                format!("{first}{rest}")
            } else {
                line.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn write_bytes(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(path, bytes)
}

/// `fail(operation, error)`: the message plus what already completed.
fn fail(operation: &str, error: &str, completed: &[String]) -> String {
    let mut message = format!("{operation}: {error}");
    if !completed.is_empty() {
        message.push_str(&format!(". Completed before failure: {}", completed.join(", ")));
    }
    message
}

/// `PatchTool`'s execute, exposed for tests and the approval preview.
pub async fn apply_patch(workspace: &Path, patch_text: &str) -> Result<PatchApplied, String> {
    if patch_text.is_empty() {
        return Err("patchText is required".to_string());
    }
    let hunks = patch::parse(patch_text)
        .map_err(|error| format!("patch verification failed: {}", error.message()))?;
    if hunks.is_empty() {
        return Err("patch rejected: empty patch".to_string());
    }

    // The lock is taken before any path resolves, because resolving asks for
    // approval one hunk at a time. Lock in key order so two patches touching
    // the same files cannot deadlock.
    let mut lock_targets: BTreeMap<String, PathBuf> = BTreeMap::new();
    for hunk in &hunks {
        if let Ok((absolute, _)) = resolve_target(workspace, hunk.path()) {
            lock_targets.insert(path::key(LOCAL_ENVIRONMENT_ID, &absolute), absolute);
        }
        if let Some(move_path) = hunk.move_path() {
            if let Ok((absolute, _)) = resolve_target(workspace, move_path) {
                lock_targets.insert(path::key(LOCAL_ENVIRONMENT_ID, &absolute), absolute);
            }
        }
    }
    let mut guards: Vec<OwnedMutexGuard<()>> = Vec::with_capacity(lock_targets.len());
    for absolute in lock_targets.values() {
        guards.push(lock_file(absolute).await);
    }

    let (prepared, updates) = prepare(workspace, &hunks)?;

    let mut completed: Vec<String> = Vec::new();
    for change in &prepared {
        let target = match (change.kind, &change.move_target) {
            (PreparedKind::Update, Some(move_target)) => move_target,
            _ => &change.target,
        };
        // On macOS and Windows a move that only changes case targets the same
        // file, so the new name already exists; writing it then removing the
        // old one would delete the file. Such a move writes in place and
        // renames.
        let recased = change.kind == PreparedKind::Update
            && change.move_target.as_ref().is_some_and(|move_target| {
                move_target.absolute.to_string_lossy().to_lowercase()
                    == change.target.absolute.to_string_lossy().to_lowercase()
                    && fs::metadata(&change.target.absolute).map(|meta| meta.is_file()).unwrap_or(false)
                    && fs::metadata(&move_target.absolute).is_ok()
            });
        if change.kind == PreparedKind::Delete {
            if change.target.absolute.is_dir() {
                return Err(fail(
                    &format!("Failed to delete {}", change.target.resource),
                    "path is a directory",
                    &completed,
                ));
            }
            fs::remove_file(&change.target.absolute).map_err(|error| {
                fail(
                    &format!("Failed to delete {}", change.target.resource),
                    &error.to_string(),
                    &completed,
                )
            })?;
        }
        if change.kind != PreparedKind::Delete {
            let written = if recased { &change.target } else { target };
            let content = change.content.as_deref().unwrap_or("");
            write_bytes(&written.absolute, content.as_bytes()).map_err(|error| {
                fail(
                    &format!("Failed to write {}", target.resource),
                    &error.to_string(),
                    &completed,
                )
            })?;
        }
        if let Some(move_target) = &change.move_target {
            if recased {
                fs::rename(&change.target.absolute, &move_target.absolute).map_err(|error| {
                    fail(
                        &format!("Failed to rename {}", change.target.resource),
                        &error.to_string(),
                        &completed,
                    )
                })?;
            } else {
                fs::remove_file(&change.target.absolute).map_err(|error| {
                    fail(
                        &format!(
                            "Wrote {} but failed to remove {}",
                            move_target.resource, change.target.resource
                        ),
                        &error.to_string(),
                        &completed,
                    )
                })?;
            }
        }
        completed.push(target.resource.clone());
    }

    // The formatter step has no counterpart in this app: reading each updated
    // file back is the "formatted" content.
    let mut formatted: BTreeMap<String, String> = BTreeMap::new();
    for (key, entry) in &updates {
        if entry.content.is_none() {
            continue;
        }
        let (_, text) = read_text(&entry.target.absolute).map_err(|error| {
            fail(
                &format!("Failed to read {}", entry.target.absolute.display()),
                &error.message(),
                &completed,
            )
        })?;
        formatted.insert(key.clone(), text);
    }

    let mut files: Vec<FileDiff> = Vec::with_capacity(prepared.len());
    for change in &prepared {
        if change.kind == PreparedKind::Delete {
            files.push(patch_file(change, None));
            continue;
        }
        let target = match (change.kind, &change.move_target) {
            (PreparedKind::Update, Some(move_target)) => move_target,
            _ => &change.target,
        };
        let key = path::key(LOCAL_ENVIRONMENT_ID, &target.absolute);
        files.push(patch_file(change, formatted.get(&key).map(String::as_str)));
    }

    let mut content = String::from("Success. Updated the following files:");
    for file in &files {
        content.push('\n');
        content.push_str(status_letter(&file.status));
        content.push(' ');
        content.push_str(&file.file);
    }
    Ok(PatchApplied { files, content })
}

fn status_letter(status: &str) -> &'static str {
    match status {
        "added" => "A",
        "deleted" => "D",
        _ => "M",
    }
}

fn combined_preview(files: &[FileDiff]) -> DiffPreview {
    DiffPreview {
        path: files.iter().map(|file| file.file.as_str()).collect::<Vec<_>>().join(", "),
        diff: files.iter().map(|file| format!("{}\n", file.patch)).collect(),
        added: files.iter().map(|file| file.additions).sum(),
        removed: files.iter().map(|file| file.deletions).sum(),
        rows: Vec::new(),
    }
}

pub struct PatchTool;

#[async_trait]
impl Tool for PatchTool {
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
                "patchText": {"type": "string", "description": "The full patch text describing add, update, and delete operations"}
            },
            "required": ["patchText"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Write
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    fn approval_preview(&self, root: &Path, args: &Value) -> Option<DiffPreview> {
        let patch_text = args.get("patchText").and_then(Value::as_str)?;
        if patch_text.is_empty() {
            return None;
        }
        let hunks = patch::parse(patch_text).ok()?;
        if hunks.is_empty() {
            return None;
        }
        let (prepared, _) = prepare(root, &hunks).ok()?;
        let files: Vec<FileDiff> = prepared.iter().map(|change| patch_file(change, None)).collect();
        Some(combined_preview(&files))
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let patch_text = match args.get("patchText").and_then(Value::as_str) {
            Some(text) if !text.is_empty() => text.to_string(),
            _ => return Err(ToolError::Message("patchText is required".to_string())),
        };
        let applied = apply_patch(&ctx.workspace, &patch_text).await.map_err(ToolError::Message)?;
        let summary = format!(
            "Success. Updated the following files: {}",
            applied
                .files
                .iter()
                .map(|file| format!("{} {}", status_letter(&file.status), file.file))
                .collect::<Vec<_>>()
                .join(", ")
        );
        let preview = combined_preview(&applied.files);
        let mut output = ToolOutput::text(summary, applied.content);
        output.changed = Some(crate::tools::ChangedFile {
            path: preview.path,
            added: preview.added,
            removed: preview.removed,
            diff: preview.diff,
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
        let dir = std::env::temp_dir().join(format!("opencode-patch-{tag}-{}-{id}", std::process::id()));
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
    async fn sequentially_applies_add_update_and_delete_hunks() {
        let ws = workspace("basic");
        fs::write(ws.join("update.txt"), "before\n").unwrap();
        fs::write(ws.join("remove.txt"), "remove\n").unwrap();
        let patch_text = "*** Begin Patch\n*** Add File: nested/new.txt\n+created\n*** Update File: update.txt\n@@\n-before\n+after\n*** Delete File: remove.txt\n*** End Patch";
        let applied = apply_patch(&ws, patch_text).await.unwrap();
        assert_eq!(
            applied.content,
            "Success. Updated the following files:\nA nested/new.txt\nM update.txt\nD remove.txt"
        );
        assert_eq!(fs::read_to_string(ws.join("nested/new.txt")).unwrap(), "created\n");
        assert_eq!(fs::read_to_string(ws.join("update.txt")).unwrap(), "after\n");
        assert!(!ws.join("remove.txt").exists());
        let statuses: Vec<(&str, &str, usize, usize)> = applied
            .files
            .iter()
            .map(|file| (file.file.as_str(), file.status.as_str(), file.additions, file.deletions))
            .collect();
        assert_eq!(
            statuses,
            vec![
                ("nested/new.txt", "added", 1, 0),
                ("update.txt", "modified", 1, 1),
                ("remove.txt", "deleted", 0, 1),
            ]
        );
        assert!(applied.files[0].patch.contains("+created"));
        assert!(applied.files[1].patch.contains("-before\n+after"));
        assert!(applied.files[2].patch.contains("-remove"));
    }

    #[tokio::test]
    async fn tool_returns_the_model_content_and_a_combined_preview() {
        let ws = workspace("tool");
        fs::write(ws.join("a.txt"), "one\n").unwrap();
        let ctx = context(ws.clone());
        let result = PatchTool
            .execute(
                &ctx,
                json!({"patchText": "*** Begin Patch\n*** Update File: a.txt\n@@\n-one\n+two\n*** End Patch"}),
            )
            .await
            .unwrap();
        assert_eq!(result.content, "Success. Updated the following files:\nM a.txt");
        assert_eq!(result.summary, "Success. Updated the following files: M a.txt");
        let changed = result.changed.unwrap();
        assert_eq!(changed.path, "a.txt");
        assert_eq!((changed.added, changed.removed), (1, 1));
        assert!(changed.diff.contains("-one"));
        assert!(changed.diff.contains("+two"));
    }

    #[tokio::test]
    async fn replaces_a_file_with_a_directory_containing_an_added_file() {
        let ws = workspace("replace");
        fs::write(ws.join("parent"), "before\n").unwrap();
        apply_patch(&ws, "*** Begin Patch\n*** Delete File: parent\n*** Add File: parent/child.txt\n+after\n*** End Patch")
            .await
            .unwrap();
        assert_eq!(fs::read_to_string(ws.join("parent/child.txt")).unwrap(), "after\n");
    }

    #[tokio::test]
    async fn writes_final_empty_plus_lines_and_blank_files() {
        let ws = workspace("emptyplus");
        apply_patch(
            &ws,
            "*** Begin Patch\n*** Add File: notes.md\n+# Title\n+\n*** Add File: blank.txt\n+\n*** End Patch",
        )
        .await
        .unwrap();
        assert_eq!(fs::read_to_string(ws.join("notes.md")).unwrap(), "# Title\n\n");
        assert_eq!(fs::read_to_string(ws.join("blank.txt")).unwrap(), "\n");
    }

    #[tokio::test]
    async fn counts_deleted_lines_with_and_without_a_trailing_newline() {
        let ws = workspace("deletecount");
        fs::write(ws.join("trailing.txt"), "remove\n").unwrap();
        fs::write(ws.join("unterminated.txt"), "remove").unwrap();
        let applied = apply_patch(
            &ws,
            "*** Begin Patch\n*** Delete File: trailing.txt\n*** Delete File: unterminated.txt\n*** End Patch",
        )
        .await
        .unwrap();
        let counts: Vec<(&str, usize, usize)> = applied
            .files
            .iter()
            .map(|file| (file.file.as_str(), file.additions, file.deletions))
            .collect();
        assert_eq!(counts, vec![("trailing.txt", 0, 1), ("unterminated.txt", 0, 1)]);
    }

    #[tokio::test]
    async fn moves_and_updates_a_file() {
        let ws = workspace("move");
        fs::write(ws.join("old.txt"), "before\n").unwrap();
        let applied = apply_patch(
            &ws,
            "*** Begin Patch\n*** Add File: created.txt\n+created\n*** Update File: old.txt\n*** Move to: moved.txt\n@@\n-before\n+after\n*** End Patch",
        )
        .await
        .unwrap();
        assert_eq!(applied.content, "Success. Updated the following files:\nA created.txt\nM moved.txt");
        assert!(!ws.join("old.txt").exists());
        assert_eq!(fs::read_to_string(ws.join("moved.txt")).unwrap(), "after\n");
        assert_eq!(fs::read_to_string(ws.join("created.txt")).unwrap(), "created\n");
    }

    #[tokio::test]
    async fn moves_over_an_existing_destination_and_without_changes() {
        let ws = workspace("moveover");
        fs::write(ws.join("old.txt"), "before\n").unwrap();
        fs::create_dir_all(ws.join("nested")).unwrap();
        fs::write(ws.join("nested/moved.txt"), "existing\n").unwrap();
        apply_patch(
            &ws,
            "*** Begin Patch\n*** Update File: old.txt\n*** Move to: nested/moved.txt\n@@\n-before\n+after\n*** End Patch",
        )
        .await
        .unwrap();
        assert!(!ws.join("old.txt").exists());
        assert_eq!(fs::read_to_string(ws.join("nested/moved.txt")).unwrap(), "after\n");

        fs::write(ws.join("same.txt"), "same\n").unwrap();
        apply_patch(
            &ws,
            "*** Begin Patch\n*** Update File: same.txt\n*** Move to: moved-same.txt\n@@\n same\n*** End Patch",
        )
        .await
        .unwrap();
        assert!(!ws.join("same.txt").exists());
        assert_eq!(fs::read_to_string(ws.join("moved-same.txt")).unwrap(), "same\n");
    }

    #[tokio::test]
    async fn preserves_files_across_self_moves_and_multi_hunk_moves() {
        let ws = workspace("multimove");
        fs::write(ws.join("same.txt"), "before\n").unwrap();
        fs::write(ws.join("old.txt"), "a\nb\nc\n").unwrap();
        let patch_text = [
            "*** Begin Patch",
            "*** Update File: same.txt",
            "*** Move to: ./same.txt",
            "@@",
            "-before",
            "+after",
            "*** Update File: old.txt",
            "@@",
            "-a",
            "+A",
            "*** Update File: old.txt",
            "*** Move to: moved.txt",
            "@@",
            "-b",
            "+B",
            "*** Update File: moved.txt",
            "@@",
            "-c",
            "+C",
            "*** End Patch",
        ]
        .join("\n");
        apply_patch(&ws, &patch_text).await.unwrap();
        assert_eq!(fs::read_to_string(ws.join("same.txt")).unwrap(), "after\n");
        assert!(!ws.join("old.txt").exists());
        assert_eq!(fs::read_to_string(ws.join("moved.txt")).unwrap(), "A\nB\nC\n");
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn renames_a_file_when_the_move_only_changes_its_case() {
        let ws = workspace("recase");
        fs::write(ws.join("same.txt"), "before\n").unwrap();
        apply_patch(
            &ws,
            "*** Begin Patch\n*** Update File: same.txt\n*** Move to: Same.txt\n@@\n-before\n+after\n*** End Patch",
        )
        .await
        .unwrap();
        let names: Vec<String> = fs::read_dir(&ws)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, vec!["Same.txt".to_string()]);
        assert_eq!(fs::read_to_string(ws.join("Same.txt")).unwrap(), "after\n");
    }

    #[tokio::test]
    async fn preserves_a_bom_and_keeps_it_out_of_the_diff() {
        let ws = workspace("bom");
        fs::write(ws.join("example.cs"), "\u{feff}using System;\n\nclass Test {}\n").unwrap();
        let applied = apply_patch(
            &ws,
            "*** Begin Patch\n*** Update File: example.cs\n@@\n class Test {}\n+class Next {}\n*** End Patch",
        )
        .await
        .unwrap();
        let patch = &applied.files[0].patch;
        assert!(patch.contains("+class Next {}"));
        assert!(!patch.contains('\u{feff}'));
        assert!(!patch.contains("-using System;"));
        assert!(!patch.contains("+using System;"));
        assert_eq!(
            fs::read_to_string(ws.join("example.cs")).unwrap(),
            "\u{feff}using System;\n\nclass Test {}\nclass Next {}\n"
        );
    }

    #[tokio::test]
    async fn refuses_non_utf8_updates_and_applies_none_of_the_patch() {
        let ws = workspace("latin1");
        fs::write(ws.join("a.txt"), "before\n").unwrap();
        let bytes = b"// Jos\xe9\nint MAX = 10;\n".to_vec();
        fs::write(ws.join("Invoice.java"), &bytes).unwrap();
        fs::write(ws.join("Old.java"), &bytes).unwrap();
        let error = apply_patch(
            &ws,
            "*** Begin Patch\n*** Update File: a.txt\n@@\n-before\n+after\n*** Update File: Invoice.java\n@@\n-int MAX = 10;\n+int MAX = 25;\n*** End Patch",
        )
        .await
        .unwrap_err();
        let latin1 = ws.join("Invoice.java");
        assert!(
            error.contains(&format!(
                "patch verification failed: Failed to read file to update {}: file is not valid UTF-8.",
                latin1.display()
            )),
            "{error}"
        );
        assert_eq!(fs::read_to_string(ws.join("a.txt")).unwrap(), "before\n");
        assert_eq!(fs::read(ws.join("Invoice.java")).unwrap(), bytes);

        // Deleting does not rewrite the bytes, so it stays allowed.
        apply_patch(&ws, "*** Begin Patch\n*** Delete File: Old.java\n*** End Patch")
            .await
            .unwrap();
        assert!(!ws.join("Old.java").exists());
    }

    #[tokio::test]
    async fn rejects_bad_patch_text_and_empty_patches() {
        let ws = workspace("errors");
        let ctx = context(ws.clone());
        let missing = PatchTool.execute(&ctx, json!({"patchText": ""})).await.unwrap_err();
        assert_eq!(missing.to_string(), "patchText is required");

        let first = PatchTool.execute(&ctx, json!({"patchText": "invalid patch"})).await.unwrap_err();
        assert_eq!(
            first.to_string(),
            "patch verification failed: The first line of the patch must be '*** Begin Patch'"
        );

        let last = PatchTool
            .execute(&ctx, json!({"patchText": "*** Begin Patch\n*** Add File: foo\n+hello"}))
            .await
            .unwrap_err();
        assert_eq!(
            last.to_string(),
            "patch verification failed: The last line of the patch must be '*** End Patch'"
        );

        for patch_text in [
            "*** Begin Patch\n*** End Patch",
            " *** Begin Patch \n *** End Patch ",
            "<<EOF\n*** Begin Patch\n*** End Patch\nEOF",
            "*** Begin Patch\n*** Environment ID: remote\n*** End Patch",
        ] {
            let error = PatchTool.execute(&ctx, json!({"patchText": patch_text})).await.unwrap_err();
            assert_eq!(error.to_string(), "patch rejected: empty patch");
        }
    }

    #[tokio::test]
    async fn reports_missing_context_and_missing_targets() {
        let ws = workspace("targets");
        fs::write(ws.join("unchanged.txt"), "line1\nline2\n").unwrap();
        fs::create_dir_all(ws.join("nested")).unwrap();

        let missing_context = apply_patch(
            &ws,
            "*** Begin Patch\n*** Update File: unchanged.txt\n@@\n-missing\n+changed\n*** End Patch",
        )
        .await
        .unwrap_err();
        assert_eq!(
            missing_context,
            "patch verification failed: Failed to find expected lines in unchanged.txt:\nmissing"
        );
        assert_eq!(fs::read_to_string(ws.join("unchanged.txt")).unwrap(), "line1\nline2\n");

        let missing_file = apply_patch(
            &ws,
            "*** Begin Patch\n*** Update File: missing.txt\n@@\n-old\n+new\n*** End Patch",
        )
        .await
        .unwrap_err();
        assert!(missing_file.contains(&format!(
            "patch verification failed: Failed to read file to update {}: ",
            ws.join("missing.txt").display()
        )));

        let directory = apply_patch(
            &ws,
            "*** Begin Patch\n*** Update File: nested\n@@\n-old\n+new\n*** End Patch",
        )
        .await
        .unwrap_err();
        assert_eq!(
            directory,
            format!(
                "patch verification failed: Failed to read file to update {}: path is a directory",
                ws.join("nested").display()
            )
        );

        let missing_delete = apply_patch(&ws, "*** Begin Patch\n*** Delete File: missing.txt\n*** End Patch")
            .await
            .unwrap_err();
        assert_eq!(
            missing_delete,
            "patch verification failed: Failed to delete missing.txt: file does not exist"
        );

        let delete_directory = apply_patch(&ws, "*** Begin Patch\n*** Delete File: nested\n*** End Patch")
            .await
            .unwrap_err();
        assert_eq!(
            delete_directory,
            "patch verification failed: Failed to delete nested: path is a directory"
        );
        assert!(ws.join("nested").is_dir());
    }

    #[tokio::test]
    async fn reports_the_successful_prefix_before_a_write_failure() {
        let ws = workspace("partial");
        fs::create_dir_all(ws.join("blocked")).unwrap();
        let error = apply_patch(
            &ws,
            "*** Begin Patch\n*** Add File: first.txt\n+first\n*** Add File: blocked\n+second\n*** End Patch",
        )
        .await
        .unwrap_err();
        assert!(error.starts_with("Failed to write blocked: "), "{error}");
        assert!(error.ends_with(". Completed before failure: first.txt"), "{error}");
        assert_eq!(fs::read_to_string(ws.join("first.txt")).unwrap(), "first\n");
    }

    #[tokio::test]
    async fn updates_a_file_added_earlier_in_the_same_patch() {
        let ws = workspace("addthenupdate");
        apply_patch(
            &ws,
            "*** Begin Patch\n*** Add File: fresh.txt\n+one\n*** Update File: fresh.txt\n@@\n-one\n+two\n*** End Patch",
        )
        .await
        .unwrap();
        assert_eq!(fs::read_to_string(ws.join("fresh.txt")).unwrap(), "two\n");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn serializes_concurrent_patch_transactions() {
        let ws = workspace("concurrent");
        fs::write(ws.join("concurrent.txt"), "one\ntwo\n").unwrap();
        let first = "*** Begin Patch\n*** Update File: concurrent.txt\n@@\n-one\n+ONE\n*** End Patch";
        let second = "*** Begin Patch\n*** Update File: concurrent.txt\n@@\n-two\n+TWO\n*** End Patch";
        let (left, right) = tokio::join!(apply_patch(&ws, first), apply_patch(&ws, second));
        left.unwrap();
        right.unwrap();
        assert_eq!(fs::read_to_string(ws.join("concurrent.txt")).unwrap(), "ONE\nTWO\n");
    }

    #[test]
    fn approval_preview_shows_the_combined_patch() {
        let ws = workspace("preview");
        fs::write(ws.join("p.txt"), "one\ntwo\n").unwrap();
        let preview = PatchTool
            .approval_preview(
                &ws,
                &json!({"patchText": "*** Begin Patch\n*** Update File: p.txt\n@@\n-two\n+three\n*** Add File: q.txt\n+new\n*** End Patch"}),
            )
            .unwrap();
        assert_eq!(preview.path, "p.txt, q.txt");
        assert_eq!((preview.added, preview.removed), (2, 1));
        assert!(preview.diff.contains("-two"));
        assert!(preview.diff.contains("+three"));
        assert!(preview.diff.contains("+new"));
        assert!(PatchTool.approval_preview(&ws, &json!({"patchText": "nope"})).is_none());
    }
}
