//! The tools a coding turn needs and an office turn does not.
//!
//! Three of them, and each exists because the file tools could not do the job
//! without a bad workaround:
//!
//! * `delete_file` - there was no way to remove a file at all. A model asked to
//!   "delete the old config" had to overwrite it with an empty file, which
//!   leaves the workspace lying about what is in it.
//! * `edit_files` - `edit_file` is one exact replacement in one file, so a
//!   rename across a crate was N calls that either all landed or, worse, half
//!   landed. This one validates every edit first and writes nothing unless all
//!   of them apply.
//! * `code_outline` - a 1,500-line source file costs the whole context to read.
//!   The outline is the map a reader wants first: what is defined where.
//!
//! The rule they all keep is the workspace's: every path goes through
//! `sandbox::resolve_workspace`, and anything that removes or overwrites keeps
//! a backup, so `restore_file` undoes it.

use super::sandbox;
use super::{arg_str, required, Tool, ToolCategory, ToolContext};
use super::{ChangedFile, ToolError, ToolOutput, ToolResult};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::path::Path;

/// How many symbols one outline may name. A generated file can hold thousands,
/// and the answer has to fit a model's context, not the file's.
const MAX_SYMBOLS: usize = 400;

/// How much of a source file the outline reads. Past this the file is not
/// something an outline describes well anyway.
const MAX_OUTLINE_BYTES: usize = 2_000_000;

// ---------------------------------------------------------------------------
// delete_file
// ---------------------------------------------------------------------------

pub struct DeleteFile;

#[async_trait]
impl Tool for DeleteFile {
    fn name(&self) -> &'static str {
        "delete_file"
    }

    fn description(&self) -> &'static str {
        "Delete a file from the workspace. The file is backed up first, so restore_file brings it back."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Workspace-relative path of the file to delete"}
            },
            "required": ["path"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Write
    }

    /// The one write that asks. An edit is a change the user can read in the
    /// diff; a deletion has no diff to read, and the card is the only place
    /// the removal is shown before it happens. Full access waives it like
    /// every other gate.
    fn requires_approval(&self, _args: &Value) -> bool {
        true
    }

    fn approval_preview(
        &self,
        root: &std::path::Path,
        args: &Value,
    ) -> Option<jynuu_protocol::DiffPreview> {
        let path = sandbox::resolve_workspace(root, &arg_str(args, "path")?).ok()?;
        let before = std::fs::read_to_string(&path).ok()?;
        let display = sandbox::display_path(root, &path);
        // The diff of a deletion is the whole file with a minus on every line,
        // which is exactly what the card should show.
        super::diff_of(&display, &before, "")
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let raw = required(&args, "path", self.name())?;
        let path = sandbox::resolve_workspace(&ctx.workspace, &raw)?;
        if path.is_dir() {
            return Err(ToolError::Message(format!(
                "{raw} is a folder. delete_file removes one file; move_file or run_command handle a folder."
            )));
        }
        if !path.is_file() {
            return Err(ToolError::Message(format!("file not found: {raw}")));
        }
        let before = std::fs::read_to_string(&path).unwrap_or_default();
        let display = sandbox::display_path(&ctx.workspace, &path);
        // Backed up before it is removed, so the undo path is the same one an
        // overwrite uses. A delete that cannot be undone is a delete the agent
        // should not be offering.
        let backup = sandbox::backup_existing(&ctx.workspace, &path)
            .map_err(|error| ToolError::Message(format!("could not back up: {error}")))?;
        std::fs::remove_file(&path)
            .map_err(|error| ToolError::Message(format!("could not delete: {error}")))?;
        let changed = super::diff_of(&display, &before, "").map(|preview| ChangedFile {
            path: display.clone(),
            added: preview.added,
            removed: preview.removed,
            diff: preview.diff,
        });
        let mut output = ToolOutput::text(
            format!(
                "Deleted {display}{}",
                backup
                    .as_ref()
                    .and_then(|path| path.file_name())
                    .map(|name| format!(" (backed up as {})", name.to_string_lossy()))
                    .unwrap_or_default()
            ),
            String::new(),
        );
        output.changed = changed;
        Ok(output)
    }
}

// ---------------------------------------------------------------------------
// edit_files
// ---------------------------------------------------------------------------

pub struct EditFiles;

/// One edit as the model wrote it, before anything is resolved.
struct RawEdit {
    path: String,
    old_string: String,
    new_string: String,
    replace_all: bool,
}

/// One file after every edit that names it has been applied in memory.
struct StagedFile {
    path: std::path::PathBuf,
    display: String,
    /// What is on disk now, for the diff and the backup.
    before: String,
    /// What will be written, if every edit in the call applies.
    after: String,
    replacements: usize,
}

fn parse_edits(args: &Value) -> std::result::Result<Vec<RawEdit>, ToolError> {
    let list = args
        .get("edits")
        .and_then(Value::as_array)
        .ok_or_else(|| ToolError::Message("edit_files requires an `edits` array".to_string()))?;
    if list.is_empty() {
        return Err(ToolError::Message("`edits` is empty: nothing to change".to_string()));
    }
    let mut out = Vec::with_capacity(list.len());
    for (index, raw) in list.iter().enumerate() {
        let path = raw
            .get("path")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|path| !path.is_empty())
            .ok_or_else(|| {
                ToolError::Message(format!("edit {} has no `path`", index + 1))
            })?
            .to_string();
        let old_string = raw
            .get("old_string")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                ToolError::Message(format!("edit {} ({path}) has no `old_string`", index + 1))
            })?
            .to_string();
        if old_string.is_empty() {
            return Err(ToolError::Message(format!(
                "edit {} ({path}) has an empty `old_string`; use write_file to create a file",
                index + 1
            )));
        }
        let new_string = raw
            .get("new_string")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                ToolError::Message(format!("edit {} ({path}) has no `new_string`", index + 1))
            })?
            .to_string();
        out.push(RawEdit {
            path,
            old_string,
            new_string,
            replace_all: raw
                .get("replace_all")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        });
    }
    Ok(out)
}

#[async_trait]
impl Tool for EditFiles {
    fn name(&self) -> &'static str {
        "edit_files"
    }

    fn description(&self) -> &'static str {
        "Apply several exact-text edits, possibly across several files, in one call. Every edit is checked first: if one does not apply, none of them is written."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "edits": {
                    "type": "array",
                    "description": "The edits to apply, in order",
                    "items": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "old_string": {"type": "string", "description": "Exact text to replace"},
                            "new_string": {"type": "string"},
                            "replace_all": {"type": "boolean", "description": "Replace every occurrence"}
                        },
                        "required": ["path", "old_string", "new_string"]
                    }
                }
            },
            "required": ["edits"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Write
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    fn approval_preview(
        &self,
        root: &std::path::Path,
        args: &Value,
    ) -> Option<jynuu_protocol::DiffPreview> {
        let edits = parse_edits(args).ok()?;
        let mut diffs = Vec::new();
        let mut added = 0usize;
        let mut removed = 0usize;
        let mut first: Option<String> = None;
        for edit in &edits {
            let path = sandbox::resolve_workspace(root, &edit.path).ok()?;
            let before = std::fs::read_to_string(&path).ok()?;
            let after = apply(&before, edit)?;
            let display = sandbox::display_path(root, &path);
            let preview = super::diff_of(&display, &before, &after)?;
            added += preview.added;
            removed += preview.removed;
            first.get_or_insert(display);
            diffs.push(preview.diff);
        }
        if diffs.is_empty() {
            return None;
        }
        Some(jynuu_protocol::DiffPreview {
            path: match diffs.len() {
                1 => first.unwrap_or_default(),
                count => format!("{count} files"),
            },
            diff: diffs.join("\n"),
            added,
            removed,
            rows: Vec::new(),
        })
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let edits = parse_edits(&args)?;

        // Everything is resolved and applied in memory first. A plan that
        // renames a symbol in four files must not leave three renamed and one
        // failing, which is what a loop of `edit_file` calls does.
        let mut staged: Vec<StagedFile> = Vec::new();
        for (index, edit) in edits.iter().enumerate() {
            let path = sandbox::resolve_workspace(&ctx.workspace, &edit.path)?;
            if !path.is_file() {
                return Err(ToolError::Message(format!("file not found: {}", edit.path)));
            }
            // A second edit to the same file applies to what the first one
            // produced, not to what is still on disk - otherwise the first
            // change would be silently lost when the second one is written.
            let existing = staged.iter().position(|file| file.path == path);
            let current = match existing {
                Some(index) => staged[index].after.clone(),
                None => std::fs::read_to_string(&path).map_err(|error| {
                    ToolError::Message(format!("could not read {}: {error}", edit.path))
                })?,
            };
            let replacement = match super::replace::apply_edit(
                &current,
                &edit.old_string,
                &edit.new_string,
                edit.replace_all,
            ) {
                Ok(replacement) => replacement,
                Err(super::replace::EditError::NotFound) => {
                    let nearest = super::files::nearest_lines(&current, &edit.old_string);
                    let hint = if nearest.is_empty() {
                        String::new()
                    } else {
                        format!("\nNearest lines in {}:\n{nearest}", edit.path)
                    };
                    return Err(ToolError::Message(format!(
                        "nothing was written. `old_string` was not found in {}. Read the file and copy the exact text.{hint}",
                        edit.path
                    )));
                }
                Err(super::replace::EditError::Ambiguous { count }) => {
                    return Err(ToolError::Message(format!(
                        "nothing was written. `old_string` appears {count} times in {}. Add surrounding context, or set replace_all.",
                        edit.path
                    )));
                }
                Err(super::replace::EditError::Identical) => {
                    return Err(ToolError::Message(format!(
                        "nothing was written. edit {} ({}) has the same `old_string` and `new_string`.",
                        index + 1,
                        edit.path
                    )));
                }
                Err(super::replace::EditError::EmptyOld) => {
                    return Err(ToolError::Message(format!(
                        "nothing was written. edit {} ({}) has an empty `old_string`; use write_file to create a file",
                        index + 1,
                        edit.path
                    )));
                }
                Err(super::replace::EditError::Disproportionate {
                    matched_lines,
                    old_lines,
                }) => {
                    return Err(ToolError::Message(format!(
                        "nothing was written. the matched text in {} spans {matched_lines} lines while `old_string` names {old_lines}.",
                        edit.path
                    )));
                }
            };
            let after = replacement.after;
            let replacements = replacement.replacements;
            match existing {
                Some(index) => {
                    staged[index].after = after;
                    staged[index].replacements += replacements;
                }
                None => staged.push(StagedFile {
                    display: sandbox::display_path(&ctx.workspace, &path),
                    path,
                    before: current,
                    after,
                    replacements,
                }),
            }
        }

        // Only now does anything touch the disk, and every file is backed up
        // before it is overwritten.
        let mut changed_files = Vec::new();
        let mut summary_lines = Vec::new();
        let mut added_total = 0usize;
        let mut removed_total = 0usize;
        let mut diffs = Vec::new();
        for file in &staged {
            sandbox::backup_existing(&ctx.workspace, &file.path)
                .map_err(|error| ToolError::Message(format!("could not back up: {error}")))?;
            std::fs::write(&file.path, file.after.as_bytes())
                .map_err(|error| ToolError::Message(format!("could not write: {error}")))?;
            if let Some(preview) = super::diff_of(&file.display, &file.before, &file.after) {
                added_total += preview.added;
                removed_total += preview.removed;
                diffs.push(preview.diff);
            }
            summary_lines.push(format!(
                "{}: {} replacement(s)",
                file.display, file.replacements
            ));
            changed_files.push(file.display.clone());
        }

        let mut output = ToolOutput::text(
            format!(
                "Edited {} file(s), {} edit(s)",
                staged.len(),
                edits.len()
            ),
            summary_lines.join("\n"),
        );
        if !diffs.is_empty() {
            output.changed = Some(ChangedFile {
                path: match changed_files.len() {
                    1 => changed_files[0].clone(),
                    count => format!("{count} files"),
                },
                added: added_total,
                removed: removed_total,
                diff: diffs.join("\n"),
            });
        }
        Ok(output)
    }
}

/// One edit applied to one file's text. `None` when the text does not contain
/// what the edit names. Uses the same matcher `edit_file` uses, so a preview
/// and the edit agree.
fn apply(before: &str, edit: &RawEdit) -> Option<String> {
    super::replace::apply_edit(before, &edit.old_string, &edit.new_string, edit.replace_all)
        .ok()
        .map(|replacement| replacement.after)
}

// ---------------------------------------------------------------------------
// code_outline
// ---------------------------------------------------------------------------

pub struct CodeOutline;

/// One definition found in a source file.
#[derive(Debug)]
struct Symbol {
    kind: &'static str,
    name: String,
    line: usize,
    /// The indentation depth, so a reader can tell a method from a top-level
    /// function without opening the file.
    depth: usize,
}

/// What a line declares, when it declares anything.
///
/// This is a scanner, not a parser: it reads the shape of a declaration line
/// and names it. It cannot tell a call from a definition in every language, so
/// it is deliberately conservative - a line it is not sure about is left out
/// rather than reported as a symbol that is not there.
fn symbol_of(line: &str) -> Option<(&'static str, String)> {
    let trimmed = line.trim_start();
    if trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with('#') {
        // `#` opens a comment in Python and a preprocessor line in C; neither
        // is a definition, and `#[derive(...)]` in Rust is an attribute the
        // declaration after it will report.
        return None;
    }
    let (kind, rest) = if let Some(rest) = trimmed.strip_prefix("pub ") {
        ("", rest)
    } else if let Some(rest) = trimmed.strip_prefix("pub(crate) ") {
        ("", rest)
    } else {
        ("", trimmed)
    };
    let rest = rest.trim_start();

    // Rust
    for (prefix, kind) in [
        ("async fn ", "function"),
        ("fn ", "function"),
        ("struct ", "struct"),
        ("enum ", "enum"),
        ("trait ", "trait"),
        ("impl ", "impl"),
        ("mod ", "module"),
        ("macro_rules! ", "macro"),
        ("const ", "const"),
        ("static ", "static"),
        ("type ", "type"),
    ] {
        if let Some(rest) = rest.strip_prefix(prefix) {
            return Some((kind, name_after(rest)));
        }
    }

    // Python
    for (prefix, kind) in [("def ", "function"), ("class ", "class")] {
        if let Some(rest) = rest.strip_prefix(prefix) {
            return Some((kind, name_after(rest)));
        }
    }
    if let Some(rest) = rest.strip_prefix("async def ") {
        return Some(("function", name_after(rest)));
    }

    // JavaScript / TypeScript / Java / C-family
    for (prefix, kind) in [
        ("export function ", "function"),
        ("export class ", "class"),
        ("export const ", "const"),
        ("export interface ", "interface"),
        ("export type ", "type"),
        ("function ", "function"),
        ("class ", "class"),
        ("interface ", "interface"),
    ] {
        if let Some(rest) = rest.strip_prefix(prefix) {
            return Some((kind, name_after(rest)));
        }
    }

    // Go
    if let Some(rest) = rest.strip_prefix("func ") {
        // `func (r *T) Name(` - the receiver comes first.
        let rest = if rest.starts_with('(') {
            rest.split_once(')').map(|(_, tail)| tail.trim_start()).unwrap_or(rest)
        } else {
            rest
        };
        return Some(("function", name_after(rest)));
    }
    if let Some(rest) = rest.strip_prefix("type ") {
        return Some(("type", name_after(rest)));
    }

    let _ = kind;
    None
}

/// The identifier a declaration names: everything up to the first character
/// that cannot be part of a name.
fn name_after(rest: &str) -> String {
    let name: String = rest
        .trim_start()
        .chars()
        .take_while(|ch| ch.is_alphanumeric() || *ch == '_' || *ch == '$')
        .collect();
    name
}

fn outline(text: &str) -> Vec<Symbol> {
    let mut symbols = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let depth = line.len() - line.trim_start().len();
        if let Some((kind, name)) = symbol_of(line) {
            if name.is_empty() {
                continue;
            }
            symbols.push(Symbol {
                kind,
                name,
                line: index + 1,
                depth: depth / 4,
            });
            if symbols.len() >= MAX_SYMBOLS {
                break;
            }
        }
    }
    symbols
}

#[async_trait]
impl Tool for CodeOutline {
    fn name(&self) -> &'static str {
        "code_outline"
    }

    fn description(&self) -> &'static str {
        "List the functions, types and modules a source file defines, with their line numbers, without reading its body."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Workspace-relative path of a source file"}
            },
            "required": ["path"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Read
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let raw = required(&args, "path", self.name())?;
        let path = sandbox::resolve_workspace(&ctx.workspace, &raw)?;
        if !path.is_file() {
            return Err(ToolError::Message(format!("file not found: {raw}")));
        }
        let meta = std::fs::metadata(&path)
            .map_err(|error| ToolError::Message(format!("could not read {raw}: {error}")))?;
        if meta.len() as usize > MAX_OUTLINE_BYTES {
            return Err(ToolError::Message(format!(
                "{raw} is {} bytes, too large to outline; read the part you need instead",
                meta.len()
            )));
        }
        let bytes = std::fs::read(&path)
            .map_err(|error| ToolError::Message(format!("could not read {raw}: {error}")))?;
        if bytes.iter().take(8192).any(|byte| *byte == 0) {
            return Err(ToolError::Message(format!(
                "{raw} looks binary, so it has no source to outline"
            )));
        }
        let text = String::from_utf8_lossy(&bytes);
        let symbols = outline(&text);
        let display = sandbox::display_path(&ctx.workspace, &path);
        if symbols.is_empty() {
            return Ok(ToolOutput::text(
                format!("No definitions found in {display}"),
                format!(
                    "{display} has {} lines and no line this scanner reads as a definition. \
                     Read it directly if you need its structure.",
                    text.lines().count()
                ),
            ));
        }
        let lines: Vec<String> = symbols
            .iter()
            .map(|symbol| {
                format!(
                    "{:>5}  {}{} {}",
                    symbol.line,
                    "  ".repeat(symbol.depth),
                    symbol.kind,
                    symbol.name
                )
            })
            .collect();
        let mut body = lines.join("\n");
        if symbols.len() >= MAX_SYMBOLS {
            body.push_str(&format!("\n...[stopped after {MAX_SYMBOLS} definitions]"));
        }
        Ok(ToolOutput::text(
            format!(
                "{} definition(s) in {display} ({} lines)",
                symbols.len(),
                text.lines().count()
            ),
            body,
        ))
    }
}

pub fn tools() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(DeleteFile),
        Box::new(EditFiles),
        Box::new(CodeOutline),
    ]
}

/// Whether a path is one `code_outline` can read. Used by the tests and by
/// nothing else - the tool itself reads whatever it is handed and says so when
/// it cannot.
#[allow(dead_code)]
pub fn looks_like_source(path: &Path) -> bool {
    path.extension()
        .map(|ext| {
            matches!(
                ext.to_string_lossy().to_ascii_lowercase().as_str(),
                "rs" | "py" | "js" | "jsx" | "ts" | "tsx" | "go" | "java" | "kt" | "c" | "h"
                    | "cc" | "cpp" | "hpp" | "cs" | "rb" | "php" | "swift" | "sql" | "vue"
                    | "svelte"
            )
        })
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use jynuu_core::config::ReasoningEffort;
    use std::path::PathBuf;
    use tokio_util::sync::CancellationToken;

    fn workspace() -> (ToolContext, PathBuf) {
        let root = std::env::temp_dir().join(format!("jynuu-code-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        (
            ToolContext {
                workspace: root.clone(),
                handed_over: Vec::new(),
                focused_document: None,
                model: None,
                reasoning_effort: ReasoningEffort::default(),
                background: crate::background::BackgroundCommands::new(),
                session_id: None,
                cancel: CancellationToken::new(),
                transport: None,
            },
            root,
        )
    }

    fn block() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
    }

    // -- delete_file -------------------------------------------------------

    #[test]
    fn a_deleted_file_is_backed_up_and_can_be_restored() {
        let (ctx, root) = workspace();
        std::fs::write(root.join("old.toml"), "setting = 1\n").unwrap();
        block().block_on(async {
            let output = DeleteFile
                .execute(&ctx, json!({"path": "old.toml"}))
                .await
                .unwrap();
            assert!(output.summary.contains("Deleted old.toml"), "{}", output.summary);
            assert!(output.summary.contains("backed up"), "{}", output.summary);
            assert!(!root.join("old.toml").exists());

            // The undo path is the same one an overwrite uses.
            let backup = sandbox::newest_backup(&root, &root.join("old.toml"))
                .expect("a delete keeps a backup");
            std::fs::copy(&backup, root.join("old.toml")).unwrap();
            assert_eq!(
                std::fs::read_to_string(root.join("old.toml")).unwrap(),
                "setting = 1\n"
            );
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn delete_file_refuses_a_folder_and_a_path_outside_the_workspace() {
        let (ctx, root) = workspace();
        std::fs::create_dir_all(root.join("src")).unwrap();
        let outside = std::env::temp_dir().join(format!("jynuu-outside-{}.txt", uuid::Uuid::new_v4()));
        std::fs::write(&outside, "secret\n").unwrap();
        block().block_on(async {
            let folder = DeleteFile.execute(&ctx, json!({"path": "src"})).await.unwrap_err();
            assert!(folder.to_string().contains("is a folder"), "{folder}");
            let escape = DeleteFile
                .execute(&ctx, json!({"path": outside.to_string_lossy()}))
                .await
                .unwrap_err();
            assert!(escape.to_string().contains("escapes the workspace"), "{escape}");
            assert!(outside.exists(), "a path outside the workspace is never removed");
        });
        let _ = std::fs::remove_file(&outside);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A deletion has no diff a reader can check before it happens, so it is
    /// the one write that asks.
    #[test]
    fn a_deletion_asks_and_an_edit_does_not() {
        assert!(DeleteFile.requires_approval(&json!({"path": "x"})));
        assert!(!EditFiles.requires_approval(&json!({"edits": []})));
    }

    // -- edit_files --------------------------------------------------------

    #[test]
    fn one_call_edits_several_files() {
        let (ctx, root) = workspace();
        std::fs::write(root.join("a.rs"), "fn old_name() {}\n").unwrap();
        std::fs::write(root.join("b.rs"), "fn old_name() {}\n// old_name\n").unwrap();
        block().block_on(async {
            let output = EditFiles
                .execute(
                    &ctx,
                    json!({"edits": [
                        {"path": "a.rs", "old_string": "old_name", "new_string": "new_name"},
                        {"path": "b.rs", "old_string": "old_name", "new_string": "new_name", "replace_all": true}
                    ]}),
                )
                .await
                .unwrap();
            assert!(output.summary.contains("2 file(s)"), "{}", output.summary);
            assert_eq!(
                std::fs::read_to_string(root.join("a.rs")).unwrap(),
                "fn new_name() {}\n"
            );
            assert_eq!(
                std::fs::read_to_string(root.join("b.rs")).unwrap(),
                "fn new_name() {}\n// new_name\n"
            );
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The rule that makes this tool worth having: a rename that fails in one
    /// file must leave every file untouched, not three renamed and one broken.
    #[test]
    fn one_failing_edit_writes_nothing_at_all() {
        let (ctx, root) = workspace();
        std::fs::write(root.join("a.rs"), "fn old_name() {}\n").unwrap();
        std::fs::write(root.join("b.rs"), "fn other() {}\n").unwrap();
        block().block_on(async {
            let error = EditFiles
                .execute(
                    &ctx,
                    json!({"edits": [
                        {"path": "a.rs", "old_string": "old_name", "new_string": "new_name"},
                        {"path": "b.rs", "old_string": "old_name", "new_string": "new_name"}
                    ]}),
                )
                .await
                .unwrap_err();
            assert!(error.to_string().contains("nothing was written"), "{error}");
            assert_eq!(
                std::fs::read_to_string(root.join("a.rs")).unwrap(),
                "fn old_name() {}\n",
                "the edit that would have worked must not have landed"
            );
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    /// An ambiguous `old_string` is refused for the same reason `edit_file`
    /// refuses one: guessing which occurrence the user meant is how a file gets
    /// changed in the wrong place.
    #[test]
    fn an_ambiguous_edit_is_refused_unless_replace_all_says_so() {
        let (ctx, root) = workspace();
        std::fs::write(root.join("a.rs"), "let x = 1;\nlet x = 2;\n").unwrap();
        block().block_on(async {
            let error = EditFiles
                .execute(
                    &ctx,
                    json!({"edits": [{"path": "a.rs", "old_string": "let x", "new_string": "let y"}]}),
                )
                .await
                .unwrap_err();
            assert!(error.to_string().contains("appears 2 times"), "{error}");
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Two edits to the same file in one call compose: the second sees the
    /// first's result, which is what a caller writing them in order expects.
    #[test]
    fn two_edits_to_one_file_compose_in_order() {
        let (ctx, root) = workspace();
        std::fs::write(root.join("a.rs"), "one\ntwo\n").unwrap();
        block().block_on(async {
            EditFiles
                .execute(
                    &ctx,
                    json!({"edits": [
                        {"path": "a.rs", "old_string": "one", "new_string": "1"},
                        {"path": "a.rs", "old_string": "two", "new_string": "2"}
                    ]}),
                )
                .await
                .unwrap();
            assert_eq!(
                std::fs::read_to_string(root.join("a.rs")).unwrap(),
                "1\n2\n"
            );
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_edit_naming_a_missing_file_is_refused_before_anything_is_written() {
        let (ctx, root) = workspace();
        std::fs::write(root.join("a.rs"), "one\n").unwrap();
        block().block_on(async {
            let error = EditFiles
                .execute(
                    &ctx,
                    json!({"edits": [
                        {"path": "a.rs", "old_string": "one", "new_string": "1"},
                        {"path": "missing.rs", "old_string": "x", "new_string": "y"}
                    ]}),
                )
                .await
                .unwrap_err();
            assert!(error.to_string().contains("file not found"), "{error}");
            assert_eq!(std::fs::read_to_string(root.join("a.rs")).unwrap(), "one\n");
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Every file an `edit_files` call changes is backed up first, so the undo
    /// path covers the multi-file case too.
    #[test]
    fn every_changed_file_is_backed_up() {
        let (ctx, root) = workspace();
        std::fs::write(root.join("a.rs"), "one\n").unwrap();
        std::fs::write(root.join("b.rs"), "two\n").unwrap();
        block().block_on(async {
            EditFiles
                .execute(
                    &ctx,
                    json!({"edits": [
                        {"path": "a.rs", "old_string": "one", "new_string": "1"},
                        {"path": "b.rs", "old_string": "two", "new_string": "2"}
                    ]}),
                )
                .await
                .unwrap();
        });
        assert_eq!(sandbox::list_backups(&root, &root.join("a.rs")).len(), 1);
        assert_eq!(sandbox::list_backups(&root, &root.join("b.rs")).len(), 1);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_edit_files_batch_tolerates_an_indentation_drift() {
        let (ctx, root) = workspace();
        std::fs::write(root.join("a.rs"), "fn a() {\n  let x = 1;\n  let y = 2;\n}\n").unwrap();
        std::fs::write(
            root.join("b.rs"),
            "fn b() {\n        let p = 1;\n        let q = 2;\n}\n",
        )
        .unwrap();
        block().block_on(async {
            EditFiles
                .execute(
                    &ctx,
                    json!({"edits": [
                        {"path": "a.rs", "old_string": "    let x = 1;\n    let y = 2;",
                         "new_string": "  let x = 10;\n  let y = 20;"},
                        {"path": "b.rs", "old_string": "    let p = 1;\n    let q = 2;",
                         "new_string": "        let p = 3;\n        let q = 4;"}
                    ]}),
                )
                .await
                .expect("the batch lands");
            assert_eq!(
                std::fs::read_to_string(root.join("a.rs")).unwrap(),
                "fn a() {\n  let x = 10;\n  let y = 20;\n}\n"
            );
            assert_eq!(
                std::fs::read_to_string(root.join("b.rs")).unwrap(),
                "fn b() {\n        let p = 3;\n        let q = 4;\n}\n"
            );
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_missing_edit_in_a_batch_returns_the_nearest_lines_and_writes_nothing() {
        let (ctx, root) = workspace();
        std::fs::write(root.join("a.rs"), "fn a() {\n    let total = 1;\n}\n").unwrap();
        std::fs::write(root.join("b.rs"), "fn b() {}\n").unwrap();
        block().block_on(async {
            let error = EditFiles
                .execute(
                    &ctx,
                    json!({"edits": [
                        {"path": "a.rs", "old_string": "let total = 999;", "new_string": "let total = 2;"},
                        {"path": "b.rs", "old_string": "fn b()", "new_string": "fn b() // edited"}
                    ]}),
                )
                .await
                .unwrap_err();
            let message = error.to_string();
            assert!(message.contains("nothing was written"), "{message}");
            assert!(message.contains("Nearest lines in a.rs:"), "{message}");
            assert!(message.contains("total = 1"), "{message}");
        });
        assert_eq!(
            std::fs::read_to_string(root.join("a.rs")).unwrap(),
            "fn a() {\n    let total = 1;\n}\n"
        );
        assert_eq!(std::fs::read_to_string(root.join("b.rs")).unwrap(), "fn b() {}\n");
        let _ = std::fs::remove_dir_all(&root);
    }

    // -- code_outline ------------------------------------------------------

    #[test]
    fn an_outline_names_the_definitions_and_their_lines() {
        let (ctx, root) = workspace();
        std::fs::write(
            root.join("lib.rs"),
            "use std::path::Path;\n\npub struct Config {\n    pub name: String,\n}\n\nimpl Config {\n    pub fn new() -> Self {\n        Self { name: String::new() }\n    }\n}\n\nfn helper() {}\n",
        )
        .unwrap();
        block().block_on(async {
            let output = CodeOutline
                .execute(&ctx, json!({"path": "lib.rs"}))
                .await
                .unwrap();
            let body = output.content;
            assert!(body.contains("struct Config"), "{body}");
            assert!(body.contains("impl Config"), "{body}");
            assert!(body.contains("function new"), "{body}");
            assert!(body.contains("function helper"), "{body}");
            // The line numbers are what make the outline usable: a reader can
            // go straight to the definition without reading the file.
            assert!(body.contains("    3  struct Config"), "{body}");
            assert!(body.contains("   13  function helper"), "{body}");
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn an_outline_reads_python_and_typescript_too() {
        let symbols = outline(
            "import os\n\nclass Parser:\n    def parse(self, text):\n        return text\n\nasync def main():\n    pass\n",
        );
        let names: Vec<&str> = symbols.iter().map(|symbol| symbol.name.as_str()).collect();
        assert!(names.contains(&"Parser"), "{names:?}");
        assert!(names.contains(&"parse"), "{names:?}");
        assert!(names.contains(&"main"), "{names:?}");

        let ts = outline("export interface Options {}\nexport function run(o: Options) {}\n");
        let names: Vec<&str> = ts.iter().map(|symbol| symbol.name.as_str()).collect();
        assert!(names.contains(&"Options"), "{names:?}");
        assert!(names.contains(&"run"), "{names:?}");
    }

    /// A scanner that reports a call as a definition is worse than one that
    /// reports nothing: the model would go to a line that defines nothing.
    #[test]
    fn a_comment_and_a_call_are_not_definitions() {
        let symbols = outline("// fn not_a_definition() {}\nlet x = helper();\n# def nope():\n");
        assert!(symbols.is_empty(), "{:?}", symbols);
    }

    #[test]
    fn an_outline_of_a_binary_or_a_missing_file_is_refused_by_name() {
        let (ctx, root) = workspace();
        std::fs::write(root.join("blob.bin"), [0u8, 1, 2, 3]).unwrap();
        block().block_on(async {
            let binary = CodeOutline
                .execute(&ctx, json!({"path": "blob.bin"}))
                .await
                .unwrap_err();
            assert!(binary.to_string().contains("binary"), "{binary}");
            let missing = CodeOutline
                .execute(&ctx, json!({"path": "nope.rs"}))
                .await
                .unwrap_err();
            assert!(missing.to_string().contains("file not found"), "{missing}");
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A file with no definition this scanner recognises says so instead of
    /// returning an empty answer that reads like "this file is empty".
    #[test]
    fn a_file_with_no_definitions_says_so() {
        let (ctx, root) = workspace();
        std::fs::write(root.join("notes.md"), "# Title\n\nSome prose.\n").unwrap();
        block().block_on(async {
            let output = CodeOutline
                .execute(&ctx, json!({"path": "notes.md"}))
                .await
                .unwrap();
            assert!(output.summary.contains("No definitions"), "{}", output.summary);
            assert!(output.content.contains("3 lines"), "{}", output.content);
        });
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_source_path_is_recognised() {
        assert!(looks_like_source(Path::new("src/main.rs")));
        assert!(looks_like_source(Path::new("app.tsx")));
        assert!(!looks_like_source(Path::new("report.docx")));
    }
}
