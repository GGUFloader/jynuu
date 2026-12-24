//! The folder tools: many files read, changed, merged or reported as one job.
//!
//! A folder is not a file with more bytes. The rules that keep these safe are:
//! only text is read (a binary file is skipped, not decoded into nonsense), the
//! app's own `_backups` and `.jynuu` folders are never swept up as content, and
//! `folder_replace` keeps a backup of every file it changes so the undo path
//! works exactly as it does for `edit`.

use super::{arg_bool, arg_str, arg_usize, required, sandbox, Tool, ToolCategory, ToolContext};
use super::{ToolError, ToolOutput, ToolResult};
use async_trait::async_trait;
use jynuu_office::document::{Block, Doc, Kind};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

const MAX_FILE_BYTES: u64 = 1_000_000;
const MAX_FILES: usize = 120;
const SKIP_DIRS: &[&str] = &["_backups", ".jynuu", ".git", "target", "node_modules"];

fn folder(ctx: &ToolContext, raw: &str) -> Result<PathBuf, ToolError> {
    let path = sandbox::resolve_workspace(&ctx.workspace, raw)?;
    if !path.is_dir() {
        return Err(ToolError::Message(format!("{raw} is not a folder")));
    }
    Ok(path)
}

fn matcher(pattern: &str) -> Result<globset::GlobMatcher, ToolError> {
    globset::Glob::new(pattern)
        .map(|glob| glob.compile_matcher())
        .map_err(|error| ToolError::Message(format!("invalid pattern {pattern}: {error}")))
}

fn is_skipped(path: &Path) -> bool {
    path.components().any(|component| {
        let name = component.as_os_str().to_string_lossy();
        SKIP_DIRS.contains(&name.as_ref())
    })
}

/// Every matching file, in a stable order. Depth is bounded because a folder
/// tool is a sweep, not a filesystem crawl.
fn files(root: &Path, pattern: &str, recursive: bool) -> Result<Vec<PathBuf>, ToolError> {
    let matcher = matcher(pattern)?;
    let mut out = Vec::new();
    for entry in walkdir::WalkDir::new(root)
        .max_depth(if recursive { 6 } else { 1 })
        .sort_by_file_name()
        .into_iter()
        .filter_map(|entry| entry.ok())
    {
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path();
        if is_skipped(path) {
            continue;
        }
        let name = entry.file_name().to_string_lossy();
        if name.starts_with('.') {
            continue;
        }
        let relative = path.strip_prefix(root).unwrap_or(path).to_string_lossy().replace('\\', "/");
        if matcher.is_match(name.as_ref()) || matcher.is_match(relative.as_str()) {
            out.push(path.to_path_buf());
        }
        if out.len() >= MAX_FILES {
            break;
        }
    }
    Ok(out)
}

fn read_text(path: &Path) -> Option<String> {
    let meta = std::fs::metadata(path).ok()?;
    if meta.len() > MAX_FILE_BYTES {
        return None;
    }
    let bytes = std::fs::read(path).ok()?;
    if bytes.iter().take(8192).any(|byte| *byte == 0) {
        return None;
    }
    Some(String::from_utf8_lossy(&bytes).to_string())
}

fn display(ctx: &ToolContext, path: &Path) -> String {
    sandbox::display_path(&ctx.workspace, path)
}

/// Clip to a whole number of characters, on a word boundary where there is one.
fn clip(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        return text.to_string();
    }
    let mut out: String = text.chars().take(limit).collect();
    if let Some(index) = out.rfind(char::is_whitespace) {
        out.truncate(index);
    }
    format!("{}…", out.trim_end())
}

// ---------------------------------------------------------------------------
// folder_read
// ---------------------------------------------------------------------------

pub struct FolderRead;

#[async_trait]
impl Tool for FolderRead {
    fn name(&self) -> &'static str {
        "folder_read"
    }

    fn description(&self) -> &'static str {
        "Read the text of several files in a folder in one call - a folder of notes, a set of \
         markdown pages, a directory of records. Give the 'path' and an optional 'pattern' like \
         *.md, plus 'recursive' for subfolders. Binary files and the app's own folders are \
         skipped. Each file comes back under its own name, clipped to 'max_chars'."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "The folder to read"},
                "pattern": {"type": "string", "description": "A glob for the file names, default *"},
                "recursive": {"type": "boolean", "description": "Include subfolders"},
                "limit": {"type": "integer", "description": "The most files to read, default 20"},
                "max_chars": {"type": "integer", "description": "The most characters per file, default 4000"}
            },
            "required": ["path"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Folder
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let raw = required(&args, "path", self.name())?;
        let root = folder(ctx, &raw)?;
        let pattern = super::arg_string(&args, "pattern", "*");
        let recursive = arg_bool(&args, "recursive");
        let limit = arg_usize(&args, "limit", 20).clamp(1, MAX_FILES);
        let max_chars = arg_usize(&args, "max_chars", 4000).clamp(200, 40_000);

        let found = files(&root, &pattern, recursive)?;
        if found.is_empty() {
            return Err(ToolError::Message(format!(
                "no files matching {pattern} in {raw}"
            )));
        }
        let mut content = String::new();
        let mut read = 0usize;
        let mut skipped = 0usize;
        for path in found.iter().take(limit) {
            let Some(text) = read_text(path) else {
                skipped += 1;
                continue;
            };
            read += 1;
            content.push_str(&format!(
                "--- {} ---\n{}\n\n",
                display(ctx, path),
                clip(text.trim_end(), max_chars)
            ));
        }
        if read == 0 {
            return Err(ToolError::Message(format!(
                "every matching file in {raw} is binary or too large to read as text"
            )));
        }
        let mut summary = format!(
            "Read {read} of {} file(s) in {raw}",
            found.len().min(limit)
        );
        if skipped > 0 {
            summary.push_str(&format!("; {skipped} skipped as binary or too large"));
        }
        if found.len() > limit {
            summary.push_str(&format!("; {limit} is the cap, so the rest were left unread"));
        }
        Ok(ToolOutput::text(summary, content))
    }
}

// ---------------------------------------------------------------------------
// folder_replace
// ---------------------------------------------------------------------------

pub struct FolderReplace;

#[async_trait]
impl Tool for FolderReplace {
    fn name(&self) -> &'static str {
        "folder_replace"
    }

    fn description(&self) -> &'static str {
        "Replace every occurrence of one exact string across the text files in a folder. This is \
         the way to do a rename or a correction that touches many files: do not write a script. \
         Give the 'path', the 'find' text and the 'replace' text (empty deletes it), with an \
         optional 'pattern' and 'recursive'. Every changed file keeps a backup first, so \
         restore_file can undo it. 'dry_run' reports what would change without writing."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "The folder to search"},
                "find": {"type": "string", "description": "The exact text to replace"},
                "replace": {"type": "string", "description": "What to put in its place; empty deletes it"},
                "pattern": {"type": "string", "description": "A glob for the file names, default *"},
                "recursive": {"type": "boolean", "description": "Include subfolders"},
                "dry_run": {"type": "boolean", "description": "Report the changes without writing them"}
            },
            "required": ["path", "find"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Folder
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let raw = required(&args, "path", self.name())?;
        let root = folder(ctx, &raw)?;
        let find = required(&args, "find", self.name())?;
        let replace = args
            .get("replace")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let pattern = super::arg_string(&args, "pattern", "*");
        let recursive = arg_bool(&args, "recursive");
        let dry_run = arg_bool(&args, "dry_run");

        let found = files(&root, &pattern, recursive)?;
        let mut changed = Vec::new();
        let mut total = 0usize;
        for path in &found {
            let Some(text) = read_text(path) else {
                continue;
            };
            let hits = text.matches(&find).count();
            if hits == 0 {
                continue;
            }
            if !dry_run {
                sandbox::backup_existing(&ctx.workspace, path).map_err(|error| {
                    ToolError::Message(format!("could not back up {}: {error}", display(ctx, path)))
                })?;
                let updated = text.replace(&find, &replace);
                std::fs::write(path, updated).map_err(|error| {
                    ToolError::Message(format!("could not write {}: {error}", display(ctx, path)))
                })?;
            }
            total += hits;
            changed.push(format!("{} ({hits})", display(ctx, path)));
        }

        if changed.is_empty() {
            return Ok(ToolOutput::text(
                format!("No file in {raw} contains {:?}; nothing changed.", clip(&find, 60)),
                String::new(),
            ));
        }
        let verb = if dry_run { "Would replace" } else { "Replaced" };
        Ok(ToolOutput::text(
            format!(
                "{verb} {total} occurrence(s) of {:?} in {} file(s){}",
                clip(&find, 60),
                changed.len(),
                if dry_run { " (dry run, nothing written)" } else { "" }
            ),
            changed.join("\n"),
        ))
    }
}

// ---------------------------------------------------------------------------
// merge_folder
// ---------------------------------------------------------------------------

pub struct MergeFolder;

/// A file's content as blocks under its own heading. A `.docx` is read back
/// through the same model the writer uses, so its headings, lists and quotes
/// survive; a text file becomes paragraphs at its blank lines.
fn file_blocks(ctx: &ToolContext, path: &Path) -> Result<Vec<Block>, ToolError> {
    let name = display(ctx, path);
    let mut blocks = vec![Block::heading(1, name.clone())];
    if path.extension().map(|ext| ext.to_string_lossy().eq_ignore_ascii_case("docx")).unwrap_or(false) {
        let doc = jynuu_office::document::read(path).map_err(ToolError::Message)?;
        let mut first = true;
        for mut block in doc.blocks {
            if block.kind == Kind::Heading {
                block.level = (block.level + 1).clamp(1, 3);
                blocks.push(block);
                first = false;
            } else {
                if first && block.kind == Kind::Paragraph {
                    first = false;
                }
                blocks.push(block);
            }
        }
        return Ok(blocks);
    }
    let Some(text) = read_text(path) else {
        return Err(ToolError::Message(format!(
            "{name} is binary or too large to merge as text"
        )));
    };
    let mut body = 0usize;
    for paragraph in text.split("\n\n") {
        let paragraph = paragraph.trim();
        if paragraph.is_empty() {
            continue;
        }
        blocks.push(Block::paragraph(paragraph));
        body += 1;
    }
    if body == 0 {
        return Err(ToolError::Message(format!("{name} has no text to merge")));
    }
    Ok(blocks)
}

#[async_trait]
impl Tool for MergeFolder {
    fn name(&self) -> &'static str {
        "merge_folder"
    }

    fn description(&self) -> &'static str {
        "Merge the text files and Word documents in a folder into one .docx, each file under its \
         own heading, in name order. This is the way to combine a folder of notes into a single \
         document - do not concatenate them by hand. Give the 'path', an optional 'pattern', \
         'title' and 'out' (default merged.docx); 'recursive' includes subfolders."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "The folder to merge"},
                "pattern": {"type": "string", "description": "A glob for the file names, default *"},
                "recursive": {"type": "boolean", "description": "Include subfolders"},
                "title": {"type": "string", "description": "The merged document's title"},
                "out": {"type": "string", "description": "Where to write the .docx, default merged.docx"}
            },
            "required": ["path"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Folder
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let raw = required(&args, "path", self.name())?;
        let root = folder(ctx, &raw)?;
        let pattern = super::arg_string(&args, "pattern", "*");
        let recursive = arg_bool(&args, "recursive");
        let found = files(&root, &pattern, recursive)?;
        if found.is_empty() {
            return Err(ToolError::Message(format!(
                "no files matching {pattern} in {raw}"
            )));
        }

        let mut blocks = Vec::new();
        let mut merged = Vec::new();
        for path in &found {
            if path.extension().map(|ext| ext.to_string_lossy().eq_ignore_ascii_case("docx")).unwrap_or(false)
                && std::fs::metadata(path).map(|meta| meta.len()).unwrap_or(0) > MAX_FILE_BYTES
            {
                continue;
            }
            match file_blocks(ctx, path) {
                Ok(part) => {
                    merged.push(display(ctx, path));
                    blocks.extend(part);
                }
                Err(error) => {
                    return Err(ToolError::Message(format!(
                        "could not merge {}: {error}",
                        display(ctx, path)
                    )))
                }
            }
        }
        if merged.is_empty() {
            return Err(ToolError::Message(format!(
                "nothing in {raw} could be merged: every matching file is binary or empty"
            )));
        }

        let title = arg_str(&args, "title").unwrap_or_else(|| {
            root.file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_else(|| "Merged folder".to_string())
        });
        let doc = Doc {
            title,
            subtitle: format!(
                "{} file{} from {}",
                merged.len(),
                if merged.len() == 1 { "" } else { "s" },
                raw
            ),
            author: String::new(),
            date: String::new(),
            blocks,
            cover: false,
            contents: true,
            numbered_headings: false,
            page: "a4".to_string(),
            footer: "page_numbers".to_string(),
            warnings: Vec::new(),
        };
        let out = arg_str(&args, "out").unwrap_or_else(|| "merged.docx".to_string());
        let path = if out.to_ascii_lowercase().ends_with(".docx") {
            sandbox::resolve_workspace(&ctx.workspace, &out)?
        } else {
            sandbox::resolve_workspace(&ctx.workspace, &format!("{out}.docx"))?
        };
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|error| ToolError::Message(format!("could not create folder: {error}")))?;
        }
        let _ = sandbox::backup_existing(&ctx.workspace, &path);
        let bytes = jynuu_office::document::write(&doc, &path).map_err(ToolError::Message)?;
        Ok(ToolOutput::text(
            format!(
                "Wrote {}: {} file(s) merged, {} words, {} KB",
                display(ctx, &path),
                merged.len(),
                doc.word_count(),
                (bytes + 512) / 1024
            ),
            doc.outline_text(),
        ))
    }
}

// ---------------------------------------------------------------------------
// daily_report
// ---------------------------------------------------------------------------

pub struct DailyReport;

fn today() -> String {
    chrono::Local::now().format("%Y-%m-%d").to_string()
}

fn size_label(bytes: u64) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

#[async_trait]
impl Tool for DailyReport {
    fn name(&self) -> &'static str {
        "daily_report"
    }

    fn description(&self) -> &'static str {
        "Write a .docx report of what changed in a folder today: one row per file with its \
         modification time and size, newest first. Give the 'path' to the folder and an optional \
         'out' (default daily-report-<date>.docx); 'recursive' includes subfolders. Use 'day' to \
         report a date other than today."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "The folder to report on"},
                "out": {"type": "string", "description": "Where to write the .docx"},
                "recursive": {"type": "boolean", "description": "Include subfolders, default true"},
                "day": {"type": "string", "description": "The day to report, YYYY-MM-DD; today by default"}
            },
            "required": ["path"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Folder
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let raw = required(&args, "path", self.name())?;
        let root = folder(ctx, &raw)?;
        let day = arg_str(&args, "day").unwrap_or_else(today);
        let recursive = args
            .get("recursive")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let found = files(&root, "*", recursive)?;

        let mut entries: Vec<(String, String, u64)> = Vec::new();
        for path in &found {
            let Ok(meta) = std::fs::metadata(path) else {
                continue;
            };
            let Ok(modified) = meta.modified() else {
                continue;
            };
            let local: chrono::DateTime<chrono::Local> = modified.into();
            if local.format("%Y-%m-%d").to_string() != day {
                continue;
            }
            entries.push((
                display(ctx, path),
                local.format("%H:%M").to_string(),
                meta.len(),
            ));
        }
        entries.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let total: u64 = entries.iter().map(|(_, _, size)| *size).sum();
        let mut blocks = vec![Block::paragraph(format!(
            "{} file(s) changed in {raw} on {day}, {} in total.",
            entries.len(),
            size_label(total)
        ))];
        if entries.is_empty() {
            blocks.push(Block::paragraph(
                "No file in this folder was modified that day.",
            ));
        } else {
            blocks.push(Block::table(
                vec!["File".to_string(), "Modified".to_string(), "Size".to_string()],
                entries
                    .iter()
                    .map(|(name, time, size)| vec![name.clone(), time.clone(), size_label(*size)])
                    .collect(),
            ));
            let biggest = entries
                .iter()
                .max_by_key(|(_, _, size)| *size)
                .map(|(name, _, _)| name.clone());
            if let Some(biggest) = biggest {
                blocks.push(Block::paragraph(format!(
                    "The largest change was {biggest}."
                )));
            }
        }

        let doc = Doc {
            title: format!("Daily report: {day}"),
            subtitle: raw.clone(),
            author: String::new(),
            // The day is the title; naming it as the date as well prints it twice
            // on the first page.
            date: String::new(),
            blocks,
            cover: false,
            contents: false,
            numbered_headings: false,
            page: "a4".to_string(),
            footer: String::new(),
            warnings: Vec::new(),
        };
        let out = arg_str(&args, "out").unwrap_or_else(|| format!("daily-report-{day}.docx"));
        let path = if out.to_ascii_lowercase().ends_with(".docx") {
            sandbox::resolve_workspace(&ctx.workspace, &out)?
        } else {
            sandbox::resolve_workspace(&ctx.workspace, &format!("{out}.docx"))?
        };
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|error| ToolError::Message(format!("could not create folder: {error}")))?;
        }
        let _ = sandbox::backup_existing(&ctx.workspace, &path);
        let bytes = jynuu_office::document::write(&doc, &path).map_err(ToolError::Message)?;
        Ok(ToolOutput::text(
            format!(
                "Wrote {}: {} file(s) changed on {day}, {} KB",
                display(ctx, &path),
                entries.len(),
                (bytes + 512) / 1024
            ),
            doc.outline_text(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jynuu_core::config::ReasoningEffort;
    use tokio_util::sync::CancellationToken;

    fn context() -> (ToolContext, PathBuf) {
        let root = std::env::temp_dir().join(format!("jynuu-folder-tool-{}", uuid::Uuid::new_v4()));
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

    #[test]
    fn folder_read_reads_text_and_skips_backups_and_binaries() {
        let (ctx, root) = context();
        std::fs::create_dir_all(root.join("_backups")).unwrap();
        std::fs::write(root.join("notes.md"), "Hello from the notes").unwrap();
        std::fs::write(root.join("_backups/notes.md"), "an old copy").unwrap();
        std::fs::write(root.join("scan.bin"), [0u8, 1, 2, 3]).unwrap();
        let output = block().block_on(async {
            FolderRead
                .execute(&ctx, json!({"path": "."}))
                .await
                .unwrap()
        });
        assert!(output.content.contains("Hello from the notes"));
        assert!(!output.content.contains("an old copy"), "backups are not content");
        assert!(output.summary.contains("Read 1"), "{}", output.summary);
        assert!(output.summary.contains("skipped as binary"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn folder_replace_dry_runs_then_backs_up_every_file_it_changes() {
        let (ctx, root) = context();
        std::fs::create_dir_all(root.join("pages")).unwrap();
        std::fs::write(root.join("pages/a.md"), "Acme ships on Monday").unwrap();
        std::fs::write(root.join("pages/b.md"), "Acme bills on Friday").unwrap();
        block().block_on(async {
            let dry = FolderReplace
                .execute(
                    &ctx,
                    json!({"path": "pages", "find": "Acme", "replace": "Northwind", "dry_run": true}),
                )
                .await
                .unwrap();
            assert!(dry.summary.contains("Would replace 2"), "{}", dry.summary);
        });
        assert_eq!(
            std::fs::read_to_string(root.join("pages/a.md")).unwrap(),
            "Acme ships on Monday",
            "a dry run writes nothing"
        );
        block().block_on(async {
            FolderReplace
                .execute(
                    &ctx,
                    json!({"path": "pages", "find": "Acme", "replace": "Northwind"}),
                )
                .await
                .unwrap();
        });
        assert_eq!(
            std::fs::read_to_string(root.join("pages/a.md")).unwrap(),
            "Northwind ships on Monday"
        );
        let backups = std::fs::read_dir(root.join("_backups")).unwrap().count();
        assert_eq!(backups, 2, "each changed file keeps a backup");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_daily_report_names_its_day_once_in_the_title() {
        let (ctx, root) = context();
        std::fs::create_dir_all(root.join("notes")).unwrap();
        std::fs::write(root.join("notes/one.md"), "First body").unwrap();
        let day = block().block_on(async {
            DailyReport
                .execute(&ctx, json!({"path": "notes", "out": "today"}))
                .await
                .unwrap();
            chrono::Local::now().format("%Y-%m-%d").to_string()
        });
        let mut xml = String::new();
        {
            use std::io::Read;
            let file = std::fs::File::open(root.join("today.docx")).unwrap();
            let mut archive = zip::ZipArchive::new(file).unwrap();
            archive
                .by_name("word/document.xml")
                .unwrap()
                .read_to_string(&mut xml)
                .unwrap();
        }
        assert_eq!(
            xml.matches(&day).count(),
            2,
            "the day belongs in the title and in the summary, not a third time"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_merged_folder_and_a_daily_report_are_documents_a_viewer_accepts() {
        let (ctx, root) = context();
        std::fs::create_dir_all(root.join("notes")).unwrap();
        std::fs::write(root.join("notes/one.md"), "First body").unwrap();
        std::fs::write(root.join("notes/two.md"), "Second body").unwrap();
        block().block_on(async {
            MergeFolder
                .execute(&ctx, json!({"path": "notes", "title": "All notes", "out": "all"}))
                .await
                .unwrap();
            let report = DailyReport
                .execute(&ctx, json!({"path": "notes", "out": "today"}))
                .await
                .unwrap();
            assert!(report.summary.contains("2 file(s) changed"), "{}", report.summary);
        });
        assert!(jynuu_office::problems(&root.join("all.docx")).is_empty());
        assert!(jynuu_office::problems(&root.join("today.docx")).is_empty());
        let merged = jynuu_office::document::read(&root.join("all.docx")).unwrap();
        let headings: Vec<&str> = merged
            .blocks
            .iter()
            .filter(|block| block.kind == Kind::Heading)
            .map(|block| block.text.as_str())
            .collect();
        assert!(headings.iter().any(|heading| heading.ends_with("one.md")));
        assert!(headings.iter().any(|heading| heading.ends_with("two.md")));
        assert!(merged.blocks.iter().any(|block| block.text.contains("Second body")));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The bug this tool exists to close: asked for "a spreadsheet of my files",
    /// the planner wrote `[one row per file from step 1: ...]` into the cells,
    /// because a plan is written before anything runs and no step can read an
    /// earlier step's output. The workbook held a description of the work
    /// instead of the work.
    #[test]
    fn a_file_inventory_holds_files_not_a_sentence_about_them() {
        let (ctx, root) = context();
        std::fs::write(root.join("alpha.md"), "one").unwrap();
        std::fs::write(root.join("beta.txt"), "two").unwrap();
        std::fs::create_dir_all(root.join("nested")).unwrap();
        std::fs::write(root.join("nested").join("gamma.csv"), "a,b").unwrap();

        block().block_on(async {
            let out = FileInventory.execute(&ctx, json!({"path": "."})).await.unwrap();
            assert!(out.summary.contains("3 file(s)"), "{}", out.summary);
        });

        let path = root.join("file-inventory.xlsx");
        assert!(jynuu_office::problems(&path).is_empty(), "the workbook must be valid");
        let book = jynuu_office::workbook::read(&path).unwrap();
        let sheet = &book.sheets[0];
        let names: Vec<String> = sheet
            .rows
            .iter()
            .filter_map(|row| match row.cells.first().map(|cell| &cell.value) {
                Some(jynuu_office::workbook::CellValue::Text(text)) => Some(text.clone()),
                _ => None,
            })
            .collect();
        for expected in ["alpha.md", "beta.txt", "gamma.csv"] {
            assert!(
                names.iter().any(|name| name == expected),
                "{expected} is missing from {names:?}"
            );
        }
        assert!(
            !names.iter().any(|name| name.contains("one row per file")),
            "the inventory must hold files, not a description of them: {names:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}

// ---------------------------------------------------------------------------
// file_inventory
// ---------------------------------------------------------------------------

/// A folder's files as a workbook, one row per file.
///
/// This exists because a plan is written before anything runs. A step that says
/// "one row per file from step 1" cannot work: the model has not seen step 1 when
/// it writes step 2, and no step can receive an earlier step's output. Asked for
/// "a spreadsheet of my files", the planner did the only thing it could and wrote
/// that sentence into the cells, which is a workbook of the plan rather than of
/// the folder. The inventory is the job done in one call, the same shape
/// `daily_report` takes for a folder of changes.
pub struct FileInventory;

#[async_trait]
impl Tool for FileInventory {
    fn name(&self) -> &'static str {
        "file_inventory"
    }

    fn description(&self) -> &'static str {
        "Write an Excel workbook listing the files in a folder: one row per file with its name, \
         path, type, size and modification date. This is the way to make a spreadsheet of a \
         folder's files - do not list the folder and then try to write the rows yourself, because \
         a plan is written before anything runs and cannot see an earlier step's result. Give the \
         'path' to the folder and an optional 'out' (default file-inventory.xlsx); 'recursive' \
         includes subfolders."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "The folder to inventory"},
                "out": {
                    "type": "string",
                    "description": "Where to write the .xlsx, default file-inventory.xlsx"
                },
                "recursive": {"type": "boolean", "description": "Include subfolders, default true"}
            },
            "required": ["path"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Folder
    }

    fn requires_approval(&self, _args: &Value) -> bool {
        false
    }

    async fn execute(&self, ctx: &ToolContext, args: Value) -> ToolResult {
        let raw = required(&args, "path", self.name())?;
        let root = folder(ctx, &raw)?;
        let recursive = args
            .get("recursive")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let found = files(&root, "*", recursive)?;

        let mut rows: Vec<Value> = Vec::with_capacity(found.len());
        for file in &found {
            let meta = std::fs::metadata(file).ok();
            let size = meta.as_ref().map(|meta| meta.len()).unwrap_or(0);
            // The date alone: a real date column sorts and filters in the sheet,
            // which is the reason to put this in a workbook at all.
            let modified = meta
                .and_then(|meta| meta.modified().ok())
                .map(|time| {
                    let local: chrono::DateTime<chrono::Local> = time.into();
                    local.format("%Y-%m-%d").to_string()
                })
                .unwrap_or_default();
            let name = file
                .file_name()
                .map(|name| name.to_string_lossy().to_string())
                .unwrap_or_default();
            let kind = file
                .extension()
                .map(|ext| ext.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_else(|| "file".to_string());
            rows.push(json!([name, display(ctx, file), kind, size, modified]));
        }
        let count = rows.len();

        let out = arg_str(&args, "out").unwrap_or_else(|| "file-inventory.xlsx".to_string());
        let out = if out.to_ascii_lowercase().ends_with(".xlsx") {
            out
        } else {
            format!("{out}.xlsx")
        };
        let path = sandbox::resolve_workspace(&ctx.workspace, &out)?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|error| ToolError::Message(format!("could not create folder: {error}")))?;
        }
        let _ = sandbox::backup_existing(&ctx.workspace, &path);

        // Built as the same specification `create_spreadsheet` takes, so it goes
        // through the one parser and the one validator every workbook uses.
        let spec = json!({
            "path": out,
            "workbook_type": "tracker",
            "title": "File inventory",
            "sheets": [{
                "name": "Files",
                "columns": [
                    {"header": "File", "width": 30},
                    {"header": "Path", "width": 48},
                    {"header": "Type", "width": 10},
                    {"header": "Size", "format": "integer", "width": 12},
                    {"header": "Modified", "format": "date", "width": 14}
                ],
                "rows": rows
            }]
        });
        let book = jynuu_office::workbook::parse(&spec).map_err(ToolError::Message)?;
        let written = jynuu_office::workbook::write(&book, &path).map_err(ToolError::Message)?;
        Ok(ToolOutput::text(
            format!(
                "Wrote {}: {count} file(s) from {raw}, {} KB",
                display(ctx, &path),
                (written.bytes + 512) / 1024
            ),
            written.outline.join("\n"),
        ))
    }
}

pub fn tools() -> Vec<Box<dyn Tool>> {
    vec![
        Box::new(FolderRead),
        Box::new(FolderReplace),
        Box::new(MergeFolder),
        Box::new(DailyReport),
        Box::new(FileInventory),
    ]
}
