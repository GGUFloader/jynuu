//! Bounded evidence handles for tool output that was cut off.
//!
//! A tool result is clipped twice on its way into the context: the producer
//! (a shell's 40,000-character body, a file's 200,000-character read) and the
//! plan cut (`STEP_RESULT_STORE_CHARS`, 8,000 characters). Everything past
//! those cuts used to be gone, so a 120 KiB log with `FAILURE` at byte 55,000
//! could only be inspected by running the command again - spending another
//! call and, for a mutating command, doing the work twice.
//!
//! This module keeps the permitted useful part of a clipped result in private
//! application storage (`data_dir/runs/<run_id>/artifacts/`) and returns an
//! opaque handle. A later caller reads a bounded slice by handle:
//!
//! ```text
//! capture(run, step, attempt, bounded_stream) -> ArtifactRef
//! read_slice(scope, handle, offset, limit) -> Slice { text, next_offset,
//!                                                      complete, source_revision, .. }
//! ```
//!
//! Four rules keep the handle honest:
//!
//! * **Opaque.** A handle is `ev-<random>`; it never contains a path. A caller
//!   cannot ask for a file by name, and a handle from another run or workspace
//!   is refused rather than resolved.
//! * **Bounded.** One capture is at most `ARTIFACT_CAPTURE_BYTES`; one run may
//!   keep `ARTIFACT_RUN_QUOTA_BYTES`, all runs `ARTIFACT_GLOBAL_QUOTA_BYTES`;
//!   one read is at most `ARTIFACT_MAX_SLICE_BYTES`. A quota is never met by
//!   evicting an existing handle - a required binding would lose its evidence
//!   silently.
//! * **Complete-line aware.** A slice ends at a line boundary when one is
//!   inside the limit; a line cut by the limit resumes at the exact byte offset
//!   rather than past the rest of the line.
//! * **Revision aware.** A capture of a workspace file records the file's
//!   revision (size + mtime). If the file changes, the handle is `Stale`: the
//!   old bytes are not offered as the current snapshot.
//!
//! Storage layout, one pair per handle:
//!
//! ```text
//! data_dir/runs/<run_id>/artifacts/<handle>.data   captured bytes
//! data_dir/runs/<run_id>/artifacts/<handle>.json   metadata (offsets, cause, revision)
//! ```
//!
//! Because artifacts live inside the run directory, `run_state::prune` removes
//! them with the run. Writes are temp-then-rename; `clean_abandoned` removes a
//! half-written pair after a crash.

use jynuu_core::config::{
    ARTIFACT_CAPTURE_BYTES, ARTIFACT_GLOBAL_QUOTA_BYTES, ARTIFACT_MAX_SLICE_BYTES,
    ARTIFACT_RUN_QUOTA_BYTES,
};
use serde::{Deserialize, Serialize};
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Sub-directory of a run that holds its artifacts.
pub const ARTIFACTS_DIR: &str = "artifacts";
const RECORD_VERSION: u32 = 1;
const HANDLE_PREFIX: &str = "ev-";

/// Why the stored bytes are not the whole source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TruncationCause {
    /// The whole bounded stream was captured and the stream itself was whole.
    #[default]
    Complete,
    /// The capture quota or per-capture limit stopped the copy.
    CaptureLimit,
    /// The producer clipped its own output before capture saw it.
    ProducerLimit,
    /// The evidence page shortened a preview that already has this handle.
    PageCut,
    /// A single huge line; use byte-range slices rather than line pointers.
    SingleLine,
}

/// A half-open byte range `[start, end)` of the source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByteRange {
    pub start: u64,
    pub end: u64,
}

/// Where the artifact storage lives and which run it belongs to.
#[derive(Debug, Clone)]
pub struct RunRef<'a> {
    /// The runs root (`data_dir/runs`).
    pub root: &'a Path,
    pub run_id: &'a str,
    pub workspace: &'a Path,
}

/// The workspace file a capture came from, for the staleness check.
#[derive(Debug, Clone)]
pub struct SourceSnapshot {
    /// Workspace-relative path, exactly as the tool reported it.
    pub path: String,
    /// Revision token taken when the content was read.
    pub revision: Option<String>,
}

/// The bounded stream handed to `capture`.
///
/// `content` is what the producer still has (possibly clipped); `source_bytes`
/// is the size the stream would have had if nothing had clipped it. When the
/// producer clipped before capture, `cause` is `ProducerLimit` and `content` is
/// the known captured range only.
#[derive(Debug, Clone)]
pub struct BoundedStream<'a> {
    pub content: &'a str,
    pub source_bytes: u64,
    pub first_line: usize,
    pub source: Option<SourceSnapshot>,
    pub cause: TruncationCause,
    pub tool: &'a str,
    pub exit_status: Option<i32>,
    pub error_excerpt: Option<String>,
}

impl<'a> BoundedStream<'a> {
    pub fn new(content: &'a str, tool: &'a str) -> Self {
        Self {
            content,
            source_bytes: content.len() as u64,
            first_line: 1,
            source: None,
            cause: TruncationCause::Complete,
            tool,
            exit_status: None,
            error_excerpt: None,
        }
    }

    pub fn with_source(mut self, path: impl Into<String>, revision: Option<String>) -> Self {
        self.source = Some(SourceSnapshot {
            path: path.into(),
            revision,
        });
        self
    }

    pub fn with_first_line(mut self, first_line: usize) -> Self {
        self.first_line = first_line.max(1);
        self
    }

    pub fn with_source_bytes(mut self, bytes: u64) -> Self {
        self.source_bytes = bytes;
        self
    }

    pub fn with_cause(mut self, cause: TruncationCause) -> Self {
        self.cause = cause;
        self
    }

    pub fn with_exit_status(mut self, status: Option<i32>) -> Self {
        self.exit_status = status;
        self
    }

    pub fn with_error_excerpt(mut self, excerpt: impl Into<String>) -> Self {
        self.error_excerpt = Some(excerpt.into());
        self
    }
}

/// What `capture` returns. `unavailable` is set when nothing could be stored
/// (quota reached, disk error, or a secret-looking output); the handle is then
/// present but unresolvable, and `read_slice` reports why it cannot be read.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactRef {
    pub handle: String,
    pub step: usize,
    pub attempt: u32,
    pub captured_bytes: u64,
    pub source_bytes: u64,
    pub first_line: usize,
    pub complete: bool,
    pub cause: TruncationCause,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_revision: Option<String>,
    #[serde(default)]
    pub missing: Vec<ByteRange>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unavailable: Option<String>,
}

impl ArtifactRef {
    /// Whether a later read can resolve this handle.
    pub fn is_available(&self) -> bool {
        self.unavailable.is_none()
    }
}

/// The caller's identity for `read_slice`: a handle from another run or
/// workspace is refused, never resolved.
#[derive(Debug, Clone)]
pub struct Scope {
    /// The runs root (`data_dir/runs`).
    pub root: PathBuf,
    pub run_id: String,
    pub workspace: PathBuf,
}

impl Scope {
    pub fn new(
        root: impl Into<PathBuf>,
        run_id: impl Into<String>,
        workspace: impl Into<PathBuf>,
    ) -> Self {
        Self {
            root: root.into(),
            run_id: run_id.into(),
            workspace: workspace.into(),
        }
    }
}

/// One bounded read of an artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Slice {
    pub text: String,
    /// Byte offset into the source stream for the next read, when captured
    /// bytes remain. `None` means there is no captured continuation (end of
    /// source or the rest is a missing range).
    pub next_offset: Option<u64>,
    /// True when this slice reaches the end of the whole source.
    pub complete: bool,
    pub source_revision: Option<String>,
    /// 1-based line number of the first line of this slice, for text sources.
    pub start_line: Option<usize>,
    /// 1-based line number at `next_offset`, only when `next_offset` starts a
    /// new line. `None` means the next read resumes mid-line at `next_offset`.
    pub next_line: Option<usize>,
    /// Source byte ranges that were never captured.
    pub missing: Vec<ByteRange>,
}

/// Why a handle could not be read. Each case is explicit: an unavailable
/// handle, a stale snapshot and a foreign scope are never papered over with an
/// empty string.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SliceError {
    #[error("artifact unavailable: {0}")]
    Unavailable(String),
    #[error("artifact stale: {0}")]
    Stale(String),
    #[error("artifact belongs to another run or workspace")]
    WrongScope,
    #[error("slice offset {offset} is outside the source ({source_bytes} bytes)")]
    OutOfRange { offset: u64, source_bytes: u64 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Record {
    version: u32,
    handle: String,
    run_id: String,
    workspace: String,
    step: usize,
    attempt: u32,
    tool: String,
    source_path: Option<String>,
    source_revision: Option<String>,
    source_bytes: u64,
    captured_bytes: u64,
    first_line: usize,
    complete: bool,
    cause: TruncationCause,
    missing: Vec<ByteRange>,
    exit_status: Option<i32>,
    error_excerpt: Option<String>,
    created_ms: u64,
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis() as u64)
        .unwrap_or_default()
}

/// A file's revision token: length plus modification time. A changed length or
/// mtime is enough to refuse the old snapshot; reading the whole file again
/// just to hash it would spend the memory this module exists to bound.
pub fn file_revision(path: &Path) -> Option<String> {
    let meta = std::fs::metadata(path).ok()?;
    let modified = meta.modified().ok()?;
    let nanos = modified
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos())
        .unwrap_or_default();
    Some(format!("{}:{}", meta.len(), nanos))
}

fn workspace_key(workspace: &Path) -> String {
    std::fs::canonicalize(workspace)
        .unwrap_or_else(|_| workspace.to_path_buf())
        .to_string_lossy()
        .to_string()
}

fn artifacts_dir(root: &Path, run_id: &str) -> PathBuf {
    crate::run_state::dir(root, run_id).join(ARTIFACTS_DIR)
}

fn is_valid_handle(handle: &str) -> bool {
    let Some(rest) = handle.strip_prefix(HANDLE_PREFIX) else {
        return false;
    };
    !rest.is_empty()
        && rest
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '-')
}

/// Resolve a workspace-relative source path without allowing it to climb out.
fn resolve_relative(workspace: &Path, relative: &str) -> Option<PathBuf> {
    let candidate = Path::new(relative);
    if candidate.is_absolute() {
        return None;
    }
    for component in candidate.components() {
        if matches!(
            component,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        ) {
            return None;
        }
    }
    Some(workspace.join(candidate))
}

/// Sum of the stored `.data` files in one artifacts directory.
fn usage_of(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().map(|ext| ext == "data").unwrap_or(false))
        .filter_map(|path| std::fs::metadata(path).ok())
        .map(|meta| meta.len())
        .sum()
}

fn global_usage(root: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(root) else {
        return 0;
    };
    entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .map(|path| usage_of(&path.join(ARTIFACTS_DIR)))
        .sum()
}

/// Remove half-written or orphaned files left by a crash.
///
/// A write is temp-then-rename in two files: `<handle>.data` then
/// `<handle>.json`. A process killed between the two renames leaves a `.data`
/// with no record, which no handle can resolve; a kill during a write leaves a
/// `.tmp`. Both are garbage and are removed. A valid pair is never touched.
pub fn clean_abandoned(root: &Path) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for run in entries.flatten().map(|entry| entry.path()).filter(|path| path.is_dir()) {
        let dir = run.join(ARTIFACTS_DIR);
        let Ok(files) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut names: Vec<String> = files
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().to_string())
            .collect();
        names.sort();
        for name in &names {
            if name.ends_with(".tmp") {
                let _ = std::fs::remove_file(dir.join(name));
            }
        }
        for name in &names {
            if let Some(stem) = name.strip_suffix(".data") {
                if !names.iter().any(|other| other == &format!("{stem}.json")) {
                    let _ = std::fs::remove_file(dir.join(name));
                }
            } else if let Some(stem) = name.strip_suffix(".json") {
                if !names.iter().any(|other| other == &format!("{stem}.data")) {
                    let _ = std::fs::remove_file(dir.join(name));
                }
            }
        }
    }
}

/// Whether a bounded sample looks like a known secret. Narrow on purpose: a
/// false positive only means this result is not stored, while a false negative
/// would persist a credential in app data.
fn contains_known_secret(content: &str) -> bool {
    let sample: String = content.chars().take(65_536).collect();
    let lower = sample.to_ascii_lowercase();
    const MARKERS: &[&str] = &[
        "-----begin private key-----",
        "-----begin rsa private key-----",
        "-----begin openssh private key-----",
        "aws_secret_access_key=",
        "openai_api_key=",
        "api_key=",
        "apikey=",
        "secret_key=",
        "password=",
    ];
    MARKERS.iter().any(|marker| lower.contains(marker))
}

fn write_atomic(dir: &Path, handle: &str, data: &[u8], record: &Record) -> std::io::Result<()> {
    use std::io::Write;
    std::fs::create_dir_all(dir)?;
    let data_tmp = dir.join(format!("{handle}.data.tmp"));
    let data_path = dir.join(format!("{handle}.data"));
    {
        let mut file = std::fs::File::create(&data_tmp)?;
        file.write_all(data)?;
        file.sync_all()?;
    }
    std::fs::rename(&data_tmp, &data_path)?;
    let json = serde_json::to_vec(record).map_err(std::io::Error::other)?;
    let json_tmp = dir.join(format!("{handle}.json.tmp"));
    let json_path = dir.join(format!("{handle}.json"));
    let result = (|| -> std::io::Result<()> {
        let mut file = std::fs::File::create(&json_tmp)?;
        file.write_all(&json)?;
        file.sync_all()?;
        std::fs::rename(&json_tmp, &json_path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&data_path);
        let _ = std::fs::remove_file(&json_tmp);
    }
    result
}

/// Keep the permitted useful part of one tool result and return its handle.
///
/// The content is captured before the plan cut (`STEP_RESULT_STORE_CHARS`) and,
/// when the producer can hand over its untruncated stream, before the producer
/// cut too. Anything not captured is recorded as a missing byte range; the
/// handle never claims to hold output that is not there.
pub fn capture(run: &RunRef<'_>, step: usize, attempt: u32, stream: BoundedStream<'_>) -> ArtifactRef {
    let handle = format!("{HANDLE_PREFIX}{}", uuid::Uuid::new_v4().simple());
    let first_line = stream.first_line.max(1);
    let source_bytes = stream.source_bytes.max(stream.content.len() as u64);
    let source_revision = stream.source.as_ref().and_then(|source| source.revision.clone());
    let source_path = stream.source.as_ref().map(|source| source.path.clone());
    let cause_in = stream.cause;
    let unavailable = |reason: String, captured: u64, complete: bool, missing: Vec<ByteRange>| {
        ArtifactRef {
            handle: handle.clone(),
            step,
            attempt,
            captured_bytes: captured,
            source_bytes,
            first_line,
            complete,
            cause: cause_in,
            source_revision: source_revision.clone(),
            missing,
            unavailable: Some(reason),
        }
    };

    if contains_known_secret(stream.content) {
        return unavailable(
            "output looks like it contains a secret and was not stored".to_string(),
            0,
            false,
            vec![ByteRange {
                start: 0,
                end: source_bytes,
            }],
        );
    }

    clean_abandoned(run.root);
    let dir = artifacts_dir(run.root, run.run_id);
    let room = ARTIFACT_RUN_QUOTA_BYTES
        .saturating_sub(usage_of(&dir))
        .min(ARTIFACT_GLOBAL_QUOTA_BYTES.saturating_sub(global_usage(run.root)));
    if room == 0 {
        return unavailable(
            format!(
                "artifact quota reached ({} bytes per run, {} bytes total); existing handles were kept",
                ARTIFACT_RUN_QUOTA_BYTES, ARTIFACT_GLOBAL_QUOTA_BYTES
            ),
            0,
            false,
            vec![ByteRange {
                start: 0,
                end: source_bytes,
            }],
        );
    }
    let cap = (ARTIFACT_CAPTURE_BYTES as u64).min(room) as usize;
    let mut take = stream.content.len().min(cap);
    while take > 0 && !stream.content.is_char_boundary(take) {
        take -= 1;
    }
    let captured = take as u64;
    let mut cause = cause_in;
    if captured < source_bytes && cause == TruncationCause::Complete {
        cause = if stream.content.contains('\n') {
            TruncationCause::CaptureLimit
        } else {
            TruncationCause::SingleLine
        };
    }
    let complete = captured == source_bytes && cause == TruncationCause::Complete;
    let missing = if source_bytes > captured {
        vec![ByteRange {
            start: captured,
            end: source_bytes,
        }]
    } else {
        Vec::new()
    };

    let record = Record {
        version: RECORD_VERSION,
        handle: handle.clone(),
        run_id: run.run_id.to_string(),
        workspace: workspace_key(run.workspace),
        step,
        attempt,
        tool: stream.tool.to_string(),
        source_path,
        source_revision: source_revision.clone(),
        source_bytes,
        captured_bytes: captured,
        first_line,
        complete,
        cause,
        missing: missing.clone(),
        exit_status: stream.exit_status,
        error_excerpt: stream.error_excerpt.map(|text| {
            let clipped: String = text.chars().take(400).collect();
            clipped
        }),
        created_ms: now_ms(),
    };
    if let Err(error) = write_atomic(&dir, &handle, &stream.content.as_bytes()[..take], &record) {
        return unavailable(
            format!("could not store artifact: {error}"),
            captured,
            complete,
            missing,
        );
    }
    ArtifactRef {
        handle,
        step,
        attempt,
        captured_bytes: captured,
        source_bytes,
        first_line,
        complete,
        cause,
        source_revision,
        missing,
        unavailable: None,
    }
}

fn artifact_belongs_to_other_run(root: &Path, handle: &str, own_run: &str) -> bool {
    let Ok(entries) = std::fs::read_dir(root) else {
        return false;
    };
    entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .filter_map(|path| path.file_name().map(|name| name.to_string_lossy().to_string()))
        .filter(|run| run != own_run)
        .any(|run| artifacts_dir(root, &run).join(format!("{handle}.json")).is_file())
}

fn count_newlines(bytes: &[u8]) -> usize {
    bytes.iter().filter(|byte| **byte == b'\n').count()
}

/// Read a bounded slice of a captured artifact.
///
/// `offset` is a byte offset into the source stream (`0` is the first byte the
/// tool produced); `limit` is a maximum number of bytes and is clamped to
/// `ARTIFACT_MAX_SLICE_BYTES`. The slice ends at a complete line when one fits
/// inside the limit; when the limit cuts a line, `next_offset` is the exact
/// byte where the text stopped so the next read resumes mid-line rather than
/// skipping the rest.
pub fn read_slice(
    scope: &Scope,
    handle: &str,
    offset: u64,
    limit: usize,
) -> Result<Slice, SliceError> {
    if !is_valid_handle(handle) {
        return Err(SliceError::Unavailable(
            "not a handle issued by this app".to_string(),
        ));
    }
    let dir = artifacts_dir(&scope.root, &scope.run_id);
    let record_path = dir.join(format!("{handle}.json"));
    let record: Record = match std::fs::read(&record_path) {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map_err(|_| SliceError::Unavailable("artifact record is unreadable".to_string()))?,
        Err(_) => {
            if artifact_belongs_to_other_run(&scope.root, handle, &scope.run_id) {
                return Err(SliceError::WrongScope);
            }
            return Err(SliceError::Unavailable(
                "handle has expired or its run was pruned".to_string(),
            ));
        }
    };
    if record.run_id != scope.run_id {
        return Err(SliceError::WrongScope);
    }
    if record.workspace != workspace_key(&scope.workspace) {
        return Err(SliceError::WrongScope);
    }
    if let Some(path) = &record.source_path {
        if let Some(expected) = &record.source_revision {
            let resolved = resolve_relative(&scope.workspace, path).ok_or_else(|| {
                SliceError::Stale(format!("source path {path} is not addressable"))
            })?;
            let actual = file_revision(&resolved);
            if actual.as_deref() != Some(expected.as_str()) {
                return Err(SliceError::Stale(format!(
                    "source file {path} changed since the artifact was captured"
                )));
            }
        }
    }
    let data_path = dir.join(format!("{handle}.data"));
    let stored = std::fs::read(&data_path)
        .map_err(|_| SliceError::Unavailable("artifact content is missing or unreadable".to_string()))?;
    let content_len = stored.len().min(record.captured_bytes as usize);
    let content = &stored[..content_len];
    let text_all = std::str::from_utf8(content).map_err(|_| {
        SliceError::Unavailable("artifact content is not valid UTF-8".to_string())
    })?;
    let captured = content.len() as u64;
    let source_bytes = record.source_bytes;
    let missing = record.missing.clone();
    if offset > source_bytes {
        return Err(SliceError::OutOfRange {
            offset,
            source_bytes,
        });
    }
    if offset >= captured {
        if offset == captured && source_bytes == captured && record.complete {
            let line = record.first_line + count_newlines(content);
            return Ok(Slice {
                text: String::new(),
                next_offset: None,
                complete: true,
                source_revision: record.source_revision,
                start_line: Some(line),
                next_line: None,
                missing,
            });
        }
        return Err(SliceError::Unavailable(format!(
            "bytes {offset}..{source_bytes} were not captured; captured range is 0..{captured} of {source_bytes} bytes"
        )));
    }

    let limit = limit.clamp(1, ARTIFACT_MAX_SLICE_BYTES) as u64;
    let mut start = offset as usize;
    while start < content.len() && !text_all.is_char_boundary(start) {
        start += 1;
    }
    let mut end = (offset + limit).min(captured) as usize;
    while end > start && !text_all.is_char_boundary(end) {
        end -= 1;
    }
    if end == start && start < content.len() {
        let next_char = text_all[start..]
            .chars()
            .next()
            .map(|ch| ch.len_utf8())
            .unwrap_or(1);
        end = (start + next_char).min(content.len());
    }
    // End on a complete line when one is inside the limit. A cut with no
    // newline keeps the exact byte and resumes there: never past half a line.
    if let Some(last_newline) = content[start..end].iter().rposition(|byte| *byte == b'\n') {
        end = start + last_newline + 1;
    }
    let text = text_all[start..end].to_string();
    let next_offset = if end < content.len() {
        Some(end as u64)
    } else {
        None
    };
    let complete = record.complete && end as u64 == source_bytes;
    let start_line = Some(record.first_line + count_newlines(&content[..start]));
    let next_line = match next_offset {
        Some(next)
            if next > 0
                && (next as usize) <= content.len()
                && content[(next as usize) - 1] == b'\n' =>
        {
            Some(record.first_line + count_newlines(&content[..next as usize]))
        }
        _ => None,
    };
    Ok(Slice {
        text,
        next_offset,
        complete,
        source_revision: record.source_revision,
        start_line,
        next_line,
        missing,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "jynuu-artifact-{name}-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn scope_for(root: &Path, run_id: &str, workspace: &Path) -> Scope {
        Scope::new(root, run_id, workspace)
    }

    fn lines(start: usize, count: usize, width: usize) -> String {
        (start..start + count)
            .map(|n| format!("line {:0width$} {}\n", n, "x".repeat(width.saturating_sub(14)), width = width))
            .collect()
    }

    /// 120 KiB log with FAILURE at byte 55,000: the marker is retrievable from
    /// the artifact without running the command again, even though the plan
    /// result was cut at 8,000 characters.
    #[test]
    fn context_artifact_120k_log_marker_is_retrievable_without_rerunning() {
        let root = temp_root("log120");
        let workspace = root.join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let mut log = String::new();
        while log.len() < 55_000 {
            log.push_str("0123456789abcdef\n");
        }
        let marker_at = log.len() as u64;
        log.push_str("FAILURE: assertion `left == right` failed\n");
        while log.len() < 120 * 1024 {
            log.push_str("0123456789abcdef\n");
        }
        let run = RunRef {
            root: &root,
            run_id: "run-1",
            workspace: &workspace,
        };
        let reference = capture(
            &run,
            3,
            1,
            BoundedStream::new(&log, "run_command")
                .with_source_bytes(log.len() as u64)
                .with_exit_status(Some(1)),
        );
        assert!(reference.is_available(), "{:?}", reference.unavailable);
        assert_eq!(reference.captured_bytes, log.len() as u64);
        assert!(reference.complete, "120 KiB fits inside the 256 KiB capture limit");

        let scope = scope_for(&root, "run-1", &workspace);
        let slice = read_slice(&scope, &reference.handle, marker_at.saturating_sub(20), 200)
            .expect("the captured log is readable");
        assert!(slice.text.contains("FAILURE"), "{}", slice.text);
        assert!(
            !slice.text.contains("truncated"),
            "the artifact holds the real bytes, not a marker"
        );
        assert!(
            !workspace.join("artifacts").exists(),
            "artifacts live in app data, never in the workspace"
        );
    }

    /// 500 KiB log against the 256 KiB capture limit: the missing tail is
    /// marked and the handle never promises complete output.
    #[test]
    fn context_artifact_500k_log_marks_missing_range_and_never_claims_complete() {
        let root = temp_root("log500");
        let workspace = root.join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let mut log = String::new();
        while log.len() < 500 * 1024 {
            log.push_str("a line of a very long build log\n");
        }
        let run = RunRef {
            root: &root,
            run_id: "run-1",
            workspace: &workspace,
        };
        let reference = capture(
            &run,
            1,
            1,
            BoundedStream::new(&log, "run_command").with_source_bytes(log.len() as u64),
        );
        assert!(reference.is_available());
        assert_eq!(reference.captured_bytes, ARTIFACT_CAPTURE_BYTES as u64);
        assert_eq!(reference.source_bytes, log.len() as u64);
        assert!(!reference.complete, "the tail is not captured, so it is not complete");
        assert_eq!(reference.cause, TruncationCause::CaptureLimit);
        assert_eq!(
            reference.missing,
            vec![ByteRange {
                start: ARTIFACT_CAPTURE_BYTES as u64,
                end: log.len() as u64
            }]
        );

        let scope = scope_for(&root, "run-1", &workspace);
        let head = read_slice(&scope, &reference.handle, 0, ARTIFACT_MAX_SLICE_BYTES).unwrap();
        assert!(!head.complete, "a head slice is not the end of the source");
        assert_eq!(head.missing, reference.missing, "missing ranges travel with every slice");
        let beyond = read_slice(
            &scope,
            &reference.handle,
            ARTIFACT_CAPTURE_BYTES as u64 + 10,
            100,
        )
        .unwrap_err();
        match beyond {
            SliceError::Unavailable(message) => {
                assert!(message.contains("not captured"), "{message}");
            }
            other => panic!("expected unavailable, got {other:?}"),
        }
        let at_limit = read_slice(&scope, &reference.handle, ARTIFACT_CAPTURE_BYTES as u64, 100)
            .unwrap_err();
        assert!(matches!(at_limit, SliceError::Unavailable(_)));
    }

    /// A file result starting at line 121: twenty whole lines point at line
    /// 141, and a limit that cuts a line resumes at the actual byte offset.
    #[test]
    fn context_artifact_file_slice_reports_next_line_and_resumes_mid_line() {
        let root = temp_root("filelines");
        let workspace = root.join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let file_path = workspace.join("notes.txt");
        let whole = lines(1, 160, 20);
        std::fs::write(&file_path, &whole).unwrap();
        let start_line = 121usize;
        let content: String = whole.lines().skip(start_line - 1).map(|line| format!("{line}\n")).collect();
        let revision = file_revision(&file_path);
        let run = RunRef {
            root: &root,
            run_id: "run-1",
            workspace: &workspace,
        };
        let reference = capture(
            &run,
            2,
            1,
            BoundedStream::new(&content, "read_file")
                .with_source_bytes(content.len() as u64)
                .with_first_line(start_line)
                .with_source("notes.txt", revision),
        );
        assert!(reference.is_available());
        assert_eq!(reference.first_line, 121);

        let scope = scope_for(&root, "run-1", &workspace);
        let first_twenty: String = content.lines().take(20).map(|line| format!("{line}\n")).collect();
        let slice = read_slice(&scope, &reference.handle, 0, first_twenty.len()).unwrap();
        assert_eq!(slice.text, first_twenty);
        assert_eq!(slice.start_line, Some(121));
        assert_eq!(slice.next_line, Some(141), "20 whole lines end before line 141");
        assert_eq!(slice.next_offset, Some(first_twenty.len() as u64));
        assert!(!slice.complete);

        // Cut line 141 in the middle: the next offset is the exact byte, not
        // the start of line 142, so nothing is skipped.
        let offset = slice.next_offset.unwrap();
        let partial = read_slice(&scope, &reference.handle, offset, 4).unwrap();
        assert_eq!(partial.text, "line");
        assert_eq!(partial.next_offset, Some(offset + 4));
        assert_eq!(partial.next_line, None, "a partial line has no whole-line pointer");
        let rest = read_slice(&scope, &reference.handle, offset + 4, 100_000).unwrap();
        let mut rejoined = String::new();
        rejoined.push_str(&slice.text);
        rejoined.push_str(&partial.text);
        rejoined.push_str(&rest.text);
        assert_eq!(rejoined, content, "resuming at the actual offset loses nothing");
    }

    #[test]
    fn context_artifact_changed_file_is_stale() {
        let root = temp_root("stale");
        let workspace = root.join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let file_path = workspace.join("notes.txt");
        std::fs::write(&file_path, "alpha\nbeta\n").unwrap();
        let content = "alpha\nbeta\n";
        let revision = file_revision(&file_path);
        let run = RunRef {
            root: &root,
            run_id: "run-1",
            workspace: &workspace,
        };
        let reference = capture(
            &run,
            1,
            1,
            BoundedStream::new(content, "read_file")
                .with_source_bytes(content.len() as u64)
                .with_source("notes.txt", revision),
        );
        assert!(reference.is_available());
        std::fs::write(&file_path, "alpha\nbeta\ngamma\n").unwrap();
        let scope = scope_for(&root, "run-1", &workspace);
        let error = read_slice(&scope, &reference.handle, 0, 100).unwrap_err();
        assert!(matches!(error, SliceError::Stale(_)), "{error:?}");
        assert!(error.to_string().contains("changed"), "{error}");
    }

    #[test]
    fn context_artifact_wrong_workspace_or_run_is_rejected() {
        let root = temp_root("scope");
        let workspace = root.join("workspace");
        let other_workspace = root.join("other-workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::create_dir_all(&other_workspace).unwrap();
        let content = "a log line\n".repeat(50);
        let run = RunRef {
            root: &root,
            run_id: "run-1",
            workspace: &workspace,
        };
        let reference = capture(
            &run,
            1,
            1,
            BoundedStream::new(&content, "run_command").with_source_bytes(content.len() as u64),
        );
        assert!(reference.is_available());

        let wrong_workspace = scope_for(&root, "run-1", &other_workspace);
        let error = read_slice(&wrong_workspace, &reference.handle, 0, 100).unwrap_err();
        assert!(matches!(error, SliceError::WrongScope), "{error:?}");

        let wrong_run = scope_for(&root, "run-2", &workspace);
        let error = read_slice(&wrong_run, &reference.handle, 0, 100).unwrap_err();
        assert!(matches!(error, SliceError::WrongScope), "{error:?}");

        // A handle that was never issued is unavailable, not a path lookup.
        let scope = scope_for(&root, "run-1", &workspace);
        let error = read_slice(&scope, "../../secrets.txt", 0, 100).unwrap_err();
        assert!(matches!(error, SliceError::Unavailable(_)), "{error:?}");
    }

    #[test]
    fn context_artifact_expired_handle_is_unavailable() {
        let root = temp_root("expired");
        let workspace = root.join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let content = "a log line\n".repeat(50);
        let run = RunRef {
            root: &root,
            run_id: "run-1",
            workspace: &workspace,
        };
        let reference = capture(
            &run,
            1,
            1,
            BoundedStream::new(&content, "run_command").with_source_bytes(content.len() as u64),
        );
        let scope = scope_for(&root, "run-1", &workspace);
        assert!(read_slice(&scope, &reference.handle, 0, 100).is_ok());
        std::fs::remove_dir_all(crate::run_state::dir(&root, "run-1")).unwrap();
        let error = read_slice(&scope, &reference.handle, 0, 100).unwrap_err();
        assert!(matches!(error, SliceError::Unavailable(_)), "{error:?}");
        assert!(error.to_string().contains("expired"), "{error}");
    }

    #[test]
    fn context_artifact_disk_full_is_explicit_unavailable() {
        let root = temp_root("diskfull");
        let workspace = root.join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        // Make the run directory path a regular file so creating the artifact
        // directory inside it fails the way a full disk fails a write.
        std::fs::write(root.join("run-1"), b"not a directory").unwrap();
        let content = "a log line\n".repeat(50);
        let run = RunRef {
            root: &root,
            run_id: "run-1",
            workspace: &workspace,
        };
        let reference = capture(
            &run,
            1,
            1,
            BoundedStream::new(&content, "run_command").with_source_bytes(content.len() as u64),
        );
        assert!(!reference.is_available());
        let reason = reference.unavailable.as_deref().unwrap_or("");
        assert!(reason.contains("could not store"), "{reason}");
        let scope = scope_for(&root, "run-1", &workspace);
        let error = read_slice(&scope, &reference.handle, 0, 100).unwrap_err();
        assert!(matches!(error, SliceError::Unavailable(_)), "{error:?}");
    }

    #[test]
    fn context_artifact_quota_refuses_without_evicting_existing_handles() {
        let root = temp_root("quota");
        let workspace = root.join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let run = RunRef {
            root: &root,
            run_id: "run-1",
            workspace: &workspace,
        };
        let mut chunk = String::new();
        while chunk.len() < ARTIFACT_CAPTURE_BYTES {
            chunk.push_str("a line of output that fills the quota\n");
        }
        chunk.truncate(ARTIFACT_CAPTURE_BYTES);
        let mut first = None;
        let per_capture = chunk.len() as u64;
        let full_captures = (ARTIFACT_RUN_QUOTA_BYTES / per_capture) as usize;
        for step in 1..=full_captures {
            let reference = capture(
                &run,
                step,
                1,
                BoundedStream::new(&chunk, "run_command")
                    .with_source_bytes(chunk.len() as u64),
            );
            assert!(reference.is_available(), "capture {step}: {:?}", reference.unavailable);
            assert!(reference.complete);
            if first.is_none() {
                first = Some(reference);
            }
        }
        let refused = capture(
            &run,
            full_captures + 1,
            1,
            BoundedStream::new(&chunk, "run_command").with_source_bytes(chunk.len() as u64),
        );
        assert!(!refused.is_available());
        let reason = refused.unavailable.as_deref().unwrap_or("");
        assert!(reason.contains("quota"), "{reason}");

        let scope = scope_for(&root, "run-1", &workspace);
        let first = first.unwrap();
        let slice = read_slice(&scope, &first.handle, 0, 200).expect("quota did not evict the first handle");
        assert!(slice.text.starts_with("a line of output"), "{}", slice.text);
    }

    #[test]
    fn context_artifact_prune_removes_run_artifacts_and_cleans_abandoned_writes() {
        let root = temp_root("prune");
        let workspace = root.join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let mut state = crate::run_state::RunState::begin("run-1", None, "request");
        state.status = crate::run_state::RunStatus::Cancelled;
        crate::run_state::save(&root, &mut state).unwrap();
        let run = RunRef {
            root: &root,
            run_id: "run-1",
            workspace: &workspace,
        };
        let content = "a log line\n".repeat(50);
        let reference = capture(
            &run,
            1,
            1,
            BoundedStream::new(&content, "run_command").with_source_bytes(content.len() as u64),
        );
        let dir = artifacts_dir(&root, "run-1");
        let orphan = dir.join("ev-orphan.data");
        let temp = dir.join("ev-orphan.json.tmp");
        std::fs::write(&orphan, b"orphan").unwrap();
        std::fs::write(&temp, b"temp").unwrap();
        clean_abandoned(&root);
        assert!(!orphan.exists(), "orphan data is removed");
        assert!(!temp.exists(), "abandoned temp is removed");
        assert!(dir.join(format!("{}.data", reference.handle)).exists());

        crate::run_state::prune(&root, 0);
        let scope = scope_for(&root, "run-1", &workspace);
        let error = read_slice(&scope, &reference.handle, 0, 100).unwrap_err();
        assert!(matches!(error, SliceError::Unavailable(_)), "{error:?}");
        assert!(!crate::run_state::dir(&root, "run-1").exists());
    }

    #[test]
    fn context_artifact_secret_output_is_not_persisted() {
        let root = temp_root("secret");
        let workspace = root.join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let run = RunRef {
            root: &root,
            run_id: "run-1",
            workspace: &workspace,
        };
        let content = "config line\npassword=hunter2\n".repeat(20);
        let reference = capture(
            &run,
            1,
            1,
            BoundedStream::new(&content, "run_command").with_source_bytes(content.len() as u64),
        );
        assert!(!reference.is_available());
        assert!(reference
            .unavailable
            .as_deref()
            .unwrap_or("")
            .contains("secret"));
        let dir = artifacts_dir(&root, "run-1");
        let persisted = std::fs::read_dir(&dir)
            .map(|entries| entries.flatten().count())
            .unwrap_or(0);
        assert_eq!(persisted, 0, "nothing was written for a secret-looking output");
    }

    #[test]
    fn context_artifact_cleanup_after_prune_leaves_valid_pairs() {
        let root = temp_root("pairs");
        let workspace = root.join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let run = RunRef {
            root: &root,
            run_id: "run-1",
            workspace: &workspace,
        };
        let content = "a log line\n".repeat(50);
        let reference = capture(
            &run,
            1,
            1,
            BoundedStream::new(&content, "run_command").with_source_bytes(content.len() as u64),
        );
        clean_abandoned(&root);
        let scope = scope_for(&root, "run-1", &workspace);
        assert!(read_slice(&scope, &reference.handle, 0, 100).is_ok());
        // The `.data` and `.json` pair is intact after a sweep.
        let dir = artifacts_dir(&root, "run-1");
        assert!(dir.join(format!("{}.data", reference.handle)).exists());
        assert!(dir.join(format!("{}.json", reference.handle)).exists());
    }
}
